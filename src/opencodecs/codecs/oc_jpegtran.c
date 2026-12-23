/* oc_jpegtran.c: lossless JPEG transcode, crop and mosaic in the DCT
 * domain, and joining JPEG pieces without re-encoding. See oc_jpegtran.h.
 *
 * Written for opencodecs. The DCT-domain work uses only the public libjpeg
 * coefficient API, so it builds against libjpeg-turbo's 6.2 and 8.0 ABIs.
 *
 * Transcode keeps the decoded coefficients in place wherever it can:
 *
 *   - One tile, no crop: the decoder's own coefficient arrays go straight
 *     to jpeg_write_coefficients, with no block copied.
 *   - Otherwise the output arrays are allocated once, every row reachable
 *     through one pointer table, and each tile is entropy-decoded by its
 *     own decompressor and copied into its rectangle. Rectangles never
 *     overlap, so tiles can be decoded on several threads (oc_jt_fill),
 *     and tiles wholly outside a crop are never decoded at all.
 *   - The output buffer starts at the size of the input that lands in the
 *     output, so it rarely grows.
 */
#include "oc_jpegtran.h"
#include "oc_sync.h"

#include <limits.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jpeglib.h"
#include "jerror.h"

/* ------------------------------------------------------------------------ */
/* Error handling: libjpeg errors longjmp back to the calling entry point,
 * and warnings are quiet. A source that runs out of data raises rather
 * than inventing an EOI, so a truncated tile is an error, not mid-gray. */

typedef struct oc_err {
    struct jpeg_error_mgr pub;
    jmp_buf jb;
} oc_err;

static void oc_error_exit(j_common_ptr cinfo)
{
    oc_err *err = (oc_err *)cinfo->err;
    longjmp(err->jb, 1);
}

static void oc_quiet(j_common_ptr cinfo)
{
    (void)cinfo;
}

static void oc_err_init(oc_err *err)
{
    jpeg_std_error(&err->pub);
    err->pub.error_exit = oc_error_exit;
    err->pub.output_message = oc_quiet;
}

static void oc_err_text(j_common_ptr cinfo, char *msg)
{
    char buf[JMSG_LENGTH_MAX];
    (*cinfo->err->format_message)(cinfo, buf);
    snprintf(msg, OC_JT_MSG_LEN, "%s", buf);
}

static int oc_fail(char *msg, const char *text)
{
    snprintf(msg, OC_JT_MSG_LEN, "%s", text);
    return OC_JT_VALUE;
}

/* ------------------------------------------------------------------------ */
/* Source: up to three byte ranges read as one stream (a header, the
 * entropy-coded data, and an EOI), so an abbreviated tile is never copied
 * into a joined buffer. */

typedef struct oc_src {
    struct jpeg_source_mgr pub;
    const uint8_t *seg[3];
    size_t len[3];
    int nseg, cur;
} oc_src;

static const uint8_t oc_eoi[2] = {0xFF, 0xD9};

static void oc_src_init(j_decompress_ptr cinfo)
{
    (void)cinfo;
}

static boolean oc_src_fill(j_decompress_ptr cinfo)
{
    oc_src *src = (oc_src *)cinfo->src;
    while (++src->cur < src->nseg) {
        if (src->len[src->cur]) {
            src->pub.next_input_byte = src->seg[src->cur];
            src->pub.bytes_in_buffer = src->len[src->cur];
            return TRUE;
        }
    }
    ERREXIT(cinfo, JERR_INPUT_EOF);
    return FALSE;
}

static void oc_src_skip(j_decompress_ptr cinfo, long nbytes)
{
    oc_src *src = (oc_src *)cinfo->src;
    if (nbytes <= 0)
        return;
    while ((size_t)nbytes > src->pub.bytes_in_buffer) {
        nbytes -= (long)src->pub.bytes_in_buffer;
        src->pub.bytes_in_buffer = 0;
        oc_src_fill(cinfo);
    }
    src->pub.next_input_byte += nbytes;
    src->pub.bytes_in_buffer -= (size_t)nbytes;
}

static void oc_src_term(j_decompress_ptr cinfo)
{
    (void)cinfo;
}

static void oc_src_set(j_decompress_ptr cinfo, oc_src *src,
                       const uint8_t *a, size_t alen,
                       const uint8_t *b, size_t blen, int eoi)
{
    src->pub.init_source = oc_src_init;
    src->pub.fill_input_buffer = oc_src_fill;
    src->pub.skip_input_data = oc_src_skip;
    src->pub.resync_to_restart = jpeg_resync_to_restart;
    src->pub.term_source = oc_src_term;
    src->pub.next_input_byte = NULL;
    src->pub.bytes_in_buffer = 0;
    src->nseg = 0;
    src->seg[src->nseg] = a;
    src->len[src->nseg++] = alen;
    if (b != NULL) {
        src->seg[src->nseg] = b;
        src->len[src->nseg++] = blen;
    }
    if (eoi) {
        src->seg[src->nseg] = oc_eoi;
        src->len[src->nseg++] = 2;
    }
    src->cur = -1;
    cinfo->src = &src->pub;
}

/* Point `cinfo` at tile `t`, reading the input's tables stream first. Must
 * be called under the caller's setjmp. */
static void oc_read_tile_header(j_decompress_ptr cinfo, oc_src *src,
                                const oc_jt_input *in, const oc_jt_piece *t)
{
    if (in->tables != NULL && in->tables_size > 0) {
        oc_src_set(cinfo, src, in->tables, in->tables_size, NULL, 0, 0);
        jpeg_read_header(cinfo, FALSE);
    }
    if (in->header != NULL && in->header_size > 0)
        oc_src_set(cinfo, src, in->header, in->header_size,
                   t->data, t->size, 1);
    else
        oc_src_set(cinfo, src, t->data, t->size, NULL, 0, 0);
    jpeg_read_header(cinfo, TRUE);
    if (in->colorspace > 0)
        cinfo->jpeg_color_space = (J_COLOR_SPACE)in->colorspace;
}

/* ------------------------------------------------------------------------ */
/* Destination: one growing malloc'ed buffer. */

typedef struct oc_dst {
    struct jpeg_destination_mgr pub;
    uint8_t *buf;
    size_t cap, used;
} oc_dst;

static void oc_dst_init(j_compress_ptr cinfo)
{
    oc_dst *dst = (oc_dst *)cinfo->dest;
    dst->pub.next_output_byte = dst->buf;
    dst->pub.free_in_buffer = dst->cap;
}

static boolean oc_dst_empty(j_compress_ptr cinfo)
{
    oc_dst *dst = (oc_dst *)cinfo->dest;
    size_t cap = dst->cap * 2;
    uint8_t *buf = (uint8_t *)realloc(dst->buf, cap);
    if (buf == NULL)
        ERREXIT1(cinfo, JERR_OUT_OF_MEMORY, 0);
    dst->pub.next_output_byte = buf + dst->cap;
    dst->pub.free_in_buffer = cap - dst->cap;
    dst->buf = buf;
    dst->cap = cap;
    return TRUE;
}

static void oc_dst_term(j_compress_ptr cinfo)
{
    oc_dst *dst = (oc_dst *)cinfo->dest;
    dst->used = dst->cap - dst->pub.free_in_buffer;
}

/* ------------------------------------------------------------------------ */
/* Frame dimensions straight from the marker segments, to size the tile
 * grid without creating a decompressor per tile. */

static int oc_sof_dims(const uint8_t *p, size_t n, long *height, long *width)
{
    size_t i = 2;
    if (p == NULL || n < 4 || p[0] != 0xFF || p[1] != 0xD8)
        return -1;
    while (i + 4 <= n) {
        uint8_t m;
        size_t len;
        if (p[i] != 0xFF)
            return -1;
        m = p[i + 1];
        if (m == 0xFF) {            /* fill byte */
            i++;
            continue;
        }
        if (m == 0xD8 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) {
            i += 2;
            continue;
        }
        if (m == 0xDA || m == 0xD9)
            return -1;
        len = ((size_t)p[i + 2] << 8) | p[i + 3];
        if (len < 2)
            return -1;
        if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
            if (i + 9 > n || len < 8)
                return -1;
            *height = ((long)p[i + 5] << 8) | p[i + 6];
            *width = ((long)p[i + 7] << 8) | p[i + 8];
            return 0;
        }
        i += 2 + len;
    }
    return -1;
}

/* ------------------------------------------------------------------------ */
/* Transcode context.
 *
 * Decoding and encoding overlap. libjpeg's memory manager is a table of
 * function pointers, and every coefficient row either side touches goes
 * through its access_virt_barray. The decoder's is wrapped to record each
 * row as it is written and to publish how many iMCU rows are complete;
 * the encoder's is wrapped to wait for the rows it asks for. The encoder
 * therefore writes row R while the decoder works on row R + 1, from the
 * same arrays, with no copy (one uncropped stream), or copies just the
 * cropped blocks of row R as it reaches it, and the decoder stops once the
 * last row the crop needs is done (one cropped stream). With tiles the
 * encoder waits only for the tile row it is on. */

#define OC_MODE_FAST 0      /* one stream, not cropped */
#define OC_MODE_SINGLE 1    /* one stream, cropped or padded */
#define OC_MODE_TILES 2     /* tiles, decoded by oc_jt_fill */

typedef jvirt_barray_ptr (*oc_request_fn)(j_common_ptr, int, boolean,
                                          JDIMENSION, JDIMENSION, JDIMENSION);
typedef void (*oc_realize_fn)(j_common_ptr);
typedef JBLOCKARRAY (*oc_access_fn)(j_common_ptr, jvirt_barray_ptr,
                                    JDIMENSION, JDIMENSION, boolean);

#define OC_DONE 0x7FFFFFFFL
#define OC_DUMMY_AL 13       /* marks a scan that is never encoded */

struct oc_jt {
    oc_jt_input in;
    oc_jt_options opt;
    oc_err err;                       /* open and finish: ref setup, dst */
    oc_err dec_err;                   /* oc_jt_decode, on another thread */
    struct jpeg_decompress_struct ref;
    oc_src ref_src;
    int ref_open;
    struct jpeg_compress_struct dst;
    oc_dst out;
    int dst_open;

    int ntiles, ref_index, mode;
    long *tile_h, *tile_w;            /* 0 for a missing tile */
    int ncomp, dst_ncomp, precision, colorspace, nmarkers;
    int hs[MAX_COMPONENTS], vs[MAX_COMPONENTS], maxh, maxv;
    UINT16 qt[MAX_COMPONENTS][DCTSIZE2];
    long tw, th, lw, lh, grid_w, grid_h;
    long top, left, out_w, out_h;
    JBLOCKARRAY rows[MAX_COMPONENTS];
    jvirt_barray_ptr dst_arr[MAX_COMPONENTS];
    long dst_wib[MAX_COMPONENTS], dst_hib[MAX_COMPONENTS];
    int *todo;
    int ntodo;

    /* Shared between threads, under sync. */
    oc_sync *sync;
    int failed, fail_rc;
    char fail_msg[OC_JT_MSG_LEN];
    long dec_imcu;                    /* source iMCU rows complete */
    int arrays_ready;
    int *row_left;                    /* TILES: tiles left per tile row */

    /* FAST and SINGLE: what the decoder allocated and where its rows are. */
    int single_scan, stopped_early, nsrc;
    long need_imcu;                   /* SINGLE: stop decoding here, or 0 */
    jvirt_barray_ptr src_arr[MAX_COMPONENTS];
    long src_h[MAX_COMPONENTS];
    JBLOCKROW *src_rows[MAX_COMPONENTS];
    long copied[MAX_COMPONENTS];      /* SINGLE: output rows filled */

    oc_request_fn request;
    oc_realize_fn realize;
    oc_access_fn src_access, dst_access;

    /* Progressive output, one scan per encoder (see oc_jt_prepare_scans). */
    int coefs_written, markers_written, nscans;
    struct oc_scanjob *jobs;          /* nscans; jobs[0].done is dst's */
    jpeg_scan_info *scripts;          /* nscans * nscans */
};

typedef struct oc_scanjob {
    struct jpeg_compress_struct c;
    oc_err err;
    oc_dst out;
    int open, done;
} oc_scanjob;

static long oc_ceil_div(long a, long b)
{
    return (a + b - 1) / b;
}

static void oc_mark_failed(oc_jt *ctx, int rc, const char *msg)
{
    oc_sync_lock(ctx->sync);
    if (!ctx->failed) {
        ctx->failed = 1;
        ctx->fail_rc = rc;
        snprintf(ctx->fail_msg, OC_JT_MSG_LEN, "%s", msg);
    }
    oc_sync_broadcast(ctx->sync);
    oc_sync_unlock(ctx->sync);
}

/* The tile's block rectangle in output blocks of component c: origin
 * (bx, by) and the block extent the tile contributes, (bw, bh), in whole
 * MCUs. A partial last MCU keeps the blocks its encoder padded it with,
 * as the decoder stores them, so only area past the grid's last MCU is
 * filled with mid-gray. */
static void oc_tile_rect(const oc_jt *ctx, int ti, int c, long w, long h,
                         long *bx, long *by, long *bw, long *bh)
{
    long row = ti / ctx->in.cols, col = ti % ctx->in.cols;
    long mw = (long)ctx->maxh * DCTSIZE, mh = (long)ctx->maxv * DCTSIZE;
    long ox = col * ctx->tw - ctx->left;   /* multiples of the MCU size */
    long oy = row * ctx->th - ctx->top;
    *bx = ox / mw * ctx->hs[c];
    *by = oy / mh * ctx->vs[c];
    *bw = oc_ceil_div(w, mw) * ctx->hs[c];
    *bh = oc_ceil_div(h, mh) * ctx->vs[c];
}

/* Copy the coefficients of decoded tile `ti` into the output. */
static void oc_copy_tile(oc_jt *ctx, j_decompress_ptr d,
                         jvirt_barray_ptr *arrays, int ti)
{
    int c;
    for (c = 0; c < ctx->dst_ncomp; c++) {
        long bx, by, bw, bh, x0, x1, y0, y1, r;
        int step = d->comp_info[c].v_samp_factor;
        oc_tile_rect(ctx, ti, c, (long)d->image_width, (long)d->image_height,
                     &bx, &by, &bw, &bh);
        x0 = bx < 0 ? -bx : 0;
        y0 = by < 0 ? -by : 0;
        x1 = bw < ctx->dst_wib[c] - bx ? bw : ctx->dst_wib[c] - bx;
        y1 = bh < ctx->dst_hib[c] - by ? bh : ctx->dst_hib[c] - by;
        if (x1 <= x0 || y1 <= y0)
            continue;
        for (r = y0; r < y1;) {
            long k, n = y1 - r < step ? y1 - r : step;
            JBLOCKARRAY src = (*d->mem->access_virt_barray)(
                (j_common_ptr)d, arrays[c], (JDIMENSION)r, (JDIMENSION)n,
                FALSE);
            for (k = 0; k < n; k++)
                memcpy(ctx->rows[c][by + r + k] + bx + x0, src[k] + x0,
                       (size_t)(x1 - x0) * sizeof(JBLOCK));
            r += n;
        }
    }
}

/* Zero the output blocks of component c in rows [y0, y1), columns
 * [x0, x1), clipped to the output. */
static void oc_zero(oc_jt *ctx, int c, long x0, long x1, long y0, long y1)
{
    long r;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > ctx->dst_wib[c]) x1 = ctx->dst_wib[c];
    if (y1 > ctx->dst_hib[c]) y1 = ctx->dst_hib[c];
    if (x1 <= x0 || y1 <= y0)
        return;
    for (r = y0; r < y1; r++)
        memset(ctx->rows[c][r] + x0, 0, (size_t)(x1 - x0) * sizeof(JBLOCK));
}

/* Zero coefficients decode to mid-gray: write them wherever no tile will
 * land, that is missing tiles and the part of the output past the grid. */
static void oc_zero_uncovered(oc_jt *ctx)
{
    int c, ti;
    long mw = (long)ctx->maxh * DCTSIZE, mh = (long)ctx->maxv * DCTSIZE;
    for (c = 0; c < ctx->dst_ncomp; c++) {
        long gw = ctx->grid_w - ctx->left, gh = ctx->grid_h - ctx->top;
        long gbw = gw > 0 ? oc_ceil_div(gw, mw) * ctx->hs[c] : 0;
        long gbh = gh > 0 ? oc_ceil_div(gh, mh) * ctx->vs[c] : 0;
        oc_zero(ctx, c, gbw, ctx->dst_wib[c], 0, gbh);
        oc_zero(ctx, c, 0, ctx->dst_wib[c], gbh, ctx->dst_hib[c]);
        for (ti = 0; ti < ctx->ntiles; ti++) {
            long bx, by, bw, bh;
            long row = ti / ctx->in.cols, col = ti % ctx->in.cols;
            long w = col == ctx->in.cols - 1 ? ctx->lw : ctx->tw;
            long h = row == ctx->in.rows - 1 ? ctx->lh : ctx->th;
            if (ctx->tile_w[ti] > 0)
                continue;
            oc_tile_rect(ctx, ti, c, w, h, &bx, &by, &bw, &bh);
            oc_zero(ctx, c, bx, bx + bw, by, by + bh);
        }
    }
}

/* Does tile ti's pixel rectangle meet the output window? */
static int oc_tile_in_window(const oc_jt *ctx, int ti)
{
    long row = ti / ctx->in.cols, col = ti % ctx->in.cols;
    long x = col * ctx->tw, y = row * ctx->th;
    return x < ctx->left + ctx->out_w && x + ctx->tile_w[ti] > ctx->left &&
           y < ctx->top + ctx->out_h && y + ctx->tile_h[ti] > ctx->top;
}

static int oc_is_marker(jpeg_saved_marker_ptr m, int code, const char *id,
                        unsigned int idlen)
{
    return m->marker == code && m->data_length >= idlen &&
           memcmp(m->data, id, idlen) == 0;
}

/* Copy the reference tile's saved markers (the first `count` of them),
 * leaving JFIF and Adobe to libjpeg, which writes them to match the
 * output. */
static void oc_write_markers(oc_jt *ctx, int count)
{
    jpeg_saved_marker_ptr m = ctx->ref.marker_list;
    for (; m != NULL && count-- > 0; m = m->next) {
        if (ctx->dst.write_JFIF_header &&
            oc_is_marker(m, JPEG_APP0, "JFIF\0", 5))
            continue;
        if (ctx->dst.write_Adobe_marker &&
            oc_is_marker(m, JPEG_APP0 + 14, "Adobe", 5))
            continue;
        if (ctx->opt.copy == OC_JT_COPY_ICC &&
            !oc_is_marker(m, JPEG_APP0 + 2, "ICC_PROFILE\0", 12))
            continue;
        jpeg_write_marker(&ctx->dst, m->marker, m->data, m->data_length);
    }
}

/* Lay out the tile grid from the frame sizes. */
static int oc_layout(oc_jt *ctx, char *msg)
{
    const oc_jt_input *in = &ctx->in;
    int ti, rows = in->rows, cols = in->cols;
    long mw = (long)ctx->maxh * DCTSIZE, mh = (long)ctx->maxv * DCTSIZE;
    ctx->tw = ctx->th = ctx->lw = ctx->lh = 0;
    for (ti = 0; ti < ctx->ntiles; ti++) {
        long w = ctx->tile_w[ti], h = ctx->tile_h[ti];
        int lastcol = ti % cols == cols - 1, lastrow = ti / cols == rows - 1;
        if (w == 0)
            continue;
        if (!lastcol) {
            if (ctx->tw && ctx->tw != w)
                return oc_fail(msg, "tiles outside the last column differ "
                                    "in width");
            ctx->tw = w;
        } else {
            if (ctx->lw && ctx->lw != w)
                return oc_fail(msg, "tiles in the last column differ in "
                                    "width");
            ctx->lw = w;
        }
        if (!lastrow) {
            if (ctx->th && ctx->th != h)
                return oc_fail(msg, "tiles outside the last row differ in "
                                    "height");
            ctx->th = h;
        } else {
            if (ctx->lh && ctx->lh != h)
                return oc_fail(msg, "tiles in the last row differ in "
                                    "height");
            ctx->lh = h;
        }
    }
    if (!ctx->tw) ctx->tw = ctx->lw;
    if (!ctx->lw) ctx->lw = ctx->tw;
    if (!ctx->th) ctx->th = ctx->lh;
    if (!ctx->lh) ctx->lh = ctx->th;
    if (cols > 1 && (ctx->tw % mw || ctx->lw > ctx->tw))
        return oc_fail(msg, "tile width is not a multiple of the MCU width, "
                            "or the last column is wider than the others");
    if (rows > 1 && (ctx->th % mh || ctx->lh > ctx->th))
        return oc_fail(msg, "tile height is not a multiple of the MCU "
                            "height, or the last row is taller than the "
                            "others");
    if (cols - 1 > (LONG_MAX - ctx->lw) / ctx->tw ||
        rows - 1 > (LONG_MAX - ctx->lh) / ctx->th)
        return oc_fail(msg, "the tile grid is too large");
    ctx->grid_w = (long)(cols - 1) * ctx->tw + ctx->lw;
    ctx->grid_h = (long)(rows - 1) * ctx->th + ctx->lh;

    ctx->top = ctx->left = 0;
    ctx->out_w = ctx->grid_w;
    ctx->out_h = ctx->grid_h;
    if (ctx->opt.has_crop) {
        const oc_jt_options *o = &ctx->opt;
        if (o->crop_top < 0 || o->crop_left < 0 || o->crop_height < 0 ||
            o->crop_width < 0)
            return oc_fail(msg, "crop values must not be negative");
        if (o->crop_top % mh || o->crop_left % mw)
            return oc_fail(msg, "crop top and left must be multiples of "
                                "the MCU size");
        ctx->top = o->crop_top;
        ctx->left = o->crop_left;
        ctx->out_h = o->crop_height ? o->crop_height : ctx->grid_h - ctx->top;
        ctx->out_w = o->crop_width ? o->crop_width : ctx->grid_w - ctx->left;
        if (ctx->out_h <= 0 || ctx->out_w <= 0)
            return oc_fail(msg, "the crop starts past the tile grid and "
                                "extends to its end");
        /* Any window wholly past the grid is the same mid-gray: start it
         * at the first MCU past the grid, so top + out_h fits a long. */
        if (ctx->top > ctx->grid_h)
            ctx->top = oc_ceil_div(ctx->grid_h, mh) * mh;
        if (ctx->left > ctx->grid_w)
            ctx->left = oc_ceil_div(ctx->grid_w, mw) * mw;
    }
    return OC_JT_OK;
}

/* ---- the reference decoder's hooks (run on the decode thread) --------- */

static int oc_src_index(const oc_jt *ctx, jvirt_barray_ptr a)
{
    int i;
    for (i = 0; i < ctx->nsrc; i++)
        if (ctx->src_arr[i] == a)
            return i;
    return -1;
}

static jvirt_barray_ptr oc_hook_request(j_common_ptr cinfo, int pool,
                                        boolean pre_zero, JDIMENSION width,
                                        JDIMENSION height, JDIMENSION maxaccess)
{
    oc_jt *ctx = (oc_jt *)cinfo->client_data;
    jvirt_barray_ptr a = ctx->request(cinfo, pool, pre_zero, width, height,
                                      maxaccess);
    if (ctx->nsrc < MAX_COMPONENTS) {
        ctx->src_arr[ctx->nsrc] = a;
        ctx->src_h[ctx->nsrc] = (long)height;
        ctx->nsrc++;
    }
    return a;
}

static void oc_hook_realize(j_common_ptr cinfo)
{
    oc_jt *ctx = (oc_jt *)cinfo->client_data;
    int c;
    ctx->realize(cinfo);
    for (c = 0; c < ctx->nsrc; c++) {
        ctx->src_rows[c] = (JBLOCKROW *)calloc((size_t)ctx->src_h[c],
                                               sizeof(JBLOCKROW));
        if (ctx->src_rows[c] == NULL)
            ERREXIT1(cinfo, JERR_OUT_OF_MEMORY, 0);
    }
    oc_sync_lock(ctx->sync);
    ctx->arrays_ready = 1;
    oc_sync_broadcast(ctx->sync);
    oc_sync_unlock(ctx->sync);
}

static JBLOCKARRAY oc_hook_src_access(j_common_ptr cinfo, jvirt_barray_ptr a,
                                      JDIMENSION start, JDIMENSION n,
                                      boolean writable)
{
    oc_jt *ctx = (oc_jt *)cinfo->client_data;
    int c = oc_src_index(ctx, a);
    JBLOCKARRAY rows;
    JDIMENSION k;
    if (c == 0 && writable && ctx->need_imcu > 0 &&
        (long)start / ctx->vs[0] >= ctx->need_imcu) {
        /* Every row the crop needs is decoded: stop here. Not an error;
         * oc_jt_decode checks the flag. */
        ctx->stopped_early = 1;
        ERREXIT(cinfo, JERR_BAD_VIRTUAL_ACCESS);
    }
    rows = ctx->src_access(cinfo, a, start, n, writable);
    if (c >= 0 && writable) {
        for (k = 0; k < n; k++)
            ctx->src_rows[c][start + k] = rows[k];
        if (c == 0 && ctx->single_scan) {
            /* The decoder reaches component 0 of iMCU row R only after
             * finishing row R - 1. */
            oc_sync_lock(ctx->sync);
            ctx->dec_imcu = (long)start / ctx->vs[0];
            oc_sync_broadcast(ctx->sync);
            oc_sync_unlock(ctx->sync);
        }
    }
    return rows;
}

/* ---- the encoder's hook (run on the finishing thread) ----------------- */

/* Wait, holding the lock, until `ready(ctx, arg)` or a failure. */
static int oc_wait(oc_jt *ctx, int (*ready)(oc_jt *, long, long), long a,
                   long b)
{
    int failed;
    oc_sync_lock(ctx->sync);
    while (!ctx->failed && !ready(ctx, a, b))
        oc_sync_wait(ctx->sync);
    failed = ctx->failed;
    oc_sync_unlock(ctx->sync);
    return failed;
}

static int oc_ready_imcu(oc_jt *ctx, long imcu, long unused)
{
    (void)unused;
    return ctx->dec_imcu > imcu;
}

static int oc_ready_arrays(oc_jt *ctx, long unused_a, long unused_b)
{
    (void)unused_a;
    (void)unused_b;
    return ctx->arrays_ready;
}

static int oc_ready_tile_rows(oc_jt *ctx, long t0, long t1)
{
    long t;
    for (t = t0; t <= t1; t++)
        if (ctx->row_left[t])
            return 0;
    return 1;
}

/* SINGLE: fill output rows [r0, r1) of component c from the decoder's
 * rows, waiting for those to be decoded. */
static int oc_single_rows(oc_jt *ctx, int c, long r0, long r1)
{
    long bx, by, bw, bh, x0, x1, r, last;
    if (r0 < ctx->copied[c])
        r0 = ctx->copied[c];
    if (r1 > ctx->dst_hib[c])
        r1 = ctx->dst_hib[c];
    if (r1 <= r0)
        return 0;
    oc_tile_rect(ctx, 0, c, ctx->tile_w[0], ctx->tile_h[0], &bx, &by, &bw,
                 &bh);
    last = r1 - 1 - by;                    /* last source row needed */
    if (last >= bh)
        last = bh - 1;
    if (last >= 0 && oc_wait(ctx, oc_ready_imcu, last / ctx->vs[c], 0))
        return 1;
    x0 = bx < 0 ? -bx : 0;
    x1 = bw < ctx->dst_wib[c] - bx ? bw : ctx->dst_wib[c] - bx;
    for (r = r0; r < r1 && x1 > x0; r++) {
        long sr = r - by;
        if (sr < 0 || sr >= bh)
            continue;
        memcpy(ctx->rows[c][r] + bx + x0, ctx->src_rows[c][sr] + x0,
               (size_t)(x1 - x0) * sizeof(JBLOCK));
    }
    ctx->copied[c] = r1;
    return 0;
}

static JBLOCKARRAY oc_hook_dst_access(j_common_ptr cinfo, jvirt_barray_ptr a,
                                      JDIMENSION start, JDIMENSION n,
                                      boolean writable)
{
    oc_jt *ctx = (oc_jt *)cinfo->client_data;
    long r0 = (long)start, r1 = (long)start + (long)n;
    int c;
    if (writable)                     /* oc_jt_open's own setup access */
        return ctx->dst_access(cinfo, a, start, n, writable);
    if (ctx->scripts != NULL) {
        j_compress_ptr cc = (j_compress_ptr)cinfo;
        if (cc->Al == OC_DUMMY_AL && cc->Ss == DCTSIZE2 - 1 &&
            cc->Se == DCTSIZE2 - 1) {
            /* This encoder's one real scan is written: stop it. */
            oc_scanjob *job = cc == &ctx->dst ? &ctx->jobs[0]
                : (oc_scanjob *)((char *)cc - offsetof(oc_scanjob, c));
            job->done = 1;
            ERREXIT(cinfo, JERR_BAD_VIRTUAL_ACCESS);
        }
    }
    if (ctx->mode == OC_MODE_FAST) {
        c = oc_src_index(ctx, a);
        if (c < 0)
            return ctx->dst_access(cinfo, a, start, n, writable);
        if (oc_wait(ctx, oc_ready_imcu, (r1 - 1) / ctx->vs[c], 0))
            ERREXIT(cinfo, JERR_BAD_VIRTUAL_ACCESS);
        return ctx->src_rows[c] + start;
    }
    for (c = 0; c < ctx->dst_ncomp && ctx->dst_arr[c] != a; c++)
        ;
    if (c == ctx->dst_ncomp)
        return ctx->dst_access(cinfo, a, start, n, writable);
    if (ctx->mode == OC_MODE_SINGLE) {
        if (oc_single_rows(ctx, c, r0, r1))
            ERREXIT(cinfo, JERR_BAD_VIRTUAL_ACCESS);
    } else {
        long mh = (long)ctx->maxv * DCTSIZE;
        long y0 = ctx->top + r0 / ctx->vs[c] * mh;
        long y1 = ctx->top + ((r1 - 1) / ctx->vs[c] + 1) * mh;
        if (y0 < ctx->grid_h) {
            long t0 = y0 / ctx->th, t1 = (y1 - 1) / ctx->th;
            if (t1 > ctx->in.rows - 1)
                t1 = ctx->in.rows - 1;
            if (oc_wait(ctx, oc_ready_tile_rows, t0, t1))
                ERREXIT(cinfo, JERR_BAD_VIRTUAL_ACCESS);
        }
    }
    return ctx->rows[c] + start;
}

/* Output settings, the same for the main encoder and each scan's. */
static void oc_configure(oc_jt *ctx, j_compress_ptr c)
{
    jpeg_copy_critical_parameters(&ctx->ref, c);
    c->image_width = (JDIMENSION)ctx->out_w;
    c->image_height = (JDIMENSION)ctx->out_h;
#if JPEG_LIB_VERSION >= 70
    c->jpeg_width = (JDIMENSION)ctx->out_w;
    c->jpeg_height = (JDIMENSION)ctx->out_h;
#endif
    if (ctx->dst_ncomp == 1 && ctx->ncomp == 3) {
        int qno = c->comp_info[0].quant_tbl_no;
        jpeg_set_colorspace(c, JCS_GRAYSCALE);
        c->comp_info[0].quant_tbl_no = qno;
    }
    if (ctx->opt.optimize >= 0)
        c->optimize_coding = ctx->opt.optimize ? TRUE : FALSE;
    if (ctx->opt.arithmetic)
        c->arith_code = TRUE;
    if (ctx->opt.restart > 0)
        c->restart_in_rows = ctx->opt.restart;
    if (ctx->opt.progressive == 1)
        jpeg_simple_progression(c);
}

/* ---- public entry points ---------------------------------------------- */

int oc_jt_open(const oc_jt_input *input, const oc_jt_options *options,
               oc_jt **result, char *msg)
{
    oc_jt *volatile ctx;
    jpeg_saved_marker_ptr m;
    size_t estimate = 0;
    long hdr_h = 0, hdr_w = 0;
    int ti, c, rc;

    *result = NULL;
    msg[0] = '\0';
    if (input->rows < 1 || input->cols < 1)
        return oc_fail(msg, "invalid tile grid");
    ctx = (oc_jt *)calloc(1, sizeof(oc_jt));
    if (ctx == NULL)
        return OC_JT_MEMORY;
    ctx->in = *input;
    ctx->opt = *options;
    ctx->ntiles = input->rows * input->cols;
    ctx->ref_index = -1;
    ctx->tile_h = (long *)calloc((size_t)ctx->ntiles, sizeof(long));
    ctx->tile_w = (long *)calloc((size_t)ctx->ntiles, sizeof(long));
    ctx->todo = (int *)calloc((size_t)ctx->ntiles, sizeof(int));
    ctx->row_left = (int *)calloc((size_t)input->rows, sizeof(int));
    ctx->sync = oc_sync_new();
    if (!ctx->tile_h || !ctx->tile_w || !ctx->todo || !ctx->row_left ||
        !ctx->sync) {
        oc_jt_close(ctx);
        return OC_JT_MEMORY;
    }

    /* Frame sizes: from the shared header, or each tile's own SOF. */
    if (input->header != NULL && input->header_size > 0 &&
        oc_sof_dims(input->header, input->header_size, &hdr_h, &hdr_w)) {
        oc_jt_close(ctx);
        return oc_fail(msg, "the header has no frame (SOF) segment");
    }
    for (ti = 0; ti < ctx->ntiles; ti++) {
        const oc_jt_piece *t = &input->tiles[ti];
        long h = hdr_h, w = hdr_w;
        if (t->data == NULL || t->size == 0)
            continue;
        if (!hdr_w && oc_sof_dims(t->data, t->size, &h, &w)) {
            oc_jt_close(ctx);
            snprintf(msg, OC_JT_MSG_LEN,
                     "tile %d is not a JPEG stream with a frame header", ti);
            return OC_JT_VALUE;
        }
        if (h <= 0 || w <= 0) {
            oc_jt_close(ctx);
            snprintf(msg, OC_JT_MSG_LEN,
                     "tile %d has no height in its frame header (DNL "
                     "streams are not supported)", ti);
            return OC_JT_VALUE;
        }
        ctx->tile_h[ti] = h;
        ctx->tile_w[ti] = w;
        estimate += t->size;
        if (ctx->ref_index < 0)
            ctx->ref_index = ti;
    }
    if (ctx->ref_index < 0) {
        oc_jt_close(ctx);
        return oc_fail(msg, "all tiles are missing");
    }

    oc_err_init(&ctx->err);
    oc_err_init(&ctx->dec_err);
    if (setjmp(ctx->err.jb)) {
        oc_err_text((j_common_ptr)&ctx->ref, msg);
        oc_jt_close(ctx);
        return OC_JT_LIBJPEG;
    }
    ctx->ref.err = &ctx->err.pub;
    jpeg_create_decompress(&ctx->ref);
    ctx->ref_open = 1;
    ctx->ref.client_data = ctx;
    if (ctx->opt.copy == OC_JT_COPY_ALL || ctx->opt.copy == OC_JT_COPY_COMMENTS)
        jpeg_save_markers(&ctx->ref, JPEG_COM, 0xFFFF);
    if (ctx->opt.copy == OC_JT_COPY_ALL) {
        for (c = 0; c < 16; c++)
            jpeg_save_markers(&ctx->ref, JPEG_APP0 + c, 0xFFFF);
    } else if (ctx->opt.copy == OC_JT_COPY_ICC) {
        jpeg_save_markers(&ctx->ref, JPEG_APP0 + 2, 0xFFFF);
    }
    oc_read_tile_header(&ctx->ref, &ctx->ref_src, input,
                        &input->tiles[ctx->ref_index]);
    for (m = ctx->ref.marker_list; m != NULL; m = m->next)
        ctx->nmarkers++;

    /* oc_sof_dims and libjpeg step over garbage between markers
     * differently (FF 00 is a segment to one and nothing to the other), so
     * a crafted stream can show them different frames. The output is laid
     * out from the first and the coefficients from the second. */
    if ((long)ctx->ref.image_width != ctx->tile_w[ctx->ref_index] ||
        (long)ctx->ref.image_height != ctx->tile_h[ctx->ref_index]) {
        snprintf(msg, OC_JT_MSG_LEN, "tile %d is %ux%u, but its first frame "
                 "header says otherwise", ctx->ref_index,
                 (unsigned)ctx->ref.image_width,
                 (unsigned)ctx->ref.image_height);
        oc_jt_close(ctx);
        return OC_JT_VALUE;
    }

    ctx->ncomp = ctx->ref.num_components;
    if (ctx->ncomp > MAX_COMPONENTS) {
        oc_jt_close(ctx);
        return oc_fail(msg, "too many components");
    }
    ctx->precision = ctx->ref.data_precision;
    ctx->colorspace = (int)ctx->ref.jpeg_color_space;
    ctx->maxh = ctx->ref.max_h_samp_factor;
    ctx->maxv = ctx->ref.max_v_samp_factor;
    ctx->single_scan = !ctx->ref.progressive_mode &&
                       ctx->ref.comps_in_scan == ctx->ncomp;
    for (c = 0; c < ctx->ncomp; c++) {
        jpeg_component_info *ci = &ctx->ref.comp_info[c];
        /* The SOF's table number is any byte; libjpeg checks it only when
         * a scan starts. */
        int qno = ci->quant_tbl_no;
        JQUANT_TBL *q = qno >= 0 && qno < NUM_QUANT_TBLS
                      ? ctx->ref.quant_tbl_ptrs[qno] : NULL;
        ctx->hs[c] = ci->h_samp_factor;
        ctx->vs[c] = ci->v_samp_factor;
        if (q == NULL)          /* libjpeg's own error, as a JpegError */
            ERREXIT1(&ctx->ref, JERR_NO_QUANT_TABLE, qno);
        memcpy(ctx->qt[c], q->quantval, sizeof(ctx->qt[c]));
    }
    rc = oc_layout(ctx, msg);
    if (rc) {
        oc_jt_close(ctx);
        return rc;
    }
    /* libjpeg checks this too, but only after the size was narrowed to its
     * 32-bit JDIMENSION, which a larger crop can pass. */
    if (ctx->out_w > JPEG_MAX_DIMENSION || ctx->out_h > JPEG_MAX_DIMENSION)
        ERREXIT1(&ctx->ref, JERR_IMAGE_TOO_BIG,
                 (unsigned int)JPEG_MAX_DIMENSION);
    ctx->dst_ncomp = ctx->ncomp;
    if (ctx->opt.grayscale && ctx->ncomp != 1) {
        if (ctx->ncomp != 3 || ctx->colorspace != JCS_YCbCr ||
            ctx->hs[0] != ctx->maxh || ctx->vs[0] != ctx->maxv) {
            oc_jt_close(ctx);
            return oc_fail(msg, "grayscale=True needs a three-component "
                                "YCbCr image with full-resolution luma");
        }
        ctx->dst_ncomp = 1;
    }
    if (ctx->ntiles > 1)
        ctx->mode = OC_MODE_TILES;
    else if (ctx->top == 0 && ctx->left == 0 && ctx->out_w == ctx->grid_w &&
             ctx->out_h == ctx->grid_h)
        ctx->mode = OC_MODE_FAST;
    else
        ctx->mode = OC_MODE_SINGLE;

    /* The reference decoder records its rows for the encoder. */
    if (ctx->mode != OC_MODE_TILES) {
        ctx->request = ctx->ref.mem->request_virt_barray;
        ctx->realize = ctx->ref.mem->realize_virt_arrays;
        ctx->src_access = ctx->ref.mem->access_virt_barray;
        ctx->ref.mem->request_virt_barray = oc_hook_request;
        ctx->ref.mem->realize_virt_arrays = oc_hook_realize;
        ctx->ref.mem->access_virt_barray = oc_hook_src_access;
        if (ctx->mode == OC_MODE_SINGLE && ctx->single_scan) {
            long mh = (long)ctx->maxv * DCTSIZE;
            long need = oc_ceil_div(ctx->top + ctx->out_h, mh);
            if (need < oc_ceil_div(ctx->grid_h, mh))
                ctx->need_imcu = need;
        }
    }

    /* Output, with a buffer the size of the input that lands in it. */
    {
        double frac = ((double)ctx->out_w * (double)ctx->out_h) /
                      ((double)ctx->grid_w * (double)ctx->grid_h);
        if (frac > 1.0)
            frac = 1.0;
        ctx->out.cap = (size_t)((double)estimate * frac * 1.0625) + 65536;
    }
    ctx->out.buf = (uint8_t *)malloc(ctx->out.cap);
    if (ctx->out.buf == NULL) {
        oc_jt_close(ctx);
        return OC_JT_MEMORY;
    }
    ctx->out.pub.init_destination = oc_dst_init;
    ctx->out.pub.empty_output_buffer = oc_dst_empty;
    ctx->out.pub.term_destination = oc_dst_term;

    ctx->dst.err = &ctx->err.pub;
    jpeg_create_compress(&ctx->dst);
    ctx->dst_open = 1;
    ctx->dst.client_data = ctx;
    ctx->dst.dest = &ctx->out.pub;
    oc_configure(ctx, &ctx->dst);
    ctx->dst_access = ctx->dst.mem->access_virt_barray;
    ctx->dst.mem->access_virt_barray = oc_hook_dst_access;
    if (ctx->opt.threads && ctx->opt.progressive == 1 &&
        !ctx->opt.arithmetic && ctx->dst.num_scans > 1) {
        /* One compressor per scan, configured now from the header alone,
         * before anything reads the reference decoder on another thread. */
        int n = ctx->dst.num_scans, k;
        ctx->jobs = (oc_scanjob *)calloc((size_t)n, sizeof(oc_scanjob));
        if (ctx->jobs == NULL)
            ERREXIT1(&ctx->dst, JERR_OUT_OF_MEMORY, 0);
        ctx->nscans = n;
        for (k = 1; k < n; k++) {
            oc_scanjob *job = &ctx->jobs[k];
            oc_err_init(&job->err);
            job->c.err = &ctx->err.pub;
            jpeg_create_compress(&job->c);
            job->open = 1;
            job->c.client_data = ctx;
            job->out.cap = ctx->out.cap / (size_t)n + 65536;
            job->out.buf = (uint8_t *)malloc(job->out.cap);
            if (job->out.buf == NULL)
                ERREXIT1(&job->c, JERR_OUT_OF_MEMORY, 0);
            job->out.pub.init_destination = oc_dst_init;
            job->out.pub.empty_output_buffer = oc_dst_empty;
            job->out.pub.term_destination = oc_dst_term;
            job->c.dest = &job->out.pub;
            oc_configure(ctx, &job->c);
            job->c.mem->access_virt_barray = oc_hook_dst_access;
        }
    }

    if (ctx->mode != OC_MODE_FAST) {
        int dmaxh = 1, dmaxv = 1;
        for (c = 0; c < ctx->dst_ncomp; c++) {
            if (ctx->dst.comp_info[c].h_samp_factor > dmaxh)
                dmaxh = ctx->dst.comp_info[c].h_samp_factor;
            if (ctx->dst.comp_info[c].v_samp_factor > dmaxv)
                dmaxv = ctx->dst.comp_info[c].v_samp_factor;
        }
        for (c = 0; c < ctx->dst_ncomp; c++) {
            long h = ctx->dst.comp_info[c].h_samp_factor;
            long v = ctx->dst.comp_info[c].v_samp_factor;
            long wib = oc_ceil_div(ctx->out_w * h, (long)dmaxh * DCTSIZE);
            long hib = oc_ceil_div(ctx->out_h * v, (long)dmaxv * DCTSIZE);
            ctx->dst_wib[c] = wib;
            ctx->dst_hib[c] = hib;
            ctx->dst_arr[c] = (*ctx->dst.mem->request_virt_barray)(
                (j_common_ptr)&ctx->dst, JPOOL_IMAGE, FALSE,
                (JDIMENSION)(oc_ceil_div(wib, h) * h),
                (JDIMENSION)(oc_ceil_div(hib, v) * v),
                (JDIMENSION)(oc_ceil_div(hib, v) * v));
        }
        jpeg_write_coefficients(&ctx->dst, ctx->dst_arr);
        for (c = 0; c < ctx->dst_ncomp; c++) {
            long v = ctx->dst.comp_info[c].v_samp_factor;
            ctx->rows[c] = (*ctx->dst.mem->access_virt_barray)(
                (j_common_ptr)&ctx->dst, ctx->dst_arr[c], 0,
                (JDIMENSION)(oc_ceil_div(ctx->dst_hib[c], v) * v), TRUE);
        }
        oc_zero_uncovered(ctx);
        if (ctx->mode == OC_MODE_TILES) {
            for (ti = 0; ti < ctx->ntiles; ti++)
                if (ctx->tile_w[ti] > 0 && oc_tile_in_window(ctx, ti)) {
                    ctx->todo[ctx->ntodo++] = ti;
                    ctx->row_left[ti / ctx->in.cols]++;
                }
        }
    }
    ctx->ref.err = &ctx->dec_err.pub;     /* oc_jt_decode's, from now on */
    *result = ctx;
    return OC_JT_OK;
}

int oc_jt_needs_decode(const oc_jt *ctx)
{
    return ctx->mode != OC_MODE_TILES;
}

int oc_jt_tile_count(const oc_jt *ctx)
{
    return ctx->ntodo;
}

int oc_jt_tile_index(const oc_jt *ctx, int i)
{
    return ctx->todo[i];
}

int oc_jt_failed(oc_jt *ctx)
{
    int failed;
    oc_sync_lock(ctx->sync);
    failed = ctx->failed;
    oc_sync_unlock(ctx->sync);
    return failed;
}

/* A component that no scan holds never has its rows written, so
 * oc_hook_src_access never recorded them. libjpeg decodes it from the
 * zeros its arrays start with: record those rows. */
static void oc_unscanned_rows(oc_jt *ctx)
{
    int c;
    long r, k;
    for (c = 0; c < ctx->nsrc; c++) {
        long v = ctx->vs[c];
        for (r = 0; r + v <= ctx->src_h[c]; r += v) {
            JBLOCKARRAY rows;
            if (ctx->src_rows[c][r] != NULL)
                continue;
            rows = ctx->src_access((j_common_ptr)&ctx->ref, ctx->src_arr[c],
                                   (JDIMENSION)r, (JDIMENSION)v, FALSE);
            for (k = 0; k < v; k++)
                ctx->src_rows[c][r + k] = rows[k];
        }
    }
}

int oc_jt_decode(oc_jt *ctx, char *msg)
{
    msg[0] = '\0';
    if (setjmp(ctx->dec_err.jb)) {
        if (!ctx->stopped_early) {
            oc_err_text((j_common_ptr)&ctx->ref, msg);
            oc_mark_failed(ctx, OC_JT_LIBJPEG, msg);
            return OC_JT_LIBJPEG;
        }
    } else {
        jpeg_read_coefficients(&ctx->ref);
        if (!ctx->single_scan)
            oc_unscanned_rows(ctx);
    }
    oc_sync_lock(ctx->sync);
    ctx->dec_imcu = OC_DONE;
    ctx->arrays_ready = 1;
    oc_sync_broadcast(ctx->sync);
    oc_sync_unlock(ctx->sync);
    return OC_JT_OK;
}

int oc_jt_fill(oc_jt *ctx, int ti, char *msg)
{
    struct jpeg_decompress_struct d;
    oc_err err;
    oc_src src;
    jvirt_barray_ptr *arrays;
    long row = ti / ctx->in.cols, col = ti % ctx->in.cols;
    int c, rc = OC_JT_VALUE;

    msg[0] = '\0';
    memset(&d, 0, sizeof(d));      /* so an early error destroys nothing */
    oc_err_init(&err);
    d.err = &err.pub;
    if (setjmp(err.jb)) {
        oc_err_text((j_common_ptr)&d, msg);
        jpeg_destroy_decompress(&d);
        oc_mark_failed(ctx, OC_JT_LIBJPEG, msg);
        return OC_JT_LIBJPEG;
    }
    jpeg_create_decompress(&d);
    oc_read_tile_header(&d, &src, &ctx->in, &ctx->in.tiles[ti]);

    if (d.num_components != ctx->ncomp || d.data_precision != ctx->precision ||
        (int)d.jpeg_color_space != ctx->colorspace) {
        snprintf(msg, OC_JT_MSG_LEN, "tile %d differs from tile %d in its "
                 "components, precision or color space", ti, ctx->ref_index);
        goto fail;
    }
    for (c = 0; c < ctx->ncomp; c++) {
        if (d.comp_info[c].h_samp_factor != ctx->hs[c] ||
            d.comp_info[c].v_samp_factor != ctx->vs[c]) {
            snprintf(msg, OC_JT_MSG_LEN, "tile %d differs from tile %d in "
                     "its sampling factors", ti, ctx->ref_index);
            goto fail;
        }
    }
    if ((long)d.image_width != (col == ctx->in.cols - 1 ? ctx->lw : ctx->tw) ||
        (long)d.image_height != (row == ctx->in.rows - 1 ? ctx->lh : ctx->th)) {
        snprintf(msg, OC_JT_MSG_LEN, "tile %d is %ux%u, which does not fit "
                 "the tile grid", ti, (unsigned)d.image_width,
                 (unsigned)d.image_height);
        goto fail;
    }
    arrays = jpeg_read_coefficients(&d);
    for (c = 0; c < ctx->ncomp; c++) {
        JQUANT_TBL *q = d.comp_info[c].quant_table;
        if (q == NULL || memcmp(q->quantval, ctx->qt[c], sizeof(ctx->qt[c]))) {
            snprintf(msg, OC_JT_MSG_LEN, "tile %d is quantized differently "
                     "from tile %d", ti, ctx->ref_index);
            goto fail;
        }
    }
    oc_copy_tile(ctx, &d, arrays, ti);
    jpeg_destroy_decompress(&d);
    oc_sync_lock(ctx->sync);
    ctx->row_left[row]--;
    oc_sync_broadcast(ctx->sync);
    oc_sync_unlock(ctx->sync);
    return OC_JT_OK;
fail:
    jpeg_destroy_decompress(&d);
    oc_mark_failed(ctx, rc, msg);
    return rc;
}

/* Hand the coefficients to the main encoder and write the copied markers,
 * once. Called under a setjmp on ctx->err. */
static void oc_start_output(oc_jt *ctx)
{
    if (ctx->mode == OC_MODE_FAST && !ctx->coefs_written) {
        /* The decoder's arrays exist once it has set up, before any row
         * is decoded; the encoder can start right away. */
        if (oc_wait(ctx, oc_ready_arrays, 0, 0))
            ERREXIT(&ctx->dst, JERR_BAD_VIRTUAL_ACCESS);
        jpeg_write_coefficients(&ctx->dst, ctx->src_arr);
        ctx->coefs_written = 1;
    }
    if (ctx->markers_written)
        return;
    /* Markers seen before the first scan; with several scans, wait for
     * the decoder so markers between them are kept too. */
    if (ctx->mode != OC_MODE_TILES && !ctx->single_scan) {
        if (oc_wait(ctx, oc_ready_imcu, OC_DONE - 1, 0))
            ERREXIT(&ctx->dst, JERR_BAD_VIRTUAL_ACCESS);
        oc_write_markers(ctx, 0x7FFFFFFF);
    } else {
        oc_write_markers(ctx, ctx->nmarkers);
    }
    ctx->markers_written = 1;
}

int oc_jt_finish(oc_jt *ctx, uint8_t **out, size_t *outsize, char *msg)
{
    msg[0] = '\0';
    *out = NULL;
    *outsize = 0;
    if (setjmp(ctx->err.jb)) {
        if (ctx->failed) {
            snprintf(msg, OC_JT_MSG_LEN, "%s", ctx->fail_msg);
            return ctx->fail_rc;
        }
        oc_err_text((j_common_ptr)&ctx->dst, msg);
        oc_mark_failed(ctx, OC_JT_LIBJPEG, msg);
        return OC_JT_LIBJPEG;
    }
    oc_start_output(ctx);
    jpeg_finish_compress(&ctx->dst);
    *out = ctx->out.buf;
    *outsize = ctx->out.used;
    ctx->out.buf = NULL;
    return OC_JT_OK;
}

void oc_jt_close(oc_jt *ctx)
{
    int c;
    if (ctx == NULL)
        return;
    if (ctx->jobs != NULL) {
        for (c = 1; c < ctx->nscans; c++) {
            if (ctx->jobs[c].open)
                jpeg_destroy_compress(&ctx->jobs[c].c);
            free(ctx->jobs[c].out.buf);
        }
        free(ctx->jobs);
    }
    free(ctx->scripts);
    if (ctx->dst_open)
        jpeg_destroy_compress(&ctx->dst);
    if (ctx->ref_open)
        jpeg_destroy_decompress(&ctx->ref);
    for (c = 0; c < MAX_COMPONENTS; c++)
        free(ctx->src_rows[c]);
    oc_sync_free(ctx->sync);
    free(ctx->out.buf);
    free(ctx->tile_h);
    free(ctx->tile_w);
    free(ctx->todo);
    free(ctx->row_left);
    free(ctx);
}

/* ------------------------------------------------------------------------ */
/* Merge: rebuild one stream from a header, a tables-only stream and
 * entropy-coded pieces. Nothing is decoded; the only per-byte work is one
 * memchr-driven scan of each piece for restart markers, which are
 * renumbered as the pieces are joined. */

#define OC_JM_MAXSEG 4096

typedef struct oc_seg {
    uint8_t marker;
    size_t off, len;          /* offset of the 0xFF, total segment bytes */
} oc_seg;

typedef struct oc_iv {
    const uint8_t *p;
    size_t n;
} oc_iv;

static int oc_is_sof(uint8_t m)
{
    return m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC;
}

/* Segments of a stream from SOI up to and including SOS (or EOI for a
 * tables-only stream). Returns the number of segments, or -1. *end is the
 * offset just past the last segment parsed. */
static int oc_segments(const uint8_t *p, size_t n, oc_seg *segs, int maxseg,
                       int tables_only, size_t *end)
{
    size_t i = 2;
    int k = 0;
    if (p == NULL || n < 4 || p[0] != 0xFF || p[1] != 0xD8)
        return -1;
    while (i + 2 <= n) {
        uint8_t m;
        size_t len;
        if (p[i] != 0xFF)
            return -1;
        m = p[i + 1];
        if (m == 0xFF) {
            i++;
            continue;
        }
        if (m == 0xD9) {
            if (!tables_only)
                return -1;
            *end = i + 2;
            return k;
        }
        if (i + 4 > n || k >= maxseg)
            return -1;
        len = ((size_t)p[i + 2] << 8) | p[i + 3];
        if (len < 2 || i + 2 + len > n)
            return -1;
        /* The fields read by position: SOF through its component count,
         * and the DRI interval. */
        if ((oc_is_sof(m) && len < 8) || (m == 0xDD && len < 4))
            return -1;
        segs[k].marker = m;
        segs[k].off = i;
        segs[k].len = len + 2;
        k++;
        i += 2 + len;
        if (m == 0xDA) {
            if (tables_only)
                return -1;
            *end = i;
            return k;
        }
    }
    return -1;
}

/* The segments two tiles must share byte for byte to be joined. */
static int oc_is_critical(uint8_t m)
{
    return oc_is_sof(m) || m == 0xC4 || m == 0xCC || m == 0xDB ||
           m == 0xDD || m == 0xDA;
}

/* Compare the critical segments of two headers, ignoring frame size. */
static int oc_same_coding(const uint8_t *a, const oc_seg *sa, int na,
                          const uint8_t *b, const oc_seg *sb, int nb)
{
    int i = 0, j = 0;
    for (;;) {
        while (i < na && !oc_is_critical(sa[i].marker)) i++;
        while (j < nb && !oc_is_critical(sb[j].marker)) j++;
        if (i == na || j == nb)
            return i == na && j == nb;
        if (sa[i].marker != sb[j].marker || sa[i].len != sb[j].len)
            return 0;
        if (oc_is_sof(sa[i].marker)) {
            const uint8_t *x = a + sa[i].off, *y = b + sb[j].off;
            /* FF Cn Lh Ll P Yh Yl Xh Xl ...: skip Y and X */
            if (memcmp(x, y, 5) || memcmp(x + 9, y + 9, sa[i].len - 9))
                return 0;
        } else if (memcmp(a + sa[i].off, b + sb[j].off, sa[i].len)) {
            return 0;
        }
        i++;
        j++;
    }
}

/* Split entropy-coded data at restart markers, stopping at EOI. Returns
 * the number of intervals written to iv (or counted, if iv is NULL), or
 * -1 for a marker that cannot appear inside one scan. */
static long oc_intervals(const uint8_t *d, size_t n, oc_iv *iv, long cap)
{
    const uint8_t *p = d, *end = d + n, *start = d;
    long k = 0;
    while (p < end) {
        const uint8_t *q = (const uint8_t *)memchr(p, 0xFF, (size_t)(end - p));
        uint8_t m;
        if (q == NULL || q + 1 >= end)
            break;
        m = q[1];
        if (m == 0x00 || m == 0xFF) {        /* stuffed byte, fill byte */
            p = q + (m == 0x00 ? 2 : 1);
            continue;
        }
        if (m >= 0xD0 && m <= 0xD7) {
            if (iv) {
                if (k >= cap)
                    return -1;
                iv[k].p = start;
                iv[k].n = (size_t)(q - start);
            }
            k++;
            start = p = q + 2;
            continue;
        }
        if (m == 0xD9) {
            end = q;
            break;
        }
        return -1;
    }
    if (iv) {
        if (k >= cap)
            return -1;
        iv[k].p = start;
        iv[k].n = (size_t)(end - start);
    }
    return k + 1;
}

long long oc_jt_merge(const oc_jt_input *in, oc_jt_alloc alloc, void *actx,
                      char *msg)
{
    uint8_t *dst = NULL;
    static const uint8_t adobe_tail[7] = {0x00, 0x64, 0, 0, 0, 0, 0};
    oc_seg *hs = NULL, *ts = NULL, *tile_segs = NULL;
    oc_iv *ivs = NULL;
    const uint8_t *hdr;
    const uint8_t **data = NULL;
    size_t *dlen = NULL;
    long *ncount = NULL;
    size_t hdr_end = 0, tab_end = 0, total = 0, o = 0;
    int nh, nt = 0, ntiles = in->rows * in->cols, i, j, lead, sof = -1,
        dri = -1, nf, maxh = 1, maxv = 1, adobe = -1, drop_jfif = 0;
    long tile_h = 0, tile_w = 0, last_h = 0, mcu_w, mcu_h, ri = 0,
         add_dri = 0, tw_mcus, th_mcus, nivs = 0, k;
    long long rc = OC_JT_VALUE;

    msg[0] = '\0';
    if (in->rows < 1 || in->cols < 1)
        return oc_fail(msg, "invalid tile grid");
    hs = (oc_seg *)malloc(sizeof(oc_seg) * OC_JM_MAXSEG * 2);
    data = (const uint8_t **)calloc((size_t)ntiles, sizeof(*data));
    dlen = (size_t *)calloc((size_t)ntiles, sizeof(*dlen));
    ncount = (long *)calloc((size_t)ntiles, sizeof(*ncount));
    if (!hs || !data || !dlen || !ncount) {
        rc = OC_JT_MEMORY;
        goto done;
    }
    ts = hs + OC_JM_MAXSEG;
    for (i = 0; i < ntiles; i++) {
        if (in->tiles[i].data == NULL || in->tiles[i].size == 0) {
            snprintf(msg, OC_JT_MSG_LEN, "tile %d is missing; jpeg_merge "
                     "cannot fill a gap without re-encoding", i);
            goto done;
        }
    }

    /* The header: given, or the first tile's own. */
    if (in->header != NULL && in->header_size > 0) {
        hdr = in->header;
        nh = oc_segments(hdr, in->header_size, hs, OC_JM_MAXSEG, 0, &hdr_end);
        if (nh < 0 || hdr_end != in->header_size) {
            oc_fail(msg, "header must run from SOI to the end of the SOS "
                         "segment");
            goto done;
        }
    } else {
        hdr = in->tiles[0].data;
        nh = oc_segments(hdr, in->tiles[0].size, hs, OC_JM_MAXSEG, 0,
                         &hdr_end);
        if (nh < 0) {
            oc_fail(msg, "tile 0 is not a JPEG stream with a frame and scan "
                         "header");
            goto done;
        }
    }
    if (in->tables != NULL && in->tables_size > 0) {
        nt = oc_segments(in->tables, in->tables_size, ts, OC_JM_MAXSEG, 1,
                         &tab_end);
        if (nt < 0) {
            oc_fail(msg, "tables is not a tables-only JPEG stream");
            goto done;
        }
    }
    for (i = 0; i < nh; i++) {
        if (oc_is_sof(hs[i].marker))
            sof = i;
        if (hs[i].marker == 0xDD)
            dri = i;
    }
    if (sof < 0 || hs[sof].len < 10) {
        oc_fail(msg, "the header has no frame (SOF) segment");
        goto done;
    }
    {
        const uint8_t *s = hdr + hs[sof].off;
        uint8_t m = hs[sof].marker;
        const uint8_t *sos = hdr + hs[nh - 1].off;
        if (!(m == 0xC0 || m == 0xC1 || m == 0xC9)) {
            oc_fail(msg, "only sequential DCT streams can be joined "
                         "(progressive and lossless ones cannot)");
            goto done;
        }
        tile_h = ((long)s[5] << 8) | s[6];
        tile_w = ((long)s[7] << 8) | s[8];
        nf = s[9];
        if (hs[sof].len < (size_t)(10 + 3 * nf) || tile_h <= 0 || tile_w <= 0) {
            oc_fail(msg, "invalid frame header");
            goto done;
        }
        if (hs[nh - 1].len < 5 || sos[4] != nf) {
            oc_fail(msg, "the scan does not hold every component, so the "
                         "stream has more than one scan");
            goto done;
        }
        for (i = 0; i < nf; i++) {
            int hv = s[11 + 3 * i];
            if ((hv >> 4) > maxh) maxh = hv >> 4;
            if ((hv & 15) > maxv) maxv = hv & 15;
        }
        if (nf == 1)
            maxh = maxv = 1;      /* a one-component scan has 8x8 MCUs */
    }
    mcu_w = 8L * maxh;
    mcu_h = 8L * maxv;
    if (dri >= 0) {
        const uint8_t *s = hdr + hs[dri].off;
        ri = ((long)s[4] << 8) | s[5];
    }

    /* Colorspace: validate, and decide what to drop and add. */
    if (in->colorspace > 0) {
        int need = in->colorspace == JCS_GRAYSCALE ? 1
                 : in->colorspace >= JCS_CMYK ? 4 : 3;
        if (need != nf) {
            snprintf(msg, OC_JT_MSG_LEN, "the color space needs %d "
                     "components, the frame has %d", need, nf);
            goto done;
        }
        if (in->colorspace != JCS_GRAYSCALE) {
            adobe = in->colorspace == JCS_YCbCr ? 1
                  : in->colorspace == JCS_YCCK ? 2 : 0;
            drop_jfif = in->colorspace != JCS_YCbCr;
        }
    }

    /* Each tile's entropy-coded data and frame height. */
    for (i = 0; i < ntiles; i++) {
        const uint8_t *p = in->tiles[i].data;
        size_t n = in->tiles[i].size;
        if (in->header != NULL && in->header_size > 0) {
            data[i] = p;
            dlen[i] = n;
            continue;
        }
        if (i == 0) {
            data[0] = p + hdr_end;
            dlen[0] = n - hdr_end;
            continue;
        }
        {
            size_t e = 0;
            int m2, x;
            if (tile_segs == NULL) {
                tile_segs = (oc_seg *)malloc(sizeof(oc_seg) * OC_JM_MAXSEG);
                if (tile_segs == NULL) {
                    rc = OC_JT_MEMORY;
                    goto done;
                }
            }
            m2 = oc_segments(p, n, tile_segs, OC_JM_MAXSEG, 0, &e);
            if (m2 < 0) {
                snprintf(msg, OC_JT_MSG_LEN, "tile %d is not a JPEG stream "
                         "with a frame and scan header", i);
                goto done;
            }
            if (!oc_same_coding(hdr, hs, nh, p, tile_segs, m2)) {
                snprintf(msg, OC_JT_MSG_LEN, "tile %d is coded differently "
                         "from tile 0 (tables, frame or restart interval), "
                         "so it cannot be joined without re-encoding", i);
                goto done;
            }
            for (x = 0; x < m2; x++) {
                if (oc_is_sof(tile_segs[x].marker)) {
                    const uint8_t *s = p + tile_segs[x].off;
                    long h = ((long)s[5] << 8) | s[6];
                    long w = ((long)s[7] << 8) | s[8];
                    int last = i / in->cols == in->rows - 1;
                    if (w != tile_w || (!last && h != tile_h) ||
                        h > tile_h || h <= 0) {
                        snprintf(msg, OC_JT_MSG_LEN, "tile %d is %ldx%ld, "
                                 "which does not fit the tile grid of "
                                 "%ldx%ld tiles", i, w, h, tile_w, tile_h);
                        goto done;
                    }
                    if (last)
                        last_h = h > last_h ? h : last_h;
                }
            }
            data[i] = p + e;
            dlen[i] = n - e;
        }
    }
    if (!last_h)
        last_h = tile_h;
    if (in->rows > 1 && tile_h % mcu_h) {
        oc_fail(msg, "tile height is not a multiple of the MCU height");
        goto done;
    }
    if (in->cols > 1 && tile_w % mcu_w) {
        oc_fail(msg, "tile width is not a multiple of the MCU width");
        goto done;
    }
    tw_mcus = (tile_w + mcu_w - 1) / mcu_w;
    th_mcus = (tile_h + mcu_h - 1) / mcu_h;
    if ((long)(in->rows - 1) * tile_h + last_h > 65535 ||
        (long)in->cols * tile_w > 65535) {
        oc_fail(msg, "the joined image would exceed 65535 pixels");
        goto done;
    }

    /* Restart intervals: what each tile must hold, and the joined DRI. */
    if (ri == 0) {
        if (in->cols > 1) {
            oc_fail(msg, "tiles side by side can only be joined at restart "
                         "markers, and the stream has none");
            goto done;
        }
        if (in->rows > 1) {
            add_dri = tw_mcus * th_mcus;
            if (add_dri > 65535) {
                oc_fail(msg, "a tile holds more than 65535 MCUs, too many "
                             "for one restart interval");
                goto done;
            }
        }
    } else if (in->cols > 1 && tw_mcus % ri) {
        oc_fail(msg, "the restart interval does not divide the tile width "
                     "in MCUs");
        goto done;
    } else if (in->cols == 1 && in->rows > 1 && (tw_mcus * th_mcus) % ri) {
        oc_fail(msg, "the restart interval does not divide the MCUs of a "
                     "tile");
        goto done;
    }
    for (i = 0; i < ntiles; i++) {
        long rows_here = i / in->cols == in->rows - 1
                         ? (last_h + mcu_h - 1) / mcu_h : th_mcus;
        long want = ri ? (tw_mcus * rows_here + ri - 1) / ri : 1;
        ncount[i] = oc_intervals(data[i], dlen[i], NULL, 0);
        if (ncount[i] < 0) {
            snprintf(msg, OC_JT_MSG_LEN, "tile %d holds a marker other than "
                     "a restart marker in its entropy-coded data, so it "
                     "has more than one scan", i);
            goto done;
        }
        if (ntiles > 1 && ncount[i] != want) {
            snprintf(msg, OC_JT_MSG_LEN, "tile %d holds %ld restart "
                     "intervals where its size needs %ld", i, ncount[i],
                     want);
            goto done;
        }
        nivs += ncount[i];
    }
    ivs = (oc_iv *)malloc(sizeof(oc_iv) * (size_t)(nivs ? nivs : 1));
    if (ivs == NULL) {
        rc = OC_JT_MEMORY;
        goto done;
    }

    /* Intervals in output order: row by row of MCUs across the tiles. */
    {
        oc_iv *tmp = NULL;
        long maxc = 0;
        for (i = 0; i < ntiles; i++)
            if (ncount[i] > maxc) maxc = ncount[i];
        tmp = (oc_iv *)malloc(sizeof(oc_iv) * (size_t)maxc * (size_t)in->cols);
        if (tmp == NULL) {
            rc = OC_JT_MEMORY;
            goto done;
        }
        k = 0;
        for (i = 0; i < in->rows; i++) {
            long per_row = in->cols > 1 ? tw_mcus / ri : 0;
            for (j = 0; j < in->cols; j++) {
                int t = i * in->cols + j;
                /* The tiles are the caller's memory, which another thread
                   may be writing. */
                if (oc_intervals(data[t], dlen[t], tmp + (size_t)j * maxc,
                                 ncount[t]) != ncount[t]) {
                    free(tmp);
                    snprintf(msg, OC_JT_MSG_LEN, "tile %d changed while it "
                             "was being joined", t);
                    goto done;
                }
            }
            if (in->cols == 1) {
                memcpy(ivs + k, tmp, sizeof(oc_iv) * (size_t)ncount[i]);
                k += ncount[i];
            } else {
                long r, rows_here = ncount[i * in->cols] / per_row;
                for (r = 0; r < rows_here; r++)
                    for (j = 0; j < in->cols; j++) {
                        memcpy(ivs + k, tmp + (size_t)j * maxc + r * per_row,
                               sizeof(oc_iv) * (size_t)per_row);
                        k += per_row;
                    }
            }
        }
        free(tmp);
    }

    /* Size, then write. */
    for (lead = 0; lead < nh && hs[lead].marker >= 0xE0 &&
         hs[lead].marker <= 0xEF; lead++)
        ;
    for (i = 0; i < 2; i++) {
        int s;
        o = 0;
#define OC_PUT(src, n) do { if (i) memcpy(dst + o, (src), (n)); o += (n); } while (0)
        OC_PUT(hdr, 2);
        for (s = 0; s < nh; s++) {
            const uint8_t *seg = hdr + hs[s].off;
            if (s == lead) {
                if (adobe >= 0) {
                    uint8_t a[16] = {0xFF, 0xEE, 0x00, 0x0E, 'A', 'd', 'o',
                                     'b', 'e'};
                    memcpy(a + 9, adobe_tail, 7);
                    a[15] = (uint8_t)adobe;
                    OC_PUT(a, 16);
                }
                for (j = 0; j < nt; j++)
                    OC_PUT(in->tables + ts[j].off, ts[j].len);
            }
            if (adobe >= 0 && hs[s].marker == 0xEE && hs[s].len >= 9 &&
                memcmp(seg + 4, "Adobe", 5) == 0)
                continue;
            if (drop_jfif && hs[s].marker == 0xE0 && hs[s].len >= 9 &&
                memcmp(seg + 4, "JFIF\0", 5) == 0)
                continue;
            if (s == nh - 1 && add_dri) {
                uint8_t d4[6] = {0xFF, 0xDD, 0x00, 0x04,
                                 (uint8_t)(add_dri >> 8), (uint8_t)add_dri};
                OC_PUT(d4, 6);
            }
            if (s == sof) {
                long h = (long)(in->rows - 1) * tile_h + last_h;
                long w = (long)in->cols * tile_w;
                uint8_t dims[4] = {(uint8_t)(h >> 8), (uint8_t)h,
                                   (uint8_t)(w >> 8), (uint8_t)w};
                OC_PUT(seg, 5);
                OC_PUT(dims, 4);
                OC_PUT(seg + 9, hs[s].len - 9);
            } else {
                OC_PUT(seg, hs[s].len);
            }
        }
        for (k = 0; k < nivs; k++) {
            if (k) {
                uint8_t rst[2] = {0xFF, (uint8_t)(0xD0 + ((k - 1) & 7))};
                OC_PUT(rst, 2);
            }
            OC_PUT(ivs[k].p, ivs[k].n);
        }
        {
            static const uint8_t eoi[2] = {0xFF, 0xD9};
            OC_PUT(eoi, 2);
        }
#undef OC_PUT
        if (i == 0) {
            total = o;
            dst = alloc(actx, total);
            if (dst == NULL) {
                rc = OC_JT_MEMORY;
                goto done;
            }
        }
    }
    rc = (long long)total;
done:
    free(hs);
    free(tile_segs);
    free(ivs);
    free(data);
    free(dlen);
    free(ncount);
    return rc;
}

/* ------------------------------------------------------------------------ */
/* Progressive output on several threads.
 *
 * A progressive stream is a header and a run of scans, and with Huffman
 * coding libjpeg optimizes every scan's tables from that scan alone and
 * starts every scan's bitstream fresh, so the bytes of scan k depend only
 * on the coefficients and scan k's parameters. Each scan can therefore be
 * encoded by its own compressor on its own thread, and the stream stitched
 * from them: the header and scan 0 from the main encoder, scan k from
 * encoder k.
 *
 * libjpeg checks a script only when jpeg_write_coefficients sets the
 * compressor up; refinement scans are only valid after the scans they
 * refine. So every encoder gets the full script for that check, and is
 * then given a script of the same length in which every scan but its own
 * is a near-free dummy: one coefficient of one component, shifted to
 * zero. libjpeg reads the script one scan at a time as it goes. The
 * tests compare the stitched stream with a serial encode byte for byte. */

/* Wait until every coefficient is in place. Called under ctx->err. */
static void oc_wait_all(oc_jt *ctx)
{
    int c;
    if (ctx->mode == OC_MODE_TILES) {
        if (oc_wait(ctx, oc_ready_tile_rows, 0, ctx->in.rows - 1))
            ERREXIT(&ctx->dst, JERR_BAD_VIRTUAL_ACCESS);
        return;
    }
    if (oc_wait(ctx, oc_ready_imcu, OC_DONE - 1, 0))
        ERREXIT(&ctx->dst, JERR_BAD_VIRTUAL_ACCESS);
    if (ctx->mode == OC_MODE_SINGLE) {
        for (c = 0; c < ctx->dst_ncomp; c++) {
            long v = ctx->dst.comp_info[c].v_samp_factor;
            oc_single_rows(ctx, c, 0, oc_ceil_div(ctx->dst_hib[c], v) * v);
        }
    }
}

int oc_jt_prepare_scans(oc_jt *ctx, char *msg)
{
    int k, j, n = ctx->nscans;
    jvirt_barray_ptr *arrays;
    jpeg_scan_info dummy;
    msg[0] = '\0';
    if (n < 2)
        return 0;
    if (setjmp(ctx->err.jb)) {
        if (ctx->failed) {
            snprintf(msg, OC_JT_MSG_LEN, "%s", ctx->fail_msg);
            return ctx->fail_rc;
        }
        oc_err_text((j_common_ptr)&ctx->dst, msg);
        return OC_JT_LIBJPEG;
    }
    /* A crop is copied into place lazily by whichever thread asks first;
     * with several encoders asking, copy it all before they start. Whole
     * streams and tiles are read where the decoders put them, and each
     * encoder waits for its rows. */
    if (ctx->mode == OC_MODE_SINGLE)
        oc_wait_all(ctx);
    oc_start_output(ctx);
    if (!ctx->dst.progressive_mode || !ctx->dst.optimize_coding ||
        ctx->dst.num_scans != n || ctx->dst.scan_info == NULL) {
        ctx->nscans = 0;
        return 0;
    }
    ctx->scripts = (jpeg_scan_info *)calloc((size_t)n * (size_t)n,
                                            sizeof(jpeg_scan_info));
    if (ctx->scripts == NULL)
        ERREXIT1(&ctx->dst, JERR_OUT_OF_MEMORY, 0);
    memset(&dummy, 0, sizeof(dummy));
    dummy.comps_in_scan = 1;
    dummy.component_index[0] = ctx->dst_ncomp - 1;   /* fewest blocks */
    dummy.Ss = dummy.Se = DCTSIZE2 - 1;
    dummy.Ah = 0;
    dummy.Al = OC_DUMMY_AL;
    for (k = 0; k < n; k++) {
        ctx->scripts[(size_t)k * n] = ctx->dst.scan_info[k];
        for (j = 1; j < n; j++)
            ctx->scripts[(size_t)k * n + j] = dummy;
    }
    arrays = ctx->mode == OC_MODE_FAST ? ctx->src_arr : ctx->dst_arr;
    for (k = 1; k < n; k++) {
        oc_scanjob *job = &ctx->jobs[k];
        jpeg_write_coefficients(&job->c, arrays);
        job->c.scan_info = ctx->scripts + (size_t)k * n;
        job->c.err = &job->err.pub;
    }
    ctx->dst.scan_info = ctx->scripts;
    return n;
}

int oc_jt_encode_scan(oc_jt *ctx, int k, char *msg)
{
    j_compress_ptr c = k == 0 ? &ctx->dst : &ctx->jobs[k].c;
    oc_err *err = k == 0 ? &ctx->err : &ctx->jobs[k].err;
    oc_dst *out = k == 0 ? &ctx->out : &ctx->jobs[k].out;
    msg[0] = '\0';
    if (setjmp(err->jb)) {
        if (ctx->jobs[k].done) {
            /* Stopped at the scan after its own: everything it wrote is
             * in the buffer, which libjpeg never got to close. */
            out->used = (size_t)(out->pub.next_output_byte - out->buf);
            return OC_JT_OK;
        }
        oc_err_text((j_common_ptr)c, msg);
        oc_mark_failed(ctx, OC_JT_LIBJPEG, msg);
        return OC_JT_LIBJPEG;
    }
    jpeg_finish_compress(c);
    return OC_JT_OK;
}

/* Offsets of the header end and of scan unit k (from the first segment
 * after the previous scan's data to the end of scan k's data). */
static int oc_scan_unit(const uint8_t *p, size_t n, int k, size_t *hdr_end,
                        size_t *start, size_t *end)
{
    size_t i = 2;
    int scan = 0;
    *hdr_end = 0;
    while (i + 4 <= n) {           /* header: through the SOF segment */
        uint8_t m = p[i + 1];
        size_t len = ((size_t)p[i + 2] << 8) | p[i + 3];
        if (p[i] != 0xFF)
            return -1;
        i += 2 + len;
        if (oc_is_sof(m)) {
            *hdr_end = i;
            break;
        }
    }
    if (!*hdr_end)
        return -1;
    *start = i;
    while (i + 2 <= n) {
        uint8_t m;
        if (p[i] != 0xFF)
            return -1;
        m = p[i + 1];
        if (m == 0xD9)
            return -1;
        if (i + 4 > n)
            return -1;
        i += 2 + (((size_t)p[i + 2] << 8) | p[i + 3]);
        if (m != 0xDA)
            continue;
        for (;;) {                 /* entropy-coded data */
            const uint8_t *q = i < n ? (const uint8_t *)memchr(p + i, 0xFF,
                                                               n - i)
                                     : NULL;
            if (q == NULL || (size_t)(q - p) + 1 >= n) {
                i = n;             /* a stopped encoder: data to the end */
                break;
            }
            i = (size_t)(q - p);
            if (q[1] == 0x00 || (q[1] >= 0xD0 && q[1] <= 0xD7)) {
                i += 2;
                continue;
            }
            if (q[1] == 0xFF) {
                i += 1;
                continue;
            }
            break;
        }
        if (scan == k) {
            *end = i;
            return 0;
        }
        scan++;
        *start = i;
    }
    return -1;
}

int oc_jt_stitch(oc_jt *ctx, uint8_t **out, size_t *outsize, char *msg)
{
    size_t total = 0, hdr, s, e, o = 0, i;
    uint8_t *buf = NULL;
    int k, pass;
    long last_ri;
    msg[0] = '\0';
    *out = NULL;
    *outsize = 0;
    for (pass = 0; pass < 2; pass++) {
        last_ri = -1;
        for (k = 0; k < ctx->nscans; k++) {
            const oc_dst *d = k == 0 ? &ctx->out : &ctx->jobs[k].out;
            const uint8_t *p = d->buf;
            if (oc_scan_unit(p, d->used, 0, &hdr, &s, &e))
                return oc_fail(msg, "could not split a scan out of the "
                                    "progressive output");
            if (k == 0) {
                if (pass)
                    memcpy(buf + o, p, hdr);
                o += hdr;
            }
            /* Each encoder wrote its scan first, so libjpeg put a DRI
             * ahead of it. In one stream libjpeg writes a DRI only where
             * the interval changes from the scan before (restart_in_rows
             * gives each scan its own interval in MCUs), so keep exactly
             * those. */
            for (i = s; i < e;) {
                size_t len = p[i + 1] == 0xDA ? e - i
                    : 2 + (((size_t)p[i + 2] << 8) | p[i + 3]);
                int keep = 1;
                if (p[i + 1] == 0xDD && len >= 6) {
                    long ri = ((long)p[i + 4] << 8) | p[i + 5];
                    keep = ri != last_ri;
                    last_ri = ri;
                }
                if (keep) {
                    if (pass)
                        memcpy(buf + o, p + i, len);
                    o += len;
                }
                i += len;
            }
        }
        if (pass) {
            buf[o++] = 0xFF;
            buf[o++] = 0xD9;
        } else {
            total = o + 2;
            buf = (uint8_t *)malloc(total);
            if (buf == NULL)
                return OC_JT_MEMORY;
            o = 0;
        }
    }
    *out = buf;
    *outsize = total;
    return OC_JT_OK;
}

/* ------------------------------------------------------------------------ */

#define OC_STR2(x) #x
#define OC_STR(x) OC_STR2(x)

const char *oc_jt_version(void)
{
#ifdef LIBJPEG_TURBO_VERSION
    return "libjpeg_turbo " OC_STR(LIBJPEG_TURBO_VERSION);
#else
    return "libjpeg " OC_STR(JPEG_LIB_VERSION);
#endif
}
