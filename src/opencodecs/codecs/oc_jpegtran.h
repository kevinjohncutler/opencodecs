/* oc_jpegtran.h: lossless JPEG transcode, crop and mosaic in the DCT
 * domain, and joining JPEG pieces without touching the entropy-coded data.
 *
 * Written for opencodecs against the libjpeg coefficient API
 * (jpeg_read_coefficients / jpeg_write_coefficients). The work is split
 * so the expensive part, entropy-decoding each input tile, can run on
 * several threads at once: oc_jt_open() reads one tile's header and sets
 * up the output, oc_jt_fill() decodes one tile into its place in the
 * output coefficient arrays and is safe to call concurrently for
 * different tiles, and oc_jt_finish() entropy-codes the result.
 */
#ifndef OC_JPEGTRAN_H
#define OC_JPEGTRAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes. Python maps VALUE to ValueError, LIBJPEG to JpegError
 * and MEMORY to MemoryError. */
#define OC_JT_OK 0
#define OC_JT_VALUE -1
#define OC_JT_LIBJPEG -2
#define OC_JT_MEMORY -3

#define OC_JT_MSG_LEN 256

/* Marker copy modes. */
#define OC_JT_COPY_NONE 0
#define OC_JT_COPY_COMMENTS 1
#define OC_JT_COPY_ICC 2
#define OC_JT_COPY_ALL 3

typedef struct oc_jt_piece {
    const uint8_t *data;   /* NULL or size 0: a missing tile */
    size_t size;
} oc_jt_piece;

typedef struct oc_jt_input {
    const oc_jt_piece *tiles;  /* rows * cols, row-major */
    int rows, cols;
    const uint8_t *tables;     /* tables-only stream (TIFF JPEGTables) */
    size_t tables_size;
    const uint8_t *header;     /* SOI through SOS; tiles are then entropy-
                                  coded data only */
    size_t header_size;
    int colorspace;            /* J_COLOR_SPACE override, or 0 */
} oc_jt_input;

typedef struct oc_jt_options {
    int has_crop;
    long crop_top, crop_left, crop_height, crop_width;  /* 0: to the end */
    int optimize;      /* -1 library default, 0 off, 1 on */
    int progressive;   /* 1 progressive, else sequential */
    int arithmetic;    /* 1 arithmetic coding */
    int restart;       /* restart interval in MCU rows, if > 0 */
    int grayscale;     /* keep only the luminance of a YCbCr image */
    int copy;          /* OC_JT_COPY_* */
    int threads;       /* the caller runs decoding and scans on threads */
} oc_jt_options;

typedef struct oc_jt oc_jt;

/* Read the first present tile's header, check the tile grid, set up the
 * output and decide which tiles need decoding. On success *ctx owns
 * everything and must be passed to oc_jt_close. */
int oc_jt_open(const oc_jt_input *input, const oc_jt_options *options,
               oc_jt **ctx, char *msg);

/* Whether oc_jt_decode must run (one input stream), and whether a fill
 * or decode on any thread has failed. */
int oc_jt_needs_decode(const oc_jt *ctx);
int oc_jt_failed(oc_jt *ctx);

/* Entropy-decode the one input stream. May run on another thread while
 * oc_jt_finish encodes the rows it has finished. */
int oc_jt_decode(oc_jt *ctx, char *msg);

/* Number of tiles oc_jt_fill must be called for, and their indices. */
int oc_jt_tile_count(const oc_jt *ctx);
int oc_jt_tile_index(const oc_jt *ctx, int i);

/* Decode tile `index` into the output. Thread-safe for distinct tiles,
 * and may run while oc_jt_finish encodes the tile rows already done. */
int oc_jt_fill(oc_jt *ctx, int index, char *msg);

/* Progressive output, one scan per thread (options.threads): after the
 * decoding has been started, oc_jt_prepare_scans returns the number of
 * scans (0: use oc_jt_finish instead). oc_jt_encode_scan(k) then runs for
 * each k, on any threads and while decoding continues, and oc_jt_stitch
 * joins the scans; *out is malloc'ed. */
int oc_jt_prepare_scans(oc_jt *ctx, char *msg);
int oc_jt_encode_scan(oc_jt *ctx, int k, char *msg);
int oc_jt_stitch(oc_jt *ctx, uint8_t **out, size_t *outsize, char *msg);

/* Entropy-code the output, waiting for rows still being decoded. *out is
 * malloc'ed; free it with free(). Every oc_jt_decode or oc_jt_fill call
 * must have returned before oc_jt_close. */
int oc_jt_finish(oc_jt *ctx, uint8_t **out, size_t *outsize, char *msg);

void oc_jt_close(oc_jt *ctx);

/* Returns `size` writable bytes for the result, or NULL. */
typedef uint8_t *(*oc_jt_alloc)(void *ctx, size_t size);

/* Join a header, a tables-only stream and entropy-coded pieces into one
 * stream without decoding them. Plans the result, asks `alloc` for
 * exactly its size, and writes it there. Returns the size, or a negative
 * OC_JT_* code with msg set. */
long long oc_jt_merge(const oc_jt_input *input, oc_jt_alloc alloc,
                      void *actx, char *msg);

/* The libjpeg this was compiled against, as imagecodecs.jpeg_version()
 * names it before the slash: "libjpeg_turbo 3.2.1". */
const char *oc_jt_version(void);

#ifdef __cplusplus
}
#endif

#endif
