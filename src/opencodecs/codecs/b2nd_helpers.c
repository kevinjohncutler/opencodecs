/* Implementation of oc_b2nd_helpers — see b2nd_helpers.h. */

#include <stdlib.h>
#include <string.h>

#include "blosc2.h"
#include "b2nd.h"
#include "b2nd_helpers.h"
#include "blosc2_guard.h"


/* Map compressor name to blosc2 compcode. -1 = unknown -> default. */
static int oc_compcode_from_name(const char* name) {
    if (name == NULL) return -1;
    int code = blosc2_compname_to_compcode(name);
    return oc_blosc2_codec_built_in(code) ? code : -1;
}


/* blosc2 needs blosc2_init() called once before any frame I/O backend
 * registration is available. The library is reference-counted internally,
 * so calling more than once is safe — but we still gate to avoid the
 * tiny atomic overhead. blosc2_destroy() is intentionally NOT paired
 * here: we rely on Python's process-lifetime cleanup. */
static int oc_blosc2_initialized = 0;

static void oc_ensure_blosc2_init(void) {
    if (!oc_blosc2_initialized) {
        blosc2_init();
        oc_blosc2_initialized = 1;
    }
}


/* ---- What a frame may name, checked before c-blosc2 decompresses it ---- */

static int64_t oc_big_endian(const uint8_t* p, int bytes) {
    uint64_t v = 0;
    for (int i = 0; i < bytes; i++) v = v << 8 | p[i];
    return bytes == 4 ? (int64_t)(int32_t)(uint32_t)v : (int64_t)v;
}


static int64_t oc_little_endian(const uint8_t* p, int bytes) {
    uint64_t v = 0;
    for (int i = bytes - 1; i >= 0; i--) v = v << 8 | p[i];
    return bytes == 4 ? (int64_t)(int32_t)(uint32_t)v : (int64_t)v;
}


/* The chunks of one frame and how to read them. */
typedef struct {
    const uint8_t* frame;  /* a frame in memory, */
    int64_t len;           /* and its size; */
    blosc2_io_cb* io;      /* or a frame in a file, */
    void* file;            /* NULL when it is a folder with a file per chunk */
    int64_t start;         /* where offset 0 is */
    int64_t index;         /* where the chunk index is, 0 without chunks */
    int64_t* offsets;      /* the index, once a box of many chunks needed it */
    uint8_t* checked;      /* a flag per chunk, for a frame that stays open */
} oc_chunks;


static int oc_read_at(const oc_chunks* c, int64_t at, uint8_t* dest, int64_t n) {
    if (at < 0) return BLOSC2_ERROR_INVALID_HEADER;
    if (c->frame != NULL) {
        if (n > c->len || at > c->len - n) return BLOSC2_ERROR_INVALID_HEADER;
        memcpy(dest, c->frame + at, (size_t)n);
        return 0;
    }
    void* p = dest;
    return c->io->read(&p, 1, n, at, c->file) == n ? 0 : BLOSC2_ERROR_FILE_READ;
}


/* The index has to be what c-blosc2 writes: 8-byte items, shuffled or not,
 * from a compiled-in codec. The library reads single items of it as well as
 * all of it at once, and a header with another item width, a delta filter,
 * or a repeated value of another size gives the two different offsets, so a
 * frame could show this check other chunks than the ones it decodes. */
static int oc_check_index(const uint8_t* h) {
    int special = (h[31] >> 4) & 7;
    if (oc_blosc2_foreign(h, OC_BLOSC2_HEADER)) return OC_B2ND_FOREIGN;
    if (!oc_blosc2_long_header(h, OC_BLOSC2_HEADER) || h[2] >> 5 >= OC_BLOSC2_UDCODEC
        || h[3] != sizeof(int64_t) || h[30] != 0 || (h[31] & 0x88) != 0
        || !(special == 0 || special == BLOSC2_SPECIAL_ZERO
             || (special == BLOSC2_SPECIAL_VALUE
                 && oc_little_endian(h + 12, 4) == OC_BLOSC2_HEADER + 8)))
        return BLOSC2_ERROR_INVALID_HEADER;
    for (int i = 0; i < (h[0] == OC_BLOSC2_FORMAT_ALPHA ? 5 : 6); i++) {
        if (h[16 + i] > BLOSC_BITSHUFFLE) return BLOSC2_ERROR_INVALID_HEADER;
    }
    return 0;
}


/* Find the index and check it. Opening a frame decompresses its index, so
 * this comes before the library sees the frame. The fields are those of
 * README_CFRAME_FORMAT.rst: header_size at 11, uncompressed_size at 30,
 * and compressed_size at 39. */
static int oc_check_frame(oc_chunks* c, bool folder) {
    uint8_t h[87];
    int rc = oc_read_at(c, 0, h, sizeof(h));
    if (rc != 0) return rc;
    int64_t cbytes = oc_big_endian(h + 39, 8);
    c->start = oc_big_endian(h + 11, 4);
    if (oc_big_endian(h + 30, 8) <= 0) return 0;
    if (c->start < (int64_t)sizeof(h) || cbytes < 0 || cbytes > INT64_MAX - c->start)
        return BLOSC2_ERROR_INVALID_HEADER;
    c->index = folder ? c->start : c->start + cbytes;
    rc = oc_read_at(c, c->index, h, OC_BLOSC2_HEADER);
    return rc != 0 ? rc : oc_check_index(h);
}


static int oc_check_memory(oc_chunks* c, const void* cframe, int64_t len) {
    memset(c, 0, sizeof(*c));
    c->frame = (const uint8_t*)cframe;
    c->len = len;
    return oc_check_frame(c, false);
}


/* The offsets of all n chunks. */
static int oc_read_offsets(oc_chunks* c, int64_t n) {
    uint8_t h[OC_BLOSC2_HEADER];
    int rc = oc_read_at(c, c->index, h, sizeof(h));
    if (rc == 0) rc = oc_check_index(h);
    if (rc != 0) return rc;
    int64_t cbytes = oc_little_endian(h + 12, 4);
    if (cbytes < OC_BLOSC2_HEADER || n > INT32_MAX / 8
        || oc_little_endian(h + 4, 4) != n * 8)
        return BLOSC2_ERROR_INVALID_HEADER;
    if (c->frame != NULL && c->index > c->len - cbytes) return BLOSC2_ERROR_INVALID_HEADER;
    int64_t* offsets = (int64_t*)malloc((size_t)n * 8);
    uint8_t* buffer = c->frame == NULL ? (uint8_t*)malloc((size_t)cbytes) : NULL;
    blosc2_dparams dparams = BLOSC2_DPARAMS_DEFAULTS;
    blosc2_context* dctx = blosc2_create_dctx(dparams);
    rc = BLOSC2_ERROR_MEMORY_ALLOC;
    if (offsets != NULL && dctx != NULL && (c->frame != NULL || buffer != NULL)) {
        rc = buffer != NULL ? oc_read_at(c, c->index, buffer, cbytes) : 0;
        /* The file may have changed since its header was read. */
        if (rc == 0 && buffer != NULL && memcmp(buffer, h, sizeof(h)) != 0)
            rc = BLOSC2_ERROR_INVALID_HEADER;
        if (rc == 0 && blosc2_decompress_ctx(
                dctx, buffer != NULL ? buffer : c->frame + c->index, (int32_t)cbytes,
                offsets, (int32_t)(n * 8)) != n * 8)
            rc = BLOSC2_ERROR_DATA;
    }
    if (dctx != NULL) blosc2_free_ctx(dctx);
    free(buffer);
    if (rc == 0) c->offsets = offsets;
    else free(offsets);
    return rc;
}


/* A chunk's header: n bytes at h. */
static int oc_check_header(const uint8_t* h, size_t n) {
    return oc_blosc2_foreign(h, n) ? OC_B2ND_FOREIGN
        : oc_blosc2_hollow(h, n) ? BLOSC2_ERROR_INVALID_HEADER : 0;
}


/* Chunk n, before anything decompresses it. */
static int oc_check_chunk(const oc_chunks* c, blosc2_schunk* sc, int64_t n) {
    int rc;
    if (n < 0 || n >= sc->nchunks) return BLOSC2_ERROR_INVALID_PARAM;
    if (c->checked != NULL && c->checked[n]) return 0;
    if (c->offsets != NULL) {
        uint8_t h[OC_BLOSC2_HEADER];
        /* A chunk of one repeated value is only a (negative) offset. */
        rc = c->offsets[n] < 0 ? 0
            : c->offsets[n] > INT64_MAX - c->start ? BLOSC2_ERROR_INVALID_HEADER
            : oc_read_at(c, c->start + c->offsets[n], h, sizeof(h));
        if (rc == 0 && c->offsets[n] >= 0) rc = oc_check_header(h, sizeof(h));
    } else {
        uint8_t* chunk = NULL;
        bool needs_free = false;
        rc = blosc2_schunk_get_lazychunk(sc, n, &chunk, &needs_free);
        if (rc >= 0) rc = oc_check_header(chunk, (size_t)rc);
        if (needs_free) free(chunk);
    }
    if (rc == 0 && c->checked != NULL) c->checked[n] = 1;
    return rc;
}


/* The chunks that the box from start to stop touches. */
static int oc_check_box(oc_chunks* c, const b2nd_array_t* array,
                        const int64_t* start, const int64_t* stop) {
    int64_t at[B2ND_MAX_DIM], first[B2ND_MAX_DIM], last[B2ND_MAX_DIM];
    int ndim = array->ndim;
    int64_t count = 1;
    for (int i = 0; i < ndim; i++) {
        if (stop[i] <= start[i]) return 0;
        at[i] = first[i] = start[i] / array->chunkshape[i];
        last[i] = (stop[i] - 1) / array->chunkshape[i];
        if (count <= array->sc->nchunks) count *= last[i] - first[i] + 1;
    }
    /* The library decompresses a block of the index for each chunk it is
     * asked for, and reads more than the header of one in a file. */
    if (count > 8 && c->offsets == NULL && (c->frame != NULL || c->file != NULL)) {
        int rc = oc_read_offsets(c, array->sc->nchunks);
        if (rc != 0) return rc;
    }
    for (;;) {
        int64_t n = 0;
        for (int i = 0; i < ndim; i++)
            n = n * (array->extshape[i] / array->chunkshape[i]) + at[i];
        int rc = oc_check_chunk(c, array->sc, n);
        if (rc != 0) return rc;
        int i = ndim - 1;
        while (i >= 0 && at[i] == last[i]) {
            at[i] = first[i];
            i--;
        }
        if (i < 0) return 0;
        at[i]++;
    }
}


static int oc_check_array(oc_chunks* c, const b2nd_array_t* array) {
    int64_t start[B2ND_MAX_DIM] = {0};
    return oc_check_box(c, array, start, array->shape);
}


int oc_b2nd_encode(
    const void* data,
    int64_t data_size,
    int8_t ndim,
    const int64_t* shape,
    int32_t itemsize,
    const char* dtype_str,
    int level,
    const char* compressor,
    int do_bitshuffle,
    uint8_t** out_cframe,
    int64_t* out_cframe_len,
    const char* urlpath
) {
    if (ndim < 1 || ndim > OC_B2ND_MAX_DIM) return -1;
    if (data == NULL || shape == NULL) return -1;
    if (out_cframe == NULL || out_cframe_len == NULL) return -1;

    oc_ensure_blosc2_init();

    /* Choose chunk shape == full array (single-chunk) for simplicity.
     * b2nd internally splits chunks into blocks; we keep the array as
     * one chunk with a default block shape derived per-dimension. */
    int32_t chunkshape[OC_B2ND_MAX_DIM] = {0};
    int32_t blockshape[OC_B2ND_MAX_DIM] = {0};
    for (int i = 0; i < ndim; i++) {
        if (shape[i] > INT32_MAX) return -1;
        chunkshape[i] = (int32_t)shape[i];
    }

    /* Pick a block shape: split the FIRST dim only, leave the rest
     * matching the chunk. Aim for ~256 KB blocks to balance throughput
     * vs random-access granularity. */
    int64_t bytes_per_row = (int64_t)itemsize;
    for (int i = 1; i < ndim; i++) bytes_per_row *= shape[i];
    int64_t target_block_bytes = 256 * 1024;
    int64_t rows_per_block = bytes_per_row > 0
        ? target_block_bytes / bytes_per_row : shape[0];
    if (rows_per_block < 1) rows_per_block = 1;
    if (rows_per_block > shape[0]) rows_per_block = shape[0];
    blockshape[0] = (int32_t)rows_per_block;
    for (int i = 1; i < ndim; i++) blockshape[i] = (int32_t)shape[i];

    blosc2_cparams cparams = BLOSC2_CPARAMS_DEFAULTS;
    cparams.typesize = itemsize;
    if (level >= 0 && level <= 9) cparams.clevel = level;
    if (compressor != NULL) {
        int code = oc_compcode_from_name(compressor);
        if (code < 0) return -2;  /* unknown compressor */
        cparams.compcode = (uint8_t)code;
    }
    /* Filter pipeline: shuffle / bitshuffle / no shuffle.
     * BLOSC2_CPARAMS_DEFAULTS sets filters[5] = BLOSC_SHUFFLE; override here. */
    for (int i = 0; i < BLOSC2_MAX_FILTERS; i++) cparams.filters[i] = 0;
    if (do_bitshuffle == 1) {
        cparams.filters[BLOSC2_MAX_FILTERS - 1] = BLOSC_BITSHUFFLE;
    } else if (do_bitshuffle == 0) {
        cparams.filters[BLOSC2_MAX_FILTERS - 1] = BLOSC_SHUFFLE;
    }
    /* do_bitshuffle == -1: no shuffle */

    blosc2_dparams dparams = BLOSC2_DPARAMS_DEFAULTS;
    /* dparams.typesize was added in c-blosc2 3.x. The chunk schema carries
     * its own typesize, so we don't need to set it here for decompression
     * to work. Skip it for compat with system blosc2 2.x. */

    /* Use the default (non-contiguous in-memory) storage. b2nd_to_cframe
     * still serializes a non-contiguous schunk into a contiguous bytes
     * buffer — that's what we want for a portable cframe payload. */
    blosc2_storage storage = BLOSC2_STORAGE_DEFAULTS;
    storage.cparams = &cparams;
    storage.dparams = &dparams;
    if (urlpath != NULL) {
        storage.urlpath = (char*)urlpath;
        storage.contiguous = true;
    }

    b2nd_context_t* ctx = b2nd_create_ctx(
        &storage,
        ndim,
        shape,
        chunkshape,
        blockshape,
        dtype_str,         /* may be NULL */
        DTYPE_NUMPY_FORMAT,
        NULL, 0
    );
    if (ctx == NULL) return -3;

    b2nd_array_t* array = NULL;
    int rc = b2nd_from_cbuffer(ctx, &array, data, data_size);
    if (rc != BLOSC2_ERROR_SUCCESS) {
        b2nd_free_ctx(ctx);
        return rc;
    }

    if (urlpath != NULL) {
        b2nd_free(array);
        b2nd_free_ctx(ctx);
        *out_cframe = NULL;
        *out_cframe_len = 0;
        return 0;
    }

    uint8_t* cframe = NULL;
    int64_t cframe_len = 0;
    bool needs_free = false;
    rc = b2nd_to_cframe(array, &cframe, &cframe_len, &needs_free);
    if (rc != BLOSC2_ERROR_SUCCESS) {
        b2nd_free(array);
        b2nd_free_ctx(ctx);
        return rc;
    }

    if (needs_free) {
        /* Caller will free the returned buffer. */
        *out_cframe = cframe;
    } else {
        /* b2nd may return a buffer it owns internally — copy so the
         * caller has a clean owned buffer regardless. */
        uint8_t* copy = (uint8_t*)malloc((size_t)cframe_len);
        if (copy == NULL) {
            b2nd_free(array);
            b2nd_free_ctx(ctx);
            return -4;
        }
        memcpy(copy, cframe, (size_t)cframe_len);
        *out_cframe = copy;
    }
    *out_cframe_len = cframe_len;

    b2nd_free(array);
    b2nd_free_ctx(ctx);
    return 0;
}


int oc_b2nd_inspect(
    const void* cframe,
    int64_t cframe_len,
    int8_t* out_ndim,
    int64_t* out_shape,
    int32_t* out_itemsize,
    char** out_dtype,
    void** handle
) {
    if (cframe == NULL || handle == NULL) return -1;
    oc_ensure_blosc2_init();
    b2nd_array_t* array = NULL;
    oc_chunks chunks;
    int rc = oc_check_memory(&chunks, cframe, cframe_len);
    if (rc == 0) rc = b2nd_from_cframe((uint8_t*)cframe, cframe_len, false, &array);
    if (rc != BLOSC2_ERROR_SUCCESS) {
        *handle = NULL;
        return rc;
    }
    /* blosc2 itself reads up to B2ND_MAX_DIM (16) dimensions. */
    if (array->ndim < 0 || array->ndim > OC_B2ND_MAX_DIM) {
        b2nd_free(array);
        *handle = NULL;
        return BLOSC2_ERROR_INVALID_PARAM;
    }
    if (out_ndim) *out_ndim = array->ndim;
    if (out_shape) {
        for (int i = 0; i < array->ndim && i < OC_B2ND_MAX_DIM; i++) {
            out_shape[i] = array->shape[i];
        }
    }
    if (out_itemsize) {
        if (array->sc != NULL) {
            blosc2_cparams* cparams = NULL;
            blosc2_schunk_get_cparams(array->sc, &cparams);
            *out_itemsize = cparams ? cparams->typesize : 1;
            if (cparams) free(cparams);
        } else {
            *out_itemsize = 1;
        }
    }
    if (out_dtype) *out_dtype = array->dtype;
    *handle = (void*)array;
    return 0;
}


void oc_b2nd_release(void* handle) {
    if (handle == NULL) return;
    b2nd_free((b2nd_array_t*)handle);
}


/* Point the loaded array's decompression context at n threads.
 *
 * b2nd_from_cframe rebuilds the schunk with the dparams the frame was
 * written with, so the thread count has to be applied afterwards. Set
 * on the schunk's own context rather than through
 * blosc2_set_nthreads(), which is process-global and would change the
 * setting for every other user in the process. */
static void oc_b2nd_set_nthreads(b2nd_array_t* array, int nthreads) {
    if (array == NULL || array->sc == NULL || nthreads < 1) return;
    blosc2_free_ctx(array->sc->dctx);
    blosc2_dparams dparams;
    memcpy(&dparams, array->sc->storage->dparams, sizeof(blosc2_dparams));
    dparams.nthreads = (int16_t)nthreads;
    array->sc->storage->dparams->nthreads = (int16_t)nthreads;
    array->sc->dctx = blosc2_create_dctx(dparams);
}

/* An open stored array: the library's handle, and the checks of its chunks. */
typedef struct {
    b2nd_array_t* array;
    oc_chunks chunks;
} oc_reader;


void oc_b2nd_close(void* handle) {
    oc_reader* reader = (oc_reader*)handle;
    if (reader == NULL) return;
    b2nd_free(reader->array);
    if (reader->chunks.file != NULL) reader->chunks.io->close(reader->chunks.file);
    free(reader->chunks.offsets);
    free(reader->chunks.checked);
    free(reader);
}


int oc_b2nd_open(const char* path, const char* index, int8_t* ndim,
                 int64_t* shape, char** dtype, int32_t* itemsize, void** handle) {
    oc_ensure_blosc2_init();
    oc_reader* reader = (oc_reader*)calloc(1, sizeof(oc_reader));
    if (reader == NULL) return BLOSC2_ERROR_MEMORY_ALLOC;
    oc_chunks* c = &reader->chunks;
    b2nd_array_t* array = NULL;
    c->io = blosc2_get_io_cb(BLOSC2_IO_FILESYSTEM);
    if (c->io != NULL) c->file = c->io->open(index != NULL ? index : path, "rb", NULL);
    int rc = c->file == NULL ? BLOSC2_ERROR_FILE_OPEN : oc_check_frame(c, index != NULL);
    if (index != NULL && c->file != NULL) {
        c->io->close(c->file);
        c->file = NULL;
    }
    if (rc == 0) rc = b2nd_open(path, &reader->array);
    if (rc == 0) {
        array = reader->array;
        if (array->ndim < 0 || array->ndim > OC_B2ND_MAX_DIM) rc = BLOSC2_ERROR_INVALID_PARAM;
        /* Without the flags every read checks its chunks again. */
        else c->checked = (uint8_t*)calloc((size_t)(array->sc->nchunks + 1), 1);
    }
    if (rc != 0) {
        oc_b2nd_close(reader);
        return rc;
    }
    *handle = reader;
    *ndim = array->ndim;
    for (int i = 0; i < array->ndim; ++i) shape[i] = array->shape[i];
    *dtype = array->dtype;
    *itemsize = array->sc->typesize;
    return 0;
}

int oc_b2nd_read_slice(void* handle, const int64_t* start,
                       const int64_t* stop, void* dest, int64_t size,
                       int nthreads) {
    oc_reader* reader = (oc_reader*)handle;
    b2nd_array_t* array = reader == NULL ? NULL : reader->array;
    if (array == NULL || array->sc == NULL || dest == NULL) return -1;
    int64_t buffershape[OC_B2ND_MAX_DIM];
    for (int i = 0; i < array->ndim; ++i) {
        if (start[i] < 0 || stop[i] > array->shape[i] || start[i] > stop[i])
            return -1;
        buffershape[i] = stop[i] - start[i];
    }
    if (array->sc->storage->dparams->nthreads != nthreads)
        oc_b2nd_set_nthreads(array, nthreads);
    if (array->sc->dctx == NULL) return -1;
    int rc = oc_check_box(&reader->chunks, array, start, stop);
    if (rc != 0) return rc;
    return b2nd_get_slice_cbuffer(array, start, stop, dest, buffershape, size);
}

int oc_b2nd_decode(
    const void* cframe,
    int64_t cframe_len,
    void* dest_buffer,
    int64_t dest_buffer_size,
    int nthreads
) {
    if (cframe == NULL || dest_buffer == NULL) return -1;
    oc_ensure_blosc2_init();
    b2nd_array_t* array = NULL;
    oc_chunks chunks;
    int rc = oc_check_memory(&chunks, cframe, cframe_len);
    if (rc == 0) rc = b2nd_from_cframe((uint8_t*)cframe, cframe_len, false, &array);
    if (rc != BLOSC2_ERROR_SUCCESS) return rc;

    if (nthreads > 1) oc_b2nd_set_nthreads(array, nthreads);
    rc = oc_check_array(&chunks, array);
    if (rc == 0) rc = b2nd_to_cbuffer(array, dest_buffer, dest_buffer_size);
    free(chunks.offsets);
    b2nd_free(array);
    return rc;
}

int oc_b2nd_decode_slice(
    const void* cframe,
    int64_t cframe_len,
    const int64_t* start,
    const int64_t* stop,
    void* dest_buffer,
    int64_t dest_buffer_size,
    int nthreads
) {
    if (cframe == NULL || dest_buffer == NULL ||
        start == NULL || stop == NULL) {
        return -1;
    }
    oc_ensure_blosc2_init();
    b2nd_array_t* array = NULL;
    oc_chunks chunks;
    int rc = oc_check_memory(&chunks, cframe, cframe_len);
    if (rc == 0) rc = b2nd_from_cframe((uint8_t*)cframe, cframe_len, false, &array);
    if (rc != BLOSC2_ERROR_SUCCESS) return rc;

    /* The destination is contiguous in the slice's own shape, which is
     * what b2nd_get_slice_cbuffer wants as `buffershape`. */
    int64_t buffershape[OC_B2ND_MAX_DIM];
    for (int8_t i = 0; i < array->ndim; ++i) {
        if (start[i] < 0 || stop[i] > array->shape[i] || start[i] > stop[i]) {
            b2nd_free(array);
            return -1;
        }
        buffershape[i] = stop[i] - start[i];
    }

    if (nthreads > 1) oc_b2nd_set_nthreads(array, nthreads);
    rc = oc_check_box(&chunks, array, start, stop);
    if (rc == 0) rc = b2nd_get_slice_cbuffer(array, start, stop, dest_buffer,
                                             buffershape, dest_buffer_size);
    free(chunks.offsets);
    b2nd_free(array);
    return rc;
}
