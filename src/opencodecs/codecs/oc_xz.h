/* oc_xz.h: decode a complete .xz file held in memory into a buffer of
 * exactly its decompressed size, with liblzma.
 *
 * The size comes from the file's own index (lzma_file_info_decoder, in
 * liblzma 5.4 and later). Only a file that is exactly one stream is
 * taken: Python's lzma.decompress raises on stream padding after a
 * stream, and stops at padding between two streams returning the first
 * alone, so on those this would disagree with it. Both functions return
 * -1 for anything else (several streams, padding, the legacy .lzma
 * format, trailing garbage, truncation, a corrupt stream, an older
 * liblzma), and the caller then uses Python's lzma module, whose errors
 * and tolerances stay the reference. */
#ifndef OC_XZ_H
#define OC_XZ_H

#include <stddef.h>
#include <stdint.h>
#include <lzma.h>

/* The decompressed size of a one-stream .xz file, or -1. */
static inline int64_t oc_xz_uncompressed_size(const uint8_t *buf, size_t size)
{
#if LZMA_VERSION >= 50040002   /* 5.4.0: lzma_file_info_decoder */
    lzma_stream strm = LZMA_STREAM_INIT;
    lzma_index *idx = NULL;
    int64_t result = -1;
    if (lzma_file_info_decoder(&strm, &idx, UINT64_MAX, (uint64_t)size) != LZMA_OK)
        return -1;
    strm.next_in = buf;
    strm.avail_in = size;
    for (;;) {
        lzma_ret ret = lzma_code(&strm, LZMA_RUN);
        if (ret == LZMA_SEEK_NEEDED) {
            /* It reads the footer and index from the end, then works
             * back through the streams: point it where it asks. */
            if (strm.seek_pos > (uint64_t)size)
                break;
            strm.next_in = buf + strm.seek_pos;
            strm.avail_in = size - (size_t)strm.seek_pos;
            continue;
        }
        if (ret == LZMA_STREAM_END) {
            uint64_t n = lzma_index_uncompressed_size(idx);
            if (lzma_index_stream_count(idx) == 1 &&
                    n <= (uint64_t)INT64_MAX && n <= (uint64_t)SIZE_MAX)
                result = (int64_t)n;
            break;
        }
        if (ret != LZMA_OK || strm.avail_in == 0)
            break;   /* an error, or it wants input past the end */
    }
    lzma_end(&strm);
    if (idx != NULL)
        lzma_index_end(idx, NULL);
    return result;
#else
    (void)buf;
    (void)size;
    return -1;
#endif
}

/* Decode buf, one stream that must fill it exactly, into
 * out[0:out_size], checks verified as Python's lzma does. Returns the
 * bytes written, or -1. */
static inline int64_t oc_xz_decode(const uint8_t *buf, size_t size,
                                   uint8_t *out, size_t out_size)
{
    lzma_stream strm = LZMA_STREAM_INIT;
    lzma_ret ret;
    int64_t result = -1;
    if (lzma_stream_decoder(&strm, UINT64_MAX, 0) != LZMA_OK)
        return -1;
    strm.next_in = buf;
    strm.avail_in = size;
    strm.next_out = out;
    strm.avail_out = out_size;
    /* With the output full it still reads the index and footer; a call
     * that can make no progress returns LZMA_BUF_ERROR, ending the loop. */
    do {
        ret = lzma_code(&strm, LZMA_FINISH);
    } while (ret == LZMA_OK);
    if (ret == LZMA_STREAM_END && strm.avail_in == 0)
        result = (int64_t)(out_size - strm.avail_out);
    lzma_end(&strm);
    return result;
}

static inline const char *oc_xz_version(void)
{
    return lzma_version_string();
}

#endif
