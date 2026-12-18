/* oc_bzip2.c: decode one complete .bz2 stream held in memory.
 *
 * The bzip2 here is 1.0.8 from 3rdparty/bzip2, compiled into the
 * extension with BZ_NO_STDIO: no file API, and bz_internal_error below
 * in place of a message and exit().
 *
 * A .bz2 file does not record its decompressed size, so the output
 * starts at four times the input and doubles when it fills. Only a
 * buffer that is exactly one stream is decoded: Python's bz2 module
 * also decodes streams that follow each other, and has its own rules
 * for what may follow the last one, so for everything but one whole
 * stream the caller uses Python's bz2, whose results and errors stay
 * the reference. */
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "bzlib.h"
#include "oc_bzip2.h"

/* With BZ_NO_STDIO, bzip2 calls this when one of its internal consistency
 * checks (AssertH) fails, and then carries on; without it, bzip2 prints a
 * message and calls exit(). The checks a decode can reach are the default
 * case of BZ2_decompress's state machine and the lines after its switch
 * and BZ2_bzDecompress's loop, all unreachable for any input: corrupt
 * data comes back as BZ_DATA_ERROR, which the decode below reports. So
 * this does nothing; it exists because bzip2 requires it. */
void bz_internal_error(int errcode)
{
    (void)errcode;
}

int64_t oc_bzip2_decode(const uint8_t *buf, size_t size, uint8_t **out)
{
    bz_stream s;
    uint8_t *dst, *grown;
    size_t cap, done = 0, fed = 0;
    int ret;

    *out = NULL;
    if (size == 0 || size > SIZE_MAX / 4 || size > (size_t)INT64_MAX / 4)
        return -1;
    cap = size * 4;
    if (cap < 65536)
        cap = 65536;
    dst = (uint8_t *)malloc(cap);
    if (dst == NULL)
        return -1;
    memset(&s, 0, sizeof s);
    if (BZ2_bzDecompressInit(&s, 0, 0) != BZ_OK) {
        free(dst);
        return -1;
    }
    for (;;) {
        size_t room;
        unsigned int out_chunk;
        /* bz_stream counts in unsigned int: feed and drain in pieces. */
        if (s.avail_in == 0 && fed < size) {
            size_t left = size - fed;
            s.next_in = (char *)(buf + fed);
            s.avail_in = left > UINT_MAX ? UINT_MAX : (unsigned int)left;
            fed += s.avail_in;
        }
        if (done == cap) {
            size_t ncap = cap > SIZE_MAX / 2 ? SIZE_MAX : cap * 2;
            if (ncap == cap || ncap > (size_t)INT64_MAX)
                goto fail;
            grown = (uint8_t *)realloc(dst, ncap);
            if (grown == NULL)
                goto fail;
            dst = grown;
            cap = ncap;
        }
        room = cap - done;
        out_chunk = room > UINT_MAX ? UINT_MAX : (unsigned int)room;
        s.next_out = (char *)(dst + done);
        s.avail_out = out_chunk;
        ret = BZ2_bzDecompress(&s);
        done += out_chunk - s.avail_out;
        if (ret == BZ_STREAM_END)
            break;
        if (ret != BZ_OK)
            goto fail;
        /* All input taken and room left: the stream is cut short. */
        if (s.avail_in == 0 && fed == size && s.avail_out > 0)
            goto fail;
    }
    /* Anything after the stream is for Python's bz2 to judge. */
    if (s.avail_in != 0 || fed != size)
        goto fail;
    BZ2_bzDecompressEnd(&s);
    *out = dst;
    return (int64_t)done;
fail:
    BZ2_bzDecompressEnd(&s);
    free(dst);
    return -1;
}

const char *oc_bzip2_version(void)
{
    return BZ2_bzlibVersion();
}
