/* oc_bzip2.h: decode one complete .bz2 stream held in memory, with the
 * bzip2 1.0.8 compiled into the extension from 3rdparty/bzip2. See
 * oc_bzip2.c. */
#ifndef OC_BZIP2_H
#define OC_BZIP2_H

#include <stddef.h>
#include <stdint.h>

/* Decode buf, which must be exactly one bzip2 stream, into a buffer this
 * allocates. Returns the decompressed size with *out set (release it
 * with free()), or -1 with *out NULL for anything else: several streams,
 * data after the stream, a truncated or corrupt stream, or no memory. */
int64_t oc_bzip2_decode(const uint8_t *buf, size_t size, uint8_t **out);

/* The compiled-in bzip2's version string. */
const char *oc_bzip2_version(void);

#endif
