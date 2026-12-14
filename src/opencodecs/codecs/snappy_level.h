/* snappy_level.h -- compression levels where the linked snappy has them.
 *
 * snappy 1.2 added a second compression level (slower, smaller output)
 * and snappy-c.h exposes it from 1.2.2 on as snappy_compress_with_level,
 * with SNAPPY_MIN/MAX_COMPRESSION_LEVEL. Distribution packages are often
 * older, so without those macros this reports one level and compresses
 * at it.
 */
#ifndef OC_SNAPPY_LEVEL_H
#define OC_SNAPPY_LEVEL_H

#include "snappy-c.h"

#ifdef SNAPPY_MAX_COMPRESSION_LEVEL
#define OC_SNAPPY_MIN_LEVEL SNAPPY_MIN_COMPRESSION_LEVEL
#define OC_SNAPPY_MAX_LEVEL SNAPPY_MAX_COMPRESSION_LEVEL
static inline snappy_status oc_snappy_compress_level(
    const char* input, size_t input_length, int level,
    char* compressed, size_t* compressed_length)
{
    return snappy_compress_with_level(input, input_length, level,
                                      compressed, compressed_length);
}
#else
#define OC_SNAPPY_MIN_LEVEL 1
#define OC_SNAPPY_MAX_LEVEL 1
static inline snappy_status oc_snappy_compress_level(
    const char* input, size_t input_length, int level,
    char* compressed, size_t* compressed_length)
{
    (void)level;
    return snappy_compress(input, input_length, compressed, compressed_length);
}
#endif

#endif
