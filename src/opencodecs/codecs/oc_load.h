/* oc_load.h: eight bytes as a big- or little-endian 64-bit integer, in
 * one load.
 *
 * A memcpy into a uint64_t, and a byte swap where the host's order
 * differs. The portable alternative, an OR of eight shifted bytes, GCC
 * and Clang turn into the same load and swap, but MSVC keeps as eight
 * byte loads: packed-integer decode, one such load per sample, ran at
 * 0.59x imagecodecs' speed on Windows that way, against 2.2x on Apple
 * Clang, and the TIFF LZW decoder's bit-buffer refills cost it 14%. */
#ifndef OC_LOAD_H
#define OC_LOAD_H

#include <stdint.h>
#include <string.h>

#if defined(__has_builtin)
#  if __has_builtin(__builtin_bswap64)
#    define OC_LOAD_BSWAP64(x) __builtin_bswap64(x)
#  endif
#endif
#if !defined(OC_LOAD_BSWAP64) && defined(__GNUC__)
#  define OC_LOAD_BSWAP64(x) __builtin_bswap64(x)
#endif
#if !defined(OC_LOAD_BSWAP64) && defined(_MSC_VER)
#  include <stdlib.h>
#  define OC_LOAD_BSWAP64(x) _byteswap_uint64(x)
#endif

static inline uint64_t oc_load_be64(const uint8_t *p)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
#elif defined(OC_LOAD_BSWAP64)
    uint64_t v;
    memcpy(&v, p, 8);
    return OC_LOAD_BSWAP64(v);
#else
    return ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) |
           ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32) |
           ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16) |
           ((uint64_t)p[6] << 8) | (uint64_t)p[7];
#endif
}

static inline uint64_t oc_load_le64(const uint8_t *p)
{
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#  if defined(OC_LOAD_BSWAP64)
    uint64_t v;
    memcpy(&v, p, 8);
    return OC_LOAD_BSWAP64(v);
#  else
    return ((uint64_t)p[7] << 56) | ((uint64_t)p[6] << 48) |
           ((uint64_t)p[5] << 40) | ((uint64_t)p[4] << 32) |
           ((uint64_t)p[3] << 24) | ((uint64_t)p[2] << 16) |
           ((uint64_t)p[1] << 8) | (uint64_t)p[0];
#  endif
#else
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
#endif
}

#endif
