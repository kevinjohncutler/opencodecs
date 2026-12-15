/* oc_rgbswap.h: swap the first and third byte of every 3-byte pixel
 * (RGB <-> BGR), the per-row work of 24-bit BMP decode and encode.
 *
 * Eight pixels are 24 bytes, three 64-bit words. In each output word a
 * byte either stays, comes from two bytes higher (the pixel's third
 * byte moving to first), or from two bytes lower; which, repeats every
 * three bytes, so each of the three words has its own three byte masks.
 * Two shifts and a word from the neighbor cover the bytes that cross a
 * word boundary; none crosses the 24-byte block. About 20 integer
 * operations per 24 bytes, against 24 byte loads and stores.
 *
 * x86-64's baseline has no byte shuffle, so GCC's code for the plain
 * byte loop took 3.7 to 4.1 ms on 2048 x 2048 RGB, depending on code
 * layout, against 1.2 ms to copy it and 1.9 ms this way (Linux x86_64).
 *
 * Where the target has NEON, its three-way interleaved load and store
 * (vld3q_u8 / vst3q_u8) separate the channels of 16 pixels and put them
 * back swapped. That is what clang made of the plain loop on arm64, 0.36
 * ms for the same image, which the word form would have slowed to 1.35
 * ms; written out, GCC gets it too.
 *
 * The word masks assume little-endian words; a big-endian target
 * without NEON uses the byte loop. */
#ifndef OC_RGBSWAP_H
#define OC_RGBSWAP_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#  include <arm_neon.h>
#  define OC_RGBSWAP_NEON 1
#else
#  define OC_RGBSWAP_NEON 0
#endif

#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#  define OC_RGBSWAP_WORDS 0
#else
#  define OC_RGBSWAP_WORDS 1
#endif

/* dst and src may be the same buffer, not otherwise overlapping. */
static inline void oc_swap_rb24(uint8_t *dst, const uint8_t *src, size_t npix)
{
    size_t i = 0;
#if OC_RGBSWAP_NEON
    /* Two groups of 16 per pass, both loaded before either is stored. */
    for (; i + 32 <= npix; i += 32) {
        uint8x16x3_t v = vld3q_u8(src + 3 * i);
        uint8x16x3_t u = vld3q_u8(src + 3 * i + 48);
        uint8x16_t t = v.val[0];
        v.val[0] = v.val[2];
        v.val[2] = t;
        t = u.val[0];
        u.val[0] = u.val[2];
        u.val[2] = t;
        vst3q_u8(dst + 3 * i, v);
        vst3q_u8(dst + 3 * i + 48, u);
    }
    for (; i + 16 <= npix; i += 16) {
        uint8x16x3_t v = vld3q_u8(src + 3 * i);
        uint8x16_t t = v.val[0];
        v.val[0] = v.val[2];
        v.val[2] = t;
        vst3q_u8(dst + 3 * i, v);
    }
#elif OC_RGBSWAP_WORDS
    /* Bytes 0, 3, 6 / 1, 4, 7 / 2, 5 of a word. */
    const uint64_t A = 0x00FF0000FF0000FFull;
    const uint64_t B = 0xFF0000FF0000FF00ull;
    const uint64_t C = 0x0000FF0000FF0000ull;
    for (; i + 8 <= npix; i += 8) {
        uint64_t w0, w1, w2, o0, o1, o2;
        memcpy(&w0, src + 3 * i, 8);
        memcpy(&w1, src + 3 * i + 8, 8);
        memcpy(&w2, src + 3 * i + 16, 8);
        /* Block byte p takes byte p + 2 - 2 * (p % 3). Word 0 holds
         * p = 0..7, whose p % 3 run 0 1 2 0 1 2 0 1: A takes from two
         * higher, B stays, C takes from two lower. Words 1 and 2 start
         * at p % 3 = 2 and 1, which rotates the roles. */
        o0 = (w0 & B) | (((w0 >> 16) | (w1 << 48)) & A) | ((w0 << 16) & C);
        o1 = (w1 & C) | (((w1 >> 16) | (w2 << 48)) & B) |
             (((w1 << 16) | (w0 >> 48)) & A);
        o2 = (w2 & A) | ((w2 >> 16) & C) | (((w2 << 16) | (w1 >> 48)) & B);
        memcpy(dst + 3 * i, &o0, 8);
        memcpy(dst + 3 * i + 8, &o1, 8);
        memcpy(dst + 3 * i + 16, &o2, 8);
    }
#endif
    for (; i < npix; i++) {
        uint8_t r = src[3 * i], g = src[3 * i + 1], b = src[3 * i + 2];
        dst[3 * i] = b;
        dst[3 * i + 1] = g;
        dst[3 * i + 2] = r;
    }
}

#endif
