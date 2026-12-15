/* oc_tifflzw.c — opencodecs's fast TIFF LZW decoder.
 *
 * MIT license. (c) 2026 opencodecs authors.
 *
 * Performance vs. the previous _tiff.pyx pure-Cython implementation,
 * which built one PyMem_Malloc'd string per dictionary entry and
 * memcpy'd the whole previous string on each new entry — O(N^2) cost
 * for any frame with long string entries. Here each new entry is O(1)
 * to add and string emit is O(string_length); the decoder section
 * below says how.
 */

#include "oc_tifflzw.h"

#include <stdlib.h>
#include <string.h>

#define OC_LZW_MAX_CODES   4096

#ifndef __has_builtin
#define __has_builtin(x) 0
#endif

#if __has_builtin(__builtin_expect)
#define OC_LIKELY(x)   __builtin_expect(!!(x), 1)
#define OC_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define OC_LIKELY(x)   (x)
#define OC_UNLIKELY(x) (x)
#endif

#define TIFF_CLEAR_CODE 256
#define TIFF_EOI_CODE   257
#define TIFF_INIT_WIDTH 9

/* ------------------------------------------------------------------ *
 * Decoder
 *
 * Every string the dictionary can name is already in the output. A
 * new entry is the previous code's string plus the first byte of the
 * string decoded after it, and the two sit next to each other in the
 * output. So an entry is just where its string can be read and how
 * long it is, and emitting a code is a copy from earlier output.
 * Literals point into a constant table of the 256 byte values, which
 * makes a literal and an entry the same copy, and strings of up to 16
 * bytes, most of them, move as one or two 8-byte chunks.
 *
 * The previous form walked each code's prefix chain onto a stack and
 * then copied the stack out in reverse: two loops per code whose trip
 * counts follow the data, so their exits mispredict, and whose speed
 * moved with where each compiler happened to place them (MSVC 14.51
 * ran the same source 14% slower than 14.41). Decoding 9.1 MB of LZW
 * from a 4096 x 4096 uint8 image measured 72 against 26 ms with GCC
 * (Zen 2), 57 against 20 with Apple Clang, and 106 against 38 with
 * MSVC 14.51, 92 against 49 with 14.41 and 110 against 49 with
 * clang-cl (Kaby Lake).
 *
 * A chunk can read past the end of its string. A literal's reads stay
 * in the table's padding; an entry's string always ends at or before
 * the current output position, so reading on only reaches bytes this
 * copy then overwrites. A chunk also writes up to 7 bytes past its
 * string, which the following strings overwrite before a full count
 * is returned; after a short or failed decode, bytes past the count
 * returned are unspecified.
 *
 * A code past the next free entry is corrupt: no encoder can emit it.
 * The previous decoder took it as K-w-K and then read entries that
 * were never written, so its output depended on stale stack memory.
 * It is now error -2.
 * ------------------------------------------------------------------ */

/* Byte i is i, then 8 more so an 8-byte read from any literal stays inside. */
static const uint8_t oc_lzw_literals[256 + 8] = {
#define OC_LZW_ROW(b) b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7, \
    b + 8, b + 9, b + 10, b + 11, b + 12, b + 13, b + 14, b + 15
    OC_LZW_ROW(0), OC_LZW_ROW(16), OC_LZW_ROW(32), OC_LZW_ROW(48),
    OC_LZW_ROW(64), OC_LZW_ROW(80), OC_LZW_ROW(96), OC_LZW_ROW(112),
    OC_LZW_ROW(128), OC_LZW_ROW(144), OC_LZW_ROW(160), OC_LZW_ROW(176),
    OC_LZW_ROW(192), OC_LZW_ROW(208), OC_LZW_ROW(224), OC_LZW_ROW(240),
#undef OC_LZW_ROW
};

/* Eight input bytes as one integer, first byte most (be) or least (le)
 * significant. Written as shifts so it means the same on any host;
 * GCC and Clang compile each to a single load (and a byte swap). */
static inline uint64_t oc_lzw_load_be64(const uint8_t *p)
{
    return ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) |
           ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32) |
           ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16) |
           ((uint64_t)p[6] << 8) | (uint64_t)p[7];
}

static inline uint64_t oc_lzw_load_le64(const uint8_t *p)
{
    return ((uint64_t)p[7] << 56) | ((uint64_t)p[6] << 48) |
           ((uint64_t)p[5] << 40) | ((uint64_t)p[4] << 32) |
           ((uint64_t)p[3] << 24) | ((uint64_t)p[2] << 16) |
           ((uint64_t)p[1] << 8) | (uint64_t)p[0];
}

/* One bit order per call site, so the loop never tests it at run time
 * when the compiler inlines or clones this for each constant.
 *
 * Bits are read through a 64-bit buffer refilled eight bytes at a time:
 * when it holds fewer bits than the next code needs, one load tops it up
 * to 56 or more bits and advances the input by the whole bytes taken, so
 * a refill happens once every four or more codes and has no loop.
 * Within 8 bytes of the end the bytes go in one at a time. MSB-first
 * keeps the valid bits at the top of the buffer, LSB-first at the
 * bottom.
 *
 * Each code then adds its dictionary entry before copying its string:
 * the entry depends only on the previous code, so the two overlap, and
 * a K-w-K code becomes an ordinary lookup. EOI and CLEAR share one test.
 * The 256 tiles of a 4096 x 4096 uint16 TIFF with the predictor (mostly
 * short strings) went from 57 to 40 ms with these changes, against 44 ms
 * for imagecodecs 2026.11.11's decoder; one 16 MB stream of long strings
 * from 19.4 to 14.5 ms, against 15.5 ms (Apple silicon, Apple Clang
 * -O3). The previous form refilled one byte per pass of a loop on every
 * code and added the entry after the copy. */
static ptrdiff_t oc_tifflzw_decode_order(
    const uint8_t *input, size_t input_len,
    uint8_t *output, size_t output_len, const int lsb_first)
{
    /* Where each code's string can be read, and its length. */
    const uint8_t *string[OC_LZW_MAX_CODES];
    uint16_t length[OC_LZW_MAX_CODES];

    for (int i = 0; i < 256; i++) {
        string[i] = oc_lzw_literals + i;
        length[i] = 1;
    }

    int code_size = TIFF_INIT_WIDTH;
    int next_code = TIFF_EOI_CODE + 1;   /* = 258 */
    /* TIFF LZW has two encoder dialects, both legal:
     *   * "Early-change" (libtiff modern): grow width when
     *     next_code == (1 << code_size) - 1.
     *   * "Late-change" (post-Welch-canonical, used by GhostScript,
     *     libtiff old, and the libtiff sample set): grow when
     *     next_code == (1 << code_size).
     * Both share CompressionTag=5 in the IFD. We pair the transition
     * rule with the bit-order auto-detection: the old-style LSB-first
     * variant ships with late-change; the post-TIFF-6.0 MSB-first
     * variant ships with early-change. The width grows as soon as
     * next_code reaches the trigger, before the next code is read. */
    const int early = lsb_first ? 0 : 1;
    int grow_at = (1 << code_size) - early;
    int prev_code = -1;
    uint8_t *prev_out = output;          /* the previous code's string */
    size_t prev_len = 0;

    uint64_t bits = 0;
    int nbits = 0;
    const uint8_t *in_p = input;
    const uint8_t *const in_end = input + input_len;
    uint8_t *out_p = output;
    uint8_t *const out_end = output + output_len;

    for (;;) {
        if (nbits < code_size) {
            if (OC_LIKELY(in_end - in_p >= 8)) {
                if (lsb_first)
                    bits |= oc_lzw_load_le64(in_p) << nbits;
                else
                    bits |= oc_lzw_load_be64(in_p) >> nbits;
                in_p += (63 - nbits) >> 3;
                nbits |= 56;
            } else {
                while (nbits <= 56 && in_p < in_end) {
                    if (lsb_first)
                        bits |= (uint64_t)*in_p++ << nbits;
                    else
                        bits |= (uint64_t)*in_p++ << (56 - nbits);
                    nbits += 8;
                }
                if (OC_UNLIKELY(nbits < code_size)) {
                    if (out_p == out_end) return (ptrdiff_t)(out_p - output);
                    return -1;
                }
            }
        }

        int code;
        if (lsb_first) {
            code = (int)(bits & ((1u << code_size) - 1));
            bits >>= code_size;
        } else {
            code = (int)(bits >> (64 - code_size));
            bits <<= code_size;
        }
        nbits -= code_size;

        if (OC_UNLIKELY((unsigned)(code - TIFF_CLEAR_CODE) < 2u)) {
            if (code == TIFF_EOI_CODE)
                return (ptrdiff_t)(out_p - output);
            code_size = TIFF_INIT_WIDTH;
            grow_at = (1 << code_size) - early;
            next_code = TIFF_EOI_CODE + 1;
            prev_code = -1;
            continue;
        }

        size_t avail = (size_t)(out_end - out_p);
        /* K-w-K: the code names the entry about to be added. */
        const int kwk = code >= next_code;
        if (OC_UNLIKELY(kwk) && (code > next_code || prev_code < 0)) return -2;

        /* New entry first: the previous string and the first byte of
         * this one, which follows it in the output. It depends only on
         * the previous code, so it overlaps the copy below, and a K-w-K
         * code then names an entry like any other. */
        if (OC_LIKELY((unsigned)prev_code < (unsigned)OC_LZW_MAX_CODES &&
                      next_code < OC_LZW_MAX_CODES)) {
            string[next_code] = prev_out;
            length[next_code] = (uint16_t)(prev_len + 1);
            next_code++;
            if (next_code == grow_at) {
                code_size++;
                grow_at = code_size < 12 ? (1 << code_size) - early : 0x7FFFFFFF;
            }
        }

        const uint8_t *src = string[code];
        size_t len = length[code];
        if (OC_UNLIKELY(len > avail)) return -3;
        if (OC_LIKELY(!kwk)) {
            if (len <= 8 && avail >= 8) {
                uint64_t t;
                memcpy(&t, src, 8);
                memcpy(out_p, &t, 8);
            } else if (len <= 16 && avail >= 16) {
                uint64_t t0, t1;
                memcpy(&t0, src, 8);
                memcpy(&t1, src + 8, 8);
                memcpy(out_p, &t0, 8);
                memcpy(out_p + 8, &t1, 8);
            } else {
                memcpy(out_p, src, len);   /* src + len <= out_p */
            }
        } else {
            /* The string starts where the previous one did and runs one
             * byte into itself, so it copies forward a byte at a time. */
            for (size_t i = 0; i < len; i++) {
                out_p[i] = src[i];
            }
        }

        prev_code = code;
        prev_out = out_p;
        prev_len = len;
        out_p += len;

        if (OC_UNLIKELY(out_p == out_end)) {
            return (ptrdiff_t)(out_p - output);
        }
    }
}

ptrdiff_t oc_tifflzw_decode(
    const uint8_t *input, size_t input_len,
    uint8_t *output, size_t output_len)
{
    /* Auto-detect bit ordering from the first byte. In an MSB-first
     * 9-bit stream the first code (typically CLEAR=256 = 0x100)
     * encodes as a byte whose high bit is set (0x80-0xFF). In the
     * old-style LSB-first variant the first byte's high bit is 0. */
    if (input_len > 0 && (input[0] & 0x80) == 0) {
        return oc_tifflzw_decode_order(input, input_len, output, output_len, 1);
    }
    return oc_tifflzw_decode_order(input, input_len, output, output_len, 0);
}

/* ------------------------------------------------------------------ *
 * Encoder
 *
 * Straight LZW per TIFF 6.0 section 13, with the dictionary lookup on
 * an open-addressed hash table rather than the chained/tree structure
 * a textbook implementation uses.
 *
 * The lookup is the whole hot loop: once per input byte we ask "does
 * (prefix, next_byte) already have a code?". The key is only 20 bits
 * (12-bit prefix, 8-bit suffix), so it hashes cheaply and exactly.
 *
 * Sizing the table at 8192 keeps the load factor at 0.5 even when the
 * dictionary is full at 4094, which keeps probe chains near 1, and a
 * power of two lets the index be a mask instead of a modulo. The
 * multiply-shift hash takes the top 13 bits of a Knuth multiplicative
 * scramble, so all 20 key bits reach the index.
 *
 * CLEAR does not clear anything. The 20-bit key leaves 12 spare bits
 * in the 32-bit slot, so each slot carries the epoch it was written
 * in, and a reset is just epoch++. A slot is live only when its epoch
 * matches, which makes stale slots both "not found" and "free to
 * overwrite" in the same comparison the lookup already does, at no
 * extra load. Only when the epoch wraps after 4095 resets do we
 * actually memset. Incompressible input resets the table every ~3836
 * codes, so this is the difference between a 32 KiB memset per few
 * thousand bytes and a single increment.
 * ------------------------------------------------------------------ */

#define OC_LZW_CLEAR      256
#define OC_LZW_EOI        257
#define OC_LZW_FIRST      258
#define OC_LZW_MAX_CODE   4094   /* reset the table when we reach this */
#define OC_LZW_HSIZE      8192   /* power of two, 2x the dictionary    */
#define OC_LZW_HMASK      (OC_LZW_HSIZE - 1)
#define OC_LZW_KEY_BITS   20     /* 12-bit prefix | 8-bit suffix       */
#define OC_LZW_KEY_MASK   ((1u << OC_LZW_KEY_BITS) - 1u)
#define OC_LZW_EPOCH_MAX  (1u << (32 - OC_LZW_KEY_BITS))

size_t oc_tifflzw_encode_bound(size_t input_len)
{
    /* 12 bits per input byte worst case, plus a CLEAR every 3836 codes,
       plus CLEAR/EOI and a partial trailing byte. */
    return input_len + (input_len >> 1) + (input_len >> 8) + 64;
}

ptrdiff_t oc_tifflzw_encode(
    const uint8_t *input, size_t input_len,
    uint8_t *output, size_t output_len)
{
    if (output == NULL || (input == NULL && input_len > 0)) {
        return -1;
    }

    uint32_t *tags = (uint32_t *)calloc((size_t)OC_LZW_HSIZE, sizeof(uint32_t));
    uint16_t *codes = (uint16_t *)malloc((size_t)OC_LZW_HSIZE * sizeof(uint16_t));
    if (tags == NULL || codes == NULL) {
        free(tags);
        free(codes);
        return -1;
    }
    uint32_t epoch = 1;   /* slots start at 0, so every slot reads stale */

    uint8_t *op = output;
    uint8_t *const oend = output + output_len;

    uint32_t acc = 0;      /* MSB-first bit accumulator */
    int nacc = 0;          /* valid bits held in acc     */
    int width = 9;
    uint32_t next_code = OC_LZW_FIRST;

    /* Emitting is a macro so the hot loop keeps acc/nacc in registers
       rather than round-tripping them through a struct on every code. */
    #define OC_PUT(code)                                            \
        do {                                                        \
            acc = (acc << width) | (uint32_t)(code);                \
            nacc += width;                                          \
            while (nacc >= 8) {                                     \
                if (op >= oend) { free(tags); free(codes); return -2; } \
                nacc -= 8;                                          \
                *op++ = (uint8_t)(acc >> nacc);                     \
            }                                                       \
        } while (0)

    OC_PUT(OC_LZW_CLEAR);

    if (input_len > 0) {
        uint32_t prefix = input[0];

        /* A pointer and an end rather than input, i and input_len: with
           one register fewer, MSVC 14.51 kept i on the stack and loaded,
           incremented and stored it for every input byte. The byte is
           read again on a miss for the same reason, rather than kept. */
        const uint8_t *ip = input + 1;
        const uint8_t *const iend = input + input_len;
        for (; ip < iend; ip++) {
            const uint32_t key = (prefix << 8) | *ip;
            const uint32_t tag = (epoch << OC_LZW_KEY_BITS) | key;

            uint32_t slot = (key * 2654435761u) >> 19;
            uint32_t probe = tags[slot];
            while (probe != tag && (probe >> OC_LZW_KEY_BITS) == epoch) {
                slot = (slot + 1) & OC_LZW_HMASK;
                probe = tags[slot];
            }

            if (probe == tag) {
                prefix = codes[slot];
                continue;
            }

            /* Not in the table: emit what we have and extend. */
            OC_PUT(prefix);

            if (next_code < OC_LZW_MAX_CODE) {
                tags[slot] = tag;
                codes[slot] = (uint16_t)next_code;
                next_code++;
                /* The decoder widens when ITS next free code reaches
                   (1 << width) - 1, checked before it reads each code,
                   and its table lags this one by exactly one entry: it
                   cannot add an entry until it has read a second code
                   after CLEAR. So the encoder-side threshold that keeps
                   the two in step is one higher, the canonical
                   1 << width. Widening at (1 << width) - 1 here makes
                   the decoder read the next code one bit too wide. */
                if (next_code == (1u << width) && width < 12) {
                    width++;
                }
            } else {
                OC_PUT(OC_LZW_CLEAR);
                if (++epoch == OC_LZW_EPOCH_MAX) {   /* wrapped: real reset */
                    memset(tags, 0, (size_t)OC_LZW_HSIZE * sizeof(uint32_t));
                    epoch = 1;
                }
                width = 9;
                next_code = OC_LZW_FIRST;
            }
            prefix = *ip;
        }
        OC_PUT(prefix);
    }

    OC_PUT(OC_LZW_EOI);

    if (nacc > 0) {                      /* flush the partial byte */
        if (op >= oend) { free(tags); free(codes); return -2; }
        *op++ = (uint8_t)(acc << (8 - nacc));
    }

    #undef OC_PUT

    free(tags);
    free(codes);
    return (ptrdiff_t)(op - output);
}
