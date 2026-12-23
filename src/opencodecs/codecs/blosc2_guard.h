/* Which Blosc2 chunks opencodecs hands to c-blosc2.
 *
 * A chunk header names its codec and its filters by number. For a codec it
 * knows by name only, c-blosc2 loads a plugin: a shared library called
 * libblosc2_<name>, or failing that whatever an interpreter told to import
 * blosc2_<name> reports, and both searches include the current directory.
 * The bytes of a data file must not choose code to run, so every chunk that
 * comes from outside is checked here first, against the codecs and filters
 * that are compiled into the library. The c-blosc2 in the wheels has no
 * plugin loader (patches/c-blosc2); this check is what protects a build
 * against any other copy.
 */

#ifndef OC_BLOSC2_GUARD_H
#define OC_BLOSC2_GUARD_H

#include <stddef.h>
#include <stdint.h>

/* The header fields used here (blosc2.h, README_CHUNK_FORMAT.rst). */
enum {
    OC_BLOSC2_HEADER = 32,       /* a Blosc2 header; Blosc1's is 16 bytes */
    OC_BLOSC2_UDCODEC = 6,       /* "the codec is in byte 22" */
    OC_BLOSC2_FORMAT_ALPHA = 3,  /* left its last filter slot unset */
    OC_BLOSC2_UNINIT = 4         /* a chunk of bytes that were never written */
};

/* blosclz, lz4, lz4hc, zlib, and zstd; then NDLZ and the three ZFP modes. */
static inline int oc_blosc2_codec_built_in(int codec) {
    return (codec >= 0 && codec < 6) || (codec >= 32 && codec <= 35);
}

/* None, shuffle, bitshuffle, delta, and trunc_prec; then ndcell, ndmean,
 * the two bytedeltas, and int_trunc. */
static inline int oc_blosc2_filter_built_in(int filter) {
    return (filter >= 0 && filter < 5) || (filter >= 32 && filter <= 36);
}

/* Whether the n bytes at h start with a 32-byte Blosc2 header. */
static inline int oc_blosc2_long_header(const uint8_t* h, size_t n) {
    return n >= OC_BLOSC2_HEADER && (h[2] & 5) == 5;
}

/* 0 when everything the chunk names is compiled into c-blosc2, the codec's
 * number plus 1 when that is not, or minus the filter's number. A header
 * that is cut short is left to the library, which refuses it. */
static inline int oc_blosc2_foreign(const uint8_t* h, size_t n) {
    if (n < 16) return 0;
    if (!oc_blosc2_long_header(h, n)) {
        /* Blosc1 has no numbered codecs. */
        return h[2] >> 5 == OC_BLOSC2_UDCODEC ? 1 : 0;
    }
    if (h[2] >> 5 == OC_BLOSC2_UDCODEC && (h[22] < 32 || !oc_blosc2_codec_built_in(h[22])))
        return h[22] + 1;
    for (int i = 0; i < (h[0] == OC_BLOSC2_FORMAT_ALPHA ? 5 : 6); i++) {
        if (!oc_blosc2_filter_built_in(h[16 + i])) return -(int)h[16 + i];
    }
    return 0;
}

/* Whether the chunk counts blocks of variable length (flag 1 of byte 30, the
 * count where the block size is otherwise) but says it holds no bytes.
 * c-blosc2 3.9.2 takes that for an empty chunk, which has no block table,
 * and then reads the table for every block. */
static inline int oc_blosc2_hollow(const uint8_t* h, size_t n) {
    return oc_blosc2_long_header(h, n) && (h[30] & 1)
           && (h[4] | h[5] | h[6] | h[7]) == 0;
}

/* Whether the chunk stands for bytes that were never written. */
static inline int oc_blosc2_uninit(const uint8_t* h, size_t n) {
    return oc_blosc2_long_header(h, n) && ((h[31] >> 4) & 7) == OC_BLOSC2_UNINIT;
}

#endif
