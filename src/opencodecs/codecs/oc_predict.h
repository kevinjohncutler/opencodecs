/* oc_predict.h: delta and XOR encode of rows of unsigned integers.
 *
 * dst[i] = src[i] - src[i - dist] (or ^), the first dist samples of a
 * row copied; unsigned operands, so the difference wraps like the
 * format's modular arithmetic for every width and signedness.
 *
 * In C with __restrict pointers rather than as a Cython loop: with dst
 * possibly overlapping src at a distance only known at run time, MSVC
 * left the Cython loop scalar: 15 ms for 4096 x 4096 uint16 (18.5 for
 * XOR), and 7.2 ms this way, imagecodecs' time (Windows x86_64). Each
 * width and operation gets its own loop so each vectorizes on its own. */
#ifndef OC_PREDICT_H
#define OC_PREDICT_H

#include <stddef.h>
#include <stdint.h>

#define OC_DIFF_ROWS(NAME, T)                                               \
    static inline void NAME(const T *__restrict src, T *__restrict dst,     \
                            ptrdiff_t rows, ptrdiff_t n, ptrdiff_t dist,    \
                            int use_xor)                                    \
    {                                                                       \
        ptrdiff_t head = dist < n ? dist : n;                               \
        for (ptrdiff_t r = 0; r < rows; r++) {                              \
            const T *__restrict s = src + r * n;                            \
            T *__restrict d = dst + r * n;                                  \
            for (ptrdiff_t i = 0; i < head; i++)                            \
                d[i] = s[i];                                                \
            if (use_xor) {                                                  \
                for (ptrdiff_t i = head; i < n; i++)                        \
                    d[i] = (T)(s[i] ^ s[i - dist]);                         \
            }                                                               \
            else {                                                          \
                for (ptrdiff_t i = head; i < n; i++)                        \
                    d[i] = (T)(s[i] - s[i - dist]);                         \
            }                                                               \
        }                                                                   \
    }

OC_DIFF_ROWS(oc_diff_rows_u8, uint8_t)
OC_DIFF_ROWS(oc_diff_rows_u16, uint16_t)
OC_DIFF_ROWS(oc_diff_rows_u32, uint32_t)
OC_DIFF_ROWS(oc_diff_rows_u64, uint64_t)

#undef OC_DIFF_ROWS

#endif
