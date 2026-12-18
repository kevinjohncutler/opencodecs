/* oc_giflzw.h — GIF-LZW decoder optimized for opencodecs.
 *
 * Decodes a stream of raw LZW-compressed sub-blocks (as produced by
 * giflib's DGifGetCode / DGifGetCodeNext) directly to palette indices.
 * Bypasses libgif's reference LZW which benchmarks ~30% slower than
 * Pillow's vendored implementation.
 *
 * Design choices:
 * - Bit accumulator in uint64_t (refill once, drain several codes).
 * - Suffix + prefix tables only — no per-code string buffer; we walk
 *   the prefix chain backwards onto a stack, then emit reversed.
 * - "First-byte" cache per code so the very first byte of any string
 *   is O(1) instead of O(string length).
 *
 * MIT license: see LICENSE in the same directory.
 */

#ifndef OC_GIFLZW_H
#define OC_GIFLZW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sub-block: a chunk of compressed LZW bytes inline in the GIF stream.
 * GIF sub-blocks are at most 255 bytes; a decoder gets fed an array of
 * (ptr, len) pairs back-to-back from DGifGetCode / DGifGetCodeNext. */
typedef struct {
    const uint8_t *data;
    size_t len;
} oc_giflzw_block_t;

/* Decode an array of sub-blocks (concatenated logically) into a
 * pre-allocated palette-index output buffer.
 *
 *  min_code_size: from the GIF image descriptor (typically 8 for
 *                 256-color palettes, smaller for low-color palettes).
 *  blocks / n_blocks: array of compressed sub-blocks.
 *  output: pre-allocated buffer of `output_len` bytes (= width*height).
 *
 * Return value:
 *   0 on success: exactly output_len pixels were written. Codes past
 *     the last pixel are ignored, as libgif ignores them.
 *  -1 invalid min_code_size.
 *  -2 the image data ended (end of input, or the EOI code) before
 *     output_len pixels were decoded.
 *  -4 invalid code referenced before it was defined.
 */
int oc_giflzw_decode_blocks(
    int min_code_size,
    const oc_giflzw_block_t *blocks, size_t n_blocks,
    uint8_t *output, size_t output_len);

/* Streaming alternative: decode from a single contiguous buffer of raw
 * LZW bytes (caller has already concatenated all sub-blocks). Saves a
 * blocks array on the common path where giflib's DGifGetCode loop
 * accumulates the bytes anyway.
 */
int oc_giflzw_decode(
    int min_code_size,
    const uint8_t *input, size_t input_len,
    uint8_t *output, size_t output_len);

/* Encode palette indices as a GIF image's LZW data: the minimum code size
 * byte, the codes in sub-blocks of at most 255 bytes, and the zero-length
 * block that ends them. The codes and their widths are exactly giflib's
 * (EGifCompressLine), so the bytes match giflib's encoder.
 *
 *  min_code_size: 2 to 8; every index must be below 1 << min_code_size.
 *  input / input_len: the indices, at least one.
 *  output: a buffer of at least oc_giflzw_encode_bound(input_len) bytes.
 *
 * Returns the bytes written, or -1 for an invalid argument and -2 when
 * the output is too small. */
size_t oc_giflzw_encode_bound(size_t input_len);

ptrdiff_t oc_giflzw_encode(
    int min_code_size,
    const uint8_t *input, size_t input_len,
    uint8_t *output, size_t output_len);

#ifdef __cplusplus
}
#endif

#endif /* OC_GIFLZW_H */
