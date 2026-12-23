/* Thin C helper bridging Cython to c-blosc2's b2nd API.
 *
 * b2nd is the multidimensional layer of c-blosc2: an ndarray serialized
 * to a single self-contained "cframe" byte buffer. The cframe stores
 * shape, dtype, chunk shape, and the compressed chunks. Decoding
 * reconstructs the array from the cframe alone — no out-of-band shape
 * info needed.
 *
 * The b2nd public API requires populating blosc2_cparams + blosc2_storage
 * structs, which are too big to declare in Cython without copying every
 * field. These helpers hide that struct work behind small functions
 * that Cython can call directly.
 */

#ifndef OC_B2ND_HELPERS_H
#define OC_B2ND_HELPERS_H

#include <stdint.h>
#include "b2nd.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum supported number of dimensions. b2nd's internal cap is
 * B2ND_MAX_DIM (currently 8); we expose the same. */
/* Returned for a frame with a codec or filter that is not compiled into
 * c-blosc2, which would load a plugin for it (see blosc2_guard.h). Outside
 * the range of c-blosc2's own errors. */
#define OC_B2ND_FOREIGN (-1000)

#define OC_B2ND_MAX_DIM 8

/* Encode a contiguous C buffer as a b2nd cframe.
 *
 * Parameters:
 *   data         - input bytes (ndim-dimensional in row-major order)
 *   data_size    - size of input in bytes
 *   ndim         - number of dimensions (1..OC_B2ND_MAX_DIM)
 *   shape        - shape of the input (length=ndim)
 *   itemsize     - bytes per element (1, 2, 4, 8, ...)
 *   dtype_str    - NumPy dtype string (e.g. "<u2"); may be NULL
 *   level        - compression level 0..9 (5 = library default)
 *   compressor   - inner blosc2 codec ("zstd","lz4","lz4hc","blosclz","zlib"); NULL = default
 *   do_bitshuffle - 0 = byte shuffle, 1 = bit shuffle, -1 = no shuffle
 *
 * A non-NULL urlpath writes a contiguous persistent frame directly and
 * returns NULL/zero output pointers instead of allocating a serialized copy.
 *
 * On success returns 0, sets *out_cframe to a freshly allocated buffer
 * (caller must free via free()) and *out_cframe_len to its length.
 * Returns a negative blosc2 error code on failure.
 */
int oc_b2nd_encode(
    const void* data,
    int64_t data_size,
    int8_t ndim,
    const int64_t* shape,
    int32_t itemsize,
    const char* dtype_str,
    int level,
    const char* compressor,
    int do_bitshuffle,
    uint8_t** out_cframe,
    int64_t* out_cframe_len,
    const char* urlpath
);

/* Inspect a cframe's metadata without decompressing the data.
 *
 * Fills *out_ndim, out_shape (length OC_B2ND_MAX_DIM), out_itemsize.
 * out_dtype receives a pointer to dtype string memory owned by an
 * internal b2nd_array_t, valid until oc_b2nd_meta_release is called.
 *
 * Returns 0 on success, negative blosc2 error code otherwise.
 *
 * The caller must call oc_b2nd_meta_release(handle) when done.
 */
int oc_b2nd_inspect(
    const void* cframe,
    int64_t cframe_len,
    int8_t* out_ndim,
    int64_t* out_shape,
    int32_t* out_itemsize,
    char** out_dtype,
    void** handle
);

/* Release the b2nd_array_t handle returned by oc_b2nd_inspect. */
void oc_b2nd_release(void* handle);

/* Open a stored frame for oc_b2nd_read_slice; oc_b2nd_close closes it. When
 * the frame is a folder, index is the path of the chunks.b2frame inside it,
 * and NULL otherwise. */
int oc_b2nd_open(const char* path, const char* index, int8_t* ndim,
                 int64_t* shape, char** dtype, int32_t* itemsize, void** handle);
void oc_b2nd_close(void* handle);
int oc_b2nd_read_slice(void* handle, const int64_t* start,
                       const int64_t* stop, void* dest, int64_t size,
                       int nthreads);

/* Decode a cframe into a pre-allocated buffer.
 *
 * The caller must size the buffer to product(shape)*itemsize bytes
 * (same values inspect() reports).
 *
 * Returns 0 on success, negative blosc2 error code on failure.
 */
int oc_b2nd_decode(
    const void* cframe,
    int64_t cframe_len,
    void* dest_buffer,
    int64_t dest_buffer_size,
    int nthreads
);

/* Decode one n-dimensional slice, touching only the chunks it covers.
 *
 * This is the capability b2nd exists for: the cframe is a grid of
 * independently compressed chunks, so reading a sub-box decompresses
 * the chunks that intersect it and leaves the rest packed. Reading a
 * corner of a large array costs a fraction of decoding all of it.
 *
 *   start, stop  - half-open box, length ndim, in elements
 *   dest_buffer  - receives product(stop - start) * itemsize bytes,
 *                  C-contiguous in the slice's own shape
 *   nthreads     - 0 or 1 for the library default; higher spreads the
 *                  covered chunks across threads
 *
 * Returns 0 on success, negative blosc2 error code on failure.
 */
int oc_b2nd_decode_slice(
    const void* cframe,
    int64_t cframe_len,
    const int64_t* start,
    const int64_t* stop,
    void* dest_buffer,
    int64_t dest_buffer_size,
    int nthreads
);

#ifdef __cplusplus
}
#endif

#endif /* OC_B2ND_HELPERS_H */
