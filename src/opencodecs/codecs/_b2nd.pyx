# opencodecs/codecs/_b2nd.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: language_level = 3

"""Native Blosc2 NDim (b2nd) codec — ndarray ↔ self-describing cframe.

The b2nd format is c-blosc2's multidimensional layer. A serialized "cframe"
is a single contiguous byte buffer that encodes shape, dtype, chunk layout,
and the compressed chunks. Decoding reconstructs the ndarray from the cframe
alone — no out-of-band metadata.

Pairs naturally with:
- LZ77 codecs (zstd, lz4, blosclz) for the inner compressor
- Shuffle / bitshuffle filters
- Multidim chunking for partial-array reads (future: open-style API)
"""

from libc.stdlib cimport free
from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t
from libc.string cimport strlen
from cpython.bytes cimport PyBytes_FromStringAndSize

import numpy as np
cimport numpy as cnp

from b2nd cimport (
    OC_B2ND_MAX_DIM,
    oc_b2nd_encode, oc_b2nd_inspect, oc_b2nd_release, oc_b2nd_decode,
    oc_b2nd_decode_slice, oc_b2nd_open, oc_b2nd_read_slice,
    oc_b2nd_close, OC_B2ND_FOREIGN,
)


cnp.import_array()


class B2ndError(RuntimeError):
    """Raised on b2nd encode/decode failures."""


cdef object _failure(str what, int64_t rc):
    """The exception for a negative return code of the C functions."""
    if rc == OC_B2ND_FOREIGN:
        return B2ndError(f"{what}: the frame needs a codec or filter plugin, "
                         f"which opencodecs does not load")
    return B2ndError(f"{what}: blosc2 error {rc}")


_SHUFFLE_VALUES = {
    None: -1,    # explicit "no shuffle"
    "none": -1,
    "byte": 0,
    "shuffle": 0,
    True: 0,     # legacy: blosc2 "shuffle" arg
    "bit": 1,
    "bitshuffle": 1,
}


def _shuffle_to_int(shuffle):
    if shuffle in _SHUFFLE_VALUES:
        return _SHUFFLE_VALUES[shuffle]
    if shuffle is False:
        return -1
    raise ValueError(
        f"unknown shuffle value {shuffle!r}; "
        f"expected one of: 'byte', 'bit', 'none', None, True, False"
    )


def encode(arr,
           *,
           level: int = 5,
           compressor: str | None = "zstd",
           shuffle="bit", path=None):
    """Encode an ndarray as a self-contained b2nd cframe (bytes).

    Parameters
    ----------
    arr : np.ndarray
        Any numpy ndarray (contiguous; non-contiguous is silently copied).
    level : int
        Compression level 0..9 (default 5).
    compressor : str
        One of "zstd", "lz4", "lz4hc", "blosclz", "zlib".
    shuffle : str or None
        "bit" (bitshuffle filter), "byte" (byte shuffle), "none"/None
        for no filter.

    Returns
    -------
    bytes
        Self-describing b2nd cframe. Pass to decode() to reconstruct
        the ndarray with full shape and dtype.
    """
    cdef:
        cnp.ndarray contig
        int8_t ndim
        int64_t shape_buf[8]
        int32_t itemsize
        int level_c = int(level)
        int shuffle_c = int(_shuffle_to_int(shuffle))
        bytes dtype_bytes
        bytes comp_bytes
        const char* dtype_cstr
        const char* comp_cstr
        uint8_t* out_buf = NULL
        int64_t out_len = 0
        int rc
        bytes out
        bytes path_bytes
        const char* urlpath = NULL

    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr)
    contig = np.ascontiguousarray(arr)
    if contig.ndim < 1 or contig.ndim > OC_B2ND_MAX_DIM:
        raise ValueError(
            f"unsupported ndim={contig.ndim}; b2nd accepts 1..{OC_B2ND_MAX_DIM}"
        )

    ndim = <int8_t> contig.ndim
    for i in range(contig.ndim):
        shape_buf[i] = <int64_t> contig.shape[i]
    itemsize = <int32_t> contig.dtype.itemsize

    dtype_bytes = contig.dtype.str.encode("ascii")
    # Implicit-assign converts bytes -> char* via PyBytes_AsString.
    # (`<const char*> bytes_obj` would yield the PyObject pointer.)
    dtype_cstr = dtype_bytes

    if compressor is None:
        comp_cstr = NULL
    else:
        comp_bytes = compressor.encode("ascii")
        comp_cstr = comp_bytes

    if path is not None:
        import os
        path_bytes = os.fsencode(path)
        if b"\0" in path_bytes:
            raise ValueError("B2nd path contains a null byte")
        urlpath = path_bytes

    cdef Py_ssize_t data_size = <Py_ssize_t> contig.nbytes
    cdef const void* data_ptr = <const void*> contig.data

    with nogil:
        rc = oc_b2nd_encode(
            data_ptr, data_size,
            ndim, shape_buf,
            itemsize, dtype_cstr,
            level_c, comp_cstr, shuffle_c,
            &out_buf, &out_len, urlpath,
        )
    if rc != 0:
        raise B2ndError(f"oc_b2nd_encode failed: blosc2 error {rc}")
    if path is not None:
        return None
    try:
        out = PyBytes_FromStringAndSize(<const char*> out_buf, <Py_ssize_t> out_len)
    finally:
        free(out_buf)
    return out


cdef object _stored_dtype(const char* text, int32_t itemsize):
    """The dtype a frame names, or None when NumPy does not know it.

    The name is text in the file, and the array is then filled with the
    file's bytes. An object dtype would make those bytes pointers, and one
    of another size than the frame's items would leave part of the array
    unset."""
    if text == NULL or strlen(text) == 0:
        return None
    try:
        dtype = np.dtype((<bytes> text).decode("ascii", "replace"))
    except (TypeError, ValueError, SyntaxError):
        return None
    if dtype.hasobject:
        raise B2ndError("b2nd: the frame names an object dtype")
    if dtype.itemsize != itemsize:
        raise B2ndError(
            f"b2nd: the frame names dtype {dtype}, but its items are "
            f"{itemsize} bytes")
    return dtype


def decode(data, *, out=None, numthreads: int | None = None) -> np.ndarray:
    """Decode a b2nd cframe back to a fully-typed ndarray.

    ``out=`` is a preallocated ndarray; oc_b2nd_decode writes directly
    into the caller's buffer. See ``_png.decode`` for the full contract.
    """
    cdef:
        const uint8_t[::1] src
        int8_t ndim = 0
        int64_t shape_buf[8]
        int32_t itemsize = 0
        char* dtype_cstr = NULL
        void* handle = NULL
        int rc

    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)
    cdef Py_ssize_t srclen = src.shape[0]
    if srclen == 0:
        raise B2ndError("empty b2nd cframe")

    rc = oc_b2nd_inspect(
        <const void*> &src[0], <int64_t> srclen,
        &ndim, shape_buf, &itemsize, &dtype_cstr, &handle,
    )
    if rc != 0:
        if handle != NULL:
            oc_b2nd_release(handle)
        raise _failure("oc_b2nd_inspect failed", rc)

    try:
        py_shape = tuple(int(shape_buf[i]) for i in range(ndim))
        dtype = _stored_dtype(dtype_cstr, itemsize)
        if dtype is None:
            dtype = np.dtype((np.uint8, itemsize))
    finally:
        oc_b2nd_release(handle)

    cdef cnp.ndarray out_arr
    if out is not None:
        if not isinstance(out, np.ndarray):
            raise TypeError(
                f"b2nd decode: out= must be an ndarray, "
                f"got {type(out).__name__}")
        if out.shape != py_shape:
            raise ValueError(
                f"b2nd decode: out= shape {out.shape} does not match "
                f"expected {py_shape}")
        if out.dtype != dtype:
            raise ValueError(
                f"b2nd decode: out= dtype {out.dtype} does not match "
                f"expected {dtype}")
        if not out.flags['C_CONTIGUOUS']:
            raise ValueError("b2nd decode: out= must be C-contiguous")
        out_arr = out
    else:
        out_arr = np.empty(py_shape, dtype=dtype)
    cdef int64_t out_size = <int64_t> out_arr.nbytes

    cdef int c_nthreads = 1 if numthreads is None else max(1, int(numthreads))
    with nogil:
        rc = oc_b2nd_decode(
            <const void*> &src[0], <int64_t> srclen,
            <void*> out_arr.data, out_size, c_nthreads,
        )
    if rc != 0:
        raise _failure("oc_b2nd_decode failed", rc)
    return out_arr


def decode_slice(data, start, stop, *, numthreads: int | None = None,
                 out=None) -> np.ndarray:
    """Decode one n-dimensional sub-box, touching only the chunks it covers.

    b2nd stores an array as a grid of independently compressed chunks,
    so reading a sub-box decompresses the chunks that intersect it and
    leaves the rest packed. That is the whole reason the format exists
    over plain blosc2, and reading a corner of a large array costs a
    fraction of decoding all of it.

    ``start`` and ``stop`` are per-axis element coordinates of a
    half-open box, each of length ``ndim``. The result is C-contiguous
    with shape ``stop - start``.
    """
    cdef:
        const uint8_t[::1] src
        Py_ssize_t srclen
        int8_t ndim = 0
        int64_t shape[8]
        int64_t c_start[8]
        int64_t c_stop[8]
        int32_t itemsize = 0
        char* dtype_ptr = NULL
        void* handle = NULL
        int rc
        int64_t out_size
        cnp.ndarray out_arr

    cdef int c_nthreads = 1 if numthreads is None else max(1, int(numthreads))

    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)
    srclen = src.shape[0]
    if srclen == 0:
        raise B2ndError("b2nd decode_slice: empty input")

    rc = oc_b2nd_inspect(
        <const void*> &src[0], <int64_t> srclen,
        &ndim, shape, &itemsize, &dtype_ptr, &handle,
    )
    if rc != 0:
        if handle != NULL:
            oc_b2nd_release(handle)
        raise _failure("oc_b2nd_inspect failed", rc)
    try:
        dtype = _stored_dtype(dtype_ptr, itemsize)
        if dtype is None:
            raise B2ndError("b2nd decode_slice: the frame has no NumPy dtype")
        py_shape = tuple(int(shape[i]) for i in range(ndim))
    finally:
        oc_b2nd_release(handle)

    start = tuple(int(v) for v in start)
    stop = tuple(int(v) for v in stop)
    if len(start) != ndim or len(stop) != ndim:
        raise ValueError(
            f"b2nd decode_slice: start/stop must have {ndim} entries to "
            f"match the array's shape {py_shape}; got {len(start)} and "
            f"{len(stop)}")
    for i in range(ndim):
        if not (0 <= start[i] <= stop[i] <= py_shape[i]):
            raise ValueError(
                f"b2nd decode_slice: axis {i} range [{start[i]}, "
                f"{stop[i]}) is not within [0, {py_shape[i]})")
        c_start[i] = <int64_t> start[i]
        c_stop[i] = <int64_t> stop[i]

    slice_shape = tuple(stop[i] - start[i] for i in range(ndim))
    if out is not None:
        if not isinstance(out, np.ndarray):
            raise TypeError(
                f"b2nd decode_slice: out= must be an ndarray, got "
                f"{type(out).__name__}")
        if tuple(out.shape) != slice_shape:
            raise ValueError(
                f"b2nd decode_slice: out= shape {tuple(out.shape)} does "
                f"not match the slice shape {slice_shape}")
        if out.dtype != dtype:
            raise ValueError(
                f"b2nd decode_slice: out= dtype {out.dtype} does not "
                f"match expected {dtype}")
        if not out.flags['C_CONTIGUOUS']:
            raise ValueError("b2nd decode_slice: out= must be C-contiguous")
        out_arr = out
    else:
        out_arr = np.empty(slice_shape, dtype=dtype)

    if out_arr.size == 0:
        return out_arr
    out_size = <int64_t> out_arr.nbytes
    with nogil:
        rc = oc_b2nd_decode_slice(
            <const void*> &src[0], <int64_t> srclen,
            c_start, c_stop, <void*> out_arr.data, out_size, c_nthreads,
        )
    if rc != 0:
        raise _failure("oc_b2nd_decode_slice failed", rc)
    return out_arr


def inspect(data) -> dict:
    """Return shape, dtype, itemsize, ndim from a cframe (no decompression)."""
    cdef:
        const uint8_t[::1] src
        int8_t ndim = 0
        int64_t shape_buf[8]
        int32_t itemsize = 0
        char* dtype_cstr = NULL
        void* handle = NULL
        int rc

    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)
    cdef Py_ssize_t srclen = src.shape[0]
    if srclen == 0:
        raise B2ndError("empty b2nd cframe")

    rc = oc_b2nd_inspect(
        <const void*> &src[0], <int64_t> srclen,
        &ndim, shape_buf, &itemsize, &dtype_cstr, &handle,
    )
    if rc != 0:
        if handle != NULL:
            oc_b2nd_release(handle)
        raise _failure("oc_b2nd_inspect failed", rc)

    try:
        py_shape = tuple(int(shape_buf[i]) for i in range(ndim))
        if dtype_cstr != NULL and strlen(dtype_cstr) > 0:
            dtype_str = (<bytes> dtype_cstr).decode("ascii", "replace")
        else:
            dtype_str = ""
    finally:
        oc_b2nd_release(handle)

    return {
        "ndim": int(ndim),
        "shape": py_shape,
        "itemsize": int(itemsize),
        "dtype": dtype_str,
    }


cdef class FileReader:
    """Owned persistent B2nd file and decompression context.

    Calls are serialized per reader. Distinct readers may decompress in
    parallel. Returned arrays own their pixels; close does not invalidate them.
    """
    cdef void* handle
    cdef object lock
    cdef readonly object shape
    cdef readonly object dtype

    def __cinit__(self):
        self.handle = NULL

    def __init__(self, path):
        import os
        import threading
        # Absolute, so that the library opens the file checked here: it
        # reads a name that starts with "file:///" as another one.
        cdef bytes encoded = os.path.abspath(os.fsencode(path))
        cdef const char* path_ptr = encoded
        cdef bytes index
        cdef const char* index_ptr = NULL
        cdef int8_t ndim = 0
        cdef int64_t shape[8]
        cdef char* dtype = NULL
        cdef int32_t itemsize = 0
        cdef int rc
        if b"\0" in encoded:
            raise ValueError("B2nd path contains a null byte")
        if os.path.isdir(encoded):
            # A frame can also be a folder: this index, and a file per chunk.
            index = os.path.join(encoded, b"chunks.b2frame")
            index_ptr = index
        self.lock = threading.RLock()
        # Initialization runs under the GIL, including blosc2 registration.
        rc = oc_b2nd_open(path_ptr, index_ptr, &ndim, shape, &dtype, &itemsize,
                          &self.handle)
        if rc != 0:
            raise _failure("b2nd_open failed", rc)
        self.shape = tuple(int(shape[i]) for i in range(ndim))
        try:
            self.dtype = _stored_dtype(dtype, itemsize)
        except B2ndError:
            self.close()
            raise
        if self.dtype is None:
            self.close()
            raise B2ndError("b2nd: the file has no NumPy dtype")

    def read_slice(self, start, stop, *, out=None, numthreads=None):
        import operator
        cdef int64_t c_start[8]
        cdef int64_t c_stop[8]
        cdef cnp.ndarray result
        cdef int64_t result_size
        cdef int rc
        cdef int threads = 1 if numthreads is None else max(1, int(numthreads))
        if threads > 32767:
            raise ValueError("numthreads exceeds the native limit")
        start = tuple(operator.index(v) for v in start)
        stop = tuple(operator.index(v) for v in stop)
        if len(start) != len(self.shape) or len(stop) != len(self.shape):
            raise ValueError("start and stop must match the array dimensions")
        for i in range(len(self.shape)):
            if not 0 <= start[i] <= stop[i] <= self.shape[i]:
                raise ValueError(f"slice axis {i} is outside the array")
            c_start[i] = start[i]
            c_stop[i] = stop[i]
        shape = tuple(b - a for a, b in zip(start, stop))
        if out is None:
            result = np.empty(shape, dtype=self.dtype)
        else:
            if not isinstance(out, np.ndarray):
                raise TypeError("out must be a NumPy array")
            if out.shape != shape or out.dtype != self.dtype:
                raise ValueError("out shape and dtype must match the slice")
            if not out.flags.c_contiguous or not out.flags.writeable:
                raise ValueError("out must be writable and C-contiguous")
            result = out
        result_size = result.nbytes
        with self.lock:
            if self.handle == NULL:
                raise ValueError("B2nd reader is closed")
            if result.size:
                with nogil:
                    rc = oc_b2nd_read_slice(self.handle, c_start, c_stop,
                                           result.data, result_size, threads)
                if rc != 0:
                    raise _failure("b2nd read_slice failed", rc)
        return result

    def close(self):
        with self.lock:
            if self.handle != NULL:
                oc_b2nd_close(self.handle)
                self.handle = NULL

    def __dealloc__(self):
        if self.handle != NULL:
            oc_b2nd_close(self.handle)


def check_signature(data) -> bool:
    """A b2nd cframe starts with the blosc2 magic 0x62 0x32 ("b2"). Approx."""
    cdef bytes head
    if isinstance(data, (bytes, bytearray)):
        head = bytes(data[:2])
    else:
        try:
            head = bytes(data)[:2]
        except Exception:
            return False
    # b2nd cframe magic: first byte is the blosc2 frame magic byte 0x62.
    return len(head) >= 1 and head[:1] == b"\x62"
