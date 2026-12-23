# opencodecs/codecs/_zfp.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: language_level = 3

"""Native ZFP codec — fast lossy compression for 1D-4D float / int arrays.

ZFP is the de-facto standard for HPC scientific compression. It supports
three lossy modes plus reversible (lossless):

* **rate**: fixed bits-per-value (predictable size)
* **precision**: fixed bits-of-precision (predictable accuracy)
* **accuracy**: fixed absolute error tolerance (predictable error)
* **reversible**: lossless (use for round-trip integrity)

The encoded blob is fully self-describing: shape, dtype, and mode
metadata are written via ``zfp_write_header(ZFP_HEADER_FULL)``, so
decode reconstructs the array without out-of-band parameters.
"""

from cpython.bytes cimport PyBytes_FromStringAndSize
from libc.stdint cimport uint8_t
from libc.stdlib cimport calloc, free
from libc.string cimport memcpy

import numpy as np
cimport numpy as cnp

from zfp cimport (
    zfp_type, zfp_type_int32, zfp_type_int64, zfp_type_float, zfp_type_double,
    zfp_field, zfp_field_alloc,
    zfp_field_1d, zfp_field_2d, zfp_field_3d, zfp_field_4d,
    zfp_field_free, zfp_field_set_pointer,
    zfp_stream, zfp_stream_open, zfp_stream_close,
    zfp_stream_maximum_size, zfp_stream_rewind,
    zfp_stream_set_bit_stream, zfp_stream_set_reversible,
    zfp_stream_set_rate, zfp_stream_set_precision, zfp_stream_set_accuracy,
    zfp_stream_set_params,
    zfp_compress, zfp_decompress, zfp_write_header, zfp_read_header,
    zfp_stream_rate, zfp_stream_params, zfp_decode_block_float_3,
    zfp_decode_block_double_3, stream_rtell, stream_rseek,
    ZFP_HEADER_FULL,
    bitstream, stream_open, stream_close, stream_size,
)


cnp.import_array()


class ZfpError(RuntimeError, ValueError):
    """Raised on ZFP encode/decode failures."""


_DTYPE_TO_ZFP = {
    np.dtype(np.int32):   zfp_type_int32,
    np.dtype(np.int64):   zfp_type_int64,
    np.dtype(np.float32): zfp_type_float,
    np.dtype(np.float64): zfp_type_double,
}
_ZFP_TO_DTYPE = {v: k for k, v in _DTYPE_TO_ZFP.items()}


cdef int _ndim_from_field(zfp_field* f) nogil:
    if f.nw > 0: return 4
    if f.nz > 0: return 3
    if f.ny > 0: return 2
    return 1


# The most bytes zfp_read_header reads: 148 header bits, in 64-bit words.
_HEADER_BYTES = 24

# zfp.h's ZFP_MIN_EXP, below which a stream is reversible, and ZFP_MAX_PREC.
cdef int _MIN_EXP = -1074
cdef unsigned int _MAX_PREC = 64


cdef const uint8_t[::1] _whole_words(const uint8_t[::1] src):
    """``src``, zero-padded to whole 64-bit words and to a full header.

    zfp reads words and does not know where the buffer ends. Its own
    streams are whole words already and are returned as they are.
    """
    cdef Py_ssize_t n = max(_HEADER_BYTES, (src.shape[0] + 7) // 8 * 8)
    if n == src.shape[0]:
        return src
    return bytes(src) + bytes(n - src.shape[0])


cdef int _check_maxbits(zfp_stream* zstream, zfp_field* field) except -1:
    """Refuse a limit on the bits of a block that zfp would not keep to.

    zfp subtracts the bits a block starts with (a flag, the exponent, and in
    reversible mode the precision) from the limit without looking whether
    that many are left. With fewer the result wraps around, and the block
    then takes, or is written with, as many bits as its values can.
    """
    cdef unsigned int minbits, maxbits, maxprec, start = 0
    cdef int minexp
    zfp_stream_params(zstream, &minbits, &maxbits, &maxprec, &minexp)
    if field.type == zfp_type_float:
        start = 15 if minexp < _MIN_EXP else 9
    elif field.type == zfp_type_double:
        start = 19 if minexp < _MIN_EXP else 12
    elif minexp < _MIN_EXP:
        start = 5 if field.type == zfp_type_int32 else 6
    if maxbits < start:
        raise ZfpError(
            f"zfp: a block of at most {maxbits} bits cannot hold the {start} "
            f"it starts with")
    return 0


cdef size_t _longest(zfp_stream* zstream, zfp_field* field):
    """The most bytes that zfp reads for ``field``.

    zfp_stream_maximum_size counts the precision that the header states,
    and the reversible decoder takes each block's own instead.
    """
    cdef unsigned int minbits, maxbits, maxprec
    cdef int minexp
    cdef size_t size
    zfp_stream_params(zstream, &minbits, &maxbits, &maxprec, &minexp)
    if minexp >= _MIN_EXP:
        return zfp_stream_maximum_size(zstream, field)
    zfp_stream_set_params(zstream, minbits, maxbits, _MAX_PREC, minexp)
    size = zfp_stream_maximum_size(zstream, field)
    zfp_stream_set_params(zstream, minbits, maxbits, maxprec, minexp)
    return size


cdef object _check_blocks(zfp_stream* zstream, zfp_field* field,
                          bitstream* bs, Py_ssize_t srcsize):
    """Refuse a stream too short for the blocks its header claims.

    A block takes at least ``minbits`` bits, and at least one, so this
    also bounds the size of the output. Call it right after
    zfp_read_header. Returns whether every block has the same size, in
    which case the whole stream is known to be there.
    """
    cdef unsigned int minbits, maxbits, maxprec
    cdef int minexp
    _check_maxbits(zstream, field)
    zfp_stream_params(zstream, &minbits, &maxbits, &maxprec, &minexp)
    nblocks = 1
    for n in (field.nx, field.ny, field.nz, field.nw):
        nblocks *= (int(n) + 3) // 4 or 1
    need = int(stream_rtell(bs)) + nblocks * max(int(minbits), 1)
    if field.nx == 0 or need > 8 * int(srcsize):
        raise ZfpError(
            f"zfp: truncated or damaged stream: the header claims {nblocks} "
            f"blocks, at least {(need + 7) // 8} bytes, and there are "
            f"{srcsize}")
    return minbits == maxbits


def encode(arr, *,
           mode: str = "reversible",
           rate=None, precision=None, accuracy=None) -> bytes:
    """ZFP-encode a 1D-4D float or int array.

    Parameters
    ----------
    arr : np.ndarray
        Shape (nx,), (nx, ny), (nx, ny, nz), or (nx, ny, nz, nw).
    mode : str
        "reversible" (lossless), "rate", "precision", or "accuracy".
    rate, precision, accuracy : numeric
        Mode-specific parameter. Required when ``mode`` matches.

    Returns
    -------
    bytes
        Self-describing ZFP stream (with full header).
    """
    cdef:
        cnp.ndarray contig
        zfp_type ztype
        zfp_field* field = NULL
        zfp_stream* zstream = NULL
        bitstream* bs = NULL
        bytes out
        const unsigned char[::1] dst_mv
        size_t cap
        size_t nbytes

    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr)
    contig = np.ascontiguousarray(arr)
    if contig.dtype not in _DTYPE_TO_ZFP:
        raise ValueError(
            f"zfp encode: unsupported dtype {contig.dtype!r}; "
            f"expected int32/int64/float32/float64"
        )
    if contig.ndim < 1 or contig.ndim > 4:
        raise ValueError(
            f"zfp encode: ndim must be 1..4, got {contig.ndim}"
        )

    ztype = _DTYPE_TO_ZFP[contig.dtype]

    cdef unsigned int n0, n1, n2, n3
    cdef void* data_ptr = <void*> contig.data

    if contig.ndim == 1:
        n0 = <unsigned int> contig.shape[0]
        field = zfp_field_1d(data_ptr, ztype, n0)
    elif contig.ndim == 2:
        n0 = <unsigned int> contig.shape[1]   # ZFP uses (nx, ny) where nx is fastest-varying axis
        n1 = <unsigned int> contig.shape[0]
        field = zfp_field_2d(data_ptr, ztype, n0, n1)
    elif contig.ndim == 3:
        n0 = <unsigned int> contig.shape[2]
        n1 = <unsigned int> contig.shape[1]
        n2 = <unsigned int> contig.shape[0]
        field = zfp_field_3d(data_ptr, ztype, n0, n1, n2)
    else:  # ndim == 4
        n0 = <unsigned int> contig.shape[3]
        n1 = <unsigned int> contig.shape[2]
        n2 = <unsigned int> contig.shape[1]
        n3 = <unsigned int> contig.shape[0]
        field = zfp_field_4d(data_ptr, ztype, n0, n1, n2, n3)
    if field == NULL:
        raise ZfpError("zfp_field_*d returned NULL")

    zstream = zfp_stream_open(NULL)
    if zstream == NULL:
        zfp_field_free(field)
        raise ZfpError("zfp_stream_open returned NULL")

    try:
        if mode == "reversible":
            zfp_stream_set_reversible(zstream)
        elif mode == "rate":
            if rate is None:
                raise ValueError("zfp encode: mode='rate' requires rate=...")
            zfp_stream_set_rate(zstream, float(rate), ztype, contig.ndim, 0)
        elif mode == "precision":
            if precision is None:
                raise ValueError("zfp encode: mode='precision' requires precision=...")
            zfp_stream_set_precision(zstream, int(precision))
        elif mode == "accuracy":
            if accuracy is None:
                raise ValueError("zfp encode: mode='accuracy' requires accuracy=...")
            zfp_stream_set_accuracy(zstream, float(accuracy))
        else:
            raise ValueError(
                f"zfp encode: unknown mode {mode!r}; expected reversible/"
                f"rate/precision/accuracy"
            )

        _check_maxbits(zstream, field)
        cap = zfp_stream_maximum_size(zstream, field)
        out = PyBytes_FromStringAndSize(NULL, <Py_ssize_t> cap)
        # Same memoryview-cast trick that _zstd.pyx uses: a uint8
        # memoryview onto the bytes object lets the Cython compiler
        # route writes through the buffer-export path, which lines
        # up better with libzfp's page-fault pattern than the raw
        # PyBytes_AsString pointer. ~5-10 us / encode on a 56 KB
        # output (Apple silicon).
        dst_mv = out
        bs = stream_open(<void*> &dst_mv[0], cap)
        if bs == NULL:
            raise ZfpError("stream_open returned NULL")
        zfp_stream_set_bit_stream(zstream, bs)
        zfp_stream_rewind(zstream)

        if zfp_write_header(zstream, field, ZFP_HEADER_FULL) == 0:
            raise ZfpError("zfp_write_header failed")
        with nogil:
            nbytes = zfp_compress(zstream, field)
        if nbytes == 0:
            raise ZfpError("zfp_compress failed")
        out_size = <Py_ssize_t> stream_size(bs)
    finally:
        if bs != NULL:
            stream_close(bs)
        if zstream != NULL:
            zfp_stream_close(zstream)
        if field != NULL:
            zfp_field_free(field)
    # Drop the memoryview before the slice so it doesn't keep an
    # export alive across the slice copy.
    del dst_mv
    return out[:out_size]


def decode_block(data, index: int, *, out=None):
    """Decode one 4x4x4 block of a 3-D fixed-rate stream, by index.

    This is the random access fixed-rate mode exists for. Every block
    occupies the same number of bits, so block N begins at a computed
    bit offset and reaching it is a seek: no block before it is
    touched. The variable-rate modes (precision, accuracy, reversible)
    pack blocks at whatever size they need, so there is no arithmetic
    to do and this refuses them by name rather than returning
    something wrong.

    Blocks are numbered in the order zfp stores them, which is
    x-fastest over the block grid: block index
    ``(kb * nby + jb) * nbx + ib`` covers the 4x4x4 cube at block
    coordinates (ib, jb, kb).

    Returns a (4, 4, 4) array. Blocks on the far edge of an array whose
    dimensions are not multiples of 4 are padded by the encoder, so the
    padding comes back too; the caller knows the real extent from
    ``decode_info``.
    """
    cdef:
        const uint8_t[::1] src
        Py_ssize_t srcsize
        zfp_field* field = NULL
        zfp_stream* zstream = NULL
        bitstream* bs = NULL
        cnp.ndarray out_arr
        double rate
        unsigned long long base_offset, block_bits
        int ndim
        size_t nbx, nby, nbz, nblocks
        int is_double
        size_t got

    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)
    srcsize = src.shape[0]
    if srcsize == 0:
        raise ZfpError("empty zfp stream")
    src = _whole_words(src)

    bs = stream_open(<void*> &src[0], <size_t> src.shape[0])
    if bs == NULL:
        raise ZfpError("stream_open returned NULL")
    zstream = zfp_stream_open(bs)
    if zstream == NULL:
        stream_close(bs)
        raise ZfpError("zfp_stream_open returned NULL")
    field = zfp_field_alloc()
    if field == NULL:
        zfp_stream_close(zstream)
        stream_close(bs)
        raise ZfpError("zfp_field_alloc returned NULL")
    try:
        if zfp_read_header(zstream, field, ZFP_HEADER_FULL) == 0:
            raise ZfpError("zfp_read_header failed (full header missing)")
        _check_blocks(zstream, field, bs, srcsize)
        ndim = _ndim_from_field(field)
        if ndim != 3:
            raise ZfpError(
                f"zfp decode_block: only 3-D streams are supported, "
                f"this one is {ndim}-D")
        if field.type == zfp_type_float:
            is_double = 0
        elif field.type == zfp_type_double:
            is_double = 1
        else:
            raise ZfpError(
                "zfp decode_block: only float and double streams are "
                "supported")

        # Fixed-rate is the only mode where a block has a computable
        # position. zfp_stream_rate returns 0 for the others.
        rate = zfp_stream_rate(zstream, 3)
        if rate <= 0:
            raise ZfpError(
                "zfp decode_block: this stream is not fixed-rate, so "
                "blocks have no computable position; re-encode with "
                "rate= to get random access")
        # bits per block = rate (bits/value) * 4**3 values.
        block_bits = <unsigned long long>(rate * 64.0 + 0.5)

        nbx = (<size_t> field.nx + 3) // 4
        nby = (<size_t> field.ny + 3) // 4 if field.ny else 1
        nbz = (<size_t> field.nz + 3) // 4 if field.nz else 1
        nblocks = nbx * nby * nbz
        idx = int(index)
        if idx < 0:
            idx += <Py_ssize_t> nblocks
        if not 0 <= idx < <Py_ssize_t> nblocks:
            raise IndexError(
                f"zfp: block {index} out of range for {nblocks}")

        # Where block 0 starts: whatever the header consumed.
        base_offset = stream_rtell(bs)

        if out is not None:
            if not isinstance(out, np.ndarray):
                raise ZfpError("zfp decode_block: out= must be an ndarray")
            if out.shape != (4, 4, 4):
                raise ZfpError(
                    f"zfp decode_block: out= shape {out.shape} is not (4, 4, 4)")
            expected = np.float64 if is_double else np.float32
            if out.dtype != expected:
                raise ZfpError(
                    f"zfp decode_block: out= dtype {out.dtype} does not "
                    f"match the stream's {np.dtype(expected)}")
            if not out.flags['C_CONTIGUOUS']:
                raise ZfpError("zfp decode_block: out= must be C-contiguous")
            out_arr = out
        else:
            out_arr = np.empty(
                (4, 4, 4), dtype=np.float64 if is_double else np.float32)

        stream_rseek(bs, base_offset + <unsigned long long> idx * block_bits)
        with nogil:
            if is_double:
                got = zfp_decode_block_double_3(
                    zstream, <double*> cnp.PyArray_DATA(out_arr))
            else:
                got = zfp_decode_block_float_3(
                    zstream, <float*> cnp.PyArray_DATA(out_arr))
        if got == 0:
            raise ZfpError(f"zfp_decode_block returned 0 for block {idx}")
        if stream_rtell(bs) > 8 * <size_t> srcsize:
            raise ZfpError(f"zfp: block {idx} runs past the end of the stream")
        return out_arr
    finally:
        if field != NULL:
            zfp_field_free(field)
        if zstream != NULL:
            zfp_stream_close(zstream)
        if bs != NULL:
            stream_close(bs)


def decode_block_range(data, start: int, stop: int, out):
    """Decode blocks ``[start, stop)`` into ``out``, shaped (n, 4, 4, 4).

    The entry point the threaded decode is built on. One stream is
    opened for the whole range and seeked once, so a run of blocks
    costs one header parse rather than one per block.

    Threads each call this on their own range with their own stream: a
    zfp_stream carries a read position, so two threads cannot share
    one. The header parse per thread is the price, and it is a few
    dozen bytes against however many blocks the range holds.
    """
    cdef:
        const uint8_t[::1] src
        Py_ssize_t srcsize
        zfp_field* field = NULL
        zfp_stream* zstream = NULL
        bitstream* bs = NULL
        cnp.ndarray out_arr
        double rate
        unsigned long long base_offset, block_bits
        int is_double
        Py_ssize_t i, n
        float* fp
        double* dp
        size_t got = 1

    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)
    srcsize = src.shape[0]
    if srcsize == 0:
        raise ZfpError("empty zfp stream")
    src = _whole_words(src)
    if stop <= start or start < 0:
        raise ValueError(f"zfp: bad block range [{start}:{stop})")
    n = stop - start
    if not isinstance(out, np.ndarray) or out.shape != (n, 4, 4, 4):
        raise ZfpError(
            f"zfp decode_block_range: out= must be an ndarray of shape "
            f"({n}, 4, 4, 4)")
    if not out.flags['C_CONTIGUOUS']:
        raise ZfpError("zfp decode_block_range: out= must be C-contiguous")
    out_arr = out

    bs = stream_open(<void*> &src[0], <size_t> src.shape[0])
    zstream = zfp_stream_open(bs)
    field = zfp_field_alloc()
    try:
        if zfp_read_header(zstream, field, ZFP_HEADER_FULL) == 0:
            raise ZfpError("zfp_read_header failed (full header missing)")
        _check_blocks(zstream, field, bs, srcsize)
        if _ndim_from_field(field) != 3:
            raise ZfpError("zfp decode_block_range: only 3-D streams")
        if field.type == zfp_type_float:
            is_double = 0
        elif field.type == zfp_type_double:
            is_double = 1
        else:
            raise ZfpError("zfp decode_block_range: only float and double")
        if out_arr.dtype != (np.float64 if is_double else np.float32):
            raise ZfpError(
                f"zfp decode_block_range: out= dtype {out_arr.dtype} does "
                f"not match the stream")
        rate = zfp_stream_rate(zstream, 3)
        if rate <= 0:
            raise ZfpError(
                "zfp decode_block_range: this stream is not fixed-rate")
        block_bits = <unsigned long long>(rate * 64.0 + 0.5)
        base_offset = stream_rtell(bs)
        if int(base_offset) + int(stop) * int(block_bits) > 8 * int(srcsize):
            raise ZfpError(
                f"zfp decode_block_range: blocks [{start}:{stop}) run past "
                f"the end of the stream")
        stream_rseek(
            bs, base_offset + <unsigned long long> start * block_bits)
        if is_double:
            dp = <double*> cnp.PyArray_DATA(out_arr)
            with nogil:
                for i in range(n):
                    got = zfp_decode_block_double_3(zstream, dp + i * 64)
                    if got == 0:
                        break
        else:
            fp = <float*> cnp.PyArray_DATA(out_arr)
            with nogil:
                for i in range(n):
                    got = zfp_decode_block_float_3(zstream, fp + i * 64)
                    if got == 0:
                        break
        if got == 0:
            raise ZfpError(
                f"zfp_decode_block returned 0 inside [{start}:{stop})")
        if stream_rtell(bs) > 8 * <size_t> srcsize:
            raise ZfpError(
                f"zfp: blocks [{start}:{stop}) run past the end of the stream")
        return out_arr
    finally:
        if field != NULL:
            zfp_field_free(field)
        if zstream != NULL:
            zfp_stream_close(zstream)
        if bs != NULL:
            stream_close(bs)


def block_grid(data) -> dict:
    """Block geometry of a stream, without decoding anything.

    Returns the block counts per axis, the total, whether the stream is
    fixed-rate (the only mode with addressable blocks) and its rate.
    """
    cdef:
        const uint8_t[::1] src
        Py_ssize_t srcsize
        zfp_field* field = NULL
        zfp_stream* zstream = NULL
        bitstream* bs = NULL
        double rate
        int ndim

    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)
    srcsize = src.shape[0]
    if srcsize == 0:
        raise ZfpError("empty zfp stream")
    src = _whole_words(src)
    bs = stream_open(<void*> &src[0], <size_t> src.shape[0])
    zstream = zfp_stream_open(bs)
    field = zfp_field_alloc()
    try:
        if zfp_read_header(zstream, field, ZFP_HEADER_FULL) == 0:
            raise ZfpError("zfp_read_header failed (full header missing)")
        _check_blocks(zstream, field, bs, srcsize)
        ndim = _ndim_from_field(field)
        rate = zfp_stream_rate(zstream, ndim)
        nbx = (int(field.nx) + 3) // 4
        nby = ((int(field.ny) + 3) // 4) if field.ny else 1
        nbz = ((int(field.nz) + 3) // 4) if field.nz else 1
        # The real extent, so a caller assembling from blocks can trim
        # the padding the encoder added to the edge blocks. Reported
        # slowest-axis-first to match what decode() returns.
        shape = tuple(int(v) for v in (field.nz, field.ny, field.nx)
                      if v)[-ndim:] if ndim else ()
        return {
            'ndim': ndim,
            'shape': shape,
            'blocks': (nbz, nby, nbx),
            'n_blocks': nbx * nby * nbz,
            'fixed_rate': rate > 0,
            'rate': float(rate),
        }
    finally:
        if field != NULL:
            zfp_field_free(field)
        if zstream != NULL:
            zfp_stream_close(zstream)
        if bs != NULL:
            stream_close(bs)


def decode(data, *, out=None) -> 'np.ndarray':
    """Decode a self-describing ZFP stream.

    ``out=`` is a preallocated ndarray; zfp writes into the caller's
    buffer directly via zfp_field_set_pointer. See ``_png.decode`` for
    the full contract.
    """
    cdef:
        const uint8_t[::1] src
        Py_ssize_t srcsize
        zfp_field* field = NULL
        zfp_stream* zstream = NULL
        bitstream* bs = NULL
        size_t rc, room
        void* padded = NULL
        unsigned long long header_bits
        cnp.ndarray out_arr

    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)
    srcsize = src.shape[0]
    if srcsize == 0:
        raise ZfpError("empty zfp stream")
    src = _whole_words(src)

    bs = stream_open(<void*> &src[0], <size_t> src.shape[0])
    if bs == NULL:
        raise ZfpError("stream_open returned NULL")

    zstream = zfp_stream_open(bs)
    if zstream == NULL:
        stream_close(bs)
        raise ZfpError("zfp_stream_open returned NULL")

    field = zfp_field_alloc()
    if field == NULL:
        zfp_stream_close(zstream)
        stream_close(bs)
        raise ZfpError("zfp_field_alloc returned NULL")

    try:
        if zfp_read_header(zstream, field, ZFP_HEADER_FULL) == 0:
            raise ZfpError("zfp_read_header failed (full header missing)")
        fixed_size = _check_blocks(zstream, field, bs, srcsize)

        # Translate ZFP field's (nx, ny, nz, nw) — fastest-axis-first — to
        # numpy shape (slowest-axis-first).
        ndim = _ndim_from_field(field)
        if ndim == 1:
            shape = (int(field.nx),)
        elif ndim == 2:
            shape = (int(field.ny), int(field.nx))
        elif ndim == 3:
            shape = (int(field.nz), int(field.ny), int(field.nx))
        else:
            shape = (int(field.nw), int(field.nz), int(field.ny), int(field.nx))

        if field.type not in _ZFP_TO_DTYPE:
            raise ZfpError(f"zfp stream has unsupported type {int(field.type)}")
        dtype = _ZFP_TO_DTYPE[field.type]

        if out is not None:
            if not isinstance(out, np.ndarray):
                raise TypeError(
                    f"zfp decode: out= must be an ndarray, "
                    f"got {type(out).__name__}")
            if out.shape != shape:
                raise ValueError(
                    f"zfp decode: out= shape {out.shape} does not match "
                    f"expected {shape}")
            if out.dtype != dtype:
                raise ValueError(
                    f"zfp decode: out= dtype {out.dtype} does not match "
                    f"expected {dtype}")
            if not out.flags['C_CONTIGUOUS']:
                raise ValueError("zfp decode: out= must be C-contiguous")
            out_arr = out
        else:
            out_arr = np.empty(shape, dtype=dtype)
        zfp_field_set_pointer(field, <void*> out_arr.data)

        # A stream of unequal blocks says nowhere how long it is, and zfp
        # does not stop at the end of the buffer. Reading a truncated one
        # stays inside a zeroed copy of the largest size these blocks can
        # take (untouched, those pages cost nothing); below, having read
        # past the real end is an error.
        header_bits = stream_rtell(bs)
        room = _longest(zstream, field)
        if not fixed_size and room > <size_t> src.shape[0]:
            padded = calloc(room, 1)
            if padded == NULL:
                raise MemoryError(f"zfp decode: no {room} bytes of workspace")
            memcpy(padded, &src[0], <size_t> srcsize)
            stream_close(bs)
            bs = stream_open(padded, room)
            if bs == NULL:
                raise ZfpError("stream_open returned NULL")
            zfp_stream_set_bit_stream(zstream, bs)
            stream_rseek(bs, header_bits)

        # zfp works over the bit stream and the field pointer, both
        # raw, and touches nothing Python. Held, the GIL made every
        # caller decoding blocks on threads measure 1.00x.
        with nogil:
            rc = zfp_decompress(zstream, field)
        if rc == 0:
            raise ZfpError("zfp_decompress failed")
        # rc is where decoding stopped, in bytes, as whole words.
        if rc > <size_t> src.shape[0]:
            raise ZfpError(
                f"zfp: truncated or damaged stream: decoding read {rc} "
                f"bytes, and there are {srcsize}")
        if not fixed_size and rc > <size_t> srcsize:
            # The last word is incomplete. That is a whole stream if a zfp
            # built for 8-bit words wrote it, and a truncated one if the
            # missing bytes matter: see whether they change the result.
            tail = bytearray(src)
            tail[srcsize:] = b"\xff" * (len(tail) - srcsize)
            again = decode(tail, out=np.empty_like(out_arr))
            if again.tobytes() != out_arr.tobytes():
                raise ZfpError("zfp: truncated stream")
    finally:
        if field != NULL:
            zfp_field_free(field)
        if zstream != NULL:
            zfp_stream_close(zstream)
        if bs != NULL:
            stream_close(bs)
        free(padded)
    return out_arr


def check_signature(data) -> bool:
    """ZFP magic word: bytes 'zfp' (0x7A, 0x66, 0x70) at the start."""
    cdef bytes head
    if isinstance(data, (bytes, bytearray)):
        head = bytes(data[:3])
    else:
        try:
            head = bytes(data)[:3]
        except Exception:
            return False
    # ZFP_MAGIC_BITS = 32; the magic word has "zfp" + version byte.
    return head == b"zfp"
