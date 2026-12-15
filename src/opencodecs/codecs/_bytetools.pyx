# opencodecs/codecs/_bytetools.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: language_level = 3

"""Tight nogil helpers for byte-level data shuffling.

Used by the CZI reader (and potentially other parsers) to undo the
"byte-plane" shuffling that compressors apply before zstd. Doing this
in Cython with nogil is ~50× faster than numpy's transpose+copy AND
runs in parallel across threads (vs the GIL-serialized numpy path).
"""

from cpython.bytes cimport PyBytes_FromStringAndSize, PyBytes_AsString
from libc.stdint cimport uint8_t, uint16_t, uint32_t, uint64_t
cimport cython

cdef extern from "Python.h":
    const Py_ssize_t PY_SSIZE_T_MAX

cdef extern from "oc_hugepage.h" nogil:
    void oc_advise_hugepages(void* p, size_t n)

cdef extern from "byteplanes.h" nogil:
    void oc_shuffle(uint8_t* dst, const uint8_t* src, size_t plane,
                    size_t count, size_t k)
    void oc_unshuffle(uint8_t* dst, const uint8_t* src, size_t plane,
                      size_t count, size_t k)


cdef Py_ssize_t _plane_bytes(Py_ssize_t itemsize, Py_ssize_t n_elements) except -1:
    """itemsize * n_elements, refusing arguments whose product would not
    fit. A product that wrapped could equal len(data) and let the length
    check pass while the kernels walked n_elements far past the buffers."""
    if itemsize < 1:
        raise ValueError(f"itemsize must be >= 1, got {itemsize}")
    if n_elements < 0 or n_elements > PY_SSIZE_T_MAX // itemsize:
        raise ValueError(f"n_elements must be in [0, {PY_SSIZE_T_MAX // itemsize}] "
                         f"for itemsize {itemsize}, got {n_elements}")
    return itemsize * n_elements


def byteshuffle_encode(data, int itemsize, Py_ssize_t n_elements, *, out=None):
    """Byte-plane shuffle (inverse of :func:`byteshuffle_decode`).

    Rearranges memory from natural ``[e0_byte0, e0_byte1, ..., e0_byte{k-1},
    e1_byte0, ...]`` layout into ``[byte0_of_e0, byte0_of_e1, ..., byte0_of_e_{n-1},
    byte1_of_e0, byte1_of_e1, ...]`` — the format that compresses better
    under zstd / lz4 / deflate because byte-plane streams are more
    redundant than interleaved-byte streams.

    Parameters
    ----------
    data : buffer-protocol object
        Source bytes; length must equal ``itemsize * n_elements``.
    itemsize, n_elements : int
        Same as :func:`byteshuffle_decode`.
    out : int | bytearray | memoryview | None, optional
        See ``_zstd.decode`` for the full ``out=`` contract.
    """
    cdef:
        const uint8_t[::1] src
        uint8_t[::1] out_view
        const uint8_t* sp
        uint8_t* dp
        Py_ssize_t n = n_elements
        Py_ssize_t k = itemsize
        Py_ssize_t total
        bytes out_bytes

    total = _plane_bytes(itemsize, n_elements)
    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)
    if <Py_ssize_t> src.shape[0] != total:
        raise ValueError(
            f"data length {src.shape[0]} != itemsize ({itemsize}) "
            f"* n_elements ({n_elements}) = {total}"
        )
    if total == 0:
        if out is None or isinstance(out, int):
            return b''
        return out[:0]

    if out is not None and not isinstance(out, int):
        try:
            out_view = out
        except (TypeError, ValueError, BufferError) as e:
            raise TypeError(
                f"byteshuffle_encode: out= must be int or writable buffer, "
                f"got {type(out).__name__}"
            ) from e
        if out_view.shape[0] < total:
            raise ValueError(
                f"byteshuffle_encode: out= buffer is {out_view.shape[0]} "
                f"bytes but output is {total} bytes")
        dp = &out_view[0]
    else:
        if isinstance(out, int) and out < total:
            raise ValueError(
                f"byteshuffle_encode: out=int({out}) is less than the "
                f"required {total} bytes")
        out_bytes = PyBytes_FromStringAndSize(NULL, total)
        dp = <uint8_t*> PyBytes_AsString(out_bytes)
    sp = &src[0]
    with nogil:
        oc_shuffle(dp, sp, <size_t> n, <size_t> n, <size_t> k)

    if out is not None and not isinstance(out, int):
        del out_view
        return out[:total]
    return out_bytes


def byteshuffle_decode(data, int itemsize, Py_ssize_t n_elements, *, out=None):
    """Inverse byte-plane shuffle.

    Input bytes layout (the format zstd-with-byteshuffle leaves behind):

        [byte0_of_e0, byte0_of_e1, ..., byte0_of_e_{n-1},
         byte1_of_e0, byte1_of_e1, ..., byte1_of_e_{n-1},
         ...
         byte{itemsize-1}_of_e0, ..., byte{itemsize-1}_of_e_{n-1}]

    Output: bytes interleaved as [e0_byte0, e0_byte1, ..., e0_byte{itemsize-1},
                                   e1_byte0, ...] which is the natural memory
    layout for an array of ``n_elements`` ``itemsize``-byte values.

    Parameters
    ----------
    data : buffer-protocol object
        Source bytes; length must equal ``itemsize * n_elements``.
    itemsize : int
        Bytes per element (1 = no-op, 2 = uint16/int16, 4 = uint32/float32, ...).
    n_elements : int
        Number of elements.
    out : int | bytearray | memoryview | None, optional
        See ``_zstd.decode`` for the full ``out=`` contract. Output
        size is always ``itemsize * n_elements`` bytes.
    """
    cdef:
        const uint8_t[::1] src
        uint8_t[::1] out_view             # writable view of caller buffer
        const uint8_t* sp
        uint8_t* dp
        Py_ssize_t n = n_elements
        Py_ssize_t k = itemsize
        Py_ssize_t total
        bytes out_bytes

    total = _plane_bytes(itemsize, n_elements)

    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)

    if <Py_ssize_t> src.shape[0] != total:
        raise ValueError(
            f"data length {src.shape[0]} != itemsize ({itemsize}) "
            f"* n_elements ({n_elements}) = {total}"
        )

    if total == 0:
        if out is None or isinstance(out, int):
            return b''
        return out[:0]

    # Resolve output destination.
    if out is not None and not isinstance(out, int):
        try:
            out_view = out
        except (TypeError, ValueError, BufferError) as e:
            raise TypeError(
                f"byteshuffle_decode: out= must be int or writable buffer, "
                f"got {type(out).__name__}"
            ) from e
        if out_view.shape[0] < total:
            raise ValueError(
                f"byteshuffle_decode: out= buffer is {out_view.shape[0]} "
                f"bytes but output is {total} bytes")
        dp = &out_view[0]
    else:
        if isinstance(out, int) and out < total:
            raise ValueError(
                f"byteshuffle_decode: out=int({out}) is less than the "
                f"required {total} bytes")
        out_bytes = PyBytes_FromStringAndSize(NULL, total)
        dp = <uint8_t*> PyBytes_AsString(out_bytes)
    sp = &src[0]
    with nogil:
        oc_unshuffle(dp, sp, <size_t> n, <size_t> n, <size_t> k)

    if out is not None and not isinstance(out, int):
        del out_view
        return out[:total]
    return out_bytes


# ---------------------------------------------------------------------------
# Delta predictor: prefix sum along the last (contiguous) axis
# ---------------------------------------------------------------------------
#
# numpy has cumsum, and for this shape it is 5.5x slower than a plain C
# loop: 34.6 ms against 6.3 ms on 17 MB of uint8. A prefix sum is serial,
# so neither version vectorizes; the difference is that np.cumsum carries
# per-element dispatch that a specialized loop does not. This is the same
# specialization argument as libspng's filter_scanline, applied to a
# numpy call rather than to a switch.
#
# Encode does not need a kernel: np.roll allocates a whole shifted copy,
# and replacing it with a slice-subtract already matches the reference
# exactly. Only decode was worth compiling.

ctypedef fused delta_t:
    cython.uchar
    cython.schar
    cython.ushort
    cython.short
    cython.uint
    cython.int
    cython.ulonglong
    cython.longlong


cdef void _chains(delta_t* p0, Py_ssize_t rows, Py_ssize_t n, Py_ssize_t dist,
                  bint use_xor) noexcept nogil:
    """Running sum (or XOR) along each of ``rows`` rows of ``n`` over
    ``dist`` > 1 interleaved chains, each walked with its running value in
    a register.

    Only the value's low bits are stored, which agrees with the dtype's
    wrapping arithmetic for every width and signedness. Rereading
    ``p[i - dist]`` instead makes every step wait on the store before it:
    4096 rows of 12288 uint8 with dist=3 measured 83.4 against 14.5 ms on
    GCC, 80.8 against 25.7 ms on MSVC, and level on Apple Clang.
    """
    cdef Py_ssize_t r, i, start
    cdef uint64_t acc
    cdef delta_t* p
    for r in range(rows):
        p = p0 + r * n
        for start in range(dist if dist < n else n):
            acc = <uint64_t> p[start]
            i = start + dist
            if use_xor:
                while i < n:
                    acc = acc ^ <uint64_t> p[i]
                    p[i] = <delta_t> acc
                    i += dist
            else:
                while i < n:
                    acc = acc + <uint64_t> p[i]
                    p[i] = <delta_t> acc
                    i += dist


cdef void _triples(delta_t* p0, Py_ssize_t rows, Py_ssize_t n,
                   bint use_xor) noexcept nogil:
    """``_chains`` for ``dist`` == 3 (three interleaved channels): all three
    chains in one pass over the row, a register each.

    Three independent sums per step instead of one, and one loop test per
    three elements. On 4096 rows of 12288 uint8 this measured 12.6 against
    15.2 ms with GCC (Zen 2), 9.9 against 22.9 with Apple Clang, and 17.8
    against 24.9 with MSVC 14.51 (Kaby Lake). Two and four channels have
    their own kernels below.
    """
    cdef Py_ssize_t r, i
    cdef uint64_t a0, a1, a2
    cdef delta_t* p
    if n <= 3:
        return   # every chain is a single element
    for r in range(rows):
        p = p0 + r * n
        a0 = <uint64_t> p[0]
        a1 = <uint64_t> p[1]
        a2 = <uint64_t> p[2]
        i = 3
        if use_xor:
            while i + 3 <= n:
                a0 = a0 ^ <uint64_t> p[i]; p[i] = <delta_t> a0
                a1 = a1 ^ <uint64_t> p[i + 1]; p[i + 1] = <delta_t> a1
                a2 = a2 ^ <uint64_t> p[i + 2]; p[i + 2] = <delta_t> a2
                i += 3
            if i < n:
                p[i] = <delta_t> (a0 ^ <uint64_t> p[i])
            if i + 1 < n:
                p[i + 1] = <delta_t> (a1 ^ <uint64_t> p[i + 1])
        else:
            while i + 3 <= n:
                a0 = a0 + <uint64_t> p[i]; p[i] = <delta_t> a0
                a1 = a1 + <uint64_t> p[i + 1]; p[i + 1] = <delta_t> a1
                a2 = a2 + <uint64_t> p[i + 2]; p[i + 2] = <delta_t> a2
                i += 3
            if i < n:
                p[i] = <delta_t> (a0 + <uint64_t> p[i])
            if i + 1 < n:
                p[i + 1] = <delta_t> (a1 + <uint64_t> p[i + 1])


cdef void _twos(delta_t* p0, Py_ssize_t rows, Py_ssize_t n,
                bint use_xor) noexcept nogil:
    """``_chains`` for ``dist`` == 2: both chains in one pass, a register
    each, over a counted loop.

    ``_chains``' loop is one element per step, 20 bytes of code under
    MSVC, and whether its branch straddles a 32-byte line moved with
    unrelated edits to this file: MSVC 14.51 builds of the same kernel ran
    16.6 or 19.2 ms on Kaby Lake. Two elements per step leave the loop
    bound by its stores instead. On 4096 rows of 8192 uint8 this measured
    9.2 against 10.5 ms with GCC (Zen 2), 6.6 against 15.3 with Apple Clang
    and 10.4 against 19.6 with MSVC 14.51 (Kaby Lake). A test of ``i + 2
    <= n`` on each step instead of a count cost MSVC two instructions.
    """
    cdef Py_ssize_t r, k, steps = (n - 2) // 2
    cdef uint64_t a0, a1
    cdef delta_t* q
    for r in range(rows):
        q = p0 + r * n
        a0 = <uint64_t> q[0]
        a1 = <uint64_t> q[1]
        q += 2
        if use_xor:
            for k in range(steps):
                a0 = a0 ^ <uint64_t> q[0]; q[0] = <delta_t> a0
                a1 = a1 ^ <uint64_t> q[1]; q[1] = <delta_t> a1
                q += 2
            if n % 2:
                q[0] = <delta_t> (a0 ^ <uint64_t> q[0])
        else:
            for k in range(steps):
                a0 = a0 + <uint64_t> q[0]; q[0] = <delta_t> a0
                a1 = a1 + <uint64_t> q[1]; q[1] = <delta_t> a1
                q += 2
            if n % 2:
                q[0] = <delta_t> (a0 + <uint64_t> q[0])


cdef void _quads(delta_t* p0, Py_ssize_t rows, Py_ssize_t n,
                 bint use_xor) noexcept nogil:
    """``_chains`` for ``dist`` == 4 (RGBA): all four chains in one pass,
    each with its own register and its own pointer.

    Through one pointer, GCC merges the four narrow stores of a step into
    one word built from shifts and ORs, which ran 10% slower than
    ``_chains``; with a pointer each it cannot see that they touch. On 4096
    rows of 16384 uint8 this measured 16.7 against 19.8 ms with GCC (Zen
    2), 12.3 against 30.8 with Apple Clang and 21.3 against 39.2 with MSVC
    14.51 (Kaby Lake).
    """
    cdef Py_ssize_t r, k, steps = (n - 4) // 4, rest = (n - 4) % 4
    cdef uint64_t a0, a1, a2, a3
    cdef delta_t* q0
    cdef delta_t* q1
    cdef delta_t* q2
    cdef delta_t* q3
    for r in range(rows):
        q0 = p0 + r * n
        a0 = <uint64_t> q0[0]
        a1 = <uint64_t> q0[1]
        a2 = <uint64_t> q0[2]
        a3 = <uint64_t> q0[3]
        q0 += 4
        q1 = q0 + 1
        q2 = q0 + 2
        q3 = q0 + 3
        if use_xor:
            for k in range(steps):
                a0 = a0 ^ <uint64_t> q0[0]; q0[0] = <delta_t> a0; q0 += 4
                a1 = a1 ^ <uint64_t> q1[0]; q1[0] = <delta_t> a1; q1 += 4
                a2 = a2 ^ <uint64_t> q2[0]; q2[0] = <delta_t> a2; q2 += 4
                a3 = a3 ^ <uint64_t> q3[0]; q3[0] = <delta_t> a3; q3 += 4
            if rest > 0:
                q0[0] = <delta_t> (a0 ^ <uint64_t> q0[0])
            if rest > 1:
                q1[0] = <delta_t> (a1 ^ <uint64_t> q1[0])
            if rest > 2:
                q2[0] = <delta_t> (a2 ^ <uint64_t> q2[0])
        else:
            for k in range(steps):
                a0 = a0 + <uint64_t> q0[0]; q0[0] = <delta_t> a0; q0 += 4
                a1 = a1 + <uint64_t> q1[0]; q1[0] = <delta_t> a1; q1 += 4
                a2 = a2 + <uint64_t> q2[0]; q2[0] = <delta_t> a2; q2 += 4
                a3 = a3 + <uint64_t> q3[0]; q3[0] = <delta_t> a3; q3 += 4
            if rest > 0:
                q0[0] = <delta_t> (a0 + <uint64_t> q0[0])
            if rest > 1:
                q1[0] = <delta_t> (a1 + <uint64_t> q1[0])
            if rest > 2:
                q2[0] = <delta_t> (a2 + <uint64_t> q2[0])


cdef void _pairs(delta_t* p0, Py_ssize_t rows, Py_ssize_t n,
                 bint use_xor) noexcept nogil:
    """Running sum (or XOR) along each of ``rows`` rows of ``n``, the
    running value in a register and two elements per counted step.

    The obvious ``p[i] += p[i - 1]`` leaves the register to the compiler,
    and they disagree: MSVC rereads the element it just stored, and GCC's
    code for it moved between 5.5 and 7.1 ms with unrelated edits
    elsewhere in this file. On 4096 x 4096 uint16 this form measured 5.9
    against 26.5 ms on MSVC and 5.1 against 7.1 on GCC. Stepping by four
    lets GCC merge the four stores into one built from shifts, which
    loses on x86. Apple Clang unrolls the obvious loop itself and was up
    to 3% slower here on 2-D input, level on 1-D.
    """
    cdef Py_ssize_t r, k
    cdef uint64_t acc
    cdef delta_t* q
    for r in range(rows):
        q = p0 + r * n
        acc = <uint64_t> q[0]
        q += 1
        if use_xor:
            for k in range((n - 1) // 2):
                acc = acc ^ <uint64_t> q[0]; q[0] = <delta_t> acc
                acc = acc ^ <uint64_t> q[1]; q[1] = <delta_t> acc
                q += 2
            if (n - 1) % 2:
                q[0] = <delta_t>(acc ^ <uint64_t> q[0])
        else:
            for k in range((n - 1) // 2):
                acc = acc + <uint64_t> q[0]; q[0] = <delta_t> acc
                acc = acc + <uint64_t> q[1]; q[1] = <delta_t> acc
                q += 2
            if (n - 1) % 2:
                q[0] = <delta_t>(acc + <uint64_t> q[0])


def delta_decode_inplace(delta_t[:, ::1] arr, Py_ssize_t dist=1):
    """In-place prefix sum along the last axis, wrapping like the dtype.

    ``arr`` is (rows, n) and C-contiguous, which is what the codec
    reshapes any axis into before calling. Wraparound is what the format
    means by delta on unsigned types, and C's unsigned arithmetic is
    already modular, so nothing special is needed to get it.
    """
    cdef Py_ssize_t rows = arr.shape[0]
    cdef Py_ssize_t n = arr.shape[1]
    if n < 2 or dist < 1 or dist >= n:
        # dist >= n: no element has one dist before it, and start + dist
        # would overflow for a dist near PY_SSIZE_T_MAX.
        return
    with nogil:
        if dist == 1:
            _pairs(&arr[0, 0], rows, n, False)
        elif dist == 2:
            _twos(&arr[0, 0], rows, n, False)
        elif dist == 3:
            _triples(&arr[0, 0], rows, n, False)
        elif dist == 4:
            _quads(&arr[0, 0], rows, n, False)
        else:
            _chains(&arr[0, 0], rows, n, dist, False)


def xor_decode_inplace(delta_t[:, ::1] arr, Py_ssize_t dist=1):
    """Running XOR along the last axis, the sibling of the prefix sum.

    np.bitwise_xor.accumulate has the same per-element dispatch cost as
    np.cumsum, and the same 5x gap against a specialized loop. XOR needs
    no wraparound reasoning -- it cannot carry -- so this is the simpler
    of the two.
    """
    cdef Py_ssize_t rows = arr.shape[0]
    cdef Py_ssize_t n = arr.shape[1]
    if n < 2 or dist < 1 or dist >= n:
        # dist >= n: no element has one dist before it, and start + dist
        # would overflow for a dist near PY_SSIZE_T_MAX.
        return
    with nogil:
        if dist == 1:
            _pairs(&arr[0, 0], rows, n, True)
        elif dist == 2:
            _twos(&arr[0, 0], rows, n, True)
        elif dist == 3:
            _triples(&arr[0, 0], rows, n, True)
        elif dist == 4:
            _quads(&arr[0, 0], rows, n, True)
        else:
            _chains(&arr[0, 0], rows, n, dist, True)


cdef uint32_t _crc32c_table[256]


cdef void _initialize_crc32c() noexcept nogil:
    cdef unsigned int index, bit
    cdef uint32_t value
    for index in range(256):
        value = index
        for bit in range(8):
            if value & 1:
                value = (value >> 1) ^ <uint32_t> 0x82f63b78
            else:
                value >>= 1
        _crc32c_table[index] = value


_initialize_crc32c()


def crc32c(data):
    """Return the Castagnoli checksum while releasing the interpreter lock."""
    cdef const uint8_t[::1] source
    cdef Py_ssize_t index, size
    cdef uint32_t value = <uint32_t> 0xffffffff
    try:
        source = data
    except (TypeError, ValueError, BufferError):
        source = bytes(data)
    size = source.shape[0]
    with nogil:
        for index in range(size):
            value = _crc32c_table[(value ^ source[index]) & 255] ^ (value >> 8)
    return value ^ <uint32_t> 0xffffffff



cdef inline uint64_t _load_be64(const uint8_t* p) noexcept nogil:
    """Eight bytes as a big-endian integer. Built from shifted bytes so it
    needs no byte-order test; compilers turn it into one load and a swap."""
    return ((<uint64_t> p[0] << 56) | (<uint64_t> p[1] << 48) |
            (<uint64_t> p[2] << 40) | (<uint64_t> p[3] << 32) |
            (<uint64_t> p[4] << 24) | (<uint64_t> p[5] << 16) |
            (<uint64_t> p[6] << 8) | <uint64_t> p[7])


def unpackints_into(data, out, int bits, Py_ssize_t count,
                    int itemsize, bint little_endian=True):
    """Unpack most-significant-bit-first samples into caller byte storage.

    Up to 56 bits, each sample while eight bytes remain from its first
    byte is one 8-byte big-endian load and two shifts at its own bit
    offset, with no loop or branch per sample; the last few go through a
    64-bit accumulator that whole bytes shift into. 16 M 12-bit samples
    into uint16 take 14.4 ms with GCC this way, against 31 ms through the
    accumulator alone and 25.3 ms for imagecodecs (Linux x86_64). The
    general form at the end, which assembles each sample from the bits
    left in the current byte, measured 2 to 5x slower again (130 ms with
    MSVC 14.51, 80 with GCC, 77 with Apple Clang) and serves widths over
    56 bits.
    """
    cdef const uint8_t[::1] source = data
    cdef uint8_t[::1] target = out
    cdef Py_ssize_t i, byte_index = 0, dest_index, nfast = 0, bitpos
    cdef int bit_index = 0, left, take, j, nacc = 0, drop
    cdef uint64_t value, acc = 0, mask
    cdef const uint8_t* s
    cdef uint8_t* d
    if bits < 1 or bits > 64 or itemsize not in (1, 2, 4, 8):
        raise ValueError("invalid packed integer width or output itemsize")
    if count < 0 or count > (source.shape[0] * 8) // bits:
        raise ValueError(
            f"packed integer input is truncated: {count} samples of {bits} "
            f"bits need {(count * bits + 7) // 8} bytes, got {source.shape[0]}")
    if count > target.shape[0] // itemsize:
        raise ValueError("packed integer output is too small")
    if count == 0:
        return out
    if bits <= 56:
        s = &source[0]
        d = &target[0]
        mask = ((<uint64_t> 1) << bits) - 1
        drop = 64 - bits
        # Sample i starts at byte (i * bits) >> 3 and, being at most 56
        # bits at a bit offset under 8, ends within the 8 bytes from
        # there; the fast loop takes every sample whose 8 bytes are all
        # in the input.
        if source.shape[0] >= 8:
            nfast = min(count, ((source.shape[0] - 8) * 8) // bits + 1)
        with nogil:
            if itemsize == 2 and not little_endian:
                for i in range(nfast):
                    bitpos = i * bits
                    value = (_load_be64(s + (bitpos >> 3)) << (bitpos & 7)) >> drop
                    d[2 * i] = <uint8_t> (value >> 8)
                    d[2 * i + 1] = <uint8_t> value
            elif itemsize == 2:
                for i in range(nfast):
                    bitpos = i * bits
                    value = (_load_be64(s + (bitpos >> 3)) << (bitpos & 7)) >> drop
                    d[2 * i] = <uint8_t> value
                    d[2 * i + 1] = <uint8_t> (value >> 8)
            elif itemsize == 1:
                for i in range(nfast):
                    bitpos = i * bits
                    d[i] = <uint8_t> ((_load_be64(s + (bitpos >> 3)) << (bitpos & 7)) >> drop)
            else:
                for i in range(nfast):
                    bitpos = i * bits
                    value = (_load_be64(s + (bitpos >> 3)) << (bitpos & 7)) >> drop
                    for j in range(itemsize):
                        d[i * itemsize + (j if little_endian else itemsize - 1 - j)] = <uint8_t> (value >> (8 * j))
            # The rest through the accumulator, started at sample nfast:
            # the unread bits of its first byte, if it starts mid-byte.
            # The accumulator then holds at most bits + 7 <= 63 unread
            # bits and reads exactly the (count * bits + 7) // 8 bytes
            # checked above.
            bitpos = nfast * bits
            byte_index = bitpos >> 3
            if bitpos & 7:
                acc = s[byte_index]
                byte_index += 1
                nacc = 8 - <int> (bitpos & 7)
            if itemsize == 2 and not little_endian:
                for i in range(nfast, count):
                    while nacc < bits:
                        acc = (acc << 8) | s[byte_index]
                        byte_index += 1
                        nacc += 8
                    nacc -= bits
                    value = (acc >> nacc) & mask
                    d[2 * i] = <uint8_t> (value >> 8)
                    d[2 * i + 1] = <uint8_t> value
            elif itemsize == 2:
                for i in range(nfast, count):
                    while nacc < bits:
                        acc = (acc << 8) | s[byte_index]
                        byte_index += 1
                        nacc += 8
                    nacc -= bits
                    value = (acc >> nacc) & mask
                    d[2 * i] = <uint8_t> value
                    d[2 * i + 1] = <uint8_t> (value >> 8)
            elif itemsize == 1:
                for i in range(nfast, count):
                    while nacc < bits:
                        acc = (acc << 8) | s[byte_index]
                        byte_index += 1
                        nacc += 8
                    nacc -= bits
                    d[i] = <uint8_t> ((acc >> nacc) & mask)
            else:
                for i in range(nfast, count):
                    while nacc < bits:
                        acc = (acc << 8) | s[byte_index]
                        byte_index += 1
                        nacc += 8
                    nacc -= bits
                    value = (acc >> nacc) & mask
                    for j in range(itemsize):
                        d[i * itemsize + (j if little_endian else itemsize - 1 - j)] = <uint8_t> (value >> (8 * j))
        return out
    with nogil:
        for i in range(count):
            value = 0
            left = bits
            while left:
                take = 8 - bit_index
                if take > left:
                    take = left
                value = (value << take) | ((source[byte_index] >> (8 - bit_index - take)) & ((1 << take) - 1))
                left -= take
                bit_index += take
                if bit_index == 8:
                    byte_index += 1
                    bit_index = 0
            for j in range(itemsize):
                dest_index = i * itemsize + (j if little_endian else itemsize - 1 - j)
                target[dest_index] = <uint8_t> (value >> (8 * j))
    return out


# ---------------------------------------------------------------------------
# Reading many files, and placing decoded chunks, without the GIL
# ---------------------------------------------------------------------------

from libc.stdint cimport int32_t, int64_t
from libc.stdlib cimport calloc, free
from libc.string cimport memcpy
from libc.errno cimport errno

cdef extern from "oc_readfiles.h":
    const void* oc_path_acquire(object obj, void** owner) except NULL
    void oc_path_release(void* owner)
    int oc_file_open(const void* path) nogil
    void oc_file_close(int fd) nogil
    int64_t oc_file_size(int fd) nogil
    int64_t oc_file_pread(int fd, uint8_t* dst, int64_t n, int64_t offset) nogil


def read_ranges(paths, const int64_t[::1] offsets, const int64_t[::1] lengths,
                uint8_t[::1] buffer, int64_t[::1] starts, int64_t[::1] sizes,
                int32_t[::1] errnos):
    """Read a byte range of each file in ``paths`` into ``buffer``, in order.

    Item ``i`` reads ``lengths[i]`` bytes at ``offsets[i]`` of ``paths[i]``
    (fewer at the end of the file); a negative length reads to the end of
    the file, and a negative offset counts back from the end, clamped at the
    start, as ``_FsStore.read_range`` does. The bytes go to ``buffer`` back
    to back: item ``i`` at ``starts[i]``, ``sizes[i]`` long. An item that
    does not fit in what is left of ``buffer`` gets size -2 and is skipped,
    so the caller can grow the buffer and read it again; an item whose
    file could not be opened or read gets size -1 and its ``errno``.
    Consecutive items naming the same path object share one open.

    Opening, sizing and reading all run without the GIL. Returns the
    number of buffer bytes used.
    """
    cdef:
        Py_ssize_t n = len(paths), i
        const void** native = NULL
        void** owners = NULL
        int fd = -1
        int64_t pos = 0, cap = buffer.shape[0], size, offset, want, got
        uint8_t* base = &buffer[0] if buffer.shape[0] else NULL
    if (offsets.shape[0] < n or lengths.shape[0] < n or starts.shape[0] < n
            or sizes.shape[0] < n or errnos.shape[0] < n):
        raise ValueError("every per-item array needs one entry per path")
    native = <const void**> calloc(n + 1, sizeof(void*))
    owners = <void**> calloc(n + 1, sizeof(void*))
    if native == NULL or owners == NULL:
        free(native)
        free(owners)
        raise MemoryError()
    try:
        for i in range(n):
            if i and paths[i] is paths[i - 1]:
                native[i] = native[i - 1]
            else:
                native[i] = oc_path_acquire(paths[i], &owners[i])
        with nogil:
            for i in range(n):
                starts[i] = pos
                sizes[i] = -1
                errnos[i] = 0
                if i == 0 or native[i] != native[i - 1] or fd < 0:
                    if fd >= 0:
                        oc_file_close(fd)
                    fd = oc_file_open(native[i])
                    if fd < 0:
                        errnos[i] = errno
                        continue
                offset = offsets[i]
                want = lengths[i]
                if offset < 0 or want < 0:
                    size = oc_file_size(fd)
                    if size < 0:
                        errnos[i] = errno
                        continue
                    if offset < 0:
                        offset = size + offset if size + offset > 0 else 0
                    if want < 0:
                        want = size - offset if size > offset else 0
                if want > cap - pos:
                    sizes[i] = -2
                    continue
                got = oc_file_pread(fd, base + pos if base != NULL else NULL,
                                    want, offset)
                if got < 0:
                    errnos[i] = errno
                    continue
                sizes[i] = got
                pos += got
            if fd >= 0:
                oc_file_close(fd)
    finally:
        for i in range(n):
            oc_path_release(owners[i])
        free(native)
        free(owners)
    return pos


def place_windows(src, out, const int64_t[:, ::1] windows):
    """Copy rectangles of rows from ``src`` into the 2D byte array ``out``.

    Each row of ``windows`` is ``(src_offset, src_stride, rows, nbytes,
    dst_row, dst_col)``: ``rows`` runs of ``nbytes`` bytes, the r-th
    starting at ``src[src_offset + r * src_stride]``, land at
    ``out[dst_row + r, dst_col:dst_col + nbytes]``. Every window is checked
    against both buffers first; the copies then run without the GIL.
    """
    cdef:
        const uint8_t[::1] s = src
        uint8_t[:, ::1] d = out
        Py_ssize_t m = windows.shape[0], i, r
        int64_t so, ss, rows, nb, dr, dc
        int64_t slen = s.shape[0]
    if windows.shape[1] != 6:
        raise ValueError(f"windows must have 6 columns, got {windows.shape[1]}")
    for i in range(m):
        so = windows[i, 0]; ss = windows[i, 1]; rows = windows[i, 2]
        nb = windows[i, 3]; dr = windows[i, 4]; dc = windows[i, 5]
        if rows <= 0 or nb <= 0:
            continue
        if (so < 0 or ss < 0 or dr < 0 or dc < 0
                or dr + rows > d.shape[0] or dc + nb > d.shape[1]
                or so + (rows - 1) * ss + nb > slen):
            raise ValueError(f"window {i} lies outside the source or destination")
    with nogil:
        for i in range(m):
            so = windows[i, 0]; ss = windows[i, 1]; rows = windows[i, 2]
            nb = windows[i, 3]; dr = windows[i, 4]; dc = windows[i, 5]
            if rows <= 0 or nb <= 0:
                continue
            for r in range(rows):
                memcpy(&d[dr + r, dc], &s[so + r * ss], <size_t> nb)


ctypedef fused _pack_t:
    uint8_t
    uint16_t
    uint32_t
    uint64_t


cdef Py_ssize_t _pack_kernel(const _pack_t* src, Py_ssize_t count, int bits,
                             Py_ssize_t runlen, bint lsb_first,
                             uint8_t* dst, uint64_t* seen) noexcept nogil:
    """Pack ``count`` samples of ``bits`` bits (<= 56) into ``dst``.

    Samples shift into a 64-bit accumulator and whole bytes leave it,
    most significant bit first (TIFF, imagecodecs' default) or least
    significant first. With ``runlen``, each run of that many samples
    ends on a byte boundary, zero-padded. Returns the bytes written, and
    in ``seen`` the OR of every sample, so the caller can tell whether
    one had bits above ``bits`` without a second pass over the input.
    """
    cdef uint64_t acc = 0, ored = 0, v
    cdef uint64_t mask = ((<uint64_t> 1) << bits) - 1
    cdef int nacc = 0
    cdef Py_ssize_t i, o = 0, inrun = 0
    if lsb_first:
        for i in range(count):
            v = <uint64_t> src[i]
            ored |= v
            acc |= (v & mask) << nacc
            nacc += bits
            while nacc >= 8:
                dst[o] = <uint8_t> acc
                o += 1
                acc >>= 8
                nacc -= 8
            if runlen:
                inrun += 1
                if inrun == runlen:
                    inrun = 0
                    if nacc:
                        dst[o] = <uint8_t> acc
                        o += 1
                        acc = 0
                        nacc = 0
        if nacc:
            dst[o] = <uint8_t> acc
            o += 1
    else:
        for i in range(count):
            v = <uint64_t> src[i]
            ored |= v
            acc = (acc << bits) | (v & mask)
            nacc += bits
            while nacc >= 8:
                nacc -= 8
                dst[o] = <uint8_t> (acc >> nacc)
                o += 1
            if runlen:
                inrun += 1
                if inrun == runlen:
                    inrun = 0
                    if nacc:
                        dst[o] = <uint8_t> (acc << (8 - nacc))
                        o += 1
                        nacc = 0
            acc &= ((<uint64_t> 1) << nacc) - 1
        if nacc:
            dst[o] = <uint8_t> (acc << (8 - nacc))
            o += 1
    seen[0] = ored
    return o


cdef Py_ssize_t _pack_kernel32(const _pack_t* src, Py_ssize_t count, int bits,
                               bint lsb_first, uint8_t* dst,
                               uint64_t* seen) noexcept nogil:
    """:func:`_pack_kernel` for ``bits`` <= 32 and no run padding.

    The accumulator fills to 32 bits and four bytes leave it together,
    with no per-byte loop. Bits above the ones still to be written are
    left in the accumulator rather than masked: the store takes only the
    32 bits below them. 16 M 12-bit samples took 24.9 ms the byte-at-a-
    time way, against 23.5 ms for imagecodecs.
    """
    cdef uint64_t acc = 0, ored = 0, v
    cdef uint64_t mask = ((<uint64_t> 1) << bits) - 1
    cdef uint32_t w
    cdef int nacc = 0
    cdef Py_ssize_t i, o = 0
    if lsb_first:
        for i in range(count):
            v = <uint64_t> src[i]
            ored |= v
            acc |= (v & mask) << nacc
            nacc += bits
            if nacc >= 32:
                w = <uint32_t> acc
                dst[o] = <uint8_t> w
                dst[o + 1] = <uint8_t> (w >> 8)
                dst[o + 2] = <uint8_t> (w >> 16)
                dst[o + 3] = <uint8_t> (w >> 24)
                o += 4
                acc >>= 32
                nacc -= 32
        while nacc > 0:
            dst[o] = <uint8_t> acc
            o += 1
            acc >>= 8
            nacc -= 8
    else:
        for i in range(count):
            v = <uint64_t> src[i]
            ored |= v
            acc = (acc << bits) | (v & mask)
            nacc += bits
            if nacc >= 32:
                nacc -= 32
                w = <uint32_t> (acc >> nacc)
                dst[o] = <uint8_t> (w >> 24)
                dst[o + 1] = <uint8_t> (w >> 16)
                dst[o + 2] = <uint8_t> (w >> 8)
                dst[o + 3] = <uint8_t> w
                o += 4
        while nacc >= 8:
            nacc -= 8
            dst[o] = <uint8_t> (acc >> nacc)
            o += 1
        if nacc:
            dst[o] = <uint8_t> (acc << (8 - nacc))
            o += 1
    seen[0] = ored
    return o


def packints_encode(values, int bits, Py_ssize_t runlen=0, bint lsb_first=False):
    """Pack unsigned samples into a bitstream, the inverse of
    :func:`unpackints_into` (and of its LSB-first counterpart).

    ``values`` is a C-contiguous 1-D uint8/16/32/64 array; a sample with
    bits above ``bits`` (1-56) raises ValueError, checked in the same
    pass rather than masked off as imagecodecs does. ``runlen`` pads
    each run of that many samples to a byte, as TIFF pads rows. One
    native loop without the GIL; the NumPy packbits path it replaces
    expanded every sample to ``bits`` bytes first.
    """
    cdef Py_ssize_t count = values.shape[0]
    cdef Py_ssize_t nbytes
    cdef bytes out
    cdef uint8_t* d
    cdef const uint8_t[::1] v8
    cdef const uint16_t[::1] v16
    cdef const uint32_t[::1] v32
    cdef const uint64_t[::1] v64
    cdef Py_ssize_t written = 0
    cdef uint64_t seen = 0
    if bits < 1 or bits > 56:
        raise ValueError(f"packints_encode: bits must be 1 to 56, got {bits}")
    if runlen < 0:
        raise ValueError("packints_encode: runlen must be >= 0")
    if runlen:
        nbytes = (count // runlen) * ((runlen * bits + 7) // 8) + \
            ((count % runlen) * bits + 7) // 8
    else:
        nbytes = (count * bits + 7) // 8
    out = PyBytes_FromStringAndSize(NULL, nbytes)
    if count == 0:
        return out
    d = <uint8_t*> PyBytes_AsString(out)
    itemsize = values.dtype.itemsize
    # Runs that are a whole number of bytes need no padding.
    cdef bint use32 = bits <= 32 and (runlen == 0 or (runlen * bits) % 8 == 0)
    if itemsize == 1:
        v8 = values
        with nogil:
            if use32:
                written = _pack_kernel32(&v8[0], count, bits, lsb_first, d, &seen)
            else:
                written = _pack_kernel(&v8[0], count, bits, runlen, lsb_first, d, &seen)
    elif itemsize == 2:
        v16 = values
        with nogil:
            if use32:
                written = _pack_kernel32(&v16[0], count, bits, lsb_first, d, &seen)
            else:
                written = _pack_kernel(&v16[0], count, bits, runlen, lsb_first, d, &seen)
    elif itemsize == 4:
        v32 = values
        with nogil:
            if use32:
                written = _pack_kernel32(&v32[0], count, bits, lsb_first, d, &seen)
            else:
                written = _pack_kernel(&v32[0], count, bits, runlen, lsb_first, d, &seen)
    elif itemsize == 8:
        v64 = values
        with nogil:
            if use32:
                written = _pack_kernel32(&v64[0], count, bits, lsb_first, d, &seen)
            else:
                written = _pack_kernel(&v64[0], count, bits, runlen, lsb_first, d, &seen)
    else:
        raise ValueError(f"packints_encode: unsupported item size {itemsize}")
    if seen >> bits:
        raise ValueError(
            f"packints: sample value {int(values.max())} does not fit in "
            f"{bits} bits")
    if written != nbytes:
        raise RuntimeError(f"packints_encode wrote {written} of {nbytes} bytes")
    return out


# ---------------------------------------------------------------------------
# netCDF-C BitRound over the raw bits of float16/32/64 samples.
# ---------------------------------------------------------------------------

ctypedef fused _round_t:
    uint16_t
    uint32_t
    uint64_t


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _bitround_kernel(const _round_t* src, _round_t* dst, Py_ssize_t n,
                           _round_t shave, _round_t half, _round_t magnitude,
                           _round_t exponent, _round_t fill,
                           bint has_fill) noexcept nogil:
    # One select per sample, so the compiler can vectorize the loop:
    # +-0, infinities, NaN and the netCDF fill value pass through, as in
    # netCDF-C (`val != fill && val != 0.0 && !isnan(val)`, and BitRound
    # leaves infinities alone by itself).
    cdef Py_ssize_t i
    cdef _round_t v, a
    cdef bint keep
    for i in range(n):
        v = src[i]
        a = v & magnitude
        keep = (a == 0) | ((a & exponent) == exponent) | (has_fill & (v == fill))
        dst[i] = v if keep else <_round_t> ((v + half) & shave)


def bitround_encode(values, int zero_bits, fill_bits=None):
    """BitRound ``values`` (a C-contiguous uint16/32/64 view of float16/32/64
    samples in native byte order) dropping ``zero_bits`` mantissa bits, and
    return the result as bytes.

    The same arithmetic as ``_quantize_codec._bitround``, in one nogil
    pass written straight into the output. ``fill_bits`` is the bit
    pattern of the fill value to leave alone, or None.
    """
    cdef Py_ssize_t n = values.shape[0]
    cdef int itemsize = values.dtype.itemsize
    cdef bytes out = PyBytes_FromStringAndSize(NULL, n * itemsize)
    cdef void* d = <void*> PyBytes_AsString(out)
    cdef const uint16_t[::1] v16
    cdef const uint32_t[::1] v32
    cdef const uint64_t[::1] v64
    cdef bint has_fill = fill_bits is not None
    cdef uint64_t fill = 0 if fill_bits is None else <uint64_t> fill_bits
    cdef uint64_t one = 1
    cdef uint64_t ones = ~(<uint64_t> 0)
    cdef uint64_t half = (one << zero_bits) >> 1
    cdef uint64_t shave = ones << zero_bits
    if not 0 <= zero_bits < 8 * itemsize:
        raise ValueError(f"bitround: zero_bits={zero_bits} out of range")
    if n == 0:
        return out
    if itemsize == 2:
        v16 = values
        with nogil:
            _bitround_kernel(&v16[0], <uint16_t*> d, n, <uint16_t> shave,
                             <uint16_t> half, <uint16_t> 0x7FFF,
                             <uint16_t> 0x7C00, <uint16_t> fill, has_fill)
    elif itemsize == 4:
        v32 = values
        with nogil:
            _bitround_kernel(&v32[0], <uint32_t*> d, n, <uint32_t> shave,
                             <uint32_t> half, <uint32_t> 0x7FFFFFFF,
                             <uint32_t> 0x7F800000, <uint32_t> fill, has_fill)
    elif itemsize == 8:
        v64 = values
        with nogil:
            _bitround_kernel(&v64[0], <uint64_t*> d, n, shave, half,
                             ones >> 1, <uint64_t> 0x7FF << 52, fill,
                             has_fill)
    else:
        raise ValueError(f"bitround: unsupported item size {itemsize}")
    return out


# ---------------------------------------------------------------------------
# Delta / XOR encode straight into the output bytes.
# ---------------------------------------------------------------------------

cdef extern from "oc_predict.h" nogil:
    void oc_diff_rows_u8(const uint8_t* src, uint8_t* dst, Py_ssize_t rows,
                         Py_ssize_t n, Py_ssize_t dist, int use_xor)
    void oc_diff_rows_u16(const uint16_t* src, uint16_t* dst, Py_ssize_t rows,
                          Py_ssize_t n, Py_ssize_t dist, int use_xor)
    void oc_diff_rows_u32(const uint32_t* src, uint32_t* dst, Py_ssize_t rows,
                          Py_ssize_t n, Py_ssize_t dist, int use_xor)
    void oc_diff_rows_u64(const uint64_t* src, uint64_t* dst, Py_ssize_t rows,
                          Py_ssize_t n, Py_ssize_t dist, int use_xor)


def predict_encode(values, Py_ssize_t dist=1, bint use_xor=False):
    """Delta (or XOR) encode along the last axis of ``values``, a 2-D
    C-contiguous array of uint8/16/32/64 bit patterns in native byte
    order, and return the result as bytes.

    The same values ``_predictor_codec._predict`` computes, without the
    intermediate array and its copy into bytes, which made encode take
    1.5x imagecodecs' time on 32 MB of uint16. The bytes are advised for
    huge pages before the first write (oc_hugepage.h), which took the
    Linux encode of that input from 16.9 to 5.6 ms, imagecodecs' time.
    """
    cdef Py_ssize_t rows = values.shape[0]
    cdef Py_ssize_t n = values.shape[1]
    cdef int itemsize = values.dtype.itemsize
    cdef bytes out = PyBytes_FromStringAndSize(NULL, rows * n * itemsize)
    cdef void* d = <void*> PyBytes_AsString(out)
    cdef const uint8_t[:, ::1] v8
    cdef const uint16_t[:, ::1] v16
    cdef const uint32_t[:, ::1] v32
    cdef const uint64_t[:, ::1] v64
    if dist < 1:
        raise ValueError(f"dist must be >= 1, got {dist}")
    if rows == 0 or n == 0:
        return out
    oc_advise_hugepages(d, <size_t> (rows * n * itemsize))
    if itemsize == 1:
        v8 = values
        with nogil:
            oc_diff_rows_u8(&v8[0, 0], <uint8_t*> d, rows, n, dist, use_xor)
    elif itemsize == 2:
        v16 = values
        with nogil:
            oc_diff_rows_u16(&v16[0, 0], <uint16_t*> d, rows, n, dist, use_xor)
    elif itemsize == 4:
        v32 = values
        with nogil:
            oc_diff_rows_u32(&v32[0, 0], <uint32_t*> d, rows, n, dist, use_xor)
    elif itemsize == 8:
        v64 = values
        with nogil:
            oc_diff_rows_u64(&v64[0, 0], <uint64_t*> d, rows, n, dist, use_xor)
    else:
        raise ValueError(f"predict_encode: unsupported item size {itemsize}")
    return out
