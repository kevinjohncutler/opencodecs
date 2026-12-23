# opencodecs/codecs/_blosc2.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: language_level = 3

"""Native blosc2 codec — bytes-in / bytes-out compression."""

from cpython.bytes cimport PyBytes_FromStringAndSize, PyBytes_AsString
from libc.stdint cimport int16_t, int32_t, uint8_t
from libc.string cimport memset

from blosc2 cimport (
    BLOSC2_MAX_OVERHEAD, BLOSC_SHUFFLE, BLOSC_NOSHUFFLE, BLOSC2_MAX_FILTERS,
    BLOSC_BITSHUFFLE, BLOSC_DELTA, BLOSC_TRUNC_PREC,
    BLOSC_ALWAYS_SPLIT, BLOSC_NEVER_SPLIT, BLOSC_AUTO_SPLIT,
    BLOSC_FORWARD_COMPAT_SPLIT,
    blosc2_cbuffer_sizes, blosc2_compname_to_compcode,
    blosc2_context, blosc2_dparams, blosc2_cparams, BLOSC2_CPARAMS_DEFAULTS,
    blosc2_create_dctx, blosc2_create_cctx, blosc2_free_ctx,
    blosc2_decompress_ctx, blosc2_compress_ctx,
    blosc2_getitem_ctx, blosc1_cbuffer_metainfo, BLOSC2_VERSION_STRING,
)


class Blosc2Error(RuntimeError):
    """Raised on blosc2 encode/decode failures."""


def version() -> str:
    """The c-blosc2 release these functions were compiled against."""
    return f"c-blosc2 {BLOSC2_VERSION_STRING.decode()}"


def shuffle_code(shuffle) -> int:
    """The c-blosc2 filter code for a ``shuffle=`` argument.

    Accepts c-blosc2's own codes (blosc2.h: ``BLOSC_NOSHUFFLE`` 0,
    ``BLOSC_SHUFFLE`` 1, ``BLOSC_BITSHUFFLE`` 2, ``BLOSC_DELTA`` 3,
    ``BLOSC_TRUNC_PREC`` 4, the values the chunk header stores), their
    names as imagecodecs.blosc2_encode takes them ('noshuffle' or any
    name starting 'no', 'shuffle', 'bitshuffle', 'delta', 'trunc_prec'),
    the short names 'none', 'byte' and 'bit', and True / False for byte
    shuffle / none. ``None`` means byte shuffle, the default of both
    c-blosc2 and imagecodecs.
    """
    if shuffle is None or shuffle is True:
        return BLOSC_SHUFFLE
    if shuffle is False:
        return BLOSC_NOSHUFFLE
    if isinstance(shuffle, str):
        name = shuffle.lower()
        if name[:2] == 'no':
            return BLOSC_NOSHUFFLE
        codes = {'shuffle': BLOSC_SHUFFLE, 'byte': BLOSC_SHUFFLE,
                 'bitshuffle': BLOSC_BITSHUFFLE, 'bit': BLOSC_BITSHUFFLE,
                 'delta': BLOSC_DELTA, 'trunc_prec': BLOSC_TRUNC_PREC}
        if name in codes:
            return codes[name]
        raise ValueError(f'unknown blosc2 shuffle={shuffle!r}')
    try:
        code = int(shuffle)
    except (TypeError, ValueError):
        raise ValueError(f'unknown blosc2 shuffle={shuffle!r}') from None
    if code not in (BLOSC_NOSHUFFLE, BLOSC_SHUFFLE, BLOSC_BITSHUFFLE,
                    BLOSC_DELTA, BLOSC_TRUNC_PREC):
        raise ValueError(f'unknown blosc2 shuffle={shuffle!r}')
    return code


# python-blosc2's filter codes (blosc2.h, filters-registry.h), as
# imagecodecs 2026.11.11's BLOSC2.FILTER names them.
_FILTER_CODES = {
    'nofilter': 0, 'noshuffle': 0, 'shuffle': 1, 'bitshuffle': 2,
    'delta': 3, 'trunc_prec': 4, 'bytedelta': 35, 'int_trunc': 36,
}
_FILTER_NAMES = {v: k for k, v in _FILTER_CODES.items() if k != 'noshuffle'}


def filter_pipeline(filters, filters_meta=None, typesize=1):
    """The six c-blosc2 filter slots and their meta values for ``filters=``.

    This is python-blosc2's convention, which imagecodecs 2026.11.11
    adopted: ``filters`` is a sequence of up to six filter codes or names
    ('nofilter', 'shuffle', 'bitshuffle', 'delta', 'trunc_prec',
    'bytedelta', 'int_trunc'), applied in order and stored from the first
    slot; ``filters_meta`` gives each one's meta value (the precision for
    'trunc_prec' and 'int_trunc'), default 0. ``None`` means one byte
    shuffle in the last slot, c-blosc2's default. As there, 'bytedelta'
    is skipped when ``typesize`` is 1 and otherwise defaults its meta to
    ``typesize``.
    """
    if filters is None:
        return [0, 0, 0, 0, 0, 1], [0] * 6
    if isinstance(filters, (int, str)):
        raise TypeError('blosc2 filters= must be a sequence of filters')
    codes = []
    for f in filters:
        if isinstance(f, str):
            name = f.lower()
            if name not in _FILTER_CODES:
                raise ValueError(f'unknown blosc2 filter {f!r}')
            codes.append(_FILTER_CODES[name])
        else:
            code = int(f)
            if code not in _FILTER_NAMES:
                raise ValueError(f'unknown blosc2 filter {f!r}')
            codes.append(code)
    if len(codes) > 6:
        raise ValueError(f'blosc2 takes at most 6 filters, got {len(codes)}')
    if filters_meta is None:
        metas = [0] * len(codes)
    else:
        metas = [int(m) for m in filters_meta]
        if len(metas) != len(codes):
            raise ValueError(f'{len(metas)} filters_meta values for '
                             f'{len(codes)} filters')
    slots, slot_metas = [0] * 6, [0] * 6
    for i, (code, meta) in enumerate(zip(codes, metas)):
        if code == 35:                          # BLOSC_FILTER_BYTEDELTA
            if typesize == 1:
                continue
            if meta == 0:
                meta = typesize
        slots[i] = code
        slot_metas[i] = meta & 0xFF             # plugins read it as int8
    return slots, slot_metas


def split_code(splitmode) -> int:
    """The c-blosc2 split mode for a ``splitmode=`` argument.

    c-blosc2's codes (``BLOSC_ALWAYS_SPLIT`` 1, ``BLOSC_NEVER_SPLIT`` 2,
    ``BLOSC_AUTO_SPLIT`` 3, ``BLOSC_FORWARD_COMPAT_SPLIT`` 4) or the
    names 'always', 'never', 'auto', 'forward', as imagecodecs takes
    them; a false value means never. ``None`` means always, the
    imagecodecs default, so equal settings give equal chunks.
    """
    if splitmode is None:
        return BLOSC_ALWAYS_SPLIT
    if isinstance(splitmode, str):
        codes = {'always': BLOSC_ALWAYS_SPLIT, 'never': BLOSC_NEVER_SPLIT,
                 'auto': BLOSC_AUTO_SPLIT,
                 'forward': BLOSC_FORWARD_COMPAT_SPLIT}
        name = splitmode.lower()
        if name in codes:
            return codes[name]
        raise ValueError(f'unknown blosc2 splitmode={splitmode!r}')
    if not splitmode:
        return BLOSC_NEVER_SPLIT
    code = int(splitmode)
    if code not in (BLOSC_ALWAYS_SPLIT, BLOSC_NEVER_SPLIT, BLOSC_AUTO_SPLIT,
                    BLOSC_FORWARD_COMPAT_SPLIT):
        raise ValueError(f'unknown blosc2 splitmode={splitmode!r}')
    return code


def encode(data, *, level: int | None = None,
           compressor: str | None = None,
           typesize: int | None = None,
           shuffle=None,
           splitmode=None,
           blocksize: int | None = None,
           numthreads: int | None = None,
           codec: str | None = None,
           filters=None,
           filters_meta=None) -> bytes:
    """Encode bytes-like input as a blosc2 chunk.

    The parameters are imagecodecs.blosc2_encode's, with its defaults,
    so equal settings write equal chunks.

    ``codec`` selects the inner codec ("blosclz", "lz4", "lz4hc",
    "zlib", "zstd"); the default is zstd, as in c-blosc2 and
    imagecodecs. ``filters`` and ``filters_meta`` are python-blosc2's
    filter pipeline (see :func:`filter_pipeline`; default one byte
    shuffle). imagecodecs 2026.11.11 renamed its parameters to these;
    the names it used before, ``compressor`` for ``codec`` and
    ``shuffle`` for a single filter in the last slot (see
    :func:`shuffle_code`), are still accepted. ``splitmode`` is a
    split mode code or name (see :func:`split_code`; default always).
    ``typesize`` is the item width the shuffle works over. Its default
    is imagecodecs': the buffer's own item size (2 for a uint16 array),
    except 8 for anything with 1-byte items (``bytes``, ``bytearray``,
    uint8, int8 or bool arrays of any shape).
    ``blocksize`` is the block size in bytes, 0 or ``None`` letting
    blosc2 choose. ``numthreads`` compresses blocks on that many threads
    (default 1). Threads can store the blocks in a different order, so
    the bytes are reproducible only single-threaded; any blosc2 decoder
    reads either.
    """
    cdef:
        const uint8_t[::1] src
        int32_t srcsize
        int32_t dstcap
        int ret
        int clevel
        int do_shuffle
        int do_split
        int32_t tsize
        int32_t block_bytes = 0
        int nthreads = 1
        Py_ssize_t default_typesize = 8
        bytes out
        const void* src_ptr = NULL
        void* dst_ptr
        int compcode
        blosc2_cparams cparams
        blosc2_context* cctx = NULL

    try:
        src = data
    except (TypeError, ValueError, BufferError):
        try:
            view = memoryview(data)
        except TypeError:
            src = bytes(data)
        else:
            # A buffer defaults to its own item size, and a 1-byte item
            # size to 8, as imagecodecs 2026.11.11 does (2026.8.16 used 1
            # for a 2-D uint8, an int8 or a strided array).
            default_typesize = view.itemsize if view.itemsize > 1 else 8
            try:
                src = view.cast('B') if view.c_contiguous else view.tobytes()
            except (TypeError, ValueError):
                # cast() takes single-character formats only ('Zd', '>H').
                src = view.tobytes()
    if src.shape[0] > 0x7FFFFFFF - BLOSC2_MAX_OVERHEAD:
        raise Blosc2Error('blosc2: input larger than 2 GB')
    srcsize = <int32_t> src.shape[0]

    # The compressor goes on a context of this call's own. It used to be
    # set with blosc1_set_compressor, which is process-global: another
    # thread encoding with a different compressor could switch it between
    # the set and the compress, and the global compress serialized every
    # thread behind one mutex anyway. Default to ``zstd``, matching both
    # blosc2 2.x's compile-time default and ``imagecodecs.blosc2_encode``.
    if codec is not None and compressor is not None and codec != compressor:
        raise ValueError(f'blosc2: codec={codec!r} and compressor='
                         f'{compressor!r} name different codecs')
    if codec is None:
        codec = compressor
    if codec is None:
        compcode = 5                            # BLOSC_ZSTD
    elif isinstance(codec, str):
        compcode = blosc2_compname_to_compcode(codec.lower().encode())
        # A Zarr array's own metadata can be where the name comes from.
        if not oc_blosc2_codec_built_in(compcode):
            compcode = -1
    else:
        compcode = int(codec)
        if compcode not in (0, 1, 2, 4, 5):     # BLOSCLZ LZ4 LZ4HC ZLIB ZSTD
            compcode = -1
    if compcode < 0:
        raise Blosc2Error(f'unknown blosc2 codec: {codec!r}')

    # Default clevel=1: matches imagecodecs.blosc2_encode.
    clevel = 1 if level is None else int(level)
    if clevel < 0: clevel = 0
    if clevel > 9: clevel = 9

    if filters is not None and shuffle is not None:
        raise ValueError('blosc2: pass filters= or shuffle=, not both')
    if filters_meta is not None and filters is None:
        raise ValueError('blosc2: filters_meta= needs filters=')
    do_shuffle = shuffle_code(shuffle)
    do_split = split_code(splitmode)
    if blocksize is not None:
        block_bytes = int(blocksize)
        if block_bytes < 0:
            raise ValueError(f'blosc2 blocksize must be >= 0, got {blocksize}')
    if numthreads is not None:
        nthreads = int(numthreads)
        if nthreads < 1:
            nthreads = 1

    # Default typesize=8 — matches ic.blosc2_encode for bytes input.
    # The shuffle filter rearranges bytes within typesize-byte groups
    # before handing off to zstd; typesize=8 (treat data as int64
    # lanes) gives zstd a tight cache-line-aligned stride to find
    # repeats. typesize=1 reduces shuffle to a no-op and is
    # surprisingly ~2x slower on natural-image bytes (the literal
    # byte stream is harder for zstd than the lane-shuffled version,
    # even though it produces ~9% smaller output for some workloads).
    # See docs/codec_api_conventions.md "Default settings" — Pareto
    # default trades size parity for speed parity since most callers
    # use blosc2 for throughput, not for the size-tightest path.
    # Any other buffer's own item size comes first, as in imagecodecs.
    if typesize is not None:
        tsize = int(typesize)
    else:
        tsize = <int32_t> default_typesize
    if tsize < 1: tsize = 1
    if filters is not None:
        slots, slot_metas = filter_pipeline(filters, filters_meta, tsize)
    else:
        slots, slot_metas = [0, 0, 0, 0, 0, do_shuffle], [0] * 6

    dstcap = srcsize + BLOSC2_MAX_OVERHEAD
    out = PyBytes_FromStringAndSize(NULL, <Py_ssize_t> dstcap)
    dst_ptr = <void*> PyBytes_AsString(out)
    if srcsize > 0:
        src_ptr = <const void*> &src[0]

    cparams = BLOSC2_CPARAMS_DEFAULTS
    cparams.compcode = <uint8_t> compcode
    cparams.clevel = <uint8_t> clevel
    cparams.typesize = tsize
    cparams.nthreads = <int16_t> nthreads
    cparams.blocksize = block_bytes
    cparams.splitmode = do_split
    for i in range(6):
        cparams.filters[i] = <uint8_t> slots[i]
        cparams.filters_meta[i] = <uint8_t> slot_metas[i]
    cctx = blosc2_create_cctx(cparams)
    if cctx == NULL:
        raise Blosc2Error('blosc2_create_cctx failed')
    try:
        with nogil:
            ret = blosc2_compress_ctx(cctx, src_ptr, srcsize, dst_ptr, dstcap)
    finally:
        blosc2_free_ctx(cctx)
    if ret == -18:                              # BLOSC2_ERROR_FILTER_PIPELINE
        # Measured with c-blosc2 3.9.2: the arm64 build refuses bytedelta
        # without a shuffle before it, the x86-64 build runs it.
        raise Blosc2Error(
            f'blosc2: c-blosc2 refused the filter pipeline {slots} '
            f'(BLOSC2_ERROR_FILTER_PIPELINE); bytedelta is meant to follow '
            f'a shuffle')
    if ret < 0:
        raise Blosc2Error(f'blosc2_compress failed: {ret}')
    return out[:ret]


cdef extern from "blosc2_guard.h" nogil:
    int oc_blosc2_codec_built_in(int codec)
    int oc_blosc2_foreign(const uint8_t* h, size_t n)
    bint oc_blosc2_uninit(const uint8_t* h, size_t n)
    bint oc_blosc2_hollow(const uint8_t* h, size_t n)


cdef int _refuse_foreign(const uint8_t* src, size_t n) except -1:
    """Raise for a chunk whose decoding would have c-blosc2 load a plugin."""
    cdef int named = oc_blosc2_foreign(src, n)
    if named:
        what = f'codec {named - 1}' if named > 0 else f'filter {-named}'
        raise Blosc2Error(f'blosc2 chunk needs plugin {what}, which '
                          f'opencodecs does not load')
    return 0


cdef int _decompress_threaded(
    const void* src_ptr, int32_t srcsize, void* dst_ptr,
    int32_t nbytes, int nthreads,
) except? -1:
    """Whole-chunk decompress through a context of its own.

    Every decode goes through a context, single-threaded ones included.
    blosc2_decompress runs on one process-global context behind a global
    mutex, so decodes from different threads queued on it: eight workers
    decoding 128 KB chunks took longer than one. The create/free round
    trip is small next to that.
    """
    cdef blosc2_dparams dparams
    cdef blosc2_context* dctx = NULL
    cdef int ret
    _refuse_foreign(<const uint8_t*> src_ptr, srcsize)
    if oc_blosc2_hollow(<const uint8_t*> src_ptr, srcsize):
        raise Blosc2Error('blosc2 chunk has blocks but no bytes')
    # c-blosc2 leaves the destination of a chunk that was never written
    # as it was, which would hand out what that memory held before.
    if nbytes > 0 and oc_blosc2_uninit(<const uint8_t*> src_ptr, srcsize):
        memset(dst_ptr, 0, nbytes)
    # The struct has to be zeroed: blosc2 treats 0 in most fields as
    # "use the default", but `schunk` and the postfilter pointers are
    # read as pointers, and a stack-garbage value there is a crash.
    memset(&dparams, 0, sizeof(blosc2_dparams))
    dparams.nthreads = <int16_t> nthreads
    dparams.typesize = 8
    dctx = blosc2_create_dctx(dparams)
    if dctx == NULL:
        raise Blosc2Error('blosc2_create_dctx failed')
    try:
        with nogil:
            ret = blosc2_decompress_ctx(dctx, src_ptr, srcsize,
                                        dst_ptr, nbytes)
    finally:
        blosc2_free_ctx(dctx)
    return ret


def chunk_typesize(data) -> int:
    """The item width a blosc2 chunk was compressed with, in bytes.

    Item width is not a decode option: the shuffle filters are defined
    over items, so the value is fixed when the chunk is written and
    every later read has to use it.
    """
    cdef const uint8_t[::1] src
    cdef size_t ts = 0
    cdef int flags = 0
    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)
    if src.shape[0] < 32:
        raise Blosc2Error('blosc2 chunk too small to read header')
    blosc1_cbuffer_metainfo(<const void*> &src[0], &ts, &flags)
    return int(ts)


def decode_partial(data, start: int, nitems: int, *,
                   typesize: int | None = None,
                   numthreads: int | None = None):
    """Decompress ``nitems`` items starting at ``start``, and no more.

    This is the capability that makes a blosc2 buffer randomly
    addressable: blosc2 stores a chunk as a series of independently
    compressed blocks, so a range touches only the blocks it overlaps
    instead of expanding the whole chunk and slicing. Reading a small
    window out of a large chunk is proportionally cheaper -- measured
    on an 8 MB chunk, pulling 1/64th of it costs a fraction of a full
    decode rather than the same.

    ``start`` and ``nitems`` are in ITEMS, not bytes. That is blosc2's
    own convention -- its shuffle filters are defined over items, so a
    byte-addressed API would not line up with the block boundaries --
    and the item width comes from the chunk itself, not from the
    caller. Passing ``typesize`` asserts what you believe it to be and
    raises if the chunk disagrees; it cannot change the interpretation,
    because blosc2_getitem reads the stored value either way. An
    earlier version of this function took ``typesize`` as an override,
    which merely mis-sized the destination buffer and failed with a
    bare error code.

    Returns the requested items as ``bytes``. Use
    :func:`chunk_typesize` to ask what the width is.
    """
    cdef:
        const uint8_t[::1] src
        int32_t srcsize
        int32_t nbytes = 0, cbytes = 0, blocksize = 0
        int ts = 1
        int c_start, c_nitems
        int32_t destsize
        int ret
        int nthreads = 1
        bytes out_bytes
        void* dst_ptr
        blosc2_dparams dparams
        blosc2_context* dctx = NULL

    if numthreads is not None:
        nthreads = int(numthreads)
        if nthreads < 1:
            nthreads = 1

    c_start = int(start)
    c_nitems = int(nitems)
    if c_start < 0:
        raise ValueError(f'start must be >= 0, got {start}')
    if c_nitems < 0:
        raise ValueError(f'nitems must be >= 0, got {nitems}')
    if c_nitems == 0:
        return b''

    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)
    srcsize = <int32_t> src.shape[0]
    if srcsize < 32:
        raise Blosc2Error('blosc2 chunk too small to read header')

    ret = blosc2_cbuffer_sizes(<const void*> &src[0],
                               &nbytes, &cbytes, &blocksize)
    if ret < 0:
        raise Blosc2Error(f'blosc2_cbuffer_sizes failed: {ret}')
    if nbytes < 0:
        raise Blosc2Error(f'blosc2 header declares {nbytes} bytes')

    cdef size_t stored_ts = 0
    cdef int meta_flags = 0
    blosc1_cbuffer_metainfo(<const void*> &src[0], &stored_ts, &meta_flags)
    ts = int(stored_ts) if stored_ts > 0 else 1
    if typesize is not None and int(typesize) != ts:
        raise ValueError(
            f'blosc2 decode_partial: typesize={typesize} does not match '
            f'the {ts} this chunk was written with. blosc2 addresses '
            f'items of the stored width, so the value cannot be '
            f'overridden here.')

    # Bounds-check here rather than trusting the library: blosc2
    # returns a negative code for an out-of-range request, but the
    # message that comes back is a bare number and the caller cannot
    # tell an over-long range from a corrupt chunk.
    if (<long long> c_start + c_nitems) * ts > <long long> nbytes:
        raise ValueError(
            f'blosc2 decode_partial: items [{c_start}, '
            f'{c_start + c_nitems}) of {ts} bytes run past the chunk\'s '
            f'{nbytes} uncompressed bytes '
            f'({nbytes // ts} items at that typesize)')

    destsize = <int32_t> (c_nitems * ts)
    out_bytes = PyBytes_FromStringAndSize(NULL, <Py_ssize_t> destsize)
    dst_ptr = <void*> PyBytes_AsString(out_bytes)
    cdef const void* src_ptr = <const void*> &src[0]

    _refuse_foreign(&src[0], srcsize)
    if oc_blosc2_uninit(&src[0], srcsize):
        memset(dst_ptr, 0, destsize)
    # Always through a context: blosc2_getitem shares the global one
    # (and its mutex) with every other thread, as decompress does.
    memset(&dparams, 0, sizeof(blosc2_dparams))
    dparams.nthreads = <int16_t> nthreads
    dparams.typesize = ts
    dctx = blosc2_create_dctx(dparams)
    if dctx == NULL:
        raise Blosc2Error('blosc2_create_dctx failed')
    try:
        with nogil:
            ret = blosc2_getitem_ctx(dctx, src_ptr, srcsize,
                                     c_start, c_nitems,
                                     dst_ptr, destsize)
    finally:
        blosc2_free_ctx(dctx)
    if ret < 0:
        raise Blosc2Error(f'blosc2_getitem failed: {ret}')
    return out_bytes


def decode(data, *, out=None, numthreads: int | None = None):
    """Decode a blosc2 chunk.

    Parameters
    ----------
    out : int | bytearray | memoryview | None, optional
        See ``_zstd.decode`` for the full ``out=`` contract.
    numthreads : int, optional
        Blosc2 splits a chunk into blocks and can decompress them on
        separate threads. ``None`` or ``1`` uses the single-threaded
        call; anything higher goes through a decompression *context*,
        never ``blosc2_set_nthreads``, which is process-global state a
        library has no business changing.

        Worth knowing before reaching for it: this only pays on chunks
        big enough to hold several blocks, and on small ones it costs.
        Measured at 8 threads against the single-threaded call:

            1 MB chunk    0.42x   -- slower; context setup dominates
            8 MB chunk    2.68x
            64 MB chunk   5.92x

        Which is why it is opt-in rather than automatic: the default
        stays on the call that is never worse.
    """
    cdef:
        const uint8_t[::1] src
        uint8_t[::1] out_view             # writable view of caller buffer
        int32_t srcsize
        int32_t nbytes = 0, cbytes = 0, blocksize = 0
        int ret
        int nthreads = 1
        bytes out_bytes
        void* dst_ptr
        blosc2_context* dctx = NULL
        blosc2_dparams dparams

    if numthreads is not None:
        nthreads = int(numthreads)
        if nthreads < 1:
            nthreads = 1

    try:
        src = data
    except (TypeError, ValueError, BufferError):
        src = bytes(data)
    srcsize = <int32_t> src.shape[0]
    if srcsize == 0:
        if out is None or isinstance(out, int):
            return b''
        return out[:0]
    # A Blosc1 chunk's header is 16 bytes, and a few samples or a run of
    # zeros fit in the 16 after it. The library refuses a chunk that claims
    # the 32-byte header without having one.
    if srcsize < 16:
        raise Blosc2Error('blosc2 chunk too small to read header')

    ret = blosc2_cbuffer_sizes(<const void*> &src[0], &nbytes, &cbytes, &blocksize)
    if ret < 0:
        raise Blosc2Error(f'blosc2_cbuffer_sizes failed: {ret}')
    if nbytes < 0:
        raise Blosc2Error(f'blosc2 header declares {nbytes} bytes')

    cdef const void* src_ptr = <const void*> &src[0]

    # ----- caller-supplied writable buffer (zero-alloc path) -----
    if out is not None and not isinstance(out, int):
        try:
            out_view = out
        except (TypeError, ValueError, BufferError) as e:
            raise TypeError(
                f"blosc2 decode: out= must be int or writable buffer, "
                f"got {type(out).__name__}"
            ) from e
        if out_view.shape[0] < nbytes:
            raise Blosc2Error(
                f"blosc2 decode: out= buffer is {out_view.shape[0]} bytes "
                f"but the blosc2 header declares {nbytes} bytes")
        dst_ptr = <void*> &out_view[0]
        ret = _decompress_threaded(
            src_ptr, srcsize, dst_ptr, nbytes, nthreads)
        if ret < 0:
            raise Blosc2Error(f'blosc2_decompress failed: {ret}')
        del out_view
        return out[:ret]

    # ----- fresh bytes allocation -----
    if isinstance(out, int):
        if out < nbytes:
            raise Blosc2Error(
                f"blosc2 decode: out=int({out}) is less than the "
                f"blosc2 header's declared {nbytes} bytes")
    out_bytes = PyBytes_FromStringAndSize(NULL, <Py_ssize_t> nbytes)
    dst_ptr = <void*> PyBytes_AsString(out_bytes)
    ret = _decompress_threaded(
        src_ptr, srcsize, dst_ptr, nbytes, nthreads)
    if ret < 0:
        raise Blosc2Error(f'blosc2_decompress failed: {ret}')
    return out_bytes[:ret]


def check_signature(data) -> bool:
    """True if `data` starts with a blosc2 frame/chunk magic byte (0x02)."""
    # blosc2 chunks start with version byte = 0x02. Not unique enough for
    # reliable auto-detection, so callers should use format=/extension.
    cdef bytes head
    if isinstance(data, (bytes, bytearray)):
        head = bytes(data[:1])
    else:
        try:
            head = bytes(data)[:1]
        except Exception:
            return False
    return head == b'\x02'
