# opencodecs/codecs/_openjph.pyx
# distutils: language = c++
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: language_level = 3

"""HTJ2K codec via OpenJPH (libopenjph).

High-Throughput JPEG-2000 (ISO/IEC 15444-15) — a block-coder
replacement for the Part-1 EBCOT entropy coder. Same wavelet front
end as classic JPEG-2000 but ~10-20x faster encode/decode.

Built on top of OpenJPH's C++ ``ojph::codestream`` API via a thin
C shim (``openjph_shim.cpp``). All I/O goes through OpenJPH's
``mem_infile`` / ``mem_outfile`` so there are no temp files.

Supported pixels
================

  * 1 to 16384 components (the SIZ limit), all with the same precision
  * 1-32 bit precision: (u)int8, (u)int16 or (u)int32 samples
  * float32 (and float16 on decode), carried as the samples' bit
    patterns under an NLT type 3 marker (ISO/IEC 15444-2), the way
    imagecodecs and OpenJPH write floating point data
  * 2-D ``(H, W)``, 3-D ``(H, W, C)``, or planar ``(C, H, W)`` arrays

The keyword names and their meanings follow ``imagecodecs.htj2k_encode``
and ``imagecodecs.htj2k_decode``.

Output codestream is always raw HTJ2K (.j2c-style) — no JP2 box wrapping.
"""

from cpython.bytes cimport PyBytes_FromStringAndSize
from libc.stdint cimport uint8_t, uint16_t
from libc.string cimport memcpy

import math

import numpy as np
cimport numpy as cnp

from openjph cimport (
    opencodecs_htj2k_encode_params,
    opencodecs_htj2k_info,
    opencodecs_htj2k_encode,
    opencodecs_htj2k_decode,
    opencodecs_htj2k_decode_info,
    opencodecs_htj2k_free,
    opencodecs_htj2k_last_error,
    opencodecs_htj2k_last_warnings,
    opencodecs_htj2k_clear_warnings,
)

cnp.import_array()


class OpenJphError(RuntimeError):
    """Raised on OpenJPH (HTJ2K) encode/decode failures."""


class OpenJphUnsupportedFeature(OpenJphError):
    """The codestream uses a marker segment OpenJPH does not implement.

    OpenJPH warns about these and keeps decoding, which means the pixels
    it returns come from a codestream it did not fully read. Measured
    against the JPEG committee's reference images, such a decode can be
    far off: one conformance file with an unread QCD-in-tile marker
    differed from the reference by 954 levels. Returning that quietly
    would be worse than failing, so it is raised instead.

    Pass ``ignore_unsupported=True`` to get the image anyway.
    """


def last_warnings() -> str:
    """Warnings OpenJPH raised during the most recent call."""
    return opencodecs_htj2k_last_warnings().decode("utf-8", errors="replace")


cdef _check_warnings(bint ignore_unsupported):
    """Turn 'not supported' warnings into an exception.

    Collecting the warnings at all also stops OpenJPH printing them to
    the process's stdout, where they corrupt whatever the caller was
    writing.
    """
    warned = opencodecs_htj2k_last_warnings().decode("utf-8", errors="replace")
    if not warned:
        return
    unsupported = [ln for ln in warned.split("\n") if "not supported" in ln]
    if unsupported and not ignore_unsupported:
        seen = sorted(set(unsupported))
        raise OpenJphUnsupportedFeature(
            "OpenJPH could not read part of this codestream, so the decoded "
            "image would not match the encoder's: "
            + "; ".join(seen)
            + ". Pass ignore_unsupported=True to decode anyway.")
    import warnings as _w
    for line in sorted(set(warned.split("\n"))):
        if line and line not in unsupported:
            _w.warn(f"OpenJPH: {line}", RuntimeWarning, stacklevel=3)


cdef _raise(int rc, str where):
    msg = opencodecs_htj2k_last_error().decode("utf-8", errors="replace")
    # The shim already prefixes with the failing call; don't say it twice.
    if msg.startswith(where + ":"):
        msg = msg[len(where) + 1:].strip()
    raise OpenJphError(f"{where}: {msg} (rc={rc})")


_PROG_ORDERS = ("LRCP", "RLCP", "RPCL", "PCRL", "CPRL")
_PROFILES = ("IMF", "BROADCAST")


def _quantization(level):
    """imagecodecs' reading of ``level``: (qstep, qfactor).

    Up to 1 it is the irreversible quantization step, clamped to
    [0, 1] and held as a float32, and a step under 1e-5 means none at
    all. Above 1 it is a JPEG-style quality factor, clamped to
    [1, 100] (imagecodecs 2026.11.11: ``level <= 1.0`` is a step).
    """
    if level is None:
        return 0.0, 0
    level = float(level)
    if level <= 1.0:
        # imagecodecs holds the step in a C float before the 1e-5 test,
        # so a level of exactly 1e-5 (9.99999975e-6 as a float) is
        # lossless there; rounding it the same way keeps the bytes equal.
        qstep = float(np.float32(min(max(level, 0.0), 1.0)))
        if qstep < 0.00001:
            qstep = 0.0
        return qstep, 0
    return 0.0, int(min(level, 100.0))


def _max_decompositions(int width, int height, int tile_w, int tile_h):
    cdef int m = width if width < height else height
    if tile_w and tile_h:
        m = min(m, tile_w, tile_h)
    cdef int n = 0
    while m > 1:
        m >>= 1
        n += 1
    return n


def encode(
    data,
    level=None,
    *,
    rgb=None,
    planar=None,
    tile=None,
    resolutions=None,
    reversible=None,
    tlm=None,
    tilepart=None,
    block_size=None,
    prog_order=None,
    profile=None,
    num_decomp=None,
    bitspersample=None,
) -> bytes:
    """Encode an ndarray as an HTJ2K codestream.

    Parameters
    ----------
    data
        2-D ``(H, W)``, 3-D ``(H, W, C)``, or with ``planar=True``
        ``(C, H, W)``. uint8, int8, uint16, int16, uint32, int32 or
        float32. A float32 image is written as the bit patterns of its
        samples with an NLT type 3 marker; it round-trips exactly only
        on the reversible path.
    level : float, optional
        ``None`` (default) is the reversible, mathematically lossless
        path. Below 1, the irreversible quantization step (smaller is
        closer to lossless; under 1e-5 means lossless). From 1 to 100,
        a JPEG-style quality factor on the irreversible path. This is
        ``imagecodecs.htj2k_encode``'s ``level``. The step is a fraction
        of the declared range (``bitspersample``). For float32 it applies
        to the samples' bit patterns, so only steps up to 1/512, which
        leave the exponents in place, are taken; larger ones and quality
        factors raise ValueError, as do levels so fine that OpenJPH's 30
        magnitude bits do not hold them (100 at over 24 bits).
    rgb : bool, optional
        Apply the component transform (RCT when reversible, ICT when
        not) to components 0..2. ``None`` turns it on for interleaved
        3- and 4-component integer input, as imagecodecs and OpenJPH's
        ``ojph_compress`` do; ``False`` leaves the components alone.
        ``True`` applies it to any integer input with 3 or more
        components, planar included (imagecodecs ignores ``rgb=True``
        for planar input), and raises ValueError for float32 input or
        fewer than 3 components.
    planar : bool, optional
        ``True`` reads ``data`` as ``(C, H, W)``. ``None`` does so only
        when the last axis is longer than 4 and the first is 4 or
        shorter, imagecodecs' rule.
    tile : (int, int), optional
        Tile ``(width, height)``; ``None`` writes one tile.
    resolutions : int, optional
        Resolution levels, one more than the DWT decompositions, as
        imagecodecs 2026.11.11 reads it (before, it was the number of
        decompositions); clamped to 1-33 and to what the image (or tile)
        size allows. ``None`` keeps OpenJPH's default of 6 (5
        decompositions). With one level, lossless and without the
        component transform, OpenJPH and imagecodecs corrupt every sample
        at the lowest value of its range, such as the zeros of an unsigned
        image; here they are kept.
    reversible : bool, optional
        Force the reversible (5/3) or irreversible (9/7) path. ``None``
        picks reversible exactly when ``level`` asks for no loss.
        ``reversible=True`` with a lossy ``level`` raises ValueError.
    tlm : bool, optional
        Write a TLM (tile-part length) marker.
    tilepart : int, optional
        Tile-part divisions: 1 at resolutions, 2 at components, 3 both.
    block_size : (int, int), optional
        Code-block ``(width, height)``; default 64 x 64. Powers of two
        from 4 to 1024 with a product up to 4096. ``(1024, 4)`` raises
        ValueError when a wavelet band of the image is wider than 1022
        samples: OpenJPH's encoder overruns a buffer on blocks that wide
        and writes damaged data.
    prog_order : str, optional
        Progression order, one of LRCP, RLCP, RPCL, PCRL, CPRL.
    profile : str, optional
        ``"IMF"`` or ``"BROADCAST"``.
    num_decomp : int, optional
        DWT decomposition levels, used exactly as given (no clamping).
        Kept from earlier opencodecs releases; ``resolutions`` is the
        imagecodecs name.
    bitspersample : int, optional
        Significant bits per sample written to the codestream, from 1 to
        the dtype's bit width; ``None`` is the dtype's width, and for a
        lossy encode of 32-bit integers the fewest bits from 17 up that
        hold the samples. float32 takes only 32. A sample outside that
        many bits raises ValueError (imagecodecs writes it without a
        check).

    Returns
    -------
    bytes
        Raw HTJ2K codestream (.j2c).
    """
    cdef:
        opencodecs_htj2k_encode_params p
        void* out_buf = NULL
        size_t out_size = 0
        int rc
        bytes prog_b = None
        bytes profile_b = None

    arr = np.ascontiguousarray(data)
    kind = arr.dtype.kind
    itemsize = arr.dtype.itemsize
    is_float = False
    if kind in "ui" and itemsize in (1, 2, 4):
        is_signed = kind == "i"
    elif kind == "f" and itemsize == 4:
        is_float = True
        is_signed = True
    else:
        raise OpenJphError(
            f"HTJ2K encode: unsupported dtype {arr.dtype}; expected "
            f"uint8/int8/uint16/int16/uint32/int32/float32")
    if not arr.dtype.isnative:
        arr = arr.astype(arr.dtype.newbyteorder("="))

    if arr.ndim == 2:
        planar = False
        height, width = arr.shape
        components = 1
    elif arr.ndim == 3:
        # No guessing from the shape: imagecodecs 2026.11.11 dropped its
        # "last axis > 4 and first <= 4 means planar" rule, so a 3-D
        # array is (height, width, components) unless planar=True.
        if planar:
            components, height, width = arr.shape
        else:
            height, width, components = arr.shape
    else:
        raise OpenJphError(f"HTJ2K encode: unsupported ndim {arr.ndim}")
    if height < 1 or width < 1 or components < 1:
        raise OpenJphError(f"HTJ2K encode: empty image {arr.shape}")
    if components > 16384:
        # SIZ Csiz is 1 to 16384 (ISO/IEC 15444-1 Table A.9); OpenJPH
        # would write a codestream outside that range without an error.
        raise OpenJphError(
            f"HTJ2K encode: {components} components; a codestream holds "
            f"at most 16384")

    bit_depth = 8 * itemsize
    if bitspersample is not None:
        bit_depth = int(bitspersample)
        if is_float and bit_depth != 32:
            raise ValueError("HTJ2K encode: float32 requires bitspersample=32")
        if not 1 <= bit_depth <= 8 * itemsize:
            raise ValueError(
                f"HTJ2K encode: bitspersample={bitspersample!r} is outside "
                f"1-{8 * itemsize} for {arr.dtype}")
        if bit_depth < 8 * itemsize and arr.size:
            if is_signed:
                lo, hi = -(1 << (bit_depth - 1)), (1 << (bit_depth - 1)) - 1
            else:
                lo, hi = 0, (1 << bit_depth) - 1
            if arr.min() < lo or arr.max() > hi:
                raise ValueError(
                    f"HTJ2K encode: a sample does not fit in "
                    f"bitspersample={bit_depth} (range {lo} to {hi})")

    qstep, qfactor = _quantization(level)
    lossy_level = qstep > 0.0 or qfactor > 0
    if reversible is None:
        is_reversible = not lossy_level
    else:
        is_reversible = bool(reversible)
        if is_reversible and lossy_level:
            raise ValueError(
                f"HTJ2K encode: level={level!r} asks for lossy "
                f"quantization, which the reversible path does not do; "
                f"drop reversible=True or the level")
    if is_float and not is_reversible:
        if qstep <= 0.0 and not qfactor:
            # imagecodecs' minimum step for irreversible float32
            qstep = 1.0 / 16384.0
        if qfactor or qstep > 1.0 / 512.0:
            # 2**-9 of the 32 bits is one step of a float32's exponent.
            # Past it values come back wrong by powers of two, infinite
            # ones included.
            raise ValueError(
                f"HTJ2K encode: level={level!r} is too coarse for float32, "
                f"whose bit patterns are what gets quantized; use a step up "
                f"to 1/512 (0.00195), or level=None for lossless")
    if not (is_reversible or is_float) and itemsize == 4 and bitspersample is None:
        # The step is relative to the declared range: at 32 bits a label
        # image would be quantized away.
        lo, hi = int(arr.min()), int(arr.max())
        bit_depth = max(17, max(hi, -1 - lo).bit_length() + 1 if is_signed
                        else hi.bit_length())

    # rgb=None follows imagecodecs: the transform for interleaved 3- and
    # 4-component integer input only. An explicit rgb=True is honored
    # for planar input too, and refused where it cannot apply, rather
    # than dropped as imagecodecs drops it.
    if rgb is None:
        color_transform = (components in (3, 4) and not planar
                           and not is_float)
    elif rgb:
        if components < 3:
            raise ValueError(
                f"HTJ2K encode: rgb=True needs 3 or more components, "
                f"got {components}")
        if is_float:
            raise ValueError(
                "HTJ2K encode: rgb=True is not supported for float32 "
                "input; the component transform would mix the NLT bit "
                "patterns of different components. Pass rgb=False or "
                "rgb=None")
        color_transform = True
    else:
        color_transform = False

    tile_w = tile_h = 0
    if tile is not None:
        tile_w, tile_h = (int(v) for v in tile)

    if num_decomp is not None and resolutions is not None:
        raise ValueError(
            "HTJ2K encode: pass resolutions= or num_decomp=, not both")
    decomp = -1
    if num_decomp is not None:
        decomp = int(num_decomp)
        if decomp < 0:
            raise ValueError(f"num_decomp must be >= 0, got {num_decomp}")
    elif resolutions is not None:
        # The number of resolution levels, one more than decompositions,
        # as imagecodecs 2026.11.11 reads it (clamped to 1-33).
        decomp = min(max(1, min(int(resolutions), 33)) - 1,
                     _max_decompositions(width, height, tile_w, tile_h))

    if tilepart is None:
        tp = 0
    elif isinstance(tilepart, str):
        # imagecodecs' HTJ2K.TILEPART flag names, or both joined by '|'.
        names = {"resolutions": 1, "components": 2, "r": 1, "c": 2}
        tp = 0
        for part in tilepart.lower().replace(",", "|").split("|"):
            part = part.strip()
            if part not in names:
                raise ValueError(f"HTJ2K encode: unknown tilepart {tilepart!r}")
            tp |= names[part]
    else:
        tp = int(tilepart)
    block_w = block_h = 0
    if block_size is not None:
        block_w, block_h = (int(v) for v in block_size)
    levels = 5 if decomp < 0 else decomp        # OpenJPH's default
    if not is_reversible:
        # The magnitude bits the lowest band needs: OpenJPH divides the step
        # by its gain, about 2 a level. Above 30 it takes a 64-bit path that
        # has no lossy encoder and calls a null pointer, and above 31 the
        # exponent no longer fits QCD.
        if qstep > 0.0:
            step = qstep
        elif qfactor >= 97:
            step = 0.2 * (1.0 - qfactor / 100.0) + 0.7071 * 2.0 ** -bit_depth
        else:           # below 97 none is finer than 0.006
            step = 0.006 if qfactor else 2.0 ** -min(16, bit_depth)
        if levels + 0.5 - math.log2(step) > 30.01:
            raise ValueError(
                f"HTJ2K encode: level={level!r} on {bit_depth}-bit samples "
                f"with {levels} wavelet levels needs more than the 30 "
                f"magnitude bits OpenJPH has for lossy data; use a larger "
                f"step (level=99, for example), fewer resolutions, or "
                f"level=None for lossless")
    if block_w == 1024:
        # OpenJPH 0.33's block encoder keeps one entry per pair of columns,
        # and two more, in arrays of 513: 512 pairs overrun them.
        band_w = min(tile_w, width) if tile_w and tile_h else width
        if levels:
            band_w = (band_w + 1) // 2
        if band_w > 1022:
            raise ValueError(
                f"HTJ2K encode: block_size={tuple(block_size)!r} is not "
                f"possible for this image: OpenJPH writes damaged data for "
                f"code-blocks wider than 1022 samples. Use a width of 512 "
                f"or less, or tiles")
    # Without a wavelet level OpenJPH has no room for the lowest sample,
    # unless the component transform adds a bit, or for a uint32 sample
    # from 2**31 up, and at 1 bit none for the wavelet's rounding; see the
    # shim. Other images are written as imagecodecs writes them.
    headroom = is_reversible and bit_depth == 1
    if is_reversible and levels == 0:
        if is_float:
            if (arr.view(np.int32) == -1).any():
                raise ValueError(
                    "HTJ2K encode: OpenJPH cannot store a NaN with every "
                    "bit set without a wavelet level; use resolutions=2 or "
                    "more on an image of 2 x 2 or larger, or leave "
                    "resolutions= out")
        else:
            lowest = -(1 << (bit_depth - 1)) if is_signed else 0
            headroom = (
                headroom
                or not color_transform and int(arr.min()) == lowest
                or bit_depth == 32 and not is_signed
                and int(arr.max()) >= 1 << 31)
    if prog_order is not None:
        if str(prog_order).upper() not in _PROG_ORDERS:
            raise ValueError(
                f"prog_order must be one of {_PROG_ORDERS}, got {prog_order!r}")
        prog_b = str(prog_order).upper().encode()
    if profile is not None:
        if str(profile).upper() not in _PROFILES:
            raise ValueError(
                f"profile must be one of {_PROFILES}, got {profile!r}")
        profile_b = str(profile).upper().encode()

    p.width = <int> width
    p.height = <int> height
    p.components = <int> components
    p.bit_depth = bit_depth
    p.is_signed = 1 if is_signed else 0
    p.bytes_per_sample = <int> itemsize
    p.src_planar = 1 if (planar or components == 1) else 0
    p.reversible = 1 if is_reversible else 0
    p.irrev_delta = <float> qstep
    p.qfactor = <int> qfactor
    p.num_decomp = <int> decomp
    p.color_transform = 1 if color_transform else 0
    p.nlt_binary_complement = 1 if is_float else 0
    p.headroom = 1 if headroom else 0
    p.tile_w = <int> tile_w
    p.tile_h = <int> tile_h
    p.tlm = 1 if tlm else 0
    p.tilepart_resolutions = 1 if tp & 1 else 0
    p.tilepart_components = 1 if tp & 2 else 0
    p.block_w = <int> block_w
    p.block_h = <int> block_h
    p.prog_order = NULL
    p.profile = NULL
    if prog_b is not None:
        p.prog_order = <const char*> prog_b
    if profile_b is not None:
        p.profile = <const char*> profile_b

    opencodecs_htj2k_clear_warnings()
    rc = opencodecs_htj2k_encode(
        <const void*> cnp.PyArray_DATA(<cnp.ndarray> arr), &p, &out_buf,
        &out_size)
    if rc != 0:
        _raise(rc, "encode")
    try:
        return PyBytes_FromStringAndSize(<const char*> out_buf,
                                         <Py_ssize_t> out_size)
    finally:
        opencodecs_htj2k_free(out_buf)


def _reductions(reduce, skipres):
    """Resolve ``reduce`` and imagecodecs' ``skipres`` to (data, recon)."""
    if skipres is None:
        r = int(reduce)
        if r < 0:
            raise ValueError(f"reduce must be >= 0, got {reduce}")
        return r, r
    try:
        rd, rr = skipres
    except TypeError:
        rd = rr = skipres
    rd, rr = int(rd), int(rr)
    if reduce and (rd, rr) != (int(reduce), int(reduce)):
        raise ValueError(
            f"reduce={reduce} and skipres={skipres!r} disagree; pass one")
    if rd < 0 or rr < 0:
        raise ValueError(f"skipres must be >= 0, got {skipres!r}")
    if rr > rd:
        raise ValueError(
            f"skipres: the reconstruction cannot skip more resolutions "
            f"({rr}) than are left unread ({rd})")
    return rd, rr


def _output_dtype(int bit_depth, bint is_signed, int nlt_type):
    """dtype for a uniform codestream, as imagecodecs.htj2k_decode picks it."""
    if bit_depth < 1 or bit_depth > 32:
        raise OpenJphError(f"HTJ2K decode: unsupported bit depth {bit_depth}")
    itemsize = 1 if bit_depth <= 8 else (2 if bit_depth <= 16 else 4)
    if nlt_type == 3:
        # NLT type 3 (binary complement, ISO/IEC 15444-2) is how
        # floating point samples travel: the decoded integers are the
        # bit patterns of IEEE floats of the same width.
        if itemsize == 1:
            raise OpenJphUnsupportedFeature(
                "HTJ2K decode: an NLT type 3 component of 8 bits or "
                "fewer has no floating point type to return")
        return np.dtype(f"f{itemsize}")
    if nlt_type != 0:
        raise OpenJphUnsupportedFeature(
            f"HTJ2K decode: nonlinearity (NLT) type {nlt_type} is not "
            f"supported; the samples would come back without it applied")
    return np.dtype(f"{'i' if is_signed else 'u'}{itemsize}")


def decode_info(data, *, int reduce=0, skipres=None,
                bint resilient=False) -> dict:
    """Read the HTJ2K headers without decoding any samples.

    ``reduce`` reports the geometry a decode at that reduction would
    produce, so a pyramid's level shapes cost only a header parse.
    ``num_decompositions`` in the result is the largest ``reduce`` the
    codestream supports. ``dtype`` is what :func:`decode` returns, or
    ``None`` when the codestream is one decode refuses.
    """
    cdef:
        const uint8_t[::1] src
        size_t srcsize
        opencodecs_htj2k_info info
        int rd, rr, rc

    rd, rr = _reductions(reduce, skipres)
    opencodecs_htj2k_clear_warnings()

    if isinstance(data, (bytes, bytearray)):
        src = data
    else:
        src = bytes(data)
    srcsize = <size_t> src.shape[0]
    if srcsize == 0:
        raise OpenJphError("decode_info: empty input")

    rc = opencodecs_htj2k_decode_info(
        <const void*> &src[0], srcsize, rd, rr, 1 if resilient else 0, &info)
    if rc != 0:
        _raise(rc, "decode_info")
    try:
        dtype = (_output_dtype(info.bit_depth, info.is_signed, info.nlt_type)
                 if info.uniform else None)
    except OpenJphError:
        dtype = None
    return {
        "width": info.width,
        "height": info.height,
        "components": info.components,
        "bit_depth": info.bit_depth,
        "signed": bool(info.is_signed),
        "num_decompositions": info.num_decompositions,
        "color_transform": bool(info.color_transform),
        "nlt_type": info.nlt_type,
        "uniform": bool(info.uniform),
        "dtype": dtype,
    }


def _decode_target(out, shape, dtype):
    """Validate a caller's ``out=`` for :func:`decode`; return the array."""
    nbytes = int(np.prod(shape)) * dtype.itemsize
    if isinstance(out, np.ndarray):
        if out.shape != tuple(shape):
            raise ValueError(
                f"HTJ2K decode: out.shape={out.shape} does not match the "
                f"output shape {tuple(shape)}")
        if out.dtype != dtype:
            raise ValueError(
                f"HTJ2K decode: out.dtype={out.dtype} does not match the "
                f"output dtype {dtype}")
        if not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError(
                "HTJ2K decode: out must be C-contiguous and writable")
        return out
    try:
        view = memoryview(out)
    except TypeError:
        raise TypeError(
            f"HTJ2K decode: out must be an ndarray or a writable buffer, "
            f"got {type(out).__name__}") from None
    if view.readonly or not view.c_contiguous:
        raise ValueError(
            "HTJ2K decode: out must be C-contiguous and writable")
    if view.nbytes != nbytes:
        raise ValueError(
            f"HTJ2K decode: out holds {view.nbytes} bytes; the output "
            f"needs {nbytes}")
    return np.frombuffer(view.cast("B"), dtype=dtype).reshape(shape)


# ---------------------------------------------------------------------------
# Tile-parallel decode
# ---------------------------------------------------------------------------
#
# OpenJPH decodes a codestream from one ojph::codestream object, line by
# line, on the calling thread: it has no threads of its own and no way to
# ask for part of an image (restrict_input_resolution drops resolutions,
# not area). Measured on a 4096 x 4096 uint16 lossless image, the
# finest resolution alone is about 80% of the decode (reduce=1 took 25 of
# 120 ms), so nothing short of splitting the image helps. JPEG 2000 tiles
# are the one split the format itself makes: each tile is coded on its
# own. A codestream of several tiles is therefore cut into one
# single-tile codestream per tile (the main header, with SIZ narrowed to
# the tile at the same reference-grid coordinates, so code-blocks,
# precincts and wavelet parity are unchanged, and the tile's
# tile-parts) and the tiles decode on separate threads. The pixels are
# identical; a 4096 x 4096 image in 16 tiles of 1024 decoded in 10 ms on
# 16 threads instead of 110. An untiled image has nothing to divide.

_SOC_SIZ = b"\xff\x4f\xff\x51"
_TILE_PART_MIN = 14     # SOT marker segment and SOD: the least one tile takes


def _check_tile_count(const uint8_t[::1] src):
    """Refuse more tiles than a codestream of this length can hold.

    OpenJPH builds the structures of every tile the SIZ marker declares,
    hundreds of kilobytes each, before it reads the first one, so a
    damaged image size in a file of a few kilobytes took gigabytes. Every
    tile has at least one tile-part."""
    head = bytes(src[:40])
    if len(head) < 40 or head[:4] != _SOC_SIZ:
        return
    xsiz, ysiz, _, _, xt, yt, xto, yto = (
        int.from_bytes(head[i:i + 4], "big") for i in range(8, 40, 4))
    if xt == 0 or yt == 0 or xsiz <= xto or ysiz <= yto:
        return              # OpenJPH reports these
    tiles = -(-(xsiz - xto) // xt) * -(-(ysiz - yto) // yt)
    if tiles * _TILE_PART_MIN > src.shape[0]:
        raise OpenJphError(
            f"HTJ2K decode: the header declares {tiles} tiles, more than "
            f"{src.shape[0]} bytes can hold")


def _tile_plan(data):
    """How to cut a multi-tile codestream into single-tile ones, or None.

    None for anything this does not handle plainly (one tile, component
    subsampling, packed headers in the main header (PPM), a malformed
    marker or tile-part layout); those decode as one codestream, which
    also raises the precise error for a damaged one.
    """
    import struct
    try:
        mv = memoryview(data).cast("B")
    except (TypeError, ValueError, BufferError):
        return None
    n = len(mv)
    if n < 42 or bytes(mv[:4]) != _SOC_SIZ:
        return None
    lsiz = int.from_bytes(mv[4:6], "big")
    if lsiz < 41 or 4 + lsiz > n:
        return None
    siz = bytes(mv[2:4 + lsiz])
    (xsiz, ysiz, xo, yo, xt, yt, xto, yto, csiz) = struct.unpack(">IIIIIIIIH", siz[6:40])
    if xt == 0 or yt == 0 or xsiz <= xo or ysiz <= yo or len(siz) < 40 + 3 * csiz:
        return None
    for c in range(csiz):
        if siz[41 + 3 * c] != 1 or siz[42 + 3 * c] != 1:
            return None
    ntx = -(-(xsiz - xto) // xt)
    nty = -(-(ysiz - yto) // yt)
    if ntx * nty < 2 or ntx * nty * _TILE_PART_MIN > n:
        return None
    pos = 4 + lsiz
    main = []
    while True:
        if pos + 4 > n:
            return None
        marker = int.from_bytes(mv[pos:pos + 2], "big")
        if marker == 0xFF90:
            break
        length = int.from_bytes(mv[pos + 2:pos + 4], "big")
        if marker < 0xFF40 or marker == 0xFF60 or length < 2 or pos + 2 + length > n:
            return None
        if marker not in (0xFF55, 0xFF57):   # TLM and PLM index the whole file
            main.append((pos, pos + 2 + length))
        pos += 2 + length
    parts = [[] for _ in range(ntx * nty)]
    end_of_data = n - 2 if bytes(mv[n - 2:n]) == b"\xff\xd9" else n
    while pos < end_of_data:
        if pos + 12 > n or int.from_bytes(mv[pos:pos + 2], "big") != 0xFF90:
            return None
        lsot, isot, psot = struct.unpack(">HHI", mv[pos + 2:pos + 10])
        end = end_of_data if psot == 0 else pos + psot
        if lsot != 10 or isot >= ntx * nty or end > end_of_data or end < pos + 14:
            return None
        parts[isot].append((pos, end))
        pos = end
    if any(not p for p in parts):
        return None
    tiles = []
    for t in range(ntx * nty):
        gx0, gy0 = xto + (t % ntx) * xt, yto + (t // ntx) * yt
        x0, y0 = max(gx0, xo), max(gy0, yo)
        x1, y1 = min(gx0 + xt, xsiz), min(gy0 + yt, ysiz)
        head = siz[:6] + struct.pack(">IIIIIIII", x1, y1, x0, y0, xt, yt, gx0, gy0) + siz[38:]
        tiles.append((x0 - xo, y0 - yo, x1 - xo, y1 - yo, head, parts[t]))
    return mv, main, tiles


def _tile_codestream(mv, main, tile):
    """One tile of a multi-tile codestream as a codestream of its own."""
    head = [b"\xff\x4f", tile[4]]
    head.extend(mv[a:b] for a, b in main)
    for a, b in tile[5]:
        head.append(mv[a:a + 4])
        head.append(b"\x00\x00")           # the tile is tile 0 of its codestream
        head.append(mv[a + 6:b])
    head.append(b"\xff\xd9")
    return b"".join(head)


def _decode_tiled(data, numthreads, planar, out):
    """Decode a multi-tile codestream one tile per task; None to decode it whole.

    None when the codestream is not one :func:`_tile_plan` cuts, when the
    worker policy gives one thread, or when any tile fails or draws a
    warning from OpenJPH: the whole decode then runs and returns the
    image, warns, or raises its usual error, exactly as without tiles.
    """
    plan = _tile_plan(data)
    if plan is None:
        return None
    mv, main, tiles = plan
    try:
        info = decode_info(data)
    except OpenJphError:
        return None
    dtype = info["dtype"]
    if dtype is None or info["nlt_type"] not in (0, 3):
        return None
    comps = info["components"]
    from opencodecs.core.parallel import parallel_call, resolve_workers, run_batched
    workers = resolve_workers(numthreads, len(tiles),
                              output_bytes=info["width"] * info["height"] * comps
                              * dtype.itemsize)
    if workers <= 1:
        return None
    if planar is None:
        planar = not info["color_transform"]
    if comps == 1:
        shape = (info["height"], info["width"])
    elif planar:
        shape = (comps, info["height"], info["width"])
    else:
        shape = (info["height"], info["width"], comps)
    result = np.empty(shape, dtype=dtype) if out is None else _decode_target(out, shape, dtype)
    failed = []

    def one(tile):
        x0, y0, x1, y1 = tile[:4]
        try:
            pixels = decode(_tile_codestream(mv, main, tile), planar=planar, numthreads=1,
                            _tile=True)
            if comps == 1:
                result[y0:y1, x0:x1] = pixels
            elif planar:
                result[:, y0:y1, x0:x1] = pixels
            else:
                result[y0:y1, x0:x1] = pixels
        except Exception:   # any failure: decode the codestream whole instead
            failed.append(tile)

    with parallel_call():
        run_batched(one, tiles, workers, name="htj2k-tiles")
    return None if failed else result


def decode(data, *, bint ignore_unsupported=False, int reduce=0,
           planar=None, skipres=None, bint resilient=False,
           out=None, numthreads=None, bint _tile=False) -> np.ndarray:
    """Decode an HTJ2K codestream to an ndarray.

    Raises :class:`OpenJphUnsupportedFeature` when OpenJPH reports that
    it skipped a marker segment it does not implement; pass
    ``ignore_unsupported=True`` to accept the image regardless.

    The dtype follows the codestream: (u)int8, (u)int16 or (u)int32 by
    precision and sign, and float16/float32 when the components carry
    an NLT type 3 marker. A codestream whose components differ in
    precision, sign or sampling raises :class:`OpenJphError`.

    Parameters
    ----------
    reduce : int, optional
        Skip this many of the finest wavelet resolutions, returning an
        image about ``2**reduce`` times smaller on each axis. OpenJPH
        never reads those subbands, so this costs proportionally less
        than a full decode rather than being a downscale of one. Raises
        when it exceeds the codestream's decomposition count, which
        :func:`decode_info` reports as ``num_decompositions``.
    planar : bool, optional
        ``True`` returns a multi-component image as ``(C, H, W)`` and
        ``False`` as ``(H, W, C)``. ``None``, as in imagecodecs,
        returns ``(H, W, C)`` when the codestream uses the component
        transform (an RGB or RGBA image) and ``(C, H, W)`` when it does
        not. A single component is always ``(H, W)``.
    skipres : int or (int, int), optional
        imagecodecs' name for the reduction: an int is the same as
        ``reduce``; a pair is (resolutions left unread, resolutions
        left out of the reconstruction).
    resilient : bool, optional
        Ask OpenJPH to tolerate damaged codestreams.
    out : numpy.ndarray or writable buffer, optional
        Decode into this array instead of a new one, as in
        imagecodecs. An ndarray must have exactly the output shape and
        dtype and be C-contiguous and writable; any other writable
        buffer must hold exactly the output's bytes and is returned
        viewed as the output array. A mismatch raises ValueError.
    numthreads : int, optional
        Threads for a codestream of several tiles, which decode
        independently, one tile per task. ``None`` sizes the pool by the
        tile count and image size (``resolve_workers``); ``1`` decodes on
        the calling thread. OpenJPH itself decodes a tile on one thread,
        so an untiled image always does too. Tiles are not split this way
        with ``reduce``, ``skipres``, ``resilient`` or
        ``ignore_unsupported``.
    """
    cdef:
        const uint8_t[::1] src
        size_t srcsize
        opencodecs_htj2k_info info
        int rd, rr, rc
        int bytes_per_sample
        int res_flag = 1 if resilient else 0
        int planar_flag
        void* out_ptr
        size_t out_nbytes
        cnp.ndarray result

    from opencodecs.core.memory import check_memory

    rd, rr = _reductions(reduce, skipres)
    if (rd == 0 and rr == 0 and not resilient and not ignore_unsupported
            and numthreads != 1):
        tiled = _decode_tiled(data, numthreads, planar, out)
        if tiled is not None:
            return tiled
    opencodecs_htj2k_clear_warnings()

    if isinstance(data, (bytes, bytearray)):
        src = data
    else:
        src = bytes(data)
    srcsize = <size_t> src.shape[0]
    if srcsize == 0:
        raise OpenJphError("decode: empty input")

    if not resilient:
        _check_tile_count(src)

    # Sized at the SAME reduction the decode will use, so the buffer
    # matches the reconstructed extent rather than the full image.
    with nogil:
        rc = opencodecs_htj2k_decode_info(
            <const void*> &src[0], srcsize, rd, rr, res_flag, &info)
    if rc != 0:
        _raise(rc, "decode_info")
    if not info.uniform:
        raise OpenJphError(
            "HTJ2K decode: the components differ in precision, sign, "
            "nonlinearity or subsampling; not supported")

    if info.nlt_type != 0 and info.nlt_type != 3 and ignore_unsupported:
        dtype = _output_dtype(info.bit_depth, info.is_signed, 0)
    else:
        dtype = _output_dtype(info.bit_depth, info.is_signed, info.nlt_type)
    bytes_per_sample = dtype.itemsize

    if planar is None:
        # imagecodecs.htj2k_decode: interleave only what the encoder
        # marked as color (COD SGcod), keep other component sets planar.
        planar = not info.color_transform
    if info.components == 1:
        shape = (info.height, info.width)
        planar_flag = 1
    elif planar:
        shape = (info.components, info.height, info.width)
        planar_flag = 1
    else:
        shape = (info.height, info.width, info.components)
        planar_flag = 0

    # The shim writes integers; a float result is the same bits.
    int_dtype = np.dtype(f"{'i' if (info.is_signed or dtype.kind == 'f') else 'u'}"
                         f"{bytes_per_sample}")
    if out is None:
        check_memory(int(np.prod(shape, dtype=object)) * bytes_per_sample,
                     f"a {info.width} x {info.height} HTJ2K image")
        result = np.empty(shape, dtype=int_dtype)
    else:
        result = _decode_target(out, shape, dtype)

    # OpenJPH works over raw pointers here and its warning buffer in
    # the shim is already thread_local, so nothing in the decode
    # touches Python or shared state.
    out_ptr = <void*> cnp.PyArray_DATA(result)
    out_nbytes = <size_t> result.nbytes
    with nogil:
        rc = opencodecs_htj2k_decode(
            <const void*> &src[0], srcsize,
            out_ptr, out_nbytes,
            bytes_per_sample, rd, rr, res_flag, planar_flag)
    if rc != 0:
        _raise(rc, "decode")

    if _tile and opencodecs_htj2k_last_warnings()[0] != 0:
        # One tile of a split codestream: let the whole decode report it,
        # once, as it always has.
        raise OpenJphError("decode: OpenJPH warned about a tile")
    _check_warnings(ignore_unsupported)

    if result.dtype != dtype:
        return result.view(dtype)
    return result
