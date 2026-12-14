# opencodecs/codecs/_jxl.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: language_level = 3

"""Streaming JPEG XL codec for opencodecs.

Provides:
    JxlReader  - cdef class. Parses header eagerly, yields decoded frames
                 one at a time via iter_frames(). Releases the GIL during
                 each JxlDecoderProcessInput call.
    JxlWriter  - cdef class. Streaming encoder; write_frame() drains
                 compressed bytes to the destination after each frame
                 (FlushInput is called between frames so the output is
                 available without waiting for the full input).

Color: first-class Display P3 / BT.2100 PQ / HLG / linear via the unified
ColorSpec from opencodecs.core.color.

Module-level convenience functions encode() / decode() / iter_frames() /
open() are thin wrappers over the cdef classes.
"""

import io
import os

import numpy as np
cimport numpy as cnp

from libc.stdint cimport uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport malloc, free, realloc
from libc.string cimport memset, memcpy, memmove
from cpython.bytes cimport PyBytes_FromStringAndSize, PyBytes_AsString

from libjxl cimport *

cnp.import_array()


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------

_DEC_STATUS_NAMES = {
    0: 'JXL_DEC_SUCCESS',
    1: 'JXL_DEC_ERROR',
    2: 'JXL_DEC_NEED_MORE_INPUT',
    3: 'JXL_DEC_NEED_PREVIEW_OUT_BUFFER',
    5: 'JXL_DEC_NEED_IMAGE_OUT_BUFFER',
    6: 'JXL_DEC_JPEG_NEED_MORE_OUTPUT',
    0x40: 'JXL_DEC_BASIC_INFO',
    0x100: 'JXL_DEC_COLOR_ENCODING',
    0x200: 'JXL_DEC_PREVIEW_IMAGE',
    0x400: 'JXL_DEC_FRAME',
    0x1000: 'JXL_DEC_FULL_IMAGE',
    0x2000: 'JXL_DEC_JPEG_RECONSTRUCTION',
    0x4000: 'JXL_DEC_BOX',
    0x8000: 'JXL_DEC_FRAME_PROGRESSION',
    0x10000: 'JXL_DEC_BOX_COMPLETE',
}


_ENC_STATUS_NAMES = {
    0: 'JXL_ENC_SUCCESS',
    1: 'JXL_ENC_ERROR',
    2: 'JXL_ENC_NEED_MORE_OUTPUT',
}


_ENC_ERR_NAMES = {
    0: 'JXL_ENC_ERR_OK',
    1: 'JXL_ENC_ERR_GENERIC',
    2: 'JXL_ENC_ERR_OOM',
    3: 'JXL_ENC_ERR_JBRD',
    4: 'JXL_ENC_ERR_BAD_INPUT',
    0x80: 'JXL_ENC_ERR_NOT_SUPPORTED',
    0x81: 'JXL_ENC_ERR_API_USAGE',
}


from opencodecs.core.errors import JxlError


cdef _raise_dec(str func, int status):
    name = _DEC_STATUS_NAMES.get(status, f'unknown {status}')
    raise JxlError(f'{func} returned {name}')


cdef _raise_enc(str func, int status, int err_code=-1):
    name = _ENC_STATUS_NAMES.get(status, f'unknown {status}')
    if err_code >= 0:
        ename = _ENC_ERR_NAMES.get(err_code, f'unknown {err_code}')
        raise JxlError(f'{func} returned {name} ({ename})')
    raise JxlError(f'{func} returned {name}')


# ---------------------------------------------------------------------------
# libjxl version
# ---------------------------------------------------------------------------

def libjxl_version() -> str:
    cdef uint32_t v = JxlDecoderVersion()
    return f'{v // 1000000}.{(v // 1000) % 1000}.{v % 1000}'


def check_signature(data) -> bool:
    """Return True if `data` looks like a JPEG XL stream."""
    cdef:
        const uint8_t[::1] buf = data
        JxlSignature sig
        size_t n = min(<size_t> buf.shape[0], <size_t> 16)
    if n == 0:
        return False
    sig = JxlSignatureCheck(&buf[0], n)
    return sig == JXL_SIG_CODESTREAM or sig == JXL_SIG_CONTAINER


# ---------------------------------------------------------------------------
# dtype <-> JxlPixelFormat helpers
# ---------------------------------------------------------------------------

cdef int _dtype_to_jxl(object dtype, JxlDataType* out, uint32_t* bps,
                      uint32_t* exp_bps) except -1:
    """Set JxlDataType + bits-per-sample from a numpy dtype."""
    cdef object d = np.dtype(dtype)
    if d == np.uint8:
        out[0] = JXL_TYPE_UINT8
        bps[0] = 8
        exp_bps[0] = 0
    elif d == np.uint16:
        out[0] = JXL_TYPE_UINT16
        bps[0] = 16
        exp_bps[0] = 0
    elif d == np.float32:
        out[0] = JXL_TYPE_FLOAT
        bps[0] = 32
        exp_bps[0] = 8
    elif d == np.float16:
        out[0] = JXL_TYPE_FLOAT16
        bps[0] = 16
        exp_bps[0] = 5
    else:
        raise ValueError(
            f'jxl: unsupported dtype {d!r} '
            '(want uint8, uint16, float16, or float32)'
        )
    return 0


cdef object _basic_info_to_dtype(const JxlBasicInfo* info):
    """Map decoded JxlBasicInfo back to the numpy dtype we'll output."""
    if info.exponent_bits_per_sample > 0:
        if info.bits_per_sample == 32:
            return np.float32
        if info.bits_per_sample == 16:
            return np.float16
        raise ValueError(
            f'jxl: unsupported float bits_per_sample={info.bits_per_sample}'
        )
    if info.bits_per_sample <= 8:
        return np.uint8
    if info.bits_per_sample <= 16:
        return np.uint16
    return np.float32


cdef _shape_from_basic_info(const JxlBasicInfo* info):
    """Return (frame_shape, samples, planar_extra) for one decoded frame.

    The layouts follow imagecodecs.jpegxl_decode:

    * L, LA, RGB, and RGBA are interleaved, (H, W) or (H, W, samples).
    * Gray with extra channels and no alpha is planar, (samples, H, W):
      plane 0 is the gray channel and plane i + 1 is extra channel i.
      ``planar_extra`` is then the number of extra planes, else 0.
    * Gray or RGB that also has non-alpha extra channels returns the color
      channels plus the alpha channel if there is one; libjxl does not
      write the other extra channels into an interleaved buffer, so they
      are not returned (as in imagecodecs).
    """
    cdef:
        size_t color_ch = info.num_color_channels
        size_t extra_ch = info.num_extra_channels
        size_t samples = color_ch + extra_ch
        bint has_alpha = info.alpha_bits > 0
        int h = <int> info.ysize
        int w = <int> info.xsize

    if color_ch not in (1, 3):
        raise NotImplementedError(
            f'jxl: unsupported number of color channels ({color_ch})')
    if samples == 1:
        return (h, w), 1, 0
    if extra_ch == 0:
        return (h, w, int(samples)), samples, 0
    if has_alpha:
        samples = color_ch + 1
        return (h, w, int(samples)), samples, 0
    if color_ch != 1:
        return (h, w, int(color_ch)), color_ch, 0
    return (int(samples), h, w), samples, extra_ch


# Names and libjxl values of the imagecodecs JPEGXL.COLOR_SPACE,
# JPEGXL.PRIMARIES, JPEGXL.TRANSFER_FUNCTION, and JPEGXL.WHITE_POINT enums,
# which the imagecodecs-compatible keywords accept by name or number.
_COLOR_SPACES = {'RGB': 0, 'GRAY': 1, 'XYB': 2, 'UNKNOWN': 3}
_PRIMARIES = {'SRGB': 1, 'CUSTOM': 2, 'BT2100': 9, 'P3': 11}
_TRANSFERS = {
    'BT709': 1, 'UNKNOWN': 2, 'LINEAR': 8, 'SRGB': 13, 'PQ': 16,
    'DCI': 17, 'HLG': 18, 'GAMMA': 65535,
}
_WHITE_POINTS = {'D65': 1, 'CUSTOM': 2, 'E': 10, 'DCI': 11}
_TF_GAMMA = 65535


def _enum_arg(value, dict table, str name):
    """Return the libjxl value of an enum keyword, -1 for None.

    Accepts a member name in any case, or its number (an imagecodecs
    IntEnum member is a number). Anything else raises.
    """
    if value is None:
        return -1
    if isinstance(value, str):
        key = value.upper()
        if key not in table:
            raise ValueError(
                f'jxl: {name}={value!r} not recognized; expected one of '
                f'{", ".join(table)}')
        return table[key]
    if isinstance(value, bool):
        raise TypeError(f'jxl: {name} must be a name or a number, not bool')
    try:
        number = int(value.__index__())
    except AttributeError:
        raise TypeError(
            f'jxl: {name} must be a name or a number; '
            f'got {type(value).__name__}') from None
    if number not in table.values():
        raise ValueError(
            f'jxl: {name}={value!r} not recognized; expected one of '
            f'{", ".join(f"{k}={v}" for k, v in table.items())}')
    return number


def _color_args(primaries, transfer, whitepoint, gamma):
    """Validate the primaries/transfer/whitepoint/gamma keywords.

    Returns (primaries, transfer, white_point, gamma) as libjxl values,
    -1 for each one not given, or None when none is given. ``gamma``
    alone means a GAMMA transfer. Refused, where imagecodecs passes them
    on: a GAMMA transfer without ``gamma``, a ``gamma`` with another
    transfer, a ``gamma`` outside (0, 1], and CUSTOM primaries or white
    point, which need chromaticities these keywords cannot carry.
    """
    cdef int p = _enum_arg(primaries, _PRIMARIES, 'primaries')
    cdef int t = _enum_arg(transfer, _TRANSFERS, 'transfer')
    cdef int wp = _enum_arg(whitepoint, _WHITE_POINTS, 'whitepoint')
    cdef double g = 0.0
    if p == -1 and t == -1 and wp == -1 and gamma is None:
        return None
    if p == _PRIMARIES['CUSTOM'] or wp == _WHITE_POINTS['CUSTOM']:
        raise ValueError(
            'jxl: CUSTOM primaries or white point need chromaticities, '
            'which these keywords cannot carry; pass icc_profile instead')
    if gamma is not None:
        g = float(gamma)
        if t == -1:
            t = _TF_GAMMA
        elif t != _TF_GAMMA:
            raise ValueError(
                f'jxl: gamma={gamma!r} requires transfer GAMMA; '
                f'got transfer={transfer!r}')
        if not (0.0 < g <= 1.0):
            raise ValueError(
                f'jxl: gamma={gamma!r} must be in (0, 1], for example 1/2.2')
    elif t == _TF_GAMMA:
        raise ValueError('jxl: transfer GAMMA requires gamma')
    return p, t, wp, g


def _alias(str name, value, str alias, alias_value, default=None):
    """Merge an imagecodecs keyword spelling into ours; refuse a conflict."""
    if alias_value is None:
        return value
    if value is not None and value != default and value != alias_value:
        raise ValueError(
            f'jxl: {name}={value!r} conflicts with {alias}={alias_value!r}')
    return alias_value


# ---------------------------------------------------------------------------
# Slice-with-subsample-mode helper. Used by the downsampled output path
# (both the nogil fallback and the FlushImage-then-slice progressive
# path). Centralizes the "top-left vs center" positional semantic and
# the edge-pad fallback when a centered slice would otherwise come up
# one row/col short for non-divisible source dimensions.
# ---------------------------------------------------------------------------


cdef object _subsample_slice(cnp.ndarray arr, int n, int mode):
    """Return ``arr`` downsampled by ``n`` with the requested
    positioning. Output shape is always ``ceil(src/n)`` per axis.

    mode = 0 → top-left: ``arr[::n, ::n]`` (back-compat).
    mode = 1 → center:   ``arr[n//2::n, n//2::n]`` plus an edge
                          replicate row/col if the slice came up
                          short (only happens when the source axis
                          isn't divisible by n).
    """
    cdef:
        int off, hp, wp
        Py_ssize_t h_full, w_full, h_want, w_want
    if mode == 0:
        if arr.ndim == 2:
            return arr[::n, ::n].copy()
        return arr[::n, ::n, :].copy()
    off = n // 2
    h_full = arr.shape[0]
    w_full = arr.shape[1]
    h_want = (h_full + n - 1) // n
    w_want = (w_full + n - 1) // n
    if arr.ndim == 2:
        out = arr[off::n, off::n].copy()
    else:
        out = arr[off::n, off::n, :].copy()
    hp = <int> (h_want - out.shape[0])
    wp = <int> (w_want - out.shape[1])
    if hp <= 0 and wp <= 0:
        return out
    if arr.ndim == 2:
        pad_widths = ((0, max(0, hp)), (0, max(0, wp)))
    else:
        pad_widths = ((0, max(0, hp)), (0, max(0, wp)), (0, 0))
    return np.pad(out, pad_widths, mode='edge')


# ---------------------------------------------------------------------------
# Per-frame decode helper — runs the whole event loop in nogil so we don't
# pay GIL ping-pong per JxlDecoderProcessInput call. Matches imagecodecs's
# pattern. On Linux x86_64 this is the difference between 0.44x and ~1x
# vs imagecodecs.
# ---------------------------------------------------------------------------

cdef int _RC_FRAME = 0
cdef int _RC_EOF = 1
cdef int _RC_NEED_INPUT = 2   # streaming: caller refills, then re-enters
cdef int _RC_FRAME_FLUSHED = 3  # progressive path: returned in ``out_ratio``
# negative codes are errors
cdef int _RC_ERR_PROCESS = -1
cdef int _RC_ERR_NEED_INPUT_FATAL = -2  # bytes-in: truncated stream
cdef int _RC_ERR_BUF_SIZE_QUERY = -3
cdef int _RC_ERR_BUF_SIZE_MISMATCH = -4
cdef int _RC_ERR_SET_BUFFER = -5
cdef int _RC_ERR_SET_BIT_DEPTH = -6
cdef int _RC_ERR_DOUBLE_ALLOC = -7
cdef int _RC_ERR_EXTRA_SIZE = -8
cdef int _RC_ERR_SET_EXTRA = -9


cdef int _decode_one_frame_nogil(
    JxlDecoder* dec,
    JxlPixelFormat* pf,
    JxlBitDepth* bd,
    void* buf,
    size_t buf_size,
    uint32_t n_extra,
    bint* buffer_set_io,
    bint streaming,
) noexcept nogil:
    """Drive the decoder until one frame's pixels have been written into
    ``buf`` (size ``buf_size``), or the stream ends, or — in streaming
    mode — the decoder reports JXL_DEC_NEED_MORE_INPUT.

    ``buffer_set_io`` carries the "have we already called SetImageOutBuffer
    for this frame" state across nogil/refill round-trips so we don't
    call it twice.

    Returns:
      _RC_FRAME (0)         — one frame was decoded into ``buf``
      _RC_EOF   (1)         — JXL_DEC_SUCCESS, no more frames
      _RC_NEED_INPUT (2)    — streaming mode, caller must refill
      <0                    — error code (see _RC_ERR_*)

    ``n_extra`` > 0 is the planar layout: ``buf`` holds ``n_extra + 1``
    planes of ``buf_size`` bytes, the color image first and extra
    channel i in plane i + 1.

    Note: this fast-path nogil loop handles ``downsample=1`` only.
    The progressive native-downsample case uses a Python-level loop
    in ``JxlReader.iter_frames`` because the buffer is sized
    dynamically at the FRAME_PROGRESSION event (we don't know the
    downsampled shape until libjxl tells us the current ratio).
    """
    cdef:
        JxlDecoderStatus status
        size_t out_size
        bint buffer_set = buffer_set_io[0]
        bint set_bit_depth = bd.dtype == JXL_BIT_DEPTH_FROM_CODESTREAM
        uint32_t i

    while True:
        status = JxlDecoderProcessInput(dec)

        if status == JXL_DEC_FULL_IMAGE:
            buffer_set_io[0] = buffer_set
            return _RC_FRAME
        if status == JXL_DEC_SUCCESS:
            buffer_set_io[0] = buffer_set
            return _RC_EOF
        if status == JXL_DEC_NEED_MORE_INPUT:
            buffer_set_io[0] = buffer_set
            if streaming:
                return _RC_NEED_INPUT
            return _RC_ERR_NEED_INPUT_FATAL
        if status == JXL_DEC_NEED_IMAGE_OUT_BUFFER:
            if buffer_set:
                return _RC_ERR_DOUBLE_ALLOC
            if JxlDecoderImageOutBufferSize(
                dec, pf, &out_size
            ) != JXL_DEC_SUCCESS:
                return _RC_ERR_BUF_SIZE_QUERY
            if out_size != buf_size:
                return _RC_ERR_BUF_SIZE_MISMATCH
            if JxlDecoderSetImageOutBuffer(
                dec, pf, buf, buf_size
            ) != JXL_DEC_SUCCESS:
                return _RC_ERR_SET_BUFFER
            if set_bit_depth:
                if JxlDecoderSetImageOutBitDepth(
                    dec, bd
                ) != JXL_DEC_SUCCESS:
                    return _RC_ERR_SET_BIT_DEPTH
            for i in range(n_extra):
                if JxlDecoderExtraChannelBufferSize(
                    dec, pf, &out_size, i
                ) != JXL_DEC_SUCCESS or out_size != buf_size:
                    return _RC_ERR_EXTRA_SIZE
                if JxlDecoderSetExtraChannelBuffer(
                    dec, pf,
                    <void*> ((<uint8_t*> buf) + <size_t> (i + 1) * buf_size),
                    buf_size, i
                ) != JXL_DEC_SUCCESS:
                    return _RC_ERR_SET_EXTRA
            buffer_set = True
            continue
        if status == JXL_DEC_ERROR:
            return _RC_ERR_PROCESS
        # JXL_DEC_BASIC_INFO / FRAME / COLOR_ENCODING — informational, ignore.


cdef int _decode_one_frame_progressive_nogil(
    JxlDecoder* dec,
    JxlPixelFormat* pf,
    JxlBitDepth* bd,
    void* buf,
    size_t buf_size,
    size_t target_ratio,
    size_t* out_ratio,
    bint* buffer_set_io,
    bint streaming,
) noexcept nogil:
    """Nogil progressive-decode helper for ``downsample=8``.

    Drives the decoder until either:

    * ``FRAME_PROGRESSION`` fires with a ratio at or below ``target_ratio``
      — we ``FlushImage`` (libjxl writes the downsampled image into the
      top-left of ``buf``), call ``SkipCurrentFrame`` to skip the rest
      of the full-resolution passes, and return ``_RC_FRAME`` with
      ``out_ratio[0]`` set to the actual ratio. Caller slices
      ``buf[:H/ratio, :W/ratio]``.
    * ``FULL_IMAGE`` fires before any progressive event (modular /
      single-pass stream) — return ``_RC_FRAME`` with ``out_ratio[0]=0``.
      Caller slices ``buf[::N, ::N]``.
    * The stream ends — return ``_RC_EOF``.

    Same buffer-management contract as ``_decode_one_frame_nogil``.
    """
    cdef:
        JxlDecoderStatus status
        size_t out_size
        size_t ratio
        bint buffer_set = buffer_set_io[0]
        bint set_bit_depth = bd.dtype == JXL_BIT_DEPTH_FROM_CODESTREAM

    while True:
        status = JxlDecoderProcessInput(dec)

        if status == JXL_DEC_FRAME_PROGRESSION:
            ratio = JxlDecoderGetIntendedDownsamplingRatio(dec)
            if ratio > 0 and ratio <= target_ratio:
                if JxlDecoderFlushImage(dec) == JXL_DEC_SUCCESS:
                    out_ratio[0] = ratio
                    JxlDecoderSkipCurrentFrame(dec)
                    buffer_set_io[0] = buffer_set
                    return _RC_FRAME
            continue
        if status == JXL_DEC_FULL_IMAGE:
            out_ratio[0] = 0  # signals "slice fallback"
            buffer_set_io[0] = buffer_set
            return _RC_FRAME
        if status == JXL_DEC_SUCCESS:
            buffer_set_io[0] = buffer_set
            return _RC_EOF
        if status == JXL_DEC_NEED_MORE_INPUT:
            buffer_set_io[0] = buffer_set
            if streaming:
                return _RC_NEED_INPUT
            return _RC_ERR_NEED_INPUT_FATAL
        if status == JXL_DEC_NEED_IMAGE_OUT_BUFFER:
            if buffer_set:
                return _RC_ERR_DOUBLE_ALLOC
            if JxlDecoderImageOutBufferSize(
                dec, pf, &out_size
            ) != JXL_DEC_SUCCESS:
                return _RC_ERR_BUF_SIZE_QUERY
            if out_size != buf_size:
                return _RC_ERR_BUF_SIZE_MISMATCH
            if JxlDecoderSetImageOutBuffer(
                dec, pf, buf, buf_size
            ) != JXL_DEC_SUCCESS:
                return _RC_ERR_SET_BUFFER
            if set_bit_depth:
                if JxlDecoderSetImageOutBitDepth(
                    dec, bd
                ) != JXL_DEC_SUCCESS:
                    return _RC_ERR_SET_BIT_DEPTH
            buffer_set = True
            continue
        if status == JXL_DEC_ERROR:
            return _RC_ERR_PROCESS
        # Other events — ignore.


# ---------------------------------------------------------------------------
# Per-frame encode helper — runs AddImageFrame + (optional) CloseInput +
# the full ProcessOutput drain in ONE nogil block. imagecodecs's pattern.
# Required to avoid GIL ping-pong during encode of big images, which
# otherwise costs 15-30% wall time on Linux x86_64 even when output bytes
# are byte-identical to imagecodecs's.
# ---------------------------------------------------------------------------


cdef int _ENC_OK = 0
cdef int _ENC_ERR_ADD_FRAME = -1
cdef int _ENC_ERR_PROCESS = -2
cdef int _ENC_ERR_REALLOC = -3
cdef int _ENC_ERR_EXTRA = -4


cdef int _add_frame_and_drain_nogil(
    JxlEncoder* enc,
    JxlEncoderFrameSettings* fs,
    JxlPixelFormat* pf,
    const void* pixels,
    size_t pixels_size,
    uint32_t n_extra,
    bint close_input,
    uint8_t** outbuf_io,
    size_t* outbuf_capacity_io,
    size_t* outbuf_used_io,
    JxlEncoderStatus* last_status_out,
) noexcept nogil:
    """One nogil block: add the frame, optionally close input, drain output.

    ``n_extra`` > 0 is the planar layout: ``pixels`` holds ``n_extra + 1``
    planes of ``pixels_size`` bytes, the first is the color image and plane
    i + 1 is extra channel i, which libjxl takes after the frame is added
    and before input is closed.

    The drain grows ``outbuf`` (doubling, capped at +32 MiB per growth) on
    JXL_ENC_NEED_MORE_OUTPUT. ``outbuf_io`` is updated in place if a realloc
    happened. ``last_status_out`` returns the final libjxl status for
    diagnostics on error.

    Returns _ENC_OK on success or one of the negative _ENC_ERR_* codes.
    """
    cdef:
        JxlEncoderStatus status
        uint8_t* next_out
        size_t avail_out
        uint8_t* outbuf = outbuf_io[0]
        size_t cap = outbuf_capacity_io[0]
        size_t used = outbuf_used_io[0]
        size_t new_capacity
        uint8_t* new_buf
        uint32_t i

    status = JxlEncoderAddImageFrame(fs, pf, pixels, pixels_size)
    if status != JXL_ENC_SUCCESS:
        last_status_out[0] = status
        return _ENC_ERR_ADD_FRAME

    for i in range(n_extra):
        status = JxlEncoderSetExtraChannelBuffer(
            fs, pf,
            <const void*> ((<const uint8_t*> pixels)
                           + <size_t> (i + 1) * pixels_size),
            pixels_size, i)
        if status != JXL_ENC_SUCCESS:
            last_status_out[0] = status
            return _ENC_ERR_EXTRA

    if close_input:
        JxlEncoderCloseInput(enc)

    # Drain
    while True:
        next_out = outbuf + used
        avail_out = cap - used
        status = JxlEncoderProcessOutput(enc, &next_out, &avail_out)
        used = cap - avail_out
        if status == JXL_ENC_SUCCESS:
            outbuf_io[0] = outbuf
            outbuf_capacity_io[0] = cap
            outbuf_used_io[0] = used
            last_status_out[0] = status
            return _ENC_OK
        if status == JXL_ENC_NEED_MORE_OUTPUT:
            new_capacity = cap * 2
            if new_capacity > cap + 33554432:  # +32 MiB cap per growth
                new_capacity = cap + 33554432
            new_buf = <uint8_t*> realloc(<void*> outbuf, new_capacity)
            if new_buf == NULL:
                last_status_out[0] = status
                return _ENC_ERR_REALLOC
            outbuf = new_buf
            cap = new_capacity
            continue
        # JXL_ENC_ERROR or other
        outbuf_io[0] = outbuf
        outbuf_capacity_io[0] = cap
        outbuf_used_io[0] = used
        last_status_out[0] = status
        return _ENC_ERR_PROCESS


# ---------------------------------------------------------------------------
# JxlReader
# ---------------------------------------------------------------------------

DEF _STREAM_CHUNK_BYTES = 4194304   # 4 MiB
DEF _STREAM_PREFETCH = 4             # 16 MiB ahead in queue
DEF _STREAM_THRESHOLD = 4194304      # files <= this size: skip bg thread
                                     # and slurp in __init__ (the bg-thread
                                     # spawn cost would dominate)


cdef class JxlReader:
    """Streaming JPEG XL decoder.

    Header (shape, dtype, color) is parsed eagerly in __init__ so it's
    available without decoding any pixels. Frames are decoded one at a
    time when iter_frames() / read() / __iter__ is consumed.

    For path / file-like inputs larger than ~4 MiB, a background thread
    reads the file in 4 MiB chunks while the main thread feeds bytes to
    libjxl via ``JxlDecoderSetInput`` / ``JxlDecoderReleaseInput``. The
    bg-thread file.read() runs concurrently with libjxl's decode workers
    (the read syscall releases the GIL; libjxl ProcessInput runs in
    nogil) — so on slow storage you get real wall-clock overlap of I/O
    with decode work, bounded by ``max(read_time, decode_time)`` per
    chunk instead of ``read_time + decode_time``.

    Smaller files are slurped directly (the bg thread overhead would
    dominate the actual I/O cost for files that fit in one chunk).

    Bytes / memoryview inputs use the buffer directly — there's no I/O
    to overlap with.
    """

    cdef:
        JxlDecoder* _decoder
        void* _runner
        size_t _num_threads
        # bytes-in mode: keep a ref so the buffer stays alive
        object _data_ref
        const uint8_t* _src_data
        size_t _src_size
        # path-input mode: keep file open so buffers stay valid
        object _file_handle
        bint _own_file_handle
        # streaming mode: bg-thread chunk reader + rolling input buffer
        object _chunk_reader
        bint _streaming
        uint8_t* _input_buf
        size_t _input_buf_capacity
        size_t _input_buf_used
        bint _input_eof
        bint _input_closed
        # decoded state
        JxlBasicInfo _basic_info
        JxlColorEncoding _color_encoding
        JxlPixelFormat _pixel_format
        JxlBitDepth _bit_depth
        bint _have_basic_info
        bint _have_color
        bint _parse_color
        bint _icc_fetched
        bint _coalesce
        bint _keep_orientation
        bint _closed
        bint _frames_started
        bint _exhausted
        bytes _icc_profile
        object _frame_dtype
        object _frame_shape
        size_t _samples
        size_t _frame_nbytes
        # Planar layout (gray + non-alpha extra channels): number of extra
        # planes after the gray one, and the bytes in one plane.
        uint32_t _planar_extra
        size_t _plane_nbytes
        # Requested output color encoding (imagecodecs-compatible
        # primaries / transfer / whitepoint / gamma); -1 = keep the image's.
        bint _set_color
        int _want_primaries
        int _want_transfer
        int _want_white_point
        double _want_gamma
        # Native progressive downsample. 1 = full resolution (default
        # path: no progressive events, fastest at full res). 2 / 4 / 8 =
        # use libjxl's progressive decode: subscribe to
        # JXL_DEC_FRAME_PROGRESSION, set ProgressiveDetail to
        # kLastPasses, and FlushImage as soon as
        # JxlDecoderGetIntendedDownsamplingRatio reports a ratio at or
        # finer than the target. The output buffer libjxl writes into
        # is at full resolution; the caller slices [::N, ::N] to obtain
        # the downsampled array. Speed win comes from libjxl decoding
        # fewer passes — at downsample=8 the decoder stops at the DC
        # stage which is ~5-10x cheaper than a full decode.
        size_t _downsample
        # Subsample positioning. Output pixel (i, j) at downsample N
        # represents either:
        #   0 = top-left:  source pixel (i*N, j*N)
        #   1 = center:    source content centered at
        #                  (i*N + (N-1)/2, j*N + (N-1)/2)
        # Default is top-left for back-compat with imagecodecs callers.
        # Center is preferred for visual thumbnails so the downsampled
        # raster registers correctly when overlaid on the full image
        # (no half-block spatial shift when the high-res replaces the
        # thumb).
        int _subsample_mode  # 0 = top-left, 1 = center

    def __cinit__(self):
        self._decoder = NULL
        self._runner = NULL
        self._num_threads = 0
        self._data_ref = None
        self._src_data = NULL
        self._src_size = 0
        self._file_handle = None
        self._own_file_handle = False
        self._chunk_reader = None
        self._streaming = False
        self._input_buf = NULL
        self._input_buf_capacity = 0
        self._input_buf_used = 0
        self._input_eof = False
        self._input_closed = False
        self._have_basic_info = False
        self._have_color = False
        self._parse_color = False
        self._icc_fetched = False
        self._coalesce = True
        self._keep_orientation = False
        self._downsample = 1
        self._subsample_mode = 0  # top-left default
        self._closed = False
        self._frames_started = False
        self._exhausted = False
        self._icc_profile = None
        self._frame_dtype = None
        self._frame_shape = None
        self._samples = 0
        self._frame_nbytes = 0
        self._planar_extra = 0
        self._plane_nbytes = 0
        self._set_color = False
        self._want_primaries = -1
        self._want_transfer = -1
        self._want_white_point = -1
        self._want_gamma = 0.0
        memset(<void*> &self._basic_info, 0, sizeof(JxlBasicInfo))
        memset(<void*> &self._color_encoding, 0, sizeof(JxlColorEncoding))
        memset(<void*> &self._pixel_format, 0, sizeof(JxlPixelFormat))
        memset(<void*> &self._bit_depth, 0, sizeof(JxlBitDepth))

    def __init__(self, data, *, numthreads=None, keep_orientation=False,
                 coalesce=True, parse_color=True, streaming=False,
                 skip_frames=0, downsample=1, subsample='top-left',
                 primaries=None, transfer=None, white_point=None,
                 gamma=None):
        # primaries / transfer / white_point / gamma request an output
        # color encoding, as imagecodecs.jpegxl_decode's keywords of the
        # same names do (white_point is its ``whitepoint``). Fields not
        # given keep the image's. Only an XYB-coded (lossy) image can be
        # converted; asking a different encoding of any other image raises
        # ValueError. A grayscale image has no primaries, so ``primaries``
        # does not apply to one.
        # parse_color=True (default) subscribes to JXL_DEC_COLOR_ENCODING and
        # populates self.color from the encoded color tags. parse_color=False
        # skips that subscription and goes straight from BASIC_INFO to FULL_IMAGE,
        # which on Linux can be ~2x faster on the decode path because libjxl
        # doesn't have to construct the encoded color profile representation.
        # The decode() / read() helpers default to parse_color=False to match
        # imagecodecs's deliberate choice (their _jpegxl.pyx has the same
        # subscription commented out for the same reason). The ICC profile is
        # fetched lazily on first .icc_profile access regardless.
        cdef:
            const uint8_t[::1] view
            JxlSignature sig
            JxlDecoderStatus status
            int events
            size_t nthreads

        # Dispatch on input type:
        #   path/file-like + streaming=True + size > threshold → bg-thread
        #     streaming. Off by default because on typical NAS+APFS setups
        #     the kernel's prefetch during a single big read() outperforms
        #     our chunked-read pipeline (a 121 MB cold-NAS slurp is ~53 ms,
        #     while bg-thread chunked reads of the same file take ~130 ms —
        #     each smaller read can't be pipelined as aggressively as one
        #     big read by the SMB driver). Useful for very-slow storage or
        #     files larger than RAM where slurp would OOM. Set streaming=True
        #     to opt in.
        #   anything else → slurp into bytes, SetInput once. The kernel
        #     handles read-ahead during slurp.
        cdef bint can_stream = False
        cdef object src_for_stream = None
        cdef size_t threshold = _STREAM_THRESHOLD

        if streaming and isinstance(data, (str, os.PathLike)):
            try:
                fsize = os.path.getsize(data)
            except OSError:
                fsize = -1
            if fsize > threshold:
                src_for_stream = data
                can_stream = True
            else:
                with open(data, 'rb') as f:
                    data = f.read()
        elif streaming and (hasattr(data, 'read')
                            and not isinstance(data, (bytes, bytearray, memoryview))):
            fsize = -1
            try:
                fd_no = data.fileno()
                fsize = os.fstat(fd_no).st_size
            except (AttributeError, OSError):
                try:
                    cur = data.tell()
                    data.seek(0, 2)
                    fsize = data.tell()
                    data.seek(cur)
                except (AttributeError, OSError):
                    pass
            if fsize > threshold:
                src_for_stream = data
                can_stream = True
            else:
                data = data.read()
        elif isinstance(data, (str, os.PathLike)):
            with open(data, 'rb') as f:
                data = f.read()
        elif (hasattr(data, 'read')
              and not isinstance(data, (bytes, bytearray, memoryview))):
            data = data.read()

        if can_stream:
            self._init_streaming(src_for_stream)
        else:
            view = data
            self._data_ref = data
            self._src_data = &view[0] if view.shape[0] > 0 else NULL
            self._src_size = <size_t> view.shape[0]

        if self._src_size == 0:
            raise ValueError('jxl: empty input')
        sig = JxlSignatureCheck(
            self._src_data, min(self._src_size, <size_t> 16))
        if sig != JXL_SIG_CODESTREAM and sig != JXL_SIG_CONTAINER:
            raise ValueError('jxl: not a JPEG XL stream')

        if numthreads is None:
            nthreads = JxlThreadParallelRunnerDefaultNumWorkerThreads()
        elif numthreads <= 0:
            nthreads = JxlThreadParallelRunnerDefaultNumWorkerThreads()
        else:
            nthreads = <size_t> numthreads
        self._num_threads = nthreads
        self._coalesce = bool(coalesce)
        self._keep_orientation = bool(keep_orientation)

        # Validate downsample. libjxl 0.11 supports {1, 2, 4, 8}.
        ds = int(downsample)
        if ds not in (1, 2, 4, 8):
            raise ValueError(
                f"jxl: downsample must be 1, 2, 4, or 8 (got {ds}). "
                "libjxl's native progressive decoder only supports these "
                "ratios via JxlDecoderGetIntendedDownsamplingRatio."
            )
        self._downsample = <size_t> ds

        # Validate subsample. Lowered to an int so the hot slice path
        # avoids a Python attribute lookup per frame.
        if subsample == 'top-left':
            self._subsample_mode = 0
        elif subsample == 'center':
            self._subsample_mode = 1
        else:
            raise ValueError(
                f"jxl: subsample must be 'top-left' or 'center' "
                f"(got {subsample!r})."
            )

        self._decoder = JxlDecoderCreate(NULL)
        if self._decoder == NULL:
            raise JxlError('JxlDecoderCreate returned NULL')

        if nthreads > 1:
            self._runner = JxlThreadParallelRunnerCreate(NULL, nthreads)
            if self._runner == NULL:
                raise JxlError('JxlThreadParallelRunnerCreate returned NULL')
            status = JxlDecoderSetParallelRunner(
                self._decoder, JxlThreadParallelRunner, self._runner)
            if status != JXL_DEC_SUCCESS:
                _raise_dec('JxlDecoderSetParallelRunner', status)

        if self._keep_orientation:
            status = JxlDecoderSetKeepOrientation(self._decoder, JXL_TRUE)
            if status != JXL_DEC_SUCCESS:
                _raise_dec('JxlDecoderSetKeepOrientation', status)

        # Default coalescing is JXL_TRUE; only set explicitly when we want
        # to disable it. (imagecodecs never calls SetCoalescing — match.)
        if not self._coalesce:
            status = JxlDecoderSetCoalescing(self._decoder, JXL_FALSE)
            if status != JXL_DEC_SUCCESS:
                _raise_dec('JxlDecoderSetCoalescing', status)

        want = _color_args(primaries, transfer, white_point, gamma)
        if want is not None:
            self._set_color = True
            (self._want_primaries, self._want_transfer,
             self._want_white_point, self._want_gamma) = want

        # A requested color encoding is applied at COLOR_ENCODING, so that
        # event is needed, and .color then reports the output encoding.
        cdef bint do_parse_color = bool(parse_color) or self._set_color
        self._parse_color = do_parse_color
        # Match imagecodecs: only subscribe to BASIC_INFO + FULL_IMAGE on the
        # fast path. Each subscribed event is a thread-pool sync point inside
        # libjxl; on Linux x86_64 with big images this is the difference
        # between ~0.5x and parity. When parse_color is requested we add
        # COLOR_ENCODING (and pay the small extra cost). FRAME is never
        # subscribed because we don't need per-frame headers — we already
        # know the canvas shape from BASIC_INFO when coalescing is on.
        if do_parse_color:
            events = JXL_DEC_BASIC_INFO | JXL_DEC_COLOR_ENCODING | \
                JXL_DEC_FULL_IMAGE
        else:
            events = JXL_DEC_BASIC_INFO | JXL_DEC_FULL_IMAGE
        # Subscribe to FRAME_PROGRESSION only when the native path can
        # actually help. libjxl 0.11 only emits one progressive state
        # — the DC-only pass at ratio=8 — so for ds=2/ds=4 the
        # subscription has no upside and measurably slows the decode
        # (libjxl reshapes its pipeline to support flushing). Those
        # ratios fall back to a full decode + ``[::N, ::N]`` slice in
        # ``_iter_frames_progressive``; output shape still matches.
        if self._downsample == 8:
            events |= JXL_DEC_FRAME_PROGRESSION
        status = JxlDecoderSubscribeEvents(self._decoder, events)
        if status != JXL_DEC_SUCCESS:
            _raise_dec('JxlDecoderSubscribeEvents', status)

        # kLastPasses → one event per resolution target. We only need
        # this when subscribed; otherwise it's wasted state in libjxl.
        if self._downsample == 8:
            status = JxlDecoderSetProgressiveDetail(
                self._decoder, kLastPasses
            )
            if status != JXL_DEC_SUCCESS:
                _raise_dec('JxlDecoderSetProgressiveDetail', status)

        # Initial SetInput. Whether the bytes came from slurp, streaming
        # buffer, or a bytes-in caller, libjxl just sees one big buffer.
        status = JxlDecoderSetInput(
            self._decoder, self._src_data, self._src_size)
        if status != JXL_DEC_SUCCESS:
            _raise_dec('JxlDecoderSetInput', status)
        # Deliberately NOT calling CloseInput — imagecodecs also skips it.
        # NEED_MORE_INPUT in this path means truncated and we treat it as
        # an error.

        # If the caller wants to start at a non-zero frame (parallel
        # multi-frame decode pattern), tell libjxl to fast-skip past the
        # earlier frames. SkipFrames is bitstream-parse-only — it doesn't
        # do pixel decode for the skipped frames, so per-worker overhead
        # is small.
        if skip_frames > 0:
            JxlDecoderSkipFrames(self._decoder, <size_t> int(skip_frames))

        # drive until we've seen both BASIC_INFO and COLOR_ENCODING
        self._parse_header()
        if self._planar_extra and self._downsample != 1:
            raise NotImplementedError(
                'jxl: downsample is not supported for the planar '
                '(samples, height, width) layout of gray images with '
                'extra channels')

    cdef _init_streaming(self, src):
        """Set up the bg-thread chunk reader and the rolling input buffer
        for path/file-like inputs that are large enough to benefit from
        I/O+decode overlap.

        We allocate the input buffer at 2x chunk_size: at any time it
        holds the unprocessed tail (small) plus one fresh chunk. When
        ProcessInput returns NEED_MORE_INPUT, _refill_input memmoves the
        tail to the front, blocks on chunk_reader.get(), and SetInputs
        the combined buffer.
        """
        from opencodecs.core.io import BackgroundChunkReader
        cdef bytes first_chunk
        cdef ssize_t n
        cdef JxlSignature sig

        self._chunk_reader = BackgroundChunkReader(
            src,
            chunk_size=_STREAM_CHUNK_BYTES,
            prefetch=_STREAM_PREFETCH,
        )
        self._streaming = True
        # 2x chunk so we always have headroom for tail + one full chunk.
        self._input_buf_capacity = 2 * <size_t> _STREAM_CHUNK_BYTES
        self._input_buf = <uint8_t*> malloc(self._input_buf_capacity)
        if self._input_buf == NULL:
            raise MemoryError('jxl: failed to allocate streaming input buffer')

        first_chunk = self._chunk_reader.get()
        if first_chunk is None or len(first_chunk) == 0:
            raise ValueError('jxl: empty input')
        n = len(first_chunk)
        memcpy(self._input_buf,
               <const uint8_t*> PyBytes_AsString(first_chunk),
               <size_t> n)
        self._input_buf_used = <size_t> n
        # Signature check on the first bytes
        sig = JxlSignatureCheck(
            self._input_buf, min(self._input_buf_used, <size_t> 16))
        if sig != JXL_SIG_CODESTREAM and sig != JXL_SIG_CONTAINER:
            raise ValueError('jxl: not a JPEG XL stream')
        # Streaming mode advertises src_data/size as a sentinel for the
        # downstream code; the actual buffer is _input_buf.
        self._src_data = self._input_buf
        self._src_size = self._input_buf_used

    cdef _refill_input(self):
        """Called when ProcessInput returns NEED_MORE_INPUT.

        Move the unprocessed tail to the front of the input buffer, pull
        the next chunk from the bg reader (which has been filling the
        queue while libjxl was decoding), and SetInput on the combined
        bytes. CloseInput once the file is fully drained.
        """
        cdef:
            size_t unprocessed
            size_t tail_offset
            JxlDecoderStatus status
            ssize_t chunk_len
            bytes chunk

        unprocessed = JxlDecoderReleaseInput(self._decoder)
        tail_offset = self._input_buf_used - unprocessed
        if unprocessed > 0 and tail_offset > 0:
            memmove(<void*> self._input_buf,
                    <const void*> (self._input_buf + tail_offset),
                    unprocessed)
        self._input_buf_used = unprocessed

        if self._input_eof:
            if unprocessed == 0:
                raise JxlError(
                    'jxl: NEED_MORE_INPUT after EOF (truncated stream?)')
            # libjxl may want one more SetInput pass on the leftover.
        else:
            chunk = self._chunk_reader.get()
            if chunk is None:
                self._input_eof = True
            else:
                chunk_len = len(chunk)
                if (self._input_buf_used + <size_t> chunk_len
                        > self._input_buf_capacity):
                    # Should not happen with prefetch chunks bounded by
                    # _STREAM_CHUNK_BYTES; if it does, grow the buffer.
                    self._grow_input_buf(self._input_buf_used
                                         + <size_t> chunk_len)
                memcpy(self._input_buf + self._input_buf_used,
                       <const uint8_t*> PyBytes_AsString(chunk),
                       <size_t> chunk_len)
                self._input_buf_used += <size_t> chunk_len

        if self._input_buf_used == 0:
            raise JxlError('jxl: empty refill (truncated?)')

        status = JxlDecoderSetInput(
            self._decoder, self._input_buf, self._input_buf_used)
        if status != JXL_DEC_SUCCESS:
            _raise_dec('JxlDecoderSetInput', status)
        if self._input_eof and not self._input_closed:
            JxlDecoderCloseInput(self._decoder)
            self._input_closed = True

    cdef _grow_input_buf(self, size_t needed):
        cdef:
            size_t new_cap = self._input_buf_capacity
            uint8_t* new_buf
        while new_cap < needed:
            new_cap *= 2
        new_buf = <uint8_t*> realloc(<void*> self._input_buf, new_cap)
        if new_buf == NULL:
            raise MemoryError('jxl: failed to grow streaming input buffer')
        self._input_buf = new_buf
        self._input_buf_capacity = new_cap

    cdef _parse_header(self):
        cdef:
            JxlDecoderStatus status
            size_t icc_size = 0
            cnp.ndarray icc_arr

        # If we didn't subscribe to COLOR_ENCODING, stop after BASIC_INFO.
        # Pretend "have_color" is satisfied so the loop terminates.
        if not self._parse_color:
            self._have_color = True

        while not (self._have_basic_info and self._have_color):
            with nogil:
                status = JxlDecoderProcessInput(self._decoder)

            if status == JXL_DEC_ERROR:
                _raise_dec('JxlDecoderProcessInput', status)
            if status == JXL_DEC_NEED_MORE_INPUT:
                if self._streaming:
                    self._refill_input()
                    continue
                raise JxlError(
                    'JxlDecoderProcessInput needs more input than was '
                    'provided (truncated stream?)')
            if status == JXL_DEC_BASIC_INFO:
                if JxlDecoderGetBasicInfo(
                    self._decoder, &self._basic_info
                ) != JXL_DEC_SUCCESS:
                    raise JxlError('JxlDecoderGetBasicInfo failed')
                self._have_basic_info = True
                self._frame_shape, samples, planar_extra = (
                    _shape_from_basic_info(&self._basic_info))
                self._samples = <size_t> samples
                self._planar_extra = <uint32_t> planar_extra
                self._frame_dtype = _basic_info_to_dtype(&self._basic_info)
                self._configure_pixel_format()
            elif status == JXL_DEC_COLOR_ENCODING:
                # Cheap: read encoded profile (primaries, transfer, etc.).
                # We deliberately DO NOT call GetColorAsICCProfile here —
                # that forces libjxl to construct the ICC bytes, which is
                # expensive (especially on Linux x86_64). Lazy ICC fetch via
                # the .icc_profile property handles that on demand.
                status = JxlDecoderGetColorAsEncodedProfile(
                    self._decoder,
                    JXL_COLOR_PROFILE_TARGET_DATA,
                    &self._color_encoding,
                )
                if self._set_color:
                    self._apply_preferred_color(status)
                self._have_color = True
            elif status == JXL_DEC_FRAME:
                # We hit a frame event before BASIC_INFO+COLOR were processed.
                # Some streams don't emit COLOR_ENCODING; treat that as OK.
                self._have_color = True
                # Stop here; iter_frames will pick up.
                # We can't "rewind" the FRAME event. Instead, mark we already
                # entered frames; the outer iter_frames loop will respect this.
                self._frames_started = True
                break
            elif status == JXL_DEC_SUCCESS:
                # Stream had no pixel data (header-only?); leave _exhausted.
                self._exhausted = True
                break

    cdef _apply_preferred_color(self, JxlDecoderStatus encoded_status):
        """Ask libjxl for the requested output color encoding.

        Same rule as imagecodecs.jpegxl_decode: compare each requested
        field with the image's encoded profile, and only when one differs
        call JxlDecoderSetPreferredColorProfile, which libjxl honors for
        XYB-coded images only. Primaries are not compared for gray.
        """
        cdef:
            JxlColorEncoding* enc = &self._color_encoding
            bint changed = False
            JxlDecoderStatus status
        if encoded_status != JXL_DEC_SUCCESS:
            raise ValueError(
                'jxl: color encoding of image cannot be changed '
                '(it is described by an ICC profile only)')
        if (self._want_white_point != -1
                and self._want_white_point != <int> enc.white_point):
            enc.white_point = <JxlWhitePoint> self._want_white_point
            changed = True
        if (self._want_primaries != -1
                and self._want_primaries != <int> enc.primaries
                and enc.color_space != JXL_COLOR_SPACE_GRAY):
            enc.primaries = <JxlPrimaries> self._want_primaries
            changed = True
        if self._want_transfer != -1 and (
                self._want_transfer != <int> enc.transfer_function
                or (self._want_transfer == _TF_GAMMA
                    and abs(self._want_gamma - enc.gamma) > 1e-6)):
            enc.transfer_function = (
                <JxlTransferFunction> self._want_transfer)
            enc.gamma = self._want_gamma
            changed = True
        if not changed:
            return
        if self._basic_info.uses_original_profile:
            raise ValueError(
                'jxl: color encoding of non-XYB image cannot be changed')
        status = JxlDecoderSetPreferredColorProfile(self._decoder, enc)
        if status != JXL_DEC_SUCCESS:
            _raise_dec('JxlDecoderSetPreferredColorProfile', status)
        # Report the encoding the pixels are returned in.
        JxlDecoderGetColorAsEncodedProfile(
            self._decoder, JXL_COLOR_PROFILE_TARGET_DATA, enc)

    cdef _configure_pixel_format(self):
        cdef JxlBasicInfo* info = &self._basic_info

        self._pixel_format.num_channels = (
            1 if self._planar_extra else <uint32_t> self._samples)
        self._pixel_format.endianness = JXL_NATIVE_ENDIAN
        self._pixel_format.align = 0

        if info.exponent_bits_per_sample > 0:
            if info.bits_per_sample == 32:
                self._pixel_format.data_type = JXL_TYPE_FLOAT
            elif info.bits_per_sample == 16:
                self._pixel_format.data_type = JXL_TYPE_FLOAT16
            else:
                raise ValueError(
                    f'jxl: unsupported float bps={info.bits_per_sample}')
            self._bit_depth.dtype = JXL_BIT_DEPTH_FROM_PIXEL_FORMAT
            self._bit_depth.bits_per_sample = info.bits_per_sample
            self._bit_depth.exponent_bits_per_sample = (
                info.exponent_bits_per_sample)
        elif info.bits_per_sample <= 8:
            self._pixel_format.data_type = JXL_TYPE_UINT8
            self._bit_depth.dtype = JXL_BIT_DEPTH_FROM_CODESTREAM
            self._bit_depth.bits_per_sample = info.bits_per_sample
            self._bit_depth.exponent_bits_per_sample = 0
        elif info.bits_per_sample <= 16:
            self._pixel_format.data_type = JXL_TYPE_UINT16
            self._bit_depth.dtype = JXL_BIT_DEPTH_FROM_CODESTREAM
            self._bit_depth.bits_per_sample = info.bits_per_sample
            self._bit_depth.exponent_bits_per_sample = 0
        else:
            self._pixel_format.data_type = JXL_TYPE_FLOAT
            self._bit_depth.dtype = JXL_BIT_DEPTH_FROM_PIXEL_FORMAT
            self._bit_depth.bits_per_sample = 32
            self._bit_depth.exponent_bits_per_sample = 8

        cdef size_t itemsize
        if self._pixel_format.data_type == JXL_TYPE_FLOAT:
            itemsize = 4
        elif self._pixel_format.data_type == JXL_TYPE_FLOAT16:
            itemsize = 2
        elif self._pixel_format.data_type == JXL_TYPE_UINT16:
            itemsize = 2
        else:
            itemsize = 1
        self._plane_nbytes = (
            <size_t> self._basic_info.xsize
            * <size_t> self._basic_info.ysize
            * itemsize
        )
        self._frame_nbytes = self._plane_nbytes * <size_t> self._samples

    # ------------------------------------------------------------------ props

    @property
    def xsize(self) -> int:
        return int(self._basic_info.xsize)

    @property
    def ysize(self) -> int:
        return int(self._basic_info.ysize)

    @property
    def samples(self) -> int:
        return int(self._samples)

    @property
    def frame_shape(self):
        return self._frame_shape

    @property
    def dtype(self):
        return self._frame_dtype

    @property
    def is_animation(self) -> bool:
        return bool(self._basic_info.have_animation)

    @property
    def n_frames(self):
        """Best-effort frame count (None if unknown until decoded)."""
        # libjxl does not expose a frame count directly without scanning.
        return None

    @property
    def color(self):
        """Decoded JxlColorEncoding as a dict.

        None if the reader was opened with ``parse_color=False`` (the default
        for the decode/read fast path). Open with ``parse_color=True`` (or
        use ``opencodecs.jxl.open(...)``) to populate this.
        """
        if not self._parse_color:
            return None
        return {
            'color_space': int(self._color_encoding.color_space),
            'white_point': int(self._color_encoding.white_point),
            'primaries': int(self._color_encoding.primaries),
            'transfer_function': int(self._color_encoding.transfer_function),
            'rendering_intent': int(self._color_encoding.rendering_intent),
        }

    @property
    def icc_profile(self) -> bytes | None:
        """ICC profile bytes (lazy).

        Fetched on first access via JxlDecoderGetColorAsICCProfile so we don't
        pay the cost on every decode. Returns None if the reader was opened
        with parse_color=False or is already closed, or if the stream has no
        retrievable ICC profile.
        """
        if self._icc_fetched:
            return self._icc_profile
        if not self._parse_color or self._closed or self._decoder == NULL:
            return None
        self._fetch_icc_profile()
        return self._icc_profile

    cdef _fetch_icc_profile(self):
        cdef:
            size_t icc_size = 0
            cnp.ndarray icc_arr
        self._icc_fetched = True
        if JxlDecoderGetICCProfileSize(
            self._decoder,
            JXL_COLOR_PROFILE_TARGET_DATA,
            &icc_size,
        ) != JXL_DEC_SUCCESS or icc_size == 0:
            return
        icc_arr = np.empty(icc_size, dtype=np.uint8)
        if JxlDecoderGetColorAsICCProfile(
            self._decoder,
            JXL_COLOR_PROFILE_TARGET_DATA,
            <uint8_t*> cnp.PyArray_DATA(icc_arr),
            icc_size,
        ) == JXL_DEC_SUCCESS:
            self._icc_profile = bytes(icc_arr)

    @property
    def basic_info(self) -> dict:
        cdef JxlBasicInfo* info = &self._basic_info
        return {
            'xsize': int(info.xsize),
            'ysize': int(info.ysize),
            'bits_per_sample': int(info.bits_per_sample),
            'exponent_bits_per_sample': int(info.exponent_bits_per_sample),
            'num_color_channels': int(info.num_color_channels),
            'num_extra_channels': int(info.num_extra_channels),
            'alpha_bits': int(info.alpha_bits),
            'have_animation': bool(info.have_animation),
            'orientation': int(info.orientation),
            'intensity_target': float(info.intensity_target),
            'min_nits': float(info.min_nits),
            'uses_original_profile': bool(info.uses_original_profile),
        }

    # ------------------------------------------------------------------ iter

    cdef _raise_decode_error(self, int rc):
        msg = {
            _RC_ERR_PROCESS: 'JxlDecoderProcessInput returned JXL_DEC_ERROR',
            _RC_ERR_NEED_INPUT_FATAL: 'JxlDecoderProcessInput needs more '
                                      'input (truncated stream?)',
            _RC_ERR_BUF_SIZE_QUERY: 'JxlDecoderImageOutBufferSize failed',
            _RC_ERR_BUF_SIZE_MISMATCH: 'jxl: out buffer size mismatch',
            _RC_ERR_SET_BUFFER: 'JxlDecoderSetImageOutBuffer failed',
            _RC_ERR_SET_BIT_DEPTH: 'JxlDecoderSetImageOutBitDepth failed',
            _RC_ERR_DOUBLE_ALLOC: 'jxl: double-allocation in decode loop',
            _RC_ERR_EXTRA_SIZE: 'JxlDecoderExtraChannelBufferSize failed '
                                'or does not match the plane size',
            _RC_ERR_SET_EXTRA: 'JxlDecoderSetExtraChannelBuffer failed',
        }.get(rc, f'jxl: unknown decode error code {rc}')
        raise JxlError(msg)

    def iter_frames(self):
        """Yield one decoded numpy array per JXL frame.

        The per-frame event loop runs inside ``with nogil:``. In streaming
        mode, when libjxl reports JXL_DEC_NEED_MORE_INPUT we drop back to
        Python, refill from the bg-thread chunk reader (bytes likely
        already waiting in the queue from prefetch), then re-enter the
        nogil loop. This is where I/O and decode overlap on the wall
        clock — the bg thread's file.read() ran in parallel with libjxl's
        worker threads chewing on the previous chunk.

        When ``downsample > 1`` the path is different — see
        :meth:`_iter_frames_progressive`. We can't pre-allocate the
        output ndarray with the fast-path nogil loop because libjxl
        reports the downsampled buffer size dynamically at the
        FRAME_PROGRESSION event.
        """
        if self._closed:
            raise RuntimeError('JxlReader is closed')

        # Native progressive path: only ds=8 hits the libjxl
        # FRAME_PROGRESSION/SkipCurrentFrame fast path. For ds=2/4
        # libjxl 0.11 has no intermediate progressive state to flush,
        # so we use the nogil full-resolution loop and slice the
        # output — faster than running the slower Python event loop.
        if self._downsample == 8:
            yield from self._iter_frames_progressive()
            return

        cdef:
            cnp.ndarray frame
            void* buf_ptr
            size_t expected_size
            int rc
            bint buffer_set
            bint streaming = self._streaming
            int dn = <int> self._downsample

        while not self._exhausted:
            frame = np.empty(self._frame_shape, dtype=self._frame_dtype)
            buf_ptr = cnp.PyArray_DATA(frame)
            # Planar frames hand libjxl one plane per channel.
            expected_size = (self._plane_nbytes if self._planar_extra
                             else self._frame_nbytes)
            buffer_set = False

            while True:
                with nogil:
                    rc = _decode_one_frame_nogil(
                        self._decoder,
                        &self._pixel_format,
                        &self._bit_depth,
                        buf_ptr, expected_size,
                        self._planar_extra,
                        &buffer_set,
                        streaming,
                    )
                if rc == _RC_NEED_INPUT:
                    self._refill_input()
                    continue  # re-enter nogil with the new bytes
                break

            if rc == _RC_FRAME:
                if dn > 1:
                    yield _subsample_slice(frame, dn, self._subsample_mode)
                else:
                    yield frame
                continue
            if rc == _RC_EOF:
                self._exhausted = True
                return
            self._raise_decode_error(rc)

    def _iter_frames_progressive(self):
        """Native-downsample frame iterator (``downsample=8`` path).

        Allocates one full-size buffer per frame and dispatches into
        ``_decode_one_frame_progressive_nogil``, which drives the
        decoder entirely in nogil C: it ``FlushImage``-s at
        ``FRAME_PROGRESSION`` and calls ``SkipCurrentFrame`` to bypass
        the remaining full-resolution passes — the speed win — then
        returns ``_RC_FRAME`` with the actual ratio in ``out_ratio``.

        If the stream has no progressive coding (modular / single-pass
        VarDCT), the helper returns ``out_ratio=0`` after ``FULL_IMAGE``
        and we slice ``[::N, ::N]`` from the full decode.
        """
        cdef:
            cnp.ndarray full_arr
            void* buf_ptr
            size_t out_ratio
            size_t target = self._downsample
            size_t expected_size
            int rc
            int dn = <int> self._downsample
            size_t ratio
            bint buffer_set
            bint streaming = self._streaming

        while not self._exhausted:
            full_arr = np.empty(self._frame_shape, dtype=self._frame_dtype)
            buf_ptr = cnp.PyArray_DATA(full_arr)
            expected_size = self._frame_nbytes
            buffer_set = False
            out_ratio = 0

            while True:
                with nogil:
                    rc = _decode_one_frame_progressive_nogil(
                        self._decoder,
                        &self._pixel_format,
                        &self._bit_depth,
                        buf_ptr, expected_size,
                        target,
                        &out_ratio,
                        &buffer_set,
                        streaming,
                    )
                if rc == _RC_NEED_INPUT:
                    self._refill_input()
                    continue
                break

            if rc == _RC_FRAME:
                # libjxl's FlushImage writes the *full-resolution*
                # buffer with DC-only content (blocky / Squeezed)
                # rather than a separate small image. Stride-sample
                # at ``ratio`` to extract the actual downsampled view.
                # Same slice pattern as the fallback path — only
                # difference is that the progressive code path
                # short-circuits libjxl past the AC passes via
                # SkipCurrentFrame, so it's much faster.
                ratio = out_ratio if out_ratio > 0 else <size_t> dn
                yield _subsample_slice(
                    full_arr, <int> ratio, self._subsample_mode)
                continue
            if rc == _RC_EOF:
                self._exhausted = True
                return
            self._raise_decode_error(rc)

    cdef _downsampled_frame_shape(self, size_t ratio):
        """Return numpy shape for a frame downsampled by ``ratio``.

        Mirrors ``_shape_from_basic_info`` but divides the spatial
        axes by ``ratio`` (rounding up).
        """
        cdef JxlBasicInfo* info = &self._basic_info
        cdef int h = <int> ((info.ysize + ratio - 1) // ratio)
        cdef int w = <int> ((info.xsize + ratio - 1) // ratio)
        # Match the existing _shape_from_basic_info logic for channels.
        # _frame_shape is (h, w) for gray / (h, w, c) for color etc.
        # so we just substitute the spatial dims.
        shape = list(self._frame_shape)
        shape[0] = h
        shape[1] = w
        return tuple(shape)

    def __iter__(self):
        return self.iter_frames()

    def read(self):
        """Decode the entire stream.

        Returns a single numpy array. Single-frame streams return the frame
        directly (shape == frame_shape). Multi-frame streams stack along
        a new leading axis.
        """
        frames = list(self.iter_frames())
        if not frames:
            raise JxlError('jxl: no frames in stream')
        if len(frames) == 1:
            return frames[0]
        return np.stack(frames, axis=0)

    # ------------------------------------------------------------------ ctx

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        if self._closed:
            return
        # Decoder MUST be destroyed first so it isn't still pointing at
        # _input_buf or _data_ref when we free them.
        if self._decoder != NULL:
            JxlDecoderDestroy(self._decoder)
            self._decoder = NULL
        if self._runner != NULL:
            JxlThreadParallelRunnerDestroy(self._runner)
            self._runner = NULL
        if self._chunk_reader is not None:
            try:
                self._chunk_reader.close()
            except Exception:
                pass
            self._chunk_reader = None
        if self._input_buf != NULL:
            free(self._input_buf)
            self._input_buf = NULL
        self._src_data = NULL
        self._src_size = 0
        self._data_ref = None
        if self._file_handle is not None and self._own_file_handle:
            try:
                self._file_handle.close()
            except Exception:
                pass
        self._file_handle = None
        self._closed = True

    def __dealloc__(self):
        if self._decoder != NULL:
            JxlDecoderDestroy(self._decoder)
            self._decoder = NULL
        if self._runner != NULL:
            JxlThreadParallelRunnerDestroy(self._runner)
            self._runner = NULL
        if self._input_buf != NULL:
            free(self._input_buf)
            self._input_buf = NULL


# ---------------------------------------------------------------------------
# JxlWriter
# ---------------------------------------------------------------------------

DEF _CHUNK_BYTES = 1048576  # 1 MiB drain chunk — keeps per-write Python
                            # overhead amortized for large encoded streams.
                            # Smaller = lower latency to first byte (matters
                            # for true network streaming, which v0.1 doesn't
                            # do anyway since we use the sync ProcessOutput).


cdef class JxlWriter:
    """Streaming JPEG XL encoder.

    Construct with a destination (path / file-like / None for in-memory),
    call write_frame(arr) for each frame, then close(). After each frame
    `JxlEncoderFlushInput` is called so output bytes are made available
    to the destination immediately rather than buffered until close.

    Usage::

        with JxlWriter('out.jxl', color='display-p3', lossless=True) as w:
            w.write_frame(arr)

        # In-memory:
        w = JxlWriter()
        w.write_frame(arr)
        data = w.close()
    """

    cdef:
        JxlEncoder* _encoder
        JxlEncoderFrameSettings* _frame_settings
        void* _runner
        size_t _num_threads

        object _dest_obj
        bint _own_dest
        bint _is_buffer

        JxlBasicInfo _basic_info
        JxlPixelFormat _pixel_format
        JxlBitDepth _bit_depth
        JxlColorEncoding _color_encoding

        bint _config_done
        bint _closed
        bint _animation
        bint _container

        # frame settings
        bint _lossless
        float _distance
        int _effort
        int _decoding_speed
        bint _progressive
        object _color_spec  # ColorSpec or None
        float _intensity_target  # nits; 0.0 = leave libjxl default
        float _min_nits  # nits; 0.0 = leave libjxl default
        int _relative_to_max_display  # -1=leave default, 0=false, 1=true
        float _linear_below  # 0.0 = leave libjxl default
        int _color_transform  # -1=auto, 0=XYB, 1=None(RGB), 2=YCbCr
        int _modular  # -1=auto, 0=force VarDCT, 1=force modular
        bytes _icc_profile  # ICC profile bytes; if set, used instead of enum
        # imagecodecs-compatible layout and color keywords
        int _photometric  # -1 = from shape, else a JxlColorSpace value
        bint _planar  # frames are (samples, height, width)
        int _has_alpha  # -1 = not checked, 0 / 1 = must (not) have alpha
        int _bits_per_sample  # 0 = from dtype
        int _perceptual  # -1 = libjxl default, else the DISABLE_... value
        bint _kw_color  # primaries/transfer/white_point/gamma given
        int _kw_primaries, _kw_transfer, _kw_white_point  # -1 = default
        double _kw_gamma
        uint32_t _n_extra  # planar extra channels after the gray plane
        size_t _plane_nbytes

        # first-frame validation cache
        object _first_dtype
        size_t _first_xsize, _first_ysize, _first_samples
        size_t _frame_nbytes

        # Growing output buffer (output_t-style). One realloc-grow on
        # NEED_MORE_OUTPUT keeps libjxl's thread-pool-sync count down — small
        # fixed chunks force ProcessOutput to flush thread state on each call,
        # which is the dominant overhead at numthreads=8 for big files.
        uint8_t* _outbuf
        size_t _outbuf_capacity
        size_t _outbuf_used

        size_t _frame_count

    def __cinit__(self):
        self._encoder = NULL
        self._frame_settings = NULL
        self._runner = NULL
        self._num_threads = 0
        self._dest_obj = None
        self._own_dest = False
        self._is_buffer = False
        self._config_done = False
        self._closed = False
        self._animation = False
        self._container = False
        self._lossless = False
        self._distance = 1.0
        self._effort = 5
        self._decoding_speed = 0
        self._progressive = False
        self._color_spec = None
        self._intensity_target = 0.0
        self._min_nits = 0.0
        self._relative_to_max_display = -1
        self._linear_below = 0.0
        self._color_transform = -1
        self._modular = -1
        self._icc_profile = None
        self._photometric = -1
        self._planar = False
        self._has_alpha = -1
        self._bits_per_sample = 0
        self._perceptual = -1
        self._kw_color = False
        self._kw_primaries = -1
        self._kw_transfer = -1
        self._kw_white_point = -1
        self._kw_gamma = 0.0
        self._n_extra = 0
        self._plane_nbytes = 0
        self._first_dtype = None
        self._first_xsize = 0
        self._first_ysize = 0
        self._first_samples = 0
        self._frame_nbytes = 0
        self._outbuf = NULL
        self._outbuf_capacity = 0
        self._outbuf_used = 0
        self._frame_count = 0
        memset(<void*> &self._basic_info, 0, sizeof(JxlBasicInfo))
        memset(<void*> &self._pixel_format, 0, sizeof(JxlPixelFormat))
        memset(<void*> &self._bit_depth, 0, sizeof(JxlBitDepth))
        memset(<void*> &self._color_encoding, 0, sizeof(JxlColorEncoding))

    def __init__(self, dest=None, *, color=None, lossless=None,
                 quality=None, distance=None, effort=5, decoding_speed=0,
                 numthreads=None, animation=False, container=False,
                 intensity_target=None, icc_profile=None,
                 progressive=False,
                 min_nits=None, relative_to_max_display=None,
                 linear_below=None,
                 color_transform=None, modular=None,
                 photometric=None, planar=None, has_alpha=None,
                 bits_per_sample=None, primaries=None, transfer=None,
                 white_point=None, gamma=None, perceptual_heuristics=None):
        # The keywords after ``modular`` are imagecodecs.jpegxl_encode's
        # (``has_alpha``, ``bits_per_sample``, ``white_point``, and
        # ``perceptual_heuristics`` are its ``hasalpha``, ``bitspersample``,
        # ``whitepoint``, and ``perceptualheuristics``); see encode().
        from opencodecs.core.color import parse_color, ColorSpec, JXL_TF_GAMMA

        # Resolve destination. dest=None means we hold the encoded bytes
        # in our own _outbuf and return them at close() — skipping BytesIO
        # avoids ~3 memcpys of the output.
        if dest is None:
            self._dest_obj = None
            self._own_dest = False
            self._is_buffer = True
        elif isinstance(dest, (str, os.PathLike)):
            self._dest_obj = open(dest, 'wb')
            self._own_dest = True
            self._is_buffer = False
        else:
            if not hasattr(dest, 'write'):
                raise TypeError(
                    f'dest must be path, file-like, or None; got {type(dest)}')
            self._dest_obj = dest
            self._own_dest = False
            self._is_buffer = False

        # Color
        self._color_spec = parse_color(color)

        # Quality / distance / lossless
        cdef float dist
        if quality is not None and distance is not None:
            raise ValueError('jxl: pass quality or distance, not both')
        if quality is not None:
            dist = JxlEncoderDistanceFromQuality(<float> quality)
            self._distance = dist
            if lossless is None:
                self._lossless = (quality > 100)
        elif distance is not None:
            self._distance = float(distance)
            if lossless is None:
                self._lossless = self._distance == 0.0
        else:
            # Default to lossless to match ``imagecodecs.jpegxl_encode``'s
            # default behavior (distance=0 / lossless). Pareto-better-
            # or-equal policy — see docs/codec_api_conventions.md.
            self._distance = 0.0
            self._lossless = bool(lossless) if lossless is not None else True

        if lossless is not None:
            self._lossless = bool(lossless)

        if self._lossless:
            self._distance = 0.0

        self._effort = int(effort) if effort is not None else 5
        if self._effort < 1:
            self._effort = 1
        if self._effort > 10:
            self._effort = 10
        self._decoding_speed = int(decoding_speed) if decoding_speed else 0
        if self._decoding_speed < 0:
            self._decoding_speed = 0
        self._progressive = bool(progressive)
        if self._decoding_speed > 4:
            self._decoding_speed = 4

        if numthreads is None or numthreads <= 0:
            self._num_threads = JxlThreadParallelRunnerDefaultNumWorkerThreads()
        else:
            self._num_threads = <size_t> numthreads

        self._animation = bool(animation)
        self._container = bool(container)

        # Optional brightness anchor for HDR / linear-light files.
        # 0.0 = leave libjxl default (255 nits for SDR transfer; we set
        # 10000 below for PQ/HLG). For linear-tagged HDR set this to the
        # nit level corresponding to the brightest encoded value (e.g.
        # 1200 for a 12x-SDR-headroom file with reference SDR=100).
        if intensity_target is None:
            self._intensity_target = 0.0
        else:
            self._intensity_target = float(intensity_target)
            if self._intensity_target < 0.0:
                raise ValueError('intensity_target must be >= 0')

        if min_nits is None:
            self._min_nits = 0.0
        else:
            self._min_nits = float(min_nits)
            if self._min_nits < 0.0:
                raise ValueError('min_nits must be >= 0')

        if relative_to_max_display is None:
            self._relative_to_max_display = -1
        else:
            self._relative_to_max_display = 1 if relative_to_max_display else 0

        if linear_below is None:
            self._linear_below = 0.0
        else:
            self._linear_below = float(linear_below)
            if self._linear_below < 0.0:
                raise ValueError('linear_below must be >= 0')

        # color_transform: None=auto, 'xyb'/0=XYB (default), 'none'/'rgb'/1=RGB,
        # 'ycbcr'/2=YCbCr. RGB preserves chroma fidelity better than the
        # default XYB for content with sharp color transitions (e.g.
        # fluorescence microscopy magenta/green) at the cost of file size.
        if color_transform is None:
            self._color_transform = -1
        elif isinstance(color_transform, str):
            ct = color_transform.lower()
            if ct == 'xyb':
                self._color_transform = 0
            elif ct in ('none', 'rgb'):
                self._color_transform = 1
            elif ct == 'ycbcr':
                self._color_transform = 2
            else:
                raise ValueError(
                    f"color_transform must be 'xyb', 'none'/'rgb', "
                    f"'ycbcr', or int 0/1/2; got {color_transform!r}")
        else:
            self._color_transform = int(color_transform)
            if self._color_transform not in (0, 1, 2):
                raise ValueError('color_transform int must be 0, 1, or 2')

        # modular: None=auto, False/0=force VarDCT, True/1=force modular.
        # Modular is RGB delta-coded; lossless or near-lossless preserves
        # exact chroma. VarDCT is XYB-based DCT.
        if modular is None:
            self._modular = -1
        else:
            self._modular = 1 if modular else 0

        if icc_profile is None:
            self._icc_profile = None
        else:
            if not isinstance(icc_profile, (bytes, bytearray, memoryview)):
                raise TypeError(
                    'icc_profile must be bytes-like; got '
                    f'{type(icc_profile).__name__}')
            self._icc_profile = bytes(icc_profile)
            if len(self._icc_profile) < 128:
                raise ValueError(
                    f'icc_profile too short ({len(self._icc_profile)} bytes); '
                    'a valid ICC profile is at least 128 bytes')

        self._photometric = _enum_arg(photometric, _COLOR_SPACES,
                                      'photometric')
        if planar is None or planar is False:
            self._planar = False
        elif planar is True:
            self._planar = True
        elif isinstance(planar, str) and planar.upper() in (
                'SEPARATE', 'CONTIG'):
            self._planar = planar.upper() == 'SEPARATE'
        else:
            raise ValueError(
                f'jxl: planar={planar!r} not recognized; expected a bool, '
                "'separate', or 'contig'")
        if self._planar and self._photometric not in (-1, 1):
            raise NotImplementedError(
                'jxl: only grayscale images are supported in planar mode')
        self._has_alpha = -1 if has_alpha is None else int(bool(has_alpha))
        if bits_per_sample is not None:
            self._bits_per_sample = int(bits_per_sample)
            if self._bits_per_sample < 1:
                raise ValueError(
                    f'jxl: bitspersample={bits_per_sample!r} must be >= 1')
        if perceptual_heuristics is not None:
            # The libjxl option disables the heuristics, so it is inverted.
            self._perceptual = 0 if perceptual_heuristics else 1

        want = _color_args(primaries, transfer, white_point, gamma)
        if want is not None:
            if self._icc_profile is not None:
                raise ValueError(
                    'jxl: pass icc_profile or primaries/transfer/whitepoint/'
                    'gamma, not both')
            if self._photometric in (2, 3):
                # libjxl refuses an XYB or UNKNOWN color space in an
                # encoded color profile (imagecodecs passes it on and
                # fails in JxlEncoderProcessOutput).
                raise ValueError(
                    'jxl: photometric XYB or UNKNOWN cannot be combined '
                    'with primaries, transfer, whitepoint, or gamma')
            if self._color_spec is not None:
                # Redundant keywords are fine; contradicting color= is not.
                spec = self._color_spec
                if ((want[0] != -1 and want[0] != spec.primaries)
                        or (want[1] != -1 and want[1] != spec.transfer)
                        or (want[2] != -1 and want[2] != spec.white_point)
                        or (want[1] == _TF_GAMMA
                            and abs(want[3] - spec.gamma) > 1e-6)):
                    raise ValueError(
                        f'jxl: color={color!r} conflicts with the '
                        'primaries/transfer/whitepoint/gamma keywords')
            else:
                self._kw_color = True
                (self._kw_primaries, self._kw_transfer,
                 self._kw_white_point, self._kw_gamma) = want

        # Output buffer is allocated lazily in _configure_from_first_frame
        # once we know the input size — mirrors imagecodecs's
        # max(32KB, srcsize / 4) heuristic so most encodes fit in the
        # initial allocation and avoid realloc-grow round-trips.
        self._outbuf = NULL
        self._outbuf_capacity = 0
        self._outbuf_used = 0

        # Encoder + runner
        self._encoder = JxlEncoderCreate(NULL)
        if self._encoder == NULL:
            raise JxlError('JxlEncoderCreate returned NULL')

        cdef JxlEncoderStatus status
        if self._num_threads > 1:
            self._runner = JxlThreadParallelRunnerCreate(
                NULL, self._num_threads)
            if self._runner == NULL:
                raise JxlError('JxlThreadParallelRunnerCreate returned NULL')
            status = JxlEncoderSetParallelRunner(
                self._encoder, JxlThreadParallelRunner, self._runner)
            if status != JXL_ENC_SUCCESS:
                _raise_enc('JxlEncoderSetParallelRunner', status,
                           JxlEncoderGetError(self._encoder))

    # ------------------------------------------------------------------ cfg

    cdef _configure_from_first_frame(self, cnp.ndarray arr):
        """Set up basic_info/pixel_format/color/frame_settings from first frame."""
        from opencodecs.core.color import JXL_TF_GAMMA

        cdef:
            int ndim = arr.ndim
            size_t xsize, ysize, samples
            JxlDataType jxl_dt
            uint32_t bps, exp_bps
            JxlEncoderStatus status
            int err
            float dist

        # Validate / parse shape
        if self._planar and ndim == 3 and arr.shape[0] > 1:
            # (samples, height, width): gray plane plus extra channels
            samples = <size_t> arr.shape[0]
            ysize = <size_t> arr.shape[1]
            xsize = <size_t> arr.shape[2]
            self._n_extra = <uint32_t> (samples - 1)
        elif self._planar and ndim != 2:  # write_frame squeezes (1, H, W)
            raise ValueError(
                f'jxl: planar frames must be (samples, height, width); '
                f'got shape {(<object> arr).shape}')
        elif ndim == 2:
            ysize = <size_t> arr.shape[0]
            xsize = <size_t> arr.shape[1]
            samples = 1
        elif ndim == 3:
            ysize = <size_t> arr.shape[0]
            xsize = <size_t> arr.shape[1]
            samples = <size_t> arr.shape[2]
            if self._photometric == 1 and samples > 2:
                raise NotImplementedError(
                    f'jxl: {samples - 1} extra channels are not supported '
                    'in contig mode; pass planar=True with '
                    '(samples, height, width) data')
            if samples not in (1, 2, 3, 4):
                raise ValueError(
                    f'jxl: last dim must be 1/2/3/4 channels (got {samples})')
        else:
            raise ValueError(
                f'jxl: ndim={ndim}; expected 2 (Y,X) or 3 (Y,X,C)')
        if self._photometric in (0, 2) and samples < 3:
            raise ValueError(
                f'jxl: photometric RGB needs 3 or 4 samples; got {samples}')
        cdef bint is_gray = self._n_extra > 0 or samples < 3
        cdef bint has_alpha = self._n_extra == 0 and samples in (2, 4)
        if self._has_alpha >= 0 and bool(self._has_alpha) != has_alpha:
            raise ValueError(
                f'jxl: hasalpha={bool(self._has_alpha)} does not match '
                f'data shape {(<object> arr).shape}')

        # dtype
        _dtype_to_jxl(arr.dtype, &jxl_dt, &bps, &exp_bps)
        if self._bits_per_sample:
            if exp_bps:
                if <uint32_t> self._bits_per_sample != bps:
                    raise ValueError(
                        f'jxl: bitspersample={self._bits_per_sample} '
                        f'applies to integer data only; {arr.dtype} '
                        f'has {bps} bits')
            elif not ((9 if bps == 16 else 1) <= self._bits_per_sample
                      <= <int> bps):
                # A uint16 array with 8 or fewer bits would be uint8 data,
                # which imagecodecs refuses the same way.
                raise ValueError(
                    f'jxl: bitspersample={self._bits_per_sample} out of '
                    f'range for {arr.dtype} '
                    f'({"9-16" if bps == 16 else "1-8"})')

        self._first_dtype = arr.dtype
        self._first_xsize = xsize
        self._first_ysize = ysize
        self._first_samples = samples
        self._frame_nbytes = arr.nbytes
        self._plane_nbytes = xsize * ysize * <size_t> arr.dtype.itemsize

        # basic_info
        JxlEncoderInitBasicInfo(&self._basic_info)
        self._basic_info.xsize = <uint32_t> xsize
        self._basic_info.ysize = <uint32_t> ysize
        if self._bits_per_sample and not exp_bps:
            # Samples are the raw 0 .. 2**bits - 1 values (imagecodecs'
            # bitspersample): bit depth from the codestream, not the dtype.
            bps = <uint32_t> self._bits_per_sample
        self._basic_info.bits_per_sample = bps
        self._basic_info.exponent_bits_per_sample = exp_bps
        if is_gray:
            self._basic_info.num_color_channels = 1
        else:
            self._basic_info.num_color_channels = 3
        self._basic_info.num_extra_channels = <uint32_t> (
            samples - self._basic_info.num_color_channels)
        if has_alpha:
            self._basic_info.alpha_bits = bps
            self._basic_info.alpha_exponent_bits = exp_bps
        if self._lossless or self._perceptual == 1:
            # Disabled perceptual heuristics also keep the original color
            # space, as in imagecodecs.
            self._basic_info.uses_original_profile = JXL_TRUE
        if self._animation:
            self._basic_info.have_animation = JXL_TRUE
            self._basic_info.animation.tps_numerator = 10
            self._basic_info.animation.tps_denominator = 1
            self._basic_info.animation.num_loops = 0

        # If HDR transfer (PQ/HLG), force original-profile so the encoder
        # doesn't silently re-encode.
        if (self._color_spec is not None
                and getattr(self._color_spec, 'is_hdr', False)):
            self._basic_info.uses_original_profile = JXL_TRUE
            # A reasonable default intensity target for HDR
            if self._basic_info.intensity_target == 0:
                self._basic_info.intensity_target = 10000.0  # PQ peak

        # User-supplied intensity_target overrides the default. This is
        # the way to tag linear-light files as HDR (Apple EDR / scRGB
        # convention: file value 1.0 = SDR diffuse white, intensity_target
        # = nit level corresponding to peak encoded value, telling the OS
        # how much headroom the file extends past SDR).
        if self._intensity_target > 0.0:
            self._basic_info.intensity_target = self._intensity_target

        # Optional HDR signaling fields. Browsers (Chrome `<img>`) and
        # OS renderers may use these to size the EDR headroom they
        # engage. relative_to_max_display=true reinterprets
        # intensity_target as a fraction of display peak instead of an
        # absolute nit value — useful for "use the full headroom my
        # display can do" semantics.
        if self._min_nits > 0.0:
            self._basic_info.min_nits = self._min_nits
        if self._relative_to_max_display >= 0:
            self._basic_info.relative_to_max_display = (
                JXL_TRUE if self._relative_to_max_display else JXL_FALSE)
        if self._linear_below > 0.0:
            self._basic_info.linear_below = self._linear_below

        # pixel format; a planar frame is handed over one plane at a time
        self._pixel_format.num_channels = (
            1 if self._n_extra else <uint32_t> samples)
        self._pixel_format.endianness = JXL_NATIVE_ENDIAN
        self._pixel_format.align = 0
        self._pixel_format.data_type = jxl_dt

        memset(<void*> &self._bit_depth, 0, sizeof(JxlBitDepth))
        if self._bits_per_sample and not exp_bps:
            self._bit_depth.dtype = JXL_BIT_DEPTH_FROM_CODESTREAM
        else:
            self._bit_depth.dtype = JXL_BIT_DEPTH_FROM_PIXEL_FORMAT
            self._bit_depth.bits_per_sample = bps
            self._bit_depth.exponent_bits_per_sample = exp_bps

        # Use container if HDR / requested
        cdef JXL_BOOL want_container = (
            JXL_TRUE if (self._container or self._animation) else JXL_FALSE
        )
        status = JxlEncoderUseContainer(self._encoder, want_container)
        if status != JXL_ENC_SUCCESS:
            _raise_enc('JxlEncoderUseContainer', status,
                       JxlEncoderGetError(self._encoder))

        status = JxlEncoderSetBasicInfo(self._encoder, &self._basic_info)
        if status != JXL_ENC_SUCCESS:
            _raise_enc('JxlEncoderSetBasicInfo', status,
                       JxlEncoderGetError(self._encoder))

        # Color encoding. If a raw ICC profile is supplied, embed it
        # directly via JxlEncoderSetICCProfile and skip the enum-based
        # SetColorEncoding (the two APIs are mutually exclusive).
        # Note: libjxl may canonicalize the ICC profile into a CICP-
        # equivalent enum on encode, so exotic profiles (e.g. Apple's
        # kCGColorSpaceExtendedLinearDisplayP3) lose information. For
        # standard profiles (sRGB, Display P3, BT.2020) the round-trip
        # is fine.
        cdef const uint8_t* icc_buf
        cdef size_t icc_len
        memset(<void*> &self._color_encoding, 0, sizeof(JxlColorEncoding))
        if self._icc_profile is not None:
            icc_buf = <const uint8_t*> (<bytes> self._icc_profile)
            icc_len = <size_t> len(self._icc_profile)
            status = JxlEncoderSetICCProfile(self._encoder, icc_buf, icc_len)
            if status != JXL_ENC_SUCCESS:
                _raise_enc('JxlEncoderSetICCProfile', status,
                           JxlEncoderGetError(self._encoder))
        else:
            if self._kw_color:
                # imagecodecs' rule for its primaries/transfer/whitepoint
                # keywords: those not given default to sRGB primaries, a
                # D65 white point, and the sRGB transfer for uint8 data or
                # linear otherwise. Unlike color=, a PQ or HLG transfer
                # given this way does not switch on the HDR defaults
                # (original profile, intensity target), so the output
                # matches imagecodecs.
                self._color_encoding.color_space = (
                    JXL_COLOR_SPACE_GRAY if is_gray else JXL_COLOR_SPACE_RGB)
                self._color_encoding.white_point = <JxlWhitePoint> (
                    self._kw_white_point if self._kw_white_point != -1
                    else <int> JXL_WHITE_POINT_D65)
                self._color_encoding.primaries = <JxlPrimaries> (
                    self._kw_primaries if self._kw_primaries != -1
                    else <int> JXL_PRIMARIES_SRGB)
                self._color_encoding.transfer_function = (
                    <JxlTransferFunction> (
                        self._kw_transfer if self._kw_transfer != -1
                        else (<int> JXL_TRANSFER_FUNCTION_SRGB
                              if jxl_dt == JXL_TYPE_UINT8
                              else <int> JXL_TRANSFER_FUNCTION_LINEAR)))
                self._color_encoding.gamma = self._kw_gamma
                self._color_encoding.rendering_intent = (
                    JXL_RENDERING_INTENT_RELATIVE)
            elif self._color_spec is None:
                if jxl_dt == JXL_TYPE_UINT8:
                    JxlColorEncodingSetToSRGB(
                        &self._color_encoding,
                        JXL_TRUE if is_gray else JXL_FALSE)
                else:
                    JxlColorEncodingSetToLinearSRGB(
                        &self._color_encoding,
                        JXL_TRUE if is_gray else JXL_FALSE)
            else:
                self._color_encoding.color_space = (
                    JXL_COLOR_SPACE_GRAY if is_gray else JXL_COLOR_SPACE_RGB)
                self._color_encoding.white_point = (
                    <JxlWhitePoint> self._color_spec.white_point)
                self._color_encoding.primaries = (
                    <JxlPrimaries> self._color_spec.primaries)
                self._color_encoding.transfer_function = (
                    <JxlTransferFunction> self._color_spec.transfer)
                self._color_encoding.rendering_intent = (
                    <JxlRenderingIntent> self._color_spec.rendering_intent)
                if self._color_spec.transfer == JXL_TF_GAMMA:
                    self._color_encoding.gamma = (
                        <double> self._color_spec.gamma)

            status = JxlEncoderSetColorEncoding(
                self._encoder, &self._color_encoding)
            if status != JXL_ENC_SUCCESS:
                _raise_enc('JxlEncoderSetColorEncoding', status,
                           JxlEncoderGetError(self._encoder))

        # Frame settings
        self._frame_settings = JxlEncoderFrameSettingsCreate(
            self._encoder, NULL)
        if self._frame_settings == NULL:
            raise JxlError('JxlEncoderFrameSettingsCreate returned NULL')

        if self._lossless:
            status = JxlEncoderSetFrameLossless(
                self._frame_settings, JXL_TRUE)
            if status != JXL_ENC_SUCCESS:
                _raise_enc('JxlEncoderSetFrameLossless', status,
                           JxlEncoderGetError(self._encoder))
        else:
            dist = self._distance
            status = JxlEncoderSetFrameDistance(self._frame_settings, dist)
            if status != JXL_ENC_SUCCESS:
                _raise_enc('JxlEncoderSetFrameDistance', status,
                           JxlEncoderGetError(self._encoder))

        if self._effort != 7:
            status = JxlEncoderFrameSettingsSetOption(
                self._frame_settings,
                JXL_ENC_FRAME_SETTING_EFFORT,
                <int64_t> self._effort,
            )
            if status != JXL_ENC_SUCCESS:
                _raise_enc(
                    'JxlEncoderFrameSettingsSetOption EFFORT', status,
                    JxlEncoderGetError(self._encoder))
        if self._decoding_speed != 0:
            status = JxlEncoderFrameSettingsSetOption(
                self._frame_settings,
                JXL_ENC_FRAME_SETTING_DECODING_SPEED,
                <int64_t> self._decoding_speed,
            )
            if status != JXL_ENC_SUCCESS:
                _raise_enc(
                    'JxlEncoderFrameSettingsSetOption DECODING_SPEED', status,
                    JxlEncoderGetError(self._encoder))

        # Force color transform / modular mode when requested. Useful for
        # content where XYB chroma quantization or VarDCT block striping
        # is visible (fluorescence microscopy with sharp magenta/green
        # transitions hits both).
        if self._color_transform >= 0:
            status = JxlEncoderFrameSettingsSetOption(
                self._frame_settings,
                JXL_ENC_FRAME_SETTING_COLOR_TRANSFORM,
                <int64_t> self._color_transform,
            )
            if status != JXL_ENC_SUCCESS:
                _raise_enc(
                    'JxlEncoderFrameSettingsSetOption COLOR_TRANSFORM',
                    status, JxlEncoderGetError(self._encoder))
        if self._modular >= 0:
            status = JxlEncoderFrameSettingsSetOption(
                self._frame_settings,
                JXL_ENC_FRAME_SETTING_MODULAR,
                <int64_t> self._modular,
            )
            if status != JXL_ENC_SUCCESS:
                _raise_enc(
                    'JxlEncoderFrameSettingsSetOption MODULAR',
                    status, JxlEncoderGetError(self._encoder))

        if self._progressive:
            # RESPONSIVE turns on the Squeeze transform for modular
            # (lossless) streams — that's what gives the encoder a DC
            # layer to fire FRAME_PROGRESSION on at decode time.
            status = JxlEncoderFrameSettingsSetOption(
                self._frame_settings,
                JXL_ENC_FRAME_SETTING_RESPONSIVE,
                <int64_t> 1,
            )
            if status != JXL_ENC_SUCCESS:
                _raise_enc(
                    'JxlEncoderFrameSettingsSetOption RESPONSIVE', status,
                    JxlEncoderGetError(self._encoder))
            # PROGRESSIVE_AC arms a DC-then-full pass schedule for
            # VarDCT (lossy) streams. Setting it on a modular stream
            # is a no-op so it's safe to set unconditionally here.
            status = JxlEncoderFrameSettingsSetOption(
                self._frame_settings,
                JXL_ENC_FRAME_SETTING_PROGRESSIVE_AC,
                <int64_t> 1,
            )
            if status != JXL_ENC_SUCCESS:
                _raise_enc(
                    'JxlEncoderFrameSettingsSetOption PROGRESSIVE_AC',
                    status, JxlEncoderGetError(self._encoder))

        if self._perceptual >= 0:
            status = JxlEncoderFrameSettingsSetOption(
                self._frame_settings,
                JXL_ENC_FRAME_SETTING_DISABLE_PERCEPTUAL_HEURISTICS,
                <int64_t> self._perceptual,
            )
            if status != JXL_ENC_SUCCESS:
                _raise_enc(
                    'JxlEncoderFrameSettingsSetOption '
                    'DISABLE_PERCEPTUAL_HEURISTICS', status,
                    JxlEncoderGetError(self._encoder))

        # Planar extra channels: optional channels with the image's depth,
        # declared before the first frame (imagecodecs' planar layout).
        cdef JxlExtraChannelInfo extra_info
        cdef uint32_t ch
        for ch in range(self._n_extra):
            JxlEncoderInitExtraChannelInfo(JXL_CHANNEL_OPTIONAL, &extra_info)
            extra_info.bits_per_sample = self._basic_info.bits_per_sample
            extra_info.exponent_bits_per_sample = (
                self._basic_info.exponent_bits_per_sample)
            status = JxlEncoderSetExtraChannelInfo(
                self._encoder, ch, &extra_info)
            if status != JXL_ENC_SUCCESS:
                _raise_enc('JxlEncoderSetExtraChannelInfo', status,
                           JxlEncoderGetError(self._encoder))

        # Only call SetFrameBitDepth when we want a non-default bit depth
        # (i.e., FROM_CODESTREAM with a custom bits_per_sample). The default
        # FROM_PIXEL_FORMAT path doesn't need a SetFrameBitDepth call —
        # libjxl uses pixel_format.data_type. imagecodecs has the same
        # conditional. Skipping it shaves a small amount of per-encode setup
        # time and matches the imagecodecs build's API call sequence.
        if self._bit_depth.dtype != JXL_BIT_DEPTH_FROM_PIXEL_FORMAT:
            status = JxlEncoderSetFrameBitDepth(
                self._frame_settings, &self._bit_depth)
            if status != JXL_ENC_SUCCESS:
                _raise_enc('JxlEncoderSetFrameBitDepth', status,
                           JxlEncoderGetError(self._encoder))

        # Right-size the output buffer for the first frame. imagecodecs
        # uses max(32KB, srcsize/4) for lossless, max(32KB, srcsize/16) for
        # lossy. This sizes the buffer so most encodes fit in the initial
        # allocation, avoiding 4-6 realloc-doublings that each memcpy the
        # partially-encoded stream (the cost scales with image size).
        cdef size_t initial_target
        if self._lossless:
            initial_target = self._frame_nbytes // 4
        else:
            initial_target = self._frame_nbytes // 16
        # Round up to 64 KiB
        initial_target = (initial_target + 65535) & ~<size_t> 65535
        if initial_target < 32768:
            initial_target = 32768
        # _outbuf is NULL until first frame; allocate exactly the target
        # size in one shot.
        self._outbuf = <uint8_t*> malloc(initial_target)
        if self._outbuf == NULL:
            raise MemoryError('jxl: failed to allocate output buffer')
        self._outbuf_capacity = initial_target

        self._config_done = True

    # ------------------------------------------------------------------ frame

    def write_frame(self, arr, *, is_last=False):
        """Encode a single frame and stream the resulting bytes to `dest`.

        After the call, all bytes that the encoder is willing to emit for
        frames seen so far have been written. If `is_last` is True (or this
        is the only frame in non-animation mode), CloseInput is called and
        the trailing bytes are flushed.

        Parameters
        ----------
        arr : ndarray
            Shape (Y, X), (Y, X, 1), (Y, X, 3), or (Y, X, 4) for L / RGB /
            RGBA. (Y, X, 2) is LA.
        is_last : bool
            If True, finalize the stream after writing this frame.
        """
        cdef:
            cnp.ndarray src
            JxlEncoderStatus status
            JxlEncoderStatus last_status = JXL_ENC_SUCCESS
            int rc
            size_t framesize_bytes
            bint close_input
            const void* pixels_ptr
            JxlFrameHeader frame_header

        if self._closed:
            raise RuntimeError('JxlWriter is closed')

        src = np.ascontiguousarray(arr)
        if self._planar:
            if src.ndim != 3:
                raise ValueError(
                    'jxl: planar frames must be (samples, height, width); '
                    f'got shape {(<object> src).shape}')
            if src.shape[0] == 1:
                src = src[0]  # one sample: an ordinary gray image

        if not self._config_done:
            self._configure_from_first_frame(src)
        else:
            # Validate shape/dtype consistency
            if src.dtype != self._first_dtype:
                raise ValueError(
                    f'jxl: frame dtype {src.dtype!r} does not match first '
                    f'frame dtype {self._first_dtype!r}')
            if self._n_extra:
                if (src.ndim != 3
                        or <size_t> src.shape[0] != self._first_samples
                        or <size_t> src.shape[1] != self._first_ysize
                        or <size_t> src.shape[2] != self._first_xsize):
                    raise ValueError(
                        'jxl: frame shape does not match first frame')
            elif src.ndim == 2:
                if (<size_t> src.shape[0] != self._first_ysize
                        or <size_t> src.shape[1] != self._first_xsize
                        or self._first_samples != 1):
                    raise ValueError(
                        'jxl: frame shape does not match first frame')
            elif src.ndim == 3:
                if (<size_t> src.shape[0] != self._first_ysize
                        or <size_t> src.shape[1] != self._first_xsize
                        or <size_t> src.shape[2] != self._first_samples):
                    raise ValueError(
                        'jxl: frame shape does not match first frame')
            else:
                raise ValueError(f'jxl: invalid ndim {src.ndim}')

        if not self._animation and self._frame_count >= 1:
            raise RuntimeError(
                'jxl: writer is not in animation mode; '
                'set animation=True for multi-frame output')

        if (self._bits_per_sample
                and self._bits_per_sample < 8 * src.dtype.itemsize
                and src.dtype.kind == 'u' and src.size
                and int(src.max()) >> self._bits_per_sample):
            # imagecodecs clips such samples; refuse rather than lose them.
            raise ValueError(
                f'jxl: sample value {int(src.max())} does not fit in '
                f'bitspersample={self._bits_per_sample}')

        # Planar: libjxl takes one plane at a time.
        framesize_bytes = (self._plane_nbytes if self._n_extra
                           else <size_t> src.nbytes)
        pixels_ptr = <const void*> cnp.PyArray_DATA(src)
        close_input = is_last or not self._animation

        # Match imagecodecs: always Init+SetFrameHeader. duration=1 is a
        # no-op when have_animation=False but the call apparently triggers
        # libjxl internal state setup that's measurable for big frames.
        JxlEncoderInitFrameHeader(&frame_header)
        frame_header.duration = 1
        if self._animation:
            frame_header.is_last = JXL_TRUE if is_last else JXL_FALSE
        status = JxlEncoderSetFrameHeader(
            self._frame_settings, &frame_header)
        if status != JXL_ENC_SUCCESS:
            _raise_enc('JxlEncoderSetFrameHeader', status,
                       JxlEncoderGetError(self._encoder))

        # AddImageFrame + CloseInput + ProcessOutput drain in ONE nogil
        # block. Holding the GIL through these calls measurably slows the
        # encode of large images on Linux x86_64 (~15-30% wall time) even
        # though libjxl's worker threads are independent of Python's GIL.
        # Match imagecodecs's pattern.
        with nogil:
            rc = _add_frame_and_drain_nogil(
                self._encoder,
                self._frame_settings,
                &self._pixel_format,
                pixels_ptr,
                framesize_bytes,
                self._n_extra,
                close_input,
                &self._outbuf,
                &self._outbuf_capacity,
                &self._outbuf_used,
                &last_status,
            )

        self._frame_count += 1

        if rc == _ENC_OK:
            if not self._is_buffer:
                try:
                    self._flush_to_dest()
                except BaseException:
                    self.abort()
                    raise
            return
        if rc == _ENC_ERR_REALLOC:
            raise MemoryError('jxl: failed to grow output buffer')
        if rc == _ENC_ERR_ADD_FRAME:
            _raise_enc('JxlEncoderAddImageFrame', last_status,
                       JxlEncoderGetError(self._encoder))
        if rc == _ENC_ERR_EXTRA:
            _raise_enc('JxlEncoderSetExtraChannelBuffer', last_status,
                       JxlEncoderGetError(self._encoder))
        if rc == _ENC_ERR_PROCESS:
            _raise_enc('JxlEncoderProcessOutput', last_status,
                       JxlEncoderGetError(self._encoder))
        raise JxlError(f'jxl: unknown encode error code {rc}')

    cdef _drain_all(self):
        """Drain encoder output into the growing _outbuf.

        Calls JxlEncoderProcessOutput in a tight nogil loop, doubling the
        buffer on NEED_MORE_OUTPUT. Bytes stay in our buffer until
        _flush_to_dest() is called from close(); this matches imagecodecs's
        single-buffer pattern and avoids the per-chunk thread-pool sync
        overhead that hurts at numthreads=8 for big files.
        """
        cdef:
            JxlEncoderStatus status
            uint8_t* next_out
            size_t avail_out
            size_t new_capacity
            uint8_t* new_buf

        while True:
            with nogil:
                next_out = self._outbuf + self._outbuf_used
                avail_out = self._outbuf_capacity - self._outbuf_used
                status = JxlEncoderProcessOutput(
                    self._encoder, &next_out, &avail_out)
                # avail_out now = remaining unused bytes in our buffer
                self._outbuf_used = self._outbuf_capacity - avail_out

            if status == JXL_ENC_SUCCESS:
                return
            if status == JXL_ENC_NEED_MORE_OUTPUT:
                # Double the buffer, capped at +32 MiB per growth.
                new_capacity = self._outbuf_capacity * 2
                if new_capacity > self._outbuf_capacity + 33554432:
                    new_capacity = self._outbuf_capacity + 33554432
                new_buf = <uint8_t*> realloc(
                    <void*> self._outbuf, new_capacity)
                if new_buf == NULL:
                    raise MemoryError('jxl: failed to grow output buffer')
                self._outbuf = new_buf
                self._outbuf_capacity = new_capacity
                continue
            _raise_enc('JxlEncoderProcessOutput', status,
                       JxlEncoderGetError(self._encoder))

    cdef _flush_to_dest(self):
        """Write the accumulated _outbuf to the destination, then reset it.

        Only relevant when dest is a path or file-like — in dest=None
        (in-memory) mode we skip this and let close() return bytes built
        directly from _outbuf in one memcpy. The BytesIO round-trip
        (outbuf -> bytes -> BytesIO -> getvalue) does 3 memcpys of the
        encoded payload; for a 50 MB encode that's ~5 ms of pure memcpy
        we'd otherwise eat.
        """
        if self._outbuf_used == 0:
            return
        if self._is_buffer:
            return  # close() will materialize bytes directly from _outbuf
        cdef bytes payload = (<char*> self._outbuf)[:self._outbuf_used]
        from opencodecs.core._write_helpers import write_all
        write_all(self._dest_obj, payload)
        flush = getattr(self._dest_obj, "flush", None)
        if flush is not None:
            flush()
        self._outbuf_used = 0

    # ------------------------------------------------------------------ ctx

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False

    @property
    def output_buffer_capacity(self):
        """Native output allocation, reusable after each destination flush."""
        return self._outbuf_capacity

    def abort(self):
        """Release native state and an owned destination without finalizing."""
        self._closed = True
        self._destroy_native()
        if self._own_dest and self._dest_obj is not None:
            self._dest_obj.close()

    def close(self):
        """Finalize output, preserving caller ownership of borrowed streams."""
        if self._closed:
            return None
        try:
            if self._frame_count == 0:
                raise ValueError("jxl: closed without writing a frame")
            if self._encoder != NULL:
                JxlEncoderCloseInput(self._encoder)
                self._drain_all()
            if self._is_buffer:
                return (<char*> self._outbuf)[:self._outbuf_used] if self._outbuf_used else b""
            self._flush_to_dest()
            return None
        finally:
            self._closed = True
            self._destroy_native()
            if self._own_dest:
                self._dest_obj.close()

    cdef _destroy_native(self):
        if self._encoder != NULL:
            JxlEncoderDestroy(self._encoder)
            self._encoder = NULL
            self._frame_settings = NULL
        if self._runner != NULL:
            JxlThreadParallelRunnerDestroy(self._runner)
            self._runner = NULL
        if self._outbuf != NULL:
            free(self._outbuf)
            self._outbuf = NULL
        self._outbuf_capacity = 0
        self._outbuf_used = 0

    def __dealloc__(self):
        if self._encoder != NULL:
            JxlEncoderDestroy(self._encoder)
            self._encoder = NULL
        if self._runner != NULL:
            JxlThreadParallelRunnerDestroy(self._runner)
            self._runner = NULL
        if self._outbuf != NULL:
            free(self._outbuf)
            self._outbuf = NULL


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------

def encode(arr, *, color=None, lossless=None, quality=None, distance=None,
           effort=5, decoding_speed=None, numthreads=None, animation=False,
           container=None, intensity_target=None, icc_profile=None,
           progressive=False, dest=None,
           min_nits=None, relative_to_max_display=None, linear_below=None,
           color_transform=None, modular=None,
           decodingspeed=None, usecontainer=None, photometric=None,
           hasalpha=None, bitspersample=None, planar=None, primaries=None,
           transfer=None, whitepoint=None, gamma=None,
           perceptualheuristics=None):
    """Encode a single ndarray (or animation stack) to JPEG XL bytes.

    For a single still image, pass a 2D / 3D array. For an animation stack
    pass a (T, Y, X[, C]) array and animation=True.

    imagecodecs.jpegxl_encode's keywords are accepted with its meaning:

    ``decodingspeed`` and ``usecontainer`` are other spellings of
    ``decoding_speed`` and ``container``; giving both with different
    values raises ValueError.

    ``photometric`` is the color space of the data, a JPEGXL.COLOR_SPACE
    name or number: 'RGB', 'GRAY', 'XYB', or 'UNKNOWN'. Default 'RGB' for
    3 or 4 samples, else 'GRAY'. 'XYB' and 'UNKNOWN' describe RGB data as
    'RGB' does, and gray data for 'UNKNOWN'; combined with ``primaries``,
    ``transfer``, ``whitepoint``, or ``gamma`` they raise ValueError, a
    combination libjxl rejects. Departure: a 3D array is always (height,
    width, samples) here unless ``animation=True``, where imagecodecs
    reads it as (frames, height, width) when ``photometric='GRAY'``.

    ``hasalpha`` checks that the last sample is (True) or is not (False)
    an alpha channel, raising ValueError otherwise. The planar extra
    channels below are not alpha, so with ``planar=True`` only
    ``hasalpha=False`` passes (imagecodecs also refuses True there).

    ``bitspersample`` is the number of significant bits of integer data,
    1 to 8 for uint8 and 9 to 16 for uint16; the samples are the raw
    values 0 to 2**bitspersample - 1. Departures: a value out of range,
    or a sample that does not fit, raises ValueError where imagecodecs
    falls back to the dtype width or clips; for float data only the
    dtype width is accepted.

    ``planar=True`` (or 'separate') takes gray data with extra channels
    as (samples, height, width), or (frames, samples, height, width) with
    ``animation=True``. Plane 0 is the gray image and the others become
    optional extra channels with the same bit depth. Only grayscale is
    supported, as in imagecodecs.

    ``primaries``, ``transfer``, and ``whitepoint`` are JPEGXL.PRIMARIES
    ('SRGB', 'BT2100', 'P3'), JPEGXL.TRANSFER_FUNCTION ('BT709',
    'UNKNOWN', 'LINEAR', 'SRGB', 'PQ', 'DCI', 'HLG', 'GAMMA'), and
    JPEGXL.WHITE_POINT ('D65', 'E', 'DCI') names or numbers. When any is
    given, the others default to sRGB primaries, D65, and the sRGB
    transfer for uint8 or linear otherwise. ``gamma`` is the exponent of
    a power-law transfer in (0, 1], for example 1/2.2, and given alone
    selects transfer 'GAMMA'. Unlike ``color=``, a PQ or HLG transfer
    given this way keeps imagecodecs' output (no HDR intensity target or
    forced original profile). Raises ValueError when ``color=`` says
    otherwise, with ``icc_profile``, for 'CUSTOM' primaries or white
    point (their chromaticities cannot be passed), and for a 'GAMMA'
    transfer without a valid ``gamma`` or a ``gamma`` with another
    transfer.

    ``perceptualheuristics=False`` disables libjxl's perceptual
    optimizations and keeps the original color space (float data then
    need not be in [0, 1]); True sets them on explicitly; None leaves the
    libjxl default.

    `intensity_target` (nits) populates the JXL basic-info brightness anchor.
    Most useful for linear-light HDR: set to the peak nit level represented
    by the brightest encoded value so the decoder knows the file extends
    past SDR. Default (None / 0) leaves libjxl's standard fallback (255 for
    SDR transfer; 10000 for PQ/HLG).

    ``progressive=True`` enables responsive/progressive coding —
    Squeeze for modular (lossless) streams and PROGRESSIVE_AC for
    VarDCT (lossy) streams. The encoder writes a DC layer that
    :func:`thumbnail_bytes` and ``downsample=8`` decode can extract
    cheaply. Off by default because it costs a few percent file size
    and isn't free at the encoder; turn it on for files you intend
    to serve as web thumbnails or browse in galleries.
    """
    cdef cnp.ndarray a = np.asarray(arr)
    decoding_speed = _alias('decoding_speed', decoding_speed,
                            'decodingspeed', decodingspeed, default=0)
    container = _alias('container', container, 'usecontainer',
                       None if usecontainer is None else bool(usecontainer))
    kw = dict(
        photometric=photometric, planar=planar, has_alpha=hasalpha,
        bits_per_sample=bitspersample, primaries=primaries,
        transfer=transfer, white_point=whitepoint, gamma=gamma,
        perceptual_heuristics=perceptualheuristics,
    )

    if animation:
        if a.ndim < 3:
            raise ValueError('animation requires (T, Y, X[, C]) input')
        with JxlWriter(
            dest, color=color, lossless=lossless, quality=quality,
            distance=distance, effort=effort,
            decoding_speed=decoding_speed, numthreads=numthreads,
            animation=True, container=container,
            intensity_target=intensity_target,
            icc_profile=icc_profile,
            progressive=progressive,
            min_nits=min_nits,
            relative_to_max_display=relative_to_max_display,
            linear_below=linear_below,
            color_transform=color_transform,
            modular=modular,
            **kw,
        ) as w:
            for i in range(a.shape[0]):
                w.write_frame(
                    a[i],
                    is_last=(i == a.shape[0] - 1),
                )
            return w.close()

    with JxlWriter(
        dest, color=color, lossless=lossless, quality=quality,
        distance=distance, effort=effort, decoding_speed=decoding_speed,
        numthreads=numthreads, animation=False, container=container,
        intensity_target=intensity_target,
        icc_profile=icc_profile,
        progressive=progressive,
        min_nits=min_nits,
        relative_to_max_display=relative_to_max_display,
        linear_below=linear_below,
        color_transform=color_transform,
        modular=modular,
        **kw,
    ) as w:
        w.write_frame(a, is_last=True)
        return w.close()


#: One decode thread per this many pixels when the caller leaves the count
#: to us, up to _JXL_MAX_THREADS. Measured on a 64-core x86-64 host: a
#: 512 x 512 image decodes in 7.0 ms on 1 thread, 3.3 ms on 4 and 11.1 ms
#: on libjxl's default of one thread per hardware thread (128 there).
#: For 2048 x 2048, medians over rotated processes, in ms:
#:
#:   threads         8     12    16    20    24    32
#:   x86-64 Linux  36.1  30.3  31.8  31.4  32.2  33.7
#:   arm64 Mac     20.9  17.1  15.7  15.3  15.3  15.5
#:
#: 20 is within 4% of the best on both, and beats 16 and 32 on both.
_JXL_PIXELS_PER_THREAD = 1 << 16
_JXL_MAX_THREADS = 20


cdef Py_ssize_t _header_pixels(data) except -1:
    """Pixel count from the JPEG XL header, or 0 when it cannot be read.

    Parses only as far as the basic info, which sits in the first few
    hundred bytes, so sizing the decode's threads costs microseconds.
    Paths are read for their first 64 KiB; other sources return 0.
    """
    cdef const uint8_t[::1] src
    cdef JxlDecoder* dec
    cdef JxlBasicInfo info
    cdef Py_ssize_t n = 0
    if isinstance(data, (bytes, bytearray)):
        src = data
    elif isinstance(data, str) or hasattr(data, "__fspath__"):
        try:
            with open(data, "rb") as fh:
                src = fh.read(1 << 16)
        except OSError:
            return 0
    else:
        try:
            src = memoryview(data).cast("B")
        except (TypeError, ValueError):
            return 0
    if src.shape[0] == 0:
        return 0
    dec = JxlDecoderCreate(NULL)
    if dec == NULL:
        return 0
    try:
        if JxlDecoderSubscribeEvents(dec, JXL_DEC_BASIC_INFO) != JXL_DEC_SUCCESS:
            return 0
        if JxlDecoderSetInput(dec, &src[0], <size_t> src.shape[0]) != JXL_DEC_SUCCESS:
            return 0
        JxlDecoderCloseInput(dec)
        if (JxlDecoderProcessInput(dec) == JXL_DEC_BASIC_INFO
                and JxlDecoderGetBasicInfo(dec, &info) == JXL_DEC_SUCCESS):
            n = <Py_ssize_t> info.xsize * <Py_ssize_t> info.ysize
    finally:
        JxlDecoderDestroy(dec)
    return n


def decode(data, *, numthreads=None, keep_orientation=None,
           coalesce=True, parse_color=False, streaming=False,
           index=None, downsample=1, subsample='top-left',
           keeporientation=None, primaries=None, transfer=None,
           whitepoint=None, gamma=None):
    """Decode a JPEG XL bytes/path into a numpy array (single ndarray).

    The layout follows imagecodecs.jpegxl_decode: (height, width) or
    (height, width, samples) for L, LA, RGB, and RGBA; a gray image with
    non-alpha extra channels is planar, (samples, height, width), with
    the extra channels after the gray plane; for gray or RGB images that
    also have other extra channels, only the color channels and alpha
    are returned. Frames stack along a leading axis.

    ``keeporientation`` is imagecodecs' spelling of ``keep_orientation``.
    ``primaries``, ``transfer``, ``whitepoint``, and ``gamma`` request an
    output color encoding with the names and numbers jpegxl_encode
    accepts (see encode); fields not given keep the image's, and
    ``gamma`` alone means transfer 'GAMMA'. Only XYB-coded (lossy) images
    can be converted, and asking a different encoding of another image
    raises ValueError, as in imagecodecs. ``primaries`` does not apply to
    a grayscale image, which has none.

    Defaults to ``parse_color=False`` for the fast decode path — matches
    imagecodecs.jpegxl_decode's deliberate non-subscription to
    JXL_DEC_COLOR_ENCODING. Pass ``parse_color=True`` to also populate
    color/icc info on the reader, at a ~2x decode-time cost on Linux.

    ``streaming=True`` enables the bg-thread chunked-read path for path /
    file-like inputs (off by default — see JxlReader docstring for when
    it pays off).

    ``index=N`` decodes only frame N of a multi-frame stream (libjxl
    skips past the earlier frames at bitstream-parse cost — much cheaper
    than pixel-decoding them). Combined with multiple threads pre-reading
    the bytes once, this is the substrate for parallel-multi-frame decode.

    ``downsample=N`` (one of {1, 2, 4, 8}) uses libjxl's native
    progressive decoder to return a smaller array of shape
    ``(H/N, W/N, ...)``. The decode is ~5-10x faster at ``downsample=8``
    because libjxl stops at the DC pass and never reconstructs full-
    resolution pixels. For streams without progressive coding (modular
    images, some custom encoder settings), libjxl reports no
    ``FRAME_PROGRESSION`` event and we silently fall back to a full
    decode + ``[::N, ::N]`` slice — the output shape matches either
    way, only the speed differs.
    """
    cdef int skip = int(index) if index is not None else 0
    keep_orientation = bool(_alias(
        'keep_orientation', keep_orientation, 'keeporientation',
        None if keeporientation is None else bool(keeporientation),
        default=False))
    from opencodecs.core.parallel import auto_threads, parallel_call
    if numthreads is None:
        # Size the runner to the image: libjxl's own default is one
        # thread per hardware thread whatever the image, and every one
        # of them is created for this call.
        numthreads = auto_threads(None, work=_header_pixels(data),
                                  per_thread=_JXL_PIXELS_PER_THREAD,
                                  max_threads=_JXL_MAX_THREADS)
    with parallel_call(), JxlReader(
        data, numthreads=numthreads,
        keep_orientation=keep_orientation, coalesce=coalesce,
        parse_color=parse_color, streaming=streaming,
        skip_frames=skip, downsample=downsample,
        subsample=subsample,
        primaries=primaries, transfer=transfer, white_point=whitepoint,
        gamma=gamma,
    ) as r:
        if index is None:
            return r.read()
        # Single-frame fetch
        for frame in r.iter_frames():
            return frame
        raise IndexError(
            f"jxl: frame {index} not found (stream too short?)")


def frame_count(data, *, numthreads=None):
    """Return the number of frames in a JPEG XL stream.

    Implementation: subscribe to JXL_DEC_FRAME events, drive the decoder
    through the bitstream, count fired events. Doesn't pixel-decode any
    frame, so cost is dominated by libjxl's bitstream parser. For a
    16-frame 1024x1024 u16 stack this is ~5-10 ms.
    """
    cdef:
        const uint8_t[::1] view
        const uint8_t* src_data
        size_t src_size
        JxlDecoder* dec = NULL
        JxlDecoderStatus status
        size_t count = 0
        bytes raw

    if isinstance(data, (str, os.PathLike)):
        with open(data, 'rb') as f:
            data = f.read()
    elif hasattr(data, 'read') and not isinstance(data, (bytes, bytearray, memoryview)):
        data = data.read()

    raw = bytes(data) if not isinstance(data, bytes) else data
    view = raw
    src_data = &view[0] if view.shape[0] > 0 else NULL
    src_size = <size_t> view.shape[0]
    if src_size == 0:
        return 0

    dec = JxlDecoderCreate(NULL)
    if dec == NULL:
        raise JxlError('JxlDecoderCreate returned NULL')
    try:
        status = JxlDecoderSubscribeEvents(dec, JXL_DEC_FRAME)
        if status != JXL_DEC_SUCCESS:
            _raise_dec('JxlDecoderSubscribeEvents', status)
        status = JxlDecoderSetInput(dec, src_data, src_size)
        if status != JXL_DEC_SUCCESS:
            _raise_dec('JxlDecoderSetInput', status)
        while True:
            with nogil:
                status = JxlDecoderProcessInput(dec)
            if status == JXL_DEC_FRAME:
                count += 1
                continue
            if status == JXL_DEC_SUCCESS:
                break
            if status == JXL_DEC_NEED_MORE_INPUT:
                raise JxlError('jxl: truncated stream while counting frames')
            if status == JXL_DEC_ERROR:
                _raise_dec('JxlDecoderProcessInput', status)
            # other events: ignore (BASIC_INFO etc may fire if subscribed
            # implicitly; we did NOT subscribe to them so this is unexpected)
    finally:
        JxlDecoderDestroy(dec)
    return int(count)


def thumbnail_bytes(data, *, numthreads=None):
    """Return the JXL byte-prefix consumed up to the DC progressive pass.

    .. warning::
        The returned bytes are **NOT a standalone JXL file**. libjxl's
        own ``djxl --allow_partial_files`` rejects them ("Input file
        is truncated and there is no preview available yet"), and
        CoreGraphics renders them as an empty image. The prefix is
        only usable inside the same decoder instance that produced
        it (where ``JxlDecoderFlushImage`` knows how to interpret
        the partial state). For shippable thumbnail bytes — e.g.
        Jupyter ``IPython.display.Image``, HTTP responses, sidecar
        files — use :func:`decode` with ``downsample=8`` and re-encode
        the resulting ndarray (e.g. via ``opencodecs.webp.write``).

    What this function IS useful for:

    * A fast probe to decide whether a stream is progressive-coded.
      Returns ``None`` for non-Squeeze modular and single-pass VarDCT
      streams. Returns the consumed-bytes prefix otherwise.
    * A way to characterize the size of the DC pass in the bitstream
      (typically 1-10% of the full file).

    Returns ``None`` if the source has no progressive coding (modular
    streams without Squeeze, single-pass VarDCT files written with
    the progressive feature disabled).

    Cost: ~5-30 ms on a 4Kx4K source on macOS arm64, depending on
    whether progressive coding is present (early FRAME_PROGRESSION
    event → fast; full scan to FULL_IMAGE then no event → ~5x slower).

    Parameters
    ----------
    data : bytes | bytearray | memoryview | path | file-like
        Input JXL bitstream.
    numthreads : int, optional
        Decoder threads. The header / DC parse is single-threaded
        regardless, so this rarely matters.

    Returns
    -------
    bytes | None
        Consumed prefix at the FRAME_PROGRESSION boundary, or None
        if no such event ever fires for this stream.

    See Also
    --------
    decode : with ``downsample=8`` to obtain an ndarray thumbnail
        usable for any consumer.
    """
    cdef:
        const uint8_t[::1] view
        const uint8_t* src_data
        size_t src_size
        size_t bytes_remaining
        size_t consumed
        JxlDecoder* dec = NULL
        JxlDecoderStatus status
        JxlPixelFormat pf
        cnp.ndarray scratch
        void* buf_ptr
        size_t out_size
        bytes raw

    if isinstance(data, (str, os.PathLike)):
        with open(data, 'rb') as f:
            data = f.read()
    elif hasattr(data, 'read') and not isinstance(
        data, (bytes, bytearray, memoryview)
    ):
        data = data.read()

    raw = bytes(data) if not isinstance(data, bytes) else data
    view = raw
    src_size = <size_t> view.shape[0]
    if src_size == 0:
        return None
    src_data = &view[0]

    dec = JxlDecoderCreate(NULL)
    if dec == NULL:
        raise JxlError('JxlDecoderCreate returned NULL')

    # libjxl scratch buffer (allocated once we know dimensions). We
    # never read from it — it only exists to satisfy
    # NEED_IMAGE_OUT_BUFFER so libjxl will progress past the buffer
    # setup phase and emit FRAME_PROGRESSION. The decoder writes
    # downsampled pixels here when FlushImage is called, but we never
    # FlushImage so it stays untouched.
    scratch = None
    consumed = 0

    try:
        # Subscribe to FRAME_PROGRESSION so libjxl drives all the way
        # to the DC pass. FULL_IMAGE is our "no progressive coding"
        # bail-out signal — if the decoder finishes the whole frame
        # without ever firing FRAME_PROGRESSION, there's no thumbnail
        # prefix to return. (Per libjxl, NEED_IMAGE_OUT_BUFFER fires
        # whenever either FULL_IMAGE or FRAME_PROGRESSION is
        # subscribed; we need a buffer either way.)
        status = JxlDecoderSubscribeEvents(
            dec,
            JXL_DEC_FRAME_PROGRESSION | JXL_DEC_FULL_IMAGE,
        )
        if status != JXL_DEC_SUCCESS:
            _raise_dec('JxlDecoderSubscribeEvents', status)
        # kDC fires the FRAME_PROGRESSION event right after the 1:8 DC
        # pass completes. Works for both VarDCT (AC progressive) AND
        # modular (Squeeze responsive) streams when the encoder wrote
        # a DC layer. kLastPasses only fires for VarDCT — that's why
        # modular files returned None with kLastPasses.
        status = JxlDecoderSetProgressiveDetail(dec, kDC)
        if status != JXL_DEC_SUCCESS:
            _raise_dec('JxlDecoderSetProgressiveDetail', status)
        status = JxlDecoderSetInput(dec, src_data, src_size)
        if status != JXL_DEC_SUCCESS:
            _raise_dec('JxlDecoderSetInput', status)

        # uint8 RGB pixel format — minimal scratch buffer.
        pf.num_channels = 3
        pf.data_type = JXL_TYPE_UINT8
        pf.endianness = JXL_NATIVE_ENDIAN
        pf.align = 0

        while True:
            with nogil:
                status = JxlDecoderProcessInput(dec)

            if status == JXL_DEC_NEED_IMAGE_OUT_BUFFER:
                # libjxl needs a buffer before it'll emit
                # FRAME_PROGRESSION. Allocate one we'll never read.
                if JxlDecoderImageOutBufferSize(
                    dec, &pf, &out_size
                ) != JXL_DEC_SUCCESS:
                    raise JxlError(
                        'JxlDecoderImageOutBufferSize failed'
                    )
                scratch = np.empty(out_size, dtype=np.uint8)
                buf_ptr = cnp.PyArray_DATA(scratch)
                if JxlDecoderSetImageOutBuffer(
                    dec, &pf, buf_ptr, out_size
                ) != JXL_DEC_SUCCESS:
                    raise JxlError(
                        'JxlDecoderSetImageOutBuffer failed'
                    )
                continue

            if status == JXL_DEC_FRAME_PROGRESSION:
                # First progressive event — bitstream is now valid as
                # a truncated JXL up to whatever libjxl has consumed.
                bytes_remaining = JxlDecoderReleaseInput(dec)
                if bytes_remaining > src_size:
                    raise JxlError(
                        'jxl: ReleaseInput returned more bytes than '
                        'we supplied'
                    )
                consumed = src_size - bytes_remaining
                return raw[:consumed]

            if status == JXL_DEC_FULL_IMAGE:
                # Reached the end without a progressive event — stream
                # has no Squeeze / progressive structure, so we can't
                # produce a thumbnail bitstream.
                return None

            if status == JXL_DEC_SUCCESS:
                return None

            if status == JXL_DEC_NEED_MORE_INPUT:
                raise JxlError(
                    'jxl: truncated stream while seeking DC pass'
                )

            if status == JXL_DEC_ERROR:
                _raise_dec('JxlDecoderProcessInput', status)
            # other events: ignore.
    finally:
        JxlDecoderDestroy(dec)
