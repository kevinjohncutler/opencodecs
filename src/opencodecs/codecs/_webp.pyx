# opencodecs/codecs/_webp.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: language_level = 3

"""Native WebP codec via libwebp.

Encode: 2D uint8 (gray, expanded to RGB), (H, W, 3) uint8 RGB,
        (H, W, 4) uint8 RGBA. Lossless and exact by default, as
        ``imagecodecs.webp_encode``; ``lossless=False`` for lossy.
Decode: returns (H, W, 3) RGB or (H, W, 4) RGBA; ``hasalpha`` forces
        one or the other, as in ``imagecodecs.webp_decode``.
"""

from cpython.bytes cimport PyBytes_FromStringAndSize, PyBytes_AsString
from libc.stdint cimport uint8_t

import numpy as np
cimport numpy as cnp

from webp cimport (
    oc_webp_encode, oc_webp_encode_anim, oc_webp_free, WebPGetEncoderVersion,
    WebPGetFeatures, WebPBitstreamFeatures,
    WebPDecodeRGBInto, WebPDecodeRGBAInto,
    VP8_STATUS_OK,
    WebPDemuxer, WebPDemux, WebPDemuxDelete, WebPDemuxGetI,
    WEBP_FF_CANVAS_WIDTH, WEBP_FF_CANVAS_HEIGHT, WEBP_FF_FRAME_COUNT,
    WebPData, WebPAnimInfo, WebPAnimDecoder, WebPAnimDecoderOptions,
    WebPAnimDecoderOptionsInit, WebPAnimDecoderNew, WebPAnimDecoderGetInfo,
    WebPAnimDecoderGetNext, WebPAnimDecoderReset, WebPAnimDecoderDelete,
    MODE_RGBA,
)
from libc.string cimport memcpy

cnp.import_array()


class WebpError(RuntimeError):
    """Raised on WebP encode/decode failures."""


def version() -> str:
    """Return the linked libwebp encoder version, e.g. ``'libwebp 1.6.0'``.

    Same format as ``imagecodecs.webp_version()``.
    """
    cdef int v = WebPGetEncoderVersion()
    return f'libwebp {(v >> 16) & 0xff}.{(v >> 8) & 0xff}.{v & 0xff}'


def _anim_timestamps(delay, int frames):
    """Frame start times in ms (frames + 1 of them) for ``delay``.

    imagecodecs takes one delay for every frame, rounded to whole
    milliseconds, default 100, from 1 to INT_MAX // frames. A sequence
    of per-frame delays is also accepted here.
    """
    if delay is None:
        delays = [100] * frames
    elif np.ndim(delay) == 0:
        delays = [int(round(float(delay)))] * frames
    else:
        delays = [int(round(float(d))) for d in delay]
        if len(delays) != frames:
            raise ValueError(
                f'WebP encode: {len(delays)} delays for {frames} frames')
    total = 0
    stamps = [0]
    for d in delays:
        if d < 1:
            raise ValueError(f'WebP encode: delay={delay!r} out of range')
        total += d
        if total > 2147483647:
            raise ValueError(f'WebP encode: delay={delay!r} out of range')
        stamps.append(total)
    return np.asarray(stamps, dtype=np.intc)


def encode(data, *, level=None, lossless=None, numthreads=None,
           method=None, delay=None) -> bytes:
    """Encode a uint8 image, or an animation, as WebP.

    A 4-D ``(frames, H, W, 3|4)`` array with more than one frame is
    written as an animation with WebPAnimEncoder, as imagecodecs does,
    every frame coded with the settings below. ``delay`` is the frame
    duration in milliseconds (default 100), one value for all frames as
    in imagecodecs or one per frame; it is ignored for a single image.

    The parameters mean what they mean in ``imagecodecs.webp_encode``.
    For an ``(H, W, 3)`` or ``(H, W, 4)`` array that imagecodecs also
    accepts, the same arguments give the same bytes when both link the
    same libwebp version.

    The arguments are deliberately not annotated: Cython enforces an
    annotation as an exact type, which would refuse ``lossless=1`` or a
    NumPy bool and truncate a fractional ``level``.

    Parameters
    ----------
    level : float, optional
        ``WebPConfig.quality``, 0-100, default 75, clamped to 100. For
        lossy encoding it is the quality factor; for lossless encoding
        libwebp defines it as the compression effort (0 fastest, 100
        smallest). Fractions are kept. A negative level selects lossless
        encoding at the default effort, as in imagecodecs.
    lossless : bool, optional
        ``None`` (default) encodes losslessly unless ``level`` is given
        and non-negative, as imagecodecs 2026.11.11 does. Any other
        value is read as a truth value, ``bool(lossless)``, as there.
        A negative level means lossless whatever ``lossless`` says.
        Lossless output is exact: RGB values under fully transparent
        pixels are kept (``WebPConfig.exact=1``).
    numthreads : int, optional
        ``None`` or ``<=0`` uses the libwebp default (single-threaded).
        Any positive value enables libwebp's worker thread for entropy
        coding (``WebPConfig.thread_level=1``). libwebp's threading model
        is a binary on/off, not an N-way pool — additional workers don't
        help. Typical speedup: 1.3-1.8× on lossy RGB encode.
    method : int, optional
        libwebp speed/size tradeoff 0..6, clamped to that range, so
        ``-1`` means 0, as in imagecodecs. ``None`` (default) is
        libwebp's default, 4.
    """
    cdef:
        cnp.ndarray arr
        const uint8_t* src_ptr
        uint8_t* shim_ptr = NULL
        size_t out_size = 0
        int width, height, stride
        float quality
        int thread_level
        int has_alpha_c = 0
        int lossless_c
        int method_c
        int rc
        bytes out

    if not isinstance(data, np.ndarray):
        arr = np.ascontiguousarray(data, dtype=np.uint8)
    else:
        if data.dtype != np.uint8:
            raise WebpError(f'WebP encode: unsupported dtype {data.dtype}')
        arr = np.ascontiguousarray(data)

    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 4:
        return _encode_anim(arr, level, lossless, numthreads, method, delay)
    if arr.ndim == 2:
        # Promote grayscale to RGB so libwebp accepts it.
        arr = np.stack([arr] * 3, axis=-1)
        arr = np.ascontiguousarray(arr)
    elif arr.ndim == 3:
        if arr.shape[2] == 3:
            has_alpha_c = 0
        elif arr.shape[2] == 4:
            has_alpha_c = 1
        else:
            raise WebpError(
                f'WebP encode: unsupported channel count {arr.shape[2]}')
    else:
        raise WebpError(f'WebP encode: unsupported ndim {arr.ndim}')

    height = <int> arr.shape[0]
    width = <int> arr.shape[1]
    stride = <int> arr.strides[0]
    src_ptr = <const uint8_t*> cnp.PyArray_DATA(arr)

    # imagecodecs: level None -> 75, clamped to [-1, 100]; a negative
    # level means lossless at the default effort.
    quality = 75.0 if level is None else min(float(level), 100.0)
    # imagecodecs 2026.11.11: lossless unless a non-negative level is
    # given; an explicit lossless= is a truth value; level < 0 always
    # means lossless.
    if lossless is None:
        lossless_c = 1 if (level is None or quality < 0) else 0
    else:
        lossless_c = 1 if (bool(lossless) or quality < 0) else 0
    if quality < 0: quality = 75.0

    # imagecodecs: method None -> 4, otherwise clamped to [0, 6].
    method_c = 4 if method is None else min(max(int(method), 0), 6)

    if numthreads is None or int(numthreads) <= 0:
        thread_level = 0
    else:
        thread_level = 1

    # Always the advanced API: the simple WebPEncode* helpers cannot set
    # the lossless effort or exact=1, and taking them for some argument
    # combinations made the bytes depend on numthreads and method.
    with nogil:
        rc = oc_webp_encode(
            src_ptr, width, height, stride,
            has_alpha_c, lossless_c, quality,
            thread_level, method_c,
            &shim_ptr, &out_size,
        )
    if rc != 0 or shim_ptr == NULL or out_size == 0:
        if shim_ptr != NULL:
            oc_webp_free(shim_ptr)
        raise WebpError(f'WebP encode failed (rc={rc})')
    try:
        out = PyBytes_FromStringAndSize(
            <char*> shim_ptr, <Py_ssize_t> out_size)
        return out
    finally:
        oc_webp_free(shim_ptr)


cdef tuple _encode_settings(level, lossless, numthreads, method):
    """(quality, lossless, thread_level, method) as encode() reads its
    arguments, imagecodecs 2026.11.11's rules."""
    cdef float quality = 75.0 if level is None else min(float(level), 100.0)
    if lossless is None:
        lossless_c = 1 if (level is None or quality < 0) else 0
    else:
        lossless_c = 1 if (bool(lossless) or quality < 0) else 0
    if quality < 0:
        quality = 75.0
    method_c = 4 if method is None else min(max(int(method), 0), 6)
    thread_level = 0 if numthreads is None or int(numthreads) <= 0 else 1
    return quality, lossless_c, thread_level, method_c


cdef bytes _encode_anim(cnp.ndarray arr, level, lossless, numthreads,
                        method, delay):
    cdef:
        int frames = <int> arr.shape[0]
        int height = <int> arr.shape[1]
        int width = <int> arr.shape[2]
        int channels = <int> arr.shape[3]
        float quality
        int lossless_c, thread_level, method_c, rc
        uint8_t* shim_ptr = NULL
        size_t out_size = 0
        cnp.ndarray stamps
        const int* stamps_ptr
        const uint8_t* src_ptr
        size_t frame_bytes
        int stride
    if channels not in (3, 4):
        raise WebpError(f'WebP encode: unsupported channel count {channels}')
    if not (0 < width <= 16383 and 0 < height <= 16383):
        raise WebpError(f'WebP encode: invalid frame size {width}x{height}')
    quality, lossless_c, thread_level, method_c = _encode_settings(
        level, lossless, numthreads, method)
    stamps = _anim_timestamps(delay, frames)
    stamps_ptr = <const int*> cnp.PyArray_DATA(stamps)
    src_ptr = <const uint8_t*> cnp.PyArray_DATA(arr)
    stride = width * channels
    frame_bytes = <size_t> height * <size_t> stride
    with nogil:
        rc = oc_webp_encode_anim(
            src_ptr, frames, width, height, stride, frame_bytes,
            1 if channels == 4 else 0, lossless_c, quality,
            thread_level, method_c, stamps_ptr, &shim_ptr, &out_size)
    if rc != 0 or shim_ptr == NULL or out_size == 0:
        if shim_ptr != NULL:
            oc_webp_free(shim_ptr)
        raise WebpError(f'WebP animated encode failed (rc={rc})')
    try:
        return PyBytes_FromStringAndSize(<char*> shim_ptr,
                                         <Py_ssize_t> out_size)
    finally:
        oc_webp_free(shim_ptr)


def decode(data, *, hasalpha=None, out=None) -> np.ndarray:
    """Decode WebP bytes into a uint8 array.

    ``hasalpha`` is imagecodecs' parameter: ``None`` (default) returns
    ``(H, W, 4)`` RGBA when the bitstream has alpha and ``(H, W, 3)`` RGB
    otherwise, a true value always returns RGBA (alpha 255 where the
    image has none), and a false value always returns RGB.

    ``out=`` is a preallocated ``(H, W, 3) | (H, W, 4) uint8`` ndarray
    matching that shape. See ``_png.decode`` for the full contract.
    WebPDecode{RGB,RGBA}Into write directly into the buffer so this is
    a true zero-alloc fast path.
    """
    cdef:
        const uint8_t[::1] src
        size_t srcsize
        WebPBitstreamFeatures features
        int rc
        int width = 0, height = 0
        uint8_t* dec_ptr
        cnp.ndarray out_arr
        cnp.npy_intp shape[3]
        int channels
        size_t out_size
        int out_stride
        tuple expected_shape

    if isinstance(data, (bytes, bytearray)):
        src = data
    else:
        src = bytes(data)
    srcsize = <size_t> src.shape[0]
    if srcsize < 12:
        raise WebpError('input too short to be WebP')

    rc = WebPGetFeatures(&src[0], srcsize, &features)
    if rc != VP8_STATUS_OK:
        raise WebpError(f'WebPGetFeatures failed: status {rc}')

    width = features.width
    height = features.height
    if hasalpha is None:
        has_alpha = bool(features.has_alpha)
    else:
        has_alpha = bool(hasalpha)
    channels = 4 if has_alpha else 3
    shape[0] = height
    shape[1] = width
    shape[2] = channels
    expected_shape = (height, width, channels)

    if out is not None:
        if not isinstance(out, np.ndarray):
            raise TypeError(
                f"webp decode: out= must be an ndarray, "
                f"got {type(out).__name__}")
        if out.shape != expected_shape:
            raise ValueError(
                f"webp decode: out= shape {out.shape} does not match "
                f"expected {expected_shape}")
        if out.dtype != np.uint8:
            raise ValueError(
                f"webp decode: out= dtype must be uint8, got {out.dtype}")
        if not out.flags['C_CONTIGUOUS']:
            raise ValueError("webp decode: out= must be C-contiguous")
        out_arr = out
    else:
        out_arr = cnp.PyArray_EMPTY(3, shape, cnp.NPY_UINT8, 0)
    out_stride = width * channels
    out_size = <size_t> (out_stride * height)

    # Decode straight into the numpy array's buffer — skips the
    # malloc+memcpy step the WebPDecode{RGB,RGBA} variants would do.
    if has_alpha:
        with nogil:
            dec_ptr = WebPDecodeRGBAInto(
                &src[0], srcsize,
                <uint8_t*> cnp.PyArray_DATA(out_arr), out_size, out_stride,
            )
    else:
        with nogil:
            dec_ptr = WebPDecodeRGBInto(
                &src[0], srcsize,
                <uint8_t*> cnp.PyArray_DATA(out_arr), out_size, out_stride,
            )
    if dec_ptr == NULL:
        raise WebpError('WebP decode failed')
    return out_arr


def frame_count(data) -> int:
    """How many frames an animated WebP holds; 1 for a still.

    Reads the chunk headers only: a WebPAnimDecoder would allocate two
    canvases of the size the header claims, up to 16 GiB each.
    """
    cdef:
        const uint8_t[::1] src
        WebPData wd

    src = data if isinstance(data, (bytes, bytearray)) else bytes(data)
    wd.bytes = &src[0]
    wd.size = <size_t> src.shape[0]
    return max(1, _canvas(&wd)[2])     # 0: not a file libwebp can parse


cdef tuple _canvas(const WebPData* wd):
    """(width, height, frames) of a WebP file, zeros when it is damaged."""
    cdef WebPDemuxer* demux = WebPDemux(wd)
    if demux == NULL:
        return 0, 0, 0
    try:
        return (int(WebPDemuxGetI(demux, WEBP_FF_CANVAS_WIDTH)),
                int(WebPDemuxGetI(demux, WEBP_FF_CANVAS_HEIGHT)),
                int(WebPDemuxGetI(demux, WEBP_FF_FRAME_COUNT)))
    finally:
        WebPDemuxDelete(demux)


def decode_animation(data, *, numthreads: int | None = None):
    """Every frame of an animated WebP, as a list of RGBA arrays.

    Frames are stored as sub-rectangles with disposal and blending
    rules, so frame N genuinely depends on the frames before it.
    WebPAnimDecoderGetNext reflects that: it hands back a fully
    reconstructed canvas and only moves forward. Decoding them all in
    one forward pass is therefore the cheap way to get any of them, and
    is why this returns the sequence rather than offering random
    access -- see the note on webp in capabilities.toml.

    Returns ``(frames, timestamps_ms, loop_count)``. Timestamps are the
    END of each frame's display, which is what libwebp reports.
    """
    cdef:
        const uint8_t[::1] src
        WebPData wd
        WebPAnimDecoderOptions opts
        WebPAnimDecoder* dec = NULL
        WebPAnimInfo info
        uint8_t* buf = NULL
        int timestamp = 0
        cnp.ndarray frame
        cnp.npy_intp shape[3]
        size_t nbytes

    from opencodecs.core.memory import check_memory

    src = data if isinstance(data, (bytes, bytearray)) else bytes(data)
    wd.bytes = &src[0]
    wd.size = <size_t> src.shape[0]

    if not WebPAnimDecoderOptionsInit(&opts):
        raise WebpError('WebPAnimDecoderOptionsInit failed (ABI mismatch)')
    opts.color_mode = MODE_RGBA
    opts.use_threads = 0 if (numthreads is not None and numthreads <= 1) else 1

    # libwebp holds two canvases, and each frame is returned as one.
    width, height, count = _canvas(&wd)
    check_memory(4 * width * height * (2 + count),
                 f"a WebP animation of {count} frames of {width} x {height}")
    dec = WebPAnimDecoderNew(&wd, &opts)
    if dec == NULL:
        raise WebpError(
            'WebPAnimDecoderNew failed; this is not an animated WebP')
    try:
        if not WebPAnimDecoderGetInfo(dec, &info):
            raise WebpError('WebPAnimDecoderGetInfo failed')
        shape[0] = <cnp.npy_intp> info.canvas_height
        shape[1] = <cnp.npy_intp> info.canvas_width
        shape[2] = 4
        nbytes = <size_t> info.canvas_width * info.canvas_height * 4
        frames = []
        stamps = []
        while WebPAnimDecoderGetNext(dec, &buf, &timestamp):
            # buf is owned by the decoder and is overwritten by the
            # next GetNext, so each frame is copied out here.
            frame = cnp.PyArray_EMPTY(3, shape, cnp.NPY_UINT8, 0)
            memcpy(cnp.PyArray_DATA(frame), buf, nbytes)
            frames.append(frame)
            stamps.append(int(timestamp))
        if len(frames) != info.frame_count:
            raise WebpError(
                f'animated WebP: header says {info.frame_count} frames, '
                f'decoded {len(frames)}')
        return frames, stamps, int(info.loop_count)
    finally:
        WebPAnimDecoderDelete(dec)


def check_signature(data) -> bool:
    """True if `data` is a RIFF/WEBP container."""
    cdef bytes head
    if isinstance(data, (bytes, bytearray)):
        head = bytes(data[:12])
    else:
        try:
            head = bytes(data)[:12]
        except Exception:
            return False
    return len(head) >= 12 and head[:4] == b'RIFF' and head[8:12] == b'WEBP'
