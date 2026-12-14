"""UltraHdrCodec: codec adapter for the native ``_uhdr`` extension.

Ultra HDR (ISO 21496) is a backwards-compatible HDR image format —
an SDR JPEG with a small embedded gainmap JPEG. SDR viewers see a
normal JPEG; HDR viewers (Android 14+, iOS 18+) multiply by the
gainmap to recover the HDR image.

Default I/O surface: encode takes ``(H, W, 3)`` or ``(H, W, 4)`` float
linear-light HDR (1.0 = SDR white, Display P3 primaries by default);
decode returns ``(H, W, 4)`` float16 linear-light RGBA at the image's
full HDR range, as ``imagecodecs.ultrahdr_decode`` does. ``dtype=np.uint8``
returns the SDR base JPEG's pixels instead.

Through 0.7.2 this adapter imported an extension called ``_ultrahdr``,
the name before it was renamed ``_uhdr``, and the registry tested for
that name too, so the codec never registered and could not have worked.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .core.codec import Codec
from .core._io_helpers import read_src as _read_src, write_dest as _write_dest
from .core._optional_backend import import_or_stubs


(
    _uhdr_encode, _uhdr_decode, _uhdr_is_uhdr, _HAVE_BACKEND
) = import_or_stubs(
    "opencodecs.codecs._uhdr",
    "encode", "decode", "is_uhdr",
)

# libultrahdr caps the requested display boost at the image's own
# maximum, so this asks for the full HDR range it holds.
_FULL_BOOST = 1e6


class UltraHdrCodec(Codec):
    """Ultra HDR (gainmap JPEG) image codec."""

    name = "ultrahdr"
    aliases = ("uhdr",)
    file_extensions = (".jpg", ".jpeg")  # gainmap JPEGs use the JPEG extension

    has_native = True
    has_delegate = False
    can_encode = True
    can_decode = True
    multi_frame = False
    streaming_decode = False
    parallel_decode = False

    supported_dtypes = (np.float16, np.uint8, np.uint16)
    supports_color = True

    def signature(self, head: bytes) -> bool:
        # A bare JPEG magic byte match is too loose to claim Ultra HDR
        # ownership, so the dispatcher routes JPEG by default — callers
        # opt in to ultrahdr explicitly via ``read(..., codec="ultrahdr")``.
        return False

    def encode(self, data: Any, *, dest=None,
               level: int | None = None,
               scale: int | None = None,
               fast: bool = False,
               **opts) -> bytes | None:
        """Encode linear-light float HDR as an Ultra HDR JPEG.

        ``level`` is the JPEG quality of the base and gain map (default
        95), ``scale`` the gain map's downscale factor (a power of two,
        default 1). ``fast=True`` uses :func:`opencodecs.uhdr.encode_native`,
        the fused encoder, instead of libultrahdr's own; other keywords
        go to whichever encoder runs (see :func:`opencodecs.codecs._uhdr.encode`).
        An alpha channel is not stored: the format has none.
        """
        arr = data if isinstance(data, np.ndarray) else np.asarray(data)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[..., :3]
        if fast:
            from .uhdr import encode_native
            # encode_native's own default reads 1.0 as 1600 nits (its first
            # caller's convention); this codec's input is 1.0 = SDR white,
            # 203 nits, as in the libultrahdr path and every decoder.
            kw = {"sdr_white_nits": 203.0, **opts}
            if level is not None:
                kw["quality"] = int(level)
            if scale is not None:
                kw["gain_scale"] = int(scale)
            out = encode_native(np.asarray(arr, np.float32), **kw)
        else:
            kw = dict(opts)
            if level is not None:
                kw["quality"] = int(level)
            if scale is not None:
                kw["gainmap_scale_factor"] = int(scale)
            out = _uhdr_encode(np.ascontiguousarray(arr), **kw)
        return _write_dest(out, dest)

    def decode(self, src: Any, *, dtype=None, boost=None,
               **opts) -> np.ndarray:
        """Decode to ``(H, W, 4)`` float16 linear-light RGBA.

        ``boost`` is the display headroom to tone toward (1.0 gives the
        SDR rendition); the default is the image's full HDR range.
        ``dtype=np.uint8`` returns the SDR base JPEG's ``(H, W, 3)``
        pixels; ``np.float32`` the HDR raster without the float16 step.
        """
        if opts:
            raise TypeError(f"ultrahdr decode: unexpected option(s) {sorted(opts)}")
        data = _read_src(src)
        if dtype is not None and np.dtype(dtype) == np.uint8:
            from .codecs._jpeg import decode as _jpeg_decode
            parts = _uhdr_decode(data, want_hdr=False, want_base=True)
            return _jpeg_decode(parts["base_compressed"])
        parts = _uhdr_decode(
            data, want_hdr=True,
            display_boost=_FULL_BOOST if boost is None else float(boost))
        hdr = parts["hdr_fp16"]
        if dtype is not None and np.dtype(dtype) != np.float16:
            hdr = hdr.astype(np.dtype(dtype))
        return hdr


__all__ = ["UltraHdrCodec"]
