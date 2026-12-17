"""LzmaCodec: LZMA/XZ, with native .xz decode and Python's lzma for the rest.

LZMA achieves higher compression ratios than zstd / deflate at the cost
of being 5-10x slower to encode. Common file format on Linux (.xz), in
package archives (.tar.xz), and as an HDF5 dataset filter.

The stdlib ``lzma`` module is a C wrapper around liblzma (xz-utils) and
releases the GIL during the compression call, so this codec gets
parallelism for free when used from threaded code.

Defaults to ``preset=6`` (matches ``xz``'s default — a sensible
speed/ratio balance). Encoded blobs are valid XZ stream format.

Decode of a complete .xz file goes through ``codecs._xz`` when it is
built: the liblzma the wheel bundles, into a buffer of exactly the
decompressed size. Python's lzma links the interpreter's own liblzma,
which in the python.org Windows build is xz 5.2.5, and decoded there at
0.82x imagecodecs' speed. Everything else (legacy .lzma, trailing data,
errors) and all encoding use Python's lzma, as before.
"""

from __future__ import annotations

import lzma
from typing import Any

import numpy as np

from .core.codec import Codec
from .core._io_helpers import read_src as _read_src, write_dest as _write_dest


class LzmaCodec(Codec):
    """LZMA / XZ via the stdlib ``lzma`` module."""

    name = "lzma"
    aliases = ("xz",)
    file_extensions = (".xz", ".lzma")

    has_native = True   # stdlib lzma always present
    has_delegate = False
    can_encode = True
    can_decode = True
    multi_frame = False
    streaming_decode = False
    parallel_decode = False

    supported_dtypes = (np.uint8,)
    supports_color = False

    def signature(self, head: bytes) -> bool:
        # XZ stream header: \xFD 7z X Z \x00 (6 bytes).
        return len(head) >= 6 and bytes(head[:6]) == b"\xfd7zXZ\x00"

    def encode(self, data: Any, *, dest=None,
               level: int | None = None,
               **opts) -> bytes | None:
        if isinstance(data, np.ndarray):
            data = data.tobytes()
        preset = 6 if level is None else int(level)
        # Clamp to lzma's accepted range 0..9 (with extreme flag for 0-9e).
        if preset < 0:
            preset = 0
        if preset > 9:
            preset = 9
        out = lzma.compress(data, preset=preset)
        return _write_dest(out, dest)

    def decode(self, src: Any, **opts) -> bytes:
        data = _read_src(src)
        native = _native_xz()
        if native is not None:
            out = native.decode_xz(data)
            if out is not None:
                return out
        return lzma.decompress(data)


def _native_xz():
    """The native .xz decoder module, or None where it was not built."""
    global _NATIVE
    if _NATIVE is False:
        try:
            from .codecs import _xz
        except ImportError:
            _xz = None
        _NATIVE = _xz
    return _NATIVE


_NATIVE = False


__all__ = ["LzmaCodec"]
