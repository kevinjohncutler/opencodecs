"""Bz2Codec: bzip2, with native decode and Python's bz2 module for the rest.

bzip2 is an older block-sorting compressor (Burrows-Wheeler + RLE +
Huffman). It typically achieves a slightly higher ratio than gzip but
is meaningfully slower than both zstd and lzma. Mainly relevant for
reading legacy ``.bz2`` archives — zstd or lzma is preferred for new
writes.

The stdlib ``bz2`` module wraps libbz2 and releases the GIL during the
compression call.

Decode of one complete stream goes through ``codecs._bzip2`` when it is
built: bzip2 1.0.8 compiled into the wheel at -O3. Python's bz2 links the
interpreter's libbz2, which on Linux is the distribution's: Ubuntu's
decoded at 0.86x imagecodecs' speed. Everything else (several streams,
data after the stream, errors) and all encoding use Python's bz2, as
before.
"""

from __future__ import annotations

import bz2
from typing import Any

import numpy as np

from .core.codec import Codec
from .core._io_helpers import read_src as _read_src, write_dest as _write_dest


class Bz2Codec(Codec):
    """bzip2 via the stdlib ``bz2`` module."""

    name = "bz2"
    aliases = ("bzip2",)
    file_extensions = (".bz2",)

    has_native = True
    has_delegate = False
    can_encode = True
    can_decode = True
    multi_frame = False
    streaming_decode = False
    parallel_decode = False

    supported_dtypes = (np.uint8,)
    supports_color = False

    def signature(self, head: bytes) -> bool:
        # bzip2 file magic: 'BZh' followed by an ASCII digit (block size).
        return (
            len(head) >= 4
            and head[0] == 0x42 and head[1] == 0x5A and head[2] == 0x68
            and 0x31 <= head[3] <= 0x39
        )

    def encode(self, data: Any, *, dest=None,
               level: int | None = None,
               **opts) -> bytes | None:
        if isinstance(data, np.ndarray):
            data = data.tobytes()
        clevel = 9 if level is None else int(level)
        # bz2 accepts compresslevel 1..9.
        if clevel < 1:
            clevel = 1
        if clevel > 9:
            clevel = 9
        out = bz2.compress(data, compresslevel=clevel)
        return _write_dest(out, dest)

    def decode(self, src: Any, **opts) -> bytes:
        data = _read_src(src)
        native = _native_bzip2()
        if native is not None:
            out = native.decode_bz2(data)
            if out is not None:
                return out
        return bz2.decompress(data)


def _native_bzip2():
    """The native .bz2 decoder module, or None where it was not built."""
    global _NATIVE
    if _NATIVE is False:
        try:
            from .codecs import _bzip2
        except ImportError:
            _bzip2 = None
        _NATIVE = _bzip2
    return _NATIVE


_NATIVE = False


__all__ = ["Bz2Codec"]
