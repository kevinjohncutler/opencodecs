"""The native .xz decoder (codecs._xz) against Python's lzma module.

The native path must return exactly what lzma.decompress returns, or hand
the input back (None) so the codec falls back to lzma.decompress: the
codec's result and errors stay those of Python's lzma in every case.
"""
from __future__ import annotations

import lzma

import numpy as np
import pytest

from opencodecs import get_codec

_xz = pytest.importorskip("opencodecs.codecs._xz")


def _payload(n: int, seed: int = 0) -> bytes:
    """Compressible but not trivial: a random walk of small steps."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.integers(-3, 4, n), dtype=np.int64).astype(np.uint8).tobytes()


@pytest.mark.parametrize("n", [0, 1, 255, 4096, 100_003, 3_000_000])
def test_matches_python_lzma(n):
    raw = _payload(n, seed=n)
    blob = lzma.compress(raw)
    assert _xz.decode_xz(blob) == raw
    assert get_codec("lzma").decode(blob) == raw


@pytest.mark.parametrize("check", [lzma.CHECK_NONE, lzma.CHECK_CRC32,
                                   lzma.CHECK_CRC64, lzma.CHECK_SHA256])
def test_every_check_type(check):
    raw = _payload(50_000, seed=check)
    blob = lzma.compress(raw, check=check)
    assert _xz.decode_xz(blob) == raw


def test_stream_padding_behaves_like_python_lzma():
    # Python's lzma raises on padding after the last stream.
    blob = lzma.compress(_payload(70_000, 1)) + b"\0" * 8
    assert _xz.decode_xz(blob) is None
    with pytest.raises(lzma.LZMAError):
        lzma.decompress(blob)
    with pytest.raises(lzma.LZMAError):
        get_codec("lzma").decode(blob)


@pytest.mark.parametrize("padding", [b"", b"\0" * 8])
def test_several_streams_behave_like_python_lzma(padding):
    # Python's lzma decodes streams that follow each other directly, but
    # stops at padding between them and returns the first alone; several
    # streams therefore go to Python's lzma rather than the native path.
    a, b = _payload(70_000, 1), _payload(30_000, 2)
    blob = lzma.compress(a) + padding + lzma.compress(b)
    assert _xz.decode_xz(blob) is None
    assert get_codec("lzma").decode(blob) == lzma.decompress(blob)


def test_accepts_any_contiguous_buffer():
    raw = _payload(20_000, 3)
    blob = lzma.compress(raw)
    for src in (bytearray(blob), memoryview(blob), np.frombuffer(blob, np.uint8)):
        assert get_codec("lzma").decode(src) == raw


def test_legacy_lzma_alone_falls_back():
    raw = _payload(20_000, 4)
    blob = lzma.compress(raw, format=lzma.FORMAT_ALONE)
    assert _xz.decode_xz(blob) is None
    assert get_codec("lzma").decode(blob) == raw


def test_trailing_garbage_behaves_like_python_lzma():
    raw = _payload(20_000, 5)
    blob = lzma.compress(raw) + b"not an xz stream"
    assert _xz.decode_xz(blob) is None
    assert get_codec("lzma").decode(blob) == lzma.decompress(blob)


@pytest.mark.parametrize("where", ["header", "middle", "footer", "truncated"])
def test_corrupt_input_raises_as_python_lzma(where):
    blob = bytearray(lzma.compress(_payload(20_000, 6)))
    if where == "truncated":
        blob = blob[:-7]
    else:
        i = {"header": 8, "middle": len(blob) // 2, "footer": len(blob) - 6}[where]
        blob[i] ^= 0x55
    blob = bytes(blob)
    assert _xz.decode_xz(blob) is None
    with pytest.raises(lzma.LZMAError):
        lzma.decompress(blob)
    with pytest.raises(lzma.LZMAError):
        get_codec("lzma").decode(blob)


def test_tiny_and_empty_inputs():
    assert _xz.decode_xz(b"") is None
    assert _xz.decode_xz(b"\xfd7zXZ\0") is None
    with pytest.raises(lzma.LZMAError):
        get_codec("lzma").decode(b"\xfd7zXZ\0")


def test_version_names_liblzma():
    assert _xz.version().startswith("liblzma 5.")
