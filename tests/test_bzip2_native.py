"""The native .bz2 decoder (codecs._bzip2) against Python's bz2 module.

The native path must return exactly what bz2.decompress returns, or hand
the input back (None) so the codec falls back to bz2.decompress: the
codec's result and errors stay those of Python's bz2 in every case.
"""
from __future__ import annotations

import bz2

import numpy as np
import pytest

from opencodecs import get_codec

_bzip2 = pytest.importorskip("opencodecs.codecs._bzip2")


def _payload(n: int, seed: int = 0) -> bytes:
    """Compressible but not trivial: a random walk of small steps."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.integers(-3, 4, n), dtype=np.int64).astype(np.uint8).tobytes()


@pytest.mark.parametrize("n", [0, 1, 255, 4096, 100_003, 3_000_000])
def test_matches_python_bz2(n):
    raw = _payload(n, seed=n)
    blob = bz2.compress(raw)
    assert _bzip2.decode_bz2(blob) == raw
    assert get_codec("bz2").decode(blob) == raw


@pytest.mark.parametrize("level", range(1, 10))
def test_every_block_size(level):
    raw = _payload(1_200_000, seed=level)
    blob = bz2.compress(raw, compresslevel=level)
    assert _bzip2.decode_bz2(blob) == raw


def test_output_larger_than_the_first_guess():
    # The output starts at four times the input and grows: a run of zeros
    # compresses far more than that.
    raw = b"\0" * 20_000_000 + _payload(5000, 7)
    blob = bz2.compress(raw)
    assert len(raw) > 4 * len(blob)
    assert _bzip2.decode_bz2(blob) == raw


def test_several_streams_behave_like_python_bz2():
    # Python's bz2 decodes streams that follow each other; the native path
    # takes exactly one and leaves the rest to it.
    a, b = _payload(70_000, 1), _payload(30_000, 2)
    blob = bz2.compress(a) + bz2.compress(b)
    assert _bzip2.decode_bz2(blob) is None
    assert get_codec("bz2").decode(blob) == bz2.decompress(blob) == a + b


@pytest.mark.parametrize("tail", [b"\0" * 8, b"not a bz2 stream"])
def test_data_after_the_stream_behaves_like_python_bz2(tail):
    blob = bz2.compress(_payload(20_000, 5)) + tail
    assert _bzip2.decode_bz2(blob) is None
    try:
        expected = bz2.decompress(blob)
    except Exception as exc:  # noqa: BLE001 - whatever Python's bz2 raises
        with pytest.raises(type(exc)):
            get_codec("bz2").decode(blob)
    else:
        assert get_codec("bz2").decode(blob) == expected


def test_accepts_any_contiguous_buffer():
    raw = _payload(20_000, 3)
    blob = bz2.compress(raw)
    for src in (bytearray(blob), memoryview(blob), np.frombuffer(blob, np.uint8)):
        assert get_codec("bz2").decode(src) == raw


@pytest.mark.parametrize("where", ["header", "middle", "crc", "truncated"])
def test_corrupt_input_raises_as_python_bz2(where):
    blob = bytearray(bz2.compress(_payload(20_000, 6)))
    if where == "truncated":
        blob = blob[:-7]
    else:
        i = {"header": 3, "middle": len(blob) // 2, "crc": len(blob) - 2}[where]
        blob[i] ^= 0x55
    blob = bytes(blob)
    assert _bzip2.decode_bz2(blob) is None
    with pytest.raises((OSError, ValueError)) as expected:
        bz2.decompress(blob)
    with pytest.raises(expected.type):
        get_codec("bz2").decode(blob)


@pytest.mark.parametrize("cut", [1, 13, 100, 999])
def test_every_kind_of_truncation_falls_back(cut):
    blob = bz2.compress(_payload(40_000, 8))
    assert _bzip2.decode_bz2(blob[:cut]) is None


def test_tiny_and_empty_inputs():
    assert _bzip2.decode_bz2(b"") is None
    assert _bzip2.decode_bz2(b"BZh9") is None
    assert get_codec("bz2").decode(b"") == bz2.decompress(b"") == b""
    assert _bzip2.decode_bz2(bz2.compress(b"")) == b""


def test_version_names_bzip2():
    assert _bzip2.version().startswith("bzip2 1.0.8")
