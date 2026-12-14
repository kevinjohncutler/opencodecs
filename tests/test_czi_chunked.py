"""CZI compression mode 7, libCZI's experimental "chunked" mode.

The reference implementations are imagecodecs' chunked codec (2026.11.11
and later) for the payload, and czifile (which decodes mode 7 through it)
for whole files. Fixtures are written by imagecodecs where it can write
them, so a symmetric mistake in our encoder and decoder cannot pass.
"""
from __future__ import annotations

import numpy as np
import pytest

from opencodecs import _czi_chunked as ch

pytest.importorskip("opencodecs.codecs._zstd")
pytest.importorskip("opencodecs.codecs._lz4")


def _ic():
    ic = pytest.importorskip("imagecodecs")
    if not getattr(getattr(ic, "CHUNKED", None), "available", False):
        pytest.skip("imagecodecs has no chunked codec (2026.11.11 or later)")
    return ic


def _pixels(n, dtype=np.uint16, seed=0):
    rng = np.random.default_rng(seed)
    base = (np.arange(n) % 997).astype(np.int64) * 41
    return (base + rng.integers(0, 64, n)).astype(dtype)


CASES = [
    dict(),
    dict(codec="lz4"),
    dict(hilo=True, itemsize=2),
    dict(codec="lz4", hilo=True, itemsize=2),
    dict(chunksize=1000),
    dict(chunksize=999, hilo=True, itemsize=2),      # odd chunks
    dict(chunksize=1 << 20),                          # one chunk
    dict(level=9),
]


@pytest.mark.parametrize("kw", CASES, ids=lambda kw: ",".join(f"{k}={v}" for k, v in kw.items()) or "default")
def test_decodes_imagecodecs_payloads(kw):
    ic = _ic()
    data = _pixels(70001).tobytes()
    payload = bytes(ic.chunked_encode(data, **kw))
    out = bytearray(len(data))
    assert ch.decode_into(payload, out) == len(data)
    assert bytes(out) == data
    assert ch.decoded_size(payload) == len(data)


@pytest.mark.parametrize("kw", [dict(), dict(codec="lz4"), dict(hilo=True),
                                dict(codec="lz4", hilo=True),
                                dict(chunksize=999, hilo=True),
                                dict(level=9), dict(chunksize=1 << 20)])
def test_imagecodecs_decodes_ours(kw):
    ic = _ic()
    data = _pixels(70001).tobytes()
    payload = ch.encode(data, **kw)
    assert bytes(ic.chunked_decode(payload, itemsize=2)) == data
    out = bytearray(len(data))
    ch.decode_into(payload, out)
    assert bytes(out) == data


def test_header_follows_libczi_order():
    """ChunkSizes, DecompressedSizes, CompressionMethod (only for LZ4),
    Preprocessing (only when packed), EndOfHeader."""
    data = _pixels(5000).tobytes()                    # 10000 bytes
    head = ch.parse_header(ch.encode(data, chunksize=4096, codec="lz4", hilo=True))
    assert head.codec == ch.LZ4 and head.hilo
    assert head.decompressed == (4096, 4096, 1808)
    plain = ch.encode(data, chunksize=4096)
    assert plain[0] == 1                               # ChunkSizes first
    assert ch.parse_header(plain).codec == ch.ZSTD and not ch.parse_header(plain).hilo


def test_compact_decompressed_sizes():
    """One value covers every chunk, two give the last chunk its own, and
    longer lists name the trailing chunks with the second-to-last value
    repeating for the leading ones."""
    assert ch._expand_sizes([8], 3) == (8, 8, 8)
    assert ch._expand_sizes([8, 3], 3) == (8, 8, 3)
    assert ch._expand_sizes([5, 8, 3], 5) == (8, 8, 5, 8, 3)
    with pytest.raises(ch.ChunkedError):
        ch._expand_sizes([1, 2, 3], 2)


def test_bounded_varints_round_trip():
    for maxbytes, top in ((2, (1 << 15) - 1), (3, (1 << 22) - 1), (4, (1 << 29) - 1)):
        for v in (0, 1, 127, 128, 16383, 16384, top):
            if v > top:
                continue
            blob = ch._write_varint(v, maxbytes)
            assert len(blob) <= maxbytes
            assert ch._read_varint(blob, 0, len(blob), maxbytes) == (v, len(blob))
        with pytest.raises(ch.ChunkedError):
            ch._write_varint(top + 1, maxbytes)


@pytest.mark.parametrize("mutate,match", [
    (lambda b: b[:-1], "decode|bytes"),                       # truncated chunk
    (lambda b: b[:3], "truncated|need"),                      # truncated header
    (lambda b: bytes([9, 1, 0]) + b, "unknown entry"),        # unknown id
])
def test_malformed_payloads_raise(mutate, match):
    data = _pixels(3000).tobytes()
    bad = mutate(ch.encode(data, chunksize=1024))
    with pytest.raises(ch.ChunkedError, match=match):
        ch.decode_into(bad, bytearray(len(data)))


def test_destination_must_match_decoded_size():
    payload = ch.encode(b"abc" * 100)
    with pytest.raises(ch.ChunkedError, match="destination"):
        ch.decode_into(payload, bytearray(299))


def test_empty_payload():
    payload = ch.encode(b"")
    assert ch.decoded_size(payload) == 0
    assert ch.decode_into(payload, bytearray()) == 0


# ---------------------------------------------------------------------------
# Whole files: CziWriter(compression="chunked"), read by us and by czifile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_czi_file_round_trip(tmp_path, dtype):
    import opencodecs as oc
    from opencodecs._czi_writer import CziWriter
    rng = np.random.default_rng(3)
    planes = [(rng.integers(0, 200, (300, 257)) + i).astype(dtype) for i in range(3)]
    path = tmp_path / f"chunked_{np.dtype(dtype).name}.czi"
    with CziWriter(str(path), compression="chunked") as w:
        for p in planes:
            w.write_frame(p)
    with oc.open(str(path)) as r:
        for i, p in enumerate(planes):
            np.testing.assert_array_equal(np.asarray(r[i]).reshape(p.shape), p)
    # czifile, with imagecodecs' chunked decoder, as the independent
    # reader: one plane, since frames written without dimensions share a
    # plane and czifile composes them into one.
    czifile = pytest.importorskip("czifile")
    _ic()
    one = tmp_path / f"chunked1_{np.dtype(dtype).name}.czi"
    with CziWriter(str(one), compression="chunked") as w:
        w.write_frame(planes[1])
    with czifile.CziFile(str(one)) as f:
        assert {e.compression for e in f.filtered_subblock_directory} == {7}
        got = f.asarray()
    np.testing.assert_array_equal(got.reshape(planes[1].shape), planes[1])
