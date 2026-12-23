"""Blosc2 chunks whose bytes cannot be trusted: a damaged or hostile store."""
from __future__ import annotations

import struct
import subprocess
import sys

import numpy as np
import pytest

blosc2 = pytest.importorskip("opencodecs.codecs._blosc2")


def _with_codec(chunk, number):
    chunk = bytearray(chunk)
    chunk[2] = (chunk[2] & 0x1F) | 0xC0
    chunk[22] = number
    return bytes(chunk)


def test_a_chunk_cannot_make_blosc2_load_a_plugin(tmp_path, monkeypatch):
    # Once blosc2_init has run (any B2ND call does it), the library knows
    # some codecs by name only, and loads the package of that name through
    # an interpreter started in the current directory.
    b2nd = pytest.importorskip("opencodecs.codecs._b2nd")
    b2nd.encode(np.arange(64, dtype="u2").reshape(8, 8))
    for name in ("openhtj2k", "grok", "openzl", "j2k", "htj2k"):
        (tmp_path / f"blosc2_{name}.py").write_text("open('ran', 'w').close()\n")
    monkeypatch.chdir(tmp_path)
    data = (np.arange(4096, dtype="u2") // 7).tobytes()
    chunk = blosc2.encode(data, typesize=2, compressor="lz4")
    for number in range(36, 41):
        bad = _with_codec(chunk, number)
        with pytest.raises(blosc2.Blosc2Error, match="plugin"):
            blosc2.decode(bad)
        with pytest.raises(blosc2.Blosc2Error, match="plugin"):
            blosc2.decode_partial(bad, 0, 10)
    for number in (5, 31, 37, 159, 160, 200, 255):          # filters
        bad = chunk[:21] + bytes([number]) + chunk[22:]
        with pytest.raises(blosc2.Blosc2Error, match="plugin"):
            blosc2.decode(bad)
    assert not (tmp_path / "ran").exists()


def test_an_uninitialized_chunk_reads_as_zeros():
    # Header only: 4096 bytes "never written", in blocks of 1024.
    chunk = struct.pack("<BBBBiii6sBB6sBB", 5, 1, 5, 2, 4096, 1024, 32,
                        bytes(6), 0, 0, bytes(6), 0, 4 << 4)
    out = bytearray(b"\xa5" * 4096)
    blosc2.decode(chunk, out=out)
    assert out == bytes(4096)
    assert blosc2.decode_partial(chunk, 5, 100) == bytes(200)


def test_blosc1_chunks_shorter_than_a_blosc2_header():
    numcodecs = pytest.importorskip("numcodecs")
    for data in (np.arange(3, dtype="u2"), np.zeros(4096, "u1")):
        for name in ("lz4", "zstd", "blosclz"):
            chunk = numcodecs.Blosc(name, 5, 0).encode(data)
            assert bytes(blosc2.decode(chunk)) == data.tobytes()
    assert len(numcodecs.Blosc("lz4").encode(np.arange(3, dtype="u2"))) < 32
    with pytest.raises(blosc2.Blosc2Error):
        blosc2.decode(chunk[:15])


def test_damaged_chunks_stay_inside_their_output():
    """A damaged chunk is refused or decoded, with the bytes around ``out`` intact."""
    r = np.random.default_rng(0)
    data = (np.sin(np.arange(6000) / 40) * 900 + 1000 + r.normal(0, 3, 6000)).astype("u2").tobytes()
    good = [blosc2.encode(data, typesize=2, compressor=c, shuffle=s, blocksize=2048)
            for c in ("lz4", "zstd", "blosclz", "zlib") for s in (0, 1, 2)]
    odd = [0, 1, -1, 16, 32, len(data) - 1, len(data) + 1, 1 << 20, 0x7FFFFFFF, -0x80000000]
    chunks = []
    for i in range(600):
        chunk = bytearray(good[i % len(good)])
        kind = i // len(good) % 5
        if kind == 0:                                 # header bits
            chunk[r.integers(0, 32)] ^= 1 << r.integers(0, 8)
        elif kind == 1:                               # nbytes, blocksize, cbytes
            struct.pack_into("<i", chunk, 4 * int(r.integers(1, 4)), odd[r.integers(0, len(odd))])
        elif kind == 2:                               # a block's offset
            struct.pack_into("<i", chunk, 32 + 4 * int(r.integers(0, 6)), odd[r.integers(0, len(odd))])
        elif kind == 3:                               # truncated, half of them owning up to it
            del chunk[int(r.integers(1, len(chunk))):]
            if i % 2 and len(chunk) >= 16:
                struct.pack_into("<i", chunk, 12, len(chunk))
        else:                                         # payload
            chunk[r.integers(32, len(chunk))] ^= 0xFF
        chunks.append(bytes(chunk))
    refused = 0
    for chunk in chunks:
        room = np.full(3 * len(data), 0xA5, np.uint8)
        try:
            blosc2.decode(chunk, out=memoryview(room)[len(data):2 * len(data)])
        except blosc2.Blosc2Error:
            refused += 1
        assert (room[:len(data)] == 0xA5).all() and (room[2 * len(data):] == 0xA5).all()
    assert 0 < refused < len(chunks)
    assert blosc2.decode(good[0]) == data


def test_a_negative_size_is_refused():
    chunk = bytearray(blosc2.encode(bytes(1000), typesize=2))
    struct.pack_into("<i", chunk, 4, -8)
    with pytest.raises(blosc2.Blosc2Error, match="-8"):
        blosc2.decode(chunk)
    with pytest.raises(blosc2.Blosc2Error, match="-8"):
        blosc2.decode(chunk, out=bytearray(1000))


def test_a_chunk_of_blocks_without_bytes_is_refused():
    # Blosc2 3 chunks can hold blocks of any length, and then count their
    # blocks where others have the block size. One that said it holds 9000
    # blocks and no bytes crashed c-blosc2 3.9.2, which walked a table of
    # blocks it had not looked up. A crash would take pytest with it.
    code = """if True:
        import struct
        import numpy as np
        from opencodecs.codecs import _blosc2 as blosc2
        data = (np.arange(9000) % 251).astype(np.uint8).tobytes()
        chunk = blosc2.encode(data)
        bad = (chunk[:4] + struct.pack("<iii", 0, 9000, 32) + chunk[16:30]
               + b"\\x01\\x00")
        for kwargs in ({}, {"out": bytearray(100)}, {"out": 9000}):
            try:
                blosc2.decode(bad, **kwargs)
            except blosc2.Blosc2Error as e:
                assert "no bytes" in str(e), e
            else:
                raise SystemExit("accepted")
        try:
            blosc2.decode_partial(bad, 0, 10)
        except (blosc2.Blosc2Error, ValueError, IndexError):
            pass
        assert blosc2.decode(chunk) == data
        assert blosc2.decode(blosc2.encode(b"")) == b""
        print("SURVIVED")
    """
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == 0 and "SURVIVED" in p.stdout, (p.returncode, p.stderr)


def test_a_frame_with_a_chunk_that_has_no_block_table():
    """The same chunk that decode refuses, inside a frame."""
    b2nd = pytest.importorskip("opencodecs.codecs._b2nd")
    image = (np.arange(64 * 64, dtype="u2") // 7).reshape(64, 64)
    frame = bytearray(b2nd.encode(image, compressor="lz4"))
    at, = struct.unpack_from(">i", frame, 11)
    assert np.array_equal(b2nd.decode(bytes(frame)), image)
    frame[at + 4:at + 8] = bytes(4)         # no bytes,
    frame[at + 30] |= 1                     # in blocks of any length
    with pytest.raises(b2nd.B2ndError):
        b2nd.decode(bytes(frame))
