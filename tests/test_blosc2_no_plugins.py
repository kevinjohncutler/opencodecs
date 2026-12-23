"""No Blosc2 chunk or frame makes c-blosc2 load a plugin.

c-blosc2 knows some codecs by name only. For a chunk with one of them it
opens a shared library of that name, or runs an interpreter that imports
blosc2_<name>, and both look in the current directory. The calls here run in
a folder with such modules in it, which would leave a file behind.

The c-blosc2 in the wheels cannot do this any more (patches/c-blosc2). These
tests are about the checks in front of it, which other copies depend on.
"""
from __future__ import annotations

import json
import os
import pathlib
import struct
import subprocess
import sys

import numpy as np
import pytest

b2nd = pytest.importorskip("opencodecs.codecs._b2nd")
blosc2 = pytest.importorskip("opencodecs.codecs._blosc2")

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
NAMES = {36: "openhtj2k", 37: "grok", 38: "openzl", 39: "j2k", 40: "htj2k"}
IMAGE = (np.arange(64 * 64, dtype="u2") // 7).reshape(64, 64)


def crafted_chunk(nbytes, typesize, codec=37, filters=(0,) * 6, coded=6):
    """A chunk of one block with a compressed stream for ``codec``.

    A stream as long as the block would be a plain copy; no block is 5 bytes.
    """
    body = struct.pack("<ii", 36, 5) + bytes(5)
    return struct.pack(
        "<BBBBiii6sBB6sBB", 5, 1, coded << 5 | 0x15, typesize, nbytes, nbytes,
        32 + len(body), bytes(filters), codec, 0, bytes(6), 0, 0) + body


def frame_of(image, chunkshape=None):
    """``image`` as a frame. Ours has one chunk; python-blosc2 makes smaller ones."""
    if chunkshape is None:
        return b2nd.encode(image, compressor="lz4")
    writer = pytest.importorskip("blosc2")
    return writer.asarray(np.ascontiguousarray(image), chunks=chunkshape, blocks=chunkshape,
                          cparams=dict(codec=writer.Codec.LZ4, nthreads=1)).to_cframe()


def index_of(frame):
    """Where a frame's header ends, and where its chunk index is."""
    header, = struct.unpack_from(">i", frame, 11)
    return header, header + struct.unpack_from(">q", frame, 39)[0]


def with_data(frame, at, codec=37):
    """``frame`` with the chunk at offset ``at`` naming ``codec``."""
    frame = bytearray(frame)
    at += index_of(frame)[0]
    frame[at + 2] = frame[at + 2] & 0x1F | 0xC0
    frame[at + 22] = codec
    return bytes(frame)


def with_index(frame, **named):
    """``frame`` with its chunk index naming a codec or a filter."""
    frame = bytearray(frame)
    at = index_of(frame)[1]
    nbytes, _, cbytes = struct.unpack_from("<iii", frame, at + 4)
    frame[at:at + cbytes] = crafted_chunk(nbytes, 8, **named)
    struct.pack_into(">q", frame, 16, len(frame))
    return bytes(frame)


def chunk_offsets(frame):
    """The offset of every data chunk, which lie one after the other."""
    start, end = index_of(frame)
    at, found = start, []
    while at < end:
        found.append(at - start)
        at += struct.unpack_from("<i", frame, at + 12)[0]
    return found


def as_folder(frame, path):
    """Store a frame of one chunk the way c-blosc2 stores one as a folder."""
    header, index = index_of(frame)
    path.mkdir()
    (path / "00000000.chunk").write_bytes(frame[header:index])
    stored = bytearray(frame[:header] + frame[index:])
    stored[26] = 1
    struct.pack_into(">q", stored, 16, len(stored))
    (path / "chunks.b2frame").write_bytes(stored)


def mrcz(chunk):
    header = bytearray(1024)
    struct.pack_into("<4i", header, 0, 64, 64, 1, 6)
    struct.pack_into("<3i", header, 28, 64, 64, 1)
    header[104:108], header[208:216] = b"MRCZ", b"MAP DD\0\0"
    return bytes(header) + chunk


def zarr_v2(path, chunk, compressor):
    path.mkdir()
    (path / ".zarray").write_text(json.dumps(dict(
        zarr_format=2, shape=[64, 64], chunks=[64, 64], dtype="<u2", order="C",
        fill_value=0, compressor=compressor, filters=None)))
    (path / "0.0").write_bytes(chunk)


def n5(path, chunk):
    (path / "0").mkdir(parents=True)
    (path / "attributes.json").write_text(json.dumps(dict(
        dimensions=[64, 64], blockSize=[64, 64], dataType="uint16",
        compression=dict(type="blosc", cname="lz4"))))
    (path / "0" / "0").write_bytes(struct.pack(">HHII", 0, 2, 64, 64) + chunk)


CHILD = """
import json, os, sys
import numpy as np
from opencodecs.codecs import _b2nd, _blosc2
_b2nd.encode(np.arange(64, dtype="u2").reshape(8, 8))    # registers the names
from opencodecs import _mrc, _n5, _omezarr
import opencodecs

size = 64 * 64 * 2
box = (0, 0), (64, 64)
read = lambda name: open(name, "rb").read()

found = {}
for name, call in json.load(sys.stdin).items():
    try:
        eval(call)
        found[name] = ["no error", "", os.path.exists("ran")]
    except Exception as e:
        found[name] = [type(e).__name__, str(e), os.path.exists("ran")]
    if os.path.exists("ran"):
        os.remove("ran")
print(json.dumps(found))
"""

# What is read, by the call that reads it.
CALLS = {
    "chunk": "_blosc2.decode(read('chunk'))",
    "chunk, threads": "_blosc2.decode(read('chunk'), numthreads=4)",
    "chunk, out": "_blosc2.decode(read('chunk'), out=bytearray(size))",
    "chunk, part": "_blosc2.decode_partial(read('chunk'), 0, 10)",
    "chunk, get_codec": "opencodecs.get_codec('blosc2').decode(read('chunk'))",
    "chunk, filter": "_blosc2.decode(read('filter'))",
    "chunk, user filter": "_blosc2.decode(read('user_filter'))",
    "frame": "_b2nd.decode(read('data'))",
    "frame, threads": "_b2nd.decode(read('data'), numthreads=4)",
    "frame, slice": "_b2nd.decode_slice(read('data'), (0, 56), (8, 64))",
    "frame, full slice": "_b2nd.decode_slice(read('data'), *box)",
    "frame, filter": "_b2nd.decode(read('index_filter'))",
    "index": "_b2nd.decode(read('index'))",
    "index, inspect": "_b2nd.inspect(read('index'))",
    "index, slice": "_b2nd.decode_slice(read('index'), (0, 0), (4, 4))",
    "file": "_b2nd.FileReader('data').read_slice(*box)",
    "file, one chunk": "_b2nd.FileReader('data').read_slice((0, 56), (8, 64))",
    "file, index": "_b2nd.FileReader('index')",
    "folder": "_b2nd.FileReader('folder').read_slice(*box)",
    "folder, index": "_b2nd.FileReader('folder_index')",
    "MRCZ": "_mrc.MrcStream(read('mrcz')).asarray()",
    "N5": "_n5.N5Array('n5').asarray()",
    "Zarr": "_omezarr.OmeZarrArray('zarr').read()",
    "chunk, encode": "_blosc2.encode(bytes(size), codec='grok')",
    "frame, encode": "_b2nd.encode(np.zeros((64, 64), 'u2'), compressor='grok')",
}


@pytest.fixture(scope="module")
def outcome(tmp_path_factory):
    folder = tmp_path_factory.mktemp("planted")
    for name in NAMES.values():
        (folder / f"blosc2_{name}.py").write_text("open('ran', 'w').close()\n")
    chunk = crafted_chunk(IMAGE.nbytes, 2)
    frame = frame_of(IMAGE, (8, 8))
    whole = b2nd.encode(IMAGE, compressor="lz4")
    # The eighth chunk of 64, which holds rows 0 to 7 of the last columns.
    data = with_data(frame, chunk_offsets(frame)[7])
    for name, content in {
            "chunk": chunk, "data": data, "index": with_index(frame),
            "filter": crafted_chunk(IMAGE.nbytes, 2, 1, (0, 0, 0, 0, 0, 37), 1),
            "user_filter": crafted_chunk(IMAGE.nbytes, 2, 1, (0, 0, 0, 0, 0, 200), 1),
            "index_filter": with_index(frame, codec=1, coded=1, filters=(0, 0, 0, 0, 0, 37)),
            "mrcz": mrcz(chunk)}.items():
        (folder / name).write_bytes(content)
    as_folder(with_data(whole, 0), folder / "folder")
    as_folder(with_index(whole), folder / "folder_index")
    n5(folder / "n5", chunk)
    zarr_v2(folder / "zarr", chunk, dict(id="blosc", cname="lz4", clevel=5, shuffle=1))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(SRC), env.get("PYTHONPATH")) if p)
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
    done = subprocess.run([sys.executable, "-c", CHILD], input=json.dumps(CALLS), cwd=folder,
                          env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


@pytest.mark.parametrize("name", CALLS)
def test_a_named_plugin_is_an_error_and_runs_nothing(outcome, name):
    error, message, ran = outcome[name]
    assert not ran
    if "encode" in name:
        assert error in ("Blosc2Error", "B2ndError")
        return
    assert error in ("Blosc2Error", "B2ndError", "MrcError", "N5Error"), message
    assert "plugin" in message


def test_only_the_chunks_that_are_read_count(tmp_path):
    frame = frame_of(IMAGE, (8, 8))
    for codec in NAMES:
        bad = with_data(frame, chunk_offsets(frame)[-1], codec)
        path = tmp_path / f"{codec}.b2nd"
        path.write_bytes(bad)
        reader = b2nd.FileReader(path)
        for start, stop in (((0, 0), (8, 8)), ((3, 5), (56, 64)), ((0, 0), (64, 56))):
            want = IMAGE[start[0]:stop[0], start[1]:stop[1]]
            for _ in range(2):
                assert np.array_equal(b2nd.decode_slice(bad, start, stop), want)
                assert np.array_equal(reader.read_slice(start, stop), want)
        for start in ((63, 63), (0, 0)):
            for _ in range(2):
                with pytest.raises(b2nd.B2ndError, match="plugin"):
                    b2nd.decode_slice(bad, start, (64, 64))
                with pytest.raises(b2nd.B2ndError, match="plugin"):
                    reader.read_slice(start, (64, 64))
        reader.close()


@pytest.mark.parametrize("at, value", [
    (3, 4),             # items of 4 bytes: chunk n's offset is then not item n
    (21, 3),            # a delta filter: a block alone decodes to other values
    (30, 1),            # blocks of several sizes
    (31, 0x40),         # "never written"
    (31, 0x20),         # NaN
    (31, 0x08),         # a chunk whose blocks are elsewhere
])
def test_an_index_with_more_than_one_reading_is_refused(tmp_path, at, value):
    frame = bytearray(frame_of(IMAGE, (8, 8)))
    frame[index_of(frame)[1] + at] = value
    frame = bytes(frame)
    (tmp_path / "x.b2nd").write_bytes(frame)
    for call in (lambda: b2nd.inspect(frame), lambda: b2nd.decode(frame),
                 lambda: b2nd.decode_slice(frame, (0, 0), (4, 4)),
                 lambda: b2nd.FileReader(tmp_path / "x.b2nd")):
        with pytest.raises(b2nd.B2ndError):
            call()


@pytest.mark.parametrize("chunkshape", [None, (8, 8), (64, 1)])
def test_frames_in_memory_in_a_file_and_in_a_folder(tmp_path, chunkshape):
    empty = np.zeros((4, 0), "u2")
    assert b2nd.decode(b2nd.encode(empty)).shape == (4, 0)
    for image in (IMAGE, np.zeros_like(IMAGE), np.full_like(IMAGE, 7)):
        frame = frame_of(image, chunkshape)
        path = tmp_path / "x.b2nd"
        path.write_bytes(frame)
        assert np.array_equal(b2nd.decode(frame), image)
        assert np.array_equal(b2nd.FileReader(path).read_slice((1, 2), (60, 63)), image[1:60, 2:63])
    as_folder(b2nd.encode(IMAGE, compressor="lz4"), tmp_path / "folder")
    assert np.array_equal(b2nd.FileReader(tmp_path / "folder").read_slice((0, 0), (64, 64)), IMAGE)


def test_compiled_in_codecs_and_filters_are_read():
    writer = pytest.importorskip("blosc2")
    codec, filters = writer.Codec, writer.Filter
    smooth = (np.add.outer(np.arange(64.), np.arange(64.)) / 7).astype("f4")
    cases = [(IMAGE, dict(codec=c)) for c in (
        codec.BLOSCLZ, codec.LZ4, codec.LZ4HC, codec.ZLIB, codec.ZSTD)]
    plain = dict(filters=[filters.NOFILTER], filters_meta=[0], splitmode=writer.SplitMode.NEVER_SPLIT)
    cases += [(IMAGE.astype("u1"), dict(codec=codec.NDLZ, codec_meta=4, **plain))]
    cases += [(smooth, dict(codec=c, codec_meta=meta, **plain)) for c, meta in (
        (codec.ZFP_ACC, 0), (codec.ZFP_PREC, 24), (codec.ZFP_RATE, 40))]
    cases += [(smooth, dict(codec=codec.ZSTD, filters=[f], filters_meta=[meta])) for f, meta in (
        (filters.SHUFFLE, 0), (filters.BITSHUFFLE, 0), (filters.DELTA, 0), (filters.TRUNC_PREC, 16),
        (filters.NDCELL, 4), (filters.NDMEAN, 4), (filters.BYTEDELTA, 4))]
    for image, options in cases:
        array = writer.asarray(image, chunks=(16, 16), blocks=(16, 16), cparams=options)
        assert np.array_equal(b2nd.decode(array.to_cframe()), array[:]), options
