"""Names inside a file must not choose what code runs or which files are read.

Each test builds a small file whose metadata names something it should not
reach, and checks for a clean error and that nothing was run or read.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest

import opencodecs as oc
from _range_http_server import range_http_server
from opencodecs._omezarr import OmeZarrArray, OmeZarrPyramidDataset, _HttpStore

#: What the files outside the dataset hold; no read may return it.
CANARY = bytes(range(100, 164))
EVERYTHING = (slice(None), slice(None))


class _Touch:
    """Creates a file when it is unpickled."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return open, (self.path, "w")


def _zarr2(root, chunk, **metadata):
    root.mkdir(parents=True)
    (root / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": [8, 8], "chunks": [8, 8], "dtype": "|u1",
        "compressor": None, "filters": None, "order": "C", "fill_value": 0,
        **metadata}))
    (root / "0.0").write_bytes(chunk)
    return root


def _zarr3(root, chunk, codecs, separator="/"):
    (root / "c" / "0").mkdir(parents=True)
    (root / "c" / "0" / "0").write_bytes(chunk)
    (root / "zarr.json").write_text(json.dumps({
        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
        "data_type": "uint8", "fill_value": 0, "codecs": codecs,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
        "chunk_key_encoding": {"name": "default",
                               "configuration": {"separator": separator}}}))
    return root


@pytest.fixture
def lenient_pickle(monkeypatch):
    """numcodecs' pickle codec as 0.17.0, which does not refuse by itself, has it."""
    pickles = pytest.importorskip("numcodecs.pickles")
    monkeypatch.setattr(pickles, "ALLOW_UNSAFE_PICKLE_DECODE", True, raising=False)


@pytest.mark.parametrize("where", ["compressor", "v3 name", "v3 id"])
def test_zarr_does_not_unpickle(tmp_path, lenient_pickle, where):
    marker = tmp_path / "marker"
    chunk = pickle.dumps(_Touch(marker))
    root = tmp_path / "a.zarr"
    if where == "compressor":
        _zarr2(root, chunk, compressor={"id": "pickle"})
    else:
        codec = ({"name": "pickle"} if where == "v3 name" else
                 {"name": "zlib", "configuration": {"id": "pickle"}})
        _zarr3(root, chunk, [{"name": "bytes"}, codec])
    with pytest.raises(ValueError, match="allow_codecs"):
        OmeZarrArray(root).read_region(EVERYTHING)
    assert not marker.exists()


def _zarr_of_16_chunks(root, layout, codec, chunk):
    """A 32 by 32 array in 16 equal chunks, each ``chunk`` compressed with zstd,
    whose metadata lists ``codec`` before zstd. None lists zstd alone."""
    chunk = oc.get_codec("zstd").encode(chunk)
    root.mkdir()
    common = {"shape": [32, 32], "fill_value": 0}
    chain = [{"name": "bytes"}, *([codec] if codec else []), {"name": "zstd"}]
    grid = [8, 8]
    if layout == "v3 sharded":
        grid = [32, 32]
        chain = [{"name": "sharding_indexed", "configuration": {
            "chunk_shape": [8, 8], "codecs": chain, "index_codecs": [{"name": "bytes"}]}}]
        index = np.array([(i * len(chunk), len(chunk)) for i in range(16)], "<u8")
        (root / "c" / "0").mkdir(parents=True)
        (root / "c" / "0" / "0").write_bytes(chunk * 16 + index.tobytes())
    else:
        for y in range(4):
            (root / "c" / str(y)).mkdir(parents=True)
            for x in range(4):
                (root / "c" / str(y) / str(x)).write_bytes(chunk)
    (root / "zarr.json").write_text(json.dumps({
        **common, "zarr_format": 3, "node_type": "array", "data_type": "uint8", "codecs": chain,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": grid}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}}}))


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("layout", ["v3", "v3 sharded"])
def test_zarr_does_not_unpickle_in_batched_reads(tmp_path, lenient_pickle, layout, remote):
    """Many chunks at once take other paths than one: in batches from a local
    folder, and in planned requests from a server."""
    marker = tmp_path / "marker"
    pixels = np.arange(64, dtype=np.uint8).reshape(8, 8)
    _zarr_of_16_chunks(tmp_path / "plain.zarr", layout, None, pixels.tobytes())
    _zarr_of_16_chunks(tmp_path / "named.zarr", layout, {"name": "pickle"}, pickle.dumps(_Touch(marker)))
    with range_http_server(tmp_path) as (url, _):
        def open_array(name):
            # One worker: the test server answers one connection at a time.
            return (OmeZarrArray(store=_HttpStore(f"{url}/{name}"), num_workers=1)
                    if remote else OmeZarrArray(tmp_path / name))

        plain = open_array("plain.zarr")
        np.testing.assert_array_equal(plain.read_region(EVERYTHING), np.tile(pixels, (4, 4)))
        assert plain._batch_ok() is not remote
        for region in EVERYTHING, (slice(0, 8), slice(0, 8)):
            with pytest.raises(ValueError, match="allow_codecs"):
                open_array("named.zarr").read_region(region)
    assert not marker.exists()


def test_zarr_codec_plugins_need_the_keyword(tmp_path):
    numcodecs = pytest.importorskip("numcodecs")

    class Inverted(numcodecs.abc.Codec):
        codec_id = "opencodecs-test-inverted"

        def encode(self, buf):
            return bytes(255 - b for b in bytes(buf))

        decode = encode

    numcodecs.register_codec(Inverted)
    want = np.arange(64, dtype=np.uint8).reshape(8, 8)
    root = tmp_path / "g.zarr"
    root.mkdir()
    (root / ".zgroup").write_text('{"zarr_format": 2}')
    (root / ".zattrs").write_text(json.dumps(
        {"multiscales": [{"datasets": [{"path": "0"}]}]}))
    _zarr2(root / "0", Inverted().encode(want), compressor={"id": Inverted.codec_id})
    with pytest.raises(ValueError, match="allow_codecs"):
        OmeZarrPyramidDataset(root).read_region(0)
    for allow in (Inverted.codec_id, (Inverted.codec_id,)):
        got = OmeZarrPyramidDataset(root, allow_codecs=allow).read_region(0)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", ["|O", "O,i4"])
def test_zarr_refuses_object_arrays(tmp_path, dtype):
    root = _zarr2(tmp_path / "a.zarr", bytes(1024), dtype=dtype)
    with pytest.raises(ValueError, match="Python objects"):
        OmeZarrArray(root)


@pytest.mark.parametrize("version", [2, 3])
def test_zarr_separator_cannot_leave_the_array(tmp_path, version):
    side = tmp_path / "side"
    side.mkdir()
    (side / "0").write_bytes(CANARY)
    root = tmp_path / "a.zarr"
    if version == 2:
        _zarr2(root, CANARY, dimension_separator="/../../side/")
        (root / "0").mkdir()
    else:
        _zarr3(root, CANARY, [{"name": "bytes"}], separator="/../../side/")
    with pytest.raises(ValueError, match="separator"):
        OmeZarrArray(root)


class _DictStore(dict):
    supports_range = False


@pytest.mark.parametrize("path", ["../other", "a/../../other", "..\\other",
                                  "C:/other", "C:other", 3])
def test_ome_zarr_level_cannot_leave_the_group(tmp_path, path):
    _zarr2(tmp_path / "other", CANARY)
    group = tmp_path / "g.zarr"
    (group / "a").mkdir(parents=True)
    attrs = json.dumps({"multiscales": [{"datasets": [{"path": path}]}]})
    (group / ".zgroup").write_text('{"zarr_format": 2}')
    (group / ".zattrs").write_text(attrs)
    store = _DictStore({".zgroup": b'{"zarr_format": 2}', ".zattrs": attrs.encode()})
    for source in ({"path": group}, {"store": store}):
        with pytest.raises(ValueError, match="outside its own folder"):
            OmeZarrPyramidDataset(**source)


def test_ome_zarr_level_paths_start_at_the_group(tmp_path):
    """A leading slash means the group, not the root of the disk."""
    _zarr2(tmp_path / "other", CANARY)
    group = tmp_path / "g.zarr"
    want = np.arange(64, dtype=np.uint8).reshape(8, 8)
    _zarr2(group / "scale" / "0", want.tobytes())
    (group / ".zgroup").write_text('{"zarr_format": 2}')
    for path in ("scale/0", "/scale/0"):
        (group / ".zattrs").write_text(json.dumps(
            {"multiscales": [{"datasets": [{"path": path}]}]}))
        np.testing.assert_array_equal(OmeZarrPyramidDataset(group).read_region(0), want)
    (group / ".zattrs").write_text(json.dumps(
        {"multiscales": [{"datasets": [{"path": str(tmp_path / "other")}]}]}))
    with pytest.raises((ValueError, FileNotFoundError)):
        OmeZarrPyramidDataset(group)


@pytest.mark.parametrize("name", ["./C:/x/secret.bin", ".\\C:\\x", "raw/C:secret.bin"])
def test_a_drive_letter_counts_in_any_part_of_a_name(name):
    from opencodecs.core.references import name_inside

    with pytest.raises(ValueError, match="outside its own folder"):
        name_inside(name, "x")
    assert name_inside("raw/12:30.bin", "x") == "raw/12:30.bin"
