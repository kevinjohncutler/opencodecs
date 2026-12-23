"""Names inside a file must not choose what code runs or which files are read.

Each test builds a small file whose metadata names something it should not
reach, and checks for a clean error and that nothing was run or read.
"""

from __future__ import annotations

import json
import pickle
import struct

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


@pytest.mark.parametrize("name", ["../secret.bin", "absolute", "C:\\secret.bin",
                                  "\\\\host\\share\\secret.bin"])
def test_ndtiff_index_cannot_name_other_files(tmp_path, name):
    from opencodecs._ndtiff import NDTiffDataset

    (tmp_path / "secret.bin").write_bytes(CANARY)
    if name == "absolute":
        name = str(tmp_path / "secret.bin")
    folder = tmp_path / "acquisition"
    folder.mkdir()
    axes, stack = b'{"z": 0}', name.encode()
    index = (struct.pack("<I", len(axes)) + axes
             + struct.pack("<I", len(stack)) + stack
             + struct.pack("<8I", 0, 8, 8, 0, 0, 0, 0, 0))
    (folder / "NDTiff.index").write_bytes(index)
    asked = []
    for options in ({"path": folder},
                    {"index_bytes": index, "data_source_factory": asked.append}):
        with NDTiffDataset(**options) as dataset:
            with pytest.raises(ValueError, match="outside its own folder"):
                dataset.read_frame(z=0)
    assert not asked


@pytest.mark.parametrize("absolute", [False, True])
def test_nrrd_header_cannot_name_other_files(tmp_path, absolute):
    from opencodecs._nrrd import NrrdError

    (tmp_path / "secret.bin").write_bytes(CANARY)
    name = str(tmp_path / "secret.bin") if absolute else "../secret.bin"
    header = tmp_path / "scan" / "a.nhdr"
    header.parent.mkdir()
    header.write_text("NRRD0004\ntype: uint8\ndimension: 1\nsizes: 64\n"
                      f"encoding: raw\ndata file: {name}\n\n", newline="\n")
    codec = oc.get_codec("nrrd")
    with pytest.raises(NrrdError, match="allow_external"):
        codec.decode(header)
    with codec.open(header) as reader:
        with pytest.raises(NrrdError, match="allow_external"):
            reader.asarray()
    assert codec.decode(header, allow_external=True).tobytes() == CANARY


def test_nrrd_slices_cannot_come_from_other_files(tmp_path):
    from opencodecs._nrrd import NrrdError

    (tmp_path / "secret.bin").write_bytes(CANARY)
    header = tmp_path / "scan" / "a.nhdr"
    header.parent.mkdir()
    header.write_text("NRRD0004\ntype: uint8\ndimension: 3\nsizes: 4 4 4\n"
                      "encoding: raw\ndata file: ../secret.bin\n\n", newline="\n")
    codec = oc.get_codec("nrrd")
    with codec.open(header) as reader:
        for read in (lambda: reader[1], lambda: list(reader.iter_frames())):
            with pytest.raises(NrrdError, match="allow_external"):
                read()
    with codec.open(header, allow_external=True) as reader:
        assert reader[1].tobytes() == CANARY[16:32]


def test_nrrd_opened_by_a_relative_path_stays_in_its_folder(tmp_path, monkeypatch):
    # Windows normalizes "./C:/secret.bin" to the absolute "C:/secret.bin".
    from opencodecs._nrrd import NrrdError

    (tmp_path / "secret.bin").write_bytes(CANARY)
    (tmp_path / "scan").mkdir()
    monkeypatch.chdir(tmp_path / "scan")
    with open("a.nhdr", "w", newline="\n") as f:
        f.write("NRRD0004\ntype: uint8\ndimension: 1\nsizes: 64\nencoding: raw\n"
                f"data file: ./{tmp_path / 'secret.bin'}\n\n")
    with pytest.raises(NrrdError):
        oc.get_codec("nrrd").decode("a.nhdr")


def test_nrrd_data_below_the_header_still_reads(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.raw").write_bytes(CANARY)
    (tmp_path / "a.nhdr").write_text(
        "NRRD0004\ntype: uint8\ndimension: 1\nsizes: 64\nencoding: raw\n"
        "data file: ./raw/a.raw\n\n", newline="\n")
    assert oc.get_codec("nrrd").decode(tmp_path / "a.nhdr").tobytes() == CANARY
