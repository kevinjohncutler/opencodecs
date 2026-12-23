"""Names inside a file must not choose what code runs or which files are read.

Each test builds a small file whose metadata names something it should not
reach, and checks for a clean error and that nothing was run or read.
"""

from __future__ import annotations

import http.server
import json
import os
import pickle
import struct
import subprocess
import sys
import threading
import urllib.request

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


# --- HDF5: links, virtual datasets, and external storage -----------------

@pytest.fixture
def h5_files(tmp_path, monkeypatch):
    """scan/main.h5, whose datasets take their samples from other files."""
    h5py = pytest.importorskip("h5py")
    scan, cwd = tmp_path / "scan", tmp_path / "cwd"
    (scan / "sub").mkdir(parents=True)
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    data = np.frombuffer(CANARY, np.uint8)
    (tmp_path / "secret.bin").write_bytes(CANARY)
    (cwd / "local.bin").write_bytes(CANARY)
    for path in (tmp_path / "far.h5", scan / "near.h5", scan / "sub" / "near.h5",
                 cwd / "cwd.h5"):
        with h5py.File(path, "w") as f:
            f["d"] = data
    far = str(tmp_path / "far.h5")
    with h5py.File(scan / "near.h5", "a") as f:
        f["on"] = h5py.ExternalLink(far, "/d")
        f.create_dataset("raw", (64,), "u1", external=[(str(tmp_path / "secret.bin"), 0, 64)])

    def view(f, name, source, dataset="d"):
        layout = h5py.VirtualLayout(shape=(64,), dtype="u1")
        layout[:] = h5py.VirtualSource(source, dataset, shape=(64,))
        f.create_virtual_dataset(name, layout, fillvalue=0)

    with h5py.File(scan / "main.h5", "w") as f:
        f["own"] = data
        view(f, "view own", ".", "own")
        view(f, "view near", "near.h5")
        view(f, "view sub", "sub/near.h5")
        view(f, "view missing", "gone.h5")
        view(f, "view far", far)
        view(f, "view parent", "../far.h5")
        view(f, "view cwd", "cwd.h5")
        view(f, "view near raw", "near.h5", "raw")
        view(f, "view near on", "near.h5", "on")
        f.create_dataset("raw", (64,), "u1", external=[(str(tmp_path / "secret.bin"), 0, 64)])
        f.create_dataset("raw cwd", (64,), "u1", external=[("local.bin", 0, 64)])
        view(f, "view own raw", ".", "raw")
        for name, target, dataset in (
                ("link near", "near.h5", "/d"), ("link far", far, "/d"),
                ("link parent", "../far.h5", "/d"), ("link cwd", "cwd.h5", "/d"),
                ("link near raw", "near.h5", "/raw"), ("link near on", "near.h5", "/on")):
            f[name] = h5py.ExternalLink(target, dataset)
    return scan / "main.h5"

_H5_OWN = ("own", "view own")

_H5_NEAR = ("view near", "view sub", "link near")

_H5_OUTSIDE = ("view far", "view parent", "view cwd", "view near raw", "view near on",
               "raw", "raw cwd", "view own raw", "link far", "link parent",
               "link cwd", "link near raw", "link near on")


def test_hdf5_reads_its_own_folder(h5_files):
    codec = oc.get_codec("hdf5")
    for name in _H5_OWN + _H5_NEAR:
        assert codec.decode(h5_files, dataset=name).tobytes() == CANARY, name
    assert not codec.decode(h5_files, dataset="view missing").any()
    for name in _H5_OWN:
        assert codec.decode(h5_files.read_bytes(), dataset=name).tobytes() == CANARY


@pytest.mark.parametrize("name", _H5_OUTSIDE)
def test_hdf5_does_not_read_other_files(h5_files, name):
    codec = oc.get_codec("hdf5")
    for _ in range(2):
        if name.startswith("link") and name != "link near raw":
            # HDF5 opens the other file to know anything about the dataset.
            with pytest.raises(ValueError, match="allow_external"):
                codec.open(h5_files, dataset=name)
            continue
        with codec.open(h5_files, dataset=name) as reader:
            for read in (reader.read, reader.read_parallel, lambda: reader[0]):
                with pytest.raises(ValueError, match="allow_external"):
                    read()
    if "raw" in name or "far" in name:
        assert codec.decode(h5_files, dataset=name,
                            allow_external=True).tobytes() == CANARY


def test_hdf5_reads_percent_signs_in_names_as_hdf5_does(tmp_path):
    """HDF5 reads "%%" in the names of a virtual dataset as "%", and "%b" as
    a number, so the dataset called "x%%y" is not the one it opens."""
    h5py = pytest.importorskip("h5py")
    secret = tmp_path / "secret.bin"
    secret.write_bytes(CANARY)
    data = np.frombuffer(CANARY, np.uint8)

    def view(f, name, source, dataset):
        layout = h5py.VirtualLayout(shape=(64,), dtype="u1")
        layout[:] = h5py.VirtualSource(source, dataset, shape=(64,))
        f.create_virtual_dataset(name, layout, fillvalue=0)

    def each(f, name, source, dataset):
        """A view of dataset0, dataset1, ..., one to a row."""
        unlimited = h5py.h5s.UNLIMITED
        rows = h5py.h5s.create_simple((1, 64), (unlimited, 64))
        rows.select_hyperslab((0, 0), (unlimited, 1), (1, 64), (1, 64))
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_virtual(rows, source, dataset, h5py.h5s.create_simple((64,)))
        space = h5py.h5s.create_simple((1, 64), (unlimited, 64))
        h5py.h5d.create(f.id, name, h5py.h5t.STD_U8LE, space, plist)

    folder = tmp_path / "scan"
    folder.mkdir()
    for name in ("main.h5", "near.h5", "50%.h5"):
        with h5py.File(folder / name, "w") as f:
            f["50%"] = data
            for raw in ("x%y", "d0"):
                f.create_dataset(raw, (64,), "u1", external=[(str(secret), 0, 64)])
            f["x%%y"] = f["d%b"] = np.zeros(64, "u1")
    with h5py.File(folder / "main.h5", "a") as f:
        for where, source in (("own", "."), ("near", "near.h5")):
            view(f, f"{where} plain", source, "50%%")
            view(f, f"{where} escaped", source, "x%%y")
            each(f, f"{where} each".encode(), source.encode(), b"d%b")
        view(f, "near file", "50%%.h5", "50%%")
        each(f, b"each file", b"near%b.h5", b"d0")
    codec, main = oc.get_codec("hdf5"), folder / "main.h5"
    for name in ("own plain", "near plain", "near file"):
        assert codec.decode(main, dataset=name).tobytes() == CANARY, name
    assert codec.decode(main.read_bytes(), dataset="own plain").tobytes() == CANARY
    for name in ("own escaped", "own each", "near escaped", "near each", "each file"):
        with pytest.raises(ValueError, match="allow_external"):
            codec.decode(main, dataset=name)
        with pytest.raises(ValueError, match="another file"):
            codec.decode(main.read_bytes(), dataset=name)
        if name != "each file":
            got = codec.decode(main, dataset=name, allow_external=True)
            assert got.tobytes() == CANARY, name


def test_hdf5_looks_beside_the_target_of_a_link_to_the_main_file(tmp_path):
    """HDF5 looks for the other file beside the name the main one was opened
    by, and then beside the file that this name is a symbolic link to."""
    h5py = pytest.importorskip("h5py")
    scan, links = tmp_path / "scan", tmp_path / "links"
    scan.mkdir()
    links.mkdir()
    (tmp_path / "secret.bin").write_bytes(CANARY)
    with h5py.File(scan / "near.h5", "w") as f:
        f["d"] = np.frombuffer(CANARY, np.uint8)
        f.create_dataset("raw", (64,), "u1",
                         external=[(str(tmp_path / "secret.bin"), 0, 64)])
    with h5py.File(scan / "main.h5", "w") as f:
        for dataset in ("d", "raw"):
            layout = h5py.VirtualLayout(shape=(64,), dtype="u1")
            layout[:] = h5py.VirtualSource("near.h5", dataset, shape=(64,))
            f.create_virtual_dataset(f"view {dataset}", layout, fillvalue=0)
            f[f"link {dataset}"] = h5py.ExternalLink("near.h5", dataset)
            f[f"moved {dataset}"] = h5py.ExternalLink("/gone/near.h5", dataset)
    try:
        (links / "main.h5").symlink_to(scan / "main.h5")
    except OSError:
        pytest.skip("this user cannot make symbolic links")
    codec = oc.get_codec("hdf5")
    for main in (scan / "main.h5", links / "main.h5"):
        for kind in ("view", "link", "moved"):
            try:
                with h5py.File(main, "r") as f:
                    found = f[f"{kind} d"][()].tobytes() == CANARY
            except (KeyError, OSError):
                found = False       # Windows has no such search
            assert found or os.name == "nt", (main, kind)
            if found:
                assert codec.decode(main, dataset=f"{kind} d").tobytes() == CANARY
                with pytest.raises(ValueError, match="allow_external"):
                    codec.decode(main, dataset=f"{kind} raw")


def test_hdf5_climbs_from_the_target_of_a_symbolic_link(tmp_path):
    """After a link to a folder, ".." is the folder above that one, except
    on Windows. The file beside the main one is only what the name looks
    like, and must not be the one that is checked."""
    h5py = pytest.importorskip("h5py")
    scan, away = tmp_path / "scan", tmp_path / "away"
    scan.mkdir()
    (away / "sub").mkdir(parents=True)
    try:
        (scan / "to").symlink_to(away / "sub", target_is_directory=True)
    except OSError:
        pytest.skip("this user cannot make symbolic links")
    own = np.zeros(64, np.uint8)
    for folder, data in ((scan, own), (away, np.frombuffer(CANARY, np.uint8))):
        with h5py.File(folder / "x.h5", "w") as f:
            f["d"] = data
    with h5py.File(scan / "main.h5", "w") as f:
        f["on"] = h5py.ExternalLink("to/../x.h5", "/d")
        f["plain"] = h5py.ExternalLink("x.h5", "/d")
    codec = oc.get_codec("hdf5")
    for main in (scan / "main.h5", scan / "to" / ".." / ".." / "scan" / "main.h5"):
        if main.exists():
            assert not codec.decode(main, dataset="plain").any()
        try:
            data = codec.decode(main, dataset="on")
        except (ValueError, OSError):
            continue
        assert not data.any()
    if os.path.samefile(scan / "to" / "..", away):
        with pytest.raises(ValueError, match="allow_external"):
            codec.decode(scan / "main.h5", dataset="on")
        data = codec.decode(scan / "main.h5", dataset="on", allow_external=True)
        assert data.tobytes() == CANARY


@pytest.mark.parametrize("allow", [False, True])
def test_hdf5_in_memory_reads_no_file(h5_files, allow):
    codec = oc.get_codec("hdf5")
    data = h5_files.read_bytes()
    for name in ("view near", "view far", "raw", "view own raw"):
        with pytest.raises(ValueError, match="another file"):
            codec.decode(data, dataset=name, allow_external=allow)


@pytest.mark.parametrize("host", ["\\\\127.0.0.1\\none\\x.h5", "//127.0.0.1/none/x.h5",
                                  "\\??\\UNC\\127.0.0.1\\none\\x.h5"])
def test_hdf5_does_not_contact_a_host_that_a_file_names(tmp_path, monkeypatch, host):
    # Windows signs in to a host to learn that a file there does not exist, so
    # these must be refused by name, not reported as missing.
    h5py = pytest.importorskip("h5py")
    monkeypatch.chdir(tmp_path)
    layout = h5py.VirtualLayout(shape=(4, 8), dtype="u1", maxshape=(None, 8))
    source = h5py.VirtualSource(host, "d", shape=(4, 8), maxshape=(None, 8))
    layout[0:h5py.h5s.UNLIMITED] = source[0:h5py.h5s.UNLIMITED]
    with h5py.File("a.h5", "w") as f:
        f["own"] = np.zeros((4, 8), "u1")
        f["link"] = h5py.ExternalLink(host, "/d")
        f["root"] = h5py.ExternalLink(host, "/")
        f["soft"] = h5py.SoftLink("/root/d")
        f.create_virtual_dataset("grows", layout)
    codec = oc.get_codec("hdf5")
    with codec.open("a.h5", dataset="own") as reader:
        assert sorted(reader.dataset_names) == ["grows", "own"]
        for name in ("link", "soft", "root/d", "grows"):
            with pytest.raises(ValueError, match="allow_external"):
                reader.select(name)
    with open("a.h5", "rb") as f:
        data = f.read()
    for name in ("link", "soft", "grows"):
        with pytest.raises(ValueError, match="another file"):
            codec.decode(data, dataset=name)

    with h5py.File("berkeley.emd", "w") as f:
        f.create_group("data").attrs["emd_group_type"] = 1
        f["data"]["data"] = h5py.ExternalLink(host, "/d")
    with h5py.File("velox.emd", "w") as f:
        f["Data"] = h5py.ExternalLink(host, "/Data")
    for name in ("berkeley.emd", "velox.emd"):
        with pytest.raises(Exception, match="allow_external"):
            oc.open(name)
    levels = "DataSet/ResolutionLevel 0"
    for name, group, link in (("a.ims", f"{levels}/TimePoint 0/Channel 0", "Data"),
                              ("b.ims", "DataSet", "ResolutionLevel 0")):
        with h5py.File(name, "w") as f:
            f.create_group(group)[link] = h5py.ExternalLink(host, "/x")
        with pytest.raises(Exception, match="allow_external"):
            with oc.open_pyramid(name) as pyramid:
                pyramid.read()


def test_hdf5_links_between_files_that_moved_together(tmp_path):
    # HDF5 looks beside the file for an absolute name that is gone.
    h5py = pytest.importorskip("h5py")
    data = np.frombuffer(CANARY, np.uint8)
    with h5py.File(tmp_path / "part.h5", "w") as f:
        f["d"] = data
    with h5py.File(tmp_path / "main.h5", "w") as f:
        f["own"] = data
        f["moved"] = h5py.ExternalLink(str(tmp_path / "gone" / "part.h5"), "/d")
        f["alias"] = h5py.SoftLink("moved")
        f["loop"] = h5py.SoftLink("/loop")
    codec = oc.get_codec("hdf5")
    with codec.open(tmp_path / "main.h5", dataset="moved") as first:
        for name in ("moved", "alias", "own"):    # while the linked file is open
            assert codec.decode(tmp_path / "main.h5", dataset=name).tobytes() == CANARY
        assert first.read().tobytes() == CANARY
        for name in ("loop", "missing"):
            with pytest.raises((KeyError, ValueError)):
                first.select(name)


def test_emd_and_imaris_do_not_read_other_files(tmp_path):
    h5py = pytest.importorskip("h5py")
    (tmp_path / "secret.bin").write_bytes(CANARY)
    outside = dict(shape=(1, 8, 8), dtype="u1",
                   external=[(str(tmp_path / "secret.bin"), 0, 64)])
    with h5py.File(tmp_path / "a.emd", "w") as f:
        group = f.create_group("data")
        group.attrs["emd_group_type"] = 1
        group.create_dataset("data", **outside)
    with h5py.File(tmp_path / "a.ims", "w") as f:
        f.create_group("DataSet/ResolutionLevel 0/TimePoint 0/Channel 0"
                       ).create_dataset("Data", **outside)
    codec = oc.get_codec("emd")
    with pytest.raises(Exception, match="allow_external"):
        codec.decode(tmp_path / "a.emd")
    assert codec.decode(tmp_path / "a.emd", allow_external=True).tobytes() == CANARY
    with oc.open_pyramid(tmp_path / "a.ims") as pyramid:
        for read in (pyramid.read, lambda: pyramid.read_region(0)):
            with pytest.raises(Exception, match="allow_external"):
                read()
    with oc.open_pyramid(tmp_path / "a.ims", allow_external=True) as pyramid:
        assert pyramid.read().tobytes() == CANARY


# --- servers -------------------------------------------------------------

@pytest.fixture
def two_servers():
    """``(moved, landed, seen)``: the first server redirects to the second."""
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append((self.server.server_port, self.headers.get("Authorization")))
            asked = self.headers.get("Range")
            if self.server is moved:
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{landed.server_port}/x")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206 if asked else 200)
            if asked:
                self.send_header("Content-Range", "bytes 0-1/2")
            self.send_header("Content-Length", "2")
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(b"[]")

        do_HEAD = do_GET

    moved, landed = (http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                     for _ in range(2))
    for server in (moved, landed):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    yield moved.server_port, landed.server_port, seen
    for server in (moved, landed):
        server.shutdown()
        server.server_close()


def _dicomweb(url, headers):
    from opencodecs._dicomweb import DicomwebClient
    return DicomwebClient(url, headers=headers).list_instances("1", "2") == []


def _whole_file(url, headers):
    from opencodecs._tiff_http import http_fetch_all
    return http_fetch_all(url + "/a", headers=headers) == b"[]"


#: Every request that carries a caller's headers and follows redirects.
_REQUESTS = {
    "dicomweb": _dicomweb,
    "whole file": _whole_file,
    "zarr get": lambda url, headers: _HttpStore(url, headers=headers)["a"] == b"[]",
    "zarr range": lambda url, headers: _HttpStore(url, headers=headers).read_range("a", 0, 2) == b"[]",
    "zarr exists": lambda url, headers: "a" in _HttpStore(url, headers=headers),
    "zarr size": lambda url, headers: _HttpStore(url, headers=headers).size_of("a") == 2,
}


@pytest.mark.parametrize("request_", _REQUESTS.values(), ids=_REQUESTS)
def test_credentials_stay_with_their_server(two_servers, request_):
    moved, landed, seen = two_servers
    headers = {"Authorization": "Bearer secret", "X-Api-Key": "secret"}
    assert request_(f"http://127.0.0.1:{moved}", headers)
    assert seen == [(moved, "Bearer secret"), (landed, None)]
    seen.clear()
    assert request_(f"http://127.0.0.1:{landed}", headers)
    assert seen == [(landed, "Bearer secret")]


def test_only_request_headers_follow_a_redirect():
    from opencodecs.core.http_open import _Redirects

    request = urllib.request.Request("https://a.example/x", headers={
        "Authorization": "s", "Cookie": "s", "X-Api-Key": "s", "Range": "bytes=0-1"})
    move = lambda request, url: _Redirects().redirect_request(request, None, 302, "", {}, url)
    assert set(move(request, "https://a.example/y").headers) == set(request.headers)
    for url in ("https://b.example/x", "https://a.example:8443/x", "http://a.example/x"):
        away = move(request, url)
        assert set(away.headers) == {"Range"}
        assert set(move(away, "https://a.example/y").headers) == {"Range"}


def _n5(url):
    from opencodecs._n5 import N5Array
    N5Array(url)


def _ndtiff(url):
    from opencodecs._ndtiff import NDTiffDataset
    NDTiffDataset.from_http(url)


@pytest.mark.parametrize("scope", ["loopback", "link-local"])
def test_redirect_to_a_local_service_is_refused(two_servers, monkeypatch, scope):
    from opencodecs.core import http_open

    moved, landed, seen = two_servers
    where = {moved: None, landed: scope}
    monkeypatch.setattr(http_open, "_local_scope",
                        lambda sock: where[sock.getpeername()[1]])
    url = f"http://127.0.0.1:{moved}"
    for read in (*(lambda url, f=f: f(url, {}) for f in _REQUESTS.values()), _n5, _ndtiff):
        with pytest.raises(http_open.RedirectError, match=scope):
            read(url)
    assert {port for port, _ in seen} == {moved}
    with http_open.open_url(f"http://127.0.0.1:{landed}/a") as response:
        assert response.read() == b"[]"         # asked for by name
    where[moved] = scope
    with http_open.open_url(url) as response:
        assert response.read() == b"[]"


def test_a_remote_server_cannot_redirect_back_to_a_local_one(monkeypatch):
    """The caller asked a local server, which handed over to a remote one."""
    from opencodecs.core import http_open

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append(self.path)
            to = {"/start": f"http://127.0.0.1:{remote.server_port}/away",
                  "/away": f"http://127.0.0.1:{local.server_port}/back"}.get(self.path)
            self.send_response(302 if to else 200)
            if to:
                self.send_header("Location", to)
            self.send_header("Content-Length", "0" if to else "2")
            self.end_headers()
            self.wfile.write(b"" if to else b"[]")

    local, remote = servers = [
        http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) for _ in range(2)]
    for server in servers:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
    where = {local.server_port: "loopback", remote.server_port: None}
    monkeypatch.setattr(http_open, "_local_scope",
                        lambda sock: where[sock.getpeername()[1]])
    url = f"http://127.0.0.1:{local.server_port}"
    try:
        with pytest.raises(http_open.RedirectError, match="loopback"):
            http_open.open_url(url + "/start")
        assert seen == ["/start", "/away"]
        with http_open.open_url(url + "/back") as response:
            assert response.read() == b"[]"
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


@pytest.mark.parametrize("address, scope", [
    ("127.0.0.1", "loopback"), ("::1", "loopback"), ("::ffff:127.0.0.1", "loopback"),
    ("169.254.169.254", "link-local"), ("fe80::1%en0", "link-local"),
    ("100.100.100.200", "metadata"), ("168.63.129.16", "metadata"),
    ("fd00:ec2::254", "metadata"), ("fd20:ce::254", "metadata"),
    ("192.0.2.1", None), ("10.0.0.1", None), ("2001:db8::1", None)])
def test_local_scope(address, scope):
    from opencodecs.core.http_open import _local_scope

    class Socket:
        def getpeername(self):
            return address, 80

    assert _local_scope(Socket()) == scope


def test_only_http_urls_are_opened(tmp_path):
    from opencodecs._dicomweb import DicomwebClient
    from opencodecs._tiff_http import http_fetch_all

    target = tmp_path / "studies" / "1" / "series" / "2" / "instances"
    target.parent.mkdir(parents=True)
    target.write_text("[]")
    with pytest.raises(ValueError, match="http"):
        DicomwebClient(tmp_path.as_uri()).list_instances("1", "2")
    with pytest.raises(ValueError, match="http"):
        http_fetch_all(target.as_uri())


# --- libraries -----------------------------------------------------------

@pytest.mark.parametrize("found", ["liblcms2.dylib", "liblcms2.so.2", "lcms2.dll"])
def test_cms_ignores_a_library_in_the_current_directory(tmp_path, monkeypatch, found):
    from opencodecs import _cms_codec as cms

    monkeypatch.chdir(tmp_path)
    (tmp_path / found).write_bytes(b"not the installed library")
    loaded = []

    def load(name, *args, **kwargs):
        loaded.append(name)
        raise OSError(f"{name} not loaded by this test")

    monkeypatch.setattr(cms, "_LCMS2", None)
    monkeypatch.setattr(cms, "_LCMS2_ERROR", None)
    monkeypatch.setattr(cms.ctypes, "CDLL", load)
    monkeypatch.setattr(cms.ctypes.util, "find_library", lambda name: found)
    with pytest.raises(ImportError):
        cms._load_lcms2()
    assert loaded and found not in loaded


@pytest.mark.skipif(not os.path.splitdrive(os.getcwd())[0], reason="needs drive letters")
def test_libraries_are_not_loaded_from_the_current_drive(tmp_path, monkeypatch):
    """A path that is absolute on macOS lacks the drive letter on Windows, which
    looks for it on the current drive: a stick or a share that holds the data."""
    from opencodecs import _cms_codec as cms
    from opencodecs.backends import BackendUnavailable, _imageio

    monkeypatch.chdir(tmp_path)
    (tmp_path / "lib.dll").write_bytes(b"not the installed library")
    without_drive = os.path.splitdrive(tmp_path / "lib.dll")[1]
    assert os.path.exists(without_drive)
    loaded = []

    def load(name, *args, **kwargs):
        loaded.append(name)
        raise OSError(f"{name} not loaded by this test")

    monkeypatch.setattr(cms, "_LCMS2", None)
    monkeypatch.setattr(cms, "_LCMS2_ERROR", None)
    monkeypatch.setattr(cms.ctypes, "CDLL", load)
    monkeypatch.setattr(cms.ctypes.util, "find_library", lambda name: without_drive)
    with pytest.raises(ImportError):
        cms._load_lcms2()
    assert loaded and without_drive not in loaded
    loaded.clear()
    with pytest.raises(BackendUnavailable):
        _imageio.load()
    assert not loaded


@pytest.mark.skipif(os.name != "nt", reason="the folder is the system's elsewhere")
@pytest.mark.parametrize("chosen", [None, "C:\\\\my-plugins"])
def test_libheif_does_not_load_plugins_of_its_build_machine(chosen):
    """conda-forge's libheif loads every DLL in D:/bld/.../lib/libheif."""
    pytest.importorskip("opencodecs.codecs._heif")
    env = {k: v for k, v in os.environ.items() if k != "LIBHEIF_PLUGIN_PATH"}
    if chosen:
        env["LIBHEIF_PLUGIN_PATH"] = chosen
    done = subprocess.run([sys.executable, "-c", """
import os
names, put = [], os.putenv
def putenv(name, value):
    names.append((name, value))
    put(name, value)
os.putenv = putenv
from opencodecs.codecs import _heif
try:
    _heif.frame_count(b"no file")
except _heif.HeifError:
    pass
folder = [v for k, v in names if k == "LIBHEIF_PLUGIN_PATH"]
print(folder and not os.path.exists(folder[0]), os.environ.get("LIBHEIF_PLUGIN_PATH"))
"""], env=env, capture_output=True, text=True, timeout=120)
    assert done.stdout.split() == (["[]", chosen] if chosen else ["True", "None"]), done.stderr


# --- the extension loader ------------------------------------------------

def test_only_a_checkout_loads_extensions_from_build(tmp_path, monkeypatch):
    from opencodecs import codecs

    for package, expected in ((tmp_path / "target" / "opencodecs" / "codecs", 0),
                              (tmp_path / "src" / "opencodecs" / "codecs", 1)):
        package.mkdir(parents=True)
        (tmp_path / "build" / "lib.any" / "opencodecs" / "codecs").mkdir(
            parents=True, exist_ok=True)
        monkeypatch.setattr(codecs, "_THIS_DIR", package)
        assert len(codecs._build_lib_search_paths()) == expected


def test_cached_extension_appears_whole(tmp_path, monkeypatch):
    import shutil

    from opencodecs import codecs

    source = tmp_path / "_x.so"
    source.write_bytes(CANARY)
    cached = tmp_path / "cache" / "1_64" / "_x.so"

    def interrupted(src, dst):
        with open(dst, "wb") as f:
            f.write(CANARY[:9])
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", interrupted)
        with pytest.raises(KeyboardInterrupt):
            codecs._copy_off_remote(source, cached)
    assert list(cached.parent.iterdir()) == []
    codecs._copy_off_remote(source, cached)
    assert cached.read_bytes() == CANARY
    assert list(cached.parent.iterdir()) == [cached]
