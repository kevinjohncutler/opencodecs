"""Shared plumbing for the HDF5-backed readers (hdf5, emd, imaris).

Source normalization and checked chunk reconstruction are shared so that
HDF5, EMD, and Imaris readers apply the same selection and filter rules.
"""

from __future__ import annotations

import io
import os
from typing import Any

from .core.references import name_inside


def h5_source(src: Any) -> Any:
    """What h5py can open, from what a codec is handed.

    An http(s) URL becomes a range-reading file-like, so h5py fetches
    only the chunks a slice touches.

    h5py takes a path or a file-like object but not raw bytes: given
    those it treats them as a filename and raises FileNotFoundError
    with the binary printed as the name, which reads like a missing
    file rather than an unsupported argument. Since it does accept a
    file-like, wrapping is both the clearer error and the working one.

    It really does accept one -- verified against h5py 3.16 with both
    BytesIO and an open file. The HDF5 codec used to write bytes to a
    temporary file instead, on the stated grounds that "h5py needs a
    real file handle for the most common access patterns", which was
    not true and cost a full copy of every in-memory source.
    """
    if isinstance(src, str) and src.startswith(("http://", "https://")):
        # h5py drives its reads through the file-like, so an HDF5 over
        # HTTP fetches the chunks a slice touches and nothing else.
        # _hdf5_http has had this since before EMD and Imaris existed;
        # they just never reached it, because each opened h5py itself.
        from ._hdf5_http import _HTTPFileLike
        from ._tiff_http import HTTPDataSource
        return _HTTPFileLike(HTTPDataSource(src))
    if isinstance(src, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(src))
    return src


__all__ = ["h5_source", "read_h5_dataset"]


class ExternalData:
    """Keeps an HDF5 file from passing off other files as its own data.

    A dataset can be a link into another HDF5 file, a view of datasets in
    other files (virtual), or a range of bytes of any file at all (external
    storage), each under a name the file chose. Acquisition software writes
    links and virtual datasets for files beside the main one, so those are
    followed. Anything else raises ``error`` unless the caller passed
    ``allow_external=True``, and so does external storage, whose names HDF5
    looks up in the current directory.

    An HDF5 file read from memory or a URL has no folder, so nothing it
    names is followed; HDF5 crashes on virtual datasets there.

    Readers reach every object through :meth:`get`, which looks at the names
    before HDF5 opens the files. Refusing the samples afterwards is too late:
    on Windows, opening a file of another host signs in to that host.
    """

    def __init__(self, h5, allow: bool, what: str,
                 error: type[Exception] = ValueError):
        self._on_disk = h5.driver != "fileobj"
        self._allow = allow and self._on_disk
        self._fileno = _object_key(h5["/"])[0]
        self._what, self._error = what, error
        self._passed: set = set()
        self._folders = ()
        if self._on_disk:
            here = os.path.dirname(_located(h5.filename))
            self._folders = (here, os.path.realpath(here),
                             os.path.dirname(os.path.realpath(h5.filename)))

    def check(self, dataset):
        """``dataset``, once its samples are known to be the file's own."""
        if not self._allow:
            key = _object_key(dataset)
            if key not in self._passed:
                self._visit(dataset, set())
                self._passed.add(key)
        return dataset

    def get(self, group, path):
        """``group[path]``, or None where that is missing or a broken link."""
        import h5py

        if not self._allow:
            key = _object_key(group), path
            if key not in self._passed:
                self._follow(group, path, [])
                self._passed.add(key)
        found = group.get(path)
        if isinstance(found, h5py.Dataset) and _grows(found):
            self.check(found)
        return found

    def _follow(self, group, path, links):
        """Raise ``error`` if a link on the way from ``group`` to ``path``
        leads to a file outside this one's folder. ``links`` collects the
        links seen, of which HDF5 follows 16 at most."""
        import h5py

        node = group.file["/"] if path.startswith("/") else group
        for part in path.split("/"):
            if part in ("", "."):
                continue
            name = part.encode("utf-8", "surrogateescape")
            if not isinstance(node, h5py.Group) or not node.id.links.exists(name):
                return
            kind = node.id.links.get_info(name).type
            if kind != h5py.h5l.TYPE_HARD:
                links.append(part)
                if len(links) > 16:
                    raise self._error(f"{self._what}: too many links to {path!r}")
                target = node.id.links.get_val(name)
                if kind == h5py.h5l.TYPE_SOFT:
                    self._follow(node, target.decode("utf-8", "surrogateescape"),
                                 links)
                else:
                    self._leave(node, part, os.fsdecode(target[0]),
                                target[1].decode("utf-8", "surrogateescape"), links)
            node = node.get(part)

    def _leave(self, group, link, name, target, links):
        """:meth:`_follow` for a link to ``target`` in the file ``name``."""
        import h5py
        from h5py import h5f, h5p

        what = f"{group.name.rstrip('/')}/{link}"
        # A name that starts so can be another host's, or a device.
        if not self._on_disk or name.replace("\\", "/").startswith(("//", "/??/")):
            self._refuse(what, name)
        path = self._find(what, group.file.filename, name)
        if path is None and (os.path.isabs(name) or os.path.splitdrive(name)[0]
                             or name.startswith(("/", os.sep))):
            # HDF5 looks for the last part of an absolute name it cannot find.
            path = self._find(what, group.file.filename, os.path.basename(name))
        if path is not None:
            # As HDF5 opens the file of a link; two ways at once are an error.
            weak = h5p.create(h5p.FILE_ACCESS)
            weak.set_fclose_degree(h5f.CLOSE_WEAK)
            with h5py.File(h5f.open(os.fsencode(path), h5f.ACC_RDONLY, weak)) as other:
                self._follow(other, target, links)

    def _find(self, what, file, name):
        """The path at which HDF5 finds ``name``, which ``file`` refers to,
        or None. Raises ``error`` if that is outside this file's folder.

        HDF5 looks beside the file, in the current directory, and then beside
        the target of a symbolic link that the file was opened through.
        """
        for folder in (os.path.dirname(_located(file)), "",
                       os.path.dirname(os.path.realpath(file))):
            path = _located(os.path.join(folder, name))
            if os.path.exists(path):
                if not self._inside(os.path.dirname(path)):
                    self._refuse(what, name)
                return path
        return None

    def _inside(self, folder):
        return any(folder == own or folder.startswith(os.path.join(own, ""))
                   for own in self._folders)

    def _refuse(self, what, name):
        hint = ("pass allow_external=True if you trust it" if self._on_disk else
                "a file that is not opened by its path cannot do that")
        raise self._error(
            f"{self._what}: {what!r} takes its data from another file, "
            f"{name!r}; {hint}")

    def _visit(self, dataset, seen):
        import h5py

        if not isinstance(dataset, h5py.Dataset):
            return
        home = None
        if self._on_disk:
            where = _located(dataset.file.filename)
            home = os.path.dirname(where)
            if not self._inside(home):
                self._refuse(dataset.name, where)
        elif _object_key(dataset)[0] != self._fileno:
            self._refuse(dataset.name, dataset.file.filename)
        key = (home and where, dataset.name)
        if key in seen:
            return
        seen.add(key)
        for name, _offset, _size in dataset.external or ():
            self._refuse(dataset.name, name)
        if not dataset.is_virtual:
            return
        for name, source in sorted({(part.file_name, part.dset_name)
                                    for part in dataset.virtual_sources()}):
            # In both names HDF5 reads "%%" as "%", and expands "%b" to any
            # number of names. What is looked up here must be what it opens.
            for text in (name, source):
                if "%" in text.replace("%%", ""):
                    self._refuse(dataset.name, text)
            name, source = name.replace("%%", "%"), source.replace("%%", "%")
            if name == ".":
                self._visit(self.get(dataset.file, source), seen)
                continue
            if home is None:
                self._refuse(dataset.name, name)
            name_inside(name, self._what, self._error,
                        "; pass allow_external=True if you trust it")
            path = self._find(dataset.name, where, name)
            if path is not None:
                with h5py.File(path, "r") as other:
                    self._visit(self.get(other, source), seen)


def _located(path) -> str:
    """``path``, absolute and without "..".

    After a symbolic link, ".." leads above the link's target, not back to
    the folder with the link, so ``os.path.abspath`` alone would name
    another file than the one the system opens.
    """
    folder, name = os.path.split(path)
    if ".." in folder.replace("\\", "/").split("/"):
        folder = os.path.realpath(folder)
    return os.path.abspath(os.path.join(folder, name))


def _grows(dataset) -> bool:
    """Whether HDF5 opens other files to tell the shape of ``dataset``: a
    virtual one that grows with its sources."""
    if not dataset.is_virtual:
        return False
    plist = dataset.id.get_create_plist()
    for i in range(plist.get_virtual_count()):
        space = plist.get_virtual_vspace(i)
        if space.get_simple_extent_dims(True) != space.get_simple_extent_dims():
            return True
    return False


def stored_rank(dataset) -> int:
    """``dataset.ndim``, without opening the sources of a virtual dataset."""
    if dataset.is_virtual:
        plist = dataset.id.get_create_plist()
        if plist.get_virtual_count():
            return plist.get_virtual_vspace(0).get_simple_extent_ndims()
    return dataset.ndim


def _object_key(obj):
    """Which object of which open file ``obj`` is."""
    import h5py

    info = h5py.h5o.get_info(obj.id)
    return info.fileno, info.addr


def read_h5_dataset(dataset, selection=None, *, numthreads=None,
                    keep_integer_axes=False, max_pending_bytes=None,
                    worker_budget=None, pipeline_stats=None):
    """Read an HDF5 selection with a checked parallel filter fast path.

    h5py owns unsupported filters and checksum validation. Supported raw
    chunks are read in the producer thread, then decoded into disjoint
    output slices outside the HDF5 library lock. Integer axes normally
    follow h5py; the legacy HdfReader.read_parallel surface retains them.
    """
    import itertools
    import math
    import numpy as np
    import zlib
    from .core.parallel import resolve_workers, run_batched
    from .core.pipeline import map_bounded, native_workers, range_batches

    idx = (...,) if selection is None else selection
    if not isinstance(idx, tuple):
        idx = (idx,)
    # Normalize simple selections only. h5py remains authoritative for
    # fancy indexing, new axes, strides, and malformed selectors.
    if sum(item is Ellipsis for item in idx) > 1:
        return dataset[idx]
    if any(item is Ellipsis for item in idx):
        pos = next(i for i, item in enumerate(idx) if item is Ellipsis)
        idx = idx[:pos] + (slice(None),) * (dataset.ndim - len(idx) + 1) + idx[pos + 1:]
    idx += (slice(None),) * (dataset.ndim - len(idx))
    if len(idx) != dataset.ndim:
        return dataset[idx]
    bounds, integer_axes = [], []
    normalized = []
    for axis, (item, dim) in enumerate(zip(idx, dataset.shape)):
        if isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
            value = int(item)
            if value < 0:
                value += dim
            if not 0 <= value < dim:
                return dataset[idx]  # preserve h5py's exception
            bounds.append((value, value + 1))
            normalized.append(slice(value, value + 1) if keep_integer_axes else value)
            integer_axes.append(axis)
        elif isinstance(item, slice):
            start, stop, step = item.indices(dim)
            if step != 1:
                return dataset[idx]
            stop = max(start, stop)
            bounds.append((start, stop))
            normalized.append(slice(start, stop))
        else:
            return dataset[idx]
    normalized = tuple(normalized)
    fallback = lambda: dataset[normalized]
    chunks = dataset.chunks
    if chunks is None or not chunks or dataset.dtype.hasobject:
        return fallback()
    shape = tuple(stop - start for start, stop in bounds)
    ranges = [range(start // chunk, (stop + chunk - 1) // chunk)
              if stop > start else range(0)
              for (start, stop), chunk in zip(bounds, chunks)]
    count = math.prod(len(r) for r in ranges)
    # Inspect the actual creation pipeline, not Dataset.compression.
    # A checksum or an unknown filter uses h5py so validation is never
    # silently bypassed by a faster decompressor.
    plist = dataset.id.get_create_plist()
    filters = [plist.get_filter(i) for i in range(plist.get_nfilters())]
    supported = all(f[0] in (1, 2) for f in filters)  # deflate, shuffle
    workers = resolve_workers(native_workers(numthreads), count,
                              has_decode_work=any(f[0] == 1 for f in filters),
                              output_bytes=math.prod(shape) * dataset.dtype.itemsize)
    if not supported or workers <= 1 or count == 0:
        return fallback()

    eager = max_pending_bytes is None and pipeline_stats is None and worker_budget is None
    max_pending_bytes = 64 << 20 if max_pending_bytes is None else max_pending_bytes
    out = np.empty(shape, dtype=dataset.dtype)
    chunk_bytes = math.prod(chunks) * dataset.dtype.itemsize
    chunk_dtype = dataset.dtype
    itemsize = chunk_dtype.itemsize
    fill_value = dataset.fillvalue

    def pieces():
        for ci in itertools.product(*ranges):
            offset = tuple(i * c for i, c in zip(ci, chunks))
            source_slices, target_slices = [], []
            for origin, extent, (start, stop) in zip(offset, chunks, bounds):
                lo, hi = max(origin, start), min(origin + extent, stop)
                source_slices.append(slice(lo - origin, hi - origin))
                target_slices.append(slice(lo - start, hi - start))
            source_slices, target_slices = tuple(source_slices), tuple(target_slices)
            info = dataset.id.get_chunk_info_by_coord(offset)
            if info.size == 0:
                out[target_slices] = fill_value
                continue
            yield offset, int(info.size), source_slices, target_slices

    def fetch(batch):
        fetched = []
        for offset, _, source_slices, target_slices in batch:
            mask, blob = dataset.id.read_direct_chunk(offset)
            fetched.append((mask, blob, source_slices, target_slices))
        return fetched

    def decode_place(piece):
        mask, raw, source_slices, target_slices = piece
        for index in range(len(filters) - 1, -1, -1):
            if mask & (1 << index):
                continue
            filter_id, _, params, _ = filters[index]
            if filter_id == 1:
                raw = zlib.decompress(raw)
            elif filter_id == 2 and itemsize > 1:
                if len(raw) % itemsize:
                    raise ValueError("HDF5 shuffle chunk has an incomplete element")
                raw = np.frombuffer(raw, dtype=np.uint8).reshape(itemsize, -1).T.copy()
        if memoryview(raw).nbytes != chunk_bytes:
            raise ValueError("HDF5 decoded chunk size does not match its declared shape")
        block = np.frombuffer(raw, dtype=chunk_dtype).reshape(chunks)
        out[target_slices] = block[source_slices]

    # Eager input remains the default because interleaved h5py reads and
    # worker handoffs regress fast-source throughput. An explicit byte
    # budget enables bounded overlap. Small selections may still fit the
    # budget eagerly, avoiding handoffs while placing pixels directly.
    if (pipeline_stats is None and worker_budget is None
            and (eager or count * chunk_bytes * 3 <= max_pending_bytes)):
        descriptors = list(pieces())
        if eager or sum(piece[1] for piece in descriptors) + 2 * workers * chunk_bytes <= max_pending_bytes:
            raw_chunks = fetch(descriptors)
            run_batched(decode_place, raw_chunks, workers, name="hdf5")
            return (np.squeeze(out, axis=tuple(integer_axes))
                    if integer_axes and not keep_integer_axes else out)
        # The actual encoded sizes may exceed the decoded size estimate.
        # Reuse the already discovered descriptors without reading twice.
        descriptors = iter(descriptors)
    else:
        descriptors = pieces()

    # Include encoded input and unshuffle/decompression scratch. Metadata
    # discovery and raw chunk reads stay on the producer thread. This also
    # overlaps disk reads with decoding without crossing h5py's lock.
    reservation = lambda piece: piece[1] + 2 * chunk_bytes
    batches = range_batches(descriptors, reservation,
                            max_bytes=max(1, min(2 << 20, max_pending_bytes // (workers + 1))), max_items=16)

    def place_batch(batch):
        for piece in batch:
            decode_place(piece)

    for _ in map_bounded(place_batch, batches, workers,
                         size=lambda batch: sum(reservation(p) for p in batch),
                         prepare=fetch, max_bytes=max_pending_bytes,
                         budget=worker_budget, stats=pipeline_stats, name="hdf5"):
        pass
    if integer_axes and not keep_integer_axes:
        return np.squeeze(out, axis=tuple(integer_axes))
    return out
