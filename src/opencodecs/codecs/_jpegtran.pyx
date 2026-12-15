# opencodecs/codecs/_jpegtran.pyx
# cython: language_level=3, boundscheck=False, wraparound=False
"""Lossless JPEG transcode, crop and mosaic, and joining JPEG pieces.

The work is in ``oc_jpegtran.c`` (libjpeg's coefficient API). This module
turns Python arguments into its inputs and runs the per-tile entropy
decoding on the shared thread pool, each call with the GIL released.
"""

from cpython.bytes cimport PyBytes_FromStringAndSize, PyBytes_AS_STRING
from cpython.ref cimport PyObject, Py_INCREF, Py_XDECREF
from libc.stdint cimport uint8_t
from libc.stdlib cimport malloc, free
from libc.string cimport memset

cdef extern from "oc_jpegtran.h" nogil:
    int OC_JT_OK, OC_JT_VALUE, OC_JT_LIBJPEG, OC_JT_MEMORY, OC_JT_MSG_LEN
    int OC_JT_COPY_NONE, OC_JT_COPY_COMMENTS, OC_JT_COPY_ICC, OC_JT_COPY_ALL

    ctypedef struct oc_jt_piece:
        const uint8_t *data
        size_t size

    ctypedef struct oc_jt_input:
        const oc_jt_piece *tiles
        int rows, cols
        const uint8_t *tables
        size_t tables_size
        const uint8_t *header
        size_t header_size
        int colorspace

    ctypedef struct oc_jt_options:
        int has_crop
        long crop_top, crop_left, crop_height, crop_width
        int optimize, progressive, arithmetic, restart, grayscale, copy
        int threads

    ctypedef struct oc_jt:
        pass

    ctypedef uint8_t *(*oc_jt_alloc)(void *ctx, size_t size)

    int oc_jt_open(const oc_jt_input *input, const oc_jt_options *options,
                   oc_jt **ctx, char *msg)
    int oc_jt_needs_decode(const oc_jt *ctx)
    int oc_jt_failed(oc_jt *ctx)
    int oc_jt_decode(oc_jt *ctx, char *msg)
    int oc_jt_tile_count(const oc_jt *ctx)
    int oc_jt_tile_index(const oc_jt *ctx, int i)
    int oc_jt_fill(oc_jt *ctx, int index, char *msg)
    int oc_jt_finish(oc_jt *ctx, uint8_t **out, size_t *outsize, char *msg)
    int oc_jt_prepare_scans(oc_jt *ctx, char *msg)
    int oc_jt_encode_scan(oc_jt *ctx, int k, char *msg)
    int oc_jt_stitch(oc_jt *ctx, uint8_t **out, size_t *outsize, char *msg)
    void oc_jt_close(oc_jt *ctx)
    long long oc_jt_merge(const oc_jt_input *input, oc_jt_alloc alloc,
                          void *actx, char *msg)
    const char *oc_jt_version()

try:
    from opencodecs.codecs._jpeg import JpegError
except ImportError:  # pragma: no cover - _jpeg is built wherever this is
    class JpegError(RuntimeError):
        """libjpeg reported an error."""

# J_COLOR_SPACE values, the same in every libjpeg ABI.
_COLORSPACES = {
    "GRAY": 1, "GRAYSCALE": 1, "MINISBLACK": 1, "MINISWHITE": 1,
    "RGB": 2, "YCBCR": 3, "CMYK": 4, "SEPARATED": 4, "YCCK": 5,
}
_COPY = {"none": OC_JT_COPY_NONE, "comments": OC_JT_COPY_COMMENTS,
         "icc": OC_JT_COPY_ICC, "all": OC_JT_COPY_ALL}


def version() -> str:
    """The libjpeg this extension was built against, e.g.
    ``'libjpeg_turbo 3.2.1'``, as imagecodecs.jpeg_version() names it
    before the slash."""
    return oc_jt_version().decode()


def _colorspace(value):
    if value is None:
        return 0
    if isinstance(value, str):
        key = value.upper()
        if key not in _COLORSPACES:
            raise ValueError(f"invalid colorspace={key!r}")
        return _COLORSPACES[key]
    v = int(value)
    if not 1 <= v <= 5:
        raise ValueError(f"invalid colorspace={value!r}")
    return v


cdef object _raise(int rc, char *msg, str func):
    text = msg.decode("utf-8", "replace") or func
    if rc == OC_JT_MEMORY:
        raise MemoryError(f"{func}: out of memory")
    if rc == OC_JT_LIBJPEG:
        raise JpegError(text)
    raise ValueError(f"{func}: {text}")


cdef class _Pieces:
    """Byte views of the tiles, tables and header, kept alive while the C
    code reads them, and the oc_jt_input that points into them."""
    cdef oc_jt_input inp
    cdef oc_jt_piece *tiles
    cdef list keep

    def __cinit__(self, data, tiles, tables, header, colorspace):
        cdef const uint8_t[::1] view
        cdef Py_ssize_t i, n
        memset(&self.inp, 0, sizeof(self.inp))
        self.tiles = NULL
        self.keep = []
        seq = list(data) if isinstance(data, (list, tuple)) else [data]
        n = len(seq)
        if tiles is None:
            tiles = (1, n)
        try:
            rows, cols = (int(t) for t in tiles)
        except (TypeError, ValueError):
            raise ValueError(f"invalid tiles={tiles!r} for {n} tiles")
        if n < 1 or rows < 1 or cols < 1 or rows * cols != n:
            raise ValueError(f"invalid tiles={tiles!r} for {n} tiles")
        self.tiles = <oc_jt_piece *> malloc(sizeof(oc_jt_piece) * n)
        if self.tiles == NULL:
            raise MemoryError()
        memset(self.tiles, 0, sizeof(oc_jt_piece) * n)
        for i in range(n):
            t = seq[i]
            if t is None:
                continue
            view = memoryview(t).cast("B") if not isinstance(t, bytes) else t
            if view.shape[0] > 0:
                self.keep.append(view)
                self.tiles[i].data = &view[0]
                self.tiles[i].size = <size_t> view.shape[0]
        self.inp.tiles = self.tiles
        self.inp.rows = rows
        self.inp.cols = cols
        if tables is not None:
            view = memoryview(tables).cast("B") if not isinstance(tables, bytes) else tables
            if view.shape[0] > 0:
                self.keep.append(view)
                self.inp.tables = &view[0]
                self.inp.tables_size = <size_t> view.shape[0]
        if header is not None:
            view = memoryview(header).cast("B") if not isinstance(header, bytes) else header
            if view.shape[0] > 0:
                self.keep.append(view)
                self.inp.header = &view[0]
                self.inp.header_size = <size_t> view.shape[0]
        self.inp.colorspace = _colorspace(colorspace)

    def __dealloc__(self):
        free(self.tiles)


cdef class _Transcode:
    """An open oc_jt. decode() and fill() run on pool threads while
    finish() encodes on the calling thread."""
    cdef oc_jt *ctx

    def __cinit__(self):
        self.ctx = NULL

    def decode(self):
        cdef char msg[256]
        cdef int rc
        with nogil:
            rc = oc_jt_decode(self.ctx, msg)
        if rc != OC_JT_OK:
            _raise(rc, msg, "jpeg_transcode")

    def fill_from(self, it):
        """Decode tiles taken from the shared iterator `it` (row-major, so
        tile rows complete in the order the encoder needs them)."""
        cdef char msg[256]
        cdef int rc, index
        for i in it:
            if oc_jt_failed(self.ctx):
                return
            index = oc_jt_tile_index(self.ctx, i)
            with nogil:
                rc = oc_jt_fill(self.ctx, index, msg)
            if rc != OC_JT_OK:
                _raise(rc, msg, "jpeg_transcode")

    def prepare_scans(self):
        cdef char msg[256]
        cdef int rc
        with nogil:
            rc = oc_jt_prepare_scans(self.ctx, msg)
        if rc < 0:
            _raise(rc, msg, "jpeg_transcode")
        return rc

    def scans_from(self, it):
        cdef char msg[256]
        cdef int rc, k
        for k in it:
            if oc_jt_failed(self.ctx):
                return
            with nogil:
                rc = oc_jt_encode_scan(self.ctx, k, msg)
            if rc != OC_JT_OK:
                _raise(rc, msg, "jpeg_transcode")

    def finish(self, bint stitched=False):
        cdef char msg[256]
        cdef int rc
        cdef uint8_t *buf = NULL
        cdef size_t size = 0
        with nogil:
            if stitched:
                rc = oc_jt_stitch(self.ctx, &buf, &size, msg)
            else:
                rc = oc_jt_finish(self.ctx, &buf, &size, msg)
        if rc != OC_JT_OK:
            _raise(rc, msg, "jpeg_transcode")
        try:
            return PyBytes_FromStringAndSize(<char *> buf, <Py_ssize_t> size)
        finally:
            free(buf)

    def __dealloc__(self):
        if self.ctx != NULL:
            oc_jt_close(self.ctx)


def transcode(data, *, tables=None, header=None, colorspace=None, tiles=None,
              crop=None, optimize=None, progressive=None, copy=None,
              restart=None, grayscale=None, arithmetic=None,
              numthreads=None) -> bytes:
    """Losslessly transcode, crop or mosaic JPEG streams; see
    :func:`opencodecs.jpeg_transcode`."""
    cdef _Pieces pieces = _Pieces(data, tiles, tables, header, colorspace)
    cdef oc_jt_options opt
    cdef _Transcode job = _Transcode()
    cdef char msg[256]
    cdef int rc, n

    memset(&opt, 0, sizeof(opt))
    if crop is not None:
        try:
            top, left, height, width = (int(v) for v in crop)
        except (TypeError, ValueError):
            raise ValueError(f"invalid crop={crop!r}")
        if top < 0 or left < 0 or height < 0 or width < 0:
            raise ValueError(f"invalid crop={crop!r}")
        opt.has_crop = 1
        opt.crop_top, opt.crop_left = top, left
        opt.crop_height, opt.crop_width = height, width
    opt.optimize = -1 if optimize is None else (1 if optimize else 0)
    opt.progressive = 1 if progressive else 0
    opt.arithmetic = 1 if arithmetic else 0
    opt.restart = 0 if restart is None else max(0, int(restart))
    opt.grayscale = 1 if grayscale else 0
    key = "all" if copy is None else copy
    if key not in _COPY:
        raise ValueError(f"invalid copy={copy!r}")
    opt.copy = _COPY[key]

    # Decoding runs on pool threads while this thread encodes the rows
    # already decoded. Serially (one thread allowed, or already inside an
    # outer worker) the same calls run one after the other.
    from opencodecs.core.parallel import (parallel_call, resolve_workers,
                                          shared_pool)
    from opencodecs.core.pipeline import in_worker
    serial = (numthreads is not None and int(numthreads) <= 1) or in_worker()
    opt.threads = 0 if serial else 1
    with nogil:
        rc = oc_jt_open(&pieces.inp, &opt, &job.ctx, msg)
    if rc != OC_JT_OK:
        _raise(rc, msg, "jpeg_transcode")
    if oc_jt_needs_decode(job.ctx):
        tasks, workers = [job.decode], 2
    else:
        n = oc_jt_tile_count(job.ctx)
        it = iter(range(n))
        workers = resolve_workers(numthreads, n, min_items=2) if n else 1
        tasks = [lambda: job.fill_from(it)] * max(1, workers)
    if serial:
        for task in tasks:
            task()
        return job.finish()
    pool = shared_pool()
    with parallel_call():
        futures = [pool.submit(task) for task in tasks]
        try:
            # Progressive output: each scan on its own thread, once all
            # coefficients are in (see oc_jt_prepare_scans).
            nscans = job.prepare_scans()
            if nscans:
                scan_it = iter(range(nscans))
                extra = min(nscans, resolve_workers(numthreads, nscans,
                                                    min_items=2)) - 1
                futures += [pool.submit(job.scans_from, scan_it)
                            for _ in range(max(0, extra))]
                job.scans_from(scan_it)
                for f in futures:
                    f.result()
                result = job.finish(True)
            else:
                result = job.finish()
        finally:
            errors = []
            for f in futures:
                try:
                    f.result()
                except BaseException as exc:  # reported below, first one wins
                    errors.append(exc)
        if errors:
            raise errors[0]
        return result


cdef uint8_t *_alloc_bytes(void *ctx, size_t size) noexcept with gil:
    # Hands oc_jt_merge the inside of a new bytes object, so the result is
    # written once, where it stays.
    # The new reference is stored in *ctx and released by merge().
    cdef PyObject **slot = <PyObject **> ctx
    try:
        obj = PyBytes_FromStringAndSize(NULL, <Py_ssize_t> size)
    except MemoryError:
        return NULL
    Py_INCREF(obj)
    slot[0] = <PyObject *> obj
    return <uint8_t *> PyBytes_AS_STRING(obj)


def merge(data, *, tables=None, header=None, colorspace=None,
          tiles=None) -> bytes:
    """Join JPEG pieces without re-encoding; see :func:`opencodecs.jpeg_merge`."""
    cdef _Pieces pieces = _Pieces(data, tiles, tables, header, colorspace)
    cdef char msg[256]
    cdef PyObject *result = NULL
    cdef long long rc
    with nogil:
        rc = oc_jt_merge(&pieces.inp, _alloc_bytes, &result, msg)
    if rc < 0:
        Py_XDECREF(result)
        _raise(<int> rc, msg, "jpeg_merge")
    obj = <object> result
    Py_XDECREF(result)
    return obj
