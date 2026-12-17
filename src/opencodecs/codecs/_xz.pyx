# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
"""Native .xz decode for the lzma codec (liblzma).

Python's lzma module links whatever liblzma the interpreter was built
with: xz 5.2.5 in the python.org Windows build, where decode ran at 0.82x
imagecodecs' speed. This decodes with the liblzma the wheel bundles, into
a bytes object of exactly the decompressed size read from the file's
index, without the GIL. Anything it does not handle returns None and the
codec falls back to Python's lzma, so errors and edge cases (legacy .lzma,
trailing garbage) behave exactly as before. Encode stays on Python's lzma:
it was not slower, and its output bytes stay the same.
"""

from cpython.bytes cimport PyBytes_FromStringAndSize, PyBytes_AsString
from libc.stdint cimport uint8_t, int64_t

cdef extern from "oc_xz.h" nogil:
    int64_t oc_xz_uncompressed_size(const uint8_t* buf, size_t size)
    int64_t oc_xz_decode(const uint8_t* buf, size_t size, uint8_t* out, size_t out_size)
    const char* oc_xz_version()

cdef extern from "oc_hugepage.h" nogil:
    void oc_advise_hugepages(void* p, size_t n)

# Stream header (12 bytes) plus stream footer (12): the smallest .xz file.
cdef enum:
    XZ_MIN_SIZE = 24


def version() -> str:
    """The linked liblzma's version."""
    return "liblzma " + oc_xz_version().decode()


def decode_xz(data):
    """The decompressed bytes of a complete .xz file, or None when ``data``
    is not one this path handles (the caller then uses Python's lzma)."""
    cdef const uint8_t[::1] src = data
    cdef size_t n = <size_t> src.shape[0]
    cdef int64_t size, got
    cdef bytes out
    cdef uint8_t* d
    if n < XZ_MIN_SIZE or src[0] != 0xFD:
        return None
    with nogil:
        size = oc_xz_uncompressed_size(&src[0], n)
    if size < 0:
        return None
    out = PyBytes_FromStringAndSize(NULL, <Py_ssize_t> size)
    d = <uint8_t*> PyBytes_AsString(out)
    with nogil:
        oc_advise_hugepages(d, <size_t> size)
        got = oc_xz_decode(&src[0], n, d, <size_t> size)
    if got != size:
        return None
    return out
