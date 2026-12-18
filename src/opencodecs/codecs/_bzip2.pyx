# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
"""Native .bz2 decode for the bz2 codec.

Python's bz2 module links whatever libbz2 the interpreter was built with,
on Linux the distribution's: Ubuntu's build of bzip2 1.0.8 decoded at
0.86x imagecodecs' speed, and the same source built with -O3 ran 11%
faster. This decodes one complete stream with bzip2 1.0.8 compiled into
this extension (3rdparty/bzip2), without the GIL. Anything else returns
None and the codec falls back to Python's bz2 (several streams, data
after the stream, errors), so results and errors stay Python's. Encode
stays on Python's bz2: it was not slower, and its output bytes stay the
same.
"""

from cpython.bytes cimport PyBytes_FromStringAndSize
from libc.stdint cimport uint8_t, int64_t
from libc.stdlib cimport free

cdef extern from "oc_bzip2.h" nogil:
    int64_t oc_bzip2_decode(const uint8_t* buf, size_t size, uint8_t** out)
    const char* oc_bzip2_version()

# "BZh", the block size digit, then the 6-byte end-of-stream marker and
# the 4-byte CRC: an empty stream, the smallest there is.
cdef enum:
    BZ2_MIN_SIZE = 14


def version() -> str:
    """The compiled-in bzip2's version."""
    return "bzip2 " + oc_bzip2_version().decode()


def decode_bz2(data):
    """The decompressed bytes of exactly one .bz2 stream, or None when
    ``data`` is not one this path handles (the caller then uses Python's
    bz2)."""
    cdef const uint8_t[::1] src = data
    cdef size_t n = <size_t> src.shape[0]
    cdef uint8_t* out = NULL
    cdef int64_t got
    if n < BZ2_MIN_SIZE or src[0] != 0x42:
        return None
    with nogil:
        got = oc_bzip2_decode(&src[0], n, &out)
    if got < 0:
        return None
    try:
        return PyBytes_FromStringAndSize(<const char*> out, <Py_ssize_t> got)
    finally:
        free(out)
