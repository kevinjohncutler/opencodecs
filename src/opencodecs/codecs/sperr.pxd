# cython: language_level = 3
"""Cython header for the SPERR C API (libSPERR)."""

# Transcribed from upstream 'SPERR_C_API.h'. imagecodecs declares the same C
# API in its own sperr.pxd; the two overlap because the header fixes the
# names and signatures, not because either was copied from the other.

from libc.stddef cimport size_t


cdef extern from "SPERR_C_API.h" nogil:

    # From SperrConfig.h, which SPERR_C_API.h includes. A stream's
    # first byte; SPERR refuses streams of another major version.
    int SPERR_VERSION_MAJOR


# A C++ compiler sees these in a namespace. They are C functions, but they
# throw: std::bad_alloc or std::length_error, when the size a stream declares
# cannot be allocated, would end the process if nothing caught it.
cdef extern from "SPERR_C_API.h" namespace "C_API" nogil:

    int sperr_comp_2d(
        const void* src,
        int is_float,
        size_t dimx, size_t dimy,
        int mode, double quality,
        int out_inc_header,
        void** dst,
        size_t* dst_len,
    ) except +

    int sperr_decomp_2d(
        const void* src,
        size_t src_len,
        int output_float,
        size_t dimx, size_t dimy,
        void** dst,
    ) except +

    int sperr_comp_3d(
        const void* src,
        int is_float,
        size_t dimx, size_t dimy, size_t dimz,
        size_t chunk_x, size_t chunk_y, size_t chunk_z,
        int mode, double quality,
        size_t nthreads,
        void** dst,
        size_t* dst_len,
    ) except +

    int sperr_decomp_3d(
        const void* src,
        size_t src_len,
        int output_float,
        size_t nthreads,
        size_t* dimx, size_t* dimy, size_t* dimz,
        void** dst,
    ) except +

    void sperr_parse_header(
        const void* src,
        size_t* dimx, size_t* dimy, size_t* dimz,
        int* is_float,
    ) except +

    int sperr_trunc_3d(
        const void* src,
        size_t src_len,
        unsigned pct,
        void** dst,
        size_t* dst_len,
    ) except +


cdef extern from "stdlib.h" nogil:
    void free(void*)
