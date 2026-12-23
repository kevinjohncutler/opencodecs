"""Crafted and damaged input to opencodecs' own native code.

Each case once crashed the interpreter, read or wrote outside a buffer,
or returned memory nobody had written. A crash would take pytest with it,
so each test runs its code in a child process, which must reach its end.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

_PRELUDE = '''
import ctypes, mmap, struct
import numpy as np

def refuses(exc, f, *args, match="", **kwargs):
    """f must raise exc."""
    try:
        f(*args, **kwargs)
    except exc as e:
        assert match in str(e), e
        return
    raise SystemExit(f"{f} accepted {str(args)[:80]} {kwargs}")

_keep = []

def guarded(data):
    """data placed right before a page with no access rights."""
    page = mmap.PAGESIZE
    n = -(-len(data) // page) * page
    m = mmap.mmap(-1, n + page)
    base = ctypes.addressof(ctypes.c_char.from_buffer(m))
    libc = ctypes.CDLL(None)
    libc.mprotect.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    assert libc.mprotect(base + n, page, 0) == 0
    m[n - len(data):n] = data
    _keep.append(m)
    return memoryview(m)[n - len(data):n]
'''

_JPEG = '''
from opencodecs.codecs import _jpeg
from opencodecs.codecs._jpeg import JpegError
from opencodecs.codecs._jpegtran import merge, transcode

def jpeg(h, w, channels=3):
    y, x = np.mgrid[:h, :w]
    a = ((x * 5 + y * 3) % 256).astype(np.uint8)
    return _jpeg.encode(a if channels == 1 else np.stack([a, a[::-1], a.T[:h, :w] if h == w else a], -1), level=80)

def split(j):
    """The marker segments through SOS, and the rest."""
    i, segs = 2, []
    while True:
        n = 2 + struct.unpack(">H", j[i + 2:i + 4])[0]
        segs.append(bytearray(j[i:i + n]))
        i += n
        if segs[-1][1] == 0xDA:
            return segs, j[i:]

def join(segs, rest):
    return b"\\xff\\xd8" + b"".join(map(bytes, segs)) + rest

def sof(segs):
    return next(s for s in segs if s[1] == 0xC0)
'''


def _child(body, prelude=_PRELUDE):
    code = prelude + textwrap.dedent(body) + "\nprint('SURVIVED')\n"
    r = subprocess.run([sys.executable, "-c", code],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.endswith("SURVIVED\n"), (
        r.returncode, r.stdout[-500:], r.stderr[-2000:])


needs_guard_page = pytest.mark.skipif(os.name == "nt",
                                      reason="needs mprotect for a guard page")


def _need(ext):
    pytest.importorskip(f"opencodecs.codecs.{ext}")


def _jpeg_child(body):
    _need("_jpegtran")
    _need("_jpeg")
    _child(body, _PRELUDE + _JPEG)


def test_transcode_checks_the_quantization_table_number():
    # libjpeg has four tables; the SOF names one with a byte.
    _jpeg_child("""
        segs, rest = split(jpeg(32, 32))
        for q in range(4, 256):
            sof(segs)[12] = q
            refuses(JpegError, transcode, join(segs, rest), numthreads=1,
                    match="Quantization table")
    """)


def test_transcode_refuses_a_frame_size_that_reads_two_ways():
    # FF 00 between markers is garbage libjpeg skips, after which it finds
    # the 16 x 16 stream; read as a segment it hides that stream, and the
    # next frame header says 4096 x 4096.
    _jpeg_child("""
        inner = jpeg(16, 16)[2:]
        big = sof(split(jpeg(16, 16))[0])
        big[5:9] = struct.pack(">HH", 4096, 4096)
        j = (b"\\xff\\xd8\\xff\\x00" + struct.pack(">H", len(inner) + 2)
             + inner + bytes(big) + b"\\xff\\xd9")
        for kw in ({}, {"crop": (0, 0, 2048, 4096)}, {"progressive": True}):
            for numthreads in (1, 2):
                refuses(ValueError, transcode, j, numthreads=numthreads,
                        match="frame header", **kw)
    """)


def test_transcode_keeps_a_component_that_no_scan_holds():
    # A three-component frame with one scan, of the first component only.
    _jpeg_child("""
        segs, rest = split(jpeg(48, 40, 1))
        s = sof(segs)
        s[2:] = struct.pack(">HBHHB", 17, 8, 48, 40, 3) + bytes(
            [1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0])
        j = join(segs, rest)
        want = _jpeg.decode(j)
        assert want.shape == (48, 40, 3)
        for numthreads in (1, 4):
            for progressive in (False, True):
                kw = dict(numthreads=numthreads, progressive=progressive)
                got = _jpeg.decode(transcode(j, **kw))
                assert np.array_equal(got, want), kw
                got = _jpeg.decode(transcode(j, crop=(8, 16, 24, 24), **kw))
                assert np.array_equal(got, want[8:32, 16:40]), kw
    """)


def test_transcode_checks_the_crop_size_before_narrowing_it():
    # 2**35 + 128 is 128 in 32 bits, and so is its block count.
    _jpeg_child("""
        big = 2**35 + 128 if ctypes.sizeof(ctypes.c_long) == 8 else 2**31 - 1
        for j in (jpeg(64, 64, 1), jpeg(64, 64)):
            for crop in ((0, 0, big, 64), (0, 0, 64, big), (0, 0, 65504, 65535),
                         (big // 128 * 128, 0, big, big)):
                refuses(JpegError, transcode, j, crop=crop, numthreads=1,
                        match="Maximum supported image dimension")
        # Far past the image, a crop is mid-gray wherever it starts.
        far = 2 ** (8 * ctypes.sizeof(ctypes.c_long) - 1) - 16
        for crop in ((far, 0, 16, 32), (0, far, 16, 32), (far, far, 16, 32),
                     (64, 0, 16, 32)):
            a = _jpeg.decode(transcode(jpeg(64, 64, 1), crop=crop))
            assert a.shape == (16, 32) and (a == 128).all(), crop
    """)


@needs_guard_page
def test_merge_refuses_segments_too_short_for_their_fields():
    _jpeg_child("""
        segs, rest = split(jpeg(32, 32, 1))
        for short in (b"\\xff\\xc0\\x00\\x02", b"\\xff\\xc0\\x00\\x07\\x08\\x00\\x20\\x00\\x20",
                      b"\\xff\\xdd\\x00\\x02", b"\\xff\\xdd\\x00\\x03\\x00"):
            j = join([bytearray(short)] + segs, rest)
            refuses(ValueError, merge, [guarded(j), guarded(j)], tiles=(2, 1))
            refuses(ValueError, merge, [guarded(j)])
    """)
