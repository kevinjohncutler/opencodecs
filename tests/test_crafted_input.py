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


_HCOMP = '''
from opencodecs.codecs._hcomp import HcompError, decode_raw

def stream(nx, ny, tail, planes=(0, 0, 0), total=0):
    return (b"\\xdd\\x99" + struct.pack(">iiiq", nx, ny, 1, total)
            + bytes(planes) + tail)
'''


def test_hcompress_checks_its_dimensions():
    _need("_hcomp")
    _child("""
        # A negative nx passed the size check, then a scratch buffer of no
        # bytes took a million decoded ones.
        for nx, ny in ((-3, 2**22), (2**22, -3), (-1, -1), (0, 0), (0, 4),
                       (4, 0), (-2**31, -1), (2**16, 2**16), (2**31 - 1, 2)):
            for bpp in (4, 8):
                refuses(HcompError, decode_raw,
                        stream(nx, ny, b"\\xff" * 2**20, (8, 8, 8)),
                        bytes_per_pixel=bpp)
        for bpp in (4, 8):
            refuses(HcompError, decode_raw,
                    stream(8, 8, b"\\xff" * 4096, (255, 0, 0)),
                    bytes_per_pixel=bpp)
    """, _PRELUDE + _HCOMP)


def test_hcompress_image_one_pixel_wide_or_high():
    # Two of its four quadrants have no pixels, and expanding their codes
    # wrote a row of millions of bytes into a buffer of none.
    _need("_hcomp")
    _child("""
        for bpp in (4, 8):
            for nx, ny in ((1, 2**23), (2**23, 1)):
                refuses(HcompError, decode_raw,
                        stream(nx, ny, b"\\xff" * 2**22, (0, 8, 8)),
                        bytes_per_pixel=bpp)
            for nx, ny in ((1, 1), (1, 7), (7, 1)):
                a, got_ny, got_nx = decode_raw(stream(nx, ny, b"\\x00"),
                                               bytes_per_pixel=bpp)
                assert (got_nx, got_ny) == (nx, ny) and not a.any()
    """, _PRELUDE + _HCOMP)


@needs_guard_page
def test_hcompress_stops_at_the_end_of_its_input():
    _need("_hcomp")
    _child("""
        for bpp in (4, 8):
            # No bit planes: every pixel comes from the total.
            whole = stream(4, 4, b"\\x00", total=1000)
            a, ny, nx = decode_raw(guarded(whole), bytes_per_pixel=bpp)
            assert (ny, nx) == (4, 4) and len(set(a.tolist())) == 1
            for k in range(len(whole)):
                refuses(HcompError, decode_raw, guarded(whole[:k]),
                        bytes_per_pixel=bpp)
            # Bit planes the input ends before, written directly (0) and
            # as a quadtree (f).
            for tail in (b"", b"\\x00", b"\\xff", b"\\x00" * 99, b"\\xf5" * 99):
                refuses(HcompError, decode_raw,
                        guarded(stream(512, 512, tail, (16, 16, 16))),
                        bytes_per_pixel=bpp)
    """, _PRELUDE + _HCOMP)


@needs_guard_page
def test_plio_reads_no_header_past_a_short_payload():
    # The decoder reads word 3 of its line list, and word 5 when word 3 is
    # not positive, before it compares anything with the payload's length.
    _need("_plio")
    _child("""
        from opencodecs.codecs._plio import PlioError, decode_raw
        for words in ([], [0], [0, 7], [0, 7, 0], [0, 7, -100], [0, 7, -100, 9]):
            payload = np.array(words, ">i2").tobytes()
            refuses(PlioError, decode_raw, guarded(payload) if words else payload,
                    nelements=16, match="line list header")
        # The old form has its length in word 3 and codes from word 4 (16
        # zeros); the new one a 7-word header, then 16 pixels of value 1.
        for words, value in (([0, 0, 4, 16], 0),
                             ([0, 7, -100, 8, 0, 0, 0, 0x4000 + 16], 1)):
            a = decode_raw(guarded(np.array(words, ">i2").tobytes()), nelements=16)
            assert a.tolist() == [value] * 16
    """)


@pytest.mark.skipif(sys.maxsize < 2**32, reason="needs a 64-bit address space")
def test_bmp_row_size_does_not_wrap():
    # 1431655766 * 3 is 2 in 32 bits, which 64 bytes of pixels satisfy.
    _need("_bmp")
    _child("""
        from opencodecs.codecs import _bmp
        for top_down in (0, 1):
            for width in (1431655766, 2**31 - 1):
                refuses(_bmp.BmpEncodeError, _bmp.decode_bgr24_to_rgb,
                        bytes(64), width, 1, top_down)
                refuses(_bmp.BmpEncodeError, _bmp.decode_bgra32_to_rgba,
                        bytes(64), width, 1, top_down)
    """)


@pytest.mark.skipif(sys.maxsize < 2**32, reason="needs a 64-bit address space")
def test_rgbe_pixel_count_does_not_wrap():
    # 65536 * 65536 is 0 in 32 bits: no pixel was read, and the array came
    # back as allocated. Where that much memory is refused outright, the
    # allocation error is as good an answer.
    _need("_rgbe")
    _child("""
        from opencodecs.codecs import _rgbe
        for size, pixels in (("-Y 65536 +X 65536", 0),
                             ("-Y 1073741825 +X 4", 4),
                             ("-Y 131072 +X 32768", 0)):
            refuses((_rgbe.RgbeError, MemoryError), _rgbe.decode,
                    b"#?RADIANCE\\nFORMAT=32-bit_rle_rgbe\\n\\n"
                    + size.encode() + b"\\n" + bytes(4 * pixels))
    """)


_ZFP = """
from opencodecs.codecs import _zfp
from opencodecs.codecs._zfp import ZfpError

y, x = np.mgrid[:40, :56]
image = (np.sin(x / 7) * np.cos(y / 5)).astype(np.float32)
volume = np.stack([image[:20, :24] * k for k in range(1, 9)])
modes = [dict(), dict(mode="rate", rate=8), dict(mode="precision", precision=14),
         dict(mode="accuracy", accuracy=1e-3)]
"""


def test_zfp_refuses_input_without_a_header():
    # zfp reads the header, and then the blocks it claims, from whatever
    # memory follows the input.
    _need("_zfp")
    _child("""
        rng = np.random.default_rng(0)
        whole = _zfp.encode(volume, mode="rate", rate=8)
        inputs = [b"", b"zfp", bytes(24), b"\\xff" * 4096, whole[24:], whole[:12]]
        inputs += [rng.bytes(n) for n in range(1, 200)]
        for data in inputs:
            for f in (_zfp.decode, _zfp.block_grid):
                refuses(ValueError, f, data)
            refuses(ZfpError, _zfp.decode_block, data, 0)
    """, _PRELUDE + _ZFP)


def test_zfp_refuses_a_truncated_stream():
    # Every cut either raises or, when only padding is gone, decodes to
    # the same array.
    _need("_zfp")
    _child("""
        for a in (image, volume, image.astype(np.float64), (image * 1e6).astype(np.int32)):
            for kw in modes:
                if a.dtype == np.int32 and "accuracy" in kw:
                    continue
                whole = _zfp.encode(a, **kw)
                want = _zfp.decode(whole).tobytes()
                refused = 0
                for cut in list(range(1, 40)) + [len(whole) // 2, len(whole) - 30]:
                    try:
                        assert _zfp.decode(whole[:-cut]).tobytes() == want, (kw, cut)
                    except ZfpError:
                        refused += 1
                assert refused >= 32, (kw, refused)
    """, _PRELUDE + _ZFP)


def test_zfp_refuses_blocks_the_stream_cannot_hold():
    # The metadata after the magic holds the dimensions: 48 bits for one,
    # and 2**32 + 4 values were allocated as 4.
    _need("_zfp")
    _child("""
        for ndim in (1, 2, 3):
            a = volume.ravel()[:4 ** ndim].reshape((4,) * ndim)
            for kw in modes:
                whole = bytearray(_zfp.encode(a, **kw))
                assert np.array_equal(_zfp.decode(whole).shape, a.shape)
                meta = int.from_bytes(whole[4:12], "little")
                for bit in range(4, 52):
                    big = whole.copy()
                    big[4:12] = (meta ^ (1 << bit)).to_bytes(8, "little")
                    try:
                        got = _zfp.decode(big)
                    except (ZfpError, ValueError):
                        continue
                    assert got.nbytes <= 8 * len(whole) * 4 ** 4 * 8
    """, _PRELUDE + _ZFP)


def test_zfp_block_reads_stay_inside_the_stream():
    _need("_zfp")
    _child("""
        whole = _zfp.encode(volume, mode="rate", rate=8)
        n = _zfp.block_grid(whole)["n_blocks"]
        blocks = np.empty((n, 4, 4, 4), np.float32)
        _zfp.decode_block_range(whole, 0, n, blocks)
        assert np.array_equal(blocks[-1], _zfp.decode_block(whole, n - 1))
        for start, stop in ((n - 1, n + 1), (n, n + 1), (10**6, 10**6 + 1), (-1, 1)):
            refuses(ValueError, _zfp.decode_block_range, whole, start, stop,
                    np.empty((stop - start, 4, 4, 4), np.float32))
        refuses(ZfpError, _zfp.decode_block, whole[:-64], n - 1)
    """, _PRELUDE + _ZFP)


def test_rgbe_writes_colors_without_a_byte_as_the_nearest_one():
    # A negative, NaN, or infinite sample went through an undefined
    # float-to-byte conversion, whose result depended on the CPU.
    _need("_rgbe")
    _child("""
        from opencodecs.codecs import _rgbe
        a = np.ones((4, 40, 3), np.float32)
        a[0, :, 1] = -0.5
        a[1, :, 2] = -1e30
        a[2, :, 0] = np.nan
        a[3] = -1
        want = _rgbe.decode(_rgbe.encode(np.where(a > 0, a, 0).astype(np.float32)))
        got = _rgbe.decode(_rgbe.encode(a))
        assert np.array_equal(got[[0, 1, 3]], want[[0, 1, 3]])
        assert np.all(got[2, :, 0] == 0)
    """)


def test_jpeg_merge_of_tiles_another_thread_is_editing():
    # The tiles are scanned for restart markers twice, and the second scan
    # must not write more intervals than the first one counted.
    _jpeg_child("""
        import threading
        still = jpeg(64, 64)
        whole = merge([still, still], tiles=(2, 1))
        tiles = [bytearray(still), bytearray(still)]
        i = len(still) // 2
        stop = threading.Event()

        def edit():
            while not stop.is_set():
                tiles[0][i:i + 40] = b"\\xff\\xd0" * 20
                tiles[0][i:i + 40] = still[i:i + 40]

        t = threading.Thread(target=edit)
        t.start()
        try:
            for _ in range(2000):
                try:
                    merge(tiles, tiles=(2, 1))
                except (ValueError, JpegError):
                    pass
        finally:
            stop.set()
            t.join()
        assert merge([bytes(x) for x in tiles], tiles=(2, 1)) == whole
    """)

# ---------------------------------------------------------------------------
# Headers that claim more than the file holds
# ---------------------------------------------------------------------------

_CLAIMS = """
import io, json, os, pathlib, tempfile, tracemalloc, zlib
import opencodecs as oc

tracemalloc.start()

def cheap(f, *args, match="", exc=(ValueError, RuntimeError), **kwargs):
    \"\"\"f refuses its input, and does so before allocating the claim.\"\"\"
    tracemalloc.reset_peak()
    before = tracemalloc.get_traced_memory()[0]
    refuses(exc, f, *args, match=match, **kwargs)
    peak = tracemalloc.get_traced_memory()[1] - before
    assert peak < 70 << 20, f"{peak >> 20} MiB for {str(args)[:60]}"
"""


def _claims_child(body):
    _child(body, _PRELUDE + _CLAIMS)


# ---------------------------------------------------------------------------
# File parsers written in Python
# ---------------------------------------------------------------------------

_TIFF = """
def tiff(entries, *, big=False, bo="<", tail=b"", next_ifd=0, count=None):
    \"\"\"One IFD with (tag, type, count, value bytes) entries.\"\"\"
    head = b"II" if bo == "<" else b"MM"
    if big:
        out = head + struct.pack(bo + "HHHQ", 43, 8, 0, 16)
        out += struct.pack(bo + "Q", len(entries) if count is None else count)
        for tag, kind, n, value in entries:
            out += struct.pack(bo + "HHQ", tag, kind, n) + value.ljust(8, b"\\0")
        return out + struct.pack(bo + "Q", next_ifd) + tail
    out = head + struct.pack(bo + "HI", 42, 8) + struct.pack(bo + "H", len(entries))
    for tag, kind, n, value in entries:
        out += struct.pack(bo + "HHI", tag, kind, n) + value.ljust(4, b"\\0")
    return out + struct.pack(bo + "I", next_ifd) + tail

def page(h, w, *, rows=None, compression=1, offset=200, nbytes=64, **changed):
    short, long = (lambda v: struct.pack("<H", v)), (lambda v: struct.pack("<I", v))
    e = {256: (4, 1, long(w)), 257: (4, 1, long(h)), 258: (3, 1, short(8)),
         259: (3, 1, short(compression)), 262: (3, 1, short(1)), 273: (4, 1, long(offset)),
         277: (3, 1, short(1)), 278: (4, 1, long(rows or h)), 279: (4, 1, long(nbytes))}
    e.update({int(k[1:]): v for k, v in changed.items()})
    return [(t, *v) for t, v in sorted(e.items()) if v is not None]

def both(f, data, *args, **kwargs):
    \"\"\"f on the bytes and on a file holding them.\"\"\"
    f(oc.read, data, *args, format="tiff", **kwargs)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.tif")
        pathlib.Path(p).write_bytes(data)
        f(oc.read, p, *args, format="tiff", **kwargs)
"""


def _tiff_child(body):
    _need("_tiff")
    _child(body, _PRELUDE + _CLAIMS + _TIFF)


def test_bigtiff_offsets_near_the_end_of_64_bits():
    # offset + 8 and count * 20 wrapped back into the file's range.
    _tiff_child("""
        good = tiff([(t, k, n, v) for t, k, n, v in page(8, 8)], big=True, tail=bytes(300))
        assert oc.read(good, format="tiff").shape == (8, 8)
        for off in (2**64 - 1, 2**64 - 7, 2**64 - 8, 2**63, 2**63 - 4, len(good) - 3):
            bad = bytearray(good)
            bad[8:16] = struct.pack("<Q", off)
            both(refuses2, bytes(bad))
            bad = bytearray(good)
            i = 24 + 9 * 20
            bad[i:i + 8] = struct.pack("<Q", off)
            both(refuses2, bytes(bad))
        for n in (2**64 - 1, 2**64 // 20 + 1, 2**63 // 20 + 1, 2**60, 2**64 - 2**60):
            bad = bytearray(good)
            bad[16:24] = struct.pack("<Q", n)
            both(refuses2, bytes(bad))
    """.replace("both(refuses2, bytes(bad))", "both(lambda f, *a, **k: refuses((ValueError, RuntimeError), f, *a, **k), bytes(bad))"))


def test_tiff_ifd_chain_may_go_backward_but_not_around():
    # An editor that rewrites a page puts its IFD at the end of the file, so
    # the next one is before it. That read from a file object and not from
    # bytes; a loop must end either way.
    _tiff_child("""
        first = tiff(page(8, 8, offset=600), tail=b"")
        second_at = 300
        data = bytearray(first.ljust(second_at, b"\\0") + first[8:])
        data = bytearray(bytes(data).ljust(600, b"\\0") + bytes(range(64)))
        n = 8 + 2 + 9 * 12
        def link(header, a, b):
            d = bytearray(data)
            d[4:8] = struct.pack("<I", header)
            d[n:n + 4] = struct.pack("<I", a)
            d[n + 292:n + 296] = struct.pack("<I", b)
            return bytes(d)
        for d in (link(8, 300, 0), link(300, 0, 8)):
            with oc.open(d, format="tiff") as r:
                assert r.n_frames == 2 and r[1].shape == (8, 8)
        for d in (link(8, 8, 0), link(8, 300, 8), link(300, 300, 8), link(8, 300, 300)):
            both(lambda f, *a, **k: refuses((ValueError, RuntimeError), f, *a, match="cyclic", **k), d)
    """)


def test_tiff_tags_that_describe_no_image():
    _tiff_child("""
        pixels = bytes(300)
        assert oc.read(tiff(page(8, 8), tail=pixels), format="tiff").shape == (8, 8)
        cases = [
            page(2**32 - 1, 2**32 - 1, rows=1),              # 2**32 strips to visit
            page(2**31, 2**31),                             # one strip of 4 EiB
            page(2**31, 1, rows=1, compression=8),
            page(8, 8, t278=(4, 1, struct.pack("<I", 0))),    # no rows in a strip
            page(8, 8, t278=(4, 0, b"")), page(8, 8, t256=(4, 0, b"")),
            page(8, 8, t258=(3, 0, b"")), page(8, 8, t259=(3, 5, b"")),
            page(8, 8, t256=(5, 1, struct.pack("<I", 100))),  # a rational width
            page(8, 8, t279=None), page(8, 8, t273=None),
            page(8, 8, t322=(4, 1, b""), t323=(4, 1, b"")),
        ]
        for entries in cases:
            both(cheap, tiff(entries, tail=pixels))

        # Strips of 40 bytes for an image of 64 left the rest of the array
        # as the allocator returned it.
        both(cheap, tiff(page(8, 8, nbytes=40), tail=pixels))

        # A tag with no values is absent. For a RATIONAL, the parser took
        # the first item of an empty list, unchecked, and crashed.
        for kind in range(1, 20):
            d = tiff(page(8, 8, t282=(kind, 0, b"")), tail=pixels)
            assert oc.read(d, format="tiff").shape == (8, 8)

        # offset + count wrapped, and memory before the buffer was copied.
        off, n = struct.pack("<Q", 2**64 - 1000), struct.pack("<Q", 1064)
        wide = [(t, 16, 1, off) if t == 273 else (t, 16, 1, n) if t == 279 else (t, *v)
                for t, *v in page(38, 28)]
        both(cheap, tiff(wide, big=True, tail=pixels))
    """)


def test_tiff_tile_size_whose_product_wraps():
    # Rows times bytes in a row wrapped around 2**64 to a small number, and
    # the rows were then copied at their full width.
    _tiff_child("""
        from opencodecs.codecs import _tiff
        wide, rows = 2**32 - 1, 3 * 2**30 + 1          # rows * wide * 4 wraps
        out = np.zeros((8, 32), np.uint8)
        geometry = np.array([[rows, 8, 8, 0, 0]], np.intp)
        for codec in (_tiff.SEGMENT_NONE, _tiff.SEGMENT_LZW, _tiff.SEGMENT_PACKBITS):
            refuses(ValueError, _tiff.decode_segments_into, [bytes(64)], out, geometry,
                    codec=codec, segment_cols=wide, samples=1, itemsize=4, predictor=1)
        long = lambda v: (4, 1, struct.pack("<I", v))
        for compression in (1, 5, 8, 32773):
            both(cheap, tiff(page(8, 8, compression=compression, t258=(3, 1, struct.pack("<H", 32)),
                                  t273=None, t279=None, t278=None, t322=long(wide), t323=long(rows),
                                  t324=long(200), t325=long(64)), tail=bytes(300)))
    """)


def test_sperr_stream_with_bit_planes_and_no_bits():
    # SPERR read the first bit from an empty buffer, and crashed now and then.
    _need("_sperr")
    _claims_child("""
        y, x = np.mgrid[:64, :64]
        whole = oc.get_codec("sperr").encode((np.sin(x / 9) * y).astype(np.float32))
        assert oc.read(whole, format="sperr").shape == (64, 64)
        header = 10 + 17 + 9
        empty = whole[:header - 8] + bytes(8)       # no bits declared
        for _ in range(200):
            for data in (empty, whole[:header], empty + whole[header:]):
                refuses(RuntimeError, oc.read, data, format="sperr")
        assert oc.read(whole[:header + 64], format="sperr").shape == (64, 64)
    """)


_ZFP_LIMIT = """
def limited(stream, maxbits):
    \"\"\"A fixed-rate stream whose header states other bits per block.\"\"\"
    head = int.from_bytes(stream[:12], "little") & ((1 << 84) - 1)
    return (head | (maxbits - 1) << 84).to_bytes(12, "little") + bytes(stream[12:])
"""


def test_zfp_refuses_blocks_smaller_than_what_they_start_with():
    # zfp subtracted the 9 or 12 bits that a float or double block starts
    # with from the limit, unsigned, and then read on past the input.
    _need("_zfp")
    _child("""
        for dtype, starts in ((np.float32, 9), (np.float64, 12)):
            whole = _zfp.encode(volume.astype(dtype), mode="rate", rate=8)
            n = _zfp.block_grid(whole)["n_blocks"]
            blocks = np.empty((n, 4, 4, 4), dtype)
            assert limited(whole, 512) == whole
            for maxbits in (1, 2, starts - 1):
                bad = limited(whole, maxbits)
                for data in (bad, bad[:12 + (n * maxbits + 7) // 8]):
                    for f, args in ((_zfp.decode, ()), (_zfp.block_grid, ()),
                                    (_zfp.decode_block, (n - 1,)),
                                    (_zfp.decode_block_range, (0, n, blocks))):
                        refuses(ZfpError, f, data, *args)
            good = limited(whole, starts)
            assert _zfp.decode(good).shape == volume.shape
            assert _zfp.decode_block(good, n - 1).shape == (4, 4, 4)
            _zfp.decode_block_range(good, 0, n, blocks)
    """, _PRELUDE + _ZFP + _ZFP_LIMIT)


def test_sperr_constant_chunk_with_fewer_values_than_it_covers():
    # SPERR copied the whole chunk out of an array of the declared count.
    _need("_sperr")
    _child("""
        from opencodecs.codecs import _sperr
        import opencodecs as oc
        codec = oc.get_codec("sperr")
        # SPERR adds a short remainder to the last chunk.
        for shape, chunks in (((64, 64, 64), 8), ((33, 45, 70), 2)):
            whole = bytes(codec.encode(np.full(shape, 7, np.float32), CHUNKS))
            assert (codec.decode(whole) == 7).all()
            at, found = 0, 0
            seven = struct.pack("<d", 7)
            while (at := whole.find(seven, at + 1)) >= 0:
                found += 1
                for count in (1, struct.unpack_from("<Q", whole, at - 8)[0] - 1):
                    bad = bytearray(whole)
                    struct.pack_into("<Q", bad, at - 8, count)
                    refuses((ValueError, RuntimeError), codec.decode, bytes(bad),
                            match="constant")
            assert found == chunks, found
    """.replace("CHUNKS", "chunk=(32, 32, 32)"))


def test_tiff_strips_that_leave_part_of_the_image_unwritten():
    _tiff_child("""
        long, longs = (lambda *v: struct.pack(f"<{len(v)}I", *v)), 4
        pixels = bytes(range(256)) * 2

        def strips(offsets, counts, kind=4, pack=long):
            # 16 rows of 16 in strips of 8 rows; the tables follow the IFD.
            tables = long(*offsets) + pack(*counts)
            return tiff(page(16, 16, rows=8,
                             t273=(4, len(offsets), long(400)),
                             t279=(kind, len(counts), long(400 + 4 * len(offsets)))),
                        tail=b"").ljust(400, b"\\0") + tables.ljust(200, b"\\0") + pixels

        good = strips((600, 728), (128, 128))
        got = oc.read(good, format="tiff")
        assert got.shape == (16, 16) and got.tobytes() == pixels[:256]

        # A count that belongs to no strip made up for the missing bytes.
        both(cheap, strips((600, 728), (128, 64, 64)))
        both(cheap, strips((600, 728), (64, 64, 128, 128)))
        both(cheap, strips((600, 700), (100, 100, 56)))
        # Counts of half a byte more than is copied.
        doubles = lambda *v: struct.pack(f"<{len(v)}d", *v)
        both(cheap, strips((600, 727), (127.5, 128.5), 12, doubles))

        # In 64 bits the sum wrapped to a number that passed.
        quads = lambda *v: struct.pack(f"<{len(v)}Q", *v)
        both(cheap, strips((600, 728), (128, 2**63 - 1), 16, quads))
        both(cheap, strips((600, 728), (2**63 - 1, 2**63 - 1), 16, quads))
    """)


def test_tiff_region_of_a_tile_smaller_than_its_place():
    _need("_png")
    _tiff_child("""
        jxl = oc.get_codec("jpeg").encode(np.full((8, 16), 200, np.uint8))
        entries = page(16, 16, compression=7, offset=300, nbytes=len(jxl))
        data = tiff(entries).ljust(300, b"\\0") + jxl
        with oc.open_pyramid(data, format="tiff") as r:
            got = r.read_region(0, y=(0, 8), x=(0, 16))
            assert got.shape == (8, 16)
            refuses((ValueError, RuntimeError), r.read_region, 0, y=(0, 16), x=(0, 16))
    """)
