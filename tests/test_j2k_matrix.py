"""Lossless JPEG 2000 and HTJ2K over the whole input space.

Each cell of the matrix is one image and one set of encoder options. It
must come back exactly, through this package's decoder and through
imagecodecs', or be refused at encode time for one of the known library
limits. Nothing in between: both codecs hold slides and medical images.

The suite runs a fixed sample. ``OPENCODECS_J2K_MATRIX=all`` runs every
cell (hours), and a number runs a sample of that many cells per codec.
"""

import functools
import math
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

import opencodecs as oc
from opencodecs import get_codec

try:
    import imagecodecs
    # Older releases read some options and layouts differently.
    if tuple(int(v) for v in imagecodecs.__version__.split(".")[:2]) < (2026, 11):
        imagecodecs = None
except ImportError:
    imagecodecs = None

SIZES = ((1, 1), (1, 53), (53, 1), (7, 5), (64, 64), (13, 2053), (257, 129),
         (1025, 513))
CONTENTS = ("zeros", "low", "high", "middle", "ramp", "checker", "noise",
            "sparse", "labels")
# Components, and whether the color transform is on; None is the default.
COMPONENTS = ((1, None), (2, None), (3, None), (3, False), (4, None),
              (4, False), (5, None))
BLOCKS = (None, (4, 4), (1024, 4), (4, 1024), (512, 8), (32, 32), (16, 256))

#: What may be refused, and why; anything else that raises is a failure.
REFUSALS = {
    "jpeg2k": {
        "over 24 bits": r"keeps 32-bit samples only within",
        "24-bit jumps overflow OpenJPEG": r"neighboring samples differ",
    },
    "htj2k": {
        "blocks over 1022 wide overrun OpenJPH": r"wider than 1022 samples",
    },
}


def _precisions(codec):
    """(dtype, declared precision) pairs each encoder takes."""
    for size in (1, 2, 4):
        bits = 8 * size
        first, last = 1, bits
        if codec == "jpeg2k":
            first, last = {1: (1, 8), 2: (9, 16), 4: (17, 26)}[size]
        for kind in "ui":
            for precision in range(first, last + 1):
                yield f"{kind}{size}", precision
            yield f"{kind}{size}", None


def _geometries(codec):
    """(size, options that depend on it)."""
    for height, width in SIZES:
        tiles = [None]
        if codec == "htj2k":
            tiles += [(w, h) for w, h in ((33, 17), (64, 64), (512, 512))
                      if w < width or h < height]
            # Tiles of 33 x 17 in the largest image are 1000 files' work.
            if height > 1000:
                tiles.remove((33, 17))
        for tile in tiles:
            side = min(height, width, *(tile or (height, width)))
            levels = int(math.log2(side))
            options = {} if tile is None else {"tile": tile}
            yield (height, width), options
            # Every count the size allows and one past it, which is clamped.
            for resolutions in range(1, levels + 3):
                yield (height, width), dict(options, resolutions=resolutions)
            if codec == "htj2k" and height < 257:
                for num_decomp in (levels + 2, 32):
                    yield (height, width), dict(options, num_decomp=num_decomp)


@functools.lru_cache(maxsize=None)
def axes(codec):
    return (tuple(_geometries(codec)), tuple(_precisions(codec)), COMPONENTS,
            CONTENTS, BLOCKS if codec == "htj2k" else ("jp2", "j2k"), "<>")


def count(codec):
    return math.prod(len(axis) for axis in axes(codec))


def cell(codec, index):
    chosen = []
    for axis in axes(codec):
        index, i = divmod(index, len(axis))
        chosen.append(axis[i])
    return chosen


def limits(dtype, precision):
    bits = precision or 8 * int(dtype[1])
    if dtype[0] == "i":
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return 0, (1 << bits) - 1


@functools.lru_cache(maxsize=256)
def image(shape, content, low, high):
    """int64 samples of every value from low to high that `content` needs."""
    rng = np.random.default_rng(len(content) + shape[0])
    y, x = np.indices(shape[:2])
    c = np.arange(shape[2]) if len(shape) == 3 else 0
    if len(shape) == 3:
        y, x = y[..., None], x[..., None]
    span = high - low
    if content == "zeros":
        a = np.zeros(shape, np.int64)
    elif content == "low":
        a = np.full(shape, low)
    elif content == "high":
        a = np.full(shape, high)
    elif content == "middle":
        a = np.full(shape, low + (span + 1) // 2)
    elif content == "ramp":
        a = low + (x + y + c) * max(1, span // (sum(shape[:2]) + 4)) % (span + 1)
    elif content == "checker":
        a = np.where((x + y + c) % 2, high, low)
    elif content == "noise":
        a = rng.integers(low, high, shape, endpoint=True)
    elif content == "sparse":
        a = np.where(rng.random(shape) < 0.02, high, low)
    else:
        a = low + ((x // 9) * 7 + (y // 11) * 13 + c) % (min(span, 3000) + 1)
    return np.broadcast_to(a, shape).astype(np.int64)


def run(codec, index):
    """One cell: None when exact, a refusal's name, or a failure message."""
    ((size, options), (dtype, precision), (components, transform), content,
     extra, order) = cell(codec, index)
    options = dict(options)
    low, high = limits(dtype, precision)
    if codec == "jpeg2k":
        options["codec"] = extra
        options["numthreads"] = 1
        if transform is not None:
            options["mct"] = transform
        # Without bitspersample= the encoder says what it holds.
        if dtype[1] == "4" and precision is None:
            low, high = limits(dtype, 24)
    else:
        if extra is not None:
            options["block_size"] = extra
        if transform is not None:
            options["rgb"] = transform
    if precision is not None:
        options["bitspersample"] = precision
    shape = size if components == 1 else (*size, components)
    expected = image(shape, content, low, high)
    what = f"{dtype} {shape} {content} {options} order {order}"
    try:
        data = get_codec(codec).encode(expected.astype(order + dtype), **options)
    except Exception as error:
        for name, pattern in REFUSALS[codec].items():
            if re.search(pattern, str(error)):
                return "refused: " + name
        return f"FAILED {what}: {type(error).__name__}: {error}"
    decoders = [("opencodecs", get_codec(codec).decode)]
    # imagecodecs.htj2k_decode has no numthreads=.
    threads = {"numthreads": 1} if codec == "jpeg2k" else {}
    if imagecodecs is not None:
        decoders.append(("imagecodecs", getattr(imagecodecs, codec + "_decode")))
    for name, decode in decoders:
        try:
            got = decode(data, planar=False, **threads)
        except Exception as error:
            return f"FAILED {what}: {name}: {type(error).__name__}: {error}"
        bits = precision or 8 * int(dtype[1])
        if (got.dtype.kind != dtype[0] or 8 * got.dtype.itemsize < bits
                or got.shape != shape):
            return f"FAILED {what}: {name}: {got.dtype} {got.shape}"
        if not np.array_equal(got, expected):
            wrong = got != expected
            return (f"FAILED {what}: {name}: {int(wrong.sum())} of {got.size} "
                    f"samples, {expected[wrong][0]} came back as {got[wrong][0]}")
    return None


def sample(codec, n):
    """n cells spread over the matrix, the same ones every time."""
    total = count(codec)
    step = int(total * 0.6180339887) | 1
    while math.gcd(step, total) != 1:
        step += 2
    return [i * step % total for i in range(min(n, total))]


@pytest.mark.parametrize("codec", ["jpeg2k", "htj2k"])
def test_lossless_is_exact_or_refused(codec):
    if not oc.has_codec(codec):
        pytest.skip(f"{codec} is not in this build")
    asked = os.environ.get("OPENCODECS_J2K_MATRIX", "500")
    cells = range(count(codec)) if asked == "all" else sample(codec, int(asked))
    failures = []
    exact = 0
    for index in cells:
        result = run(codec, index)
        if result is None:
            exact += 1
        elif result.startswith("FAILED"):
            failures.append(f"cell {index}: {result}")
    assert not failures, "\n".join(failures[:20])
    # The refusals are corners, not the way out.
    assert exact > 0.9 * len(cells)


# ---------------------------------------------------------------------------
# The images that take most room in a wavelet band
# ---------------------------------------------------------------------------


def _filters(level):
    """The 5/3 wavelet's low and high analysis filters after `level` steps."""
    x = np.eye(max(64, 16 << level))
    for _ in range(level):
        s, d = x[0::2].copy(), x[1::2].copy()
        d -= (s + np.roll(s, -1, 0)) / 2
        s += (d + np.roll(d, 1, 0)) / 4
        x = s
    return s[len(s) // 2], d[len(d) // 2]


@pytest.mark.parametrize("codec", ["jpeg2k", "htj2k"])
@pytest.mark.parametrize("bits", [1, 2, 3, 4, 8, 12, 16])
def test_worst_case_of_every_band_is_exact(codec, bits):
    """Extreme samples in the pattern of a band's filter give it the largest
    coefficient there is. Noise does not come near it."""
    if not oc.has_codec(codec):
        pytest.skip(f"{codec} is not in this build")
    codec = get_codec(codec)
    top = (1 << bits) - 1
    dtype = "u1" if bits <= 8 else "u2"
    rng = np.random.default_rng(bits)
    for level in (1, 2, 3, 4):
        low, high = _filters(level)
        for band in (np.outer(low, low), np.outer(low, high),
                     np.outer(high, high)):
            for sign in (1, -1):
                a = np.where(band * sign > 0, top, 0)
                a = np.where(band == 0, rng.integers(0, 2, a.shape) * top, a)
                gray = a.astype(dtype)
                color = np.stack([a, top - a, a], -1).astype(dtype)
                for image in (gray, color):
                    for resolutions in (level + 1, 6):
                        data = codec.encode(image, bitspersample=bits,
                                            resolutions=resolutions)
                        got = codec.decode(data, planar=False)
                        assert np.array_equal(got, image), (level, sign)


# ---------------------------------------------------------------------------
# Lossy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec, name, settings", [
    ("jpeg2k", "level", (25, 40, 55, 70, 90)),
    ("jpeg2k", "ratio", (60, 20, 8, 3, 1.5)),
    ("htj2k", "level", (0.1, 0.01, 0.001, 0.0001, 0.00002)),
    ("htj2k", "level", (5, 30, 60, 90, 99)),
])
@pytest.mark.parametrize("dtype, bits", [
    ("u1", 8), ("i1", 8), ("u1", 4), ("u2", 16), ("i2", 16), ("u2", 12),
    ("i2", 12), ("u4", 20), ("i4", 20), ("u4", 24), ("i4", 24), ("u4", 32),
    ("i4", 32)])
@pytest.mark.parametrize("components", [1, 3])
def test_lossy_improves_with_quality(codec, name, settings, dtype, bits,
                                     components):
    if not oc.has_codec(codec):
        pytest.skip(f"{codec} is not in this build")
    if codec == "jpeg2k" and bits == 32:
        with pytest.raises(ValueError):
            get_codec(codec).encode(np.full((8, 8), 1 << 30, dtype), level=50)
        return
    shape = (120, 150) if components == 1 else (120, 150, 3)
    low, high = limits(dtype, bits)
    y, x = np.indices(shape[:2])
    a = 2 + np.sin(x / 17) + np.cos(y / 11)
    a += np.random.default_rng(0).normal(0, 0.03, a.shape)
    a = np.clip(a / 4.2, 0, 1)
    if components == 3:
        a = np.stack([a, a[::-1], 1 - a], -1)
    a = (low + np.round(a * (high - low))).astype(np.int64).astype(dtype)
    options = {} if dtype[1] == "4" else {"bitspersample": bits}
    peak = high - low
    before = 0
    for value in settings:
        data = get_codec(codec).encode(a, **{name: value}, **options)
        got = get_codec(codec).decode(data, planar=False)
        assert got.dtype == a.dtype and got.shape == a.shape
        error = ((got.astype(float) - a.astype(float)) ** 2).mean()
        psnr = 10 * np.log10(peak ** 2 / error) if error else 1000
        # Half a dB of slack, for steps of the rate control.
        # Under 10 dB something is wrong with the bytes or the precision.
        assert psnr > 10 and psnr > before - 0.5, (value, psnr, before)
        if codec == "jpeg2k" and name == "level":
            # The target, or what rounding to integers leaves.
            assert psnr > min(value - 2, 6 * bits)
        before = max(before, psnr)
    assert before > (28 if bits == 4 else 45)


# ---------------------------------------------------------------------------
# Files from the libraries' own command-line encoders
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (shutil.which("opj_compress")
                         and shutil.which("opj_decompress")),
                    reason="needs OpenJPEG's command-line tools")
@pytest.mark.parametrize("bits", [2, 8, 12, 16])
@pytest.mark.parametrize("sign", ["u", "s"])
def test_files_from_opj_compress(bits, sign, tmp_path):
    """Tiles, offsets, quality layers, precincts, and coding styles that no
    encoder here writes, decoded as opj_decompress does."""
    width, height = 97, 61
    dtype = ("i" if sign == "s" else "u") + ("1" if bits <= 8 else "2")
    low, high = limits(dtype, bits)
    codec = get_codec("jpeg2k")
    source, coded, back = (tmp_path / n for n in ("in.raw", "a.jp2", "out.raw"))
    decoded = 0
    for components in (1, 3, 4):
        a = np.random.default_rng(bits).integers(
            low, high, (components, height, width), endpoint=True).astype(dtype)
        source.write_bytes(a.astype(">" + dtype).tobytes())
        for lossless, options in (
                (True, "-t 40,40 -d 7,5 -T 3,2"), (True, "-r 20,10,1"),
                (True, "-c [64,64],[32,32] -p RPCL"), (True, "-n 1"),
                (True, "-SOP -EPH -M 63"), (True, "-n 3 -b 16,8"),
                (False, "-I -q 30,40,50")):
            for path in (coded, back):
                path.unlink(missing_ok=True)
            subprocess.run(
                ["opj_compress", "-i", source, "-o", coded, "-F",
                 f"{width},{height},{components},{bits},{sign}",
                 *options.split()], capture_output=True)
            if not coded.exists():
                continue            # a combination the tool refuses
            decoded += 1
            got = codec.decode(coded, planar=True)
            assert got.dtype == a.dtype
            if lossless:
                np.testing.assert_array_equal(got.ravel(), a.ravel(), options)
            subprocess.run(["opj_decompress", "-i", coded, "-o", back],
                           capture_output=True, check=True)
            # The tool writes the machine's order, and signed samples
            # without extending the sign.
            other = np.frombuffer(back.read_bytes(), dtype).astype(int)
            mask = (1 << bits) - 1
            np.testing.assert_array_equal(
                got.ravel().astype(int) & mask, other & mask, options)
    assert decoded
