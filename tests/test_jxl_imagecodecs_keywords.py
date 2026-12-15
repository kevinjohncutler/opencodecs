"""JPEG XL: imagecodecs.jpegxl_encode / jpegxl_decode keywords and layouts.

imagecodecs is the reference. Where both link the same libjxl version an
encode is compared byte for byte, through the registered codec (with
``level``) and the extension's ``encode`` (with ``quality``). Lossy
encodes that need a color conversion through libjxl's color management
system (primaries other than sRGB, or such primaries with a nonlinear
transfer) depend on which CMS libjxl was built with, so those compare
the header and the pixels within a tolerance, and our keyword path is
compared byte for byte with our own ``color=`` path instead.

Decode fixtures are written by imagecodecs, or by cjxl for the layouts
imagecodecs cannot write (RGB, RGBA, and LA with further extra channels).
"""

from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pytest

import opencodecs as oc

from _ic_reference import skip_if_old_imagecodecs  # noqa: E402

pytestmark = skip_if_old_imagecodecs

_jxl = pytest.importorskip("opencodecs.codecs._jxl")
imagecodecs = pytest.importorskip("imagecodecs")
if not hasattr(imagecodecs, "jpegxl_encode"):
    pytest.skip("imagecodecs has no JPEG XL", allow_module_level=True)

H, W = 37, 53
SAME_LIBJXL = imagecodecs.jpegxl_version() == f"libjxl {_jxl.libjxl_version()}"
needs_same_libjxl = pytest.mark.skipif(
    not SAME_LIBJXL, reason="byte equality needs the same libjxl version")


def _codec():
    return oc.get_codec("jpegxl")


def _rng(seed=0):
    return np.random.default_rng(seed)


def _u8(*shape, seed=0):
    return _rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _ours_both(a, **kw):
    """Encode through the codec and the extension; both must agree."""
    via_codec = _codec().encode(a, **kw)
    ext_kw = dict(kw)
    if "level" in ext_kw:
        ext_kw["quality"] = ext_kw.pop("level")
    via_ext = _jxl.encode(a, **ext_kw)
    assert via_codec == via_ext
    return via_codec


RGB8 = _u8(H, W, 3, seed=1)
RGBA8 = _u8(H, W, 4, seed=2)
GRAY16_12 = _rng(3).integers(0, 4096, (H, W), dtype=np.uint16)
PLANAR8 = _u8(3, H, W, seed=4)
PLANAR16_12 = _rng(5).integers(0, 4096, (4, H, W), dtype=np.uint16)
PLANAR_F32 = _rng(6).random((3, H, W), dtype=np.float32)
RGB_F32 = _rng(7).random((H, W, 3), dtype=np.float32)
RGB16 = RGB8.astype(np.uint16) * 257

BYTE_CASES = {
    "default": (RGB8, {}),
    "lossy": (RGB8, dict(level=80)),
    "decodingspeed": (RGB8, dict(level=80, decodingspeed=2)),
    "usecontainer": (RGB8, dict(usecontainer=True)),
    "bitspersample-12": (GRAY16_12, dict(bitspersample=12)),
    "bitspersample-5": (RGB8 >> 3, dict(bitspersample=5)),
    "bitspersample-full": (RGB8, dict(bitspersample=8)),
    "planar-u8": (PLANAR8, dict(planar=True)),
    "planar-separate": (PLANAR8, dict(planar="separate")),
    "planar-lossy": (PLANAR8, dict(planar=True, level=80)),
    "planar-u16-bps12": (PLANAR16_12, dict(planar=True, bitspersample=12)),
    "planar-f32": (PLANAR_F32, dict(planar=True)),
    "planar-hasalpha-false": (PLANAR8, dict(planar=True, hasalpha=False)),
    "planar-one-sample": (PLANAR8[:1], dict(planar=True)),
    "primaries-p3-lossless": (RGB8, dict(primaries="P3")),
    "transfer-pq-lossless": (RGB16, dict(transfer="PQ", primaries="BT2100")),
    "transfer-pq-lossy": (RGB16, dict(transfer="PQ", level=90)),
    "transfer-hlg-lossy": (RGB16, dict(transfer="HLG", level=90)),
    "transfer-linear-lossy": (RGB16, dict(transfer="linear", level=90)),
    "transfer-number": (RGB16, dict(transfer=16, level=90)),
    "gamma": (RGB8, dict(gamma=1 / 2.2)),
    "whitepoint-dci": (RGB_F32, dict(whitepoint="DCI", level=90)),
    "perceptual-on": (RGB8, dict(perceptualheuristics=True, level=90)),
    "photometric-gray": (RGB8[..., 0], dict(photometric="GRAY")),
    "photometric-rgb": (RGB8, dict(photometric="RGB")),
    "photometric-xyb": (RGB8, dict(photometric="XYB", level=80)),
    "photometric-unknown": (RGB8, dict(photometric="UNKNOWN")),
    "hasalpha-true": (RGBA8, dict(hasalpha=True)),
    "hasalpha-false": (RGB8, dict(hasalpha=False)),
}


def test_perceptual_heuristics_off_matches_imagecodecs_pixels():
    """Lossy float with perceptual heuristics off: compared by pixels.

    libjxl 0.13.0 reads uninitialized memory on this path: with macOS
    MallocPreScribble set, imagecodecs' own encode of one array gives two
    different byte strings across ten calls, and so does ours, so the
    bytes depend on what the heap held. The decoded images agree to
    within the lossy error either way.
    """
    a = RGB_F32 * 3
    kw = dict(perceptualheuristics=False, level=90)
    ours = _codec().decode(_codec().encode(a, **kw))
    theirs = imagecodecs.jpegxl_decode(imagecodecs.jpegxl_encode(a, **kw))
    assert ours.shape == theirs.shape == a.shape
    assert float(np.abs(ours - theirs).max()) < 0.05 * float(a.max())
    assert _codec().encode(a, **kw) != _codec().encode(
        a, perceptualheuristics=True, level=90)


def _lossy(kw):
    return kw.get("level") is not None and kw["level"] <= 100


def _range(a):
    return 1.0 if a.dtype.kind == "f" else float(np.iinfo(a.dtype).max)


@needs_same_libjxl
@pytest.mark.parametrize("name", list(BYTE_CASES))
def test_encode_bytes_match_imagecodecs(name):
    """Lossless encodes are imagecodecs' bytes exactly. Lossy ones are
    too wherever the two builds take the same SIMD path, which libjxl
    picks from the CPU at run time: on x86 CI runners some lossy paths
    (decodingspeed, PQ and HLG, a DCI white point) came out a few bytes
    apart from imagecodecs' build of the same libjxl while plain lossy
    matched. There a lossy stream must still carry the same header and
    decode to the same image within the lossy error."""
    a, kw = BYTE_CASES[name]
    ref = bytes(imagecodecs.jpegxl_encode(a, **kw))
    ours = _ours_both(a, **kw)
    if not _lossy(kw) or ours == ref:
        assert ours == ref
        out = _codec().decode(ref)
        theirs = imagecodecs.jpegxl_decode(ref)
        if _lossy(kw):
            # Lossy decodes of one stream round apart by a hair between
            # builds: one level in uint8, and up to 49 of 65535 measured
            # for PQ in uint16 on an x86 runner.
            assert np.abs(out.astype(float) - theirs).max() <= max(
                1.0 if out.dtype.kind != "f" else 0.0, 1e-3 * _range(a))
        else:
            assert np.array_equal(out, theirs)
        return
    assert imagecodecs.jpegxl_info(ours) == imagecodecs.jpegxl_info(ref)
    mine = imagecodecs.jpegxl_decode(ours).astype(float)
    theirs = imagecodecs.jpegxl_decode(ref).astype(float)
    assert mine.shape == theirs.shape
    assert np.abs(mine - theirs).mean() <= 0.01 * _range(a)


@pytest.mark.parametrize("name", ["planar-u8", "planar-u16-bps12",
                                  "planar-f32", "bitspersample-12"])
def test_lossless_layouts_round_trip_through_imagecodecs(name):
    """Pixels hold whatever libjxl builds the two sides link."""
    a, kw = BYTE_CASES[name]
    ours = _ours_both(a, **kw)
    assert np.array_equal(imagecodecs.jpegxl_decode(ours), a)
    info = imagecodecs.jpegxl_info(ours)
    if "bitspersample" in kw:
        assert info["bitspersample"] == kw["bitspersample"]


@pytest.mark.parametrize("kw,spec", [
    (dict(primaries="P3", level=90), dict(primaries=11, transfer=13)),
    (dict(primaries="BT2100", transfer="SRGB", level=90),
     dict(primaries=9, transfer=13)),
], ids=["p3", "bt2100-srgb"])
def test_cms_dependent_lossy_color(kw, spec):
    """Header fields match imagecodecs; pixels within the CMS tolerance.

    The keyword path is byte-identical to our color= path with the same
    fields, so a difference from imagecodecs comes from the CMS libjxl
    was built with (random noise in a wide gamut is its worst case).
    """
    from opencodecs.core.color import ColorSpec
    ref = imagecodecs.jpegxl_encode(RGB8, **kw)
    ours = _ours_both(RGB8, **kw)
    assert ours == _jxl.encode(RGB8, quality=kw["level"],
                               color=ColorSpec(**spec))
    keys = ("colorspace", "primaries", "transfer", "whitepoint", "xyb")
    ri, oi = imagecodecs.jpegxl_info(ref), imagecodecs.jpegxl_info(ours)
    assert {k: ri[k] for k in keys} == {k: oi[k] for k in keys}
    diff = np.abs(imagecodecs.jpegxl_decode(ref).astype(int)
                  - imagecodecs.jpegxl_decode(ours))
    assert diff.max() <= 32 and diff.mean() < 0.5


def test_keywords_equal_color_spec_when_not_hdr():
    a = RGB8
    assert (_jxl.encode(a, quality=90, primaries="P3")
            == _jxl.encode(a, quality=90, color="display-p3"))
    # Redundant keywords next to color= are accepted.
    assert (_jxl.encode(a, color="display-p3", primaries="P3")
            == _jxl.encode(a, color="display-p3"))


def test_pq_keywords_keep_imagecodecs_header():
    """color='rec2020-pq' adds HDR defaults; the keywords do not."""
    kw = dict(transfer="PQ", primaries="BT2100")
    ours = _jxl.encode(RGB16, quality=90, **kw)
    ref = imagecodecs.jpegxl_encode(RGB16, level=90, **kw)
    ki = imagecodecs.jpegxl_info(ours)
    ri = imagecodecs.jpegxl_info(ref)
    for k in ("primaries", "transfer", "whitepoint", "xyb"):
        assert ki[k] == ri[k]
    assert ki["xyb"]


def test_planar_animation_matches_imagecodecs_pixels():
    frames = _u8(2, 3, H, W, seed=8)
    ours = _jxl.encode(frames, animation=True, planar=True)
    ref = imagecodecs.jpegxl_encode(frames, planar=True)
    assert np.array_equal(imagecodecs.jpegxl_decode(ours), frames)
    assert np.array_equal(_codec().decode(ref), frames)
    assert np.array_equal(_codec().decode(ours), frames)


def test_writer_takes_the_keywords():
    w = _codec().writer(bits_per_sample=12)
    w.write_frame(GRAY16_12)
    assert w.close() == _jxl.encode(GRAY16_12, bitspersample=12)


# ---------------------------------------------------------------- decode


@pytest.mark.parametrize("a,kw", [
    (PLANAR8, dict(planar=True)),
    (PLANAR16_12, dict(planar=True, bitspersample=12)),
    (PLANAR_F32, dict(planar=True)),
    (_u8(2, H, W, seed=9), dict(planar=True)),
], ids=["u8", "u16-bps12", "f32", "two-planes"])
def test_decode_imagecodecs_planar_files(a, kw):
    ref = imagecodecs.jpegxl_encode(a, **kw)
    out = _codec().decode(ref)
    assert out.shape == a.shape
    assert np.array_equal(out, imagecodecs.jpegxl_decode(ref))
    assert np.array_equal(out, a)
    assert np.array_equal(_jxl.decode(ref, numthreads=1), a)
    with _codec().open(ref) as r:
        assert r.shape == a.shape


def _cjxl():
    for cand in (shutil.which("cjxl"), "/opt/homebrew/bin/cjxl",
                 "/usr/local/bin/cjxl"):
        if cand and os.path.exists(cand):
            return cand
    return None


def _pam(arr, types):
    h, w, d = arr.shape
    head = (f"P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH {d}\nMAXVAL 255\n"
            + "".join(f"TUPLTYPE {t}\n" for t in types) + "ENDHDR\n")
    return head.encode() + arr.tobytes()


@pytest.mark.skipif(_cjxl() is None, reason="cjxl not installed")
@pytest.mark.parametrize("types,want", [
    (["RGB", "Depth"], 3),
    (["RGB_ALPHA", "Depth"], 4),
    (["GRAYSCALE_ALPHA", "Thermal"], 2),
    (["GRAYSCALE", "Depth", "Optional"], "planar"),
], ids=["rgb+depth", "rgba+depth", "la+thermal", "gray+depth+optional"])
def test_decode_extra_channel_layouts(tmp_path, types, want):
    depth = {3: 4, 4: 5, 2: 3, "planar": 3}[want]
    a = _u8(H, W, depth, seed=10)
    src, dst = tmp_path / "in.pam", tmp_path / "out.jxl"
    src.write_bytes(_pam(a, types))
    subprocess.run([_cjxl(), str(src), str(dst), "-d", "0", "--quiet"],
                   check=True, capture_output=True)
    data = dst.read_bytes()
    ref = imagecodecs.jpegxl_decode(data)
    out = _codec().decode(data)
    assert np.array_equal(out, ref)
    if want == "planar":
        assert out.shape == (depth, H, W)
        assert np.array_equal(out, np.moveaxis(a, -1, 0))
    else:
        assert out.shape == (H, W, want)
        assert np.array_equal(out, a[..., :want])


def test_decode_color_conversion_matches_imagecodecs():
    lossy = imagecodecs.jpegxl_encode(RGB8, level=80)
    for kw in (dict(transfer="LINEAR"), dict(gamma=0.5),
               dict(transfer="SRGB"), dict(whitepoint="D65")):
        ref = imagecodecs.jpegxl_decode(lossy, **kw)
        out = _codec().decode(lossy, **kw)
        assert out.dtype == ref.dtype
        # Lossy decodes of one stream can round one level apart between
        # builds (libjxl's SIMD path depends on the CPU), as the README
        # notes for Linux.
        assert np.abs(out.astype(int) - ref).max() <= 1, kw
    with _jxl.JxlReader(lossy, transfer="LINEAR") as r:
        assert r.color["transfer_function"] == 8
        r.read()


def test_decode_color_refusals_and_no_ops():
    lossless = imagecodecs.jpegxl_encode(RGB8)
    with pytest.raises(ValueError, match="non-XYB"):
        _codec().decode(lossless, transfer="LINEAR")
    # Asking the encoding the image already has is not a change.
    plain = _codec().decode(lossless)
    assert np.array_equal(_codec().decode(lossless, transfer="SRGB"), plain)
    gray = imagecodecs.jpegxl_encode(RGB8[..., 0])
    assert np.array_equal(_codec().decode(gray, primaries="P3"),
                          imagecodecs.jpegxl_decode(gray, primaries="P3"))
    with pytest.raises(ValueError):
        _codec().decode(lossless, transfer="GAMMA")
    with pytest.raises(ValueError):
        _codec().decode(lossless, primaries="CUSTOM")


def test_keeporientation_spelling():
    data = imagecodecs.jpegxl_encode(RGB8)
    assert np.array_equal(_codec().decode(data, keeporientation=True),
                          imagecodecs.jpegxl_decode(data,
                                                    keeporientation=True))
    with pytest.raises(ValueError, match="conflicts"):
        _jxl.decode(data, keep_orientation=True, keeporientation=False)


def test_planar_decode_refuses_downsample():
    data = imagecodecs.jpegxl_encode(PLANAR8, planar=True)
    with pytest.raises(NotImplementedError):
        _jxl.decode(data, downsample=2)


# --------------------------------------------------------------- refusals


@pytest.mark.parametrize("a,kw,exc", [
    (RGB8, dict(bitspersample=9), ValueError),
    (GRAY16_12, dict(bitspersample=8), ValueError),
    (RGB_F32, dict(bitspersample=16), ValueError),
    (np.full((H, W), 5000, np.uint16), dict(bitspersample=12), ValueError),
    (RGB8, dict(bitspersample=0), ValueError),
    (RGB8, dict(hasalpha=True), ValueError),
    (RGBA8, dict(hasalpha=False), ValueError),
    (PLANAR8, dict(planar=True, hasalpha=True), ValueError),
    (PLANAR8, dict(planar=True, photometric="RGB"), NotImplementedError),
    (RGB8[..., 0], dict(planar=True), ValueError),
    (_u8(2, 3, H, W), dict(planar=True), ValueError),
    (RGB8[..., 0], dict(photometric="RGB"), ValueError),
    (RGB8, dict(photometric="GRAY"), NotImplementedError),
    (RGB8, dict(photometric="CMYK"), ValueError),
    (RGB8, dict(primaries="CUSTOM"), ValueError),
    (RGB8, dict(whitepoint="CUSTOM"), ValueError),
    (RGB8, dict(transfer="GAMMA"), ValueError),
    (RGB8, dict(gamma=2.2), ValueError),
    (RGB8, dict(gamma=0.45, transfer="SRGB"), ValueError),
    (RGB8, dict(photometric="XYB", primaries="P3"), ValueError),
    (RGB8, dict(primaries="P4"), ValueError),
    (RGB8, dict(primaries=5), ValueError),
    (RGB8, dict(primaries=True), TypeError),
    (RGB8, dict(planar="sideways"), ValueError),
    (RGB8, dict(color="display-p3", primaries="BT2100"), ValueError),
    (RGB8, dict(decoding_speed=1, decodingspeed=2), ValueError),
    (RGB8, dict(container=False, usecontainer=True), ValueError),
], ids=lambda v: v.__name__ if isinstance(v, type) else None)
def test_encode_refusals(a, kw, exc):
    with pytest.raises(exc):
        _jxl.encode(a, **kw)


def test_icc_profile_and_color_keywords_conflict():
    icc = imagecodecs.jpegxl_info(imagecodecs.jpegxl_encode(RGB8))["iccprofile"]
    with pytest.raises(ValueError, match="icc_profile"):
        _jxl.encode(RGB8, icc_profile=icc, primaries="P3")


def test_planar_frames_must_keep_their_shape():
    w = _jxl.JxlWriter(animation=True, planar=True)
    w.write_frame(PLANAR8)
    with pytest.raises(ValueError, match="does not match"):
        w.write_frame(PLANAR8[:2])
    w.abort()
