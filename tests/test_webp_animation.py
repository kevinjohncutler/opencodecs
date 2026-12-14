"""Animated WebP, which this codec did not read at all.

An animation decoded as its first frame with nothing saying the rest
existed. Reading it needs libwebpdemux, a separate library from libwebp
but not an optional one: libwebp's CMakeLists adds the webpdemux target
and installs it unconditionally.

imagecodecs writes the fixtures and supplies the expected values. It
links its own libwebp and is the reference this project is measured
against elsewhere, so bit-identical agreement is a real constraint,
where a round trip through our own encoder would pass on a symmetric
bug.

WebP frames are sub-rectangles with disposal and blending rules, so
frame N genuinely requires the ones before it and chunked stays False.
The tests check that the flag and the reader agree about that rather
than pretending otherwise.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import opencodecs as oc
from _ic_reference import skip_if_old_imagecodecs  # noqa: E402

imagecodecs = pytest.importorskip("imagecodecs")
pytestmark = [skip_if_old_imagecodecs, pytest.mark.skipif(
    not oc.has_codec("webp"), reason="libwebp not built here")]

N = 5


@pytest.fixture(scope="module")
def codec():
    return oc.get_codec("webp")


@pytest.fixture(scope="module")
def frames():
    return np.random.default_rng(0).integers(
        0, 255, (N, 32, 48, 3)).astype("u1")


@pytest.fixture(scope="module")
def animation(frames):
    """imagecodecs writes the fixture -- when its build can.

    Encoding a 4-D stack as an animation is newer than some
    imagecodecs releases: older ones raise "invalid data shape,
    strides, or dtype" from _webp.pyx. That is a property of the
    installed reference library, not of this package, so it skips.
    The corpus test at the bottom of this file covers the real case
    with a file libwebp itself wrote, and does not depend on the
    reference encoder at all.
    """
    try:
        blob = imagecodecs.webp_encode(frames, lossless=True)
    except (ValueError, TypeError) as exc:
        pytest.skip(f"this imagecodecs cannot encode a WebP animation: {exc}")
    ref = np.asarray(imagecodecs.webp_decode(blob, index=None))
    if ref.ndim != 4 or ref.shape[0] != N:
        pytest.skip("this imagecodecs did not write a multi-frame WebP")
    return blob, ref


def _as_rgba(a):
    """Our reader always returns RGBA; imagecodecs may return RGB."""
    if a.shape[-1] == 4:
        return a
    alpha = np.full(a.shape[:-1] + (1,), 255, dtype=a.dtype)
    return np.concatenate([a, alpha], axis=-1)


def test_frame_count_sees_every_frame(codec, animation):
    blob, ref = animation
    assert codec.frame_count(blob) == len(ref)


def test_a_still_reports_one_frame(codec, frames):
    assert codec.frame_count(codec.encode(frames[0], lossless=True)) == 1


def test_frames_are_bit_identical_to_imagecodecs(codec, animation):
    blob, ref = animation
    with codec.open(blob) as r:
        assert r.n_frames == len(ref)
        assert np.array_equal(np.stack(list(r.iter_frames())), _as_rgba(ref))


def test_indexing_matches_iteration(codec, animation):
    blob, ref = animation
    with codec.open(blob) as r:
        walked = list(r.iter_frames())
        for i in range(r.n_frames):
            assert np.array_equal(r[i], walked[i])


def test_negative_and_out_of_range(codec, animation):
    blob, ref = animation
    n = len(ref)
    with codec.open(blob) as r:
        assert np.array_equal(r[-1], r[n - 1])
        assert np.array_equal(r[-n], r[0])
        for bad in (n, n + 2, -n - 1):
            with pytest.raises(IndexError):
                r[bad]


def test_timestamps_increase(codec, animation):
    blob, _ = animation
    with codec.open(blob) as r:
        assert len(r.timestamps) == r.n_frames
        assert all(b > a for a, b in zip(r.timestamps, r.timestamps[1:]))


def test_read_stacks_an_animation_and_not_a_still(codec, animation, frames):
    blob, ref = animation
    with codec.open(blob) as r:
        assert r.read().shape == _as_rgba(ref).shape
    still = codec.encode(frames[0], lossless=True)
    with codec.open(still) as r:
        assert r.read().shape == frames[0].shape
        assert np.array_equal(r.read(), codec.decode(still))


def test_decode_returns_every_frame_of_an_animation(codec, animation):
    """This used to raise "WebP decode failed".

    An animation decodes to the whole stack, which is what `gif` has
    always returned for a time sequence and what imagecodecs returns
    for the same file. Returning frame 0 would silently discard the
    rest -- the exact complaint that motivated reading animations.
    """
    blob, ref = animation
    got = codec.decode(blob)
    assert got.ndim == 4 and got.shape[0] == len(ref)
    # Every canvas is opaque, so decode gives RGB like imagecodecs;
    # the reader's frames are the RGBA canvas libwebp composes.
    assert got.shape == ref.shape and got.shape[-1] == 3
    assert np.array_equal(got, ref)
    with codec.open(blob) as r:
        assert np.array_equal(_as_rgba(got), np.stack(list(r.iter_frames())))


def test_decode_of_a_still_is_unchanged(codec, frames):
    still = codec.encode(frames[0], lossless=True)
    assert np.array_equal(codec.decode(still), frames[0])


def test_a_corrupt_still_still_raises(codec, frames):
    """The animation fallback must not swallow a real decode failure."""
    still = bytearray(codec.encode(frames[0], lossless=True))
    still[20:60] = b"\x00" * 40
    with pytest.raises(Exception):
        codec.decode(bytes(still))


def test_chunked_is_false_and_the_reader_says_so(codec, animation):
    """WebP frames carry disposal state, so random access cannot be
    cheap. The flag and the reader must agree rather than one of them
    advertising something the other does not do."""
    blob, _ = animation
    assert codec.chunked is False
    with codec.open(blob) as r:
        assert r.is_chunked is False


def test_an_alpha_animation_survives(codec):
    rgba = np.random.default_rng(4).integers(
        0, 255, (3, 24, 32, 4)).astype("u1")
    try:
        blob = imagecodecs.webp_encode(rgba, lossless=True)
    except (ValueError, TypeError) as exc:
        pytest.skip(f"this imagecodecs cannot encode a WebP animation: {exc}")
    ref = np.asarray(imagecodecs.webp_decode(blob, index=None))
    with codec.open(blob) as r:
        assert r.shape[-1] == 4
        assert np.array_equal(np.stack(list(r.iter_frames())), _as_rgba(ref))


# --------------------------------------------------------------------
# A real animated WebP, written by libwebp rather than by imagecodecs.
# --------------------------------------------------------------------

CORPUS = pathlib.Path(__file__).resolve().parent.parent / ".test_data"
BANANA = CORPUS / "webp" / "animated_alpha_banana.webp"
needs_corpus = pytest.mark.skipif(
    not BANANA.is_file(),
    reason="fetch the webp_google corpus entry first")


@needs_corpus
def test_a_third_party_animation_reads(codec):
    """The fixtures above are written by imagecodecs, which links the
    same libwebp we do. This one comes from the webmproject downloads,
    so it carries a real encoder's choices: VP8X, 8 frames, and an
    alpha channel that changes between them."""
    data = BANANA.read_bytes()
    assert data[12:16] == b"VP8X", "expected the extended (alpha/anim) form"
    assert codec.frame_count(data) == 8
    with codec.open(data) as r:
        assert r.n_frames == 8
        assert r.shape == (1050, 990, 4)
        frames = list(r.iter_frames())
    # Every frame differs, and the alpha is genuinely per-frame rather
    # than a constant plane bolted on.
    assert len({f.tobytes() for f in frames}) == 8
    assert len({int(f[..., 3].sum()) for f in frames}) > 1
    assert frames[0][..., 3].min() == 0 and frames[0][..., 3].max() == 255


@needs_corpus
def test_decode_of_the_third_party_animation_is_the_whole_stack(codec):
    """And agrees with imagecodecs on the same file, frame for frame."""
    data = BANANA.read_bytes()
    got = codec.decode(data)
    assert got.shape == (8, 1050, 990, 4)
    ref = np.asarray(imagecodecs.webp_decode(data))
    assert np.array_equal(got, ref)


# ---------------------------------------------------------------------------
# Animated encode: a (frames, H, W, C) array, with imagecodecs' delay.
# ---------------------------------------------------------------------------


def _anim_frames(channels, seed=41):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (N, 29, 43, channels), dtype=np.uint8)


def _ic_anim_encode(frames, **kwargs):
    try:
        return bytes(imagecodecs.webp_encode(frames, **kwargs))
    except Exception as exc:  # an imagecodecs build without WebPAnimEncoder
        pytest.skip(f"this imagecodecs cannot encode a WebP animation: {exc}")


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("kwargs", [
    {}, {"level": 80}, {"delay": 40}, {"level": 60, "method": 2, "delay": 250},
])
def test_animated_encode_matches_imagecodecs(codec, channels, kwargs):
    """Same frames and keywords, same bytes when both link one libwebp."""
    from opencodecs.codecs import _webp
    frames = _anim_frames(channels)
    ours = codec.encode(frames, **kwargs)
    theirs = _ic_anim_encode(frames, **kwargs)
    if imagecodecs.webp_version() == _webp.version():
        assert ours == theirs
    assert codec.frame_count(ours) == N
    got = codec.decode(ours)
    np.testing.assert_array_equal(got, imagecodecs.webp_decode(ours))
    if "level" not in kwargs:
        np.testing.assert_array_equal(got[..., :channels], frames)


def test_animated_encode_delays(codec):
    frames = _anim_frames(3)
    # libwebp reports each frame's end time.
    assert codec.open(codec.encode(frames)).timestamps == [
        100 * (i + 1) for i in range(N)]
    assert codec.open(codec.encode(frames, delay=70)).timestamps == [
        70 * (i + 1) for i in range(N)]
    assert codec.open(codec.encode(frames, delay=[10, 20, 30, 40, 50])
                      ).timestamps == [10, 30, 60, 100, 150]
    with pytest.raises(ValueError):
        codec.encode(frames, delay=0)
    with pytest.raises(ValueError):
        codec.encode(frames, delay=[10, 20])
    # One frame is a still and the delay is ignored, as in imagecodecs.
    assert codec.encode(frames[:1], delay=70) == codec.encode(frames[0])
