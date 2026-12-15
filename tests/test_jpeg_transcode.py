"""jpeg_transcode and jpeg_merge, against imagecodecs 2026.11.11.

The implementation is this package's own; imagecodecs is the reference
for behavior. Where both link the same libjpeg-turbo the streams must be
identical byte for byte, which is a stronger check than decoding them:
the same coefficients, tables, markers and restart layout.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

import opencodecs as oc

pytest.importorskip("opencodecs.codecs._jpegtran")
imagecodecs = pytest.importorskip("imagecodecs")
if not hasattr(imagecodecs, "jpeg_transcode"):
    pytest.skip("imagecodecs older than 2026.11.11", allow_module_level=True)

from opencodecs.codecs._jpeg import JpegError  # noqa: E402

from opencodecs.codecs import _jpegtran  # noqa: E402

# The same libjpeg-turbo release on both sides is what makes byte-for-byte
# equality the right test; otherwise the decoded images are compared.
_SAME_LIBJPEG = imagecodecs.jpeg_version().split("/")[0] == _jpegtran.version()


def _image(shape, seed=0):
    y, x = np.mgrid[:shape[0], :shape[1]]
    rng = np.random.default_rng(seed)
    base = (np.sin(x / 7.0) * np.cos(y / 5.0) + 1) * 110
    if len(shape) == 2:
        return (base + rng.integers(0, 20, shape)).astype(np.uint8)
    out = np.stack([base, base[::-1], base[:, ::-1]], -1)
    return (out + rng.integers(0, 20, shape)).astype(np.uint8)


def _both(*args, **kwargs):
    ours = oc.jpeg_transcode(*args, **kwargs)
    theirs = bytes(imagecodecs.jpeg_transcode(*args, **kwargs))
    if _SAME_LIBJPEG:
        assert ours == theirs, kwargs
    else:
        np.testing.assert_array_equal(imagecodecs.jpeg_decode(ours),
                                      imagecodecs.jpeg_decode(theirs))
    return ours


def _decode(b):
    return imagecodecs.jpeg_decode(b, fancyupsampling=False)


RGB = _image((67, 83, 3))
GRAY = _image((67, 83))


@pytest.mark.parametrize("subsampling", ["444", "422", "420"])
@pytest.mark.parametrize("kwargs", [
    {}, dict(optimize=True), dict(optimize=False), dict(progressive=True),
    dict(progressive=True, optimize=False), dict(arithmetic=True),
    dict(restart=1), dict(restart=3, optimize=True), dict(grayscale=True),
    dict(copy="none"), dict(copy="comments"), dict(copy="icc"),
    dict(crop=(16, 16, 32, 48)), dict(crop=(16, 32, 0, 0)),
    dict(crop=(0, 0, 100, 120)), dict(crop=(0, 0, 0, 0)),
])
def test_single_stream_matches_imagecodecs(subsampling, kwargs):
    e = bytes(imagecodecs.jpeg_encode(RGB, level=90, subsampling=subsampling))
    t = _both(e, **kwargs)
    if "crop" not in kwargs and "grayscale" not in kwargs:
        np.testing.assert_array_equal(_decode(t), _decode(e))


def test_gray_12bit_and_progressive_input():
    e = bytes(imagecodecs.jpeg_encode(GRAY, level=90))
    assert _decode(_both(e)).shape == GRAY.shape
    p = _both(e, progressive=True)
    np.testing.assert_array_equal(_decode(_both(p)), _decode(e))
    g16 = (GRAY.astype(np.uint16) * 16)
    e12 = bytes(imagecodecs.jpeg_encode(g16, level=95, bitspersample=12))
    np.testing.assert_array_equal(imagecodecs.jpeg_decode(_both(e12)),
                                  imagecodecs.jpeg_decode(e12))


def test_markers_are_copied_like_imagecodecs():
    e = bytes(imagecodecs.jpeg_encode(RGB, level=90))
    icc = b"ICC_PROFILE\x00\x01\x01" + b"iccdata"
    extra = (b"\xff\xe2" + (len(icc) + 2).to_bytes(2, "big") + icc
             + b"\xff\xe2\x00\x0bFPXR\x00abcd" + b"\xff\xfe\x00\x07hello"
             + b"\xff\xe1\x00\x08Exif\x00\x00")
    w = e[:20] + extra + e[20:]
    for copy in (None, "all", "comments", "icc", "none"):
        t = _both(w, copy=copy)
        assert (icc in t) == (copy in (None, "all", "icc"))
        assert (b"FPXR" in t) == (copy in (None, "all"))
        assert (b"hello" in t) == (copy in (None, "all", "comments"))


@pytest.mark.parametrize("subsampling", ["444", "420"])
@pytest.mark.parametrize("itype", ["rgb", "gray"])
def test_tiles_arrange_crop_and_pad(itype, subsampling):
    """imagecodecs' own tile test, compared byte for byte."""
    if itype == "gray" and subsampling == "420":
        pytest.skip("grayscale has no chroma subsampling")
    data = _image((32, 31, 3) if itype == "rgb" else (32, 31))
    encoded = bytes(imagecodecs.jpeg_encode(data, level=90,
                                            subsampling=subsampling))
    expected = _decode(encoded)
    tiles = [oc.jpeg_transcode(encoded, crop=(y, x, 16, 16))
             for y in (0, 16) for x in (0, 16)]
    tiled = _both(tiles, tiles=(2, 2), crop=(0, 0, 32, 31), optimize=True)
    np.testing.assert_array_equal(_decode(tiled), expected)
    cropped = _both(tiles, tiles=(2, 2), crop=(16, 16, 16, 15))
    np.testing.assert_array_equal(_decode(cropped), expected[16:, 16:])
    padded = _both([tiles[0], tiles[1], None, b""], tiles=(2, 2),
                   crop=(0, 0, 48, 31))
    decoded = _decode(padded)
    assert decoded.shape[:2] == (48, 31)
    np.testing.assert_array_equal(decoded[:16], expected[:16])
    assert np.all(decoded[16:] == 128)
    # Uncropped, the grid is the tiles' own size: the right column of
    # tiles was cropped past the image's edge, so it is 16 pixels wide.
    whole = _decode(_both(tiles, tiles=(2, 2)))
    assert whole.shape[:2] == (32, 32)
    np.testing.assert_array_equal(whole[:, :31], expected)


def test_large_mosaic_matches_imagecodecs_and_threads_agree():
    """64 tiles from one image, rebuilt whole and cropped, on 1 and 8
    threads: one result."""
    img = _image((512, 512, 3), seed=3)
    e = bytes(imagecodecs.jpeg_encode(img, level=85, subsampling="420"))
    tiles = [oc.jpeg_transcode(e, crop=(y, x, 64, 64))
             for y in range(0, 512, 64) for x in range(0, 512, 64)]
    for kw in ({}, dict(crop=(64, 128, 200, 300)), dict(optimize=True),
               dict(progressive=True)):
        one = oc.jpeg_transcode(tiles, tiles=(8, 8), numthreads=1, **kw)
        many = oc.jpeg_transcode(tiles, tiles=(8, 8), numthreads=8, **kw)
        assert one == many
        assert one == _both(tiles, tiles=(8, 8), **kw)
    np.testing.assert_array_equal(
        _decode(oc.jpeg_transcode(tiles, tiles=(8, 8))), _decode(e))


def test_tables_and_header():
    encoded = bytes(imagecodecs.jpeg_encode(RGB, level=50, subsampling="444"))
    expected = imagecodecs.jpeg_decode(encoded)
    sos = encoded.index(b"\xff\xda")
    tables, abbreviated, pos = bytearray(b"\xff\xd8"), bytearray(b"\xff\xd8"), 2
    while pos < sos:
        length = int.from_bytes(encoded[pos + 2:pos + 4], "big")
        segment = encoded[pos:pos + 2 + length]
        (tables if encoded[pos + 1] in (0xDB, 0xC4) else abbreviated).extend(
            segment)
        pos += 2 + length
    tables += b"\xff\xd9"
    abbreviated += encoded[sos:]
    with pytest.raises(JpegError):
        oc.jpeg_transcode(bytes(abbreviated))
    t = _both(bytes(abbreviated), tables=bytes(tables))
    np.testing.assert_array_equal(imagecodecs.jpeg_decode(t), expected)
    sos = abbreviated.index(b"\xff\xda")
    end = sos + 2 + int.from_bytes(abbreviated[sos + 2:sos + 4], "big")
    t = _both(bytes(abbreviated[end:-2]), tables=bytes(tables),
              header=bytes(abbreviated[:end]), colorspace="ycbcr")
    np.testing.assert_array_equal(imagecodecs.jpeg_decode(t), expected)


def test_transcode_errors():
    e = bytes(imagecodecs.jpeg_encode(RGB, level=90, subsampling="420"))
    tiles = [oc.jpeg_transcode(e, crop=(y, x, 16, 16))
             for y in (0, 16) for x in (0, 16)]
    for kwargs in (dict(crop=(8, 0, 16, 16)), dict(crop=(-16, 0, 8, 8)),
                   dict(crop=(80, 0, 0, 0)), dict(copy="invalid"),
                   dict(colorspace="lab"), dict(tiles=(0, 1))):
        with pytest.raises(ValueError):
            oc.jpeg_transcode(e, **kwargs)
    with pytest.raises(ValueError):
        oc.jpeg_transcode(tiles, tiles=(1, 2))
    with pytest.raises(ValueError):
        oc.jpeg_transcode([None, b""], tiles=(1, 2))
    other = oc.jpeg_transcode(
        bytes(imagecodecs.jpeg_encode(RGB, level=50, subsampling="420")),
        crop=(0, 16, 16, 16))
    with pytest.raises(ValueError, match="quantized differently"):
        oc.jpeg_transcode([tiles[0], other], tiles=(1, 2))
    rgbcoded = bytes(imagecodecs.jpeg_encode(RGB, level=90, colorspace="rgb",
                                             outcolorspace="rgb"))
    with pytest.raises(ValueError, match="YCbCr"):
        oc.jpeg_transcode(rgbcoded, grayscale=True)
    with pytest.raises(JpegError):
        oc.jpeg_transcode(e[:len(e) // 2])
    with pytest.raises(JpegError):
        oc.jpeg_transcode(e, crop=(0, 0, 70000, 16))


def test_out_contract():
    e = bytes(imagecodecs.jpeg_encode(RGB, level=90))
    t = oc.jpeg_transcode(e)
    buf = bytearray(len(t) + 10)
    view = oc.jpeg_transcode(e, out=buf)
    assert bytes(view) == t and bytes(buf[:len(t)]) == t
    assert isinstance(oc.jpeg_transcode(e, out=bytearray), bytearray)
    with pytest.raises(ValueError):
        oc.jpeg_transcode(e, out=10)


# ---------------------------------------------------------------------------
# jpeg_merge
# ---------------------------------------------------------------------------


def _merge_both(*args, **kwargs):
    ours = oc.jpeg_merge(*args, **kwargs)
    assert ours == bytes(imagecodecs.jpeg_merge(*args, **kwargs)), kwargs
    return ours


def test_merge_tables_header_and_adobe():
    encoded = bytes(imagecodecs.jpeg_encode(RGB, level=50, subsampling="444"))
    expected = imagecodecs.jpeg_decode(encoded)
    assert _merge_both(encoded) == encoded
    sos = encoded.index(b"\xff\xda")
    tables, abbreviated, pos = bytearray(b"\xff\xd8"), bytearray(b"\xff\xd8"), 2
    while pos < sos:
        length = int.from_bytes(encoded[pos + 2:pos + 4], "big")
        segment = encoded[pos:pos + 2 + length]
        (tables if encoded[pos + 1] in (0xDB, 0xC4) else abbreviated).extend(
            segment)
        pos += 2 + length
    tables += b"\xff\xd9"
    abbreviated += encoded[sos:]
    merged = _merge_both(bytes(abbreviated), tables=bytes(tables))
    np.testing.assert_array_equal(imagecodecs.jpeg_decode(merged), expected)
    sos = abbreviated.index(b"\xff\xda")
    end = sos + 2 + int.from_bytes(abbreviated[sos + 2:sos + 4], "big")
    merged = _merge_both(bytes(abbreviated[end:-2]), tables=bytes(tables),
                         header=bytes(abbreviated[:end]))
    np.testing.assert_array_equal(imagecodecs.jpeg_decode(merged), expected)
    app1 = b"\xff\xe1\x00\x08Exif\x00\x00"
    _merge_both(bytes(abbreviated[:2]) + app1 + b"\xff\xfe\x00\x04hi"
                + bytes(abbreviated[2:]), tables=bytes(tables))
    for cs in ("ycbcr", "rgb"):
        merged = _merge_both(encoded, colorspace=cs)
        assert b"Adobe" in merged
    _merge_both(_merge_both(encoded, colorspace="rgb"), colorspace="ycbcr")
    _merge_both(encoded[:2] + app1 + encoded[2:], colorspace="rgb")
    for bad in (dict(colorspace="gray"), dict(colorspace="cmyk"),
                dict(header=encoded)):
        with pytest.raises(ValueError):
            oc.jpeg_merge(encoded, **bad)
    with pytest.raises(ValueError):
        oc.jpeg_merge(encoded[2:])


@pytest.mark.parametrize("subsampling", ["444", "420"])
def test_merge_restart_intervals_and_strips(subsampling):
    data = _image((32, 16, 3), seed=5)
    encoded = bytes(imagecodecs.jpeg_encode(data, level=90,
                                            subsampling=subsampling))
    encoded = oc.jpeg_transcode(encoded, crop=(0, 0, 32, 16), restart=1)
    expected = _decode(encoded)
    mcu = 8 if subsampling == "444" else 16
    sos = encoded.index(b"\xff\xda")
    end = sos + 2 + int.from_bytes(encoded[sos + 2:sos + 4], "big")
    pieces = re.split(rb"\xff[\xd0-\xd7]", encoded[end:-2])
    sof = encoded.index(b"\xff\xc0")
    header = (encoded[:sof + 5] + mcu.to_bytes(2, "big")
              + (16).to_bytes(2, "big") + encoded[sof + 9:end])
    assert _merge_both(pieces, header=header,
                       tiles=(len(pieces), 1)) == encoded
    merged = _merge_both(pieces[1:], header=header,
                         tiles=(len(pieces) - 1, 1))
    np.testing.assert_array_equal(_decode(merged), expected[mcu:])
    merged = _merge_both(pieces[:2], header=header, tiles=(1, 2))
    decoded = _decode(merged)
    np.testing.assert_array_equal(decoded[:, :16], expected[:mcu])
    np.testing.assert_array_equal(decoded[:, 16:], expected[mcu:2 * mcu])
    strips = [oc.jpeg_transcode(encoded, crop=(y, 0, 16, 16), restart=0)
              for y in (0, 16)]
    np.testing.assert_array_equal(
        _decode(_merge_both(strips, tiles=(2, 1))), expected)
    short = oc.jpeg_transcode(encoded, crop=(16, 0, 8, 16))
    np.testing.assert_array_equal(
        _decode(_merge_both([strips[0], short], tiles=(2, 1))), expected[:24])
    rs = [oc.jpeg_transcode(encoded, crop=(y, 0, 16, 16), restart=1)
          for y in (0, 16)]
    _merge_both(rs, tiles=(2, 1))
    _merge_both(rs, tiles=(1, 2))


def test_merge_errors():
    data = _image((32, 16, 3))
    encoded = bytes(imagecodecs.jpeg_encode(data, level=90, subsampling="444"))
    strips = [oc.jpeg_transcode(encoded, crop=(y, 0, 16, 16))
              for y in (0, 16)]
    oc.jpeg_merge(strips, tiles=(2, 1))
    for args in ((strips, (1, 2)), ([strips[0], None], (2, 1)),
                 (strips, (2, 2))):
        with pytest.raises(ValueError):
            oc.jpeg_merge(args[0], tiles=args[1])
    with pytest.raises(ValueError, match="sequential"):
        oc.jpeg_merge([oc.jpeg_transcode(s, progressive=True)
                       for s in strips], tiles=(2, 1))
    other = oc.jpeg_transcode(
        bytes(imagecodecs.jpeg_encode(data, level=50, subsampling="444")),
        crop=(16, 0, 16, 16))
    with pytest.raises(ValueError, match="coded differently"):
        oc.jpeg_merge([strips[0], other], tiles=(2, 1))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("kwargs", [dict(progressive=True),
                                    dict(progressive=True, restart=2),
                                    dict(progressive=True, grayscale=True),
                                    dict(progressive=True, crop=(64, 32, 300, 260))])
def test_progressive_scans_on_threads_match_serial(seed, kwargs):
    """Each progressive scan is encoded by its own compressor on its own
    thread and the stream stitched from them. It must equal libjpeg's
    serial encode byte for byte, whatever bytes each scan happens to end
    on (one stitching bug only showed when a scan ended right after a
    stuffed 0xFF), so several images and sizes are checked."""
    img = _image((480 + 16 * seed, 520 - 8 * seed, 3), seed=seed)
    e = bytes(imagecodecs.jpeg_encode(img, level=80 + seed, subsampling="420"))
    threaded = oc.jpeg_transcode(e, numthreads=8, **kwargs)
    assert threaded == oc.jpeg_transcode(e, numthreads=1, **kwargs)
    assert threaded == _both(e, **kwargs)
