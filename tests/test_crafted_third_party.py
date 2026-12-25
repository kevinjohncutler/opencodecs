"""Damaged and crafted streams for the third-party decoders.

Each stream here is a small valid one with a few bytes changed, reduced from
a case the fuzzer found. On the code before the fix it crashed the process,
returned memory that was never written, or allocated gigabytes for a file of
a few hundred bytes. Every test decodes in a child process, so that a crash
fails one test instead of ending the run.
"""
from __future__ import annotations

import base64
import importlib.util
import os
import pathlib
import struct
import subprocess
import sys
import zlib

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


def _unpack(text):
    return zlib.decompress(base64.b85decode(text))


def _child(code, stream, timeout=60):
    """Run ``code`` with ``data`` set to ``stream``; the finished process."""
    prologue = "import sys\ndata = bytes.fromhex(sys.stdin.read())\n"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(SRC), env.get("PYTHONPATH")) if p)
    return subprocess.run([sys.executable, "-c", prologue + code],
                          input=stream.hex(), capture_output=True, text=True,
                          timeout=timeout, env=env)


def _refused(module, call, stream, error, match="", setup=""):
    """``call`` on ``stream`` raises ``error`` (a class name) in a child."""
    if importlib.util.find_spec(f"opencodecs.codecs.{module}") is None:
        pytest.skip(f"{module} is not built")
    code = f"""
from opencodecs.codecs import {module} as m
{setup}
try:
    result = {call}
except Exception as e:
    print(type(e).__name__, e)
else:
    print("no error:", type(result))
"""
    done = _child(code, stream)
    assert done.returncode == 0, (done.returncode, done.stderr[-800:])
    assert done.stdout.startswith(error + " "), done.stdout
    assert match in done.stdout


def _patched(stream, at, value):
    out = bytearray(stream)
    out[at:at + len(value)] = value
    return bytes(out)


# --- B2ND and Blosc2 ---

# A 4 x 4 float64 array, and a frame of shape (2, 1, 1, 1, 1, 1, 1, 1, 1).
B2ND_F8 = _unpack(
    "c-ot{BFQMNC^0vc;SvJ_!_xB%5b$A%5JM>QWhk!!#sDkg01*vf;vxgXMFz%0H`u_EOsp_v"
    "43p0?2;O60T#{szmjY6meTRYZ7?3ud&cHMYW*Q5eF$tuG<q{f`;Wm(Dwn?*KWn|~z0ND)0"
    "8Zavu8PGxF6h@%EZ1)%#?l3T%0}3eLz)%AKOtvTC")

B2ND_9D = _unpack(
    "c-ot{BFQMNC^0vc;SvJ_qt<x_Fkqa%M2I1P`7(sZzyxC`T>?ph2qrLbk%1A24&7jb=wg6_"
    "$!8e^?=dhgNixby0jbQs!@zh9Nbj1?z&R7cSVjsNGvO{`B!VDKHN$Nn$y`%v$jZph$OO^}"
    "3I~`!k-W^v1XRJn0c3%&1{M`CFoh8qJZ$$E8167IoCETeZ(t|^08&#ojQ")

_FROM_FILE = """
import os, tempfile
path = os.path.join(tempfile.mkdtemp(), "x.b2nd")
with open(path, "wb") as f:
    f.write(data)
"""


@pytest.mark.parametrize("call, setup", [
    ("m.decode(data)[0, 0]", ""),
    ("m.decode_slice(data, (0, 0), (2, 2))[0, 0]", ""),
    ("m.FileReader(path).read_slice((0, 0), (2, 2))[0, 0]", _FROM_FILE),
])
@pytest.mark.parametrize("dtype, match", [(b"|O8", "object"), (b"<f4", "8 bytes")])
def test_b2nd_dtype_from_the_file(call, setup, dtype, match):
    stream = _patched(B2ND_F8, B2ND_F8.index(b"<f8"), dtype)
    _refused("_b2nd", call, stream, "B2ndError", match, setup)


@pytest.mark.parametrize("call, setup", [
    ("m.inspect(data)", ""),
    ("m.decode(data)", ""),
    ("m.decode_slice(data, (0,) * 9, (1,) * 9)", ""),
    ("m.FileReader(path)", _FROM_FILE),
])
def test_b2nd_more_dimensions_than_the_buffers(call, setup):
    # blosc2 reads up to 16; a valid frame of 9 overran arrays of 8.
    _refused("_b2nd", call, B2ND_9D, "B2ndError", setup=setup)


@pytest.mark.parametrize("call", [
    "m.decode(data)", "m.decode(data, out=bytearray(64))",
    "m.decode_partial(data, 0, 4)"])
def test_blosc2_negative_size(call):
    chunk = bytearray(64)
    chunk[:4] = b"\x05\x01\x00\x01"
    chunk[4:16] = struct.pack("<iii", -(2**31), 32, 64)
    _refused("_blosc2", call, bytes(chunk), "Blosc2Error")


# ---- JPEG XR: the codestream header disagrees with the container -----------

# 16 x 16 images of zeros.
JXR_GRAY = _unpack(
    "c-r&y+{38Az`&q#_-;P4-#_n-t+wT5y(c*spn!vcaStPd0GP$Vz_f>jfe|Xx0A+*Z8j;vd"
    "d$^%$4mdR<u@6Aiv;px!C_4gbR=96~hkuAagCOGpMh1Q$Y)}AN$CCdaq>7PY;v+^L1_lQO"
    "35Kxezf3nNeK^s5+*e~J|3}7JlSQ)sY_CqJ_nY-9H~Q)B^~*lBm&=^qe&@{AZO>vh0040!"
    "H}(")

JXR_RGBA = _unpack(
    "c-r&y+{38Az`&rp_W0M{th>(3S1g)oswVZ40SdSn822zT2mo0eK+Lp<g@F+&(*R|I<QkFK"
    "O?$YZY7RIxBe4%a)yxCpgHU!65Fdi+1rmp$Y%8cG;l2SL{vrMhf{X_W8Tc9a6BrIKFz|qk"
    "1Ie=F{|BjNWH|8=$Wv@!;9y~9Km#m~?)-P#<`O3<Sn+bHu;M=j{bf^}_aEQ2iT~y0Sl`t("
    "+e^RP3wZZ<X4&tV)3)6?Jq>On!vRK+jSLM697s0JVS<_4008#nMPv")

_GRAY_HEADER = JXR_GRAY.index(b"WMPHOTO")

_ALPHA_HEADER = JXR_RGBA.rindex(b"WMPHOTO")


@pytest.mark.parametrize("at, value", [
    (11, 0x71),     # RGB samples for a gray container
    (11, 0x41),     # CMYK
    (11, 0x11),     # YUV 4:2:0
    (11, 0x07),     # 32-bit samples for an 8-bit container
    (11, 0x02),     # 16-bit
    (11, 0x0D),     # an undefined bit depth
    (16, 0xA0),     # an undefined internal color format
])
def test_jpegxr_codestream_wider_than_container(at, value):
    stream = _patched(JXR_GRAY, _GRAY_HEADER + at, bytes([value]))
    _refused("_jpegxr", "m.decode(data)", stream, "JpegXrError", "pixel format")


def _jxr_format(last):
    """The gray image's file, naming another pixel format."""
    gray = bytes.fromhex("24c3dd6f034efe4bb1853d77768dc908")
    return _patched(JXR_GRAY, JXR_GRAY.index(gray) + 15, bytes([last]))


@pytest.mark.parametrize("container, header, internal", [
    (0x08, 0x01, b"\xC1\xF0"),      # gray, coded as 16 components
    (0x08, 0x01, b"\xC1\x10"),      # and as 2
    (0x1C, 0x41, b"\xC1\xF0"),      # CMYK, coded as 16 components
    (0x44, 0x11, b"\xC1\xF0"),      # YUV 4:2:0
    (0x44, 0x11, b"\x01"),          # YUV 4:2:0, coded without color
    (0x44, 0x11, b"\x21"),          # and as itself
    (0x45, 0x21, b"\x01"),          # YUV 4:2:2, coded without color
    (0x05, 0x10, b"\x01"),          # one bit per pixel, subsampled
    (0x05, 0x00, b"\xC1\xF0"),      # one bit per pixel of 16 components
])
def test_jpegxr_writes_more_than_the_container_holds(container, header, internal):
    stream = _patched(_jxr_format(container), _GRAY_HEADER + 11, bytes([header]))
    stream = _patched(stream, _GRAY_HEADER + 16, internal)
    _refused("_jpegxr", "m.decode(data)", stream, "JpegXrError", "pixel format")


@pytest.mark.parametrize("at, value", [
    (11, 0x07),     # 32-bit alpha samples for an 8-bit image
    (11, 0x81),     # RGBE
    (13, 0x1F),     # an alpha plane of another height than the image
    (16, 0xC0),     # several components in the alpha plane
])
def test_jpegxr_alpha_plane_is_not_one(at, value):
    stream = _patched(JXR_RGBA, _ALPHA_HEADER + at, bytes([value]))
    _refused("_jpegxr", "m.decode(data)", stream, "JpegXrError", "pixel format")


def _jxr_with_tag(tag, type_, count, value=0x40000000, after=bytes(4)):
    """The gray image with a directory entry added. The directory is written
    after the image, and ``after`` follows it."""
    start = struct.unpack_from("<I", JXR_GRAY, 4)[0]
    n = struct.unpack_from("<H", JXR_GRAY, start)[0]
    entries = JXR_GRAY[start + 2:start + 2 + 12 * n]
    entry = struct.pack("<HHII", tag, type_, count, value)
    return (_patched(JXR_GRAY, 4, struct.pack("<I", len(JXR_GRAY)))
            + struct.pack("<H", n + 1) + entries + entry + after)


@pytest.mark.parametrize("type_, count", [
    (1, 0x7FFFFFF0),    # longer than the file
    (3, 1),             # a number, which jxrlib used as an address
    (1, 0),
])
def test_jpegxr_caption(type_, count):
    _refused("_jpegxr", "m.info(data)", _jxr_with_tag(0x9C9B, type_, count),
             "JpegXrError")


#: Every tag whose value jxrlib copies out of the file.
_JXR_TEXTS = (0x010D, 0x010E, 0x010F, 0x0110, 0x011D, 0x0129, 0x0131, 0x0132,
              0x013B, 0x013C, 0x4746, 0x4749, 0x8298, 0x9C9B)


@pytest.mark.parametrize("tag", _JXR_TEXTS, ids=hex)
def test_jpegxr_text_length_wraps(tag):
    # The length plus 2 was computed in 32 bits, and the file copied into a
    # block of that size.
    for type_ in (1, 2, 7):
        for count in (0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFD):
            _refused("_jpegxr", "m.info(data)", _jxr_with_tag(tag, type_, count, 0),
                     "JpegXrError")


def test_jpegxr_directory_past_the_end():
    whole = _jxr_with_tag(0x010E, 2, 5, 0, b"")
    for cut in (1, 4, 11, 12):
        _refused("_jpegxr", "m.info(data)", whole[:-cut], "JpegXrError")


def test_jpegxr_text_that_is_there():
    jxr = pytest.importorskip("opencodecs.codecs._jpegxr")
    at = len(_jxr_with_tag(0x010E, 2, 5, 0, b""))
    stream = _jxr_with_tag(0x010E, 2, 5, at, b"text\0")
    assert jxr.decode(stream).shape == (16, 16)


def test_jpegxr_more_pixels_than_the_data_holds():
    # 65536 x 65536: 2**24 macroblocks, and at least a bit for each.
    stream = _patched(JXR_GRAY, _GRAY_HEADER + 12, b"\xff\xff\xff\xff")
    _refused("_jpegxr", "m.decode(data)", stream, "JpegXrError", "can hold")


def test_jpegxr_fixtures_decode():
    jxr = pytest.importorskip("opencodecs.codecs._jpegxr")
    assert jxr.decode(JXR_GRAY).shape == (16, 16)
    assert not jxr.decode(JXR_GRAY).any()
    assert jxr.decode(JXR_RGBA).shape == (16, 16, 4)
    assert not jxr.decode(JXR_RGBA).any()


# ---- HEIF ----

# A 16 x 16 RGB image of zeros.
HEIC = _unpack(
    "c-muNV30{GsVvAy&8%Pmg51nBLl8SRGck>UfiWvLwIq=N0u(b+a*CjAhJwuG5(YG&l$n#C"
    "3}U!AFfalk5HR*ZXpk%rD`#frrGa@MQBfc#l?lqrC`&d3G5HEIOLE~#US$>(6#(henFY!D"
    "K)M{L%$bpe1IV0b0a7IQf#J{pA3qov_?Z)cI>a3qc^Loy2Pt3%t6&By*~R3L2$a)uVq`>>"
    "n7|^Su<35-<(NAxCK3WbF~$iX34w+rpmGiu#)HKY1`<Fa29eC-f>fwK9H3YuIVTb1Gy$kn"
    "!Sw(C|1SV(CKwG8FUYLO1ZiaE-~hQ>JhLDd7No#XVrgVzX$CU2a#IpPAu6ZAxSmBw$mhWi"
    "7Qf_wFGE5Z71q4iQnK*Gbb-mcvkm|N#+p=p")


@pytest.mark.parametrize("width, height", [(16, 65536), (2**31 - 1, 16)])
def test_heif_aperture_beyond_coded_image(width, height):
    at = HEIC.index(b"clap") + 4
    stream = _patched(HEIC, at, struct.pack(">IIII", width, 1, height, 1))
    _refused("_heif", "m.decode(data)", stream, "HeifError", "coded image")


def test_heif_error_text_that_is_not_utf8():
    stream = _patched(HEIC, HEIC.index(b"hvc1"), b"\xf0\xffc1")
    _refused("_heif", "m.decode(data)", stream, "HeifError")


@pytest.mark.parametrize("size", [2**40, 2**63 + 5])
def test_lz4_frame_content_size(size):
    descriptor = b"\x68" + b"\x40" + struct.pack("<Q", size)
    xxh32 = pytest.importorskip("opencodecs.codecs._lz4").xxh32
    frame = (b"\x04\x22\x4d\x18" + descriptor
             + bytes([xxh32(descriptor) >> 8 & 0xFF])
             + struct.pack("<I", 4 | 0x80000000) + b"abcd" + bytes(4))
    _refused("_lz4", "m.decode(data)", frame, "Lz4Error", "can hold")


# ---- HTJ2K ----

# A 16 x 16 uint8 image of zeros.
HTJ2K = _unpack(
    "c-s5#|38pH(}4j91fUoOQ2C7PjEw&S7&sW1K)nA!3_L&<BLf2qiv#2T7zP#vi~lJM;tY)b"
    "1*v&n0UiorsYMC~dd9|j273P|FmQp*5Mf~aKl#9f|1~TO|8D{S?sgWQ")

# Memory limits are tested against a machine that says it has 1 GiB.
_ONE_GIB = ("from opencodecs.core import memory\n"
            "memory.physical_memory = lambda: 2**30")


@pytest.mark.parametrize("call", ["m.decode(data)", "m.decode(data, reduce=0, numthreads=1)"])
@pytest.mark.parametrize("ysize, tile", [(16, 1), (0xFF000010, 16)])
def test_htj2k_more_tiles_than_bytes(call, ysize, tile):
    # Xsiz, Ysiz, XOsiz, YOsiz, XTsiz, YTsiz at byte 8
    stream = _patched(HTJ2K, 8, struct.pack(">IIIIII", 65535, ysize, 0, 0, tile, tile))
    _refused("_openjph", call, stream, "OpenJphError")


def test_htj2k_image_larger_than_memory():
    stream = _patched(HTJ2K, 8, struct.pack(">IIIIII", 2**17, 2**17, 0, 0, 2**17, 2**17))
    _refused("_openjph", "m.decode(data)", stream, "MemoryError", "16 GiB", _ONE_GIB)


# ---- WebP ----

# Two 8 x 8 frames.
WEBP = _unpack(
    "c-jl{baQKAU|<M$bqWXzu!!ISvYCLG9gH0PJbl@Ky#GJ|;`zF%F~9&sMG8<kP@fMUP(+{o"
    "03!ptfZ$(#7nlFcAk|u!su@741>veMw5XXZ{NLE|qMm^P0GhQKuK")


def test_webp_animation_canvas():
    at = WEBP.index(b"VP8X") + 12
    canvas = (2**24 - 1).to_bytes(3, "little") + (254).to_bytes(3, "little")
    stream = _patched(WEBP, at, canvas)
    # The frame count no longer allocates two canvases of 16 GiB.
    done = _child("from opencodecs.codecs import _webp as m\n"
                  "print(m.frame_count(data))\n", stream)
    assert (done.returncode, done.stdout.strip()) == (0, "2")
    _refused("_webp", "m.decode_animation(data)", stream, "MemoryError",
             "at least 64 GiB", _ONE_GIB)


# ---- SPERR ----

# A 16 x 16 float32 slice.
SPERR = _unpack(
    "c-mu75MW?n0O1A(5K!=O*dQ)&{Nsi~I|V^Tun@z4d%h3<-BnjliZWdjwUsM&>Uw3FgYFZA"
    "1SNfVc5Gba008|X6C3")


def test_sperr_array_larger_than_memory():
    stream = _patched(SPERR, 2, struct.pack("<II", 2**17, 2**17))
    _refused("_sperr", "m.decode_native(data)", stream, "MemoryError",
             "at least", _ONE_GIB)


def test_sperr_cpp_exception_is_caught():
    # Without the memory check: std::length_error or std::bad_alloc, thrown
    # through SPERR's C functions, ended the process.
    stream = _patched(SPERR, 2, struct.pack("<II", 2**32 - 1, 2**32 - 1))
    code = """
from opencodecs.codecs import _sperr as m
from opencodecs.core import memory
memory.physical_memory = lambda: None
try:
    m.decode_native(data)
except (m.SperrError, MemoryError) as e:
    print("caught")
"""
    pytest.importorskip("opencodecs.codecs._sperr")
    done = _child(code, stream)
    assert (done.returncode, done.stdout.strip()) == (0, "caught"), done.stderr[-800:]


# ---- LERC ----

# A 12 x 12 float32 blob, damaged, with a valid checksum.
LERC_V6 = _unpack(
    "c-r$xElM_0U}Iol=(W7=zyqW~m=TC405Jy;7XmpTdF<fJehAIsfL(q8P~O3Tff;HDBiL9*"
    "BsLR6K9FPvG8-CzxQ&6a0my0ubDJC*7?>0i4m1G`Z*gEgz~G<&lt=(7Z~#g>v_Z5qFfueW"
    "18r#m3IkO$G$=480JSzMa3wG}Bq$^(FaS}5LSq7x0)s-6Ktlo0I)+k^<5(CVeys($14uWw"
    "W;cpK+-=D~6gXh?q>aO&*ERW~s#tA?km)q$`VW<_3jVX4cIlj3{`A0=MfUGM%>2CJ4?j@x"
    "ACL|J?cP8}")


def test_lerc_damaged_zlib_wrapper():
    _refused("_lerc", "m.decode(data)", b"\x78\x9c" + bytes(range(64)),
             "LercError", "zlib")


def test_lerc_v6_huffman_plane():
    """A float blob of version 6 with a valid checksum and a damaged plane.

    The fault is Lerc's, fixed by patches/lerc. A library built without that
    patch (conda-forge's, Homebrew's) still aborts here.
    """
    pytest.importorskip("opencodecs.codecs._lerc")
    done = _child("from opencodecs.codecs import _lerc as m\n"
                  "try:\n    m.decode(data)\n"
                  "except m.LercError:\n    print('refused')\n", LERC_V6)
    if done.returncode != 0:
        pytest.xfail("the linked Lerc lacks patches/lerc/0001-fpl-huffman-double-free")
    assert done.stdout.strip() == "refused"


def _lerc_v6_blob(plane):
    """An 8 x 8 float32 blob of version 6 whose byte planes all hold ``plane``.

    After the header come the least and greatest value, two flags, and the
    predictor (1 byte). Then, for each of the 4 bytes of a float: the
    byte's index, the delta order, the length (uint32), and the plane.
    """
    np = pytest.importorskip("numpy")
    m = pytest.importorskip("opencodecs.codecs._lerc")
    values = 1 + np.arange(64, dtype="f4").reshape(8, 8) / 4096
    blob = m.encode(values, version=6)
    ends = struct.pack("<ff", values.min(), values.max())
    start = blob.index(ends) + len(ends) + 2
    assert blob[start - 2:start] == b"\0\3", "not coded as float planes"
    out = bytearray(blob[:start + 1])
    for k in range(4):
        out += struct.pack("<BBI", k, 0, len(plane)) + plane
    # "Lerc2 ", version, checksum, rows, cols, depth, valid pixels, tile
    # size, blob size. The checksum is Fletcher-32 over what follows it.
    out[34:38] = struct.pack("<i", len(out))
    a = b = 0xffff
    body = bytes(out[14:]) + b"\0" * (len(out) % 2)
    for (word,) in struct.iter_unpack(">H", body):
        a = (a + word) % 65535
        b = (b + a) % 65535
    out[10:14] = struct.pack("<I", (b or 65535) << 16 | (a or 65535))
    return bytes(out)


def test_lerc_v6_blob_builder():
    """The crafted blobs below are refused for their planes, nothing else."""
    raw = b"\x02" + bytes(64)                       # stored as is
    m = pytest.importorskip("opencodecs.codecs._lerc")
    assert m.decode(_lerc_v6_blob(raw)).shape == (8, 8)


@pytest.mark.parametrize("plane", [
    b"\x03\x3f",              # PackBits: 64 literal bytes, none present
    b"\x03\xbe",              # PackBits: one byte 64 times, not present
    b"\x09" + bytes(64),      # no such coding; was an assert
], ids=["literals", "repeat", "unknown"])
def test_lerc_v6_plane_past_the_end(plane):
    """Lerc read past the plane's end and returned what was there.

    The fault is Lerc's, fixed by patches/lerc/0002. A library built without
    that patch (conda-forge's, Homebrew's) still reads on, or stops at an
    assert, so this is an expected failure there.
    """
    done = _child("from opencodecs.codecs import _lerc as m\n"
                  "try:\n    m.decode(data)\n"
                  "except m.LercError:\n    print('refused')\n",
                  _lerc_v6_blob(plane))
    if done.returncode != 0 or done.stdout.strip() != "refused":
        pytest.xfail("the linked Lerc lacks "
                     "patches/lerc/0002-check-planes-zero-read-ahead-uint32-depth")
