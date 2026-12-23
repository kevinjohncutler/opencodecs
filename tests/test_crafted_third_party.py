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
