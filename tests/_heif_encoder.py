"""Skip a test that needs libheif's own HEVC encoder where the build has none.

The wheels leave out x265, the GPL encoder libheif uses for HEVC, so they
decode HEIF but cannot encode it through libheif. A test that encodes a
fixture with libheif, or checks what libheif writes, needs a build that has
one, such as the Tests workflow's.
"""
from __future__ import annotations

import functools

import numpy as np
import pytest

import opencodecs as oc


@functools.cache
def heif_can_encode() -> bool:
    """True if libheif here encodes HEVC itself."""
    if not oc.has_codec("heif"):
        return False
    try:
        oc.get_codec("heif").encode(np.zeros((16, 16, 3), np.uint8),
                                    backend="native")
    except Exception as exc:
        if "no HEVC encoder" in str(exc):
            return False
        raise
    return True


def require_heif_encoder(name: str = "heif") -> None:
    """Skip the calling test if it is for HEIF and libheif cannot encode."""
    if name in ("heif", "heic") and not heif_can_encode():
        pytest.skip("libheif has no HEVC encoder here; the wheels leave x265 out")
