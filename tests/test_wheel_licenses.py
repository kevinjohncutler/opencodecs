"""ci/check_wheel_licenses.py: a bundled library that THIRD-PARTY.md does
not list fails the wheel build."""
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "check_wheel_licenses", ROOT / "ci" / "check_wheel_licenses.py")
cwl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cwl)


@pytest.mark.parametrize("filename,name", [
    ("libx265.224.dylib", "x265"),
    ("libx265-09944b4996b698b010fab2bee110c753.dll", "x265"),
    ("libSPERR-83a6fecb.so.0.8.5", "sperr"),
    ("libbrunslidec-c-0e8326ff.so", "brunslidec-c"),
    ("libjxl_cms.0.13.0.dylib", "jxl_cms"),
    ("charls-2-x64-f95a6d5583b58086b127a9dd4b9988bb.dll", "charls-2-x64"),
    ("isa-l-3b10cc3830073bd28f557ed6bf38dc3a.dll", "isa-l"),
    ("libLerc-9d0dd3f5.so.4", "lerc"),
])
def test_library_name(filename, name):
    assert cwl.library_name(filename) == name


def _wheel(tmp_path, tag, *libraries):
    path = tmp_path / f"opencodecs-0-cp313-cp313-{tag}.whl"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("opencodecs/codecs/_zstd.cpython-313-darwin.so", b"")
        for library in libraries:
            zf.writestr(f"opencodecs/.dylibs/{library}", b"")
    return path


def test_listed_library_passes_and_unlisted_fails(tmp_path, capsys):
    mac = "macosx_15_0_arm64"
    assert cwl.main([str(_wheel(tmp_path, mac, "libzstd.1.6.0.dylib"))]) == 0
    assert cwl.main([str(_wheel(tmp_path, mac, "libzstd.1.6.0.dylib",
                                "libx264.165.dylib"))]) == 1
    assert "does not list x264 for macOS" in capsys.readouterr().out


def test_a_row_counts_for_its_platforms_only(tmp_path):
    """Little CMS is listed for macOS and not for Windows."""
    assert cwl.main([str(_wheel(tmp_path, "macosx_15_0_arm64",
                                "liblcms2.2.dylib"))]) == 0
    assert cwl.main([str(_wheel(tmp_path, "win_amd64", "lcms2.dll"))]) == 1
