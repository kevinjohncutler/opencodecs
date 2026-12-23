"""Compare the shared libraries inside a wheel with THIRD-PARTY.md.

The repair tools (auditwheel, delocate, delvewheel) bundle whatever the
extensions link, and Homebrew and conda-forge decide what that is. x265,
which is GPL, reached the macOS and Windows wheels that way while
THIRD-PARTY.md said no wheel had it. This check fails when a wheel
bundles a library that the table in section 3 of THIRD-PARTY.md does not
list for that platform.

Usage:
    python ci/check_wheel_licenses.py [--table FILE] <wheel_path> [...]

A row that no file matches is reported, but does not fail the check.
What is compiled into a library does not show as a file, so the check
cannot see it.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

TABLE = Path(__file__).resolve().parent.parent / "THIRD-PARTY.md"
HEADER = ["Library", "License", "Linux", "macOS", "Windows", "Files"]
ABSENT = "-"

_SHARED_LIBRARY = re.compile(r"\.(?:dylib|dll|so(?:\.[\d.]+)?)$", re.I)
_EXTENSION = re.compile(r"\.(?:cpython-|abi3|pypy)[^/]*\.so$")


def platform_of(wheel_name: str) -> str:
    """The table column for a wheel: 'Linux', 'macOS', or 'Windows'."""
    tag = wheel_name.lower().rsplit("-", 1)[-1]
    for part, column in (("linux", "Linux"), ("macosx", "macOS"),
                         ("win", "Windows")):
        if part in tag:
            return column
    raise ValueError(f"unrecognized wheel platform: {wheel_name}")


def library_name(filename: str) -> str:
    """'libx265.224.dylib', 'libx265-<hash>.dll', 'libx265.so.1' -> 'x265'."""
    name = _SHARED_LIBRARY.sub("", Path(filename).name)
    # The version, where Mach-O file names carry it, then the hash that
    # auditwheel (8 digits) and delvewheel (32) add.
    name = re.sub(r"(?:\.\d+)+$", "", name)
    name = re.sub(r"-(?:[0-9a-f]{8}|[0-9a-f]{32})$", "", name)
    return re.sub(r"^lib", "", name).lower()


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _stems(row: dict[str, str]) -> set[str]:
    return {stem.strip().lower() for stem in row["Files"].split(",")}


def read_table(text: str) -> list[dict[str, str]]:
    """The rows of the bundled-library table, keyed by its header."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines)
                  if _cells(line) == HEADER), None)
    if start is None:
        raise ValueError(f"no table with the columns {HEADER}")
    rows = []
    for line in lines[start + 2:]:          # past the |---| row
        if not line.startswith("|"):
            break
        cells = _cells(line)
        if len(cells) != len(HEADER):
            raise ValueError(f"malformed table row: {line}")
        rows.append(dict(zip(HEADER, cells)))
    return rows


def bundled_libraries(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as zf:
        return sorted(name for name in zf.namelist()
                      if _SHARED_LIBRARY.search(name)
                      and not _EXTENSION.search(name))


def check(wheel: Path, rows: list[dict[str, str]]) -> bool:
    platform = platform_of(wheel.name)
    listed = [row for row in rows if row[platform] != ABSENT]

    print(f"wheel:    {wheel.name}  ({platform})")
    unlisted, seen = [], set()
    for path in bundled_libraries(wheel):
        name = library_name(path)
        seen.add(name)
        matches = [row for row in listed if name in _stems(row)]
        if matches:
            print(f"  {name:14s} " + "; or ".join(
                f"{row['Library']} {row[platform]}, {row['License']}"
                for row in matches))
        else:
            unlisted.append(name)
            print(f"  {name:14s} NOT LISTED for {platform}: {path}")
    for row in listed:
        if not _stems(row) & seen:
            print(f"  note: {row['Library']} is listed for {platform} "
                  f"but not bundled")
    if unlisted:
        print(f"FAIL: THIRD-PARTY.md does not list {', '.join(unlisted)} "
              f"for {platform}. Find out what brought it into the wheel, "
              f"and under which license, before adding a row.")
        return False
    print(f"OK: all {len(seen)} bundled libraries are listed")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--table", type=Path, default=TABLE,
        help="the inventory to check against (default: THIRD-PARTY.md)")
    parser.add_argument("wheels", nargs="+", type=Path)
    args = parser.parse_args(argv)
    rows = read_table(args.table.read_text(encoding="utf-8"))
    return 0 if all([check(wheel, rows) for wheel in args.wheels]) else 1


if __name__ == "__main__":
    sys.exit(main())
