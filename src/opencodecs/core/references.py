"""Names of other files, found inside a file.

A header, an index, or a metadata block may say which file holds the rest
of the data. Whoever wrote it chose that name, so it could be any file the
process can read. Readers pass such a name through :func:`name_inside`
before they open it.

The check is on the name alone. A symbolic link beside the file is
followed, since only someone who can write to that folder makes one.
"""

from __future__ import annotations


def name_inside(name, what: str, error: type[Exception] = ValueError,
                hint: str = "") -> str:
    """``name``, if it is a relative one that stays in the folder it is
    relative to; otherwise raise ``error``.

    Both kinds of slash and drive letters count on every system, so that a
    file is refused or accepted everywhere alike. A drive letter counts in
    any part: Windows paths are normalized by dropping a leading ".", which
    turns "./C:/x" into "C:/x".
    """
    parts = name.replace("\\", "/").split("/") if isinstance(name, str) else [""]
    if (not parts[0] or ".." in parts or "\0" in name
            or any(part[1:2] == ":" for part in parts)):
        raise error(
            f"{what}: the file names {name!r}, which is outside its own "
            f"folder{hint}")
    return name


__all__ = ["name_inside"]
