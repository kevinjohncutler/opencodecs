"""Refuse an allocation no machine like this one can hold.

An image header is a few bytes that may claim any size. Where a decoder
allocates and fills buffers of the claimed size before it looks at the
coded data, a damaged or crafted header of a small file would fill the
memory and swap of the machine, or abort the process inside a C++ library.
"""
from __future__ import annotations

import os


def physical_memory() -> int | None:
    """Bytes of physical memory, or None where the system does not say."""
    try:
        size = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None
    return size if size > 0 else None


def check_memory(nbytes: int, what: str) -> None:
    """Raise MemoryError if ``nbytes``, the least that decoding ``what``
    takes, is more than the machine's physical memory."""
    limit = physical_memory()
    if limit is not None and nbytes > limit:
        raise MemoryError(
            f"{what} needs at least {nbytes / 2**30:.0f} GiB of memory to "
            f"decode; this machine has {limit / 2**30:.0f} GiB")
