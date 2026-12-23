"""One error for the many ways a damaged file trips a parser.

A parser that trusts a length or an offset fails wherever that first goes
wrong: struct.error on a short read, IndexError on an empty table,
KeyError on a missing tag, zlib.error in a payload. A caller cannot be
expected to catch that list, so the steps that read nothing but the file
run inside :class:`damaged`, which turns it into the format's own error.

It must not cover code that also looks at the caller's arguments: an
index out of range there is the caller's mistake, and stays an IndexError.
"""

from __future__ import annotations

import lzma
import struct
import zlib
from contextlib import ContextDecorator

#: What reading a damaged file raises when nothing checked it first.
#: SyntaxError covers xml.etree's ParseError.
_TRIPPED = (struct.error, LookupError, ArithmeticError, UnicodeDecodeError,
            RecursionError, SyntaxError, zlib.error, lzma.LZMAError)


class damaged(ContextDecorator):
    """Decorator or context manager: report a damaged ``what`` as ``error``.

    ``also`` adds exception types, such as TypeError where a missing tag
    is None.
    """

    def __init__(self, what: str, error: type[Exception] = ValueError,
                 also: tuple[type[Exception], ...] = ()):
        self._what = what
        self._error = error
        self._caught = _TRIPPED + tuple(also)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if (exc_type is not None and issubclass(exc_type, self._caught)
                and not issubclass(exc_type, self._error)):
            detail = str(exc) or exc_type.__name__
            raise self._error(
                f"{self._what}: damaged or truncated file ({detail})") from exc
        return False
