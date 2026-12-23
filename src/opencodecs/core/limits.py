"""How large an image a TIFF's tags may make the reader allocate.

A tag is a few bytes and can claim any size, so an allocation made on its
word alone lets a tiny file cost gigabytes. :func:`check_decoded_size`
refuses, with a ``ValueError``:

* an output the input is too short to hold. Most compressions have a largest
  number of output bytes one input byte can stand for (``RATIO_*`` below);
  the bounds are generous, so no complete file comes near them. Outputs up to
  ``UNCHECKED_BYTES`` skip this.
* any output above ``MAX_DECODED_BYTES``, for the compressions without such a
  bound. It only stops nonsense.
"""

from __future__ import annotations

UNCHECKED_BYTES = 64 << 20

MAX_DECODED_BYTES = 1 << 40

#: Stored samples. The slack covers one-bit samples returned as bytes.
RATIO_STORED = 8
#: PackBits: two bytes repeat a byte 128 times; one-bit samples as bytes.
RATIO_PACKBITS = 64 * 8
#: LZW: a code of at least 9 bits stands for less than 4096 bytes; one-bit
#: samples as bytes.
RATIO_LZW = 4096 * 8
#: Deflate: a match of 258 bytes takes at least two bits.
RATIO_DEFLATE = 1032
#: Zstandard: a block of at most 128 KiB takes at least four bytes.
RATIO_ZSTD = 32768
#: EER: a code of up to 14 bits skips fewer than 2**14 cells.
RATIO_EER = 9400


def check_decoded_size(nbytes, what: str, available=None, ratio=None) -> None:
    """Raise ``ValueError`` if ``nbytes`` of output should not be allocated.

    ``available`` is the number of input bytes the output is decoded from
    and ``ratio`` the most output bytes each can stand for; without them
    only ``MAX_DECODED_BYTES`` applies.
    """
    nbytes = int(nbytes)
    if nbytes > MAX_DECODED_BYTES:
        raise ValueError(
            f"{what}: the file claims {nbytes} bytes of output, more than the "
            f"limit of {MAX_DECODED_BYTES}")
    if (nbytes > UNCHECKED_BYTES and ratio is not None
            and nbytes > ratio * int(available)):
        raise ValueError(
            f"{what}: damaged or truncated file: it claims {nbytes} bytes of "
            f"output, and {available} bytes of input cannot hold that")


def check_decoded_shape(shape, itemsize, what: str, available=None,
                        ratio=None) -> None:
    """:func:`check_decoded_size` for an array."""
    nbytes = int(itemsize)
    for n in shape:
        nbytes *= int(n)
    check_decoded_size(nbytes, what, available, ratio)
