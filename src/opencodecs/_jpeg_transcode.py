"""Lossless JPEG transcode, crop and mosaic, and joining JPEG pieces.

``jpeg_transcode`` and ``jpeg_merge`` take imagecodecs 2026.11.11's
arguments and return the same streams where both link the same libjpeg.
The implementation is this package's own (``codecs/oc_jpegtran.c``):
tiles are entropy-decoded on several threads straight into the output's
coefficient arrays, a single stream that is not cropped goes to the
encoder without a block being copied, and tiles wholly outside a crop
are not decoded.
"""

from __future__ import annotations

from typing import Any

from .core.buffers import _deliver

__all__ = ["jpeg_transcode", "jpeg_merge"]


def jpeg_transcode(data: Any, /, *, tables=None, header=None, colorspace=None,
                   tiles=None, crop=None, optimize=None, progressive=None,
                   copy=None, restart=None, grayscale=None, arithmetic=None,
                   numthreads: int | None = None, out=None):
    """Return a losslessly transcoded, cropped or tiled JPEG stream.

    The input is decoded to DCT coefficients, which are cropped or
    arranged in a grid and entropy-coded again; no pixel is recomputed.

    Parameters
    ----------
    data
        A JPEG stream, or a sequence of tiles in row-major order. Tiles
        outside the last row and column share one size, a multiple of
        the MCU size, and every tile shares the first one's quantization
        tables, sampling factors, precision and color space. A missing
        tile (None or empty) is filled with zero coefficients, which
        decode to mid-gray.
    tables
        A tables-only stream, such as a TIFF JPEGTables tag.
    header
        The JPEG header from SOI to the end of SOS; ``data`` then holds
        entropy-coded data only.
    colorspace
        Color space of the components ('GRAY', 'RGB', 'YCbCr', 'CMYK' or
        'YCCK'), overriding what the markers say.
    tiles
        Tile rows and columns; default one row.
    crop
        Output ``(top, left, height, width)`` in pixels of the tile grid.
        Top and left are multiples of the MCU size; a height or width of 0
        runs to the end of the grid, and anything past the grid is filled
        like a missing tile.
    optimize
        Optimized Huffman tables when True; None is libjpeg's default.
    progressive
        Progressive output when True, else sequential.
    copy
        Markers of the first present tile to keep: 'all' (default),
        'comments', 'icc' or 'none'. JFIF and Adobe markers are written
        by libjpeg to match the output.
    restart
        Restart interval in MCU rows, when greater than 0.
    grayscale
        Keep only the luminance of a YCbCr image.
    arithmetic
        Arithmetic entropy coding when True.
    numthreads
        Threads for decoding tiles; None picks a share of the machine.
    out
        imagecodecs' output contract: None, the ``bytearray`` type, a
        capacity, or a writable buffer that receives the stream.

    Raises
    ------
    ValueError
        Invalid arguments, or tiles that cannot be joined.
    JpegError
        libjpeg cannot read an input or write the output.
    """
    from .codecs._jpegtran import transcode
    result = transcode(data, tables=tables, header=header,
                       colorspace=colorspace, tiles=tiles, crop=crop,
                       optimize=optimize, progressive=progressive, copy=copy,
                       restart=restart, grayscale=grayscale,
                       arithmetic=arithmetic, numthreads=numthreads)
    return _deliver(result, out, "jpeg_transcode")


def jpeg_merge(data: Any, /, *, tables=None, header=None, colorspace=None,
               tiles=None, out=None):
    """Return one JPEG stream joined from a header, tables and data.

    Nothing is decoded or re-encoded. The output holds SOI, the header's
    leading APPn segments, an Adobe marker when ``colorspace`` asks for
    one, the segments of ``tables``, the rest of the header through SOS
    with the frame size of the joined image, the entropy-coded data with
    its restart markers renumbered, and EOI. Without ``header`` the header
    is the first piece's own.

    Tiles are joined at restart markers, such as NDPI restart intervals,
    or stacked as strips: side by side the restart interval must divide
    the tile width in MCUs, and strips without restart markers get a DRI
    of one strip's MCUs. Use :func:`jpeg_transcode` for anything else.

    Parameters
    ----------
    data
        A complete or abbreviated stream, entropy-coded data following
        ``header``, or a sequence of those in row-major order.
    tables
        A tables-only stream, inserted after the leading APPn segments.
    header
        The JPEG header from SOI to the end of SOS.
    colorspace
        Written to an Adobe APP14 marker ('RGB', 'YCbCr', 'CMYK' or
        'YCCK'), replacing Adobe markers and, unless YCbCr, JFIF markers.
        'GRAY' is only checked against the frame.
    tiles
        Tile rows and columns; default one row.
    out
        imagecodecs' output contract; see :func:`jpeg_transcode`.
    """
    from .codecs._jpegtran import merge
    result = merge(data, tables=tables, header=header, colorspace=colorspace,
                   tiles=tiles)
    return _deliver(result, out, "jpeg_merge")
