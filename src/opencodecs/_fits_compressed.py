"""Tile decompression for FITS compressed images (BINTABLE + ZIMAGE).

Compressed FITS images live in a ``BINTABLE`` extension HDU with
``ZIMAGE = T`` and one row per tile. The decoder:

1. Parses the BINTABLE header for tile geometry (``ZBITPIX``, ``ZNAXISn``,
   ``ZTILEn``) and compression metadata (``ZCMPTYPE``, ``ZNAMEn``,
   ``ZVALn``).
2. Reads each row's VLA descriptor (8-byte ``P`` or 16-byte ``Q``):
   element-count + heap offset. The heap holds the actual compressed
   tile bytes.
3. Decompresses each tile using the right algorithm and places it into
   the output ndarray at the tile's (row, col) position.

Supported ``ZCMPTYPE`` values:

* ``RICE_1`` — cfitsio Rice coding, int8/int16/int32 tiles.
  Calls ``_rcomp.decode_raw`` (which we shipped earlier without the
  opencodecs framing header so we can decode bare bitstreams).
* ``GZIP_1`` — zlib stream per tile. Standard.
* ``GZIP_2`` — gzip with byte-shuffling: the encoder splits N-byte
  samples into N byte streams (all high bytes, then all next-most
  bytes, ...), gzips, and the decoder reverses. Useful for floats.
* ``NOCOMPRESS`` — tiles are stored raw (no compression).

* ``HCOMPRESS_1`` — quadtree H-compress, legacy HST + survey data.
* ``PLIO_1`` — IRAF run-length mask encoding (segmentation / catalog
  masks). Rare outside astronomy.

No FITS tile compression algorithm is deferred — full RICE_1 /
GZIP_1 / GZIP_2 / NOCOMPRESS / HCOMPRESS_1 / PLIO_1 coverage.
"""

from __future__ import annotations

import struct
import zlib
from typing import Any

import numpy as np

from .core.parallel import resolve_workers, run_batched

from .codecs._rcomp import decode_raw as _rice_decode_raw, RcompError


def _dither_sequence() -> np.ndarray:
    """The 10000 uniform deviates the FITS standard defines for dithering.

    FITS Standard 4.0, section 10.2.2: the Park-Miller generator with
    a = 16807 and m = 2**31 - 1, seeded with 1, each value seed / m.
    Encoders and decoders must reproduce it exactly: the seeds are
    computed in double precision as written there, and each value is
    then stored as a 32-bit float, as cfitsio stores it, which is what
    every quantized file in practice was written with.
    """
    out = np.empty(10000, np.float32)
    a, m, seed = 16807.0, 2147483647.0, 1.0
    for i in range(10000):
        temp = a * seed
        seed = temp - m * int(temp / m)
        out[i] = seed / m
    return out


_DITHER = None
_NULL_VALUE = -2147483647      # quantized NaN, cfitsio's default ZBLANK
_ZERO_VALUE = -2147483646      # SUBTRACTIVE_DITHER_2's exact zero


def _dequantize(ints, scale, zero, method, row, zdither0, zblank):
    """Undo float quantization for one tile (FITS Standard 4.0, 10.2).

    ``method`` is ZQUANTIZ: NO_DITHER gives ``i * scale + zero``; the
    subtractive dithers subtract the tile's random offsets, which start
    at index ``(row + zdither0 - 1) % 10000`` of :func:`_dither_sequence`
    for the 0-based tile ``row``, before scaling. SUBTRACTIVE_DITHER_2
    also stores an exact 0.0 as -2147483646. Integers equal to
    ``zblank`` are NaN.
    """
    global _DITHER
    i = np.asarray(ints).astype(np.int64).ravel()
    if method in ("SUBTRACTIVE_DITHER_1", "SUBTRACTIVE_DITHER_2"):
        if _DITHER is None:
            _DITHER = _dither_sequence()
        r = _DITHER
        iseed = (row + zdither0 - 1) % 10000
        nextrand = int(r[iseed] * 500)
        # The offsets run through the sequence from nextrand, and when
        # they reach its end restart at a new index taken from the next
        # seed, so they are copied a run at a time.
        offsets = np.empty(i.size, np.float32)
        pos = 0
        while pos < i.size:
            take = min(i.size - pos, 10000 - nextrand)
            offsets[pos:pos + take] = r[nextrand:nextrand + take]
            pos += take
            nextrand += take
            if nextrand == 10000:
                iseed = (iseed + 1) % 10000
                nextrand = int(r[iseed] * 500)
        values = (i - offsets.astype(np.float64) + 0.5) * scale + zero
        if method == "SUBTRACTIVE_DITHER_2":
            values[i == _ZERO_VALUE] = 0.0
    else:
        values = i * scale + zero
    if zblank is not None:
        values[i == zblank] = np.nan
    return values


_BITPIX_TO_DTYPE_SIGNED = {
    8:   np.dtype("u1"),   # FITS BITPIX=8 is unsigned per spec
    16:  np.dtype(">i2"),
    32:  np.dtype(">i4"),
    64:  np.dtype(">i8"),
    -32: np.dtype(">f4"),
    -64: np.dtype(">f8"),
}


def is_compressed_image(header: dict[str, Any]) -> bool:
    """Return True if the HDU's header describes a compressed image."""
    if header.get("XTENSION", "").strip().upper() != "BINTABLE":
        return False
    return bool(header.get("ZIMAGE"))


def _z_params(header: dict[str, Any]) -> dict[str, int]:
    """Extract ZNAMEn / ZVALn pairs into a flat dict."""
    out: dict[str, int] = {}
    i = 1
    while f"ZNAME{i}" in header:
        name = header[f"ZNAME{i}"]
        if isinstance(name, str):
            out[name] = int(header.get(f"ZVAL{i}", 0))
        i += 1
    return out


# BINTABLE scalar-column TFORM codes (FITS standard table 12): repeat
# count followed by a single-letter type. Map type → byte width.
_TFORM_TYPE_WIDTH = {
    "L": 1,   # logical
    "X": 0,   # bit (sub-byte; handled separately)
    "B": 1,   # unsigned byte
    "I": 2,   # int16
    "J": 4,   # int32
    "K": 8,   # int64
    "A": 1,   # character
    "E": 4,   # float32
    "D": 8,   # float64
    "C": 8,   # complex64
    "M": 16,  # complex128
}


def _scalar_tform_size(tform: str) -> int:
    """Byte width of a scalar (non-VLA) BINTABLE column.

    Parses ``<repeat><type>[(...)]`` where repeat defaults to 1 and
    type is a one-letter code. 'X' (bits) and 'P/Q' (VLA) aren't
    valid here — the caller filters VLA before getting here.
    """
    repeat = 0
    i = 0
    while i < len(tform) and tform[i].isdigit():
        repeat = repeat * 10 + int(tform[i])
        i += 1
    if i == 0:
        repeat = 1
    if i >= len(tform):
        return 0
    type_ch = tform[i]
    if type_ch == "X":
        # Bit columns: repeat is the bit count; round up to byte.
        return (repeat + 7) // 8
    return repeat * _TFORM_TYPE_WIDTH.get(type_ch, 0)


def _read_descriptor(buf: bytes, offset: int, is_q: bool) -> tuple[int, int]:
    """Read a single VLA descriptor (P=8 bytes, Q=16 bytes) and return
    ``(n_elements, heap_byte_offset)``. FITS BINTABLEs store these
    as big-endian int32 (P) or int64 (Q)."""
    if is_q:
        n, off = struct.unpack(">qq", buf[offset:offset + 16])
    else:
        n, off = struct.unpack(">ii", buf[offset:offset + 8])
    return int(n), int(off)


def _gzip_decompress(data: bytes) -> bytes:
    """Decompress a gzip OR zlib stream. cfitsio uses gzip for
    ZCMPTYPE='GZIP_1'; some writers tag plain zlib the same way."""
    # ``wbits=31`` accepts gzip; falling back to zlib (wbits=15) handles
    # the rarer case of zlib-headered tiles labeled GZIP_1.
    try:
        return zlib.decompress(data, wbits=31)
    except zlib.error:
        return zlib.decompress(data, wbits=15)


def _gzip2_byte_unshuffle(unshuffled: bytes, itemsize: int) -> bytes:
    """GZIP_2 stores N-byte samples with bytes split into N streams.
    For an ``itemsize=4`` array of M values, the encoded bytes are
    ``[all bytes-0, all bytes-1, all bytes-2, all bytes-3]``. The
    decoder interleaves them back into ``[v0_b0, v0_b1, v0_b2, v0_b3,
    v1_b0, ...]``. This is identical to ``numpy.transpose`` on a
    ``(itemsize, M)`` view."""
    if itemsize == 1:
        return unshuffled
    nvalues = len(unshuffled) // itemsize
    arr = np.frombuffer(unshuffled, dtype=np.uint8).reshape(itemsize, nvalues)
    return arr.T.tobytes()


def decompress_image(
    parent: "FitsStream",  # noqa: F821 -- typing forward ref
    data_offset: int,
    data_size: int,
    header: dict[str, Any],
    numthreads: int | None = None,
    *, max_pending_bytes: int | None = None,
) -> np.ndarray:
    """Decode a compressed-image BINTABLE HDU.

    ``parent`` is the FitsStream whose ``_read(offset, n)`` gives bytes
    at any offset; ``data_offset`` and ``data_size`` are the BINTABLE
    HDU's data-block bounds (the rest of this function reads from there).

    Tiles are decoded across threads into disjoint output rectangles.
    The default reads the BINTABLE and heap in one block. An explicit
    max_pending_bytes reads the descriptor table first, then fetches
    bounded payload batches while earlier batches decode. RICE_1, HCOMPRESS_1 and PLIO_1 all go through
    Cython decoders that release the GIL; GZIP_1 goes through zlib,
    which does too.
    """
    zbitpix = int(header["ZBITPIX"])
    znaxis = int(header["ZNAXIS"])
    z_shape = tuple(int(header[f"ZNAXIS{i}"]) for i in range(znaxis, 0, -1))
    z_tile = tuple(
        int(header.get(f"ZTILE{i}", 1 if i > 1 else header[f"ZNAXIS{i}"]))
        for i in range(znaxis, 0, -1)
    )
    ztype = header.get("ZCMPTYPE", "").strip().upper()
    zparams = _z_params(header)

    out_dtype = _BITPIX_TO_DTYPE_SIGNED.get(zbitpix)
    if out_dtype is None:
        raise ValueError(f"compressed FITS: unsupported ZBITPIX={zbitpix}")

    # Lossy float compression: a float image (ZBITPIX -32 / -64) whose
    # tiles were quantized holds INT32 samples, with ZSCALE / ZZERO (a
    # column per tile, or a header keyword for every tile) giving
    # ``float = int * ZSCALE + ZZERO``. The standard ties quantization
    # to ZSCALE; ZQUANTIZ is optional and defaults to NO_DITHER, and
    # astropy 8 no longer writes it for that default. This tested for
    # ZQUANTIZ alone, so those files decoded to the unscaled integers.
    # ZQUANTIZ = 'NONE' marks a float image compressed losslessly.
    zquantiz = str(header.get("ZQUANTIZ", "NO_DITHER")).strip().upper()
    has_zscale = "ZSCALE" in header or any(
        str(header.get(f"TTYPE{c}", "")).strip().upper() == "ZSCALE"
        for c in range(1, int(header.get("TFIELDS", 0)) + 1))
    is_quantized_float = (
        zbitpix < 0 and zquantiz != "NONE"
        and (has_zscale or header.get("ZQUANTIZ") is not None))
    if zquantiz not in ("NONE", "NO_DITHER", "SUBTRACTIVE_DITHER_1",
                        "SUBTRACTIVE_DITHER_2"):
        raise NotImplementedError(
            f"compressed FITS: ZQUANTIZ={zquantiz!r} is not a quantization "
            f"method of the FITS standard")
    zdither0 = int(header.get("ZDITHER0", 1))

    if znaxis != 2:
        raise NotImplementedError(
            f"compressed FITS: only 2-D images supported, got ZNAXIS={znaxis}"
        )

    # Tile counts per axis. The image is ZNAXIS1 × ZNAXIS2; tiles are
    # ZTILE1 × ZTILE2 (in FITS order). Last tile in each row/col may
    # be partial; tile fits into the image proper (no padding).
    h, w = z_shape           # numpy slowest-first: (rows, cols)
    th, tw = z_tile          # tile (rows, cols)
    n_tile_rows = (h + th - 1) // th
    n_tile_cols = (w + tw - 1) // tw
    expected_tiles = n_tile_rows * n_tile_cols

    # ---------- BINTABLE structure ----------
    # NAXIS1 = bytes per row, NAXIS2 = number of rows.
    # First column is COMPRESSED_DATA; we don't need the column index
    # because that column is always TFORM='1PB(n)' or '1QB(n)' — a
    # variable-length array of bytes — and we can scan TFORMn to find
    # which column it is.
    n_naxis1 = int(header["NAXIS1"])
    n_naxis2 = int(header["NAXIS2"])
    pcount = int(header.get("PCOUNT", 0))
    theap = int(header.get("THEAP", n_naxis1 * n_naxis2))
    tfields = int(header.get("TFIELDS", 0))

    # Walk all BINTABLE columns and record byte offsets of every VLA
    # descriptor we care about. Real compressed-FITS files have up to
    # three relevant variable-length columns:
    #
    #   * COMPRESSED_DATA — the primary ZCMPTYPE-encoded tile.
    #   * GZIP_COMPRESSED_DATA — fallback gzip-encoded tile that's
    #     used when the primary compressor would have made the tile
    #     *bigger* than raw bytes (incompressible-tile escape hatch).
    #   * UNCOMPRESSED_DATA — fallback for tiles stored raw.
    #
    # Plus scalar (non-VLA) columns like ``ZSCALE`` (1D) and ``ZZERO``
    # (1D) for lossy float compression. We don't apply those scale
    # factors yet but we have to walk past them to compute correct
    # offsets for any VLA columns that come after.
    comp_col_offset = -1
    gzip_col_offset = -1
    uncomp_col_offset = -1
    zscale_col_offset = -1
    zzero_col_offset = -1
    zblank_col_offset = -1
    is_q = False
    gzip_is_q = False
    uncomp_is_q = False
    # Element-byte-width of the COMPRESSED_DATA VLA. ``1PB`` (= 1) for
    # byte-output compressors (RICE_1 / GZIP_1 / GZIP_2 / HCOMPRESS_1);
    # ``1PI`` (= 2) for PLIO_1 which stores its run-length opcodes as
    # 16-bit shorts. The descriptor's count is in elements, not bytes,
    # so we need this to compute the actual heap-payload byte length.
    comp_elem_size = 1
    cursor = 0
    for col in range(1, tfields + 1):
        ttype = header.get(f"TTYPE{col}", "").strip().upper()
        tform = header.get(f"TFORM{col}", "").strip().upper()
        is_var = "P" in tform or "Q" in tform
        col_is_q = "Q" in tform
        if is_var:
            desc_size = 16 if col_is_q else 8
            if ttype == "COMPRESSED_DATA":
                comp_col_offset = cursor
                is_q = col_is_q
                # Pull the element-type letter from TFORMn (e.g. 'B'
                # from '1PB(8192)' or 'I' from '1PI(8192)'). The letter
                # follows 'P' or 'Q'; bytes is the safe default.
                p_idx = tform.find("Q" if col_is_q else "P")
                if p_idx >= 0 and p_idx + 1 < len(tform):
                    comp_elem_size = _TFORM_TYPE_WIDTH.get(
                        tform[p_idx + 1], 1,
                    ) or 1
            elif ttype == "GZIP_COMPRESSED_DATA":
                gzip_col_offset = cursor
                gzip_is_q = col_is_q
            elif ttype == "UNCOMPRESSED_DATA":
                uncomp_col_offset = cursor
                uncomp_is_q = col_is_q
            cursor += desc_size
        else:
            # Scalar columns: ZSCALE / ZZERO carry per-tile quantization
            # parameters for lossy float compression. Other scalars are
            # walked past so subsequent VLA offsets stay accurate.
            if ttype == "ZSCALE":
                zscale_col_offset = cursor
            elif ttype == "ZZERO":
                zzero_col_offset = cursor
            elif ttype == "ZBLANK":
                zblank_col_offset = cursor
            cursor += _scalar_tform_size(tform)
    if comp_col_offset < 0:
        raise ValueError(
            "compressed FITS: BINTABLE has no COMPRESSED_DATA column"
        )

    if n_naxis2 != expected_tiles:
        raise ValueError(
            f"compressed FITS: BINTABLE NAXIS2={n_naxis2} != expected "
            f"tile count {expected_tiles}"
        )

    # ---------- read the entire BINTABLE + heap (one block) ----------
    # PCOUNT is the heap size in bytes. THEAP is the offset of the heap
    # start from the beginning of the data area. For the common case
    # THEAP == NAXIS1*NAXIS2, the layout is just [rows][heap].
    total_size = max(theap + pcount, n_naxis1 * n_naxis2)
    if total_size > data_size:
        raise ValueError(
            f"compressed FITS: data area {data_size} bytes is shorter "
            f"than declared THEAP+PCOUNT = {total_size}"
        )
    table_size = n_naxis1 * n_naxis2
    requested_size = table_size if max_pending_bytes is not None else total_size
    buf = parent._read(data_offset, requested_size)
    if len(buf) != requested_size:
        raise ValueError("compressed FITS: truncated table or heap")
    heap_start = theap

    # ---------- allocate output, decompress + place each tile ----------
    out = np.empty((h, w), dtype=out_dtype)
    bytes_per_pixel = abs(zbitpix) // 8
    # For quantized floats the encoded samples are int32 even though
    # ZBITPIX says float — switch the bytes-per-pixel / staging dtype
    # accordingly.
    tile_dtype = out_dtype
    if is_quantized_float:
        bytes_per_pixel = 4
        tile_dtype = np.dtype(">i4")

    def _tile_info(row_idx):
        row_byte = row_idx * n_naxis1
        # Primary compressed-data descriptor.
        nelems_payload, heap_off = _read_descriptor(
            buf, row_byte + comp_col_offset, is_q,
        )

        # Fallback paths: when COMPRESSED_DATA's primary descriptor has
        # count=0, real-world compressed FITS stores the tile in either
        # GZIP_COMPRESSED_DATA (lossless gzipped *original-dtype* bytes,
        # used when quantization would have hurt the tile too much) or
        # UNCOMPRESSED_DATA (literal original bytes). The fallback tile
        # is NOT quantized — when we hit one in a float-quantized
        # image, the tile decode produces the final float values
        # directly with no ZSCALE / ZZERO rescale applied.
        tile_ztype = ztype
        tile_is_quantized = is_quantized_float
        tile_decode_dtype = tile_dtype
        if nelems_payload == 0 and gzip_col_offset >= 0:
            n2, off2 = _read_descriptor(
                buf, row_byte + gzip_col_offset, gzip_is_q,
            )
            if n2 > 0:
                nelems_payload, heap_off = n2, off2
                tile_ztype = "GZIP_1"
                tile_is_quantized = False
                tile_decode_dtype = out_dtype  # raw float / int bytes
        if nelems_payload == 0 and uncomp_col_offset >= 0:
            n3, off3 = _read_descriptor(
                buf, row_byte + uncomp_col_offset, uncomp_is_q,
            )
            if n3 > 0:
                nelems_payload, heap_off = n3, off3
                tile_ztype = "NOCOMPRESS"
                tile_is_quantized = False
                tile_decode_dtype = out_dtype
        # nelems_payload is element count; multiply by the column's
        # element byte width to get the actual heap byte length (1 for
        # PB, 2 for PI / PLIO_1 shorts).
        payload_nbytes = nelems_payload * comp_elem_size
        if heap_off < 0 or payload_nbytes < 0 or heap_off + payload_nbytes > total_size - heap_start:
            raise ValueError("compressed FITS: tile payload extends beyond the heap")
        return (row_byte, heap_off, payload_nbytes, tile_ztype,
                tile_is_quantized, tile_decode_dtype)

    def _tile(row_idx: int, payload=None) -> None:
        # tile (tr, tc), row-major: tr = row_idx // n_tile_cols
        tr = row_idx // n_tile_cols
        tc = row_idx % n_tile_cols
        y0 = tr * th
        y1 = min(y0 + th, h)
        x0 = tc * tw
        x1 = min(x0 + tw, w)
        tile_h = y1 - y0
        tile_w = x1 - x0
        tile_nelems = tile_h * tile_w

        (row_byte, heap_off, payload_nbytes, tile_ztype,
         tile_is_quantized, tile_decode_dtype) = _tile_info(row_idx)
        if payload is None:
            payload = bytes(buf[heap_start + heap_off:heap_start + heap_off + payload_nbytes])
        if len(payload) != payload_nbytes:
            raise ValueError("compressed FITS: truncated tile payload")

        if tile_ztype == "RICE_1" or tile_ztype == "":
            tile_raw_u = _rice_decode_raw(
                payload,
                nelements=tile_nelems,
                blocksize=zparams.get("BLOCKSIZE", 32),
                bytes_per_pixel=zparams.get("BYTEPIX", bytes_per_pixel),
            )
            # rdecomp emits unsigned; view as the signed dtype.
            if tile_decode_dtype.kind == "i":
                tile_arr = tile_raw_u.view(tile_decode_dtype.newbyteorder("=")).copy()
            else:
                tile_arr = tile_raw_u
        elif tile_ztype in ("GZIP_1", "GZIP"):
            raw = _gzip_decompress(payload)
            tile_arr = np.frombuffer(raw, dtype=tile_decode_dtype)
            if tile_arr.size != tile_nelems:
                raise ValueError(
                    f"compressed FITS: tile {row_idx} decoded to "
                    f"{tile_arr.size} elements, expected {tile_nelems}"
                )
        elif tile_ztype == "GZIP_2":
            raw = _gzip2_byte_unshuffle(
                _gzip_decompress(payload), tile_decode_dtype.itemsize,
            )
            tile_arr = np.frombuffer(raw, dtype=tile_decode_dtype)
        elif tile_ztype == "NOCOMPRESS":
            tile_arr = np.frombuffer(payload, dtype=tile_decode_dtype)
        elif tile_ztype == "HCOMPRESS_1":
            from .codecs._hcomp import decode_raw as _hcomp_decode_raw
            # cfitsio's H-decompress returns int32 regardless of the
            # original BITPIX. The ``SMOOTH`` parameter is stored in
            # ZNAMEn/ZVALn (default 0). cfitsio (imcompress.c) decodes
            # 8- and 16-bit images in 32-bit arithmetic and everything
            # deeper in 64-bit (fits_hdecompress64), as astropy does: a
            # quantized float's samples sit near -2**31, where the
            # 32-bit inverse transform's sums overflow and every pixel
            # of the tile came out wrong.
            smooth = zparams.get("SMOOTH", 0)
            hc_bpp = 4 if zbitpix in (8, 16) else 8
            raw_arr, ny_h, nx_h = _hcomp_decode_raw(
                payload, smooth=smooth, bytes_per_pixel=hc_bpp,
            )
            if ny_h * nx_h != tile_nelems:
                raise ValueError(
                    f"compressed FITS HCOMPRESS_1: tile {row_idx} decoded "
                    f"to {ny_h}x{nx_h}, expected {tile_h}x{tile_w}"
                )
            # cfitsio's hdecompress returns elements in (ny, nx) order
            # where ny is the fastest-varying axis — matches numpy
            # slow-first when we ask for shape (tile_h, tile_w).
            # The output dtype above was int32/int64; cast down to
            # the FITS target (int8/int16 for quantized integer tiles).
            tile_arr = raw_arr.astype(tile_decode_dtype, copy=False)
        elif tile_ztype == "PLIO_1":
            from .codecs._plio import decode_raw as _plio_decode_raw
            # PLIO is used for integer masks (segmentation, catalog
            # masks). pl_l2pi decodes into int32; cast down to the
            # FITS target dtype (typically int8 / int16).
            tile_arr_i32 = _plio_decode_raw(payload, nelements=tile_nelems)
            tile_arr = tile_arr_i32.astype(tile_decode_dtype, copy=False)
        else:
            raise NotImplementedError(
                f"compressed FITS: ZCMPTYPE={tile_ztype!r} is not supported "
                f"yet (only RICE_1 / GZIP_1 / GZIP_2 / NOCOMPRESS / "
                f"HCOMPRESS_1 / PLIO_1)"
            )

        # Apply per-tile ZSCALE / ZZERO for quantized float compression.
        # Skip for fallback tiles (gzip / uncompressed) — those hold
        # the original float bytes already.
        if tile_is_quantized:
            scale = float(header.get("ZSCALE", 1.0))
            zero = float(header.get("ZZERO", 0.0))
            zblank = header.get("ZBLANK")
            if zscale_col_offset >= 0:
                scale = struct.unpack(
                    ">d",
                    buf[row_byte + zscale_col_offset
                        : row_byte + zscale_col_offset + 8],
                )[0]
            if zzero_col_offset >= 0:
                zero = struct.unpack(
                    ">d",
                    buf[row_byte + zzero_col_offset
                        : row_byte + zzero_col_offset + 8],
                )[0]
            if zblank_col_offset >= 0:
                zblank = struct.unpack(
                    ">i",
                    buf[row_byte + zblank_col_offset
                        : row_byte + zblank_col_offset + 4],
                )[0]
            float_tile = _dequantize(
                tile_arr, scale, zero, zquantiz, row_idx, zdither0,
                None if zblank is None else int(zblank),
            ).astype(out_dtype)
            out[y0:y1, x0:x1] = float_tile.reshape(tile_h, tile_w)
        else:
            out[y0:y1, x0:x1] = tile_arr.reshape(tile_h, tile_w)

    workers = resolve_workers(
        numthreads, n_naxis2,
        # NOCOMPRESS tiles are a reshape and a copy, so a file made
        # entirely of them has nothing to divide. Any other ZCMPTYPE
        # does, and a mixed file is dominated by the compressed ones.
        has_decode_work=ztype not in ("NOCOMPRESS",),
        output_bytes=out.nbytes)
    if max_pending_bytes is None:
        run_batched(_tile, range(n_naxis2), workers, name="fits")
    else:
        from .core.pipeline import map_bounded, range_batches
        # The descriptor table is retained metadata. Heap payload and
        # tile reconstruction scratch are bounded separately from output.
        scratch = th * tw * max(out_dtype.itemsize, 8) * 3
        def descriptors():
            for row in range(n_naxis2):
                info = _tile_info(row)
                yield row, data_offset + heap_start + info[1], info[2]
        cost = lambda item: item[2] + scratch
        batches = range_batches(descriptors(), cost,
                                max_bytes=max(1, min(4 << 20, max_pending_bytes // (workers + 1))), max_items=32)
        source = getattr(parent, "_ds", getattr(parent._read, "__self__", None))
        read_many = getattr(source, "read_many", None)
        def fetch(batch):
            ranges = [(offset, size) for _, offset, size in batch]
            blobs = (read_many(ranges) if read_many is not None else
                     [parent._read(offset, size) for offset, size in ranges])
            return tuple((item[0], blob) for item, blob in zip(batch, blobs))
        def place(batch):
            for row, blob in batch:
                _tile(row, blob)
        for _ in map_bounded(place, batches, workers, prepare=fetch,
                             size=lambda batch: sum(cost(item) for item in batch),
                             max_bytes=max_pending_bytes, name="fits"):
            pass
    return out
