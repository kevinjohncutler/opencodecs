"""TiffCodec — native TIFF reader, no libtiff/tifffile dependency.

Walks the IFD chain via opencodecs.codecs._tiff (Cython), exposes one
TiffPage per IFD, and decodes tiles/strips through opencodecs's existing
native compression codecs.

Initial scope (Tier 5 session 1):
  * Header parse + IFD walk: TIFF 6.0 + BigTIFF
  * Tile / strip layout extraction
  * Decode for compression == NONE (Tier 5 session 2 layers in
    deflate / jpeg / lzw / packbits / zstd / jxl / lerc / jpeg2k)

The Reader API is the same as opencodecs's other multi-frame codecs:
``iter_frames()``, ``[idx]`` random access, ``read()`` materializes
the first IFD.
"""

from __future__ import annotations

import importlib
import io
import mmap
import os
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from .core.damaged import damaged
from .core.limits import (
    RATIO_DEFLATE, RATIO_EER, RATIO_LZW, RATIO_PACKBITS, RATIO_STORED,
    RATIO_ZSTD, UNCHECKED_BYTES, check_decoded_shape, check_decoded_size,
)

from .core.codec import Codec, Reader
from .core.parallel import resolve_workers, run_batched
from .core.pipeline import native_workers
from .core._optional_backend import import_or_stubs

(
    _tiff_parse_ifd_chain, _tiff_parse_ifd, _tiff_copy_strips,
    _tiff_check_signature,
    _tiff_packbits_decode, _tiff_lzw_decode,
    _tiff_undo_horizontal_u8, _tiff_undo_horizontal_u16,
    _tiff_undo_horizontal_u32, _tiff_undo_horizontal_u64,
    _tiff_undo_floating_point,
    TAG_IMAGE_WIDTH, TAG_IMAGE_LENGTH, TAG_BITS_PER_SAMPLE,
    TAG_COMPRESSION, TAG_PHOTOMETRIC,
    TAG_STRIP_OFFSETS, TAG_SAMPLES_PER_PIXEL, TAG_ROWS_PER_STRIP,
    TAG_STRIP_BYTE_COUNTS, TAG_PLANAR_CONFIG,
    TAG_TILE_WIDTH, TAG_TILE_LENGTH, TAG_TILE_OFFSETS,
    TAG_TILE_BYTE_COUNTS, TAG_SAMPLE_FORMAT,
    TAG_PREDICTOR, TAG_JPEG_TABLES, TAG_SUB_IFDS,
    CMP_NONE, CMP_DEFLATE, CMP_ADOBE_DEFLATE,
    CMP_JPEG, CMP_LZW, CMP_PACKBITS,
    CMP_ZSTD, CMP_WEBP, CMP_JXL, CMP_JPEG2000, CMP_LERC, CMP_LERC_LEGACY,
    CMP_EER_V0, CMP_EER_V1, CMP_EER_V2,
    TAG_EER_SKIPBITS, TAG_EER_HORZBITS, TAG_EER_VERTBITS,
    _HAVE_BACKEND,
) = import_or_stubs(
    "opencodecs.codecs._tiff",
    "parse_ifd_chain", "parse_ifd",
    "copy_strips_from_buffer", "check_signature",
    "packbits_decode", "lzw_decode",
    "undo_horizontal_u8", "undo_horizontal_u16",
    "undo_horizontal_u32", "undo_horizontal_u64", "undo_floating_point",
    "TAG_IMAGE_WIDTH", "TAG_IMAGE_LENGTH", "TAG_BITS_PER_SAMPLE",
    "TAG_COMPRESSION", "TAG_PHOTOMETRIC",
    "TAG_STRIP_OFFSETS", "TAG_SAMPLES_PER_PIXEL", "TAG_ROWS_PER_STRIP",
    "TAG_STRIP_BYTE_COUNTS", "TAG_PLANAR_CONFIG",
    "TAG_TILE_WIDTH", "TAG_TILE_LENGTH", "TAG_TILE_OFFSETS",
    "TAG_TILE_BYTE_COUNTS", "TAG_SAMPLE_FORMAT",
    "TAG_PREDICTOR", "TAG_JPEG_TABLES", "TAG_SUB_IFDS",
    "CMP_NONE", "CMP_DEFLATE", "CMP_ADOBE_DEFLATE",
    "CMP_JPEG", "CMP_LZW", "CMP_PACKBITS",
    "CMP_ZSTD", "CMP_WEBP", "CMP_JXL", "CMP_JPEG2000",
    "CMP_LERC", "CMP_LERC_LEGACY",
    "CMP_EER_V0", "CMP_EER_V1", "CMP_EER_V2",
    "TAG_EER_SKIPBITS", "TAG_EER_HORZBITS", "TAG_EER_VERTBITS",
)


# Predictor 2 kernels by sample width in bytes.
_UNDO_HORIZONTAL = {
    1: _tiff_undo_horizontal_u8, 2: _tiff_undo_horizontal_u16,
    4: _tiff_undo_horizontal_u32, 8: _tiff_undo_horizontal_u64,
}


# Lazy imports of opencodecs's existing native codecs — only loaded
# when a TIFF actually uses each compression. Keeps `import opencodecs`
# fast on systems where (e.g.) libjxl isn't built.
def _decode_via(modname: str, attr: str = "decode"):
    """Look up a decode function from another opencodecs codec. Returns
    the callable, or a clear ImportError stub if the backend isn't built."""
    fn, _have = import_or_stubs(modname, attr)
    return fn[0]   # import_or_stubs returns (fn, have) tuple; fn is unwrapped


_DECODERS_CACHE: dict[str, callable] = {}

def _get_decoder(modname: str):
    fn = _DECODERS_CACHE.get(modname)
    if fn is None:
        from importlib import import_module
        try:
            mod = import_module(modname)
            fn = getattr(mod, "decode")
        except ImportError as exc:
            def _missing(*_a, _name=modname, _exc=exc, **_kw):
                raise ImportError(
                    f"TIFF: codec {_name!r} backend not built on this "
                    f"platform — needed for the compressed tile dispatch. "
                    f"({_exc})"
                )
            fn = _missing
        _DECODERS_CACHE[modname] = fn
    return fn


# ---------------------------------------------------------------------------
# Tag → scalar helper
# ---------------------------------------------------------------------------


# Threads default off for a handful of segments: spinning up a pool to
# decode three strips costs more than it saves. The threshold is low
# because the crossover is low -- a tiled TIFF is usually hundreds of
# tiles, and anything with only a few has little work to divide.
_TIFF_PARALLEL_MIN_SEGMENTS = 4
_TIFF_MAX_WORKERS = 16
#: Least compressed input worth a worker. Workers are sized by whichever asks
#: for more: 1 MiB of output each (the shared default, right for writing the
#: output) or this much compressed input (the decompression itself). Output
#: alone held a 2000 x 2000 uint16 deflate image, 6.8 MB compressed in 31
#: strips, to 7 workers: 4.05 ms, against 1.91 ms on 16 and 4.20 ms for
#: tifffile. Input alone would serialize a nearly empty int32 mask (16 MB
#: out, 20 KB in), which is fastest on 15 (20-core Mac, 2026-10-02).
_TIFF_MIN_INPUT_BYTES_PER_WORKER = 256 << 10


def _resolve_tiff_workers(numthreads: int | None, n_segments: int,
                          has_decode_work: bool = True,
                          output_bytes: int | None = None,
                          input_bytes: int | None = None) -> int:
    """TIFF's segment count and thresholds, on the shared policy.

    The reasoning this used to carry lives in core.parallel now, where
    the other formats that fan out over independent pieces can reach
    it. What stays here is what is actually about TIFF: the segment
    count, and that "a handful" means four strips.
    """
    by_output = resolve_workers(
        numthreads, n_segments,
        has_decode_work=has_decode_work,
        output_bytes=output_bytes,
        min_items=_TIFF_PARALLEL_MIN_SEGMENTS,
        max_workers=_TIFF_MAX_WORKERS,
    )
    if numthreads is not None or not has_decode_work or not input_bytes:
        return by_output
    by_input = resolve_workers(
        None, n_segments,
        output_bytes=input_bytes,
        min_items=_TIFF_PARALLEL_MIN_SEGMENTS,
        max_workers=_TIFF_MAX_WORKERS,
        min_bytes_per_worker=_TIFF_MIN_INPUT_BYTES_PER_WORKER,
    )
    return max(by_output, by_input)


# numpy writes native order as "=" and single-byte types as "|", so a
# character comparison cannot answer "do these two need a swap".
_NATIVE_BYTEORDER = "<" if sys.byteorder == "little" else ">"


def _resolved_byteorder(dt: np.dtype) -> str:
    """A dtype's byte order as "<" or ">", with native resolved."""
    bo = np.dtype(dt).byteorder
    return _NATIVE_BYTEORDER if bo in ("=", "|") else bo


def _byteorder_differs(a, b) -> bool:
    """True when reinterpreting `a` as `b` requires a byte swap.

    Single-byte types never do, whatever they claim.
    """
    if np.dtype(a).itemsize == 1 or np.dtype(b).itemsize == 1:
        return False
    return _resolved_byteorder(a) != _resolved_byteorder(b)


def _tag(tags: dict, tag_id: int, default=None):
    """Return the resolved value of a tag (None if absent)."""
    e = tags.get(tag_id)
    if e is None:
        return default
    return e[2]


def _tag_seq(tags: dict, tag_id: int) -> tuple:
    """Return tag value as a tuple even if count == 1."""
    v = _tag(tags, tag_id)
    if v is None:
        return ()
    if isinstance(v, (tuple, list)):
        return tuple(v)
    return (v,)


# Sample-format codes per TIFF 6.0 §10:
#   1 = unsigned int (default)
#   2 = signed int
#   3 = IEEE float
#   4 = undefined
#   6 = complex IEEE float (libtiff's SAMPLEFORMAT_COMPLEXIEEEFP; the
#       BitsPerSample value covers both components)
def _dtype_for(bits_per_sample: int, sample_format: int) -> np.dtype:
    """Return a numpy dtype for the given (bits, sample_format) pair."""
    if sample_format == 6:  # complex float: real then imaginary
        if bits_per_sample == 64:
            return np.dtype(np.complex64)
        if bits_per_sample == 128:
            return np.dtype(np.complex128)
        raise NotImplementedError(
            f"TIFF: complex float dtype with {bits_per_sample} bps not supported"
        )
    if sample_format == 3:  # float
        if bits_per_sample == 16:
            return np.dtype(np.float16)
        if bits_per_sample == 32:
            return np.dtype(np.float32)
        if bits_per_sample == 64:
            return np.dtype(np.float64)
        raise NotImplementedError(
            f"TIFF: float dtype with {bits_per_sample} bps not supported"
        )
    if sample_format == 2:  # signed int
        if bits_per_sample == 8:
            return np.dtype(np.int8)
        if bits_per_sample == 16:
            return np.dtype(np.int16)
        if bits_per_sample == 32:
            return np.dtype(np.int32)
        if bits_per_sample == 64:
            return np.dtype(np.int64)
        raise NotImplementedError(
            f"TIFF: signed int dtype with {bits_per_sample} bps not supported"
        )
    # Default: unsigned int
    if bits_per_sample == 8:
        return np.dtype(np.uint8)
    if bits_per_sample == 16:
        return np.dtype(np.uint16)
    if bits_per_sample == 32:
        return np.dtype(np.uint32)
    if bits_per_sample == 64:
        return np.dtype(np.uint64)
    if bits_per_sample == 1:
        # Bilevel TIFFs — exposed as bool ndarray after row-aligned
        # packed-bit unpacking happens in TiffPage.asarray().
        return np.dtype(np.bool_)
    raise NotImplementedError(f"TIFF: unsupported bps={bits_per_sample}")


# ---------------------------------------------------------------------------
# TiffPage — one IFD's worth of metadata + decode methods
# ---------------------------------------------------------------------------


class TiffPage:
    """One TIFF page (IFD). Attribute access exposes the common metadata.

    For raw tag access, see ``page.tags`` (dict by tag ID).
    """

    @damaged("TIFF", also=(TypeError,))
    def __init__(self, stream: "TiffStream", index: int, tags: dict):
        self._stream = stream
        self.index = int(index)
        self.tags = tags

        self.width = int(_tag(self.tags, TAG_IMAGE_WIDTH, 0))
        self.height = int(_tag(self.tags, TAG_IMAGE_LENGTH, 0))
        self.compression = int(_tag(self.tags, TAG_COMPRESSION, CMP_NONE))
        self.photometric = int(_tag(self.tags, TAG_PHOTOMETRIC, 0))
        self.samples_per_pixel = int(_tag(self.tags, TAG_SAMPLES_PER_PIXEL, 1))
        self.planar_config = int(_tag(self.tags, TAG_PLANAR_CONFIG, 1))

        bps_raw = _tag(self.tags, TAG_BITS_PER_SAMPLE, 1)
        if isinstance(bps_raw, (tuple, list)):
            # All channels must have the same width for now. (Mixed-width
            # samples are exotic; deferred until we have a use case.)
            if len(set(bps_raw)) > 1:
                raise NotImplementedError(
                    f"TIFF: per-channel bps differs ({bps_raw}); not yet supported"
                )
            self.bits_per_sample = int(bps_raw[0])
        else:
            self.bits_per_sample = int(bps_raw)

        sf_raw = _tag(self.tags, TAG_SAMPLE_FORMAT, 1)
        if isinstance(sf_raw, (tuple, list)):
            if len(set(sf_raw)) > 1:
                raise NotImplementedError(
                    f"TIFF: per-channel SampleFormat differs ({sf_raw}); not yet supported"
                )
            self.sample_format = int(sf_raw[0])
        else:
            self.sample_format = int(sf_raw)

        self.dtype = _dtype_for(self.bits_per_sample, self.sample_format)

        self.predictor = int(_tag(self.tags, TAG_PREDICTOR, 1))
        # JPEGTables (tag 347) — common JPEG quantization/Huffman tables
        # shared across all tiles in a JPEG-compressed TIFF. Stitched
        # into each tile's stream before libjpeg decode.
        jt = _tag(self.tags, TAG_JPEG_TABLES)
        self.jpeg_tables = bytes(jt) if isinstance(jt, (bytes, bytearray, memoryview)) else None

        # Tile vs strip layout. Standard cases are easy: TileOffsets
        # present → tiled, StripOffsets present → striped. Some legacy
        # libtiff samples (quad-tile.tif, cramps-tile.tif) declare
        # TileWidth+TileLength but store the actual tile data under
        # StripOffsets/StripByteCounts — that's nonstandard but
        # libtiff/tifffile handle it by treating the strips as tiles
        # when their count matches the tile grid. Mirror that.
        tw = _tag(self.tags, TAG_TILE_WIDTH)
        tl = _tag(self.tags, TAG_TILE_LENGTH)
        tile_offsets = _tag_seq(self.tags, TAG_TILE_OFFSETS)
        strip_offsets = _tag_seq(self.tags, TAG_STRIP_OFFSETS)
        if tw is not None and tl is not None and tile_offsets:
            self.is_tiled = True
            self.tile_width = int(tw)
            self.tile_height = int(tl)
            self.offsets = tile_offsets
            self.byte_counts = _tag_seq(self.tags, TAG_TILE_BYTE_COUNTS)
        elif tw is not None and tl is not None and strip_offsets:
            # Legacy tile-as-strip layout. Confirm the count matches the
            # tile grid before trusting it; otherwise fall through to
            # treating the file as striped.
            tw_i = int(tw)
            tl_i = int(tl)
            tiles_per_row = (self.width + tw_i - 1) // tw_i
            tiles_per_col = (self.height + tl_i - 1) // tl_i
            grid = tiles_per_row * tiles_per_col
            if len(strip_offsets) == grid:
                self.is_tiled = True
                self.tile_width = tw_i
                self.tile_height = tl_i
                self.offsets = strip_offsets
                self.byte_counts = _tag_seq(self.tags, TAG_STRIP_BYTE_COUNTS)
            else:
                self.is_tiled = False
                self.tile_width = self.width
                rps = _tag(self.tags, TAG_ROWS_PER_STRIP, self.height)
                self.tile_height = int(rps)
                self.offsets = strip_offsets
                self.byte_counts = _tag_seq(self.tags, TAG_STRIP_BYTE_COUNTS)
        else:
            self.is_tiled = False
            self.tile_width = self.width
            rps = _tag(self.tags, TAG_ROWS_PER_STRIP, self.height)
            self.tile_height = int(rps)
            self.offsets = strip_offsets
            self.byte_counts = _tag_seq(self.tags, TAG_STRIP_BYTE_COUNTS)

        # tiles per row, total tiles
        self.tiles_x = (self.width + self.tile_width - 1) // self.tile_width
        self.tiles_y = (self.height + self.tile_height - 1) // self.tile_height

        # TIFF 6.0 section 8: a PlanarConfiguration=2 page stores one run of
        # strips or tiles per sample, SamplesPerPixel runs in all. Earlier
        # versions of this package's writer tagged pages 2 but stored the
        # samples interleaved, with a single run. A separate-plane page with
        # exactly one run can hold nothing else, so it is read as the
        # interleaved data it is. A count that matches neither layout is
        # left to the range check in asarray.
        if (self.planar_config == 2 and self.samples_per_pixel > 1
                and len(self.offsets) == self.tiles_x * self.tiles_y):
            self.planar_config = 1

        # SubIFD offsets (TIFF tag 330) — bioformats / pyramid OME-TIFFs
        # use these to attach sub-resolution levels to a top-level IFD.
        # ``_tag`` returns a scalar for count==1 and a tuple otherwise; we
        # always want a tuple here even for a single sub-IFD.
        sub_offsets = self.tags.get(TAG_SUB_IFDS)
        if sub_offsets is None:
            self._subifd_offsets: tuple[int, ...] = ()
        else:
            v = sub_offsets[2]   # (dtype, count, value)
            if isinstance(v, (tuple, list)):
                self._subifd_offsets = tuple(int(o) for o in v)
            else:
                self._subifd_offsets = (int(v),)
        self._subifd_pages: list["TiffPage"] | None = None

    @property
    def subifds(self) -> list["TiffPage"]:
        """Sub-resolution IFDs attached to this page via tag 330.

        bioformats / OME-TIFF's preferred pyramid layout: each
        full-resolution page carries a SubIFDs tag whose values are
        offsets to additional IFDs holding the same image at lower
        resolutions. This walks the chain lazily and returns one
        :class:`TiffPage` per sub-IFD. Returns an empty list when the
        page has no SubIFDs.
        """
        if self._subifd_pages is None:
            self._subifd_pages = []
            for offset in self._subifd_offsets:
                tags, _next = _tiff_parse_ifd(
                    self._stream._read,
                    self._stream._byte_order,
                    self._stream._is_bigtiff,
                    offset,
                )
                # Indexed within parent for diagnostics; share the stream.
                sub = TiffPage(self._stream, -1, tags)
                self._subifd_pages.append(sub)
        return self._subifd_pages

    @property
    def shape(self) -> tuple:
        if self.samples_per_pixel == 1:
            return (self.height, self.width)
        return (self.height, self.width, self.samples_per_pixel)

    def __repr__(self) -> str:
        comp = _COMPRESSION_NAMES.get(self.compression, f"comp={self.compression}")
        layout = "tiled" if self.is_tiled else "striped"
        return (
            f"<TiffPage {self.index} {self.width}x{self.height} "
            f"{self.dtype.name} samples={self.samples_per_pixel} "
            f"{layout} {self.tile_width}x{self.tile_height} {comp}>"
        )

    # ----- decode -----

    def _check_claims(self) -> None:
        """Refuse a page whose tags cannot describe an image.

        Runs before anything is allocated or looped over on their word.
        """
        planes = self.samples_per_pixel if self.planar_config == 2 else 1
        need = self.tiles_x * self.tiles_y * planes
        have = min(len(self.offsets), len(self.byte_counts))
        if need > have:
            raise ValueError(
                f"TIFF: tile index {have} out of range: {self.height} x "
                f"{self.width} x {self.samples_per_pixel} in pieces of "
                f"{self.tile_height} x {self.tile_width} needs {need}, "
                f"have {len(self.offsets)} offsets and "
                f"{len(self.byte_counts)} byte counts")
        if self.tile_height * self.tile_width > UNCHECKED_BYTES:
            # A tile decodes whole, however little of it lies in the image.
            check_decoded_size(self._expected_uncompressed_bytes(), "TIFF")
        if (self.height * self.width * self.samples_per_pixel
                * self.dtype.itemsize) > UNCHECKED_BYTES:
            counts = self.byte_counts
            buf = getattr(self._stream._read, "_buf", None)
            if buf is not None:
                counts = [min(c, len(buf)) for c in counts]
            check_decoded_shape(
                self.shape, self.dtype.itemsize, "TIFF", sum(counts),
                _EXPANSION.get(self.compression))

    def _expected_uncompressed_bytes(self) -> int:
        """Bytes one decompressed tile/strip should produce.

        Tiles store the FULL padded tile; strips store actual rows.
        Under PlanarConfiguration=2 each segment contains only ONE
        channel's worth of data, so the samples_per_pixel factor
        drops out of the expected size. For 1-bit images each row
        is padded to a byte boundary (TIFF 6 spec)."""
        h = self.tile_height
        w = self.tile_width
        spp_per_segment = 1 if self.planar_config == 2 else self.samples_per_pixel
        if self.bits_per_sample == 1:
            row_bytes = (w + 7) // 8
            return h * row_bytes * spp_per_segment
        return h * w * spp_per_segment * self.dtype.itemsize

    def _bytes_to_array(self, raw_bytes) -> np.ndarray:
        """Interpret a flat byte buffer as our dtype, honouring file byte
        order. Used by the byte-stream codec paths (none / deflate /
        zstd / lzw / packbits).

        Bilevel (bps=1) files are returned as raw uint8 packed bytes;
        the caller is responsible for ``np.unpackbits`` to bool —
        casting one bool per byte at this stage would lose 7/8 of the
        image."""
        if self.bits_per_sample == 1:
            return np.frombuffer(raw_bytes, dtype=np.uint8)
        if self.predictor == 3:
            # Predicted bytes are not floats yet. Preserve their exact bits;
            # numeric endian conversion could alter encoded NaN payloads.
            return np.frombuffer(raw_bytes, dtype=self.dtype)
        if (self.predictor == 2 and self.dtype.kind in "fc"
                and self.dtype.itemsize in _UNDO_HORIZONTAL):
            # Predictor 2 differences the storage word as an unsigned
            # integer, so these are not floats yet either. Swap them as
            # unsigned integers, which keeps every bit, and undo the
            # predictor on that view (see _undo_predictor). A complex64
            # sample is one 64-bit word here, as in libtiff (swabHorAcc64);
            # without a predictor each component is swapped on its own.
            word = np.dtype(f"u{self.dtype.itemsize}")
            file_word = word.newbyteorder(self._stream._byte_order)
            arr = np.frombuffer(raw_bytes, dtype=file_word)
            if _byteorder_differs(file_word, word):
                arr = arr.astype(word, copy=True)
            return arr.view(self.dtype)
        file_dtype = self.dtype.newbyteorder(self._stream._byte_order)
        arr = np.frombuffer(raw_bytes, dtype=file_dtype)
        # Only swap when the orders genuinely differ. numpy spells
        # native as "=" and explicit little as "<", so comparing the
        # characters made a little-endian file on a little-endian
        # machine -- overwhelmingly the common case -- look like a
        # mismatch and pay a full byte-swapping copy that changed
        # nothing. It was half the time of an uncompressed read, once
        # per tile, and every byte-stream codec goes through here.
        if _byteorder_differs(file_dtype, self.dtype):
            arr = arr.astype(self.dtype, copy=True)
        return arr

    def _decode_segment(self, raw) -> np.ndarray:
        """Decode one tile/strip's raw bytes into a flat or shaped
        ndarray. Image-format codecs (LERC, JXL, JPEG2K, WebP, JPEG)
        return a shaped ndarray; byte-stream codecs return a flat one.
        Caller's `asarray()` knows the difference and handles cropping.
        """
        cmp = self.compression
        if cmp == CMP_NONE:
            return self._bytes_to_array(raw)

        # Byte-stream codecs: decode → bytes → frombuffer → flat array.
        #
        # `raw` is passed through rather than bytes()-ed. It is already
        # bytes from the seek+read path, and a contiguous memoryview
        # from the mapped one -- and the Cython decoders bind both to
        # `const uint8_t[::1]`. Copying it first would undo the point
        # of mapping the file: measured, the conversion made mmap 0.78x
        # of seek+read on zstd, because it paid the page faults AND the
        # copy.
        if cmp in (CMP_DEFLATE, CMP_ADOBE_DEFLATE, CMP_ZSTD):
            decode = _get_decoder("opencodecs.codecs._zstd" if cmp == CMP_ZSTD
                                  else "opencodecs.codecs._deflate")
            if self.predictor == 2:
                # Decode into a writable array: the predictor is undone in
                # place, and immutable bytes made it copy every tile first,
                # one more allocation and one more GIL handoff per tile.
                decoded = decode(raw, out=np.empty(
                    self._expected_uncompressed_bytes(), np.uint8))
            else:
                decoded = decode(raw)
            return self._bytes_to_array(decoded)
        if cmp == CMP_PACKBITS:
            decoded = _tiff_packbits_decode(
                raw,
                self._expected_uncompressed_bytes(),
            )
            return self._bytes_to_array(decoded)
        if cmp == CMP_LZW:
            decoded = _tiff_lzw_decode(
                raw,
                self._expected_uncompressed_bytes(),
            )
            return self._bytes_to_array(decoded)

        # Image-format codecs: decode → already-shaped ndarray. Same
        # passthrough as the byte-stream paths above, for the same
        # reason: bytes() is free when `raw` already is bytes and a
        # whole extra copy when it is a window into the mapping.
        #
        # It buys far less here than it does above, and the reason is
        # worth knowing before assuming this always pays: the copy
        # costs in proportion to bytes moved over decode time, and
        # these decoders are slow per byte. Measured on 4096x4096 RGB
        # tiles, removing the copy gave zstd 1.22x but jxl, webp and
        # lerc between 0.97x and 1.03x -- noise. Kept because it is
        # never worse and one less copy is one less thing to hold.
        if cmp == CMP_LERC or cmp == CMP_LERC_LEGACY:
            decoded = _get_decoder("opencodecs.codecs._lerc")(raw)
            # A LERC blob holds each sample word in the file's byte order:
            # this package's writer swaps a big-endian file's samples
            # before encoding them, and tifffile swaps them back after
            # decoding. Taking those words as native values returned
            # wrong values for big-endian files.
            file_dtype = decoded.dtype.newbyteorder(self._stream._byte_order)
            if decoded.dtype.itemsize > 1 and _byteorder_differs(file_dtype, decoded.dtype):
                decoded = decoded.view(file_dtype).astype(decoded.dtype)
            return decoded
        if cmp == CMP_JXL:
            workers = native_workers(None)
            options = {} if workers is None else {"numthreads": workers}
            return _get_decoder("opencodecs.codecs._jxl")(raw, **options)
        if cmp == CMP_JPEG2000:
            workers = native_workers(None)
            options = {} if workers is None else {"numthreads": workers}
            return _get_decoder("opencodecs.codecs._jpeg2k")(raw, **options)
        if cmp == CMP_WEBP:
            return _get_decoder("opencodecs.codecs._webp")(raw)
        if cmp == CMP_JPEG:
            return self._decode_jpeg_segment(raw)
        if cmp in (CMP_EER_V0, CMP_EER_V1, CMP_EER_V2):
            return self._decode_eer_segment(raw)

        raise NotImplementedError(
            f"TIFF compression {cmp} ({_COMPRESSION_NAMES.get(cmp, '?')}) "
            f"not implemented in opencodecs's native reader. "
            f"Use tifffile via the existing tiff_reader.py wrapper."
        )

    @damaged("TIFF", also=(TypeError,))
    def _decode_eer_segment(self, raw) -> np.ndarray:
        """Decode one EER (Electron Event Representation) frame.

        Bit-field widths come from the IFD's private tags 65007/8/9
        when present, falling back to per-variant defaults documented
        in the EER spec v3 (M. Leichsenring, 2023):

          - compression 65000: skipbits=8, horzbits=2, vertbits=2
          - compression 65001: skipbits=7, horzbits=2, vertbits=2
          - compression 65002: read from tags (variant per acquisition)

        Output is the codec's ``(H, W)`` bool array, True where a pixel
        saw an event (decoded without super-resolution, so at most one
        per pixel), as imagecodecs.eer_decode returns it. The page's
        decode path stores it in the page's own dtype: bool for
        BitsPerSample=1, 0/1 values for a wider sample type.
        """
        from .codecs._eer import decode as _eer_decode
        cmp = self.compression
        if cmp == CMP_EER_V2:
            skipbits = int(_tag(self.tags, TAG_EER_SKIPBITS, 7))
            horzbits = int(_tag(self.tags, TAG_EER_HORZBITS, 2))
            vertbits = int(_tag(self.tags, TAG_EER_VERTBITS, 2))
        elif cmp == CMP_EER_V1:
            skipbits, horzbits, vertbits = 7, 2, 2
        else:  # CMP_EER_V0
            skipbits, horzbits, vertbits = 8, 2, 2
        return _eer_decode(
            bytes(raw),
            (self.height, self.width),
            skipbits, horzbits, vertbits,
            superres=0,
        )

    def _decode_jpeg_segment(self, raw) -> np.ndarray:
        """Decode a JPEG-in-TIFF tile, splicing in JPEGTables if present.

        TIFF 6 Section "JPEG compression": the JPEGTables (tag 347)
        carries a complete tables-only JPEG stream (SOI…DQT/DHT…EOI),
        and each tile carries scan data with its own SOI but no tables.
        Stitch them: take JPEGTables[:-2] (drop EOI) + tile_bytes[2:]
        (drop SOI) so libjpeg sees one self-contained stream.
        """
        tile_bytes = bytes(raw)
        if self.jpeg_tables is not None and len(self.jpeg_tables) >= 4 \
                and len(tile_bytes) >= 2 and tile_bytes[:2] == b"\xff\xd8":
            stitched = self.jpeg_tables[:-2] + tile_bytes[2:]
            return _get_decoder("opencodecs.codecs._jpeg")(stitched)
        return _get_decoder("opencodecs.codecs._jpeg")(tile_bytes)

    def _fused_segment_codec(self):
        """(codec, decoder) for _tiff.decode_segments_into, or None.

        None sends the page down the general per-segment path: layouts the
        fused call does not handle (separate planes, bilevel, a byte order
        that needs swapping, image codecs) and any compression whose
        decoder is not built here.
        """
        cmp = self.compression
        if self.planar_config == 2 and self.samples_per_pixel > 1:
            return None
        if self.bits_per_sample != 8 * self.dtype.itemsize:
            return None
        kind, size = self.dtype.kind, self.dtype.itemsize
        if self.predictor == 1 or self.predictor == 2:
            if self.predictor == 2 and (kind not in "uifc" or size not in (1, 2, 4, 8)):
                return None
            if _byteorder_differs(self.dtype.newbyteorder(self._stream._byte_order),
                                  self.dtype):
                return None
        elif self.predictor == 3:
            if kind != "f" or size not in (2, 4, 8):
                return None
        else:
            return None
        from .codecs import _tiff
        if cmp == CMP_NONE:
            return _tiff.SEGMENT_NONE, None
        if cmp == CMP_LZW:
            return _tiff.SEGMENT_LZW, None
        if cmp == CMP_PACKBITS:
            return _tiff.SEGMENT_PACKBITS, None
        if cmp in (CMP_DEFLATE, CMP_ADOBE_DEFLATE, CMP_ZSTD):
            name = "_zstd" if cmp == CMP_ZSTD else "_deflate"
            try:
                module = importlib.import_module(f"opencodecs.codecs.{name}")
                return _tiff.SEGMENT_EXTERNAL, module.decoder_capsule()
            except (ImportError, AttributeError):
                return None
        return None

    def _input_bytes(self) -> int | None:
        """Total stored (compressed) bytes of this page's segments, if known."""
        counts = getattr(self, "byte_counts", None)
        try:
            return int(sum(counts)) if counts is not None else None
        except TypeError:  # pragma: no cover - malformed tag
            return None

    def _decode_fused(self, out, fused, numthreads, fetch, slow_segment) -> None:
        """Decode every segment of a chunky page through decode_segments_into.

        Segments go to the workers in contiguous chunks, each one native
        call that decodes, un-predicts and places its segments under a
        single GIL release. Anything the native call rejects is redone on
        the general path by ``slow_segment``, which raises the precise
        error for a malformed segment.
        """
        from .codecs._tiff import decode_segments_into
        codec, decoder = fused
        n = self.tiles_y * self.tiles_x
        geometry = np.empty((n, 5), dtype=np.intp)
        for ty in range(self.tiles_y):
            for tx in range(self.tiles_x):
                h, w = self._segment_shape(tx, ty)[:2]
                geometry[ty * self.tiles_x + tx] = (
                    self.tile_height if self.is_tiled else h,
                    h, w, ty * self.tile_height, tx * self.tile_width)
        out2d = out.view(np.uint8).reshape(self.height, -1)
        workers = _resolve_tiff_workers(
            numthreads, n, has_decode_work=self.compression != CMP_NONE,
            output_bytes=out.nbytes, input_bytes=self._input_bytes())
        # A few chunks per worker keeps the load even when segments differ
        # in cost; 64 segments at most keeps a serial read's buffered input
        # bounded when the source returns bytes rather than a mapped view.
        step = max(1, min(64, -(-n // (4 * workers))))
        chunks = [range(i, min(i + step, n)) for i in range(0, n, step)]

        def _chunk(indices):
            raws = [fetch(i) for i in indices]
            failed = decode_segments_into(
                raws, out2d, geometry[indices.start:indices.stop], codec=codec,
                decoder=decoder, segment_cols=self.tile_width,
                samples=self.samples_per_pixel, itemsize=self.dtype.itemsize,
                predictor=self.predictor)
            for k in failed:
                i = indices.start + k
                slow_segment(i // self.tiles_x, i % self.tiles_x)

        run_batched(_chunk, chunks, workers, name="tiff")

    def _undo_predictor(self, arr: np.ndarray) -> np.ndarray:
        """Apply the inverse of TAG_PREDICTOR (tag 317) in-place when
        possible. Predictor 1 = identity (no-op)."""
        if self.predictor == 1:
            return arr
        if self.predictor == 2:
            # Horizontal differencing reverse. Cython kernels work in-
            # place on contiguous (rows, cols, samples) views, so the
            # buffer must be C-contig AND writable. frombuffer() returns
            # read-only views by default; copy when needed.
            view = arr if arr.ndim == 3 else arr.reshape(arr.shape[0], arr.shape[1], 1)
            if not view.flags["C_CONTIGUOUS"] or not view.flags["WRITEABLE"]:
                view = np.ascontiguousarray(view)
                # ascontiguousarray of a writable already-contig array is
                # a no-op (same view), but on a frombuffer view it
                # copies — and the copy is writable. Make sure.
                if not view.flags["WRITEABLE"]:
                    view = view.copy()
                arr = view.reshape(arr.shape) if view is not arr else arr
            # As in libtiff (horAcc8/16/32/64), the running sum is taken
            # on the unsigned storage word with wraparound whatever the
            # SampleFormat: signed, floating-point and complex samples use
            # the unsigned kernel of their width. Floats are never summed
            # as floats; Predictor 3 is the floating-point predictor.
            undo = _UNDO_HORIZONTAL.get(view.dtype.itemsize)
            if view.dtype.kind in "uifc" and view.dtype.isnative and undo is not None:
                undo(view.view(f"u{view.dtype.itemsize}"))
            else:
                raise NotImplementedError(
                    f"TIFF predictor 2 (horizontal) for dtype "
                    f"{view.dtype} not supported"
                )
            return view if arr.ndim == 3 else view.reshape(arr.shape)
        if self.predictor == 3:
            if arr.dtype.kind != "f":
                raise ValueError("TIFF floating-point predictor requires float samples")
            # The kernel needs a writable byte view with the actual byte
            # width of each pixel. Encoded bytes are not float values yet.
            pixels = np.array(arr, copy=True, order="C")
            samples = arr.shape[2] if arr.ndim == 3 else 1
            view = pixels.view(np.uint8).reshape(
                arr.shape[0], arr.shape[1], samples * arr.dtype.itemsize)
            _tiff_undo_floating_point(view, arr.dtype.itemsize)
            return pixels
        raise NotImplementedError(
            f"TIFF predictor {self.predictor} not supported"
        )

    def _segment_shape(self, tx: int, ty: int) -> tuple:
        """Pixel dimensions of segment (tx, ty) — last row/col may be cropped.

        Under PlanarConfiguration=2 each segment carries one channel, so
        the result is (h, w) regardless of samples_per_pixel."""
        h = min(self.tile_height, self.height - ty * self.tile_height)
        w = min(self.tile_width,  self.width  - tx * self.tile_width)
        if self.samples_per_pixel == 1 or self.planar_config == 2:
            return (h, w)
        return (h, w, self.samples_per_pixel)

    def _padded_shape(self) -> tuple:
        """Stored (padded) shape of one tile — tile_h × tile_w × samples.

        Under PlanarConfiguration=2 each tile carries one channel."""
        if self.samples_per_pixel == 1 or self.planar_config == 2:
            return (self.tile_height, self.tile_width)
        return (self.tile_height, self.tile_width, self.samples_per_pixel)

    def _stored_as_pixels(self) -> bool:
        """Whether the page's strips, end to end, are its pixels in memory
        order: uncompressed, stripped, native byte order, no predictor, and
        not bilevel or planar=2 (packed bits, single-plane strips)."""
        return (not self.is_tiled
                and self.compression == CMP_NONE
                and self.predictor == 1
                and self.bits_per_sample != 1
                and self.planar_config != 2
                and (self.dtype.itemsize == 1 or
                     (self._stream._byte_order in ("<", "=")
                      and self.dtype.byteorder in ("<", "=", "|"))))

    def _read_strips_into(self, out: np.ndarray, numthreads: int | None = None) -> None:
        """Copy all uncompressed strips directly into ``out``'s buffer.

        Strips in a TIFF are stored row-major: strip 0 is rows 0..rps-1,
        strip 1 is rows rps..2*rps-1, etc. Total bytes ≡ out.nbytes
        (no padding). So we can run a single memcpy per strip into the
        flat byte view of ``out``, skipping the per-strip
        frombuffer + reshape + assignment overhead.

        Caller must already have validated:
          * compression == NONE
          * is_tiled == False
          * byte order matches host (otherwise need byteswap)
        """
        view = out.view(np.uint8).reshape(-1)
        total = sum(self.byte_counts)
        if total < view.nbytes:
            # The rest of ``out`` would stay as the allocator left it.
            raise ValueError(
                f"TIFF: damaged file: strips hold {total} bytes and the "
                f"image takes {view.nbytes}")
        # A local file with its strips end to end (what nearly every writer
        # produces) is read straight into the output; core.io.read_file_into
        # chooses how (parallel positioned reads, or a copy from this
        # stream's mapping for a lone serial read) and records why.
        # The reads go through the stream's own descriptor, never the name
        # again: a file replaced at that path since open (an atomic save)
        # would otherwise be read at offsets parsed from the old one.
        path = self._stream._src
        held = getattr(self._stream, "_fd", None)
        if (isinstance(path, (str, os.PathLike)) and isinstance(held, io.IOBase)
                and len(self.offsets) > 0):
            offsets = np.asarray(self.offsets, dtype=np.int64)
            counts = np.asarray(self.byte_counts, dtype=np.int64)
            total = int(counts.sum())
            if (total <= view.nbytes
                    and np.array_equal(offsets[1:], offsets[:-1] + counts[:-1])):
                from .core.io import read_file_into
                read_file_into(path, int(offsets[0]), view[:total],
                               numthreads=numthreads, mapping=self._stream._mmap,
                               fd=held.fileno())
                return
        # In-memory bytes/memoryview source (or a mapping). The whole TIFF
        # buffer is reachable via the read_at callable's `_buf`
        # attribute; pass it to a Cython memcpy loop and run all strip
        # copies without re-entering Python per strip.
        src_buf = getattr(self._stream._read, "_buf", None)
        if src_buf is not None:
            try:
                _tiff_copy_strips(src_buf, view, self.offsets, self.byte_counts)
                return
            except Exception:
                # Fall back to the generic path below on any unexpected
                # buffer-protocol mismatch (e.g. caller wrapped a read-
                # only memoryview).
                pass

        # Fallback: file-handle / HTTP-range / other read_at sources.
        # If the source supports read_many (HTTPDataSource / FileDataSource),
        # batch the strip fetches into one parallel + coalesced call.
        # Otherwise serial loop matches the old code exactly.
        read_many = getattr(self._stream._read, "read_many", None)
        if read_many is not None and len(self.offsets) > 1:
            ranges = [
                (int(self.offsets[i]), int(self.byte_counts[i]))
                for i in range(len(self.offsets))
            ]
            blobs = read_many(ranges)
            write_off = 0
            for raw, nbytes in zip(blobs, (r[1] for r in ranges)):
                view[write_off:write_off + nbytes] = np.frombuffer(raw, dtype=np.uint8)
                write_off += nbytes
            return

        write_off = 0
        for idx in range(len(self.offsets)):
            offset = int(self.offsets[idx])
            nbytes = int(self.byte_counts[idx])
            raw = self._stream._read(offset, nbytes)
            view[write_off:write_off + nbytes] = np.frombuffer(raw, dtype=np.uint8)
            write_off += nbytes

    def _decode_segment_pixels(self, raw, tx: int, ty: int) -> np.ndarray:
        """Decode, unpack, undo prediction, and crop one stored segment.

        Shared by full-page and region reads so layout handling cannot drift.
        """
        is_byte_stream = self.compression in (
            CMP_NONE, CMP_DEFLATE, CMP_ADOBE_DEFLATE,
            CMP_ZSTD, CMP_PACKBITS, CMP_LZW,
        )
        no_predictor = self.predictor == 1
        decoded = self._decode_segment(raw)
        exp_shape = self._segment_shape(tx, ty)

        if is_byte_stream:
            # decoded is flat; reshape to padded-or-strip shape.
            if self.bits_per_sample == 1:
                # Bilevel: decoded bytes are row-packed at 8
                # px / byte with row-end byte alignment.
                # Unpack to bool, then crop to exp_shape.
                seg_h = (exp_shape[0] if not self.is_tiled
                         else self.tile_height)
                seg_w = (exp_shape[1] if not self.is_tiled
                         else self.tile_width)
                row_bytes = (seg_w + 7) // 8
                packed = (
                    np.asarray(decoded).view(np.uint8)
                    .reshape(seg_h, row_bytes)
                )
                bits = np.unpackbits(packed, axis=1,
                                      bitorder="big")
                tile = bits[:, :seg_w].astype(np.bool_)
                if self.is_tiled:
                    tile = tile[:exp_shape[0], :exp_shape[1]]
                # tifffile leaves the bool array in raw bit
                # order (no WhiteIsZero inversion) and lets
                # the caller interpret photometric.
                # Match that for interop.
            elif self.is_tiled:
                tile = decoded.reshape(self._padded_shape())
                if not no_predictor:
                    tile = self._undo_predictor(tile)
                tile = tile[:exp_shape[0], :exp_shape[1]]
            else:
                if decoded.size != int(np.prod(exp_shape)):
                    raise ValueError(
                        f"TIFF: decoded strip ({decoded.size} elements)"
                        f" does not match expected "
                        f"({int(np.prod(exp_shape))}) for shape {exp_shape}"
                    )
                tile = decoded.reshape(exp_shape)
                if not no_predictor:
                    tile = self._undo_predictor(tile)
        else:
            # Image-format codec: already-shaped ndarray.
            # TIFF predictors don't apply (these codecs do their
            # own prediction internally).
            tile = decoded
            if tile.shape[:2] != exp_shape[:2]:
                # Tiled images: codec returned padded tile; crop.
                tile = tile[:exp_shape[0], :exp_shape[1]]
        return tile

    def asarray(self, *, numthreads: int | None = None,
                out: np.ndarray | None = None) -> np.ndarray:
        """Fully decode this page into a 2D / 3D ndarray.

        Parameters
        ----------
        numthreads : int, optional
            Threads to decode segments with. TIFF tiles and strips are
            independent, so this is real parallelism over one image
            rather than over a stack. ``None`` picks a worker count
            from the CPU count and the number of segments; ``1``
            forces the serial path. Only the general path threads:
            a single-segment image and the uncompressed memcpy path
            have nothing to divide.
        out : ndarray, optional
            A C-contiguous array of this page's shape and dtype to decode
            into, and return. A multi-page ``read`` passes one slice of its
            stack, so the page lands in place instead of being stacked by
            a second copy.
        """
        if out is not None and (tuple(out.shape) != tuple(self.shape)
                                or out.dtype != self.dtype
                                or not out.flags.c_contiguous):
            raise ValueError(
                f"out must be a C-contiguous {self.dtype} array of shape "
                f"{tuple(self.shape)}, got {out.dtype} {tuple(out.shape)}")
        self._check_claims()
        is_byte_stream = self.compression in (
            CMP_NONE, CMP_DEFLATE, CMP_ADOBE_DEFLATE,
            CMP_ZSTD, CMP_PACKBITS, CMP_LZW,
        )
        # Image-format codecs (LERC, JXL, JPEG, JPEG2K, WebP) return
        # already-shaped ndarrays from their own decoders.
        no_predictor = self.predictor == 1

        # Fast path: single segment covers the whole image AND no
        # post-decode steps are needed. Skips np.empty + assignment.
        # Bilevel (1-bit) and planar=2 layouts always need the general
        # path because they require unpacking / plane re-assembly.
        if (len(self.offsets) == 1
                and self.tile_height >= self.height
                and (not self.is_tiled or self.tile_width >= self.width)
                and is_byte_stream
                and no_predictor
                and self.bits_per_sample != 1
                and self.planar_config != 2):
            offset = int(self.offsets[0])
            nbytes = int(self.byte_counts[0])
            raw = self._stream._read(offset, nbytes)
            decoded = self._decode_segment(raw)
            if self.is_tiled:
                full_shape = self._padded_shape()
                arr = decoded.reshape(full_shape)[:self.height, :self.width]
            else:
                arr = decoded.reshape(self.shape)
            # ascontiguousarray returns the SAME array when it is
            # already contiguous, and for an uncompressed page that
            # array is a view straight into the file mapping. Handing
            # it back would give the caller pixels that stop existing
            # when the reader is closed -- a use-after-free that shows
            # up as garbage or a crash, long after the call that
            # caused it. Copy when the buffer is not ours to keep.
            if out is not None:
                np.copyto(out, arr.reshape(out.shape))
                return out
            if self._stream._mmap is not None:
                return np.array(arr, dtype=arr.dtype, order="C", copy=True)
            return np.ascontiguousarray(arr)

        if out is None:
            out = np.empty(self.shape, dtype=self.dtype)

        # Fast path: uncompressed multi-strip with native byte order
        # and identity predictor — strips are row-contiguous, so we
        # can memcpy straight into out's byte buffer. Bilevel
        # (bps=1) and planar=2 layouts can't use this path: strips
        # are packed bits / single-plane, not byte-image-rows.
        if self._stored_as_pixels():
            self._read_strips_into(out, numthreads)
            return out

        # General path: per-tile/strip decode + (optional) predictor +
        # place in out. Handles all compressions and predictors.
        # Under PlanarConfiguration=2 (separate planes), segments are
        # laid out plane-major: all of plane 0's strips/tiles first,
        # then plane 1, etc. n_planes is the outer-loop count; for
        # planar=1 (chunky) it's just 1.
        n_planes = self.samples_per_pixel if self.planar_config == 2 else 1
        # Each plane's run starts after the previous plane's full grid
        # (TIFF 6.0 section 8), whatever the offset count says; a short
        # count then fails the range check below instead of shifting
        # every later plane onto the wrong segments.
        segments_per_plane = self.tiles_x * self.tiles_y

        # Batched fetch path: when the data source advertises read_many
        # (HTTPDataSource / FileDataSource), pull every segment's bytes
        # in one parallel + coalesced call so we pay 1 round-trip per
        # cluster instead of one per tile. Skip on single-segment images
        # — overhead dominates the benefit.
        prefetched: list[bytes] | None = None
        read_lock = None
        read_many = getattr(self._stream._read, "read_many", None)
        if read_many is not None and len(self.offsets) > 1:
            ranges = [
                (int(self.offsets[i]), int(self.byte_counts[i]))
                for i in range(len(self.offsets))
            ]
            prefetched = read_many(ranges)

        # One segment's work: fetch bytes, decode, unpack or
        # un-predict, and place the result into its own disjoint
        # rectangle of `out`. A closure so the serial and threaded
        # paths run the SAME code -- a parallel path that duplicated
        # this logic would drift from it, and the two would disagree
        # on exactly the awkward inputs (bilevel, planar=2) that
        # nobody re-tests.
        def _do_segment(plane, plane_view, ty, tx):
            seg_idx = ty * self.tiles_x + tx
            idx = plane * segments_per_plane + seg_idx
            if idx >= len(self.offsets):
                raise ValueError(
                    f"TIFF: tile index {idx} out of range "
                    f"(have {len(self.offsets)} offsets)"
                )
            if prefetched is not None:
                raw = prefetched[idx]
            else:
                offset = int(self.offsets[idx])
                nbytes = int(self.byte_counts[idx])
                if read_lock is None:
                    raw = self._stream._read(offset, nbytes)
                else:
                    with read_lock:
                        raw = self._stream._read(offset, nbytes)
            tile = self._decode_segment_pixels(raw, tx, ty)
            exp_shape = self._segment_shape(tx, ty)

            y0 = ty * self.tile_height
            x0 = tx * self.tile_width
            plane_view[y0:y0 + exp_shape[0], x0:x0 + exp_shape[1]] = tile

        # Reads serialize, decodes do not. The path- and file-like
        # readers are one shared handle doing seek()+read(), which two
        # threads cannot interleave without returning each other's
        # bytes; the decode is the expensive half and the Cython
        # codecs release the GIL for it. When read_many has already
        # prefetched, there is no read left to serialize.
        tasks = []
        for plane in range(n_planes):
            # In planar=2 mode we write each plane into out[..., plane];
            # in chunky mode the loop runs once and writes the full 3D view.
            plane_view = out[..., plane] if n_planes > 1 else out
            for ty in range(self.tiles_y):
                for tx in range(self.tiles_x):
                    tasks.append((plane, plane_view, ty, tx))

        fused = self._fused_segment_codec() if n_planes == 1 else None
        if fused is not None:
            # One lock for every read of a shared seek+read handle, the
            # fallback path included; a mapping needs none.
            fetch_lock = threading.Lock()
            read_lock = fetch_lock

            def _fetch(idx):
                if prefetched is not None:
                    return prefetched[idx]
                offset = int(self.offsets[idx])
                nbytes = int(self.byte_counts[idx])
                if self._stream._mmap is not None:
                    return self._stream._read(offset, nbytes)
                with fetch_lock:
                    return self._stream._read(offset, nbytes)

            self._decode_fused(
                out, fused, numthreads, _fetch,
                lambda ty, tx: _do_segment(0, out, ty, tx))
            return out

        workers = _resolve_tiff_workers(
            numthreads, len(tasks),
            has_decode_work=self.compression != CMP_NONE,
            output_bytes=out.nbytes, input_bytes=self._input_bytes())
        if workers > 1 and prefetched is None:
            read_lock = threading.Lock()
        run_batched(lambda t: _do_segment(*t), tasks, workers, name="tiff")
        return out


# The most output one byte of a segment can stand for (core.limits). The
# image codecs are not listed: each checks its own.
_EXPANSION = {
    CMP_NONE: RATIO_STORED,
    CMP_PACKBITS: RATIO_PACKBITS,
    CMP_LZW: RATIO_LZW,
    CMP_DEFLATE: RATIO_DEFLATE * 8,
    CMP_ADOBE_DEFLATE: RATIO_DEFLATE * 8,
    CMP_ZSTD: RATIO_ZSTD * 8,
    CMP_EER_V0: RATIO_EER,
    CMP_EER_V1: RATIO_EER,
    CMP_EER_V2: RATIO_EER,
}


_COMPRESSION_NAMES = {
    CMP_NONE: "none",
    CMP_DEFLATE: "deflate",
    CMP_JPEG: "jpeg",
    CMP_LZW: "lzw",
    CMP_PACKBITS: "packbits",
    CMP_ZSTD: "zstd",
    CMP_WEBP: "webp",
    CMP_JXL: "jxl",
    CMP_JPEG2000: "jpeg2000",
    CMP_LERC: "lerc",
    CMP_EER_V0: "eer-v0",
    CMP_EER_V1: "eer-v1",
    CMP_EER_V2: "eer-v2",
}


# ---------------------------------------------------------------------------
# TiffStream — Reader subclass exposing iter_frames / [idx] random access
# ---------------------------------------------------------------------------


class TiffStream(Reader):
    """Reader for one TIFF file. Supports multi-page (one IFD per page).

    Construct via ``TiffCodec().open(src)`` or directly with a
    ``read_at(offset, n_bytes) -> bytes`` callable for advanced data
    sources (HTTP-range, S3, mmap)."""

    is_chunked = True

    def __init__(self, src: Any, *,
                 read_at: Callable[[int, int], bytes] | None = None,
                 numthreads: int | None = None):
        self._numthreads = numthreads
        self._mmap = None
        self._mmap_view = None
        self._src = src
        self._owns_fd = False

        # If ``src`` is itself a read_at callable (e.g. HTTPDataSource,
        # FileDataSource, or any user-provided wrapper that takes
        # (offset, n) → bytes), promote it to the read_at slot so the
        # caller doesn't have to spell `read_at=` explicitly.
        if read_at is None and callable(src) and not isinstance(
                src, (str, os.PathLike, bytes, bytearray, memoryview)):
            read_at = src
            self._src = None

        if read_at is not None:
            self._read = read_at
        else:
            self._read = self._open_read_at(src)

        # Lazy: walk ONLY the IFD-chain offsets at open time. Each
        # IFD's tags are resolved on first access via TiffStream.page().
        # This is what makes opening a 1000-page OME-TIFF fast.
        bo, is_bigtiff, ifd_offsets = _tiff_parse_ifd_chain(self._read)
        self._byte_order = bo
        self._is_bigtiff = is_bigtiff
        self._ifd_offsets = list(ifd_offsets)
        self._page_cache: dict[int, TiffPage] = {}
        self.n_frames = len(self._ifd_offsets)

        if not self._ifd_offsets:
            raise ValueError("TIFF: no IFDs found")

        # Populate the single-frame Reader contract from page 0.
        first = self.page(0)
        self.shape = first.shape
        self.dtype = first.dtype

    # ----- I/O ----

    def _open_read_at(self, src: Any) -> Callable[[int, int], bytes]:
        if isinstance(src, str) and src.startswith(("http://", "https://")):
            # TIFF has read tiles by range request for a long time --
            # that is what _tiff_http is for -- but only when a caller
            # constructed the data source themselves. Handing the same
            # URL to open() or decode() fell into the branch below and
            # tried to open it as a filename. One line, and the
            # range-reading path was already there.
            from .core.io import coerce_data_source
            ds, owns, _ = coerce_data_source(src)
            if owns:
                self._owns_fd = True
                self._fd = ds
            return ds.read_at
        if isinstance(src, (str, os.PathLike)):
            f = open(src, "rb")
            self._owns_fd = True
            self._fd = f

            # Map the file rather than read()ing each segment into a
            # fresh bytes object. A seek+read copies every segment
            # before anything is done with it, and for an uncompressed
            # image that copy is the larger half of the work: on a
            # 75 MB tiled TIFF, reading the tiles cost 8.7 ms against
            # 6.1 ms to place them. A mapping makes the read a view and
            # leaves one copy instead of two.
            #
            # It also hands parse_ifd_chain its buffer fast path, which
            # until now only local bytes sources got.
            try:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except (ValueError, OSError):
                # Empty file, or a filesystem that will not map. The
                # seek+read path is always correct, just slower.
                mm = None
            if mm is not None:
                self._mmap = mm
                mv = memoryview(mm)
                self._mmap_view = mv

                def _read(offset: int, n: int):
                    start = int(offset)
                    return mv[start:start + int(n)]

                _read._buf = mv  # type: ignore[attr-defined]
                return _read

            def _read(offset: int, n: int) -> bytes:
                f.seek(int(offset))
                return f.read(int(n))

            return _read

        if isinstance(src, (bytes, bytearray, memoryview)):
            # Wrap in a memoryview so slicing is zero-copy. Downstream
            # consumers (struct.unpack, np.frombuffer) all accept
            # memoryview, and the eventual decode-into-out copy is a
            # single memcpy instead of two.
            mv = memoryview(src) if not isinstance(src, memoryview) \
                else src
            # uint8 contiguous flatten so the Cython fast-path can take
            # a `const uint8_t[::1]` view without a typecode mismatch.
            if mv.format != "B":
                mv = mv.cast("B")

            def _read(offset: int, n: int):
                end = int(offset) + int(n)
                return mv[int(offset):end]

            # Stash the buffer; parse_ifd_chain looks here for its
            # zero-Python-overhead path.
            _read._buf = mv  # type: ignore[attr-defined]
            return _read

        # Everything else -- file-likes, http(s) URLs, read_at
        # callables, DataSources -- goes to the shared coercion. Only
        # the two branches above are TIFF's own, and only because they
        # hand back memoryviews instead of bytes: that is what lets a
        # segment decode without being copied first, and it is worth
        # 1.5x on zstd tiles. Reimplementing the rest here is how this
        # reader ended up with its own idea of which sources exist.
        from .core.io import coerce_data_source
        ds, owns, _size = coerce_data_source(src)
        if owns:
            self._owns_fd = True
            self._fd = ds
        return ds.read_at

    def close(self) -> None:
        # Order matters: every memoryview into the mapping has to be
        # released before the mmap, and the mmap before the file.
        # mmap.close() raises BufferError while an exported buffer is
        # alive, which would turn a tidy close into a crash on exit.
        mv = getattr(self, "_mmap_view", None)
        if mv is not None:
            try:
                mv.release()
            except Exception:                          # noqa: BLE001
                pass
            self._mmap_view = None
        mm = getattr(self, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except (BufferError, ValueError):
                # Something still holds a view. Leaving the mapping
                # open leaks an fd until GC; closing it under a live
                # view would segfault. The leak is the better failure.
                pass
            self._mmap = None
        if self._owns_fd:
            try:
                # Either a file object (the mapped path opens one) or a
                # DataSource from the shared coercion; both close().
                self._fd.close()
            finally:
                self._owns_fd = False

    # ----- Reader contract -----

    def page(self, index: int) -> TiffPage:
        if index < 0:
            index += self.n_frames
        if not (0 <= index < self.n_frames):
            raise IndexError(index)
        page = self._page_cache.get(index)
        if page is None:
            tags, _next = _tiff_parse_ifd(
                self._read, self._byte_order, self._is_bigtiff,
                self._ifd_offsets[index],
            )
            page = TiffPage(self, index, tags)
            self._page_cache[index] = page
        return page

    def iter_frames(self) -> Iterator[np.ndarray]:
        for i in range(self.n_frames):
            yield self.page(i).asarray(numthreads=self._numthreads)

    def __getitem__(self, idx) -> np.ndarray:
        return self.page(int(idx)).asarray(numthreads=self._numthreads)

    def read(self) -> np.ndarray:
        nt = self._numthreads
        if self.n_frames == 1:
            return self.page(0).asarray(numthreads=nt)
        pages = [self.page(i) for i in range(self.n_frames)]
        first = pages[0]
        if any(tuple(p.shape) != tuple(first.shape) or p.dtype != first.dtype
               for p in pages):
            return np.stack([p.asarray(numthreads=nt) for p in pages], axis=0)
        check_decoded_shape((len(pages), *first.shape), first.dtype.itemsize,
                            "TIFF")
        out = np.empty((len(pages),) + tuple(first.shape), dtype=first.dtype)
        if self._read_stored_stack_into(pages, out, nt):
            return out
        # Frames are decoded one after another, each into its slice of
        # the stack, and each one threads across its own segments.
        # Nesting a per-frame pool inside that would oversubscribe the
        # machine without decoding anything sooner;
        # opencodecs.parallel.read_files is the tool for spreading whole
        # files across cores. Decoding into the slice replaces the
        # np.stack of separately decoded frames, a second copy of the
        # whole stack.
        for i, page in enumerate(pages):
            page.asarray(numthreads=nt, out=out[i])
        return out

    def _read_stored_stack_into(self, pages, out, numthreads) -> bool:
        """Read a stack stored as plain pixels, end to end, in one call.

        Every page uncompressed in memory order (``_stored_as_pixels``)
        and every strip of every page directly after the previous one in
        the file: what writers produce for a contiguous series. The stack
        is then one span of the file, read straight into ``out`` by
        positioned reads in parallel parts (``core.io.read_file_into``),
        rather than page by page, each page one serial copy. A 23-page
        2000 x 2000 uint16 stack read in 59.6 ms page by page, where
        tifffile, which reads such a series in one call, took 29.2 ms
        (128-core Linux, warm). Returns False to take the page-by-page
        path.
        """
        path = self._src
        held = getattr(self, "_fd", None)
        if not (isinstance(path, (str, os.PathLike)) and isinstance(held, io.IOBase)):
            return False
        if not all(p._stored_as_pixels() for p in pages):
            return False
        offsets = np.concatenate([np.asarray(p.offsets, dtype=np.int64) for p in pages])
        counts = np.concatenate([np.asarray(p.byte_counts, dtype=np.int64) for p in pages])
        if (len(offsets) == 0 or int(counts.sum()) != out.nbytes
                or not np.array_equal(offsets[1:], offsets[:-1] + counts[:-1])):
            return False
        from .core.io import read_file_into
        read_file_into(path, int(offsets[0]), out.view(np.uint8).reshape(-1),
                       numthreads=numthreads, mapping=self._mmap, fd=held.fileno())
        return True


# ---------------------------------------------------------------------------
# TiffCodec — register under name "tiff"
# ---------------------------------------------------------------------------


class TiffCodec(Codec):
    """Native TIFF reader + writer (no libtiff dependency)."""

    name = "tiff"
    decode_overlap = True  # Bounded prefetch on the offset-backed region reader.
    streaming_encode = True
    streaming_output = True
    writer_buffering = "frame"
    file_extensions = (".tif", ".tiff", ".btf")
    aliases = ("bigtiff",)

    has_native = True
    has_delegate = False
    can_encode = True
    can_decode = True
    multi_frame = True
    chunked = True
    streaming_decode = True
    # Tiles and strips are independent, so one image decodes across
    # threads. Measured on a 144-tile 3072x3072 TIFF: lzw 3.9x,
    # deflate 2.2x, zstd 1.2x. Uncompressed stays serial by
    # default -- see _resolve_tiff_workers for why.
    parallel_decode = True

    supported_dtypes = (
        np.uint8, np.int8,
        np.uint16, np.int16,
        np.uint32, np.int32,
        np.uint64, np.int64,
        np.float16, np.float32, np.float64,
    )
    supports_color = True

    def signature(self, head: bytes) -> bool:
        return _tiff_check_signature(head)

    def decode(self, src: Any, **opts) -> np.ndarray:
        with self.open(src, **opts) as r:
            return r.read()

    def writer(self, dest: Any = None, **opts):
        """A real streaming TIFF writer: one page at a time, no buffer."""
        from ._tiff_writer import TiffWriter
        if dest is None:
            raise ValueError("tiff: writer() needs a destination path")
        return TiffWriter(dest, **opts)

    def open(self, src: Any, **opts) -> TiffStream:
        return TiffStream(src, **opts)

    def encode(self, data: Any, *, dest=None, **opts) -> bytes | None:
        """Encode a numpy array as TIFF, either to ``dest`` or to bytes.

        Accepts any TiffWriter write_page() options as kwargs:
        ``compression`` (str: 'none', 'deflate', 'lzw', 'zstd', etc.),
        ``tile=(h, w)``, ``photometric=...``, ``predictor=...``,
        ``bigtiff=True``, ``byte_order='<'|'>'``.
        """
        from ._tiff_writer import TiffWriter

        if not isinstance(data, np.ndarray):
            data = np.asarray(data)

        # Separate constructor-level kwargs from write_page-level kwargs.
        ctor_opts = {}
        for key in ("bigtiff", "byte_order"):
            if key in opts:
                ctor_opts[key] = opts.pop(key)

        if dest is None:
            buf = io.BytesIO()
            with TiffWriter(buf, **ctor_opts) as w:
                w.write_page(data, **opts)
            return buf.getvalue()
        with TiffWriter(dest, **ctor_opts) as w:
            w.write_page(data, **opts)
        return None

    def open_writer(self, dest, **opts):
        """Open a multi-page TiffWriter for streaming/multi-frame output."""
        from ._tiff_writer import TiffWriter
        return TiffWriter(dest, **opts)


__all__ = ["TiffCodec", "TiffStream", "TiffPage"]
