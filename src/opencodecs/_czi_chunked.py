"""CZI sub-block compression mode 7, "chunked".

libCZI calls it ``CompressionMode::ChunkedExtensible`` and documents it as
experimental (docs/source/pages/chunked_compression.md in ZEISS/libczi).
A payload is a small header followed by independently compressed chunks
of the tile's pixel bytes (rows at their minimal stride, chunk boundaries
anywhere). Each chunk is a zstd frame or a bare LZ4 block, one codec per
sub-block. With the hi/lo preprocessing flag each chunk was hi/lo byte
packed on its own, in byte pairs (libCZI's LoHiBytePackStridedByteSized),
so a chunk is unpacked by itself after it decompresses.

Header: a sequence of ``id | length | payload`` entries ended by id 0.
Integers are little-endian seven-bit groups, bounded: the last byte a
field may use carries eight bits. Ids are 1-2 bytes, lengths 1-3, sizes
1-4.

=====  =================  ========  ==========================================
id     name               required  payload
=====  =================  ========  ==========================================
1      ChunkSizes         yes       compressed size of each chunk
2      CompressionMethod  no        one byte: 0 zstd (default), 1 LZ4
3      DecompressedSizes  yes       compact list, see :func:`_expand_sizes`
4      Preprocessing      no        one byte: 0 none (default), 1 hi/lo packed
=====  =================  ========  ==========================================
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

CHUNKED = 7

_EOH, _CHUNK_SIZES, _CODEC, _DECOMPRESSED_SIZES, _PREPROCESSING = 0, 1, 2, 3, 4
ZSTD, LZ4 = 0, 1
_MAX_SIZE = (1 << 29) - 1          # a 4-byte bounded varint


class ChunkedError(ValueError):
    """A chunked payload that cannot be read."""


class ChunkedHeader(NamedTuple):
    """The parsed header of one chunked payload."""

    size: int                      # header bytes, where chunk 0 starts
    codec: int                     # ZSTD or LZ4
    hilo: bool                     # each chunk hi/lo byte packed
    compressed: tuple              # compressed size per chunk
    decompressed: tuple            # decompressed size per chunk


def _read_varint(view, pos: int, end: int, maxbytes: int) -> tuple[int, int]:
    """Read one bounded varint; return (value, next position)."""
    value = shift = 0
    for i in range(maxbytes):
        if pos >= end:
            raise ChunkedError("chunked header: truncated integer")
        b = view[pos]
        pos += 1
        if i == maxbytes - 1:
            return value | (b << shift), pos
        value |= (b & 0x7F) << shift
        if not b & 0x80:
            return value, pos
        shift += 7
    raise AssertionError("unreachable")


def _write_varint(value: int, maxbytes: int) -> bytes:
    """The bounded varint for ``value`` (see the module docstring)."""
    out = bytearray()
    for i in range(maxbytes):
        if i == maxbytes - 1:
            if value > 0xFF:
                raise ChunkedError(f"chunked header: {value} does not fit "
                                   f"in {maxbytes} bytes")
            out.append(value)
            return bytes(out)
        if value < 0x80:
            out.append(value)
            return bytes(out)
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    raise AssertionError("unreachable")


def _expand_sizes(values: list[int], nchunks: int) -> tuple:
    """libCZI's compact DecompressedSizes list, one size per chunk.

    One value applies to every chunk; two give every chunk but the last,
    then the last. In general the values are the trailing chunks' sizes in
    order, and the second-to-last value repeats for the leading chunks
    not listed.
    """
    if not values or len(values) > nchunks:
        if nchunks == 0 and values:
            return ()
        raise ChunkedError(
            f"chunked header: {len(values)} decompressed sizes for "
            f"{nchunks} chunks")
    if len(values) == 1:
        return (values[0],) * nchunks
    prefix = nchunks - len(values)
    return (values[-2],) * prefix + tuple(values)


def parse_header(data) -> ChunkedHeader:
    """Parse the header of a chunked payload, checking it against the data."""
    view = memoryview(data).cast("B")
    end = len(view)
    pos = 0
    codec, hilo = ZSTD, False
    compressed = decompressed = None
    while True:
        chunk_id, pos = _read_varint(view, pos, end, 2)
        if chunk_id == _EOH:
            break
        length, pos = _read_varint(view, pos, end, 3)
        if pos + length > end:
            raise ChunkedError("chunked header: truncated header entry")
        stop = pos + length
        if chunk_id in (_CHUNK_SIZES, _DECOMPRESSED_SIZES):
            values = []
            while pos < stop:
                v, pos = _read_varint(view, pos, stop, 4)
                values.append(v)
            if chunk_id == _CHUNK_SIZES:
                compressed = values
            else:
                decompressed = values
        elif chunk_id == _CODEC:
            if length != 1 or view[pos] not in (ZSTD, LZ4):
                raise ChunkedError("chunked header: unknown per-chunk codec")
            codec = view[pos]
        elif chunk_id == _PREPROCESSING:
            if length != 1 or view[pos] > 1:
                raise ChunkedError("chunked header: unknown preprocessing")
            hilo = view[pos] == 1
        else:
            # libCZI rejects unknown ids too: their meaning is not defined.
            raise ChunkedError(f"chunked header: unknown entry id {chunk_id}")
        pos = stop
    if compressed is None or decompressed is None:
        raise ChunkedError("chunked header: ChunkSizes or DecompressedSizes "
                           "is missing")
    sizes = _expand_sizes(decompressed, len(compressed))
    if pos + sum(compressed) > end:
        raise ChunkedError(
            f"chunked header: the chunks need {pos + sum(compressed)} bytes, "
            f"the payload holds {end}")
    return ChunkedHeader(pos, codec, hilo, tuple(compressed), sizes)


def decoded_size(data) -> int:
    """How many bytes a chunked payload decodes to."""
    return sum(parse_header(data).decompressed)


def _natives(codec):
    if codec == ZSTD:
        from .codecs import _zstd as native
        return native.decode_run
    from .codecs import _lz4 as native
    return native.block_decode_run


def decode_into(data, out, scratch=None) -> int:
    """Decode a chunked payload into ``out``, a writable byte buffer.

    ``out`` must hold exactly the decoded size. ``scratch``, a writable
    buffer at least as long, receives the packed bytes when the chunks are
    hi/lo packed (one is allocated if it is not given). Every chunk is
    decoded by one native call without the GIL. Returns the bytes written.
    """
    head = parse_header(data)
    view = memoryview(data).cast("B")
    dest = memoryview(out).cast("B")
    total = sum(head.decompressed)
    if len(dest) != total:
        raise ChunkedError(
            f"chunked payload decodes to {total} bytes, the destination "
            f"holds {len(dest)}")
    n = len(head.compressed)
    if n == 0:
        return 0
    src_offsets = np.empty(n + 1, np.int64)
    src_offsets[0] = head.size
    np.cumsum(head.compressed, out=src_offsets[1:])
    src_offsets[1:] += head.size
    dst_offsets = np.empty(n + 1, np.int64)
    dst_offsets[0] = 0
    np.cumsum(head.decompressed, out=dst_offsets[1:])
    target = dest
    if head.hilo:
        target = (memoryview(bytearray(total)) if scratch is None
                  else memoryview(scratch).cast("B")[:total])
        if len(target) < total:
            raise ChunkedError("chunked decode: scratch is too small")
    sizes = np.empty(n, np.int64)
    failed = _natives(head.codec)(view, target, dst_offsets, 0, n, sizes,
                                  src_offsets)
    want = np.asarray(head.decompressed, np.int64)
    if failed or not np.array_equal(sizes, want):
        bad = int(np.flatnonzero(sizes != want)[0])
        raise ChunkedError(
            f"chunk {bad} of {n} does not decode to the {int(want[bad])} "
            f"bytes the header gives")
    if head.hilo:
        _unpack_chunks(target, dest, dst_offsets)
    return total


def _unpack_chunks(packed, dest, offsets) -> None:
    """Undo each chunk's hi/lo byte packing: first the low bytes of its
    byte pairs, then the high bytes, an odd last byte copied as it is."""
    src = np.frombuffer(packed, np.uint8)
    dst = np.frombuffer(dest, np.uint8)
    for i in range(len(offsets) - 1):
        a, b = int(offsets[i]), int(offsets[i + 1])
        pairs = (b - a) // 2
        if pairs:
            d = dst[a:a + 2 * pairs].reshape(pairs, 2)
            d[:, 0] = src[a:a + pairs]
            d[:, 1] = src[a + pairs:a + 2 * pairs]
        if (b - a) % 2:
            dst[b - 1] = src[b - 1]


def _pack_chunk(chunk: memoryview) -> bytes:
    a = np.frombuffer(chunk, np.uint8)
    pairs = len(a) // 2
    body = a[:2 * pairs].reshape(pairs, 2)
    return body[:, 0].tobytes() + body[:, 1].tobytes() + a[2 * pairs:].tobytes()


def encode(data, *, level=None, codec="zstd", chunksize: int = 65536,
           hilo: bool = False) -> bytes:
    """Write a chunked payload as libCZI's writer does.

    ``data`` is the tile's pixel bytes at their minimal row stride.
    ``codec`` is 'zstd' (``level``, default 1, zstd's own range) or 'lz4'
    (LZ4_compress_default; ``level`` must be None). ``chunksize`` is the
    largest uncompressed chunk, 1 to 2**29 - 1 bytes (libCZI's default
    is 65536). ``hilo`` hi/lo packs each chunk's byte pairs first, which
    is what libCZI applies to Gray16 and Bgr48. Header entries go in
    libCZI's order: ChunkSizes, DecompressedSizes, CompressionMethod
    (only for LZ4), Preprocessing (only when packed).
    """
    view = memoryview(data).cast("B")
    name = str(codec).lower()
    if name not in ("zstd", "lz4"):
        raise ValueError(f"chunked: codec must be 'zstd' or 'lz4', not {codec!r}")
    if not 1 <= int(chunksize) <= _MAX_SIZE:
        raise ValueError(f"chunked: chunksize must be 1 to {_MAX_SIZE}, "
                         f"not {chunksize!r}")
    chunksize = int(chunksize)
    if name == "zstd":
        from .codecs import _zstd
        zlevel = 1 if level is None else int(level)

        def compress(b):
            return _zstd.encode(b, level=zlevel)
    else:
        if level is not None:
            raise ValueError("chunked: the lz4 per-chunk codec takes no level")
        from .codecs import _lz4

        compress = _lz4.block_encode
    pieces, csizes = [], []
    for start in range(0, len(view), chunksize):
        chunk = view[start:start + chunksize]
        blob = bytes(compress(_pack_chunk(chunk) if hilo else chunk))
        pieces.append(blob)
        csizes.append(len(blob))
    total = len(view)
    nchunks = len(pieces)
    if nchunks == 0:
        dsizes = [0]
    elif total % chunksize and nchunks > 1:
        dsizes = [chunksize, total % chunksize]
    else:
        dsizes = [chunksize if nchunks > 1 else total]
    head = bytearray()

    def entry(chunk_id, payload):
        head.extend(_write_varint(chunk_id, 2))
        head.extend(_write_varint(len(payload), 3))
        head.extend(payload)

    entry(_CHUNK_SIZES, b"".join(_write_varint(c, 4) for c in csizes))
    entry(_DECOMPRESSED_SIZES, b"".join(_write_varint(d, 4) for d in dsizes))
    if name == "lz4":
        entry(_CODEC, bytes([LZ4]))
    if hilo:
        entry(_PREPROCESSING, b"\x01")
    head.extend(_write_varint(_EOH, 2))
    return bytes(head) + b"".join(pieces)
