"""OME-Zarr v0.4 (Zarr v2) and v0.5 (Zarr v3) reader.

The cloud-native counterpart to OME-TIFF / COG. An OME-Zarr dataset
is a directory tree of JSON metadata + binary chunk files; pixels at
each pyramid level are stored as a Zarr array, with the group's
``multiscales`` metadata declaring how the levels relate.

This module exposes two readers:

* :class:`OmeZarrArray` — a single Zarr v2 or v3 array. Supports the
  common codecs (raw / zstd / blosc / blosc2 / gzip) via the existing
  opencodecs codec dispatchers, falling back to numcodecs for anything
  else. Chunks intersecting a region are loaded and assembled.

* :class:`OmeZarrPyramidDataset` — an OME-Zarr group containing
  multiple resolution levels. Implements
  :class:`opencodecs.core.pyramid.PyramidReader`, so
  ``read_region(level, y=, x=)`` does the same tile-aware partial
  read the TIFF pyramid reader does, but for Zarr.

Scope of v1
-----------
* Zarr v2 + Zarr v3 array metadata (both formats coexist in the wild).
* Codecs: raw / zstd / blosc(1) / blosc2 / gzip. (blosc1 routes
  through numcodecs because opencodecs's _blosc2 only handles blosc2
  framing.)
* Local filesystem store. HTTP-range support is a follow-up — would
  reuse the existing ``opencodecs._tiff_http.HTTPDataSource`` shape.
* No support yet for sharded v3 storage, transpose codec, or
  user-supplied filter chains (deferred).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import weakref

from .core.io import O_BINARY
from .core.checksums import strip_crc32c
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .core.pyramid import PyramidLevel, PyramidReader, _normalize_axis
from .core.references import name_inside


# ---------------------------------------------------------------------------
# Store abstraction — just a key → bytes mapping with bool membership.
# ---------------------------------------------------------------------------


_O_READ = os.O_RDONLY | O_BINARY

#: Decoded bytes per parallel region task (see OmeZarrArray.read_region).
_ZARR_BATCH_BYTES = 2 << 20

#: Decoded bytes per task of the batched native read (_read_batched). A
#: task holds its compressed input and its decoded chunks, about twice
#: this, so a 64 MiB max_buffer_bytes leaves room for 31 workers.
_ZARR_NATIVE_TASK_BYTES = 1 << 20

#: Scratch a pool thread keeps between batched reads, per buffer.
_ZARR_SCRATCH_KEEP = 16 << 20

_ZSTD_MODULE = None
_ZSTD_TLS = threading.local()


def _zstd_module():
    global _ZSTD_MODULE
    if _ZSTD_MODULE is None:
        from .codecs import _zstd
        _ZSTD_MODULE = _zstd
    return _ZSTD_MODULE


def _zstd_thread_state():
    """This thread's decode scratch and zstd context, created on first use."""
    state = getattr(_ZSTD_TLS, "state", None)
    if state is None:
        from .core.scratch import ScratchBuffer
        state = (ScratchBuffer(), _zstd_module().DecodeContext())
        _ZSTD_TLS.state = state
    return state


_BATCH_TLS = threading.local()


def _batch_thread_state():
    """This thread's input and decode scratch for batched region reads."""
    state = getattr(_BATCH_TLS, "state", None)
    if state is None:
        from .core.scratch import ScratchBuffer
        state = (ScratchBuffer(), ScratchBuffer())
        _BATCH_TLS.state = state
    return state


def _read_exactly(handle: int, n: int) -> bytes:
    """Up to ``n`` bytes from an open descriptor, looping on short reads."""
    data = os.read(handle, n)
    if len(data) >= n or not data:
        return data
    parts = [data]
    got = len(data)
    while got < n:
        more = os.read(handle, n - got)
        if not more:
            break
        parts.append(more)
        got += len(more)
    return b"".join(parts)


class _FsStore:
    """Local-filesystem store. Each key is a path relative to ``root``."""

    __slots__ = ("root", "_root_str")
    supports_range = True

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._root_str = str(self.root)

    def __contains__(self, key: str) -> bool:
        return (self.root / key).exists()

    def __getitem__(self, key: str) -> bytes:
        # os-level calls, not open().read(): a chunk read is mostly Python
        # file-object setup, which holds the GIL. On 256 files of 100 KB,
        # eight threads took 20.2 ms that way against 9.8 ms here on
        # Linux, and on macOS open().read() got slower with more threads.
        handle = os.open(os.path.join(self._root_str, key), _O_READ)
        try:
            return _read_exactly(handle, os.fstat(handle).st_size)
        finally:
            os.close(handle)

    def read_range(self, key: str, offset: int, n: int) -> bytes:
        """Read `n` bytes starting at `offset` from the file backing
        `key`. Negative `offset` is "last |offset| bytes" (file tail).
        For multi-GB shards this avoids materializing the whole file in
        memory just to read a 16 KB inner chunk."""
        handle = os.open(os.path.join(self._root_str, key), _O_READ)
        try:
            if offset < 0:
                offset = max(0, os.fstat(handle).st_size + offset)
            os.lseek(handle, offset, os.SEEK_SET)
            return _read_exactly(handle, n)
        finally:
            os.close(handle)

    def size_of(self, key: str) -> int:
        return (self.root / key).stat().st_size


class _HttpStore:
    """HTTP(S) store. Each key is a path appended to ``base_url``.

    For OME-Zarr on S3 / web servers: chunks live at URLs like
    ``https://bucket/array.zarr/c/0/0`` (v3) or ``https://bucket/array.zarr/0.0``
    (v2). Each chunk is a complete object — we issue one GET per chunk
    rather than byte-range requests. An LRU cache (default 32 MB) keeps
    recently-accessed chunks resident so cropping the same region
    repeatedly doesn't re-fetch.

    Authentication / custom headers can be supplied via the ``headers``
    dict or by passing a pre-configured ``urllib.request.OpenerDirector``
    through ``opener``.

    Stats are exposed for tests + benchmarks::

        store = _HttpStore("https://...")
        ...
        s = store.stats()
        # {"hits": N, "misses": N, "bytes_fetched": N, "cache_entries": N}
    """

    __slots__ = (
        "base_url", "_headers", "_timeout", "_opener",
        "_cache", "_cache_max", "_cache_used",
        "_missing",  # keys that 404'd, cached so we don't refetch
        "_stats",
        "_size_cache",   # key -> total object size in bytes (HEAD result)
        "_lock",
    )
    supports_range = True

    def __init__(
        self,
        base_url: str,
        *,
        cache_bytes: int = 32 * 1024 * 1024,
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
        opener: urllib.request.OpenerDirector | None = None,
    ):
        # Normalize: no trailing slash so we can always do "base/key".
        self.base_url = base_url.rstrip("/")
        self._headers = dict(headers) if headers else {}
        self._timeout = float(timeout)
        self._opener = opener
        self._cache: "OrderedDict[str, bytes]" = OrderedDict()
        self._cache_max = int(cache_bytes)
        self._cache_used = 0
        self._missing: set[str] = set()
        self._stats = {"hits": 0, "misses": 0, "bytes_fetched": 0,
                       "requests": 0}
        self._size_cache: dict[str, int] = {}
        self._lock = threading.RLock()

    def __contains__(self, key: str) -> bool:
        with self._lock:
            if key in self._cache or key in self._missing:
                return key in self._cache
        try:
            self._head(key)
            return True
        except _NotFound:
            with self._lock:
                self._missing.add(key)
            return False

    def __getitem__(self, key: str) -> bytes:
        with self._lock:
            if key in self._cache:
                self._stats["hits"] += 1
                self._cache.move_to_end(key)
                return self._cache[key]
            if key in self._missing:
                raise KeyError(key)
        try:
            data = self._fetch(key)
        except _NotFound:
            with self._lock:
                self._missing.add(key)
            raise KeyError(key)
        with self._lock:
            self._stats["misses"] += 1
            self._stats["bytes_fetched"] += len(data)
            self._cache_put(key, data)
        return data

    def stats(self) -> dict:
        with self._lock:
            return {**self._stats, "cache_entries": len(self._cache),
                    "cache_used_bytes": self._cache_used}

    def _stat(self, name, value=1):
        with self._lock:
            self._stats[name] += value

    # ----- internals -----

    def _url(self, key: str) -> str:
        return self.base_url + "/" + key.lstrip("/")

    def _head(self, key: str) -> None:
        req = urllib.request.Request(
            self._url(key), method="HEAD", headers=self._headers,
        )
        self._stat("requests")
        opener = self._opener or urllib.request.build_opener()
        try:
            opener.open(req, timeout=self._timeout).close()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise _NotFound(key) from None
            raise

    def _fetch(self, key: str) -> bytes:
        req = urllib.request.Request(
            self._url(key), headers=self._headers,
        )
        self._stat("requests")
        opener = self._opener or urllib.request.build_opener()
        try:
            with opener.open(req, timeout=self._timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise _NotFound(key) from None
            raise

    def _cache_put(self, key: str, value: bytes) -> None:
        with self._lock:
            existing = self._cache.pop(key, None)
            if existing is not None:
                self._cache_used -= len(existing)
            self._cache[key] = value
            self._cache_used += len(value)
            while self._cache_used > self._cache_max and self._cache:
                _k, _v = self._cache.popitem(last=False)
                self._cache_used -= len(_v)

    def read_range(self, key: str, offset: int, n: int) -> bytes:
        """HTTP Range request for `n` bytes of `key` starting at
        `offset`. ``offset < 0`` means "the last |offset| bytes" via
        ``Range: bytes=-N``. The whole-object LRU cache is bypassed —
        range fetches go straight to the wire and aren't stored
        (they're for shard indexes + sub-chunks, both already cached
        at higher levels).

        Returns the body of the 206 response. 404 → KeyError, other
        HTTP errors propagate.
        """
        if key in self._missing:
            raise KeyError(key)
        # Build the Range header. Spec note: ``bytes=offset-end``,
        # inclusive both sides; ``bytes=-N`` means "the last N bytes".
        if offset < 0:
            range_hdr = f"bytes={offset}"
        else:
            range_hdr = f"bytes={offset}-{offset + n - 1}"
        req = urllib.request.Request(
            self._url(key),
            headers={**self._headers, "Range": range_hdr},
        )
        self._stat("requests")
        opener = self._opener or urllib.request.build_opener()
        try:
            with opener.open(req, timeout=self._timeout) as resp:
                import re
                from ._tiff_http import RangeResponseError
                if resp.status != 206:
                    raise RangeResponseError(
                        f"expected HTTP 206 for shard range, got {resp.status}")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                     resp.headers.get("Content-Range", ""))
                if match is None:
                    raise RangeResponseError("invalid shard Content-Range")
                start, end, total = map(int, match.groups())
                expected_start = max(0, total + offset) if offset < 0 else offset
                expected_end = min(total - 1, expected_start + n - 1)
                if start != expected_start or end != expected_end or end < start:
                    raise RangeResponseError("shard range does not match request")
                if resp.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise RangeResponseError("encoded shard range is not byte-addressable")
                length = end - start + 1
                body = resp.read(length + 1)
                if len(body) != length:
                    raise RangeResponseError("truncated or oversized shard range")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                self._missing.add(key)
                raise KeyError(key) from None
            raise
        self._stat("bytes_fetched", len(body))
        return body

    def size_of(self, key: str) -> int:
        """Total size of object `key`. Cached after the first lookup.
        Used by callers that need to compute an absolute offset
        relative to the end of a shard."""
        if key in self._size_cache:
            return self._size_cache[key]
        req = urllib.request.Request(
            self._url(key), method="HEAD", headers=self._headers,
        )
        self._stat("requests")
        opener = self._opener or urllib.request.build_opener()
        with opener.open(req, timeout=self._timeout) as resp:
            cl = resp.headers.get("Content-Length")
            if cl is None:
                raise RuntimeError(
                    f"_HttpStore.size_of: server didn't return "
                    f"Content-Length for {key}"
                )
            size = int(cl)
        self._size_cache[key] = size
        return size


class _NotFound(Exception):
    """Raised inside _HttpStore when a key 404s; translated to KeyError
    at the public boundary so callers can treat the store like a dict."""


class _CallableStore:
    """Adapter wrapping a user-provided ``fetch(key) -> bytes`` callable
    as a Zarr store. Lets callers plug in S3 SDKs, fsspec, etc. without
    inheriting from a base class — bring your own transport.

    The callable should raise ``KeyError(key)`` for missing keys.
    """

    __slots__ = ("_fetch", "_keyset", "_range_fetch")

    def __init__(self, fetch: Callable[[str], bytes],
                 keys: set[str] | None = None,
                 range_fetch: Callable[[str, int, int], bytes] | None = None):
        self._fetch = fetch
        # Optional pre-known key set; if None, every membership test
        # round-trips through the fetch callable.
        self._keyset = keys
        # Optional range-read callable (key, offset, n) -> bytes. When
        # supplied, sharded reads avoid downloading the whole shard.
        # offset may be negative (last |offset| bytes).
        self._range_fetch = range_fetch

    @property
    def supports_range(self) -> bool:
        return self._range_fetch is not None

    def __contains__(self, key: str) -> bool:
        if self._keyset is not None:
            return key in self._keyset
        try:
            self._fetch(key)
            return True
        except KeyError:
            return False

    def __getitem__(self, key: str) -> bytes:
        return self._fetch(key)

    def read_range(self, key: str, offset: int, n: int) -> bytes:
        if self._range_fetch is not None:
            return self._range_fetch(key, offset, n)
        # Fallback: full fetch then slice. Caller decides whether to
        # use this store with sharded data given that tradeoff.
        full = self._fetch(key)
        if offset < 0:
            return bytes(full)[offset:]
        return bytes(full)[offset:offset + n]


# ---------------------------------------------------------------------------
# Codec dispatcher — zarr codec name → decoder callable.
# ---------------------------------------------------------------------------
#
# Strategy:
#   1. Use opencodecs's native codec for the codecs we have, native
#      paths are usually fastest (we control the bindings).
#   2. Fall back to numcodecs for anything else (filters, exotic codecs,
#      blosc1 with non-trivial sub-codec config).
#
# v2 stores the codec as ``{"id": "<name>", ...config}``.
# v3 stores codecs as an ordered list ``[{"name": "<name>", "configuration": {...}}, ...]``.
# We dispatch on the name; configuration is passed through.

#: numcodecs' codecs that turn bytes or numbers into bytes or numbers. The
#: codec's name comes from the file, and numcodecs' registry also holds
#: ``pickle``, which runs whatever code a chunk contains, and loads any
#: installed plugin by name. The rest need the caller's ``allow_codecs``.
_DATA_CODECS = frozenset((
    "adler32", "astype", "base64", "bitround", "blosc", "bz2", "crc32",
    "crc32c", "delta", "fixedscaleoffset", "fletcher32", "gzip",
    "jenkins_lookup3", "lz4", "lzma", "packbits", "pcodec", "quantize",
    "shuffle", "zfpy", "zlib", "zstd",
))


def _decompress_chunk(raw: bytes, codec_spec: dict | list | None,
                      allow_codecs=()) -> bytes:
    """Decompress a single chunk's bytes.

    ``codec_spec`` is the v2 compressor dict (``{"id": ...}``) or the
    v3 codec list. Returns raw (uncompressed) bytes ready to be viewed
    as the chunk's dtype.
    """
    if codec_spec is None:
        # No compression — raw bytes in the file.
        return raw

    # Normalize v2/v3 into a list of (name, config) tuples in pipeline
    # order. v2 has a single compressor and optional filters; we
    # ignore filters here (they're rarely used in OME-Zarr) and would
    # bail if present.
    if isinstance(codec_spec, dict):
        # v2: just the compressor.
        name = codec_spec.get("id") or codec_spec.get("name")
        chain = [(name, codec_spec)]
    else:
        # v3: list of codecs. The "bytes" codec is a typed-array
        # adapter; we handle it implicitly via numpy frombuffer.
        chain = []
        for c in codec_spec:
            n = c.get("name") or c.get("id")
            cfg = c.get("configuration", c)
            chain.append((n, cfg))

    # Reverse: v3 codec lists are encode-order; on decode we run them
    # in reverse. v2 has only one entry so order doesn't matter.
    for name, cfg in reversed(chain):
        if name in (None, "bytes"):
            # "bytes" is an ndarray ↔ bytes adapter — endianness only,
            # no decompression. Handled by frombuffer afterwards.
            continue
        if name == "crc32c":
            raw = strip_crc32c(raw)
            continue
        raw = _run_decoder(name, cfg, raw, allow_codecs)
    return raw


_DECODER_CACHE: dict[str, Any] = {}


def _run_decoder(name: str, cfg: dict, data: bytes, allow_codecs=()) -> bytes:
    """Decode one codec step. Prefers opencodecs native; falls back
    to numcodecs."""
    # opencodecs native codecs we have:
    if name == "zstd":
        fn = _DECODER_CACHE.get("zstd")
        if fn is None:
            from .codecs._zstd import decode as _zstd_decode
            fn = _zstd_decode
            _DECODER_CACHE["zstd"] = fn
        return fn(data)
    if name == "blosc":
        # Zarr v2's "blosc" is a Blosc1 chunk, which c-blosc2 decodes.
        # numcodecs' Blosc binding serializes calls across threads, so
        # routing through it made eight workers slower than one. Builds
        # without the native extension keep the numcodecs path below.
        fn = _DECODER_CACHE.get("blosc2")
        if fn is None:
            try:
                from .codecs._blosc2 import decode as fn
            except ImportError:
                fn = False
            _DECODER_CACHE["blosc2"] = fn
        if fn:
            return fn(data)
    if name in ("blosc2", "numcodecs.blosc2"):
        # "numcodecs.blosc2" is ocf-blosc2's v3 name, which our writer
        # uses; plain "blosc2" is the v2 id, and what v3 stores this
        # package wrote before 0.7.0 carry.
        fn = _DECODER_CACHE.get("blosc2")
        if not fn:
            from .codecs._blosc2 import decode as _b_decode
            fn = _b_decode
            _DECODER_CACHE["blosc2"] = fn
        return fn(data)
    if name == "gzip":
        # Native gzip via Python stdlib, which reads every member of a
        # multi-member stream. (opencodecs's _deflate decodes zlib
        # streams, or bare DEFLATE with raw=True, not gzip members.)
        import gzip
        return gzip.decompress(bytes(data))

    # Fallback: numcodecs. Robust but slower than our native path. A v3
    # configuration may carry an "id" of its own, and that is the one
    # numcodecs would run, so it is the one to check.
    return bytes(_run_filter({**cfg, "id": name} if "id" not in cfg else cfg,
                             data, allow_codecs))


def _run_filter(cfg: dict, data, allow_codecs=()):
    """Decode through numcodecs, for what we have no native path for."""
    name = cfg.get("id")
    if not isinstance(name, str) or (
            name not in _DATA_CODECS and name not in allow_codecs):
        raise ValueError(
            f"OmeZarrArray: the array names the codec {name!r}, which is not "
            f"one this reader runs by itself; if you trust the array and the "
            f"codec, pass allow_codecs=({name!r},)")
    nc = _DECODER_CACHE.get("__numcodecs__")
    if nc is None:
        try:
            import numcodecs
            nc = numcodecs
            _DECODER_CACHE["__numcodecs__"] = nc
        except ImportError as e:  # pragma: no cover - rare
            raise ImportError(
                f"OmeZarrArray: codec {name!r} not implemented natively "
                f"and numcodecs is unavailable for fallback"
            ) from e
    return nc.get_codec(cfg).decode(data)


# ---------------------------------------------------------------------------
# OmeZarrArray — single Zarr v2 / v3 array
# ---------------------------------------------------------------------------


_V3_DTYPE_MAP = {
    "bool": np.dtype("?"),
    "int8": np.dtype("i1"),  "uint8":  np.dtype("u1"),
    "int16": np.dtype("i2"), "uint16": np.dtype("u2"),
    "int32": np.dtype("i4"), "uint32": np.dtype("u4"),
    "int64": np.dtype("i8"), "uint64": np.dtype("u8"),
    "float16": np.dtype("f2"),
    "float32": np.dtype("f4"),
    "float64": np.dtype("f8"),
    "complex64": np.dtype("c8"),
    "complex128": np.dtype("c16"),
}


def _separator(value) -> str:
    """The separator in chunk names, which becomes part of their path."""
    if value not in ("/", "."):
        raise ValueError(f"OmeZarrArray: invalid chunk separator {value!r}")
    return value


class OmeZarrArray:
    """Read access to one Zarr v2 or v3 array.

    Created either with a path (local filesystem store) or directly
    given a store object. The metadata is parsed eagerly; chunks are
    loaded on demand by :meth:`read_region`.
    """

    def __init__(self, path: str | Path | None = None, *,
                 store: Any = None, num_workers: int | None = None,
                 max_buffer_bytes: int = 64 << 20,
                 allow_codecs: Iterable[str] = ()):
        """Open a Zarr array.

        Parameters
        ----------
        path : path-like or None
            Local filesystem directory containing the array. Mutually
            exclusive with ``store``.
        store : store-like or None
            Any object implementing ``__contains__(key) -> bool`` and
            ``__getitem__(key) -> bytes``. Use :class:`_HttpStore` for
            HTTP(S) backends or :class:`_CallableStore` to plug in
            S3 SDKs, fsspec, etc.
        allow_codecs : iterable of str
            numcodecs codecs the array may use besides the ones that only
            transform bytes and numbers. The array names its codecs, and
            one such as ``pickle`` runs code found in the chunks, so list
            only what you need, for arrays you trust.
        """
        self._allow_codecs = frozenset(
            (allow_codecs,) if isinstance(allow_codecs, str) else allow_codecs)
        if (path is None) == (store is None):
            raise ValueError(
                "OmeZarrArray: pass exactly one of path= or store="
            )
        if path is not None:
            self._root = Path(path)
            if not self._root.is_dir():
                raise FileNotFoundError(
                    f"OmeZarrArray: not a directory: {self._root}"
                )
            self._store = _FsStore(self._root)
        else:
            self._root = None
            self._store = store

        if max_buffer_bytes < 1:
            raise ValueError("max_buffer_bytes must be positive")
        self._max_buffer_bytes = int(max_buffer_bytes)
        self._num_workers_arg = num_workers
        self._num_workers = (8 if isinstance(self._store, _HttpStore) else 1) \
            if num_workers is None else max(1, int(num_workers))
        self._shard_index_lock = threading.RLock()
        self._shard_fetch_locks = weakref.WeakValueDictionary()

        # Per-shard parsed-index cache: shard_key -> tuple of
        # (offset, nbytes) pairs in shard-local row-major order.
        # Sharded reads check this first; on a miss they range-request
        # just the index footer instead of the whole shard.
        self._shard_index_cache: "OrderedDict[str, tuple[int, ...]]" = (
            OrderedDict())
        self._shard_index_cache_max = 64   # entries, not bytes

        # Try Zarr v3 first (zarr.json); fall back to v2 (.zarray).
        if "zarr.json" in self._store:
            self._parse_v3()
        elif ".zarray" in self._store:
            self._parse_v2()
        else:
            raise FileNotFoundError(
                f"OmeZarrArray: no zarr.json (v3) or .zarray (v2) at "
                f"{self._root or 'store root'}"
            )

    @classmethod
    def from_http(
        cls,
        url: str,
        *,
        cache_bytes: int = 32 * 1024 * 1024,
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
        allow_codecs: Iterable[str] = (),
    ) -> "OmeZarrArray":
        """Open a Zarr array served over HTTP(S).

        ``url`` is the base URL of the array directory (no trailing
        slash needed). The array's ``zarr.json`` / ``.zarray`` is
        fetched immediately to parse metadata; chunks are fetched
        on demand with an LRU cache.

        Examples
        --------
        >>> arr = OmeZarrArray.from_http(
        ...     "https://uk1s3.embassy.ebi.ac.uk/idr/zarr/v0.4/idr0062A/6001240.zarr/2"
        ... )
        >>> arr.shape
        (2, 236, 68, 67)
        """
        store = _HttpStore(
            url, cache_bytes=cache_bytes, timeout=timeout,
            headers=headers,
        )
        return cls(store=store, allow_codecs=allow_codecs)

    # ----- metadata -----

    def _parse_v3(self) -> None:
        meta = json.loads(self._store["zarr.json"].decode("utf-8"))
        if meta.get("node_type") != "array":
            raise ValueError(
                f"OmeZarrArray: zarr.json is not an array node "
                f"(node_type={meta.get('node_type')!r})"
            )
        self.zarr_format = 3
        self.shape = tuple(meta["shape"])
        dt_name = meta["data_type"]
        if isinstance(dt_name, dict):
            # v3 extension types (datetime, structured, etc.); not yet
            # supported.
            raise NotImplementedError(
                f"OmeZarrArray: v3 extension dtype not supported: {dt_name}"
            )
        if dt_name not in _V3_DTYPE_MAP:
            raise NotImplementedError(f"OmeZarrArray: unsupported v3 dtype {dt_name!r}")
        self.dtype = _V3_DTYPE_MAP[dt_name]
        grid = meta["chunk_grid"]["configuration"]
        outer_chunks = tuple(grid["chunk_shape"])
        self.fill_value = meta.get("fill_value", 0)
        codecs = meta.get("codecs", [])
        self._chunk_key_sep = _separator(
            meta.get("chunk_key_encoding", {})
            .get("configuration", {})
            .get("separator", "/")
        )

        # Sharding detection: when the FIRST codec in the chain is
        # ``sharding_indexed``, the outer chunk on disk is a SHARD that
        # holds many inner sub-chunks plus a trailing (or leading)
        # index. The user-facing chunk shape is the inner one — that's
        # how zarr-python presents it via ``arr.chunks``.
        self._sharded = False
        self._shard_shape: tuple[int, ...] | None = None
        self._shard_index_codecs: list[dict] = []
        self._shard_index_location: str = "end"
        if codecs and codecs[0].get("name") == "sharding_indexed":
            cfg = codecs[0].get("configuration", {})
            self._sharded = True
            self._shard_shape = outer_chunks
            self.chunks = tuple(cfg["chunk_shape"])
            self._codecs = cfg.get("codecs", [])
            self._shard_index_codecs = cfg.get("index_codecs", [])
            self._shard_index_location = cfg.get("index_location", "end")
        else:
            self.chunks = outer_chunks
            self._codecs = codecs

        # Resolve byte order from the inner "bytes" codec if present.
        self._byte_order = "<"
        for c in self._codecs:
            if c.get("name") == "bytes":
                self._byte_order = (
                    "<" if c.get("configuration", {}).get("endian", "little")
                          == "little" else ">"
                )

    def _parse_v2(self) -> None:
        meta = json.loads(self._store[".zarray"].decode("utf-8"))
        if int(meta.get("zarr_format", 2)) != 2:
            raise ValueError(
                f"OmeZarrArray: .zarray claims zarr_format != 2 "
                f"({meta.get('zarr_format')})"
            )
        self.zarr_format = 2
        # Zarr v2 has no sharding concept; initialize the sharding
        # fields so the shared codepaths below see consistent attrs.
        self._sharded = False
        self._shard_shape = None
        self._shard_index_codecs = []
        self._shard_index_location = "end"
        self.shape = tuple(meta["shape"])
        self.chunks = tuple(meta["chunks"])
        self.dtype = np.dtype(meta["dtype"])
        if self.dtype.hasobject:
            raise ValueError(
                "OmeZarrArray: an array of Python objects is not image data")
        self.fill_value = meta.get("fill_value", 0)
        self._codecs = meta.get("compressor")
        self._chunk_key_sep = _separator(meta.get("dimension_separator", "."))
        if meta.get("order", "C") != "C":
            # F-order would mean re-arranging chunk axes on decode;
            # zarr-python writes C by default in OME-Zarr.
            raise NotImplementedError(
                "OmeZarrArray: F-order Zarr v2 arrays not yet supported"
            )
        if meta.get("filters"):
            raise NotImplementedError(
                "OmeZarrArray: v2 filter chains not yet supported"
            )
        self._byte_order = self.dtype.byteorder or "="

    # ----- chunk addressing -----

    def _chunk_key(self, chunk_idx: tuple[int, ...]) -> str:
        if self.zarr_format == 3:
            return "c" + self._chunk_key_sep + self._chunk_key_sep.join(
                str(i) for i in chunk_idx
            )
        # v2
        return self._chunk_key_sep.join(str(i) for i in chunk_idx)

    # ----- chunk decode -----

    def _decode_chunk(self, raw: bytes) -> np.ndarray:
        """Decompress + reshape into a chunk-shaped ndarray."""
        decoded = _decompress_chunk(raw, self._codecs, self._allow_codecs)
        # Interpret as our dtype + byte order.
        dt = self.dtype.newbyteorder(self._byte_order)
        arr = np.frombuffer(decoded, dtype=dt)
        expected = int(np.prod(self.chunks))
        if arr.size != expected:
            raise ValueError(
                f"OmeZarrArray: chunk size mismatch "
                f"(got {arr.size} elements, expected {expected} "
                f"for chunk shape {self.chunks})"
            )
        arr = arr.reshape(self.chunks)
        # Promote to native byte order if file order differs (cheap
        # view + copy on first .astype call; here we copy now so the
        # caller never deals with non-native bytes).
        if dt.byteorder not in ("=", "|") and \
                dt.byteorder != np.dtype(self.dtype).byteorder:
            arr = arr.astype(self.dtype, copy=True)
        return arr

    def _load_chunk(self, chunk_idx: tuple[int, ...]) -> np.ndarray:
        """Load one (inner) chunk by index.

        For non-sharded arrays this is a straightforward store fetch by
        chunk key. For sharded arrays we first locate the shard that
        contains this chunk, fetch it (cached), parse the shard's
        index, and pull out the chunk's bytes from the shard payload.
        """
        if not self._sharded:
            key = self._chunk_key(chunk_idx)
            try:
                raw = self._store[key]
            except (KeyError, FileNotFoundError):
                return np.full(self.chunks, self.fill_value, dtype=self.dtype)
            return self._decode_chunk(raw)
        return self._load_chunk_from_shard(chunk_idx)

    def _shard_pairs(self, shard_key, n_inner, has_crc, index_bytes_len):
        """A shard's index, ``(offset, nbytes)`` per inner chunk, flattened.

        Read by range and cached per shard. Raises what the store raises
        for a missing shard (KeyError or FileNotFoundError).
        """
        with self._shard_index_lock:
            lock = self._shard_fetch_locks.get(shard_key)
            if lock is None:
                lock = threading.Lock()
                self._shard_fetch_locks[shard_key] = lock
        # Fetch each index once without serializing unrelated shards.
        with lock:
            with self._shard_index_lock:
                pairs = self._shard_index_cache.get(shard_key)
                if pairs is not None:
                    self._shard_index_cache.move_to_end(shard_key)
            if pairs is None:
                position = -index_bytes_len if self._shard_index_location == "end" else 0
                index_raw = self._store.read_range(shard_key, position, index_bytes_len)
                if has_crc:
                    index_raw = strip_crc32c(index_raw)
                import struct as _struct
                pairs = _struct.unpack(f"<{n_inner * 2}Q", index_raw)
                with self._shard_index_lock:
                    self._shard_index_cache[shard_key] = pairs
                    if len(self._shard_index_cache) > self._shard_index_cache_max:
                        self._shard_index_cache.popitem(last=False)
        return pairs

    def _shard_location(self, chunk_idx):
        """Where inner chunk ``chunk_idx`` lives: ``(shard_key, lin, n_inner,
        has_crc, index_bytes_len)``, ``lin`` being its position in the
        shard's row-major chunk grid."""
        shard_shape = self._shard_shape
        assert shard_shape is not None
        # Outer (shard) index: how many shards in each dim and which
        # one contains our chunk.
        shard_idx = tuple(
            (ci * c) // s
            for ci, c, s in zip(chunk_idx, self.chunks, shard_shape)
        )
        # Position of our chunk WITHIN the shard (0-based, in inner
        # chunk units).
        chunks_per_shard = tuple(
            s // c for s, c in zip(shard_shape, self.chunks)
        )
        within = tuple(
            ci - (si * cps)
            for ci, si, cps in zip(chunk_idx, shard_idx, chunks_per_shard)
        )

        shard_key = self._chunk_key(shard_idx)
        # Index size + presence-of-CRC are deterministic from the
        # array metadata.
        n_inner = 1
        for cps in chunks_per_shard:
            n_inner *= cps
        has_crc = any(
            c.get("name") == "crc32c" for c in self._shard_index_codecs
        )
        index_bytes_len = n_inner * 16 + (4 if has_crc else 0)

        # Linear position of our inner chunk in the shard's row-major
        # chunk grid.
        lin = 0
        for w, cps in zip(within, chunks_per_shard):
            lin = lin * cps + w

        return shard_key, lin, n_inner, has_crc, index_bytes_len

    def _load_chunk_from_shard(
        self, chunk_idx: tuple[int, ...],
    ) -> np.ndarray:
        """Resolve a sub-chunk inside a v3 shard.

        Layout per shard (when ``index_location == "end"`` — the
        zarr-python default):

            [chunk_0_bytes][chunk_1_bytes]...[index]

        The index has one (offset, nbytes) ``uint64`` pair per inner
        chunk, in row-major order over the shard's chunk grid. Both
        fields are ``(2**64-1)`` for absent chunks (Zarr's "empty"
        marker). The index is itself encoded by ``index_codecs`` —
        commonly ``[bytes, crc32c]``, where the crc32c codec just
        appends a 4-byte trailing checksum.

        Fast path: when the store supports byte-range reads
        (``store.supports_range == True``), we fetch ONLY the index
        footer (~16 bytes per inner chunk) and ONLY the specific
        inner chunk we need. Indexes are cached per-shard so reading
        many inner chunks from the same shard pays the index cost
        once. For a 256 MB shard with 16 KB chunks (4096 inner
        chunks), reading one chunk over HTTP drops from ~256 MB to
        ~80 KB on the wire.
        """
        shard_key, lin, n_inner, has_crc, index_bytes_len = self._shard_location(chunk_idx)

        EMPTY = (1 << 64) - 1
        supports_range = getattr(self._store, "supports_range", False)

        # ---- Range-aware fast path ----
        if supports_range:
            try:
                pairs = self._shard_pairs(shard_key, n_inner, has_crc, index_bytes_len)
            except (KeyError, FileNotFoundError):
                return np.full(self.chunks, self.fill_value, dtype=self.dtype)

            offset = pairs[lin * 2]
            nbytes = pairs[lin * 2 + 1]
            if offset == EMPTY or nbytes == EMPTY:
                return np.full(
                    self.chunks, self.fill_value, dtype=self.dtype)
            chunk_raw = self._store.read_range(shard_key, offset, nbytes)
            return self._decode_chunk(chunk_raw)

        # ---- Fallback: download the whole shard, slice in memory ----
        try:
            shard_bytes = self._store[shard_key]
        except (KeyError, FileNotFoundError):
            return np.full(self.chunks, self.fill_value, dtype=self.dtype)
        if self._shard_index_location == "end":
            index_raw = bytes(shard_bytes[-index_bytes_len:])
        else:
            index_raw = bytes(shard_bytes[:index_bytes_len])
        if has_crc:
            index_raw = strip_crc32c(index_raw)
        import struct as _struct
        pairs = _struct.unpack(f"<{n_inner * 2}Q", index_raw)
        offset = pairs[lin * 2]
        nbytes = pairs[lin * 2 + 1]
        if offset == EMPTY or nbytes == EMPTY:
            return np.full(self.chunks, self.fill_value, dtype=self.dtype)
        chunk_raw = bytes(shard_bytes[offset:offset + nbytes])
        return self._decode_chunk(chunk_raw)

    # ----- public read API -----

    def __getitem__(self, item) -> np.ndarray:
        """``arr[y_slice, x_slice, ...]`` — like a numpy view but
        only the chunks intersecting the slice are loaded."""
        return self.read_region(item)

    def _zstd_chunks_ok(self) -> bool:
        """Whether every chunk is plain zstd over its C-order pixels.

        True for v2 compressor ``zstd`` or v3 ``bytes`` then ``zstd`` (the
        inner codecs, for a sharded array), in native byte order, with at
        least two axes: then a chunk decompresses to exactly the bytes its
        windows of a region output are copied from.
        """
        cached = self.__dict__.get("_zstd_chunks")
        if cached is not None:
            return cached
        ok = False
        if len(self.chunks) >= 2 and self._codecs is not None:
            native = self.dtype.byteorder in ("=", "|") or self.dtype.itemsize == 1
            if self.zarr_format == 2:
                ok = native and (self._codecs.get("id") == "zstd")
            else:
                names = [(c.get("name") or c.get("id")) for c in self._codecs]
                if names == ["bytes", "zstd"]:
                    endian = (self._codecs[0].get("configuration") or {}).get("endian")
                    ok = self.dtype.itemsize == 1 or endian in (
                        None, "little" if sys.byteorder == "little" else "big")
        self.__dict__["_zstd_chunks"] = ok
        return ok

    def _zstd_window_ok(self) -> bool:
        """Whether chunks can decompress straight into the output.

        True for plain zstd chunks (:meth:`_zstd_chunks_ok`) stored
        unsharded: one native call decompresses a chunk into its windows
        of the region output.
        """
        return not self._sharded and self._zstd_chunks_ok()

    def _batch_ok(self) -> bool:
        """Whether region reads take the batched native path.

        Plain zstd chunks (:meth:`_zstd_chunks_ok`), sharded or not, in a
        local directory. Chunk files are then read, decompressed and copied
        into the output by three native calls per task of chunks, none of
        them holding the GIL, instead of several Python calls per chunk.
        """
        cached = self.__dict__.get("_batch")
        if cached is None:
            cached = isinstance(self._store, _FsStore) and self._zstd_chunks_ok()
            if cached and self._sharded:
                cached = all((c.get("name") or c.get("id")) in ("bytes", "crc32c")
                             for c in self._shard_index_codecs)
            self.__dict__["_batch"] = cached
        return cached

    def _chunk_windows(self, chunk_idx, bounds, out_shape):
        """Where chunk ``chunk_idx`` lands in a region output, as row windows.

        The chunk is viewed as rows of its last axis, one row per index of
        every other axis, and the output the same way. Returns the chunk's
        intersection with the region, as per-axis ``(lo, hi)`` pairs in the
        chunk (``src``) and in the output (``dst``), and one window
        ``(sy0, sy1, sx0, sx1, dy, dx)`` per combination of the intersected
        leading indices: chunk rows ``sy0:sy1``, elements ``sx0:sx1`` of
        each, go to output row ``dy``, element ``dx`` onward.
        """
        chunks = self.chunks
        nd = len(chunks)
        src = []
        dst = []
        for axis, ci in enumerate(chunk_idx):
            c = chunks[axis]
            start, stop = bounds[axis]
            lo = max(start, ci * c)
            hi = min(stop, ci * c + c)
            src.append((lo - ci * c, hi - ci * c))
            dst.append((lo - start, hi - start))
        if nd == 2:
            return src, dst, [(src[0][0], src[0][1], src[1][0], src[1][1],
                               dst[0][0], dst[1][0])]
        # Row strides over the leading axes, in chunk and in output rows.
        windows = []
        lead = [range(src[a][0], src[a][1]) for a in range(nd - 2)]

        def walk(axis, c_row, o_row):
            if axis == nd - 2:
                sy0, sy1 = src[nd - 2]
                sx0, sx1 = src[nd - 1]
                windows.append((c_row * chunks[nd - 2] + sy0, c_row * chunks[nd - 2] + sy1,
                                sx0, sx1, o_row * out_shape[nd - 2] + dst[nd - 2][0],
                                dst[nd - 1][0]))
                return
            for k in lead[axis]:
                walk(axis + 1, c_row * chunks[axis] + k,
                     o_row * out_shape[axis] + (k - src[axis][0] + dst[axis][0]))

        walk(0, 0, 0)
        return src, dst, windows

    def _place_zstd_chunk(self, chunk_idx, bounds, out, out2d, scratch, context):
        """Decompress one zstd chunk straight into its windows of ``out``.

        Each window of :meth:`_chunk_windows` is one window of one native
        call. A missing chunk fills its part of the region with the fill
        value.
        """
        chunks = self.chunks
        src, dst, windows = self._chunk_windows(chunk_idx, bounds, out.shape)
        try:
            raw = self._store[self._chunk_key(chunk_idx)]
        except (KeyError, FileNotFoundError):
            out[tuple(slice(a, b) for a, b in dst)] = self.fill_value
            return
        tile_h = 1
        for c in chunks[:-1]:
            tile_h *= c
        itemsize = self.dtype.itemsize
        total = tile_h * chunks[-1] * itemsize
        zstd = _zstd_module()
        written = zstd.decode_unshuffle_windows(
            raw, scratch.bytes(total), out2d, 1, itemsize, tile_h, chunks[-1],
            windows, context)
        if written != total:
            raise ValueError(
                f"OmeZarrArray: chunk size mismatch (decoded {written} bytes, "
                f"expected {total} for chunk shape {chunks})")

    def _read_batched(self, ranges, bounds, out, place_decoded, num_workers,
                      max_buffer_bytes) -> None:
        """Read every chunk in ``ranges`` into ``out`` by tasks of chunks.

        Each task is three native calls that run without the GIL: read
        every chunk's bytes (``_bytetools.read_ranges``), decompress them
        all (``_zstd.decode_run``) and copy each chunk's windows into the
        output (``_bytetools.place_windows``). One Python call per chunk,
        or several, is what limited threads before: on 4096 chunks of
        64 KiB, reading the files alone got slower with more threads. The
        Python work left per chunk (its file name, where it lands) is done
        here for all chunks at once, so a task holds the GIL only briefly.

        Tasks carry about ``_ZARR_NATIVE_TASK_BYTES`` of decoded data, and
        the worker count follows the shared policy (``resolve_workers``)
        unless a count was given here or to the constructor, within
        ``max_buffer_bytes`` for the tasks' buffers.
        """
        import itertools
        from .core.parallel import resolve_workers, run_batched
        nd = len(self.chunks)
        idx = np.stack(np.meshgrid(*[np.arange(r.start, r.stop, dtype=np.int64)
                                     for r in ranges], indexing="ij"),
                       axis=-1).reshape(-1, nd)
        n = len(idx)
        raw_size = int(np.prod(self.chunks)) * self.dtype.itemsize
        requested = self._num_workers_arg if num_workers is None else num_workers
        workers = resolve_workers(None if requested is None else max(1, int(requested)),
                                  n, output_bytes=out.nbytes)
        per_task = max(1, min(_ZARR_NATIVE_TASK_BYTES // max(1, raw_size),
                              -(-n // workers)))
        limit = self._max_buffer_bytes if max_buffer_bytes is None else max_buffer_bytes
        workers = max(1, min(workers, limit // (per_task * 2 * raw_size + 65536)))
        if self._sharded:
            plan = self._shard_plan(idx)
        else:
            # The keys _chunk_key builds, for every chunk at once.
            prefix = os.path.join(self._store._root_str, "")
            if self.zarr_format == 3:
                prefix += "c" + self._chunk_key_sep
            parts = [[str(k) for k in r] for r in ranges]
            sep = self._chunk_key_sep
            plan = ([prefix + sep.join(t) for t in itertools.product(*parts)],
                    np.zeros(n, dtype=np.int64), np.full(n, -1, dtype=np.int64), None)
        windows = self._all_windows(idx, bounds, out.shape, per_task, raw_size)
        out2d = out.reshape(-1, out.shape[-1]).view(np.uint8)
        tasks = [(a, min(a + per_task, n)) for a in range(0, n, per_task)]
        run_batched(lambda task: self._batch_task(
                        task, idx, plan, windows, bounds, out, out2d, raw_size,
                        place_decoded),
                    tasks, workers, name="zarr-read")

    def _shard_plan(self, idx):
        """Where every inner chunk of ``idx`` is: ``(paths, offsets,
        lengths, present)``, one entry per chunk.

        Each shard touched has its index read once (and cached, as
        :meth:`_load_chunk_from_shard` caches it). A chunk in a missing
        shard, or marked empty in its shard's index, is not present; the
        per-chunk path fills it.
        """
        n = len(idx)
        per_shard = np.array([s // c for s, c in zip(self._shard_shape, self.chunks)],
                             dtype=np.int64)
        n_inner = int(np.prod(per_shard))
        has_crc = any(c.get("name") == "crc32c" for c in self._shard_index_codecs)
        index_len = n_inner * 16 + (4 if has_crc else 0)
        shard_rows = idx // per_shard
        lin = np.ravel_multi_index(tuple((idx - shard_rows * per_shard).T),
                                   tuple(per_shard.tolist()))
        unique, which = np.unique(shard_rows, axis=0, return_inverse=True)
        which = which.reshape(-1)
        prefix = os.path.join(self._store._root_str, "")
        empty = np.uint64((1 << 64) - 1)
        offsets = np.zeros(n, dtype=np.int64)
        lengths = np.zeros(n, dtype=np.int64)
        present = np.zeros(n, dtype=bool)
        shard_paths = []
        # Chunks grouped by shard: those of shard u are by_shard[edges[u]:edges[u + 1]].
        by_shard = np.argsort(which, kind="stable")
        edges = np.searchsorted(which[by_shard], np.arange(len(unique) + 1))
        for u, row in enumerate(unique.tolist()):
            shard_key = self._chunk_key(tuple(row))
            shard_paths.append(prefix + shard_key)
            try:
                pairs = self._shard_pairs(shard_key, n_inner, has_crc, index_len)
            except (KeyError, FileNotFoundError):
                continue
            mine = by_shard[edges[u]:edges[u + 1]]
            entry = np.asarray(pairs, dtype=np.uint64).reshape(-1, 2)[lin[mine]]
            good = (entry[:, 0] != empty) & (entry[:, 1] != empty)
            mine = mine[good]
            offsets[mine] = entry[good, 0].astype(np.int64)
            lengths[mine] = entry[good, 1].astype(np.int64)
            present[mine] = True
        paths = [shard_paths[u] for u in which.tolist()]
        return paths, offsets, lengths, present

    def _all_windows(self, idx, bounds, out_shape, per_task, raw_size):
        """place_windows rows for every chunk of ``idx``, or None.

        Computed for all chunks at once when each chunk has exactly one
        window, which is when every axis but the last two is chunked by
        one (2-D arrays; OME-Zarr's (t, c, z, y, x) with one plane per
        chunk). The rows assume chunk ``g`` at ``(g % per_task) * raw_size``
        of its task's scratch; a task that skips chunks shifts them.
        """
        chunks = self.chunks
        nd = len(chunks)
        if any(c != 1 for c in chunks[:-2]):
            return None
        itemsize = self.dtype.itemsize
        row_bytes = chunks[-1] * itemsize
        (y0, y1), (x0, x1) = bounds[-2], bounds[-1]
        ch, cw = chunks[-2], chunks[-1]
        cy = idx[:, -2] * ch
        cx = idx[:, -1] * cw
        ly = np.maximum(y0, cy)
        hy = np.minimum(y1, cy + ch)
        lx = np.maximum(x0, cx)
        hx = np.minimum(x1, cx + cw)
        # Output row of the window's first row: the leading axes' position
        # in the region, flattened, then the row within the plane.
        lead = np.zeros(len(idx), dtype=np.int64)
        for axis in range(nd - 2):
            lead = lead * out_shape[axis] + (idx[:, axis] - bounds[axis][0])
        g = np.arange(len(idx), dtype=np.int64)
        windows = np.empty((len(idx), 6), dtype=np.int64)
        windows[:, 0] = (g % per_task) * raw_size + (ly - cy) * row_bytes + (lx - cx) * itemsize
        windows[:, 1] = row_bytes
        windows[:, 2] = hy - ly
        windows[:, 3] = (hx - lx) * itemsize
        windows[:, 4] = lead * out_shape[-2] + (ly - y0)
        windows[:, 5] = (lx - x0) * itemsize
        return windows

    def _batch_task(self, task, idx, plan, windows, bounds, out, out2d, raw_size,
                    place_decoded) -> None:
        """Read, decompress and place chunks ``task[0]:task[1]`` of ``idx``.

        ``plan`` is ``(paths, offsets, lengths, present)`` per chunk (see
        :meth:`_shard_plan`; ``present`` is None when every chunk has a
        file of its own). A chunk the native calls cannot finish (one not
        present, a missing or unreadable file, a frame that does not decode
        to exactly one chunk) is redone on the per-chunk path, which fills,
        or raises the precise error.
        """
        from .codecs import _bytetools
        zstd = _zstd_module()
        state = _batch_thread_state()
        a, b = task
        paths, offsets, lengths, present = plan
        if present is None:
            members = list(range(a, b))
            redo = []
            task_paths = paths[a:b]
            offs = offsets[a:b]
            lens = lengths[a:b]
            need = (b - a) * (raw_size + (raw_size >> 7) + 4096)
        else:
            here = present[a:b]
            keep = np.flatnonzero(here)
            members = (keep + a).tolist()
            redo = (np.flatnonzero(~here) + a).tolist()
            task_paths = [paths[g] for g in members]
            offs = offsets[a:b][keep]
            lens = lengths[a:b][keep]
            need = int(lens.sum())
        m = len(members)
        if m:
            starts = np.empty(m + 1, dtype=np.int64)
            sizes = np.empty(m, dtype=np.int64)
            errs = np.empty(m, dtype=np.int32)
            while True:
                buf = state[0].bytes(max(need, state[0].capacity))
                starts[m] = _bytetools.read_ranges(task_paths, offs, lens, buf, starts,
                                                   sizes, errs)
                if not (sizes == -2).any():
                    break
                need = 2 * len(buf)
            dec = state[1].bytes(m * raw_size)
            got = np.empty(m, dtype=np.int64)
            # A file that failed to read is an empty chunk here (its start is
            # the next one's), so it fails to decode and is redone below.
            zstd.decode_run(buf, dec, np.arange(m + 1, dtype=np.int64) * raw_size,
                            0, m, got, starts)
            ok = (sizes >= 0) & (got == raw_size)
            if windows is not None:
                # Member k decoded at k * raw_size; _all_windows placed chunk g
                # at (g - a) * raw_size, which differs where chunks were skipped.
                placed = np.flatnonzero(ok)
                chosen = np.array(members, dtype=np.int64)[placed]
                rows = windows[chosen]
                rows[:, 0] += (placed - (chosen - a)) * raw_size
            else:
                rows = self._task_windows(idx, members, ok, bounds, out.shape, raw_size)
            if len(rows):
                _bytetools.place_windows(dec, out2d, rows)
            if not ok.all():
                redo.extend(members[k] for k in np.flatnonzero(~ok).tolist())
            del buf, dec
            # The scratch outlives the call, one pair per pool thread: keep
            # what a task of ordinary chunks needs, not one huge chunk's worth.
            for scratch in state:
                if scratch.capacity > _ZARR_SCRATCH_KEEP:
                    scratch.clear()
        if redo:
            redo.sort()
            if self._sharded:
                for g in redo:
                    place_decoded(tuple(idx[g].tolist()))
            else:
                scratch, context = _zstd_thread_state()
                for g in redo:
                    self._place_zstd_chunk(tuple(idx[g].tolist()), bounds, out, out2d,
                                           scratch, context)

    def _task_windows(self, idx, members, ok, bounds, out_shape, raw_size):
        """place_windows rows for one task, chunk by chunk (see _all_windows);
        member ``k`` was decoded at ``k * raw_size``."""
        itemsize = self.dtype.itemsize
        row_bytes = self.chunks[-1] * itemsize
        rows = []
        for k, g in enumerate(members):
            if not ok[k]:
                continue
            base = k * raw_size
            ci = tuple(idx[g].tolist())
            for sy0, sy1, sx0, sx1, dy, dx in self._chunk_windows(ci, bounds, out_shape)[2]:
                rows.append((base + sy0 * row_bytes + sx0 * itemsize, row_bytes,
                             sy1 - sy0, (sx1 - sx0) * itemsize, dy, dx * itemsize))
        return np.array(rows, dtype=np.int64).reshape(-1, 6)

    def read_region(self, region, *, num_workers=None, max_buffer_bytes=None) -> np.ndarray:
        """Read a region given as a tuple of slices or single slice.

        ``region`` is normalized to one slice per array axis; ``None``
        / missing axes default to the full extent. Negative indices
        are NOT supported in this minimal v1.
        """
        # Normalize region → list of (start, stop) per axis.
        if not isinstance(region, tuple):
            region = (region,)
        # Pad with full slices for trailing axes.
        if len(region) < len(self.shape):
            region = region + (slice(None),) * (len(self.shape) - len(region))
        bounds = []
        for axis, s in enumerate(region):
            full = self.shape[axis]
            if isinstance(s, slice):
                start, stop, step = s.indices(full)
                if step != 1:
                    raise NotImplementedError(
                        f"OmeZarrArray: strided slice on axis {axis} "
                        f"not supported (step={step})"
                    )
            elif isinstance(s, int):
                start, stop = s, s + 1
                if start < 0: start += full
                stop = start + 1
            elif s is None:
                start, stop = 0, full
            else:
                # tuple form (start, stop)
                start, stop = int(s[0]), int(s[1])
            start = max(0, start)
            stop = min(full, stop)
            if stop < start:
                stop = start
            bounds.append((start, stop))

        out_shape = tuple(stop - start for start, stop in bounds)
        out = np.empty(out_shape, dtype=self.dtype)

        # Iterate over the chunks that intersect ``bounds`` and
        # paste their data into ``out``.
        ranges = []
        for axis, (start, stop) in enumerate(bounds):
            c = self.chunks[axis]
            i0 = start // c
            i1 = (stop - 1) // c if stop > start else i0 - 1
            ranges.append(range(i0, i1 + 1))

        # Cartesian product without itertools dependency.
        def _iter_indices(rs, prefix=()):
            if not rs:
                yield prefix
                return
            for i in rs[0]:
                yield from _iter_indices(rs[1:], prefix + (i,))

        def place_decoded(chunk_idx):
            chunk = self._load_chunk(chunk_idx)
            # Compute the source slice within the chunk and the
            # destination slice within ``out``.
            src_slices = []
            dst_slices = []
            for axis, ci in enumerate(chunk_idx):
                c = self.chunks[axis]
                chunk_start = ci * c
                chunk_stop = chunk_start + c
                start, stop = bounds[axis]
                s_lo = max(start, chunk_start)
                s_hi = min(stop, chunk_stop)
                src_slices.append(slice(s_lo - chunk_start, s_hi - chunk_start))
                dst_slices.append(slice(s_lo - start, s_hi - start))
            out[tuple(dst_slices)] = chunk[tuple(src_slices)]

        if self._batch_ok() and out.size:
            self._read_batched(ranges, bounds, out, place_decoded,
                               num_workers, max_buffer_bytes)
            return out

        # Plain zstd chunks decompress straight into the output: one native
        # call per chunk instead of decode, frombuffer and a copy, each of
        # which retook the GIL (8 workers: 25 against 12 ms on 256 chunks).
        if self._zstd_window_ok() and out.size:
            out2d = out.reshape(-1, out.shape[-1]).view(np.uint8)

            def place(chunk_idx):
                scratch, context = _zstd_thread_state()
                self._place_zstd_chunk(chunk_idx, bounds, out, out2d, scratch, context)
        else:
            place = place_decoded

        workers = self._num_workers if num_workers is None else max(1, int(num_workers))
        indices = _iter_indices(ranges)
        if workers <= 1:
            for chunk_idx in indices:
                place(chunk_idx)
        else:
            from contextlib import closing
            from .core.io import get_reader_pool
            from .core.pipeline import map_bounded
            raw_size = int(np.prod(self.chunks)) * self.dtype.itemsize
            if self._sharded and not getattr(self._store, "supports_range", False):
                raw_size += int(np.prod(self._shard_shape)) * self.dtype.itemsize
            limit = self._max_buffer_bytes if max_buffer_bytes is None else max_buffer_bytes
            # On local disk one task per chunk does not pay for small
            # chunks: the pipeline's per-task bookkeeping cost more than
            # decoding a 128 KB chunk, and 8 workers were 2.5x slower than
            # a plain pool map of the same work. There, tasks carry
            # consecutive chunks worth about _ZARR_BATCH_BYTES of decoded
            # data, and never so many that fewer tasks than workers remain.
            # Any other store is latency-bound (HTTP, object stores), and
            # each chunk stays its own task so fetches overlap.
            per_task = 1
            if isinstance(self._store, _FsStore):
                n_chunks = 1
                for r in ranges:
                    n_chunks *= len(r)
                per_task = max(1, min(_ZARR_BATCH_BYTES // max(1, raw_size),
                                      -(-n_chunks // workers)))

            def batches():
                batch = []
                for chunk_idx in indices:
                    batch.append(chunk_idx)
                    if len(batch) == per_task:
                        yield batch
                        batch = []
                if batch:
                    yield batch

            def place_batch(batch):
                for chunk_idx in batch:
                    place(chunk_idx)

            with closing(map_bounded(place_batch, batches(), workers,
                                     size=lambda b: len(b) * (3 * raw_size + 65536),
                                     max_bytes=limit, name="zarr-read",
                                     executor=get_reader_pool("zarr"))) as results:
                for _ in results:
                    pass

        return out

    def read(self) -> np.ndarray:
        """Read the entire array. Convenience for small arrays."""
        return self.read_region(tuple(slice(0, n) for n in self.shape))


# ---------------------------------------------------------------------------
# OmeZarrPyramidDataset — group with multiscales metadata
# ---------------------------------------------------------------------------


def _read_group_attributes(store) -> dict:
    """Return the OME attributes block for a Zarr group, regardless
    of zarr_format. v2 stores user attrs in ``.zattrs``; v3 stores them
    inside ``zarr.json`` under ``attributes``.

    ``store`` is any ``__contains__`` + ``__getitem__`` mapping (local
    filesystem store, HTTP store, custom callable store).
    """
    if "zarr.json" in store:
        meta = json.loads(store["zarr.json"].decode("utf-8"))
        if meta.get("node_type") != "group":
            raise ValueError(
                f"OmeZarrPyramidDataset: zarr.json is not a group "
                f"(node_type={meta.get('node_type')!r})"
            )
        return meta.get("attributes", {})
    if ".zattrs" in store:
        return json.loads(store[".zattrs"].decode("utf-8"))
    return {}


def _extract_multiscales(attrs: dict) -> list[dict]:
    """Locate the OME-NGFF ``multiscales`` block in a group's attrs."""
    # NGFF v0.4 (Zarr v2): top-level "multiscales"
    if "multiscales" in attrs:
        return attrs["multiscales"]
    # NGFF v0.5 (Zarr v3): wrapped under "ome"
    ome = attrs.get("ome")
    if isinstance(ome, dict) and "multiscales" in ome:
        return ome["multiscales"]
    raise ValueError(
        "OmeZarrPyramidDataset: no 'multiscales' block in group "
        "attributes (need OME-NGFF v0.4 or v0.5 layout)"
    )


def _level_downscale(
    arrays: list[OmeZarrArray], y_axis: int, x_axis: int,
) -> list[tuple[int, int]]:
    """Compute (y, x) downscale factors relative to level 0."""
    base_y = arrays[0].shape[y_axis]
    base_x = arrays[0].shape[x_axis]
    factors = []
    for arr in arrays:
        h = arr.shape[y_axis]
        w = arr.shape[x_axis]
        factors.append((
            max(1, round(base_y / h)),
            max(1, round(base_x / w)),
        ))
    return factors


class OmeZarrPyramidDataset(PyramidReader):
    """Pyramid view of an OME-NGFF Zarr group.

    Discovers all resolution levels via the group's ``multiscales``
    metadata, opens an :class:`OmeZarrArray` per level, and exposes
    the standard pyramid API.

    Higher-dim arrays (T, C, Z, Y, X) are supported: ``read_region``
    accepts ``y=``/``x=`` and any other axis as ``**axes_indices``
    (single integer per non-spatial axis, defaulting to 0).

    Examples
    --------
    Read the lowest-resolution overview of channel 0::

        with OmeZarrPyramidDataset("/path/to/group.zarr") as p:
            best = p.best_level_for(max_pixels_y=512)
            overview = p.read_region(best, c=0)

    Crop a region from full resolution::

        crop = p.read_region(level=0, y=(1000, 2000), x=(3000, 4000), c=0)
    """

    def __init__(self, path: str | Path | None = None, *,
                 store: Any = None, allow_codecs: Iterable[str] = ()):
        """Open an OME-NGFF Zarr group.

        Parameters
        ----------
        path : path-like or None
            Local filesystem directory. Mutually exclusive with ``store``.
        store : store-like or None
            Any ``__contains__`` / ``__getitem__`` mapping for the
            group root (see :class:`_HttpStore`). Per-level arrays
            inherit the same store family (``_FsStore`` → per-level
            subdirs; ``_HttpStore`` → per-level sub-URLs).
        allow_codecs : iterable of str
            As for :class:`OmeZarrArray`.
        """
        self._allow_codecs = allow_codecs
        if (path is None) == (store is None):
            raise ValueError(
                "OmeZarrPyramidDataset: pass exactly one of path= or store="
            )
        if path is not None:
            self._root = Path(path)
            if not self._root.is_dir():
                raise FileNotFoundError(
                    f"OmeZarrPyramidDataset: not a directory: {self._root}"
                )
            self._store = _FsStore(self._root)
        else:
            self._root = None
            self._store = store
        attrs = _read_group_attributes(self._store)
        multiscales = _extract_multiscales(attrs)
        if not multiscales:
            raise ValueError(
                f"OmeZarrPyramidDataset: empty 'multiscales' in "
                f"{self._root or 'store root'}"
            )
        ms = multiscales[0]  # OME-NGFF allows multiple but ~always 1.
        datasets = ms.get("datasets") or []
        if not datasets:
            raise ValueError(
                f"OmeZarrPyramidDataset: no datasets in multiscales"
            )

        # Identify the y/x axes from the axes metadata (NGFF requires
        # it). Fall back to "last two axes are spatial" if the axes
        # block is absent (older NGFF).
        axes = ms.get("axes")
        if axes:
            # axes is a list of {"name": ..., "type": ...}; spatial
            # types are "space".
            spatial = [
                i for i, a in enumerate(axes)
                if a.get("type") == "space"
            ]
            if len(spatial) >= 2:
                self._y_axis, self._x_axis = spatial[-2], spatial[-1]
            else:
                # Unusual: <2 spatial axes. Fall through.
                self._y_axis = len(axes) - 2
                self._x_axis = len(axes) - 1
        else:
            self._y_axis = -2
            self._x_axis = -1

        self._axes = axes or []
        self._arrays: list[OmeZarrArray] = []
        for ds in datasets:
            rel = ds.get("path")
            if not rel:
                raise ValueError(
                    f"OmeZarrPyramidDataset: dataset entry missing 'path'"
                )
            self._arrays.append(self._open_level(rel))

        # Normalize axis indices (handle negatives).
        n_dims = len(self._arrays[0].shape)
        if self._y_axis < 0:
            self._y_axis += n_dims
        if self._x_axis < 0:
            self._x_axis += n_dims

        factors = _level_downscale(
            self._arrays, self._y_axis, self._x_axis,
        )
        self._levels = [
            PyramidLevel(
                reader=arr,
                downscale=factors[i],
                shape=arr.shape[-2:] if not axes else
                (arr.shape[self._y_axis], arr.shape[self._x_axis]),
                dtype=arr.dtype,
            )
            for i, arr in enumerate(self._arrays)
        ]

    # ----- store-family-aware level opener -----

    def _open_level(self, rel: str) -> "OmeZarrArray":
        """Open a per-level array using the same store family as the
        group. Local groups use ``_FsStore`` rooted at the level's
        subdir; HTTP groups use ``_HttpStore`` rooted at the level's
        sub-URL. Custom stores are handed a *prefixed view* that
        rewrites ``key -> rel/key`` so each level looks like a
        standalone Zarr array."""
        # Zarr paths start at the group, with or without a leading slash.
        rel = name_inside(rel.strip("/") if isinstance(rel, str) else rel,
                          "OmeZarrPyramidDataset")
        if isinstance(self._store, _FsStore):
            return OmeZarrArray(self._store.root / rel,
                                allow_codecs=self._allow_codecs)
        if isinstance(self._store, _HttpStore):
            sub = _HttpStore(
                self._store.base_url + "/" + rel.strip("/"),
                cache_bytes=self._store._cache_max,
                timeout=self._store._timeout,
                headers=self._store._headers,
                opener=self._store._opener,
            )
            return OmeZarrArray(store=sub, allow_codecs=self._allow_codecs)
        # Generic / user-provided: wrap with a prefix view
        parent = self._store
        prefix = rel.strip("/") + "/"

        class _PrefixView:
            __slots__ = ()
            supports_range = getattr(parent, "supports_range", False)
            def __contains__(_self, key):
                return (prefix + key) in parent
            def __getitem__(_self, key):
                return parent[prefix + key]
            def read_range(_self, key, offset, n):
                return parent.read_range(prefix + key, offset, n)
            def size_of(_self, key):
                return parent.size_of(prefix + key)
        return OmeZarrArray(store=_PrefixView(),
                            allow_codecs=self._allow_codecs)

    @classmethod
    def from_http(
        cls,
        url: str,
        *,
        cache_bytes: int = 32 * 1024 * 1024,
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
        allow_codecs: Iterable[str] = (),
    ) -> "OmeZarrPyramidDataset":
        """Open an OME-NGFF pyramid served over HTTP(S).

        Examples
        --------
        >>> p = OmeZarrPyramidDataset.from_http(
        ...     "https://uk1s3.embassy.ebi.ac.uk/idr/zarr/v0.4/idr0062A/6001240.zarr"
        ... )
        >>> p.n_levels
        3
        >>> overview = p.read_region(p.best_level_for(max_pixels_y=200), c=0)
        """
        store = _HttpStore(
            url, cache_bytes=cache_bytes, timeout=timeout,
            headers=headers,
        )
        return cls(store=store, allow_codecs=allow_codecs)

    # ----- ABC contract -----

    @property
    def levels(self) -> list[PyramidLevel]:
        return self._levels

    def close(self) -> None:
        # _FsStore + _HttpStore hold no open fds — nothing to close.
        pass

    # ----- region read with non-spatial axis indexing -----

    def read_region(
        self,
        level: int = 0,
        *,
        y: slice | tuple[int, int] | None = None,
        x: slice | tuple[int, int] | None = None,
        **axes_indices,
    ) -> np.ndarray:
        """Read a (y, x) bbox from one pyramid level.

        Non-spatial axes (t, c, z, ...) are selected via keyword
        arguments matching the axes metadata names. Defaults to 0
        for any axis not given. Returns a 2D array (the y/x bbox
        cropped from the selected (t, c, z) hyperplane).
        """
        L = self._arrays[level]
        full_h = L.shape[self._y_axis]
        full_w = L.shape[self._x_axis]
        y0, y1 = _normalize_axis(y, full_h)
        x0, x1 = _normalize_axis(x, full_w)

        # Build per-axis slices for the underlying array.
        region: list = [slice(0, n) for n in L.shape]
        region[self._y_axis] = slice(y0, y1)
        region[self._x_axis] = slice(x0, x1)
        for i, ax in enumerate(self._axes):
            if i in (self._y_axis, self._x_axis):
                continue
            name = ax.get("name")
            idx = int(axes_indices.get(name, 0))
            region[i] = slice(idx, idx + 1)

        out = L.read_region(tuple(region))
        # Squeeze the non-spatial singleton axes we just selected.
        squeeze_axes = tuple(
            i for i in range(len(L.shape))
            if i not in (self._y_axis, self._x_axis)
        )
        if squeeze_axes:
            out = np.squeeze(out, axis=squeeze_axes)
        return out

    def _read_region(self, level, y0, y1, x0, x1):
        """ABC hook — for OmeZarr we override the public read_region
        because non-spatial axis selection is via kwargs. This stub
        is here so the ABC is satisfied; users should call read_region
        directly."""
        raise NotImplementedError(
            "OmeZarrPyramidDataset.read_region needs non-spatial axis "
            "kwargs (t=, c=, z=, …); call read_region(level, y=, x=, "
            "**axes) directly."
        )


__all__ = ["OmeZarrArray", "OmeZarrPyramidDataset"]
