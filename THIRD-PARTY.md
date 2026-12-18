# Third-party code and licenses

opencodecs itself is BSD-3-Clause (see [LICENSE](LICENSE)). It also
vendors source from other projects, derives some Cython declaration
files from another project, and links against a set of codec libraries
that are bundled into the binary wheels. Each of those retains its own
license. This file is the inventory.

## 0. How this inventory is kept honest

Two checks, because an inventory nobody verifies is just a claim:

    python ci/check_vendor_drift.py check     is our copy still current?
    python ci/check_attribution.py            is any file we ship
                                              actually somebody else's?

The second compares every source file in the repository against another
project's, byte-for-byte first and then by real content similarity, and
cross-checks the Cython `.pxd` and `.pyx` files by content regardless of
filename, since a file renamed between two projects is exactly what a
name-keyed comparison misses.

Run against `cgohlke/imagecodecs` on 2026-09-02, the result was eight
byte-identical files, every one of them a file both projects vendor from
a common upstream (bitshuffle, libspng's `spng.h`, `qoi.h`) and recorded
as such in `3rdparty/VENDOR.toml`. Nothing unexplained. Two earlier
findings had already been dealt with: `3rdparty/cfitsio/ricecomp.h`,
which was byte-identical and is not upstream cfitsio's file, was
rewritten, and `3rdparty/bcdec/bcdec_dds.h`, which was not from bcdec
upstream and was referenced by nothing, was deleted.

The `.pxd` files that prompted the original question resemble their
counterparts at 0.64 to 0.76 similarity, and that is expected and fine:
a `.pxd` transcribes a C header's declarations, so two independent
transcriptions of the same header share the identifiers and their order
because the header fixes both. Verified rather than assumed for
`libuhdr.pxd`, whose enum ordering follows Google's `ultrahdr_api.h`
while declaring a subset of it. `snappy.pxd` and `sz3c.pxd` each carry a
note in the file saying the same thing.

## 1. Source vendored in this repository

Each directory under `3rdparty/` contains the upstream license text
alongside the source.

| Component | Path | Upstream | License |
|---|---|---|---|
| oc_eer | `3rdparty/oc_eer/` | opencodecs authors | MIT (`LICENSE`) |
| bcdec | `3rdparty/bcdec/` | Sergii Kudlai | MIT or public domain, dual (`LICENSE`) |
| bitshuffle | `3rdparty/bitshuffle/` | Kiyoshi Masui | MIT (`LICENSE`) |
| bzip2 | `3rdparty/bzip2/` | Julian Seward | bzip2 license, BSD-style (`LICENSE`) |
| cfitsio (rice, hcompress, plio) | `3rdparty/cfitsio/` | NASA / HEASARC | Permissive NASA notice (`License.txt`) |

The `cfitsio` files track upstream **cfitsio-4.7.0**. `fits_hcompress.c`
is byte-identical to it and `fits_hdecompress.c` differs only in
comments. `pliocomp.c` is taken verbatim from that release, which added
the `srclen` bounds checks. `ricecomp.c` keeps the error-code return
convention an earlier vendoring introduced, since our binding depends
on it, with upstream's buffer-size guard applied on top; its decoders
check every input byte and decode most blocks through a 64-bit bit
buffer (see `docs/rice_bounds.md`). `bzip2` is release 1.0.8,
unmodified.

Re-check these against upstream periodically rather than assuming a
vendored copy is current: both fixes above landed upstream after the
version originally vendored here, and one of them was a crash.
| libspng | `3rdparty/libspng/` | Randy | BSD-2-Clause (`LICENSE`) |
| qoi | `3rdparty/qoi/` | Dominic Szablewski | MIT (`LICENSE`) |
| rgbe | `3rdparty/rgbe/` | Bruce Walter, after Greg Ward | No formal license statement; see the disclaimer at the top of `rgbe.c` and the notes in `rgbe.txt` |

`rgbe` is not ours and is not a single author's work. The chain is Greg
Ward's original scheme, Bruce Walter's 1995 C reference, fixes by Denis
Mentey, then fixes by Christoph Gohlke (buffer overflow and partial-line
handling in `rgbe_stream_gets`, stream instead of FILE, const
qualifiers), then an opencodecs change to the exponent conversion. All
four are credited in the file header, and Gohlke's fixes are the reason
this copy is safe; do not drop them.

There is no newer upstream to move to. The format was frozen in 1991 and
the maintained implementations all descend from the same reference:
OpenImageIO's `hdrinput.cpp` says so in its own header ("Based on source
code that originally came from ... Bruce Walter ... modified very
heavily"), and three.js's RGBELoader is adapted from the same file.

Checked against OpenImageIO, which is the most actively maintained C++
version, rather than assuming. Its RLE validation is check-for-check the
same as ours (scanline width bounds, magic bytes, width match, and
`count == 0 || count > ptr_end - ptr` on both the run and literal
paths). It had two things we lacked, both since addressed:

* Converting the exponent through a compile-time table instead of a
  per-pixel `ldexp`. Adopted, with entry 0 set to zero so the
  nonzero-pixel branch folds away too, which OpenImageIO still pays for.
  The same reasoning applies to the encoder, where OpenImageIO still
  calls `frexpf`.
* Accepting resolution lines other than `-Y H +X W`. Implemented
  independently from the Radiance format rather than ported, so this
  file stays free of OpenImageIO's Apache-2.0 terms. We accept five
  forms to their four, the extra being `+Y H -X W`.

Apache-2.0 is compatible with BSD-3-Clause, so importing their code was
an option; it was not taken because there was nothing to import that we
could not write in twenty lines from the format description, and mixing
would have put a NOTICE requirement and a patent clause on a file that
carries neither.

| oc_giflzw | `3rdparty/oc_giflzw/` | opencodecs authors | MIT (`LICENSE`) |
| oc_tifflzw | `3rdparty/oc_tifflzw/` | opencodecs authors | MIT (`LICENSE`) |

`oc_giflzw`, `oc_tifflzw` and `oc_eer` are original opencodecs work, not
derived from any of the above. `oc_tifflzw` holds both directions of TIFF LZW;
the encoder replaced a vendored excerpt of imagecodecs' `imcd.c` and is
written against TIFF 6.0 section 13.

The `rgbe` files carry no explicit license grant upstream. They are
distributed here in the form they have been circulated in since 1997.
Anyone with better provenance information is invited to open an issue.

## 2. Relationship to imagecodecs

[imagecodecs](https://github.com/cgohlke/imagecodecs) is BSD-3-Clause,
Copyright (c) 2008-2026 Christoph Gohlke. opencodecs began as a fork of
it. No code from it remains: the two vendored `imcd.c` excerpts, the
TIFF LZW encoder and the EER decoder, have both been replaced by our
own implementations.

Nothing in this repository is derived from it. Two `.pxd`
files had been copied from imagecodecs; `libjxl.pxd` has been rewritten
from the libjxl 0.11.2 public headers and now declares only the subset
opencodecs calls, and `libultrahdr.pxd` was unused and has been
deleted. Several `.pxd` files still resemble their imagecodecs
counterparts, because both declare the same upstream C APIs and the
headers fix the names, signatures and enum orderings. Each such file
says so in its own header comment.

The `.pyx` implementations, the pure-Python package and the test suite
are original work. Where a comment says a default or a call sequence
"matches imagecodecs", it documents deliberate behavioral parity so
output is interchangeable, not shared source.

## 3. Codec libraries linked into the binary wheels

`bench/build_codec_libs.sh` builds these from upstream source at the
pinned versions below, and the wheels bundle the resulting shared
libraries. Licenses are as declared by each upstream project at the
pinned tag; the authoritative copy is the license file installed with
each library.

| Library | Version | License |
|---|---|---|
| zlib | 1.4 | zlib |
| zstd | 1.6.0 | BSD-3-Clause or GPL-2.0, dual |
| lz4 | 1.11.1 | BSD-2-Clause (library) |
| snappy | 1.3.1 | BSD-3-Clause |
| brotli | 1.2.1 | MIT |
| giflib | 6.1.3 | MIT |
| libdeflate | 1.27 | MIT |
| ISA-L | 2.32.1 | BSD-3-Clause |
| libpng | 1.6.59 | libpng-2.0 |
| libjpeg-turbo | 3.2.1 | IJG, BSD-3-Clause and zlib |
| libwebp | 1.6.0 | BSD-3-Clause |
| openjpeg | 2.5.4 | BSD-2-Clause |
| OpenJPH | 0.33.0 | BSD-2-Clause |
| mozjpeg | 4.1.5 | IJG and BSD-3-Clause |
| c-blosc2 | 3.9.2 | BSD-3-Clause |
| libaom | 3.15.3 | BSD-2-Clause and AOM patent license |
| dav1d | 1.5.5 | BSD-2-Clause |
| SVT-AV1 | 4.3.0 | BSD-3-Clause and AOM patent license |
| libavif | 1.4.2 | BSD-2-Clause |
| libde265 | 1.1.3 | LGPL-3.0-or-later |
| libheif | 1.23.7 | LGPL-3.0-or-later |
| libultrahdr | 2.0.2 | Apache-2.0 |
| libaec | 1.1.8 | BSD-2-Clause |
| lerc | 4.3.1 | Apache-2.0 |
| zfp | 1.0.1 | BSD-3-Clause |
| SZ3 | 3.4.0 | BSD-3-Clause |
| SPERR | 0.8.5 | Apache-2.0 |
| pcodec | 1.1.0 | Apache-2.0 |
| brunsli | master | MIT |
| CharLS | 2.4.5 | BSD-3-Clause |
| libjxl | 0.13.0 | BSD-3-Clause |

Two notes on this list:

**x265 is not in the published wheels; libaom is.** The build script
enables both by default for local development. The wheel workflow sets
`ENABLE_X265=0`: x265 is GPL-2.0 and is deliberately excluded, so the
Linux wheels decode HEIF (via libde265) but do not encode it. libaom
(BSD-2-Clause with the AOM patent license) is built in, so they encode
AVIF as well as decode it (via dav1d); until 0.7.2 it was left out too
and Linux wheels could not encode AVIF. A wheel built locally with the
defaults contains x265 and is **not** redistributable under BSD-3-Clause
terms.

**libheif and libde265 are LGPL-3.0-or-later.** They are dynamically
linked and bundled unmodified. Redistributing these wheels carries the
LGPL's obligations for those two libraries, including conveying the
license text and permitting relinking against a modified version.
