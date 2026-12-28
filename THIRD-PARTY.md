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

## 3. Codec libraries bundled into the binary wheels

The table was read from the 0.8.0 wheels themselves: the file lists of
all 24, and the version each library reports (or, where it reports none,
the version its package manager shipped on the build date).
`ci/check_wheel_licenses.py` compares every wheel the workflow builds
with it, and fails on a bundled library that has no row here for that
platform.

Two things have changed since. From 0.8.1, LERC is built from source on
every platform, with the patches in `patches/lerc`, and LERC and SPERR
are compiled into our extensions on Linux and macOS. From 0.8.2, x265,
which the macOS and Windows wheels up to 0.8.1 contain, is no longer
built in.

Versions are followed by where the wheel build takes the library from:

* S: built from upstream source by `bench/build_codec_libs.sh` or
  `bench/build_libjxl.sh`, at the version pinned there.
* B: Homebrew. C: conda-forge. Neither is pinned: a wheel gets the
  version current on the day it is built.
* R: added by the wheel repair tool from the build machine.

"Files" gives the names in the wheel without the `lib` prefix, version,
hash, and suffix. A dash means the platform's wheels do not contain it.

| Library | License | Linux | macOS | Windows | Files |
|---|---|---|---|---|---|
| zlib | Zlib | - | - | 1.3.2 C | zlib |
| zstd | BSD-3-Clause or GPL-2.0, dual | 1.6.0 S | 1.6.0 S | 1.6.0 S | zstd |
| xz (liblzma) | 0BSD | 5.8.4 S | 5.8.4 S | 5.8.4 S | lzma |
| lz4 | BSD-2-Clause (library) | 1.11.1 S | 1.11.1 S | 1.11.1 C | lz4 |
| snappy | BSD-3-Clause | 1.3.1 S | 1.3.1 B | 1.3.1 C | snappy |
| brotli | MIT | 1.2.1 S | 1.2.1 B | 1.2.1 S | brotlicommon, brotlidec, brotlienc |
| giflib | MIT | 6.1.3 S | 6.1.3 B | 6.1.3 C | gif, gif-7 |
| libdeflate | MIT | 1.27 S | 1.27 B | 1.27 C | deflate |
| ISA-L | BSD-3-Clause | 2.32.1 S | 2.32.1 B | 2.32.1 C | isal, isa-l |
| libjpeg-turbo | IJG, BSD-3-Clause, and Zlib | 3.2.1 S | 3.2.2 B | 3.2.2 C | jpeg, jpeg8, turbojpeg |
| mozjpeg | IJG, BSD-3-Clause, and Zlib | 4.1.5 S | 4.1.5 S | - | turbojpeg |
| libwebp | BSD-3-Clause | 1.6.0 S | 1.6.0 B | 1.6.0 C | webp, webpdemux, webpmux, sharpyuv |
| OpenJPEG | BSD-2-Clause | 2.5.4 S | 2.5.4 B | 2.5.4 C | openjp2 |
| OpenJPH | BSD-2-Clause | 0.33.0 S | 0.33.0 S | 0.33.0 C | openjph |
| c-blosc2 | BSD-3-Clause | 3.9.2 S | 3.9.2 S | 3.9.2 S | blosc2 |
| libaom | BSD-2-Clause and AOM patent license | 3.15.3 S | 3.15.3 B | 3.15.3 C | aom |
| libvmaf | BSD-2-Clause-Patent | - | 3.2.0 B | - | vmaf |
| dav1d | BSD-2-Clause | 1.5.5 S | 1.5.5 B | 1.5.5 C | dav1d |
| SVT-AV1 | BSD-3-Clause-Clear and AOM patent license | - | - | 4.3.0 C | svtav1enc |
| rav1e | BSD-2-Clause | - | - | 0.8.1 C | rav1e |
| libavif | BSD-2-Clause | 1.4.2 S | 1.4.2 B | 1.4.2 C | avif |
| libheif | LGPL-3.0-or-later | 1.23.7 S | 1.23.7 S | 1.23.7 C | heif |
| libde265 | LGPL-3.0-or-later | 1.1.3 S | 1.1.3 B | 1.1.3 C | de265 |
| libultrahdr | MIT and Apache-2.0 | 2.0.2 S | 2.0.2 B | 2.0.2 C | uhdr |
| libaec | BSD-2-Clause | 1.1.8 S | 1.1.8 S | 1.1.8 C | aec |
| LERC | Apache-2.0 | - | - | 4.3.1 S | lerc |
| zfp | BSD-3-Clause | 1.0.1 S | 1.0.1 S | 1.0.1 S | zfp |
| SZ3 | BSD-3-Clause | 3.4.0 S | 3.4.0 S | 3.4.0 S | sz3c |
| SPERR | Apache-2.0 | - | - | 0.8.5 S | sperr |
| pcodec | Apache-2.0 | 1.1.0 S | 1.1.0 S | 1.1.0 S | cpcodec |
| brunsli | MIT | master S | master S | master S | brunslidec-c, brunslienc-c |
| CharLS | BSD-3-Clause | 2.4.5 S | 2.4.5 B | 2.4.5 C | charls, charls-2-x64 |
| libjxl | BSD-3-Clause | 0.13.0 S | 0.13.0 B | 0.13.0 C | jxl, jxl_cms, jxl_threads |
| Highway | Apache-2.0 or BSD-3-Clause, dual | - | 1.4.0 B | 1.4.0 C | hwy |
| Little CMS | MIT | - | 2.20 B | - | lcms2 |
| libgomp (GCC) | GPL-3.0-or-later with GCC Runtime Library Exception 3.1 | 8.5.0 R | - | - | gomp |
| Microsoft C++ and OpenMP runtimes | Microsoft Visual C++ Redistributable terms | - | - | 14.52 R | msvcp140, vcomp140 |

Some components are compiled into those libraries or into our
extensions, so they do not show as files:

| Component | Inside | License |
|---|---|---|
| jxrlib (libCZI's copy at 75f94a1; conda-forge's 1.1 on Windows) | our `_jpegxr` extension | BSD-2-Clause |
| LERC 4.3.1 | our `_lerc` extension, in the Linux and macOS wheels | Apache-2.0 |
| SPERR 0.8.5 | our `_sperr` extension, in the Linux and macOS wheels | Apache-2.0 |
| zlib-ng 2.3.3, zstd, lz4, and ZFP | c-blosc2 | Zlib, BSD-3-Clause, BSD-2-Clause, and BSD-3-Clause |
| zlib and libspng | libjpeg-turbo's TurboJPEG library | Zlib, BSD-2-Clause, and libpng-2.0 |
| brotli | brunsli | MIT |
| Highway | libjxl, in the Linux wheels | Apache-2.0 or BSD-3-Clause, dual |
| skcms | libjxl, in the Linux and Windows wheels | BSD-3-Clause |
| image_io, with modp_b64 | libultrahdr | Apache-2.0, and BSD-3-Clause |
| libyuv (excerpts) | libavif | BSD-3-Clause |
| libsvm | libvmaf | BSD-3-Clause |
| Rust standard library and crates | rav1e and pcodec | MIT, Apache-2.0, BSD-2-Clause, and Unicode-3.0 |

Licenses are as each upstream project declares them. The wheels carry
this file, the license texts of the components in section 1, and the
ones under `licenses/` (libheif and libde265), but not the license files
of the other libraries in this section; those are in each library's own
source release.

**No wheel after 0.8.1 contains x265.** x265 is GPL-2.0-or-later. The
macOS and Windows wheels up to 0.8.1 bundle it, because Homebrew's
libheif and conda-forge's default one link it. The macOS wheels now
build libheif from source without it, and the Windows ones take
conda-forge's build without it. All wheels decode HEIF, through
libde265, and none has a software encoder for it. A wheel built locally
with the script's defaults contains x265 and is not redistributable
under BSD-3-Clause terms alone.

**libheif and libde265 are LGPL-3.0-or-later.** They are separate shared
libraries, loaded dynamically, with no change to their source; the repair
tools rename the files and rewrite the library names inside them.
Redistributing these wheels carries the LGPL's obligations for those two
libraries, including conveying the license text and permitting relinking
against a modified version. Source for the versions above:

* libheif: <https://github.com/strukturag/libheif/releases/tag/v1.23.7>
* libde265: <https://github.com/strukturag/libde265/releases/tag/v1.1.3>
* x265, only in the macOS and Windows wheels of 0.2.0 to 0.8.1, as the
  library itself reports its version:
  * macOS 0.2.0 to 0.7.2, 4.3:
    <https://github.com/Multicorewareinc/x265/releases/tag/4.3>
  * macOS 0.8.0 and 0.8.1, 4.4:
    <https://github.com/Multicorewareinc/x265/releases/tag/4.4>
  * Windows 0.2.0 to 0.8.1, 3.5:
    <https://bitbucket.org/multicoreware/x265_git/src/3.5/>
