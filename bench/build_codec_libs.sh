#!/usr/bin/env bash
# Build EVERY system C library opencodecs links against, from source, into
# a single prefix. Used by cibuildwheel BEFORE_ALL inside the manylinux
# container (where the dnf/EPEL versions are too old, missing, or both).
# Also useful locally to produce a self-contained tree for benchmarking
# against a known set of versions, or to cache /usr/local in CI.
#
# All-source builds are what imagecodecs ships — it's the only way to
# guarantee the same versions across Linux/Mac/Windows wheels.
#
# Each library is built independently and *idempotently*: if the install
# fingerprint is already present at $PREFIX, that lib is skipped. This
# makes the script cache-friendly: ``actions/cache`` keyed on the script's
# hash gets you a ~30-second warm restore vs a ~25-minute cold rebuild.
#
# ----------------------------------------------------------------------
# Usage
# ----------------------------------------------------------------------
#   bash bench/build_codec_libs.sh                  # builds all into $PREFIX
#   bash bench/build_codec_libs.sh --only=zstd,lz4  # subset
#   bash bench/build_codec_libs.sh --skip=heif      # build everything except
#
# Env vars (with defaults):
#   PREFIX           Install root.  Default: $OPENCODECS_LIBS_PREFIX
#                    or /usr/local on root, ~/.cache/opencodecs/libs else.
#   JOBS             Parallel jobs.  Default: $(nproc).
#   USE_LTO          1 to enable link-time optimization on cmake builds.
#                    Default: 1.
#   MARCH            -march flag.  Default: '' (portable; pass 'native'
#                    for max-speed on the build host only).
#   ENABLE_AOM       Build libaom (for libavif AV1 encode).  Default: 1.
#                    Off-by-default on tiny CI runners — aom is the
#                    single biggest build (~3 min).
#   ENABLE_X265      Build x265 (for libheif HEVC encode).  Default: 1.
#
# ----------------------------------------------------------------------
# Library version pins
# ----------------------------------------------------------------------
# These are bumped together. CI cache invalidates on any change to this
# script, so a single edit cycles the whole stack.

set -euo pipefail

VERSIONS=(
    # Compression / archival (small, fast to build)
    "zlib            1.4"
    "zstd            1.6.0"
    "xz              5.8.4"
    "lz4             1.11.1"
    "snappy          1.3.1"
    "brotli          1.2.1"
    "giflib          6.1.3"
    "libdeflate      1.27"
    # ISA-L: Intel's igzip, the fastest DEFLATE implementation on
    # both x86_64 and aarch64. Despite the name it is not x86-only:
    # upstream ships 20 hand-written AArch64 assembly files and
    # configure.ac recognizes both "aarch64" and macOS's "arm64".
    "isal            2.32.1"

    # Image (small to medium)
    "libpng          1.6.59"
    "libjpeg-turbo   3.2.1"
    "libwebp         1.6.0"
    "openjpeg        2.5.4"
    "openjph         0.33.0"
    "mozjpeg         4.1.5"

    # Container / multi-codec (medium)
    # c-blosc2 3.x changed the library's default parameters, which is why
    # this was once held at 2.23. Our wrapper sets every compression
    # parameter explicitly (codec, level, typesize, threads, block size,
    # split mode, filters), so the defaults no longer reach the stream,
    # and imagecodecs itself now builds 3.x. Homebrew and conda-forge,
    # which the macOS and Windows wheels use, ship 3.9.2 as well.
    "c-blosc2        3.9.2"

    # AV1 / HEVC (largest builds)
    "libaom          3.15.3"
    "dav1d           1.5.5"
    # SVT-AV1: Intel/Netflix AV1 encoder, wired into libavif via
    # AVIF_CODEC_SVT=SYSTEM. Selected per-encode at runtime with the
    # codec= kwarg in _avif.encode; both backends ship in every wheel
    # so the choice needs no rebuild.
    #
    # It is an alternative, NOT a faster one. Benchmarked on Apple
    # Silicon (libavif 1.3.0 + SVT-AV1 3.1.2, 2048x2048 RGB, speed=10):
    # SVT 262 ms / 659 KiB vs libaom 34 ms / 78 KiB. libavif drives SVT
    # in its video configuration ("Only a single picture was passed in,
    # consider setting avif=1") rather than single-image mode, which is
    # the likely cause. Keep libaom as the default until that is fixed
    # upstream or we set the SVT single-image flag ourselves.
    "svtav1          4.3.0"
    "libavif         1.4.2"
    "libde265        1.1.3"
    "x265            4.2"
    "libheif         1.23.7"
    "libultrahdr     2.0.2"

    # Tier 1 scientific compressors (small / medium)
    "libaec          1.1.8"
    "lerc            4.3.1"
    "zfp             1.0.1"
    "SZ3             3.4.0"
    "SPERR           0.8.5"
    "pcodec          1.1.0"
    "brunsli         master"

    # JPEG-LS (CharLS): system package builds are typically -O2 with no
    # vector tuning; imagecodecs bundles a custom build that runs ~2x
    # faster. Same pattern as zfp — source build with -O3 -march=native
    # closes the gap.
    "CharLS          2.4.5"

    "jxrlib          libczi-75f94a1"

    # Marquee codec — delegated to the dedicated script for parity with
    # the per-developer flow (some users only want to source-build libjxl
    # and rely on system libs for the rest).
    "libjxl          v0.13.0"
)

# ----------------------------------------------------------------------
# Argument parsing
# ----------------------------------------------------------------------

ONLY=""
SKIP=""
for arg in "$@"; do
    case "$arg" in
        --only=*)  ONLY="${arg#--only=}" ;;
        --skip=*)  SKIP="${arg#--skip=}" ;;
        --help|-h) sed -n '2,40p' "$0"; exit 0 ;;
        *)         echo "unknown arg: $arg"; exit 2 ;;
    esac
done

want() {
    local name="$1"
    if [ -n "$ONLY" ]; then
        case ",$ONLY," in *",$name,"*) return 0 ;; esac
        return 1
    fi
    if [ -n "$SKIP" ]; then
        case ",$SKIP," in *",$name,"*) return 1 ;; esac
    fi
    return 0
}

# ----------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

# The per-user cache, where setup.py looks (its _user_cache): macOS's
# cache folder, else XDG's.
oc_cache_dir() {
    if [ "$(uname)" = "Darwin" ]; then
        echo "${HOME}/Library/Caches/opencodecs"
    else
        echo "${XDG_CACHE_HOME:-$HOME/.cache}/opencodecs"
    fi
}

# Where zstd, brotli and giflib install: the per-user cache, which setup.py
# links ahead of a distribution's copy, unless OPENCODECS_LIBS_PREFIX names
# an install root (the wheel builds). Then they go there with everything
# else, so the libraries built after them (SZ3 against zstd, libjxl against
# brotli) link the same copy the extensions do, and the wheel bundles one.
own_prefix() {
    if [ -n "${OPENCODECS_LIBS_PREFIX:-}" ]; then
        echo "$OPENCODECS_LIBS_PREFIX"
    else
        echo "$(oc_cache_dir)/$1"
    fi
}

# Apple Silicon tuning for the libraries built -O3 into their own cache
# prefix. By CPU, not by operating system: clang rejects -mcpu=apple-m1
# for an Intel Mac.
APPLE_SILICON_CFLAGS=""
if [ "$(uname)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    APPLE_SILICON_CFLAGS="-mcpu=apple-m1"
fi

if [ -n "${OPENCODECS_LIBS_PREFIX:-}" ]; then
    PREFIX="$OPENCODECS_LIBS_PREFIX"
elif [ "$(id -u)" = "0" ]; then
    PREFIX="/usr/local"
else
    PREFIX="$(oc_cache_dir)/libs"
fi

JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
USE_LTO="${USE_LTO:-1}"
MARCH="${MARCH:-}"
ENABLE_AOM="${ENABLE_AOM:-1}"
ENABLE_X265="${ENABLE_X265:-1}"

# Build dirs OFF the source tree so SMB/NFS mounts don't break ninja.
WORKDIR="${OPENCODECS_LIBS_WORKDIR:-${TMPDIR:-/tmp}/opencodecs-libs-build}"
mkdir -p "$PREFIX" "$WORKDIR"

# Make freshly-installed libs visible to dependent builds (libheif needs
# libde265/x265 already installed; libavif needs libaom; etc.).
export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig:$PREFIX/lib64/pkgconfig:${PKG_CONFIG_PATH:-}"
export CMAKE_PREFIX_PATH="$PREFIX:${CMAKE_PREFIX_PATH:-}"
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        # Windows / MSVC: do NOT export GCC/clang-style -L/-Wl,-rpath
        # in LDFLAGS or -I in CPPFLAGS. CMake on Windows picks up those
        # env vars and passes them through to link.exe (via vs_link_dll),
        # which can't parse them and crashes with STATUS_ACCESS_VIOLATION
        # (exit code 3221225477) when linking SHARED libs.
        # CMAKE_PREFIX_PATH alone is enough — find_package() and the
        # generic header/lib probe walk PREFIX correctly without
        # POSIX-style flag scaffolding.
        ;;
    *)
        export CPPFLAGS="-I$PREFIX/include ${CPPFLAGS:-}"
        export LDFLAGS="-L$PREFIX/lib -L$PREFIX/lib64 -Wl,-rpath,$PREFIX/lib -Wl,-rpath,$PREFIX/lib64 ${LDFLAGS:-}"
        # If we are building inside a conda environment, that env's lib
        # directory has to be on the RUNPATH too, not just the include
        # path. CMake finds a dependency there at configure time, links
        # against it, and then -- with only $PREFIX on the RUNPATH --
        # the loader falls back to whatever the system has under the
        # same soname. libultrahdr built against conda's libjpeg-turbo
        # 3.2.0 and ran against Ubuntu's 2.1.5, which refuses the
        # lossless SOF3 JPEG that uhdr.encode_native(lossless=True)
        # writes; the build succeeded and the mismatch only surfaced as
        # an opaque decode error much later.
        if [ -n "${CONDA_PREFIX:-}" ] && [ -d "$CONDA_PREFIX/lib" ]; then
            export LDFLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib $LDFLAGS"
        fi
        ;;
esac
if [ "$(uname)" = "Linux" ]; then
    export LD_LIBRARY_PATH="$PREFIX/lib:$PREFIX/lib64:${LD_LIBRARY_PATH:-}"
fi

# Common compile flags — portable by default; opt-in via MARCH=native.
COMMON_CFLAGS="-O3 -DNDEBUG"
case "$(uname -s)" in
    # cl and clang-cl read -O2 as /O2 and ignore -O3 (clang-cl warns, and
    # zlib-ng, which c-blosc2 fetches, makes that warning an error). The
    # dash spelling, because MSYS bash rewrites /O2 into a path.
    MINGW*|MSYS*|CYGWIN*) COMMON_CFLAGS="-O2 -DNDEBUG" ;;
esac
[ -n "$MARCH" ] && COMMON_CFLAGS="$COMMON_CFLAGS -march=$MARCH -mtune=$MARCH"
export CFLAGS="$COMMON_CFLAGS ${CFLAGS:-}"
export CXXFLAGS="$COMMON_CFLAGS ${CXXFLAGS:-}"

CMAKE_COMMON=(
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_PREFIX="$PREFIX"
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DBUILD_SHARED_LIBS=ON
    # cmake 4.x dropped support for old policies (CMP0025 etc.) used by
    # x265's pre-3.5 CMakeLists. This baseline is a no-op for projects
    # already declaring cmake_minimum_required >= 3.5.
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5
)
[ "$USE_LTO" = "1" ] && CMAKE_COMMON+=(-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON)
# Windows note: this script picks the Ninja generator (preferred) or
# falls back to Make. On Windows, CMake's compiler auto-detection
# scans PATH — so the **caller must source vcvars64.bat first** to
# put cl.exe + the MSVC INCLUDE/LIB env in scope. Otherwise CMake
# picks whichever compiler is first on PATH (often conda's gcc),
# producing gnu-format import libraries that MSVC link.exe can't
# consume from cibuildwheel later. The Visual Studio generator
# self-discovers MSVC without vcvars but trips SZ3's multi-config
# install bug; Ninja-with-vcvars is the working combination.
# macOS ships bash 3.2, where "${EMPTY_ARRAY[@]}" under set -u aborts with
# "unbound variable". Every CMAKE_GEN expansion below uses the
# ${A[@]+"${A[@]}"} form for that reason; do not simplify it back.
if command -v ninja >/dev/null 2>&1; then
    CMAKE_GEN=(-G Ninja)
    BUILD_TOOL=(ninja -j"$JOBS")
    INSTALL_TOOL=(ninja install)
else
    CMAKE_GEN=()
    BUILD_TOOL=(make -j"$JOBS")
    INSTALL_TOOL=(make install)
fi

# Cache fingerprint per lib — if the file exists at $PREFIX/.opencodecs/<name>
# AND its content matches the requested version, we skip the rebuild.
#
# Marker format (two lines):
#   <version>
#   <install_dir>      # optional; recipes that install OUTSIDE $PREFIX
#                      # (e.g. lerc/mozjpeg/sperr/brunsli land in
#                      # ~/.cache/opencodecs/<lib>) pass it so is_built
#                      # can verify the actual install survived.
#
# Why the install_dir line exists: CI caches $PREFIX (= /cibw-jxl-prefix
# inside cibuildwheel's manylinux container), so the marker file survives
# across runs. But per-user-cache install dirs (~/.cache/opencodecs/<lib>)
# are NOT cached. Without the install-dir check, a cache hit would short-
# circuit the recipe with "already built" while the actual library is
# gone — and setup.py's header probe silently drops the extension,
# producing wheels missing _lerc / _mozjpeg.
HASHDIR="$PREFIX/.opencodecs"
mkdir -p "$HASHDIR"

is_built() {
    local name="$1" version="$2"
    local marker="$HASHDIR/$name"
    [ -f "$marker" ] || return 1
    local recorded_version recorded_dir
    recorded_version="$(sed -n '1p' "$marker" 2>/dev/null || true)"
    recorded_dir="$(sed -n '2p' "$marker" 2>/dev/null || true)"
    [ "$recorded_version" = "$version" ] || return 1
    # If recipe recorded its install dir, verify it's still on disk.
    if [ -n "$recorded_dir" ] && [ ! -d "$recorded_dir" ]; then
        return 1
    fi
    return 0
}

mark_built() {
    local name="$1" version="$2" install_dir="${3:-}"
    if [ -n "$install_dir" ]; then
        printf '%s\n%s\n' "$version" "$install_dir" > "$HASHDIR/$name"
    else
        printf '%s\n' "$version" > "$HASHDIR/$name"
    fi
}

# apply_patches <name> <src>: applies patches/<name>/*.patch to <src> in
# lexicographic order. fetch_tar keeps an extracted tree across runs, so
# each patch leaves a marker and is not applied twice.
apply_patches() {
    local p dir="$REPO/patches/$1" src="$2"
    for p in "$dir"/*.patch; do
        [ -e "$p" ] || continue
        [ -f "$src/.applied-$(basename "$p")" ] && continue
        echo "    applying $(basename "$p")" >&2
        patch -p1 -d "$src" < "$p" >&2
        touch "$src/.applied-$(basename "$p")"
    done
}

# ----------------------------------------------------------------------
# Per-library build helpers
# ----------------------------------------------------------------------

fetch_tar() {
    # fetch_tar <name> <version> <url> <strip>
    # Returns the source dir on stdout — keep ALL diagnostics on stderr
    # so callers can use `src=$(fetch_tar ...)` cleanly. Earlier version
    # printed "fetch <url>" to stdout which then poisoned cmake's
    # source-dir argument.
    #
    # Use a sentinel file (.fetched) rather than mere directory existence
    # to signal a complete extract: an interrupted ``curl | tar -xz`` (CI
    # job killed, ssh disconnected, disk full mid-extract) leaves an
    # empty/partial dir on disk, and a naive ``[ ! -d "$src" ]`` check
    # would then skip the fetch on the next run — leading to confusing
    # "Cargo.toml not found" / "CMakeLists.txt missing" errors when the
    # caller cd's into the empty dir.
    local name="$1" version="$2" url="$3" strip="${4:-1}"
    local src="$WORKDIR/$name-$version"
    if [ ! -f "$src/.fetched" ]; then
        # Outer retry loop catches "200 OK with partial/empty body" cases
        # that curl --retry can't see — most famously gitlab.dkrz.de
        # (libaec's only upstream), which routinely closes connections
        # mid-stream with a clean HTTP 200. curl --retry-all-errors
        # would help but is curl 7.71+ and cibuildwheel's manylinux_2_28
        # base (AlmaLinux 8) ships curl 7.61. So we DIY: extract, check
        # for empty dir, sleep, retry. 4 attempts × 8 s back-off keeps
        # a permanent outage from burning the runner forever.
        local attempt=0 max_attempts=4
        while [ $attempt -lt $max_attempts ]; do
            attempt=$((attempt + 1))
            rm -rf "$src"
            mkdir -p "$src"
            if [ $attempt -eq 1 ]; then
                echo "    fetch  $url" >&2
            else
                echo "    fetch  $url  (attempt $attempt/$max_attempts)" >&2
                sleep $((attempt * 4))
            fi
            # --retry covers 5xx/408/429/timeouts on curl 7.52+;
            # --max-time 300 caps a single stuck attempt at 5 min.
            curl --retry 5 --retry-delay 4 --retry-connrefused \
                 --max-time 300 -fsSL "$url" \
                 | tar -xz --strip-components="$strip" -C "$src" \
                 || true
            if [ -n "$(ls -A "$src" 2>/dev/null)" ]; then
                touch "$src/.fetched"
                break
            fi
            echo "    fetch_tar: $url produced empty dir (attempt $attempt)" >&2
        done
        if [ ! -f "$src/.fetched" ]; then
            echo "fetch_tar: $url failed after $max_attempts attempts" >&2
            rm -rf "$src"
            return 1
        fi
    fi
    echo "$src"
}

cmake_build() {
    # cmake_build <src> [cmake_args...]
    local src="$1"; shift
    local build="$src/_build"
    rm -rf "$build"
    mkdir -p "$build"
    ( cd "$build" && cmake ${CMAKE_GEN[@]+"${CMAKE_GEN[@]}"} "${CMAKE_COMMON[@]}" "$@" "$src" \
      && "${BUILD_TOOL[@]}" && "${INSTALL_TOOL[@]}" )
}

autotools_build() {
    # autotools_build <src> [configure_args...]
    local src="$1"; shift
    ( cd "$src" \
      && ./configure --prefix="$PREFIX" --enable-shared --disable-static "$@" \
      && make -j"$JOBS" && make install )
}

# ---- zlib ---------------------------------------------------------------
build_zlib() {
    local v="$(get_version zlib)"
    is_built zlib "$v" && { echo "  zlib $v already built"; return; }
    echo "==> zlib $v"
    local src
    src=$(fetch_tar zlib "$v" "https://zlib.net/zlib-$v.tar.gz")
    autotools_build "$src"
    mark_built zlib "$v"
}

# ---- zstd ---------------------------------------------------------------
# Install into the per-lib cache (`_OC_USER_CACHE/zstd`) with `-O3 + LTO`
# so the wrapper picks it up via setup.py's absolute-dylib link. zstd's
# Makefile build is preferred over CMake because it picks up the
# upstream-tuned flags (`-fomit-frame-pointer`, etc.). Patches the
# dylib install_name to `@rpath/` so the loader can resolve it after
# we copy the .so off the SMB mount.
build_zstd() {
    local v="$(get_version zstd)"
    is_built zstd "$v" && { echo "  zstd $v already built"; return; }
    echo "==> zstd $v"
    local src
    src=$(fetch_tar zstd "$v" "https://github.com/facebook/zstd/releases/download/v$v/zstd-$v.tar.gz")
    local zstd_prefix
    zstd_prefix="$(own_prefix zstd)"
    # CFLAGS replaces the Makefile's own, so -fPIC has to be here: without it
    # the LTO link of the shared library fails on Linux (macOS code is
    # position-independent anyway).
    local cflags="-O3 -DNDEBUG -fPIC -fomit-frame-pointer -flto $APPLE_SILICON_CFLAGS"
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*)
            # No make on the Windows runner: zstd's CMake build, with
            # clang-cl. Measured against imagecodecs on a 4-core Windows
            # laptop, 32 MB level-3 decode ran at 0.96x with conda-forge's
            # build, 0.95x with MSVC from this source, and 1.15x with
            # clang-cl (zstd 1.5.7 the same: 1.00x and 1.17x).
            windows_clang_cl
            cmake_build "$src/build/cmake" ${CLANG_CL_ARGS[@]+"${CLANG_CL_ARGS[@]}"} \
                -DZSTD_BUILD_SHARED=ON -DZSTD_BUILD_STATIC=OFF \
                -DZSTD_BUILD_PROGRAMS=OFF -DZSTD_BUILD_TESTS=OFF
            mark_built zstd "$v"
            return
            ;;
    esac
    ( cd "$src/lib" && make clean >/dev/null 2>&1 || true \
        && make -j"$JOBS" CFLAGS="$cflags" libzstd \
        && make PREFIX="$zstd_prefix" install )
    if [ "$(uname)" = "Darwin" ]; then
        install_name_tool -id @rpath/libzstd.1.dylib \
            "$zstd_prefix/lib/libzstd.${v}.dylib"
    fi
    mark_built zstd "$v" "$zstd_prefix"
}

# ---- lz4 ----------------------------------------------------------------
build_lz4() {
    local v="$(get_version lz4)"
    is_built lz4 "$v" && { echo "  lz4 $v already built"; return; }
    echo "==> lz4 $v"
    local src
    src=$(fetch_tar lz4 "$v" "https://github.com/lz4/lz4/releases/download/v$v/lz4-$v.tar.gz")
    cmake_build "$src/build/cmake" -DBUILD_SHARED_LIBS=ON -DBUILD_STATIC_LIBS=OFF
    mark_built lz4 "$v"
}

# ---- snappy -------------------------------------------------------------
# Built here rather than taken from the distribution: AlmaLinux 8 (the
# manylinux_2_28 base) ships snappy 1.1.8, which predates the compression
# levels snappy 1.2 added, so level= could not work in the Linux wheels.
build_snappy() {
    local v="$(get_version snappy)"
    is_built snappy "$v" && { echo "  snappy $v already built"; return; }
    echo "==> snappy $v"
    local src
    src=$(fetch_tar snappy "$v" "https://github.com/google/snappy/archive/refs/tags/$v.tar.gz")
    cmake_build "$src" -DBUILD_SHARED_LIBS=ON -DSNAPPY_BUILD_TESTS=OFF \
        -DSNAPPY_BUILD_BENCHMARKS=OFF -DSNAPPY_INSTALL=ON
    mark_built snappy "$v"
}

# ---- brotli -------------------------------------------------------------
# Same pattern as zstd above: per-lib cache prefix, -O3, and LTO. 1.2.1 is
# the first release with the fix for CVE-2026-111497 (an out-of-bounds
# write in the decoder); 1.1.1 and 1.0.10 carry the same fix.
build_giflib() {
    # giflib 6.x (imagecodecs builds 6.1.3). 6.x changed only EGifSpew and
    # the E_GIF_ERR values, neither of which we call, and 6.1.3 fixes a
    # double free on malicious input. Homebrew builds with -O2 portable
    # flags; we want -O3 + LTO on the same source to close the encode
    # gap vs imagecodecs. OFLAGS goes on the make command line: the
    # Makefile assigns its own, which overrides one from the environment.
    # Only the library targets are built: on Linux `all` also builds the
    # documentation, which needs ImageMagick. No -fvisibility=hidden:
    # giflib marks no exports, so it would hide the whole API.
    local v="$(get_version giflib)"
    is_built giflib "$v" && { echo "  giflib $v already built"; return; }
    echo "==> giflib $v"
    local src
    src=$(fetch_tar giflib "$v" \
        "https://sourceforge.net/projects/giflib/files/giflib-$v.tar.gz/download")
    local prefix
    prefix="$(own_prefix giflib)"
    local oflags="-O3 -DNDEBUG -fomit-frame-pointer -flto $APPLE_SILICON_CFLAGS"
    local so=libgif.so
    [ "$(uname)" = "Darwin" ] && so=libgif.dylib
    ( cd "$src" && make clean >/dev/null 2>&1 || true \
        && make -j"$JOBS" OFLAGS="$oflags" "$so" libgif.a \
        && make OFLAGS="$oflags" PREFIX="$prefix" install-include install-lib )
    if [ "$(uname)" = "Darwin" ]; then
        install_name_tool -id @rpath/libgif.7.dylib \
            "$prefix/lib/libgif.7.2.0.dylib"
    fi
    mark_built giflib "$v" "$prefix"
}

build_brotli() {
    local v="$(get_version brotli)"
    is_built brotli "$v" && { echo "  brotli $v already built"; return; }
    echo "==> brotli $v"
    local src
    src=$(fetch_tar brotli "$v" "https://github.com/google/brotli/archive/refs/tags/v$v.tar.gz")
    local brotli_prefix
    brotli_prefix="$(own_prefix brotli)"
    local cflags="-O3 -DNDEBUG $APPLE_SILICON_CFLAGS"
    # Windows builds brotli with clang-cl: measured against imagecodecs on
    # a 4-core Windows laptop, level-4 decode of 32 MB ran at 0.85x with
    # conda-forge's build, 0.86x with MSVC from this source, and 1.06x
    # with clang-cl; encode 0.97x, 0.98x, and 1.06x. The flags below
    # replace CMake's Release ones, and cl and clang-cl ignore -O3, which
    # would leave the library unoptimized: there, the Release flags in
    # the dash spelling (see COMMON_CFLAGS). CLANG_CL_ARGS comes last so
    # its LTO=OFF wins.
    windows_clang_cl
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*) cflags="-O2 -Ob2 -DNDEBUG" ;;
    esac
    local build="$src/_build"
    rm -rf "$build"
    mkdir -p "$build"
    ( cd "$build" && cmake ${CMAKE_GEN[@]+"${CMAKE_GEN[@]}"} \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS_RELEASE="$cflags" \
        -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON \
        -DBUILD_SHARED_LIBS=ON \
        -DBROTLI_DISABLE_TESTS=ON \
        -DCMAKE_INSTALL_PREFIX="$brotli_prefix" \
        ${CLANG_CL_ARGS[@]+"${CLANG_CL_ARGS[@]}"} \
        "$src" \
      && "${BUILD_TOOL[@]}" && "${INSTALL_TOOL[@]}" )
    mark_built brotli "$v" "$brotli_prefix"
}

# ---- ISA-L (Intel igzip; fastest DEFLATE on x86_64 AND aarch64) --------
build_isal() {
    local v="$(get_version isal)"
    is_built isal "$v" && { echo "  isal $v already built"; return; }
    echo "==> isal $v"
    local src
    src=$(fetch_tar isal "$v" "https://github.com/intel/isa-l/archive/refs/tags/v$v.tar.gz")
    # x86_64 assembles with nasm; aarch64 uses gas and needs none.
    if [ "$(uname -m)" = "x86_64" ] && ! command -v nasm >/dev/null 2>&1; then
        echo "  isal: nasm not found, skipping (x86_64 needs it)"
        return
    fi
    cmake_build "$src" -DBUILD_SHARED_LIBS=ON
    mark_built isal "$v"
}

# ---- libdeflate ---------------------------------------------------------
build_libdeflate() {
    local v="$(get_version libdeflate)"
    is_built libdeflate "$v" && { echo "  libdeflate $v already built"; return; }
    echo "==> libdeflate $v"
    local src
    src=$(fetch_tar libdeflate "$v" "https://github.com/ebiggers/libdeflate/archive/refs/tags/v$v.tar.gz")
    cmake_build "$src" -DLIBDEFLATE_BUILD_GZIP=OFF
    mark_built libdeflate "$v"
}

# ---- MozJPEG (libjpeg-turbo fork; ~10-15% smaller JPEGs) ---------------
# Installs into a dedicated "keg-style" subdir so its libturbojpeg /
# libjpeg don't collide with the libjpeg-turbo 3.x install at $PREFIX
# (both share the same .so/.dll/.lib names). setup.py's mozjpeg probe
# expects exactly this keg-style layout.
build_mozjpeg() {
    local v="$(get_version mozjpeg)"
    is_built mozjpeg "$v" && { echo "  mozjpeg $v already built"; return; }
    echo "==> mozjpeg $v"
    local src
    src=$(fetch_tar mozjpeg "$v" \
        "https://github.com/mozilla/mozjpeg/archive/refs/tags/v$v.tar.gz")
    local mozjpeg_prefix
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*)
            # Beside the rest, where setup.py probes the Windows prefix.
            mozjpeg_prefix="${PREFIX}/mozjpeg"
            ;;
        *)
            mozjpeg_prefix="$(oc_cache_dir)/mozjpeg"
            ;;
    esac
    install -d "$mozjpeg_prefix"
    local build="$src/_build"
    rm -rf "$build"
    mkdir -p "$build"
    ( cd "$build" \
      && cmake ${CMAKE_GEN[@]+"${CMAKE_GEN[@]}"} "${CMAKE_COMMON[@]}" \
          -DCMAKE_INSTALL_PREFIX="$mozjpeg_prefix" \
          -DENABLE_STATIC=OFF -DENABLE_SHARED=ON \
          -DWITH_TURBOJPEG=ON -DWITH_JPEG8=ON \
          -DPNG_SUPPORTED=OFF \
          "$src" \
      && "${BUILD_TOOL[@]}" && "${INSTALL_TOOL[@]}" )
    mark_built mozjpeg "$v" "$mozjpeg_prefix"
}

# ---- libpng (depends on zlib) ------------------------------------------
build_libpng() {
    local v="$(get_version libpng)"
    is_built libpng "$v" && { echo "  libpng $v already built"; return; }
    echo "==> libpng $v"
    local src
    src=$(fetch_tar libpng "$v" "https://download.sourceforge.net/libpng/libpng-$v.tar.gz")
    cmake_build "$src" -DPNG_TESTS=OFF -DPNG_TOOLS=OFF -DPNG_STATIC=OFF
    mark_built libpng "$v"
}

# ---- libjpeg-turbo (TJv3 — required for opencodecs._jpeg) -------------
build_libjpeg_turbo() {
    local v="$(get_version libjpeg-turbo)"
    is_built libjpeg-turbo "$v" && { echo "  libjpeg-turbo $v already built"; return; }
    echo "==> libjpeg-turbo $v"
    if ! command -v nasm >/dev/null 2>&1 && ! command -v yasm >/dev/null 2>&1; then
        echo "    NOTE: nasm/yasm not found — libjpeg-turbo will skip SIMD."
    fi
    local src
    src=$(fetch_tar libjpeg-turbo "$v" "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/$v/libjpeg-turbo-$v.tar.gz")
    cmake_build "$src" -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON -DWITH_JAVA=OFF
    mark_built libjpeg-turbo "$v"
}

# ---- libwebp (depends on libpng, libjpeg) -------------------------------
build_libwebp() {
    local v="$(get_version libwebp)"
    is_built libwebp "$v" && { echo "  libwebp $v already built"; return; }
    echo "==> libwebp $v"
    local src
    src=$(fetch_tar libwebp "$v" "https://github.com/webmproject/libwebp/archive/refs/tags/v$v.tar.gz")
    cmake_build "$src" -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF \
        -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_GIF2WEBP=OFF \
        -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF \
        -DWEBP_BUILD_WEBPMUX=OFF -DBUILD_SHARED_LIBS=ON
    mark_built libwebp "$v"
}

# ---- openjpeg (jpeg2000) ------------------------------------------------
build_openjpeg() {
    local v="$(get_version openjpeg)"
    is_built openjpeg "$v" && { echo "  openjpeg $v already built"; return; }
    echo "==> openjpeg $v"
    local src
    src=$(fetch_tar openjpeg "$v" "https://github.com/uclouvain/openjpeg/archive/refs/tags/v$v.tar.gz")
    cmake_build "$src" -DBUILD_TESTING=OFF -DBUILD_CODEC=OFF
    mark_built openjpeg "$v"
}

# ---- openjph (htj2k) ----------------------------------------------------
# Built from source rather than taken from the system so that htj2k
# actually ships in the wheels (it previously did not: setup.py only
# looked for an installed libopenjph, which CI does not have), and so
# that patches/openjph/*.patch has something to apply to.
build_openjph() {
    local v="$(get_version openjph)"
    is_built openjph "$v" && { echo "  openjph $v already built"; return; }
    echo "==> openjph $v"
    local src
    src=$(fetch_tar openjph "$v" "https://github.com/aous72/OpenJPH/archive/refs/tags/$v.tar.gz")

    apply_patches openjph "$src"

    # OJPH_ENABLE_TIFF_SUPPORT pulls in libtiff for their CLI tools,
    # which we do not build; the library itself does not need it.
    cmake_build "$src" -DOJPH_ENABLE_TIFF_SUPPORT=OFF -DBUILD_TESTING=OFF
    mark_built openjph "$v"
}

# ---- c-blosc2 (depends on zstd, lz4) -----------------------------------
build_c_blosc2() {
    local v="$(get_version c-blosc2)"
    # The marker names the patch below, so that an install from before it is
    # built again.
    local built="$v without dynamic plugins"
    is_built c-blosc2 "$built" && { echo "  c-blosc2 $v already built"; return; }
    echo "==> c-blosc2 $v"
    local src
    src=$(fetch_tar c-blosc2 "$v" "https://github.com/Blosc/c-blosc2/archive/refs/tags/v$v.tar.gz")
    # Takes out the plugin loader, through which a chunk's header can make
    # the library run code from the current directory.
    # ci/check_wheel_contents.py checks that no wheel has it.
    apply_patches c-blosc2 "$src"
    # Use the bundled zstd / lz4 sources instead of system libs. On Linux
    # the system libzstd.a ships as non-PIC, which breaks c-blosc2's
    # shared-library link with "relocation R_X86_64_PC32 against symbol
    # ... can not be used when making a shared object; recompile with
    # -fPIC". Even when system zstd is PIC, the bundled zstd is what
    # imagecodecs's wheel ships against and what we match for wire-format
    # parity, so there's no upside to preferring external here.
    # Windows builds it with clang-cl: measured against imagecodecs on a
    # 4-core Windows laptop, zstd level-5 shuffled decode ran at 0.85x
    # with conda-forge's build (on conda-forge's zstd), 0.92x with MSVC
    # from this source, and 0.95x with clang-cl; encode 0.96x, 0.98x, and
    # 1.01x; B2ND encode 0.97x, 0.99x, and 1.11x.
    windows_clang_cl
    cmake_build "$src" -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_FUZZERS=OFF \
        -DBUILD_EXAMPLES=OFF -DPREFER_EXTERNAL_ZSTD=OFF -DPREFER_EXTERNAL_LZ4=OFF \
        -DCMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP=ON \
        ${CLANG_CL_ARGS[@]+"${CLANG_CL_ARGS[@]}"}
    mark_built c-blosc2 "$built"
}

# ---- libaom (slowest single build; AV1 encoder for libavif) ------------
build_libaom() {
    local v="$(get_version libaom)"
    [ "$ENABLE_AOM" = "1" ] || { echo "  libaom: ENABLE_AOM=0, skipping"; return; }
    is_built libaom "$v" && { echo "  libaom $v already built"; return; }
    echo "==> libaom $v (slow — ~3 min)"
    local src
    src=$(fetch_tar libaom "$v" "https://storage.googleapis.com/aom-releases/libaom-$v.tar.gz")
    cmake_build "$src" -DENABLE_TESTS=OFF -DENABLE_DOCS=OFF -DENABLE_TOOLS=OFF \
        -DENABLE_EXAMPLES=OFF -DCONFIG_RUNTIME_CPU_DETECT=1
    mark_built libaom "$v"
}

# ---- dav1d (AV1 decoder; faster than libaom decode) --------------------
build_dav1d() {
    local v="$(get_version dav1d)"
    is_built dav1d "$v" && { echo "  dav1d $v already built"; return; }
    if ! command -v meson >/dev/null 2>&1; then
        echo "  dav1d: meson not found — skipping (libavif will use libaom decode)"
        return
    fi
    echo "==> dav1d $v"
    local src build
    src=$(fetch_tar dav1d "$v" "https://code.videolan.org/videolan/dav1d/-/archive/$v/dav1d-$v.tar.gz")
    build="$src/_build"
    rm -rf "$build"
    meson setup "$build" "$src" --prefix="$PREFIX" --buildtype=release \
        --default-library=shared
    ninja -C "$build" install
    mark_built dav1d "$v"
}

# ---- libavif (AV1 image; depends on libaom + dav1d) --------------------
# ---- SVT-AV1 (Intel/Netflix AV1 encoder; ~3x faster than libaom) -------
build_svtav1() {
    local v="$(get_version svtav1)"
    is_built svtav1 "$v" && { echo "  svtav1 $v already built"; return; }
    echo "==> svtav1 $v (medium — ~2 min)"
    local src
    src=$(fetch_tar svtav1 "$v" "https://gitlab.com/AOMediaCodec/SVT-AV1/-/archive/v$v/SVT-AV1-v$v.tar.gz")
    # SVT-AV1's CMake adds /MD on MSVC by default; the encoder build
    # itself is plain C99 + arch-tuned intrinsics. ENABLE_DEC=0 because
    # we only ever use SVT as an ENCODER (dav1d is faster on decode).
    cmake_build "$src" -DBUILD_DEC=OFF -DBUILD_SHARED_LIBS=ON \
                       -DENABLE_AVX512=ON
    mark_built svtav1 "$v"
}

build_libavif() {
    local v="$(get_version libavif)"
    # The marker records the encoder too: a libavif built without libaom
    # must not count as built once ENABLE_AOM turns on, or it keeps
    # answering "No codec available" to every encode.
    local tag="$v"
    [ "$ENABLE_AOM" = "1" ] && tag="$v+aom"
    is_built libavif "$tag" && { echo "  libavif $tag already built"; return; }
    echo "==> libavif $v"
    local src
    src=$(fetch_tar libavif "$v" "https://github.com/AOMediaCodec/libavif/archive/refs/tags/v$v.tar.gz")
    local args=(-DAVIF_BUILD_TESTS=OFF -DAVIF_BUILD_APPS=OFF
                -DAVIF_LIBYUV=OFF)
    [ "$ENABLE_AOM" = "1" ] && args+=(-DAVIF_CODEC_AOM=SYSTEM)
    if [ -f "$PREFIX/lib/pkgconfig/dav1d.pc" ] || [ -f "$PREFIX/lib64/pkgconfig/dav1d.pc" ]; then
        args+=(-DAVIF_CODEC_DAV1D=SYSTEM)
    fi
    # Wire SVT-AV1 in as an alternative encoder backend. libavif at
    # runtime exposes both via AVIF_CODEC_SVT for the encoder choice;
    # our _avif.encode passes the right enum based on the codec= kwarg.
    if [ -f "$PREFIX/lib/pkgconfig/SvtAv1Enc.pc" ] || [ -f "$PREFIX/lib64/pkgconfig/SvtAv1Enc.pc" ]; then
        args+=(-DAVIF_CODEC_SVT=SYSTEM)
    fi
    cmake_build "$src" "${args[@]}"
    mark_built libavif "$tag"
}

# ---- libde265 (HEVC decoder for libheif) -------------------------------
build_libde265() {
    local v="$(get_version libde265)"
    is_built libde265 "$v" && { echo "  libde265 $v already built"; return; }
    echo "==> libde265 $v"
    local src
    src=$(fetch_tar libde265 "$v" "https://github.com/strukturag/libde265/releases/download/v$v/libde265-$v.tar.gz")
    cmake_build "$src" -DENABLE_DECODER=ON -DENABLE_ENCODER=OFF
    mark_built libde265 "$v"
}

# ---- x265 (HEVC encoder for libheif — large C++ build) -----------------
build_x265() {
    local v="$(get_version x265)"
    [ "$ENABLE_X265" = "1" ] || { echo "  x265: ENABLE_X265=0, skipping"; return; }
    is_built x265 "$v" && { echo "  x265 $v already built"; return; }
    echo "==> x265 $v (slow — ~2 min)"
    local src
    src=$(fetch_tar x265 "$v" "https://bitbucket.org/multicoreware/x265_git/downloads/x265_$v.tar.gz")
    cmake_build "$src/source" -DENABLE_CLI=OFF -DENABLE_SHARED=ON
    mark_built x265 "$v"
}

# ---- libultrahdr (Google's gainmap JPEG; depends on libjpeg-turbo) ------
build_libultrahdr() {
    local v="$(get_version libultrahdr)"
    is_built libultrahdr "$v" && { echo "  libultrahdr $v already built"; return; }
    echo "==> libultrahdr $v"
    local src
    src=$(fetch_tar libultrahdr "$v" "https://github.com/google/libultrahdr/archive/refs/tags/v$v.tar.gz")
    # Through 1.4.0 this applied five upstream fixes we carried as patches
    # (GCC 15 cstdint, applyGainMap's CLIP3 argument order, ICC headers on
    # big-endian hosts, ...). 2.0.2 contains all five, so there is
    # nothing left to patch. HEIF/AVIF output, new in 2.0, is off: we use
    # the JPEG path only, and on it would make libuhdr depend on libheif.
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*)
            # libultrahdr's CMakeLists.txt gates the install() rules on
            # `NOT WIN32` (see CMakeLists.txt around line 470 in v1.4.0),
            # so `ninja install` fails with "unknown target 'install'"
            # on Windows even when the build itself succeeds. Configure
            # + build only, then copy the artifacts into $PREFIX manually
            # — same pattern as brunsli's Windows install branch above.
            local build="$src/_build"
            rm -rf "$build"
            mkdir -p "$build"
            ( cd "$build" && cmake ${CMAKE_GEN[@]+"${CMAKE_GEN[@]}"} "${CMAKE_COMMON[@]}" \
                -DUHDR_BUILD_DEPS=OFF \
                -DUHDR_BUILD_EXAMPLES=OFF \
                -DUHDR_BUILD_TESTS=OFF \
                -DUHDR_BUILD_FUZZERS=OFF \
                -DUHDR_BUILD_BENCHMARK=OFF \
                -DUHDR_ENABLE_HEIF=OFF \
                "$src" \
              && "${BUILD_TOOL[@]}" )
            # MSVC ninja drops uhdr.dll + uhdr.lib alongside the build
            # objects in _build/. Header lives in src/ultrahdr_api.h.
            install -d "$PREFIX/include" "$PREFIX/lib" "$PREFIX/bin"
            cp -v "$src/ultrahdr_api.h" "$PREFIX/include/"
            cp -v "$build/uhdr.dll" "$PREFIX/bin/"
            cp -v "$build/uhdr.lib" "$PREFIX/lib/"
            # Loud post-check fails the build if any expected file is
            # missing — better to fail here than to silently produce a
            # wheel without _uhdr.
            ls "$PREFIX/include/ultrahdr_api.h" \
               "$PREFIX/bin/uhdr.dll" \
               "$PREFIX/lib/uhdr.lib" >&2
            ;;
        *)
            cmake_build "$src" \
                -DUHDR_BUILD_DEPS=OFF \
                -DUHDR_BUILD_EXAMPLES=OFF \
                -DUHDR_BUILD_TESTS=OFF \
                -DUHDR_BUILD_FUZZERS=OFF \
                -DUHDR_BUILD_BENCHMARK=OFF \
                -DUHDR_ENABLE_HEIF=OFF
            ;;
    esac
    mark_built libultrahdr "$v"
}

# ---- libheif (HEIC/HEIF; depends on x265 for encode, libde265 for decode) -
build_libheif() {
    local v="$(get_version libheif)"
    # As for libavif, the marker records the encoder, so a libheif built
    # with x265 does not count as built once ENABLE_X265 is 0. The bare
    # version is what older builds wrote, and they could link x265 without
    # asking for it, so neither setting accepts it.
    local tag="$v-nox265"
    [ "$ENABLE_X265" = "1" ] && tag="$v+x265"
    is_built libheif "$tag" && { echo "  libheif $tag already built"; return; }
    echo "==> libheif $tag"
    local src
    src=$(fetch_tar libheif "$v" "https://github.com/strukturag/libheif/releases/download/v$v/libheif-$v.tar.gz")
    # x265 and x264 (both GPL-2.0-or-later) are ON by default in libheif's
    # CMake, which links any copy it finds, Homebrew's included: leaving
    # -DWITH_X265 out is not enough to keep it out. The codecs we do want,
    # libde265 and libaom, are found through pkg-config.
    local args=(-DBUILD_TESTING=OFF -DWITH_GDK_PIXBUF=OFF
                -DWITH_EXAMPLES=OFF
                -DWITH_X264=OFF -DWITH_OpenH264_DECODER=OFF)
    if [ "$ENABLE_X265" = "1" ]; then
        args+=(-DWITH_X265=ON)
    else
        args+=(-DWITH_X265=OFF)
    fi
    cmake_build "$src" "${args[@]}"
    mark_built libheif "$tag"
}

# ---- libaec (CCSDS adaptive entropy coding) ----------------------------
# ---- xz (liblzma), for the native lzma decoder --------------------------
# On Windows, where the other libraries build with MSVC, a few build with
# clang-cl because MSVC's code is much slower for them (see build_xz,
# build_zfp, build_brotli, build_zstd, and build_c_blosc2). GitHub's Windows runners ship LLVM. This sets CLANG_CL_ARGS
# to the CMake arguments that select clang-cl, or leaves it empty off
# Windows or without LLVM. Without LTO: clang-cl objects with LTO need
# LLVM's lld-link, and CMake would link them with MSVC's link.exe.
windows_clang_cl() {
    CLANG_CL_ARGS=()
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*)
            # With .exe, as a Windows path: CMake rejects the bare
            # /c/.../clang-cl that bash's command -v gives.
            local clangcl
            clangcl="$(command -v clang-cl.exe || true)"
            if [ -z "$clangcl" ] && [ -x "/c/Program Files/LLVM/bin/clang-cl.exe" ]; then
                clangcl="/c/Program Files/LLVM/bin/clang-cl.exe"
            fi
            if [ -n "$clangcl" ]; then
                clangcl="$(cygpath -m "$clangcl")"
                CLANG_CL_ARGS=(-DCMAKE_C_COMPILER="$clangcl" -DCMAKE_CXX_COMPILER="$clangcl"
                               -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF)
            fi
            ;;
    esac
}

# Python's lzma module links whatever liblzma the interpreter was built
# with: xz 5.2.5 in the python.org Windows build, where decode ran at 0.82x
# imagecodecs' speed (which links 5.8.4), and 5.2 in AlmaLinux 8. Only the
# library is built: no command-line tools, scripts, translations or docs.
# All three wheels build it, Windows into the conda prefix with the other
# source-built libraries.
build_xz() {
    local v="$(get_version xz)"
    is_built xz "$v" && { echo "  xz $v already built"; return; }
    echo "==> xz $v"
    local src
    src=$(fetch_tar xz "$v" "https://github.com/tukaani-project/xz/releases/download/v$v/xz-$v.tar.gz")
    # xz's x86-64 range decoder is GNU inline assembly, compiled only by
    # GCC and Clang; MSVC gets the C fallback. Measured on Windows against
    # imagecodecs: 0.94x with an MSVC build, 1.4x with a clang-cl build.
    windows_clang_cl
    cmake_build "$src" ${CLANG_CL_ARGS[@]+"${CLANG_CL_ARGS[@]}"} -DXZ_NLS=OFF -DXZ_DOC=OFF \
        -DXZ_TOOL_XZ=OFF -DXZ_TOOL_XZDEC=OFF -DXZ_TOOL_LZMADEC=OFF \
        -DXZ_TOOL_LZMAINFO=OFF -DXZ_TOOL_SCRIPTS=OFF
    mark_built xz "$v"
}

build_libaec() {
    local v="$(get_version libaec)"
    is_built libaec "$v" && { echo "  libaec $v already built"; return; }
    echo "==> libaec $v"
    local src
    # libaec releases use a YYYYMMDD-tagged tarball on its gitlab; the
    # GitHub mirror has clean version tags.
    # DKRZ migrated libaec's anonymous-download path: gitlab.dkrz.de
    # now redirects unauthenticated requests to /users/sign_in (caught
    # while debugging the v0.1.6 wheel build — 4 retries × empty body
    # each). The official mirror is now at
    # github.com/Deutsches-Klimarechenzentrum/libaec; GitHub's CDN
    # actually serves the tarballs reliably.
    src=$(fetch_tar libaec "$v" "https://github.com/Deutsches-Klimarechenzentrum/libaec/archive/refs/tags/v$v.tar.gz")
    cmake_build "$src" -DBUILD_TESTING=OFF
    mark_built libaec "$v"
}

# ---- jxrlib (JPEG XR, for CZI compression 4) ---------------------------
# Microsoft's reference codec, BSD-2, from the copy ZEISS maintains inside
# libCZI (Src/JxrDecode/jxrlib, which libCZI's REUSE metadata licenses
# BSD-2-Clause, Microsoft). libCZI reworked its decoder (bit reader, byte
# swaps and rotates through compiler builtins, many hot paths); built with
# the same flags, it decodes a 2048 x 1504 slide tile about 11% faster
# than the upstream 2019.10.9 release on x86-64 Linux, where no choice of
# flags for upstream (-O2, -O3, LTO, -march=native) came within 10% of
# aicspylibczi, which uses this copy. libCZI has no release tags, so the
# commit is pinned. Its functions carry a libCZIjxrlib_ prefix; the shim
# handles both spellings (jpegxr_shim.c). libCZI builds the sources with
# CMake into its own library, so the two static libraries are compiled
# here, position-independent (they link into the _jpegxr extension,
# nothing to bundle). The headers keep their tree, since they include each
# other by relative path, behind a flat JXRGlue.h for setup.py's probe.
# Linux and macOS only: Windows wheels take jxrlib from conda-forge.
LIBCZI_JXR_COMMIT=75f94a14e8a7a7c6df8abc78cfa35b105d3e8ac6
build_jxrlib() {
    local v="$(get_version jxrlib)"
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*)
            echo "  jxrlib: Windows takes it from conda-forge, skipping"; return ;;
    esac
    # "patched": an install from before patches/jxrlib is built again.
    is_built jxrlib "$v patched" && { echo "  jxrlib $v already built"; return; }
    echo "==> jxrlib $v (libCZI $LIBCZI_JXR_COMMIT)"
    local root
    root=$(fetch_tar libczi "$LIBCZI_JXR_COMMIT" \
        "https://github.com/ZEISS/libczi/archive/$LIBCZI_JXR_COMMIT.tar.gz")
    apply_patches jxrlib "$root"
    local src="$root/Src/JxrDecode/jxrlib"
    local build="$root/_jxrbuild"
    rm -rf "$build"
    mkdir -p "$build"
    # What libCZI's CMake finds by probing, decided by the preprocessor
    # here so one header serves every compiler and architecture.
    cat > "$build/JxrDecode_Config.h" <<'CONFIG'
#pragma once
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define JXRDECODE_ISBIGENDIANHOST 1
#else
#define JXRDECODE_ISBIGENDIANHOST 0
#endif
#define JXRDECODE_SIGBUS_ON_UNALIGNEDINTEGERS 0
/* libCZI includes glibc's <byteswap.h> for this; elsewhere (macOS) the
   portable shift form is used, which compilers turn into a byte swap. */
#if defined(__has_include)
#if __has_include(<byteswap.h>)
#define JXRDECODE_HAS_BUILTIN_BSWAP32 1
#endif
#endif
#ifndef JXRDECODE_HAS_BUILTIN_BSWAP32
#define JXRDECODE_HAS_BUILTIN_BSWAP32 0
#endif
#define JXRDECODE_HAS_BYTESWAP_IN_STDLIB 0
#define JXRDECODE_HAS_BSWAP_LONG_IN_SYS_ENDIAN 0
#define JXRDECODE_HAS_ROTL_WITH_INTRIN_H 0
#if defined(__has_builtin)
#if __has_builtin(__builtin_rotateleft32)
#define JXRDECODE_HAS_ROTATELEFT32_INTRINSIC 1
#endif
#endif
#ifndef JXRDECODE_HAS_ROTATELEFT32_INTRINSIC
#define JXRDECODE_HAS_ROTATELEFT32_INTRINSIC 0
#endif
#if !JXRDECODE_HAS_ROTATELEFT32_INTRINSIC && (defined(__x86_64__) || defined(__i386__))
#define JXRDECODE_HAS_ROTL_WITH_X86INTRIN_H 1
#else
#define JXRDECODE_HAS_ROTL_WITH_X86INTRIN_H 0
#endif
CONFIG
    local cc="${CC:-cc}"
    local cflags="-I$build -I$src -I$src/common/include -I$src/image/sys -I$src/jxrgluelib"
    cflags+=" -D__ANSI__ -DDISABLE_PERF_MEASUREMENT -w -fPIC"
    # -O3 with link-time optimization and NDEBUG: one 2048 x 1504 slide tile
    # decoded in 43.5 ms at -O2, 39.4 at -O3, 37.7 with LTO and 35.2 with
    # NDEBUG too (upstream jxrlib, 20-core Mac, 2026-10-02). libCZI builds
    # jxrlib in CMake Release mode, which defines NDEBUG. gcc needs fat LTO
    # objects so the archive still links where the final link is not LTO.
    cflags+=" -DNDEBUG -O3 -flto"
    if [ "$(uname -s)" = "Linux" ]; then cflags+=" -ffat-lto-objects"; fi
    local core="common/src/log.c
        image/decode/decode.c image/decode/segdec.c image/decode/strdec.c
        image/decode/strInvTransform.c image/decode/strPredQuantDec.c
        image/decode/postprocess.c image/decode/JXRTranscode.c
        image/encode/strenc.c image/encode/encode.c image/encode/segenc.c
        image/encode/strFwdTransform.c image/encode/strPredQuantEnc.c
        image/sys/strcodec.c image/sys/strTransform.c image/sys/image.c
        image/sys/adapthuff.c image/sys/strPredQuant.c"
    local glue="jxrgluelib/JXRGlue.c jxrgluelib/JXRGlueJxr.c
        jxrgluelib/JXRMeta.c jxrgluelib/JXRGluePFC.c"
    local f objs=() gobjs=()
    for f in $core; do
        "$cc" $cflags -c "$src/$f" -o "$build/${f//\//_}.o"
        objs+=("$build/${f//\//_}.o")
    done
    for f in $glue; do
        "$cc" $cflags -c "$src/$f" -o "$build/${f//\//_}.o"
        gobjs+=("$build/${f//\//_}.o")
    done
    install -d "$PREFIX/lib"
    rm -f "$PREFIX/lib/libjpegxr.a" "$PREFIX/lib/libjxrglue.a"
    ar rcs "$PREFIX/lib/libjpegxr.a" "${objs[@]}"
    ar rcs "$PREFIX/lib/libjxrglue.a" "${gobjs[@]}"
    # A previous upstream install left flat headers that would shadow these.
    rm -rf "$PREFIX/include/jxrlib"
    install -d "$PREFIX/include/jxrlib/jxrgluelib" \
        "$PREFIX/include/jxrlib/common/include" "$PREFIX/include/jxrlib/image/sys"
    install -m 644 "$src/jxrgluelib/"*.h "$PREFIX/include/jxrlib/jxrgluelib/"
    install -m 644 "$src/common/include/"*.h "$PREFIX/include/jxrlib/common/include/"
    install -m 644 "$src/image/sys/"*.h "$PREFIX/include/jxrlib/image/sys/"
    printf '#include "jxrgluelib/JXRGlue.h"\n' > "$PREFIX/include/jxrlib/JXRGlue.h"
    mark_built jxrlib "$v patched"
}

# ---- lerc (Esri Limited Error Raster Compression) ----------------------
build_lerc() {
    local v="$(get_version lerc)"
    # "-static": a cache that holds the shared build of this version is stale;
    # "-p2": so is one built before patches/lerc/0002.
    is_built lerc "$v-static-p2" && { echo "  lerc $v already built"; return; }
    echo "==> lerc $v"
    local src
    src=$(fetch_tar lerc "$v" "https://github.com/Esri/lerc/archive/refs/tags/v$v.tar.gz")
    apply_patches lerc "$src"
    # Build with -O3 + LTO into a per-lib cache subdir the setup.py
    # probe (`_OC_USER_CACHE/lerc`) will pick up, or into
    # OPENCODECS_LIBS_PREFIX when that names an install root, like the
    # other own_prefix libraries (it used to go to the cache regardless).
    # Homebrew's libLerc is built -O2 portable and benches 15% slower on
    # decode.
    #
    # Static, with hidden symbols, for _lerc to link in. A shared libLerc
    # exports the template members of its C++ class as weak symbols, and
    # macOS lets every libLerc in the process share the first one loaded.
    # Next to the LERC 4.0 of an older imagecodecs, this 4.x wrote damaged
    # blobs or crashed. No LTO: its objects would tie the archive to one
    # compiler. (The linker prefers a shared library left by an earlier build.)
    # ``set -u`` is on at script scope, so source defaults for any
    # var we may not have set yet.
    local prev_prefix="${CMAKE_INSTALL_PREFIX:-}"
    local prev_cflags="${CMAKE_C_FLAGS_RELEASE_OVERRIDE:-}"
    local lerc_prefix cflags="-O3 -DNDEBUG" shared=OFF
    lerc_prefix="$(own_prefix lerc)"
    # Windows: a DLL, as for SPERR, which replaces conda-forge's Lerc.dll
    # (that one lacks patches/lerc). cl ignores -O3 (see COMMON_CFLAGS).
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*) cflags="-O2 -Ob2 -DNDEBUG" shared=ON ;;
    esac
    local build="$src/_build"
    rm -rf "$build"
    mkdir -p "$build"
    ( cd "$build" && cmake ${CMAKE_GEN[@]+"${CMAKE_GEN[@]}"} \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS_RELEASE="$cflags" \
        -DCMAKE_CXX_FLAGS_RELEASE="$cflags" \
        -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL \
        -DCMAKE_POLICY_DEFAULT_CMP0091=NEW \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCMAKE_CXX_VISIBILITY_PRESET=hidden \
        -DCMAKE_VISIBILITY_INLINES_HIDDEN=ON \
        -DBUILD_SHARED_LIBS="$shared" \
        -DLERC_BUILD_TESTING=OFF \
        -DCMAKE_INSTALL_PREFIX="$lerc_prefix" \
        "$src" \
      && "${BUILD_TOOL[@]}" && "${INSTALL_TOOL[@]}" )
    rm -f "$lerc_prefix"/lib*/libLerc*.dylib "$lerc_prefix"/lib*/libLerc.so*
    mark_built lerc "$v-static-p2" "$lerc_prefix"
}

# ---- zfp (lossy float compression) -------------------------------------
build_zfp() {
    local v="$(get_version zfp)"
    is_built zfp "$v" && { echo "  zfp $v already built"; return; }
    echo "==> zfp $v"
    local src
    src=$(fetch_tar zfp "$v" "https://github.com/LLNL/zfp/archive/refs/tags/$v.tar.gz")
    # Windows builds zfp with clang-cl: measured against imagecodecs on a
    # 4-core Windows laptop, a 2048 x 2048 float32 reversible encode ran
    # at 0.70x with conda-forge's build, 0.71x with MSVC from this source,
    # and 1.25x with clang-cl (fixed rate 8: 0.76x, 0.78x, 1.08x), with
    # the same output. No OpenMP: opencodecs never selects zfp's OpenMP
    # execution policy (it threads fixed-rate streams itself), and the
    # OpenMP build would make the wheel ship an OpenMP runtime.
    windows_clang_cl
    cmake_build "$src" ${CLANG_CL_ARGS[@]+"${CLANG_CL_ARGS[@]}"} -DZFP_WITH_OPENMP=OFF \
        -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DBUILD_UTILITIES=OFF
    mark_built zfp "$v"
}

# ---- SZ3 (error-bounded lossy scientific) ------------------------------
build_SZ3() {
    local v="$(get_version SZ3)"
    is_built SZ3 "$v" && { echo "  SZ3 $v already built"; return; }
    echo "==> SZ3 $v"
    local src
    src=$(fetch_tar SZ3 "$v" "https://github.com/szcompressor/SZ3/archive/refs/tags/v$v.tar.gz")
    # 0001 forces the per-point lambdas inline: Apple clang 17 (Xcode 16)
    # called them out of line and compressed about 30% slower.
    apply_patches SZ3 "$src"
    # SZ3 ships with bundled zstd; force external to share the zstd we
    # already built earlier in this script. SZ3 looks for it with a plain
    # find_library, which without a hint finds Homebrew's zstd before the
    # per-user cache prefix zstd installs into on macOS: the wheel then
    # bundled two libzstd copies, ours for _zstd and brew's for SZ3.
    # Where zstd has its own prefix (macOS without OPENCODECS_LIBS_PREFIX)
    # SZ3 also needs that lib directory on its installed rpath, or
    # @rpath/libzstd does not resolve and delocate rejects the wheel.
    # CMake adds it while linking but deletes it on install unless it is
    # in CMAKE_INSTALL_RPATH.
    local zstd_prefix rpath=()
    zstd_prefix="$(own_prefix zstd)"
    if [ "$zstd_prefix" != "$PREFIX" ]; then
        rpath=(-DCMAKE_INSTALL_RPATH="$zstd_prefix/lib")
    fi
    cmake_build "$src" -DBUILD_SZ3_TESTS=OFF -DSZ3_USE_BUNDLED_ZSTD=OFF \
        -DCMAKE_PREFIX_PATH="$zstd_prefix" ${rpath[@]+"${rpath[@]}"}
    mark_built SZ3 "$v"
}

# ---- SPERR (wavelet-based scientific compressor) ----------------------
build_SPERR() {
    local v="$(get_version SPERR)"
    # The suffix makes a cache stale that holds the shared build of this
    # version, or one with AVX2 (see below).
    is_built SPERR "$v-static-baseline" && { echo "  SPERR $v already built"; return; }
    echo "==> SPERR $v"
    local src
    src=$(fetch_tar SPERR "$v" \
        "https://github.com/NCAR/SPERR/archive/refs/tags/v$v.tar.gz")
    apply_patches SPERR "$src"
    # ENABLE_AVX2=OFF: on x86 SPERR compiles everything with -mavx2 -mfma
    # by default and does not ask the processor, so an older one stops at an
    # illegal instruction.
    #
    # USE_OMP=OFF for portable wheels. macOS clang lacks an OpenMP
    # runtime by default (find_package(OpenMP) fails without libomp),
    # and MSVC's OpenMP 2.0 impl rejects SPERR's ``size_t`` loop
    # indices (C3016 errors on sperr_helper.cpp). OpenMP only
    # parallelizes a handful of preprocessing loops; correctness is
    # unaffected. Local builds wanting it can pass --extra-cmake-args.
    #
    # BUILD_UNIT_TESTS=OFF — SPERR's unit tests use ``std::iota``
    # without including <numeric>. GCC/Clang transitively pull it in
    # via other STL headers; MSVC doesn't (sperr_helper_unit_test.cpp
    # line 257: ``error C2039: 'iota': is not a member of 'std'``).
    # We don't need the tests anyway — just the library + headers.
    #
    # On Windows the same pattern as brunsli applies: SPERR's C-API
    # header (SPERR_C_API.h) has no __declspec(dllexport), so the
    # SHARED build produces SPERR.dll with no exports and no import
    # SPERR.lib. Pass WINDOWS_EXPORT_ALL_SYMBOLS=ON for the .lib +
    # CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF to dodge the MSVC
    # /LTCG + /DEF + SHARED link.exe crash (STATUS_ACCESS_VIOLATION).
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*)
            # SPERR's src/CMakeLists.txt line 55 unconditionally
            # force-enables IPO/LTO per-target:
            #   set_property(TARGET SPERR PROPERTY
            #       INTERPROCEDURAL_OPTIMIZATION TRUE)
            # This overrides our global
            # -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF flag, so
            # MSVC compiles SPERR.dll's objects with /GL and link.exe
            # gets /LTCG + /DEF (from WINDOWS_EXPORT_ALL_SYMBOLS),
            # which crashes (STATUS_ACCESS_VIOLATION). Patch the
            # override out on Windows only — Linux/macOS keep IPO
            # for the perf they were tuned for.
            # Match the indented line: `    set_property(TARGET SPERR
            # PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)`. Earlier
            # exact-match sed missed the 4-space indent. Use a lenient
            # any-content pattern; verified on a Windows VM (MSVC 14.44 — same
            # version as CI): after patch, no IPO line remains and
            # ninja produces both SPERR.dll + SPERR.lib cleanly.
            sed -i \
                's|.*INTERPROCEDURAL_OPTIMIZATION TRUE.*|    # Patched: IPO disabled for Windows MSVC + WINDOWS_EXPORT_ALL_SYMBOLS|' \
                "$src/src/CMakeLists.txt"
            # Belt + suspenders: also override CMAKE_INTERPROCEDURAL_OPTIMIZATION
            # globally. CMAKE_COMMON sets it ON via USE_LTO=1 default; that
            # would still enable IPO on SPERR even with the per-target
            # override sed'd out.
            cmake_build "$src" \
                -DBUILD_CLI_UTILITIES=OFF \
                -DBUILD_UNIT_TESTS=OFF \
                -DUSE_OMP=OFF \
                -DENABLE_AVX2=OFF \
                -DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON \
                -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
            ;;
        *)
            # Static, with hidden symbols, for _sperr to link in. A shared
            # libSPERR exports the template members and vtables of its C++
            # classes as weak symbols, and macOS lets every libSPERR in the
            # process share the first one loaded. With the 0.8.4 of an older
            # imagecodecs and this 0.8.5, whichever came second crashed.
            # (These arguments follow CMAKE_COMMON's, so they win. The
            # linker prefers a shared library left by an earlier build.)
            cmake_build "$src" \
                -DBUILD_CLI_UTILITIES=OFF \
                -DBUILD_UNIT_TESTS=OFF \
                -DUSE_OMP=OFF \
                -DENABLE_AVX2=OFF \
                -DBUILD_SHARED_LIBS=OFF \
                -DCMAKE_CXX_VISIBILITY_PRESET=hidden \
                -DCMAKE_VISIBILITY_INLINES_HIDDEN=ON
            rm -f "$PREFIX"/lib*/libSPERR*.dylib "$PREFIX"/lib*/libSPERR.so*
            ;;
    esac
    mark_built SPERR "$v-static-baseline"
}

# ---- CharLS (JPEG-LS reference impl) ----------------------------------
build_CharLS() {
    local v="$(get_version CharLS)"
    is_built CharLS "$v" && { echo "  CharLS $v already built"; return; }
    echo "==> CharLS $v"
    local src
    src=$(fetch_tar CharLS "$v" \
        "https://github.com/team-charls/charls/archive/refs/tags/$v.tar.gz")
    # CharLS ships unit tests + a CLI binary by default; we just want
    # the shared library. CHARLS_INSTALL=ON puts the .so + headers
    # under PREFIX (the install layout downstream codecs probe for).
    cmake_build "$src" \
        -DCHARLS_BUILD_TESTS=OFF \
        -DCHARLS_BUILD_FUZZ_TEST=OFF \
        -DCHARLS_BUILD_SAMPLES=OFF \
        -DCHARLS_INSTALL=ON
    mark_built CharLS "$v"
}

# ---- Brunsli (lossless JPEG transcoder) -------------------------------
# Brunsli's top-level CMake pulls in vintage googletest; modern CMake
# refuses it without an explicit policy floor.
build_brunsli() {
    local v="$(get_version brunsli)"
    is_built brunsli "$v" && { echo "  brunsli $v already built"; return; }
    echo "==> brunsli $v"
    local src
    # Brunsli has no release tags; tar of the master branch is the
    # supported source.
    src=$(fetch_tar brunsli "$v" \
        "https://github.com/google/brunsli/archive/refs/heads/$v.tar.gz")
    # CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON tells CMake to enumerate
    # every symbol from the SHARED target's object files, synthesize
    # a .def, and pass /DEF to link.exe so an import .lib gets
    # generated alongside the .dll. Without it brunsli's C-API DLLs
    # have zero exports (the headers don't use __declspec(dllexport))
    # and no .lib materializes, leaving every downstream consumer
    # unable to link. No-op on Linux/macOS (Unix ELF/Mach-O export
    # all symbols by default). Locally validated on a Windows host
    # (MSVC 14.41, Ninja, vcvars-sourced): produces brunsli{dec,enc}-c.lib
    # in artifacts/ alongside the .dlls.
    #
    # CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF on Windows — MSVC 14.44's
    # link.exe crashes with STATUS_ACCESS_VIOLATION (exit code
    # 3221225477) when combining /LTCG with /DEF (from
    # WINDOWS_EXPORT_ALL_SYMBOLS) on brunsli's SHARED target. Local
    # local builds with MSVC 14.41 succeed because we didn't
    # enable LTO there; the failure is specific to the LTO+def+SHARED
    # combination in the newer MSVC's link. Override the script's
    # global USE_LTO=1 default for this one target.
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*)
            cmake_build "$src" \
                -DBUILD_TESTING=OFF \
                -DBRUNSLI_EMSCRIPTEN=OFF \
                -DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON \
                -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
                -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
            ;;
        *)
            cmake_build "$src" \
                -DBUILD_TESTING=OFF \
                -DBRUNSLI_EMSCRIPTEN=OFF \
                -DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON \
                -DCMAKE_POLICY_VERSION_MINIMUM=3.5
            ;;
    esac
    # brunsli.cmake's install() rule lacks RUNTIME DESTINATION so the
    # .dll isn't installed automatically; the import .lib is supposed
    # to come via ARCHIVE but doesn't fire in the Ninja+MSVC SHARED
    # path. Copy both manually from _build/artifacts/ into PREFIX
    # ({bin,lib}) — delvewheel then picks up the .dlls during
    # repair-wheel-command.
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*)
            install -d "$PREFIX/lib" "$PREFIX/bin"
            cp -v "$src/_build/artifacts/brunslidec-c.dll" \
                  "$src/_build/artifacts/brunslienc-c.dll" "$PREFIX/bin/"
            cp -v "$src/_build/artifacts/brunslidec-c.lib" \
                  "$src/_build/artifacts/brunslienc-c.lib" "$PREFIX/lib/"
            # Loud post-check fails the build if any file went missing.
            ls "$PREFIX/bin/brunslidec-c.dll" "$PREFIX/bin/brunslienc-c.dll" \
               "$PREFIX/lib/brunslidec-c.lib" "$PREFIX/lib/brunslienc-c.lib" >&2
            ;;
    esac
    mark_built brunsli "$v"
}

# ---- pcodec (Rust cdylib via cargo) ------------------------------------
build_pcodec() {
    local v="$(get_version pcodec)"
    is_built pcodec "$v" && { echo "  pcodec $v already built"; return; }
    if ! command -v cargo >/dev/null 2>&1; then
        echo "  pcodec: cargo not found — skipping (codec auto-disables)"
        return
    fi
    echo "==> pcodec $v (cargo build)"
    local src
    src=$(fetch_tar pcodec "$v" "https://github.com/pcodec/pcodec/archive/refs/tags/v$v.tar.gz")
    # On Windows, rustc resolves ``link.exe`` via PATH and the GitHub
    # runner's PATH puts ``C:\Program Files\Git\usr\bin`` ahead of MSVC's
    # bin dir. That folder ships GNU coreutils' ``link.exe`` (a 2-arg
    # symlink utility), which rejects rustc's command line with
    # "/usr/bin/link: extra operand ...". Pin the linker explicitly to
    # MSVC's link.exe via vcvars's $VCToolsInstallDir so cargo doesn't
    # PATH-search for it.
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*)
            if [ -n "$VCToolsInstallDir" ]; then
                export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=$(
                    cygpath -m "$VCToolsInstallDir/bin/Hostx64/x64/link.exe"
                )
                echo "  cargo linker: $CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER"
            else
                echo "  pcodec: VCToolsInstallDir not set; cargo may pick GNU link" >&2
            fi
            ;;
    esac
    ( cd "$src" && cargo build --release -p cpcodec )
    # Copy the cdylib + header into the prefix layout opencodecs expects.
    install -d "$PREFIX/include" "$PREFIX/lib"
    cp "$src/pco_c/include/cpcodec.h" "$src/pco_c/include/cpcodec_generated.h" \
        "$PREFIX/include/"
    case "$(uname -s)" in
        Darwin)
            cp "$src/target/release/libcpcodec.dylib" "$PREFIX/lib/"
            # Install_name fix so RPATH-based loading works:
            install_name_tool -id "@rpath/libcpcodec.dylib" \
                "$PREFIX/lib/libcpcodec.dylib"
            ;;
        MINGW*|MSYS*|CYGWIN*)
            # Windows: cargo emits ``cpcodec.dll`` in
            # ``target/release/`` plus an MSVC import library — named
            # ``cpcodec.dll.lib`` on modern rust (>= 1.61), or just
            # ``cpcodec.lib`` on older builds. setup.py links via
            # ``-lcpcodec`` so MSVC's link.exe searches for
            # ``cpcodec.lib`` in ``$PREFIX/lib/`` — strip the
            # ``.dll`` infix when copying. Install the dll itself
            # to ``$PREFIX/bin/`` for delvewheel to scoop into the
            # wheel.
            install -d "$PREFIX/bin"
            cp "$src/target/release/cpcodec.dll" "$PREFIX/bin/"
            if [ -f "$src/target/release/cpcodec.dll.lib" ]; then
                cp "$src/target/release/cpcodec.dll.lib" \
                    "$PREFIX/lib/cpcodec.lib"
            elif [ -f "$src/target/release/cpcodec.lib" ]; then
                cp "$src/target/release/cpcodec.lib" "$PREFIX/lib/"
            else
                echo "  pcodec: no MSVC import lib found in target/release/" >&2
                ls -la "$src/target/release/" >&2 || true
                return 1
            fi
            ;;
        *)
            cp "$src/target/release/libcpcodec.so" "$PREFIX/lib/"
            ;;
    esac
    mark_built pcodec "$v"
}

# ---- libjxl (delegate to dedicated script for parity) ------------------
build_libjxl() {
    local v="$(get_version libjxl)"
    is_built libjxl "$v" && { echo "  libjxl $v already built"; return; }
    echo "==> libjxl $v (delegating to bench/build_libjxl.sh)"
    LIBJXL_VERSION="$v" \
    OPENCODECS_LIBJXL_PREFIX="$PREFIX" \
    LIBJXL_WORKDIR="$WORKDIR/libjxl" \
        bash "$HERE/build_libjxl.sh"
    mark_built libjxl "$v"
}

# ----------------------------------------------------------------------
# Main: version lookup helper, run builds in dependency order
# ----------------------------------------------------------------------

# Linear scan over VERSIONS; bash-3.2-compatible (macOS ships /bin/bash
# 3.2 which lacks ``declare -A``). 20 entries — the scan is unmeasurably
# fast next to a 200 MB cmake build.
get_version() {
    local target="$1" line
    for line in "${VERSIONS[@]}"; do
        if [ "${line%% *}" = "$target" ]; then
            echo "${line##* }"
            return 0
        fi
    done
    echo "(unknown codec: $target)" >&2
    return 1
}

echo "================================================================"
echo "opencodecs codec library builder"
echo "  PREFIX=$PREFIX  JOBS=$JOBS  USE_LTO=$USE_LTO  MARCH=${MARCH:-(portable)}"
[ -n "$ONLY" ] && echo "  --only=$ONLY"
[ -n "$SKIP" ] && echo "  --skip=$SKIP"
echo "================================================================"
echo ""

# Ordered build list (deps come first).
ORDERED=(
    zlib
    zstd
    xz
    lz4
    snappy
    brotli
    libdeflate
    isal
    giflib
    libpng
    libjpeg-turbo
    libwebp
    openjpeg
    openjph
    mozjpeg
    c-blosc2
    libaom
    dav1d
    svtav1
    libavif
    libde265
    x265
    libheif
    libultrahdr
    libaec
    lerc
    zfp
    SZ3
    SPERR
    pcodec
    brunsli
    CharLS
    jxrlib
    libjxl
)

for name in "${ORDERED[@]}"; do
    if want "$name"; then
        case "$name" in
            zlib)            build_zlib ;;
            zstd)            build_zstd ;;
            xz)              build_xz ;;
            lz4)             build_lz4 ;;
            snappy)          build_snappy ;;
            brotli)          build_brotli ;;
            libdeflate)      build_libdeflate ;;
            isal)            build_isal ;;
            giflib)          build_giflib ;;
            libpng)          build_libpng ;;
            libjpeg-turbo)   build_libjpeg_turbo ;;
            mozjpeg)         build_mozjpeg ;;
            libwebp)         build_libwebp ;;
            openjpeg)        build_openjpeg ;;
            openjph)         build_openjph ;;
            c-blosc2)        build_c_blosc2 ;;
            libaom)          build_libaom ;;
            dav1d)           build_dav1d ;;
            svtav1)          build_svtav1 ;;
            libavif)         build_libavif ;;
            libde265)        build_libde265 ;;
            x265)            build_x265 ;;
            libheif)         build_libheif ;;
            libultrahdr)     build_libultrahdr ;;
            libaec)          build_libaec ;;
            lerc)            build_lerc ;;
            zfp)             build_zfp ;;
            SZ3)             build_SZ3 ;;
            SPERR)           build_SPERR ;;
            pcodec)          build_pcodec ;;
            brunsli)         build_brunsli ;;
            CharLS)          build_CharLS ;;
            jxrlib)          build_jxrlib ;;
            libjxl)          build_libjxl ;;
        esac
    fi
done

echo ""
echo "================================================================"
echo "All requested codec libs installed under $PREFIX"
echo "  set OPENCODECS_JXL_PREFIX=$PREFIX before \`pip install opencodecs\`"
echo "  (or pass \`--config-settings setup-args=...\` if using PEP 517)"
echo "================================================================"
