"""jpeg_transcode and jpeg_merge against imagecodecs, interleaved.

Each round runs every case once for opencodecs and once for imagecodecs,
alternating, and the table reports medians; a sequential A-then-B run
measures drift as often as it measures the code. Both outputs are also
compared byte for byte.

    python bench/bench_jpeg_transcode.py [--rounds 9]
"""

from __future__ import annotations

import argparse
import re
import time

import numpy as np
import imagecodecs as ic

import opencodecs as oc


def _image(h, w, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :w].astype(np.float32)
    base = (np.sin(x / 37) * np.cos(y / 23) + np.sin((x + y) / 91) + 2) * 55
    img = np.stack([base, base[::-1], base[:, ::-1]], -1)
    return np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)


def cases():
    img = _image(4096, 4096)
    e = bytes(ic.jpeg_encode(img, level=90, subsampling="420"))
    tiles = [bytes(ic.jpeg_transcode(e, crop=(y, x, 256, 256)))
             for y in range(0, 4096, 256) for x in range(0, 4096, 256)]
    r = bytes(ic.jpeg_transcode(e, restart=1))
    sos = r.index(b"\xff\xda")
    end = sos + 2 + int.from_bytes(r[sos + 2:sos + 4], "big")
    pieces = re.split(rb"\xff[\xd0-\xd7]", r[end:-2])
    sof = r.index(b"\xff\xc0")
    header = r[:sof + 5] + (16).to_bytes(2, "big") + (4096).to_bytes(2, "big") + r[sof + 9:end]
    strips = [bytes(ic.jpeg_transcode(e, crop=(y, 0, 512, 4096), restart=0))
              for y in range(0, 4096, 512)]
    yield "single, default", (e,), {}
    yield "single, optimize", (e,), dict(optimize=True)
    yield "single, progressive", (e,), dict(progressive=True)
    yield "single, restart 1", (e,), dict(restart=1)
    yield "single, grayscale", (e,), dict(grayscale=True)
    yield "single, crop 2048 center", (e,), dict(crop=(1024, 1024, 2048, 2048))
    yield "256 tiles, whole", (tiles,), dict(tiles=(16, 16))
    yield "256 tiles, optimize", (tiles,), dict(tiles=(16, 16), optimize=True)
    yield "256 tiles, crop 1024", (tiles,), dict(tiles=(16, 16), crop=(1024, 1536, 1024, 1024))
    yield "merge: 256 restart rows", (pieces,), dict(header=header, tiles=(len(pieces), 1), _merge=True)
    yield "merge: 8 strips", (strips,), dict(tiles=(8, 1), _merge=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=9)
    args = ap.parse_args()
    print(f"opencodecs {oc.__version__}, imagecodecs {ic.__version__}, "
          f"{ic.jpeg_version()}")
    rows = []
    for name, a, kw in cases():
        merge = kw.pop("_merge", False)
        f_oc = (lambda: oc.jpeg_merge(*a, **kw)) if merge else (lambda: oc.jpeg_transcode(*a, **kw))
        f_ic = (lambda: ic.jpeg_merge(*a, **kw)) if merge else (lambda: ic.jpeg_transcode(*a, **kw))
        same = bytes(f_oc()) == bytes(f_ic())
        t_oc, t_ic = [], []
        for _ in range(args.rounds):
            t0 = time.perf_counter(); f_oc(); t_oc.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); f_ic(); t_ic.append(time.perf_counter() - t0)
        mo, mi = np.median(t_oc) * 1e3, np.median(t_ic) * 1e3
        rows.append((name, mo, mi, mi / mo, same))
    print("| Case | opencodecs ms | imagecodecs ms | Speedup | Same bytes |")
    print("|---|---:|---:|---:|---|")
    for name, mo, mi, s, same in rows:
        print(f"| {name} | {mo:.2f} | {mi:.2f} | {s:.2f}x | {'yes' if same else 'NO'} |")


if __name__ == "__main__":
    main()
