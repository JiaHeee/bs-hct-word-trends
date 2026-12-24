# -*- coding: utf-8 -*-
"""download_ca_prefix.py - fast pilot download of a gzip-stream PREFIX.

A tar.gz is a single gzip stream: its leading bytes decompress into the
earliest tar members. For a method pilot we only need a few thousand
articles, so we fetch just the first PREFIX_MB of each year in parallel
Range chunks instead of the full 2.6-4.3 GB volume.

Output: raw/data-en-ca/tarballs/faro_{year}.prefix.tar.gz
Caveat (documented in the report): prefix samples cover the early part of
each year only; they are a pipeline pilot, not a population estimate.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import download_ca_tarballs as dl

PREFIX_MB = 320


def fetch(url: str, s: int, e: int, path: str) -> str:
    return dl.fetch_chunk(url, s, e, path, retries=6)


def download_prefix(year: int, n_chunks: int, prefix_mb: int) -> str:
    url = f"{dl.BASE}/faro_{year}.tar.gz"
    total = dl.remote_size(url)
    want = min(prefix_mb * 1024 * 1024, total)
    out = os.path.join(dl.OUT_DIR, f"faro_{year}.prefix.tar.gz")
    if os.path.exists(out) and os.path.getsize(out) == want:
        print(f"[{year}] prefix exists ({want / 1e6:.0f} MB), skip", flush=True)
        return out
    print(f"[{year}] fetching first {want / 1e6:.0f} MB of "
          f"{total / 1e9:.2f} GB in {n_chunks} chunks", flush=True)
    step = want // n_chunks
    bounds = []
    for i in range(n_chunks):
        s = i * step
        e = want - 1 if i == n_chunks - 1 else (i + 1) * step - 1
        bounds.append((s, e, os.path.join(dl.OUT_DIR, f"faro_{year}.seg{i:03d}")))
    with ThreadPoolExecutor(max_workers=n_chunks) as ex:
        futs = [ex.submit(fetch, url, s, e, p) for s, e, p in bounds]
        done = 0
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 4 == 0 or done == n_chunks:
                print(f"[{year}] {done}/{n_chunks} chunks", flush=True)
    with open(out, "wb") as fo:
        for _, _, p in bounds:
            with open(p, "rb") as fi:
                while True:
                    buf = fi.read(1 << 24)
                    if not buf:
                        break
                    fo.write(buf)
    if os.path.getsize(out) != want:
        raise RuntimeError(f"[{year}] prefix size mismatch")
    print(f"[{year}] PREFIX COMPLETE -> {out}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, required=True)
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--prefix-mb", type=int, default=PREFIX_MB)
    args = ap.parse_args()
    os.makedirs(dl.OUT_DIR, exist_ok=True)
    for y in args.years:
        download_prefix(y, args.chunks, args.prefix_mb)
    print("ALL PREFIXES COMPLETE")


if __name__ == "__main__":
    main()
