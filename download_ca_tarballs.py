# -*- coding: utf-8 -*-
"""download_ca_tarballs.py - parallel chunked downloader for large HF files.

The Hub CDN supports HTTP Range requests. This downloader splits each file
into chunks, fetches them concurrently, verifies, and concatenates them.
Set HF_ENDPOINT to use a mirror (e.g. https://hf-mirror.com). Requires curl.

Usage:
    python download_ca_tarballs.py --years 1880 1881 1890 1891 --chunks 24
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bshct.paths import data_dir, hf_endpoint  # noqa: E402

REPO = "datasets/dell-research-harvard/AmericanStories"
OUT_DIR = data_dir("data-en-ca", "tarballs")
BASE = f"{hf_endpoint()}/{REPO}/resolve/main"


def remote_size(url: str) -> int:
    out = subprocess.run(
        ["curl", "-sIL", url], capture_output=True, text=True, timeout=120
    ).stdout
    size = None
    for line in out.splitlines():
        if line.lower().startswith("x-linked-size:"):
            size = int(line.split(":", 1)[1].strip())
        elif line.lower().startswith("content-length:"):
            cl = int(line.split(":", 1)[1].strip())
            if cl > 2000:  # skip the 1085-byte redirect stub
                size = cl
    if not size:
        raise RuntimeError(f"cannot determine size for {url}")
    return size


def fetch_chunk(url: str, start: int, end: int, path: str, retries: int = 6) -> str:
    want = end - start + 1
    for attempt in range(retries):
        subprocess.run(
            ["curl", "-sL", "--max-time", "1800", "-r", f"{start}-{end}",
             "-o", path, url],
            check=False, timeout=2000,
        )
        if os.path.exists(path) and os.path.getsize(path) == want:
            return path
    raise RuntimeError(f"chunk failed after {retries} tries: {path}")


def download_year(year: int, chunks: int) -> str:
    url = f"{BASE}/faro_{year}.tar.gz"
    final = os.path.join(OUT_DIR, f"faro_{year}.tar.gz")
    size = remote_size(url)
    if os.path.exists(final) and os.path.getsize(final) == size:
        print(f"[{year}] already complete ({size / 1e9:.2f} GB), skip", flush=True)
        return final
    print(f"[{year}] size {size / 1e9:.2f} GB, {chunks} chunks", flush=True)

    bounds = []
    step = size // chunks
    for i in range(chunks):
        s = i * step
        e = size - 1 if i == chunks - 1 else (i + 1) * step - 1
        bounds.append((s, e, os.path.join(OUT_DIR, f"faro_{year}.part{i:03d}")))

    with ThreadPoolExecutor(max_workers=chunks) as ex:
        futs = {ex.submit(fetch_chunk, url, s, e, p): p for s, e, p in bounds}
        done = 0
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 4 == 0 or done == chunks:
                print(f"[{year}] {done}/{chunks} chunks", flush=True)

    with open(final, "wb") as out:
        for _, _, p in bounds:
            with open(p, "rb") as part:
                while True:
                    buf = part.read(1 << 24)
                    if not buf:
                        break
                    out.write(buf)
            os.remove(p)
    actual = os.path.getsize(final)
    if actual != size:
        raise RuntimeError(f"[{year}] size mismatch: {actual} != {size}")
    print(f"[{year}] COMPLETE -> {final}", flush=True)
    return final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, required=True)
    ap.add_argument("--chunks", type=int, default=24)
    ap.add_argument("--endpoint", default=None,
                    help="Hugging Face endpoint (default: $HF_ENDPOINT or "
                         "https://huggingface.co)")
    args = ap.parse_args()
    global BASE
    BASE = f"{hf_endpoint(args.endpoint)}/{REPO}/resolve/main"
    os.makedirs(OUT_DIR, exist_ok=True)
    for y in args.years:
        download_year(y, args.chunks)
    print("ALL DOWNLOADS COMPLETE")


if __name__ == "__main__":
    main()
