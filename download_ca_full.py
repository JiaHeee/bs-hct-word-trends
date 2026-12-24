 # -*- coding: utf-8 -*-
"""download_ca_full.py - resumable, small-block downloader for CA volumes.

Why small blocks: the CDN's large-file connections die after ~30-55 MB,
and a retry then restarts the range from zero. Verified stable pattern is
16-20 MB blocks fetched in parallel, with every finished block persisted
to disk so an interrupted run resumes instead of re-downloading.

Layout:
    raw/data-en-ca/tarballs/blocks/faro_{year}.{idx:04d}   (block files)
    raw/data-en-ca/tarballs/faro_{year}.tar.gz             (assembled)

Block files are removed after a volume is successfully assembled and
size-verified (they are intermediates this script creates itself).
Set HF_ENDPOINT to use a mirror (e.g. https://hf-mirror.com). Requires curl.

Usage:
    python download_ca_full.py --years 1880-1889 --concurrency 20
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bshct.paths import data_dir, hf_endpoint  # noqa: E402

REPO = "datasets/dell-research-harvard/AmericanStories"
TARBALL_DIR = data_dir("data-en-ca", "tarballs")
BLOCK_DIR = os.path.join(TARBALL_DIR, "blocks")
BASE = f"{hf_endpoint()}/{REPO}/resolve/main"


def remote_size(url: str) -> int:
    out = subprocess.run(["curl", "-sIL", url], capture_output=True,
                         text=True, timeout=180).stdout
    size = None
    for line in out.splitlines():
        low = line.lower()
        if low.startswith("x-linked-size:"):
            size = int(line.split(":", 1)[1].strip())
        elif low.startswith("content-length:"):
            cl = int(line.split(":", 1)[1].strip())
            if cl > 2000:
                size = cl
    if not size:
        raise RuntimeError(f"cannot determine remote size for {url}")
    return size


def fetch_block(url: str, idx: int, start: int, end: int, path: str,
                retries: int = 5) -> bool:
    want = end - start + 1
    if os.path.exists(path) and os.path.getsize(path) == want:
        return True  # already have it -> resume
    for attempt in range(retries):
        subprocess.run(
            ["curl", "-sL", "--max-time", "900", "--speed-limit", "20000",
             "--speed-time", "30", "-r", f"{start}-{end}", "-o", path, url],
            check=False, timeout=1000,
        )
        if os.path.exists(path) and os.path.getsize(path) == want:
            return True
        time.sleep(3 + 2 * attempt)
    return False


def download_volume(year: int, block_mb: int, concurrency: int) -> bool:
    url = f"{BASE}/faro_{year}.tar.gz"
    final = os.path.join(TARBALL_DIR, f"faro_{year}.tar.gz")
    size = remote_size(url)
    if os.path.exists(final) and os.path.getsize(final) == size:
        print(f"[{year}] already assembled ({size / 1e9:.2f} GB)", flush=True)
        return True

    block = block_mb * 1024 * 1024
    n_blocks = math.ceil(size / block)
    os.makedirs(BLOCK_DIR, exist_ok=True)
    print(f"[{year}] {size / 1e9:.2f} GB -> {n_blocks} blocks of {block_mb} MB",
          flush=True)

    tasks = []
    for i in range(n_blocks):
        s = i * block
        e = min(size - 1, s + block - 1)
        tasks.append((i, s, e, os.path.join(BLOCK_DIR, f"faro_{year}.{i:04d}")))

    t0 = time.time()
    done = 0
    failed = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {
            ex.submit(fetch_block, url, i, s, e, p): i
            for i, s, e, p in tasks
        }
        for fut in as_completed(futs):
            i = futs[fut]
            ok = fut.result()
            done += 1
            if not ok:
                failed.append(i)
            if done % 20 == 0 or done == n_blocks:
                got = sum(
                    os.path.getsize(p) for _, _, _, p in tasks
                    if os.path.exists(p)
                )
                el = time.time() - t0
                rate = got / max(el, 1) / 1e6
                eta = (size - got) / max(rate * 1e6, 1) / 60
                print(f"[{year}] {done}/{n_blocks} blocks, {got / 1e9:.2f} GB, "
                      f"{rate:.2f} MB/s, ETA {eta:.0f} min", flush=True)
    if failed:
        print(f"[{year}] FAILED blocks: {failed}", flush=True)
        return False

    with open(final, "wb") as out:
        for _, _, _, p in tasks:
            with open(p, "rb") as fi:
                while True:
                    buf = fi.read(1 << 24)
                    if not buf:
                        break
                    out.write(buf)
    if os.path.getsize(final) != size:
        print(f"[{year}] SIZE MISMATCH after assembly", flush=True)
        return False
    for _, _, _, p in tasks:
        os.remove(p)          # remove our own intermediates
    print(f"[{year}] ASSEMBLED -> {final}", flush=True)
    return True


def parse_years(specs: list[str]) -> list[int]:
    years: list[int] = []
    for s in specs:
        if "-" in s:
            a, b = s.split("-")
            years.extend(range(int(a), int(b) + 1))
        else:
            years.append(int(s))
    return years


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", required=True)
    ap.add_argument("--block-mb", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--endpoint", default=None,
                    help="Hugging Face endpoint (default: $HF_ENDPOINT or "
                         "https://huggingface.co)")
    args = ap.parse_args()
    global BASE
    BASE = f"{hf_endpoint(args.endpoint)}/{REPO}/resolve/main"
    os.makedirs(TARBALL_DIR, exist_ok=True)
    ok_all = True
    for y in parse_years(args.years):
        try:
            ok_all &= download_volume(y, args.block_mb, args.concurrency)
        except Exception as exc:                      # keep going on failure
            print(f"[{y}] ERROR {type(exc).__name__}: {exc}", flush=True)
            ok_all = False
    print("ALL VOLUMES DONE" if ok_all else "DONE WITH FAILURES", flush=True)


if __name__ == "__main__":
    main()
