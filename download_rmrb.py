# -*- coding: utf-8 -*-
"""download_rmrb.py - fetch People's Daily yearly files (Papersnake/people_daily_news).

Files are pulled from the Hugging Face Hub (set HF_ENDPOINT to use a mirror, e.g.
https://hf-mirror.com). Each year is streamed to ``<year>.jsonl.gz.part`` and renamed only
after it passes a gzip integrity check, so an interrupted download is never
mistaken for a complete file. Interrupted parts are resumed with a Range request.

Usage:
    python download_rmrb.py                     # 1946-2025
    python download_rmrb.py --years 1990-2025   # a range
    python download_rmrb.py --years 1990 1991   # explicit years
    python download_rmrb.py --workers 6
    HF_ENDPOINT=https://hf-mirror.com python download_rmrb.py --years 1990
"""
from __future__ import annotations

import argparse
import gzip
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import requests  # noqa: E402

from bshct.paths import data_dir, hf_endpoint  # noqa: E402

REPO = "datasets/Papersnake/people_daily_news"
OUT_DIR = data_dir("data-zh", "rmrb")


def parse_years(spec: list[str]) -> list[int]:
    out: list[int] = []
    for s in spec or []:
        if "-" in s:
            a, b = s.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(s))
    return sorted(set(out))


def gzip_ok(path: str) -> bool:
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return True
    except Exception:  # noqa: BLE001
        return False


def fetch(year: int, base: str, retries: int = 8) -> str:
    final = os.path.join(OUT_DIR, f"{year}.jsonl.gz")
    if os.path.exists(final):
        return f"{year}: already present"
    part = final + ".part"
    url = f"{base}/{year}.jsonl.gz"
    for attempt in range(1, retries + 1):
        try:
            done = os.path.getsize(part) if os.path.exists(part) else 0
            headers = {"Range": f"bytes={done}-"} if done else {}
            with requests.get(url, headers=headers, stream=True, timeout=(20, 90)) as r:
                if r.status_code == 416:  # part already covers the file
                    pass
                else:
                    r.raise_for_status()
                    mode = "ab" if done and r.status_code == 206 else "wb"
                    with open(part, mode) as f:
                        for chunk in r.iter_content(1 << 20):
                            if chunk:
                                f.write(chunk)
            if gzip_ok(part):
                os.replace(part, final)
                return f"{year}: ok ({os.path.getsize(final) / 1e6:.1f} MB, {attempt} attempt(s))"
            raise IOError("gzip integrity check failed")
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                return f"{year}: FAILED after {retries} attempts ({type(e).__name__}: {e})"
            time.sleep(3 * attempt)
    return f"{year}: FAILED"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", nargs="+", default=["1946-2025"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--endpoint", default=None,
                    help="Hugging Face endpoint (default: $HF_ENDPOINT or "
                         "https://huggingface.co)")
    args = ap.parse_args()
    base = f"{hf_endpoint(args.endpoint)}/{REPO}/resolve/main"
    years = parse_years(args.years)
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"[plan] {len(years)} years, {args.workers} workers -> {OUT_DIR}", flush=True)
    t0 = time.time()
    n_fail = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, y, base): y for y in years}
        for fut in as_completed(futs):
            msg = fut.result()
            n_fail += "FAILED" in msg
            print(f"  {msg}  [{time.time() - t0:.0f}s]", flush=True)
    print(f"[done] {len(years) - n_fail}/{len(years)} files ready, {n_fail} failed", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
