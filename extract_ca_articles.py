# -*- coding: utf-8 -*-
"""extract_ca_articles.py - stream-extract article-level records from
AmericanStories (Chronicling America) per-year tarballs on HuggingFace.

Streams faro_{year}.tar.gz via HTTP without saving the multi-GB archive;
reservoir-samples up to --per-year articles; writes one compact jsonl per
year:  ca_{year}.jsonl  with fields  id/date/year/newspaper/state/headline/text

Usage (from code/):
    python extract_ca_articles.py --years 1880-1882 1890-1892 --per-year 4000
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tarfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bshct.paths import data_dir, hf_endpoint  # noqa: E402

REPO = "datasets/dell-research-harvard/AmericanStories"
OUT_DIR = data_dir("data-en-ca")
BASE = f"{hf_endpoint()}/{REPO}/resolve/main"

_HYPHEN_NL = re.compile(r"-\n\s*")   # OCR line-break hyphenation: "Decem-\nDer" -> "December"
_NL = re.compile(r"\s*\n\s*")
_WS = re.compile(r"[ \t]+")


def clean_text(t: str) -> str:
    t = _HYPHEN_NL.sub("", t)
    t = _NL.sub(" ", t)
    t = _WS.sub(" ", t)
    return t.strip()


def stream_year(year: int, per_year: int, seed: int, out_dir: str,
                min_chars: int = 200) -> tuple[int, int]:
    """Stream one year's tarball; reservoir-sample articles. Returns (scans, kept).

    Resolution order: local full tarball -> local prefix tarball (truncated
    gzip stream, early-year articles) -> HTTP streaming fallback.
    """
    rng = np.random.default_rng(seed)
    reservoir: list[dict] = []
    n_seen = 0
    n_scans = 0

    full = os.path.join(data_dir("data-en-ca", "tarballs"),
                        f"faro_{year}.tar.gz")
    prefix = os.path.join(data_dir("data-en-ca", "tarballs"),
                          f"faro_{year}.prefix.tar.gz")
    if os.path.exists(full):
        chosen, is_prefix = full, False
    elif os.path.exists(prefix):
        chosen, is_prefix = prefix, True
    else:
        chosen, is_prefix = None, False

    if chosen:
        print(f"  [{year}] reading {'PREFIX' if is_prefix else 'FULL'} "
              f"tarball {chosen}", flush=True)
        src = open(chosen, "rb")
        proc = None
    else:
        url = f"{BASE}/faro_{year}.tar.gz"
        proc = subprocess.Popen(
            ["curl", "-sL", "--max-time", "3000", url],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        src = proc.stdout
    tf = tarfile.open(fileobj=src, mode="r|gz")

    # A prefix tarball is an intentionally truncated gzip stream: iterate
    # defensively and keep whatever members were decoded before the cutoff.
    it = iter(tf)
    truncated = False
    while True:
        try:
            m = next(it)
        except StopIteration:
            break
        except (EOFError, OSError, tarfile.TarError) as exc:
            truncated = True
            print(f"  [{year}] gzip/tar stream ended early "
                  f"({type(exc).__name__}); keeping {len(reservoir)} sampled "
                  f"articles", flush=True)
            break
        if not (m.isfile() and m.name.endswith(".json")):
            continue
        n_scans += 1
        if n_scans % 2000 == 0:
            print(f"  [{year}] {n_scans} scans, {n_seen} articles seen, "
                  f"{len(reservoir)} kept", flush=True)
        try:
            d = json.load(tf.extractfile(m))
        except Exception:
            continue
        date = (d.get("scan") or {}).get("date") or (d.get("edition") or {}).get("date") or ""
        lccn_meta = d.get("lccn") or {}
        newspaper = lccn_meta.get("title") or ""
        state = lccn_meta.get("state") or ""
        for a in d.get("full articles") or []:
            text = a.get("article") or ""
            if len(text) < min_chars:
                continue
            rec = {
                "id": a.get("id") or f"{m.name}#{a.get('full_article_id','')}",
                "date": date,
                "year": year,
                "newspaper": newspaper,
                "state": state,
                "headline": clean_text(a.get("headline") or ""),
                "text": clean_text(text),
            }
            n_seen += 1
            if len(reservoir) < per_year:
                reservoir.append(rec)
            else:
                j = int(rng.integers(0, n_seen))
                if j < per_year:
                    reservoir[j] = rec
    try:
        tf.close()
    except (EOFError, OSError, tarfile.TarError):
        pass
    if proc is None:
        src.close()
    else:
        proc.wait()
        if proc.returncode != 0:
            print(f"  [{year}] WARNING: curl exited {proc.returncode} "
                  f"(stream may be truncated)", flush=True)
    if truncated and is_prefix:
        print(f"  [{year}] NOTE: prefix sample (early-year articles only)",
              flush=True)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"ca_{year}.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in reservoir:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return n_scans, len(reservoir)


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
    ap.add_argument("--years", nargs="+", required=True,
                    help="e.g. --years 1880-1882 1890-1892")
    ap.add_argument("--per-year", type=int, default=4000)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    years = parse_years(args.years)
    print(f"[extract] years={years}, per_year={args.per_year}, out={OUT_DIR}")
    for i, y in enumerate(years):
        out_path = os.path.join(OUT_DIR, f"ca_{y}.jsonl")
        if os.path.exists(out_path):
            print(f"[{y}] exists, skip (delete to redo)")
            continue
        print(f"[{y}] streaming ...", flush=True)
        scans, kept = stream_year(y, args.per_year, args.seed + i, OUT_DIR,
                                  min_chars=args.min_chars)
        print(f"[{y}] done: {scans} scans -> {kept} articles", flush=True)
    print("EXTRACTION COMPLETE")


if __name__ == "__main__":
    main()
