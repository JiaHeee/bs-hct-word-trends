# -*- coding: utf-8 -*-
"""run_all_decades.py - run BS-HCT on every adjacent decade pair, all four genres.

Each run is independent (own JSON + PNG), written to a separate directory so
existing results in reports/experiments/ are never overwritten.

Usage:
    python run_all_decades.py                     # every pair, all genres, B=300
    python run_all_decades.py --genres fic news   # subset of genres
    python run_all_decades.py --B 200             # smaller bootstrap
    python run_all_decades.py --no-plot           # JSON only (faster)
    python run_all_decades.py --dry-run           # list pairs without running
    python run_all_decades.py --skip fic:1880s_1890s   # skip a specific pair
    python run_all_decades.py --window 5          # adjacent 5-year windows instead
                                                  # (written to reports/experiments-window5)

A pair whose two periods are both non-empty is queued. Pairs where one period
has no files (gaps in coverage) are skipped automatically. A run that ends with
an empty period (e.g. every doc below min_tokens) is caught and logged, not fatal.

The 5-year mode is a granularity sensitivity check: halving the window halves the
documents per period, so it documents how quickly power falls with D.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bshct import ExperimentConfig, run_period_pair  # noqa: E402
from bshct.io import load_documents  # noqa: E402
from bshct.paths import data_dir, report_dir  # noqa: E402

DATA_DIR = data_dir("data")
OUT_DIRS = {10: "experiments-decades", 5: "experiments-window5"}

FNAME_RE = re.compile(r"^([a-z]+)_(\d{4})_\d+\.txt$")
GENRES = ("mag", "news", "fic", "nf")

DEFAULTS = dict(
    min_count=5,        # lower than the single-pair CLI (10) so sparse decades
    min_tokens=30,      # still yield a non-trivial vocabulary; matches news cfg
    chunk_size=0,       # documents are already short in most decades; no chunking
)


def inventory(data_dir: str) -> dict[str, list[int]]:
    """genre -> sorted list of distinct years present on disk."""
    years: dict[str, set[int]] = defaultdict(set)
    for fname in os.listdir(data_dir):
        m = FNAME_RE.match(fname)
        if m:
            years[m.group(1)].add(int(m.group(2)))
    return {g: sorted(years[g]) for g in GENRES if years[g]}


def window_label(start: int, window: int) -> str:
    """1880 -> '1880s' for decades; 1880 -> '1880-1884' for five-year windows."""
    if window == 10:
        return f"{start}s"
    return f"{start}-{start + window - 1}"


def adjacent_pairs(years: list[int], window: int) -> list[tuple[int, int]]:
    """Start years (a, b) of consecutive windows where both have at least one file."""
    starts = sorted({y // window * window for y in years})
    return [(a, b) for a, b in zip(starts, starts[1:]) if b == a + window]


def window_of(year: int, window: int) -> str:
    return window_label(year // window * window, window)


def label(start: int) -> str:
    return f"{start}s"


def _no_null(cfg: ExperimentConfig) -> ExperimentConfig:
    """Copy of cfg that skips the within-period null (survival only)."""
    return ExperimentConfig(**{**cfg.__dict__, "with_null": False})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genres", nargs="+", choices=GENRES, default=list(GENRES))
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-count", type=int, default=DEFAULTS["min_count"])
    ap.add_argument("--min-tokens", type=int, default=DEFAULTS["min_tokens"])
    ap.add_argument("--skip", action="append", default=[],
                    help="skip 'genre:period1_period2', e.g. fic:1880s_1890s")
    plot_grp = ap.add_mutually_exclusive_group()
    plot_grp.add_argument("--plot", dest="plot", action="store_true", default=True)
    plot_grp.add_argument("--no-plot", dest="plot", action="store_false")
    ap.add_argument("--dry-run", action="store_true",
                    help="list the pairs that would run, then exit")
    ap.add_argument("--window", type=int, choices=(10, 5), default=10,
                    help="window length in years (10 = decades, 5 = granularity check)")
    ap.add_argument("--out-dir", default=None,
                    help="override the output directory")
    args = ap.parse_args()

    window = args.window
    out_dir = args.out_dir or report_dir(OUT_DIRS[window])
    if window == 10:
        lab = label
    else:
        lab = lambda a: window_label(a, window)  # noqa: E731

    skip = {tuple(s.split(":")) for s in args.skip}
    inv = inventory(DATA_DIR)

    jobs: list[tuple[str, int, int]] = []
    for g in args.genres:
        if g not in inv:
            print(f"[skip genre] {g}: no files")
            continue
        for a, b in adjacent_pairs(inv[g], window):
            if (g, f"{lab(a)}_{lab(b)}") in skip:
                print(f"[skip] {g} {lab(a)} vs {lab(b)} (requested)")
                continue
            jobs.append((g, a, b))

    print(f"[plan] {len(jobs)} adjacent {window}-year pairs "
          f"across {', '.join(args.genres)}")
    for g, a, b in jobs:
        print(f"   {g:4s} {lab(a)} vs {lab(b)}")
    if args.dry_run:
        return

    os.makedirs(out_dir, exist_ok=True)
    docs_cache: dict[tuple[str, str], list] = {}

    def preloaded(g: str, a: int, b: int):
        """Load the two periods with a custom window function (non-decade windows)."""
        pair = []
        for start in (a, b):
            key = (g, lab(start))
            if key not in docs_cache:
                docs_cache[key] = load_documents(
                    DATA_DIR, genre=g, period=lab(start),
                    period_fn=lambda y: window_of(y, window),
                    min_tokens=args.min_tokens)
            pair.append(docs_cache[key])
        return tuple(pair)

    manifest: list[dict] = []
    n_ok = n_empty = n_fail = n_nonull = 0
    for i, (g, a, b) in enumerate(jobs):
        p1, p2 = lab(a), lab(b)
        cfg = ExperimentConfig(
            genre=g, period1=p1, period2=p2,
            B=args.B, seed=args.seed + i,
            min_count=args.min_count, min_tokens=args.min_tokens,
            chunk_size=DEFAULTS["chunk_size"],
        )
        tag = cfg.tag()
        print(f"\n[{i+1}/{len(jobs)}] {g} {p1} vs {p2}  (tag={tag})")
        t0 = time.time()
        docs_pair = preloaded(g, a, b) if window != 10 else None
        try:
            out = run_period_pair(cfg, DATA_DIR, out_dir, docs_pair=docs_pair,
                                  plot=args.plot)
        except SystemExit as e:
            n_empty += 1
            print(f"[empty] {g} {p1} vs {p2}: {e}")
            manifest.append({"genre": g, "p1": p1, "p2": p2, "status": "empty"})
            continue
        except Exception as e:  # noqa: BLE001
            # The within-period null needs >= 4 units per period; survival itself
            # is computable, so keep N_hat and mark the row as uncalibrated.
            try:
                out = run_period_pair(_no_null(cfg), DATA_DIR, out_dir,
                                      docs_pair=docs_pair, plot=args.plot, verbose=False)
            except Exception as e2:  # noqa: BLE001
                n_fail += 1
                print(f"[fail] {g} {p1} vs {p2}: {type(e).__name__}: {e} "
                      f"(no-null rerun: {type(e2).__name__})")
                manifest.append({"genre": g, "p1": p1, "p2": p2, "status": "fail",
                                 "error": str(e)})
                continue
            n_nonull += 1
            meta = out.mats
            print(f"[no-null] {g} {p1} vs {p2}: {type(e).__name__}: {e} "
                  f"-> N_hat={out.res.curve[-1]} recorded without null")
            manifest.append({"genre": g, "p1": p1, "p2": p2, "status": "no-null",
                             "docs_1": meta.docs_1, "docs_2": meta.docs_2,
                             "tokens_1": meta.n_tokens_1, "tokens_2": meta.n_tokens_2,
                             "vocab": len(meta.vocab),
                             "N_hat": out.res.curve[-1], "N0_hat": None,
                             "n_stop": None, "null_error": str(e),
                             "json": os.path.basename(out.json_path),
                             "png": os.path.basename(out.png_path) if out.png_path else None,
                             "elapsed_s": round(time.time() - t0, 1)})
            continue
        n_ok += 1
        meta = out.mats
        curve = out.res.curve
        n0 = out.null.n0_curve if out.null else []
        row = {
            "genre": g, "p1": p1, "p2": p2, "status": "ok",
            "docs_1": meta.docs_1, "docs_2": meta.docs_2,
            "tokens_1": meta.n_tokens_1, "tokens_2": meta.n_tokens_2,
            "vocab": len(meta.vocab),
            "N_hat": curve[-1], "N0_hat": n0[-1] if n0 else None,
            "n_stop": out.n_stop,
            "json": os.path.basename(out.json_path),
            "png": os.path.basename(out.png_path) if out.png_path else None,
            "elapsed_s": round(time.time() - t0, 1),
        }
        manifest.append(row)
        print(f"[ok] D={meta.docs_1}/{meta.docs_2} "
              f"tok={meta.n_tokens_1:,}/{meta.n_tokens_2:,} "
              f"vocab={len(meta.vocab):,} N_hat={curve[-1]} "
              f"N0_hat={n0[-1] if n0 else '-'} n_stop={out.n_stop}")

    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n[done] ok={n_ok} no-null={n_nonull} empty={n_empty} fail={n_fail} "
          f"of {len(jobs)}; manifest={mpath}")


if __name__ == "__main__":
    main()
