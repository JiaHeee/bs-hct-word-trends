# -*- coding: utf-8 -*-
"""run_zh_decades.py - People's Daily adjacent decade pairs, 1980s onward.

Extends the Chinese line past the original 1970s-vs-1980s pair. Each decade is
loaded and tokenised once (jieba is the bottleneck) and reused for the two
pairs that share it. Settings mirror main.py's zh-decades entry:
min_count=20, min_tokens=50, chunking off, at most 5,000 articles per year.

Decade sampling seeds follow seed = 101 + (start_year - 1980) / 10, so the
1980s sample (seed 101) is identical to the period-2 side of the existing
rmrb_1970s_vs_1980s_B300 run.

The last period is 2020-2025 (six years; the decade is not complete on disk).

Usage:
    python run_zh_decades.py --dry-run
    python run_zh_decades.py                    # all four new pairs, B=300
    python run_zh_decades.py --max-per-year 200 --B 30 --no-plot   # quick trial
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from bshct import ExperimentConfig, run_period_pair  # noqa: E402
from bshct.io_zh import load_peoples_daily  # noqa: E402
from bshct.paths import data_dir, report_dir  # noqa: E402

DATA_DIR = data_dir("data-zh", "rmrb")
OUT_DIR = report_dir("experiments-zh")

# (label, years, seed) - seed chosen so the 1980s sample matches the existing run
PERIODS = [
    ("1980s", range(1980, 1990), 101),
    ("1990s", range(1990, 2000), 102),
    ("2000s", range(2000, 2010), 103),
    ("2010s", range(2010, 2020), 104),
    ("2020-2025", range(2020, 2026), 105),
]

MIN_COUNT = 20
MIN_TOKENS = 50


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--max-per-year", type=int, default=5000)
    ap.add_argument("--null-type", choices=["split", "resample"], default="split")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pairs", nargs="*", default=None,
                    help="subset of pair indices (0-based), e.g. '0 2'")
    args = ap.parse_args()

    pairs = [(PERIODS[i], PERIODS[i + 1]) for i in range(len(PERIODS) - 1)]
    if args.pairs:
        pairs = [pairs[int(k)] for k in args.pairs]

    print(f"[plan] {len(pairs)} pair(s): "
          + ", ".join(f"{a[0]} vs {b[0]}" for a, b in pairs), flush=True)
    if args.dry_run:
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    docs_cache: dict[str, list] = {}

    def get_docs(label: str, years: range, seed: int) -> list:
        if label not in docs_cache:
            t0 = time.time()
            print(f"[load] {label}: tokenising (seed={seed}, "
                  f"max_per_year={args.max_per_year}) ...", flush=True)
            docs_cache[label] = load_peoples_daily(
                DATA_DIR, years, min_tokens=MIN_TOKENS,
                max_per_year=args.max_per_year, seed=seed)
            print(f"[load] {label}: {len(docs_cache[label]):,} docs "
                  f"({time.time() - t0:.0f}s)", flush=True)
        return docs_cache[label]

    manifest: list[dict] = []
    for i, (a, b) in enumerate(pairs):
        (l1, y1, s1), (l2, y2, s2) = a, b
        cfg = ExperimentConfig(genre="rmrb", period1=l1, period2=l2,
                               B=args.B, seed=100 + i,
                               null_type=args.null_type,
                               min_count=MIN_COUNT, chunk_size=0)
        tag = cfg.tag()
        print(f"\n[{i + 1}/{len(pairs)}] {l1} vs {l2}  (tag={tag})", flush=True)
        d1, d2 = get_docs(l1, y1, s1), get_docs(l2, y2, s2)
        t0 = time.time()
        out = run_period_pair(cfg, DATA_DIR, OUT_DIR, docs_pair=(d1, d2),
                              plot=not args.no_plot)
        n0 = out.null.n0_curve if out.null else []
        row = {
            "pair": f"{l1}_vs_{l2}", "B": args.B, "null_type": args.null_type,
            "docs_1": out.mats.docs_1, "docs_2": out.mats.docs_2,
            "tokens_1": out.mats.n_tokens_1, "tokens_2": out.mats.n_tokens_2,
            "vocab": len(out.mats.vocab),
            "hct_selected": out.res.initial["n_selected"],
            "N_hat": out.res.curve[-1],
            "N0_hat": n0[-1] if n0 else None,
            "n_stop": out.n_stop,
            "json": os.path.basename(out.json_path),
            "png": os.path.basename(out.png_path) if out.png_path else None,
            "elapsed_s": round(time.time() - t0, 1),
        }
        manifest.append(row)
        print(f"[ok] D={row['docs_1']}/{row['docs_2']} "
              f"tok={row['tokens_1']:,}/{row['tokens_2']:,} "
              f"vocab={row['vocab']:,} HCT={row['hct_selected']:,} "
              f"N_hat={row['N_hat']} N0_hat={row['N0_hat']} n_stop={row['n_stop']}",
              flush=True)

    manifest_name = ("zh-decades-manifest.json" if args.null_type == "split"
                     else "zh-decades-resample-manifest.json")
    mpath = os.path.join(OUT_DIR, manifest_name)
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n[done] manifest={mpath}", flush=True)


if __name__ == "__main__":
    main()
