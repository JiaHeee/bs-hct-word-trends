# -*- coding: utf-8 -*-
"""run_experiment_zh.py - Chinese pilot: People's Daily decade pairs.

Reuses the full English pipeline (counts/HCT/survival/nulls/FDP+);
only the loading + tokenization layer differs (bshct.io_zh).

Example (from code/):
    python run_experiment_zh.py --years1 1970-1979 --years2 1980-1989 \
        --max-per-year 3000 --B 300
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bshct.io_zh import load_peoples_daily  # noqa: E402
from bshct.pipeline import ExperimentConfig, run_period_pair  # noqa: E402

from bshct.paths import data_dir, report_dir  # noqa: E402

DATA_DIR = data_dir("data-zh", "rmrb")
OUT_DIR = report_dir("experiments-zh")


def parse_years(spec: str) -> range:
    """'1970-1979' -> range(1970, 1980); '1978' -> range(1978, 1979)."""
    if "-" in spec:
        a, b = spec.split("-")
        return range(int(a), int(b) + 1)
    return range(int(spec), int(spec) + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years1", default="1970-1979")
    ap.add_argument("--years2", default="1980-1989")
    ap.add_argument("--max-per-year", type=int, default=3000,
                    help="subsample cap per year (jieba speed); 0 = all")
    ap.add_argument("--min-tokens", type=int, default=50)
    ap.add_argument("--min-count", type=int, default=20,
                    help="vocab min total count (Chinese vocab is larger)")
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--gamma0", type=float, default=0.35)
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    plot_grp = ap.add_mutually_exclusive_group()
    plot_grp.add_argument("--plot", dest="plot", action="store_true", default=True,
                          help="save figures (default)")
    plot_grp.add_argument("--no-plot", dest="plot", action="store_false",
                          help="skip figure generation (JSON only)")
    ap.add_argument("--show", "--show-plot", dest="show", action="store_true",
                    help="also display figures on screen (needs GUI backend)")
    args = ap.parse_args()

    y1, y2 = parse_years(args.years1), parse_years(args.years2)
    label1, label2 = f"{y1.start}s", f"{y2.start}s"
    cap = args.max_per_year or None

    print(f"[zh] People's Daily {label1} vs {label2}, cap={cap}/year")
    d1 = load_peoples_daily(DATA_DIR, y1, min_tokens=args.min_tokens,
                            max_per_year=cap, seed=args.seed)
    d2 = load_peoples_daily(DATA_DIR, y2, min_tokens=args.min_tokens,
                            max_per_year=cap, seed=args.seed + 1)

    cfg = ExperimentConfig(
        genre="rmrb",
        period1=label1,
        period2=label2,
        B=args.B,
        gamma0=args.gamma0,
        min_count=args.min_count,
        chunk_size=0,            # news articles are natural units
        seed=args.seed,
        q=args.q,
        resample_unit="document",
    )
    # tag() embeds genre/periods/B; make it explicit this is the zh pilot
    out = run_period_pair(cfg, DATA_DIR, OUT_DIR, docs_pair=(d1, d2),
                          plot=args.plot, show=args.show)
    print(f"[done] {out.elapsed_s:.1f}s, stable={len(out.res.stable_words)}")
    if out.n_stop is not None:
        import numpy as np

        mask = out.res.stable_at(out.n_stop)
        words = [out.mats.vocab[j] for j in np.flatnonzero(mask)]
        print(f"[stop] n_stop={out.n_stop}, words@stop={len(words)}")
        print("  top60:", ", ".join(words[:60]))
    print("  stable core (n=B):", ", ".join(out.res.stable_words[:40]))


if __name__ == "__main__":
    main()
