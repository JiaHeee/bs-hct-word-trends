# -*- coding: utf-8 -*-
"""run_experiment.py - CLI for one BS-HCT period-pair experiment.

Default: fiction, 1880s vs 1890s (the best-populated adjacent decade pair
per reports/data-audit.md).

Usage:
    python run_experiment.py                              # defaults, B=200
    python run_experiment.py --period1 1900s --period2 1910s --B 300
    python run_experiment.py --genre all                  # pooled genres
    python run_experiment.py --resample-unit source       # cluster bootstrap
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bshct import ExperimentConfig, run_period_pair, top_stable_words  # noqa: E402

from bshct.paths import data_dir, report_dir  # noqa: E402

DATA_DIR = data_dir("data")
OUT_DIR = report_dir("experiments")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genre", default="fic", help="fic | mag | news | nf | all")
    ap.add_argument("--period1", default="1880s")
    ap.add_argument("--period2", default="1890s")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--gamma0", type=float, default=0.35)
    ap.add_argument("--min-count", type=int, default=10)
    ap.add_argument("--min-tokens", type=int, default=500, help="drop docs below this length")
    ap.add_argument("--chunk-size", type=int, default=5000,
                    help="0 disables chunking; default splits long docs into ~5k-token units")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-null", action="store_true", default=True,
                    help="run split null calibration and stop rule")
    ap.add_argument("--no-null", dest="with_null", action="store_false")
    ap.add_argument("--q", type=float, default=0.1, help="FDP+ target for rule B")
    ap.add_argument("--drop-proper-nouns", action="store_true",
                    help="approximate BS-HCT NER removal (drop sentence-medial capitalised tokens)")
    ap.add_argument("--resample-unit", choices=["document", "source"], default="document",
                    help="'source' = cluster bootstrap over original files "
                         "(pseudo-replication fix for chunked corpora)")
    ap.add_argument("--tag-suffix", default="",
                    help="appended to the output filename; use when the same "
                         "period pair is run under different parameters")
    plot_grp = ap.add_mutually_exclusive_group()
    plot_grp.add_argument("--plot", dest="plot", action="store_true", default=True,
                          help="save figures (default)")
    plot_grp.add_argument("--no-plot", dest="plot", action="store_false",
                          help="skip figure generation (JSON only)")
    ap.add_argument("--show", "--show-plot", dest="show", action="store_true",
                    help="also display figures on screen (needs GUI backend)")
    args = ap.parse_args()

    cfg = ExperimentConfig(
        genre=None if args.genre == "all" else args.genre,
        period1=args.period1,
        period2=args.period2,
        B=args.B,
        gamma0=args.gamma0,
        min_count=args.min_count,
        min_tokens=args.min_tokens,
        chunk_size=args.chunk_size,
        seed=args.seed,
        with_null=args.with_null,
        q=args.q,
        drop_proper_nouns=args.drop_proper_nouns,
        resample_unit=args.resample_unit,
        tag_extra=args.tag_suffix,
    )
    out = run_period_pair(cfg, DATA_DIR, OUT_DIR, plot=args.plot, show=args.show)

    print("\n[top stable words by pre-selection p-value]")
    for w, p in top_stable_words(out.res, out.mats, k=20):
        print(f"  {w:20s} p={p:.3e}  survived {out.res.word_survival.get(w, 0)}/{cfg.B}")
    print(f"\n[done] {out.elapsed_s:.1f}s")


if __name__ == "__main__":
    main()
