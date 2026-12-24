# -*- coding: utf-8 -*-
"""run_experiment_ca.py - English newspaper pilot (Chronicling America).

Example (from code/):
    python run_experiment_ca.py --years1 1880-1882 --years2 1890-1892 --B 300
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from bshct.io_ca import load_ca_articles  # noqa: E402
from bshct.pipeline import ExperimentConfig, run_period_pair  # noqa: E402

from bshct.paths import data_dir, report_dir  # noqa: E402

DATA_DIR = data_dir("data-en-ca")
OUT_DIR = report_dir("experiments-en-ca")


def parse_years(spec: str) -> range:
    if "-" in spec:
        a, b = spec.split("-")
        return range(int(a), int(b) + 1)
    return range(int(spec), int(spec) + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years1", default="1880-1882")
    ap.add_argument("--years2", default="1890-1892")
    ap.add_argument("--min-tokens", type=int, default=30)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--gamma0", type=float, default=0.35)
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--filter-ocr-fragments", action="store_true",
                    help="drop 1-2 char OCR fragments (ablation)")
    ap.add_argument("--resample-unit", choices=["document", "source"],
                    default="document",
                    help="'source' clusters by newspaper (source_file field)")
    plot_grp = ap.add_mutually_exclusive_group()
    plot_grp.add_argument("--plot", dest="plot", action="store_true", default=True,
                          help="save figures (default)")
    plot_grp.add_argument("--no-plot", dest="plot", action="store_false",
                          help="skip figure generation (JSON only)")
    ap.add_argument("--show", "--show-plot", dest="show", action="store_true",
                    help="also display figures on screen (needs GUI backend)")
    args = ap.parse_args()

    y1, y2 = parse_years(args.years1), parse_years(args.years2)
    label1 = f"{y1.start}-{y1.stop - 1}"
    label2 = f"{y2.start}-{y2.stop - 1}"

    print(f"[ca] Chronicling America {label1} vs {label2}")
    flt = args.filter_ocr_fragments
    d1 = load_ca_articles(DATA_DIR, y1, min_tokens=args.min_tokens,
                          seed=args.seed, filter_ocr_fragments=flt)
    d2 = load_ca_articles(DATA_DIR, y2, min_tokens=args.min_tokens,
                          seed=args.seed + 1, filter_ocr_fragments=flt)

    cfg = ExperimentConfig(
        genre="ca-clean" if flt else "ca",   # distinct tag per ablation
        period1=label1,
        period2=label2,
        B=args.B,
        gamma0=args.gamma0,
        min_count=args.min_count,
        chunk_size=0,
        seed=args.seed,
        q=args.q,
        resample_unit=args.resample_unit,
    )
    out = run_period_pair(cfg, DATA_DIR, OUT_DIR, docs_pair=(d1, d2),
                          plot=args.plot, show=args.show)
    print(f"[done] {out.elapsed_s:.1f}s, stable={len(out.res.stable_words)}")
    if out.n_stop is not None:
        mask = out.res.stable_at(out.n_stop)
        words = [out.mats.vocab[j] for j in np.flatnonzero(mask)]
        print(f"[stop] n_stop={out.n_stop}, words@stop={len(words)}")
        print("  top60:", ", ".join(words[:60]))
    print("  stable core (n=B):", ", ".join(out.res.stable_words[:60]))


if __name__ == "__main__":
    main()
