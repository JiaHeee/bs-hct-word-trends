# -*- coding: utf-8 -*-
"""Replot a saved BS-HCT run without rerunning the experiment.

Usage:
    python replot_from_json.py INPUT.json OUTPUT.png --title "Run label"

Only fields already stored in the result JSON are used. This keeps thesis
figures tied to the exact logged run behind the corresponding table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bshct.report import plot_survival  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--title", default="")
    ap.add_argument("--null-label", default=None,
                    help="label shown for the N0 curve (default: construction from JSON)")
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        saved = json.load(f)
    res = SimpleNamespace(curve=saved["curve"], selections=saved["selections"])
    null = saved.get("null") or {}
    plot_survival(
        res,
        args.output,
        title=args.title,
        n0_curve=null.get("n0_curve"),
        fdp=null.get("fdp_plus"),
        n_stop=null.get("n_stop"),
        null_label=(args.null_label if args.null_label is not None
                    else null.get("construction", "split") + " null"),
        backend="Agg",
    )
    print(args.output)


if __name__ == "__main__":
    main()
