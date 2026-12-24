# -*- coding: utf-8 -*-
"""summarize_results.py - one table for every BS-HCT run on disk.

    python summarize_results.py                 # markdown + csv under reports/
    python summarize_results.py --min-B 300     # ignore quick smoke-test runs
    python summarize_results.py --words 15      # more words per row in the csv

Each experiment (identified by its file name without the ``_B<n>`` suffix) is
represented by its run with the largest B (newest file wins a tie).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bshct.paths import report_dir  # noqa: E402

REPORTS = report_dir()
DIRS = {
    "experiments": "COCA",
    "experiments-en-ca": "CA",
    "experiments-zh": "ZH",
}
PAT = re.compile(r"^(?P<exp>.+)_B(?P<B>\d+)(?P<rest>.*)\.json$")


def load_json(path: str) -> dict | None:
    import json
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        print(f"[skip] {path}: {e}", file=sys.stderr)
        return None


def collect(min_b: int) -> list[dict]:
    best: dict[tuple[str, str], dict] = {}
    for d, corpus in DIRS.items():
        for path in glob.glob(os.path.join(REPORTS, d, "*.json")):
            m = PAT.match(os.path.basename(path))
            if not m:
                continue
            b = int(m.group("B"))
            if b < min_b:
                continue
            key = (corpus, m.group("exp") + m.group("rest"))
            mt = os.path.getmtime(path)
            prev = best.get(key)
            if prev and (prev["B"], prev["mtime"]) >= (b, mt):
                continue
            j = load_json(path)
            if not j or "curve" not in j:
                continue
            meta, ini, n0 = j.get("meta", {}), j.get("initial", {}), j.get("null", {})
            n_hat = j["curve"][-1] if j["curve"] else None
            n0_curve = n0.get("n0_curve") or []
            n_0 = n0_curve[-1] if n0_curve else None
            best[key] = {
                "corpus": corpus,
                "experiment": m.group("exp") + m.group("rest"),
                "file": os.path.basename(path),
                "run_at": datetime.datetime.fromtimestamp(mt).strftime("%Y-%m-%d %H:%M"),
                "B": b,
                "mtime": mt,
                "D_per_side": f"{meta.get('docs_1', '?')} / {meta.get('docs_2', '?')}",
                "tokens_per_side": " / ".join(
                    f"{meta.get(k):,}" if isinstance(meta.get(k), int) else "?"
                    for k in ("tokens_1", "tokens_2")),
                "vocab": meta.get("vocab_size", "?"),
                "resample_unit": meta.get("resample_unit", "?"),
                "HC": f"{ini.get('hc', float('nan')):.1f}",
                "HCT_selected": ini.get("n_selected", "?"),
                "N_hat": n_hat,
                "N_0": n_0,
                "ratio": (f"{n_hat / n_0:.0f}" if n_hat is not None and n_0 else
                          "n/a (empty null)" if n_hat else "n/a (empty set)"),
                "stop_n": n0.get("n_stop", "never met"),
                "words_at_stop": n0.get("n_stable_at_stop", "-"),
                "top_words": ", ".join((n0.get("words_at_stop_top20") or [])[:12]),
            }
    return sorted(best.values(), key=lambda r: r["experiment"])


COLS = ["corpus", "experiment", "B", "D_per_side", "tokens_per_side", "vocab", "resample_unit",
        "HC", "HCT_selected", "N_hat", "N_0", "ratio", "stop_n", "words_at_stop", "top_words",
        "file", "run_at"]


def main() -> None:
    import argparse as ap
    p = ap.ArgumentParser(description=__doc__, formatter_class=ap.RawDescriptionHelpFormatter)
    p.add_argument("--min-B", type=int, default=100,
                   help="ignore runs with fewer bootstrap iterations (default 100)")
    args = p.parse_args()
    rows = collect(args.min_B)
    if not rows:
        print("no result files found")
        return

    md_path = os.path.join(REPORTS, "results-summary.md")
    csv_path = os.path.join(REPORTS, "results-summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    head = ["Experiment", "D / side", "Tokens / side", "Vocab", "HC", "HCT", "N̂(B)", "N̂₀(B)",
            "Ratio", "Stop n", "Words @stop"]
    keys = ["experiment", "D_per_side", "tokens_per_side", "vocab", "HC", "HCT_selected", "N_hat",
            "N_0", "ratio", "stop_n", "words_at_stop"]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# BS-HCT results summary\n\n")
        f.write(f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M}; "
                f"one row per experiment (largest B ≥ {args.min_B}).\n\n")
        f.write("| " + " | ".join(head) + " |\n")
        f.write("|" + "---|" * len(head) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[k]) for k in keys) + " |\n")
        f.write("\n## Words at the stopping point (top 12 by p-value)\n\n")
        for r in rows:
            f.write(f"- **{r['experiment']}** (B={r['B']}, {r['run_at']}): {r['top_words'] or '-'}\n")

    for r in rows:
        print(f"{r['experiment']:<44} B={r['B']:<4} N_hat={r['N_hat']!s:>6}  "
              f"N0={r['N_0']!s:>5}  stop={r['stop_n']!s:>10}  [{r['run_at']}]")
    print(f"\nwritten: {md_path}\n          {csv_path}")


if __name__ == "__main__":
    main()
