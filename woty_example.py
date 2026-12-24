# -*- coding: utf-8 -*-
"""Build a direction-labelled 'newly emerging words' example from two runs.

Given the result files of two adjacent period pairs (previous and latest),
this script takes the words that rose in the latest pair and subtracts the
words that already rose in the previous pair. The difference is descriptive:
the FDP+ statement of either run does not transfer to a set difference.

Usage:
    python woty_example.py \
        --previous reports/experiments-zh/rmrb_1970s_vs_1980s_B300_resample.json \
        --latest   reports/experiments-zh/rmrb_1980s_vs_1990s_B300_resample.json \
        --previous-label 1980s --latest-label 1990s
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bshct.paths import report_dir  # noqa: E402


def load_rising(path: str) -> tuple[list[dict], str, int]:
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    null = saved["null"]
    records = null.get("records_at_stop")
    if records is None:
        raise SystemExit(f"{path} has no records_at_stop; rerun it with the current pipeline")
    rising = [r for r in records if r["more_frequent_in"] == "period2"]
    return rising, null.get("rule", ""), null.get("n_stop")


def display_token(word: str) -> bool:
    """Minimal presentation filter: drop single characters and numerals.

    Chinese function words and digits dominate the unfiltered token stream;
    this filter is for the displayed table only and is reported alongside the
    unfiltered set size.
    """
    if len(word) <= 1:
        return False
    if any(ch.isdigit() for ch in word):
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--previous", required=True, help="result JSON of the earlier pair")
    ap.add_argument("--latest", required=True, help="result JSON of the later pair")
    ap.add_argument("--previous-label", default="previous period")
    ap.add_argument("--latest-label", default="latest period")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    prev_rising, prev_rule, prev_stop = load_rising(args.previous)
    latest_rising, latest_rule, latest_stop = load_rising(args.latest)
    prev_set = {r["word"] for r in prev_rising}
    latest_set = {r["word"] for r in latest_rising}
    emerging = [r for r in latest_rising if r["word"] not in prev_set]
    emerging_display = [r for r in emerging if display_token(r["word"])]
    emerging_display.sort(key=lambda r: r["p"])

    out_dir = report_dir("woty")
    os.makedirs(out_dir, exist_ok=True)
    stem = f"emerging_{args.latest_label.replace('-', '')}"
    csv_path = os.path.join(out_dir, f"{stem}.csv")
    md_path = os.path.join(out_dir, f"{stem}.md")

    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["word", "p", "count_period1", "count_period2", "log2_ratio"],
        )
        writer.writeheader()
        for record in emerging_display:
            writer.writerow({
                "word": record["word"],
                "p": record["p"],
                "count_period1": record["count_period1"],
                "count_period2": record["count_period2"],
                "log2_ratio": record["log2_ratio_period2_vs_period1"],
            })

    lines = [
        f"# Newly emerging words: {args.latest_label}",
        "",
        f"- Previous pair: `{os.path.basename(args.previous)}` "
        f"(stop n={prev_stop}, rule {prev_rule}); rising in "
        f"{args.previous_label}: {len(prev_set):,}.",
        f"- Latest pair: `{os.path.basename(args.latest)}` "
        f"(stop n={latest_stop}, rule {latest_rule}); rising in "
        f"{args.latest_label}: {len(latest_set):,}.",
        f"- Difference (rising in {args.latest_label}, not already rising in "
        f"{args.previous_label}): {len(emerging):,}.",
        f"- After the display filter (drop single characters and numerals): "
        f"{len(emerging_display):,}.",
        "",
        "The FDP+ statement of either run does not transfer to this set difference.",
        "",
        "| word | p | log2 ratio (latest vs previous) |",
        "|---|---:|---:|",
    ]
    lines += [
        f"| {r['word']} | {'<1e-300' if r['p'] == 0 else format(r['p'], '.3g')} | "
        f"{r['log2_ratio_period2_vs_period1']:+.2f} |"
        for r in emerging_display[:args.top]
    ]
    with open(md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    print(f"rising previous={len(prev_set):,} latest={len(latest_set):,} "
          f"emerging={len(emerging):,} display={len(emerging_display):,}")
    print(f"[out] {md_path}")
    print(f"[out] {csv_path}")


if __name__ == "__main__":
    main()
