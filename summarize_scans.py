# -*- coding: utf-8 -*-
"""summarize_scans.py - turn a batch-scan manifest into a markdown report.

Reads reports/experiments-<dir>/manifest.json written by run_all_decades.py and
classifies every period pair:

  no-null   within-period null could not be formed (fewer than 4 documents on a side)
  empty     N_hat(300) = 0
  below     0 < N_hat(300) <= N0_hat(300)
  above     N_hat(300) > N0_hat(300)

Usage:
    python summarize_scans.py                 # decade scan  -> reports/SCAN-decades.md
    python summarize_scans.py --window 5      # 5-year scan  -> reports/SCAN-window5.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bshct.paths import report_dir  # noqa: E402

DIRS = {10: "experiments-decades", 5: "experiments-window5"}
NAMES = {10: "decades", 5: "window5"}
GENRES = ("mag", "news", "fic", "nf")
ORDER = {"no-null": 0, "empty": 1, "below": 2, "above": 3}


def classify(r: dict) -> str:
    if r["status"] != "ok":
        return "no-null"
    n, n0 = r["N_hat"] or 0, r["N0_hat"] or 0
    if n == 0:
        return "empty"
    return "above" if n > n0 else "below"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window", type=int, choices=(10, 5), default=10)
    args = ap.parse_args()
    src = report_dir(DIRS[args.window], "manifest.json")
    m = json.load(open(src, encoding="utf-8"))
    for r in m:
        r["_cls"] = classify(r)

    L: list[str] = []
    L.append(f"# COCA sample: scan of every adjacent {args.window}-year period pair\n")
    L.append(f"Source: `reports/{DIRS[args.window]}/manifest.json`, {len(m)} pairs, "
             "settings fixed across pairs (whole documents as units, min count 5, "
             "min 30 tokens per document, B=300, one seed per pair).\n")
    L.append("N-hat is the number of words surviving all 300 resamples; N0-hat is the "
             "within-period null. A pair with fewer than 4 documents on either side has no "
             "null, and its N-hat is not calibrated: with one document every resample "
             "draws the same text, so every selected word survives.\n")

    L.append("## Pairs by outcome\n")
    L.append("| Genre | Pairs | No null (<4 docs) | N-hat = 0 | 0 < N-hat <= N0-hat | "
             "N-hat > N0-hat | Largest N-hat above null |")
    L.append("|---|---|---|---|---|---|---|")
    tot: Counter = Counter()
    for g in GENRES:
        rows = [r for r in m if r["genre"] == g]
        if not rows:
            continue
        c = Counter(r["_cls"] for r in rows)
        above = [r for r in rows if r["_cls"] == "above"]
        mx = max((r["N_hat"] for r in above), default=0)
        tot.update(c)
        tot["pairs"] += len(rows)
        L.append(f"| {g} | {len(rows)} | {c['no-null']} | {c['empty']} | {c['below']} | "
                 f"{c['above']} | {mx} |")
    above = [r for r in m if r["_cls"] == "above"]
    mx = max((r["N_hat"] for r in above), default=0)
    L.append(f"| **all** | **{tot['pairs']}** | **{tot['no-null']}** | **{tot['empty']}** | "
             f"**{tot['below']}** | **{tot['above']}** | **{mx}** |\n")

    ok = [r for r in m if r["status"] == "ok"]
    if ok:
        big = min(max(r["docs_1"], r["docs_2"]) for r in ok), \
              max(max(r["docs_1"], r["docs_2"]) for r in ok)
        both50 = [r for r in ok if min(r["docs_1"], r["docs_2"]) >= 50]
        L.append("## Document counts among pairs with a computable null\n")
        L.append(f"- Largest number of documents on one side of a pair: {big[1]}.")
        L.append(f"- Pairs with at least 50 documents on both sides: {len(both50)}.")
        for r in both50:
            L.append(f"    - {r['genre']} {r['p1']} vs {r['p2']}: D = {r['docs_1']} / "
                     f"{r['docs_2']}, tokens = {r['tokens_1']:,} / {r['tokens_2']:,}, "
                     f"N-hat = {r['N_hat']}, N0-hat = {r['N0_hat']}")
        L.append("")

    L.append("## Pairs whose selected set exceeds the null\n")
    if above:
        L.append("| Genre | Periods | D | Tokens | N-hat | N0-hat | Stop n |")
        L.append("|---|---|---|---|---|---|---|")
        for r in sorted(above, key=lambda r: (-r["N_hat"], r["genre"])):
            L.append(f"| {r['genre']} | {r['p1']} vs {r['p2']} | {r['docs_1']} / {r['docs_2']} | "
                     f"{r['tokens_1']:,} / {r['tokens_2']:,} | {r['N_hat']} | {r['N0_hat']} | "
                     f"{r['n_stop']} |")
    else:
        L.append("None.")
    L.append("")

    below = [r for r in m if r["_cls"] == "below"]
    L.append("## Pairs with a non-empty selected set no larger than the null\n")
    for r in below:
        L.append(f"- {r['genre']} {r['p1']} vs {r['p2']}: N-hat = {r['N_hat']}, "
                 f"N0-hat = {r['N0_hat']}, D = {r['docs_1']} / {r['docs_2']}")
    L.append("")

    nn = [r for r in m if r["_cls"] == "no-null"]
    L.append("## Pairs without a computable null\n")
    for r in nn:
        L.append(f"- {r['genre']} {r['p1']} vs {r['p2']}: D = {r.get('docs_1', '?')} / "
                 f"{r.get('docs_2', '?')}"
                 + (f", uncalibrated N-hat = {r['N_hat']}" if "N_hat" in r else ""))
    L.append("")

    out = report_dir(f"SCAN-{NAMES[args.window]}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L[:20]))
    print(f"\n[written] {out}")


if __name__ == "__main__":
    main()
