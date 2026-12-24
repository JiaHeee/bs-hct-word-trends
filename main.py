# -*- coding: utf-8 -*-
"""main.py - single entry point for the whole experiment suite.

One command drives every corpus track (COCA fiction / news, Chronicling
America, People's Daily) and controls output:

    python main.py list                       # show registered experiments
    python main.py run fic                    # COCA fiction main pair
    python main.py run news ca zh             # several tracks at once
    python main.py run all                    # everything
    python main.py run fic --no-plot          # JSON only, no figures
    python main.py run fic --show             # save figure AND display it
    python main.py run fic --B 500 --seed 3   # override B / seed
    python main.py run zh --max-per-year 300  # subsample for a quick smoke test

Figures are written under reports/experiments*/ by default (--plot);
use --no-plot to skip figure generation entirely, --show to also open
an interactive window (needs a GUI-capable matplotlib backend).
--show-plot is an accepted alias for --show.
--max-per-year caps the per-year article count loaded by the Chinese /
newspaper tracks (None = use each experiment's registry default).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from bshct import ExperimentConfig, run_period_pair  # noqa: E402
from bshct.paths import data_dir, report_dir  # noqa: E402

DIR_COCA = data_dir("data")
DIR_CA = data_dir("data-en-ca")
DIR_ZH = data_dir("data-zh", "rmrb")
OUT_COCA = report_dir("experiments")
OUT_CA = report_dir("experiments-en-ca")
OUT_ZH = report_dir("experiments-zh")


@dataclass
class RunSpec:
    """One concrete BS-HCT run inside a corpus track."""
    run_id: str
    desc: str
    corpus: str                    # "coca" | "ca" | "zh"
    cfg: dict = field(default_factory=dict)    # ExperimentConfig overrides
    loader: dict | None = None     # loader kwargs for pre-loaded corpora
    out_dir: str = ""


# ---------------------------------------------------------------------------
# Registry: corpus tracks -> list of runs (mirrors the thesis experiment plan)
# ---------------------------------------------------------------------------
REGISTRY: dict[str, list[RunSpec]] = {
    "fic": [
        RunSpec(
            run_id="fic-doc",
            desc="fiction 1880s vs 1890s, document-level (main English track)",
            corpus="coca",
            cfg=dict(genre="fic", period1="1880s", period2="1890s",
                     min_count=5, min_tokens=500, chunk_size=5000),
            out_dir=OUT_COCA,
        ),
        RunSpec(
            run_id="fic-cluster",
            desc="fiction 1880s vs 1890s, source-cluster (sensitivity; starved at D=4)",
            corpus="coca",
            cfg=dict(genre="fic", period1="1880s", period2="1890s",
                     min_count=5, min_tokens=500, chunk_size=5000,
                     resample_unit="source"),
            out_dir=OUT_COCA,
        ),
    ],
    "news": [
        RunSpec(
            run_id="news-doc",
            desc="news 1880s vs 1890s, document-level (low-token control)",
            corpus="coca",
            cfg=dict(genre="news", period1="1880s", period2="1890s",
                     min_count=3, min_tokens=30, chunk_size=0,
                     tag_extra="_mc3"),
            out_dir=OUT_COCA,
        ),
    ],
    "ca": [
        RunSpec(
            run_id="ca-doc",
            desc="Chronicling America 1880-83 vs 1890-93, document-level",
            corpus="ca",
            cfg=dict(genre="ca", period1="1880-1883", period2="1890-1893",
                     min_count=20, chunk_size=0, resample_unit="document"),
            loader=dict(years1=range(1880, 1884), years2=range(1890, 1894),
                        min_tokens=30, filter_ocr_fragments=False),
            out_dir=OUT_CA,
        ),
        RunSpec(
            run_id="ca-clean",
            desc="Chronicling America, OCR-fragment filtered (format confound)",
            corpus="ca",
            cfg=dict(genre="ca-clean", period1="1880-1883", period2="1890-1893",
                     min_count=20, chunk_size=0, resample_unit="document"),
            loader=dict(years1=range(1880, 1884), years2=range(1890, 1894),
                        min_tokens=30, filter_ocr_fragments=True),
            out_dir=OUT_CA,
        ),
        RunSpec(
            run_id="ca-cluster",
            desc="Chronicling America, clustered by newspaper title",
            corpus="ca",
            cfg=dict(genre="ca", period1="1880-1883", period2="1890-1893",
                     min_count=20, chunk_size=0, resample_unit="source"),
            loader=dict(years1=range(1880, 1884), years2=range(1890, 1894),
                        min_tokens=30, filter_ocr_fragments=False),
            out_dir=OUT_CA,
        ),
    ],
    "zh": [
        RunSpec(
            run_id="zh-decades",
            desc="People's Daily 1970s vs 1980s, full decades",
            corpus="zh",
            cfg=dict(genre="rmrb", period1="1970s", period2="1980s",
                     min_count=20, chunk_size=0),
            loader=dict(years1=range(1970, 1980), years2=range(1980, 1990),
                        min_tokens=50, max_per_year=5000),
            out_dir=OUT_ZH,
        ),
        RunSpec(
            run_id="zh-window",
            desc="People's Daily 1978-79 vs 1980-81, reform-boundary window",
            corpus="zh",
            cfg=dict(genre="rmrb", period1="1978-1979", period2="1980-1981",
                     min_count=20, chunk_size=0,
                     tag_extra="_window"),
            loader=dict(years1=range(1978, 1980), years2=range(1980, 1982),
                        min_tokens=50, max_per_year=3000),
            out_dir=OUT_ZH,
        ),
    ],
}

LOADER_FN = {}


def _loaders():
    """Lazy imports so jieba / CA data are only touched when those tracks run."""
    if not LOADER_FN:
        from bshct.io_ca import load_ca_articles
        from bshct.io_zh import load_peoples_daily
        LOADER_FN["ca"] = load_ca_articles
        LOADER_FN["zh"] = load_peoples_daily
    return LOADER_FN


def run_one(spec: RunSpec, B: int, seed: int, plot: bool, show: bool,
            max_per_year: int | None = None, null_type: str = "split") -> None:
    print("=" * 72)
    print(f"[{spec.run_id}] {spec.desc}")
    cfg = ExperimentConfig(B=B, seed=seed, null_type=null_type, **spec.cfg)

    docs_pair = None
    data_dir = DIR_COCA  # default; overridden by pre-loaded corpora below
    if spec.corpus in ("ca", "zh"):
        fn = _loaders()[spec.corpus]
        data_dir = DIR_CA if spec.corpus == "ca" else DIR_ZH
        ld = dict(spec.loader or {})
        seed_off = 0 if spec.corpus == "ca" else 100
        cap = max_per_year if max_per_year is not None else ld.get("max_per_year")

        def _load(years, seed_delta: int):
            kw = dict(min_tokens=ld["min_tokens"],
                      max_per_year=cap,
                      seed=seed + seed_off + seed_delta)
            if spec.corpus == "ca":  # load_ca_articles only
                kw["filter_ocr_fragments"] = ld.get("filter_ocr_fragments", False)
            return fn(data_dir, years, **kw)

        docs_pair = (_load(ld["years1"], 0), _load(ld["years2"], 1))
        data_dir = DIR_COCA  # unused once docs_pair is provided

    t0 = time.time()
    out = run_period_pair(cfg, data_dir, spec.out_dir, docs_pair=docs_pair,
                          plot=plot, show=show)
    init = out.res.initial
    curve = out.res.curve
    n0 = out.null.n0_curve if out.null else []
    print(f"[result] D={out.mats.docs_1}/{out.mats.docs_2} "
          f"tokens={out.mats.n_tokens_1:,}/{out.mats.n_tokens_2:,} "
          f"vocab={len(out.mats.vocab):,} | HCT selected={init['n_selected']:,} "
          f"(HC={init['hc']:.1f}) | N_hat({B})={curve[-1]} "
          f"N0_hat({B})={n0[-1] if n0 else '-'}")
    if out.n_stop is not None:
        mask = out.res.stable_at(out.n_stop)
        words = [out.mats.vocab[j] for j in np.flatnonzero(mask)]
        print(f"[stop] n={out.n_stop}, words@stop={len(words)}: "
              f"{', '.join(words[:30])}")
    print(f"[done] {time.time() - t0:.1f}s, "
          f"json={os.path.basename(out.json_path)}, "
          f"png={os.path.basename(out.png_path) if out.png_path else '(none)'}")


def cmd_list() -> None:
    print("Registered experiment tracks (run with: python main.py run <name>):")
    for name, runs in REGISTRY.items():
        print(f"\n  {name}  ({len(runs)} run(s))")
        for r in runs:
            print(f"    - {r.run_id:<12} {r.desc}")
    print("\n  all  = every track above")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "run"])
    ap.add_argument("experiments", nargs="*",
                    help="track names: fic | news | ca | zh | all")
    ap.add_argument("--B", type=int, default=300, help="bootstrap iterations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-per-year", type=int, default=None,
                    help="cap per-year articles for ca/zh tracks "
                         "(None = registry default; small values give a quick trial run)")
    ap.add_argument("--null-type", choices=["split", "resample"], default="split",
                    help="within-period null construction (default: split)")
    plot_grp = ap.add_mutually_exclusive_group()
    plot_grp.add_argument("--plot", dest="plot", action="store_true", default=True,
                          help="save figures (default)")
    plot_grp.add_argument("--no-plot", dest="plot", action="store_false",
                          help="skip figure generation (JSON only)")
    ap.add_argument("--show", "--show-plot", dest="show", action="store_true",
                    help="also display figures on screen (needs GUI backend)")
    args = ap.parse_args()

    if args.cmd == "list":
        cmd_list()
        return
    names = args.experiments or ["fic"]
    if "all" in names:
        names = list(REGISTRY.keys())
    for name in names:
        if name not in REGISTRY:
            print(f"[skip] unknown track '{name}' (try: list)")
            continue
        for i, spec in enumerate(REGISTRY[name]):
            # The two zh runs must share the same per-decade sampling seeds
            # (100, 101, ...) so the 1980s sample is identical across pairs.
            seed = args.seed if name == "zh" else args.seed + 10 * i
            run_one(spec, B=args.B, seed=seed,
                    plot=args.plot, show=args.show,
                    max_per_year=args.max_per_year,
                    null_type=args.null_type)


if __name__ == "__main__":
    main()
