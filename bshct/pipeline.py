# -*- coding: utf-8 -*-
"""bshct.pipeline - high-level experiment orchestration.

One function, `run_period_pair`, wires the whole flow:
load -> chunk -> count matrices -> HCT -> survival -> split null ->
FDP+/stopping -> save JSON + plot. The CLI is a thin wrapper around it;
notebooks and batch scripts can call it directly with different configs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .bootstrap import SurvivalResult, run_survival
from .counts import CountMatrices, build_count_matrices
from .io import load_documents
from .nulls import NullResult, fdp_plus, run_resample_null, run_split_null, stopping_point
from .preprocess import chunk_documents, source_blocks
from .report import plot_survival, save_results


@dataclass
class ExperimentConfig:
    genre: str | None = "fic"       # None = pooled genres
    period1: str = "1880s"
    period2: str = "1890s"
    B: int = 200
    gamma0: float = 0.35
    min_count: int = 10
    min_tokens: int = 500
    chunk_size: int = 5000          # 0 disables chunking
    seed: int = 0
    with_null: bool = True
    null_type: str = "split"          # "split" | "resample"
    q: float = 0.1
    drop_proper_nouns: bool = False
    resample_unit: str = "document"  # "document" | "source" (cluster bootstrap)
    tag_extra: str = ""              # free-form suffix to keep runs separate

    def tag(self) -> str:
        g = self.genre or "all"
        t = f"{g}_{self.period1}_vs_{self.period2}_B{self.B}"
        if self.drop_proper_nouns:
            t += "_noproper"
        if self.resample_unit == "source":
            t += "_cluster"
        if self.with_null and self.null_type != "split":
            t += f"_{self.null_type}"
        if self.tag_extra:
            t += self.tag_extra
        return t


@dataclass
class ExperimentOutput:
    res: SurvivalResult
    mats: CountMatrices
    null: NullResult | None
    n_stop: int | None
    fdp: np.ndarray | None
    json_path: str
    png_path: str | None
    elapsed_s: float


def run_period_pair(
    cfg: ExperimentConfig,
    data_dir: str,
    out_dir: str,
    verbose: bool = True,
    docs_pair: tuple[list, list] | None = None,
    plot: bool = True,
    show: bool = False,
) -> ExperimentOutput:
    t0 = time.time()

    if docs_pair is not None:
        # Pre-loaded docs (e.g. Chinese corpora via bshct.io_zh) -
        # bypass the English file-layout loader entirely.
        d1, d2 = docs_pair
    else:
        d1 = load_documents(data_dir, genre=cfg.genre, period=cfg.period1,
                            min_tokens=cfg.min_tokens,
                            drop_mid_sentence_caps=cfg.drop_proper_nouns)
        d2 = load_documents(data_dir, genre=cfg.genre, period=cfg.period2,
                            min_tokens=cfg.min_tokens,
                            drop_mid_sentence_caps=cfg.drop_proper_nouns)
    if verbose:
        print(f"[load] {cfg.period1}: {len(d1)} docs, "
              f"{sum(len(d.tokens) for d in d1):,} tokens")
        print(f"[load] {cfg.period2}: {len(d2)} docs, "
              f"{sum(len(d.tokens) for d in d2):,} tokens")
    if not d1 or not d2:
        raise SystemExit("empty period - check genre/period arguments")

    if cfg.chunk_size > 0:
        d1, d2 = chunk_documents(d1, cfg.chunk_size), chunk_documents(d2, cfg.chunk_size)
        if verbose:
            print(f"[chunk] {cfg.period1}: {len(d1)} units; {cfg.period2}: {len(d2)} units")

    blocks1 = blocks2 = None
    if cfg.resample_unit == "source":
        blocks1, blocks2 = source_blocks(d1), source_blocks(d2)
        if verbose:
            print(f"[cluster] {cfg.period1}: {len(np.unique(blocks1))} sources; "
                  f"{cfg.period2}: {len(np.unique(blocks2))} sources")

    mats = build_count_matrices(d1, d2, min_count=cfg.min_count)
    if verbose:
        print(f"[vocab] {len(mats.vocab):,} words (min_count={cfg.min_count})")
        print("[hct] full-data selection + survival ...")

    res = run_survival(mats, B=cfg.B, gamma0=cfg.gamma0, seed=cfg.seed,
                       blocks1=blocks1, blocks2=blocks2, verbose=verbose)
    init = res.initial
    if verbose:
        print(f"[hct] full-data: HC={init['hc']:.2f}, "
              f"threshold={init['threshold']:.2e}, selected={init['n_selected']}")
        print(f"[survival] N_hat({cfg.B})={res.curve[-1]}, "
              f"stable share={len(res.stable_words)/max(init['n_selected'],1):.1%}")

    null = None
    n_stop = None
    fdp = None
    if cfg.with_null:
        if verbose:
            print(f"[null] {cfg.null_type} construction ...")
        null_fn = {"split": run_split_null, "resample": run_resample_null}.get(cfg.null_type)
        if null_fn is None:
            raise ValueError(f"unknown null_type: {cfg.null_type!r}")
        null = null_fn(mats, B=cfg.B, gamma0=cfg.gamma0, seed=cfg.seed + 1000,
                       blocks1=blocks1, blocks2=blocks2, verbose=verbose)
        fdp = fdp_plus(res.curve, null.n0_curve)
        n_stop, rule = stopping_point(null.n0_curve, fdp, q=cfg.q)
        if verbose:
            print(f"[null] N0_hat(n=1..10)={null.n0_curve[1:11]}, "
                  f"N0_hat({cfg.B})={null.n0_curve[-1]}")
            print(f"[stop] rule={rule}  n_stop={n_stop}")

    tag = cfg.tag()
    json_path = save_results(res, mats, out_dir, tag, null=null, q=cfg.q)
    png_path = None
    if plot:
        png_path = plot_survival(
            res,
            f"{out_dir.rstrip('/')}/{tag}.png",
            title=f"BS-HCT survival: {cfg.genre or 'all'} {cfg.period1} vs {cfg.period2}"
                  + (f" [{cfg.resample_unit}-level]" if cfg.resample_unit == "source" else ""),
            n0_curve=null.n0_curve if null else None,
            fdp=fdp,
            n_stop=n_stop,
            null_label=f"{cfg.null_type} null",
            show=show,
            backend=None if show else "Agg",
        )
    if verbose:
        print(f"[out] {json_path}")
        if png_path:
            print(f"[out] {png_path}")
        elif not plot:
            print("[out] (plot disabled)")

    return ExperimentOutput(
        res=res, mats=mats, null=null, n_stop=n_stop, fdp=fdp,
        json_path=json_path, png_path=png_path, elapsed_s=time.time() - t0,
    )
