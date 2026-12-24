# -*- coding: utf-8 -*-
"""bshct.report - result serialisation and survival-curve plots."""
from __future__ import annotations

import json
import os
from typing import Sequence

import numpy as np

from .bootstrap import SurvivalResult
from .counts import CountMatrices
from .nulls import NullResult, fdp_plus, stopping_point


def top_stable_words(res: SurvivalResult, mats: CountMatrices, k: int = 20):
    """Stable words ordered by pre-selection binomial p-value (BS-HCT Table 2 logic)."""
    pvals = res.initial["pvals"]
    idx = [mats.word_index[w] for w in res.stable_words]
    order = sorted(idx, key=lambda j: pvals[j])
    return [(mats.vocab[j], float(pvals[j])) for j in order[:k]]


def word_records(words: Sequence[str], res: SurvivalResult, mats: CountMatrices) -> list[dict]:
    """Attach counts, direction and a smoothed log2 frequency ratio to words.

    The ratio is period 2 versus period 1, with a 0.5 pseudo-count per
    vocabulary item. Positive values therefore mean more frequent in period 2.
    P-values come from the full-data run used to order the reported list.
    """
    c1 = np.asarray(mats.D1.sum(axis=0)).ravel()
    c2 = np.asarray(mats.D2.sum(axis=0)).ravel()
    vocab_size = len(mats.vocab)
    denom1 = mats.n_tokens_1 + 0.5 * vocab_size
    denom2 = mats.n_tokens_2 + 0.5 * vocab_size
    pvals = res.initial["pvals"]
    records = []
    for word in words:
        j = mats.word_index[word]
        log2_ratio = float(np.log2(((c2[j] + 0.5) / denom2) /
                                   ((c1[j] + 0.5) / denom1)))
        records.append({
            "word": word,
            "p": float(pvals[j]),
            "count_period1": int(c1[j]),
            "count_period2": int(c2[j]),
            "more_frequent_in": "period2" if log2_ratio > 0 else "period1",
            "log2_ratio_period2_vs_period1": log2_ratio,
        })
    return records


def save_results(
    res: SurvivalResult,
    mats: CountMatrices,
    out_dir: str,
    tag: str,
    null: "NullResult | None" = None,
    q: float | None = None,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "tag": tag,
        "B": res.B,
        "gamma0": res.gamma0,
        "meta": res.meta,
        "initial": {
            "n_selected": res.initial["n_selected"],
            "hc": res.initial["hc"],
            "threshold": res.initial["threshold"],
        },
        "curve": res.curve,
        "selections": res.selections,
        "stable_words": res.stable_words,
        "stable_count": len(res.stable_words),
        "top_by_pvalue": [
            {"word": w, "p": p} for w, p in top_stable_words(res, mats, k=50)
        ],
    }
    if null is not None:
        fdp = fdp_plus(res.curve, null.n0_curve)
        n_stop, rule = stopping_point(null.n0_curve, fdp, q=q)
        mask = res.stable_at(n_stop)
        stop_words = [mats.vocab[j] for j in np.flatnonzero(mask)]
        pvals = res.initial["pvals"]
        stop_words_sorted = sorted(stop_words, key=lambda w: pvals[mats.word_index[w]])
        payload["null"] = {
            "construction": null.kind,
            "n0_curve": null.n0_curve,
            "null_curves": null.curves,
            "fdp_plus": [float(x) for x in fdp],
            "n_stop": int(n_stop),
            "rule": rule,
            "q": q,
            "n_stable_at_stop": len(stop_words),
            "words_at_stop": stop_words_sorted,
            "records_at_stop": word_records(stop_words_sorted, res, mats),
            "words_at_stop_top20": stop_words_sorted[:20],
            "words_at_stop_bottom5": stop_words_sorted[-5:],
        }
    path = os.path.join(out_dir, f"{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def plot_survival(
    res: SurvivalResult,
    out_path: str,
    title: str = "",
    n0_curve: Sequence[int] | None = None,
    fdp: Sequence[float] | None = None,
    n_stop: int | None = None,
    null_label: str = "split null",
    show: bool = False,
    backend: str | None = "Agg",
) -> str:
    """Render the survival curve and save it to ``out_path``.

    ``backend=None`` lets matplotlib pick its default (interactive) backend,
    which combined with ``show=True`` displays the figure on screen instead of
    only writing the file. ``backend="Agg"`` (default) is headless-safe.
    """
    import matplotlib

    if backend is not None:
        matplotlib.use(backend)
    import matplotlib.pyplot as plt

    n = np.arange(len(res.curve))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(n, res.curve, color="#c0392b", lw=2, label=r"$\hat N(n)$ (test)")
    if n0_curve is not None:
        ax.plot(n, np.asarray(n0_curve), color="#2c3e50", lw=1.6, ls="--",
                label=rf"$\hat N_0(n)$ ({null_label}, max)")
    ax.plot(n[1:], res.selections, color="#7f8c8d", lw=1, alpha=0.5,
            label=r"$|S_n|$ (per resample)")
    if n_stop is not None:
        ax.axvline(n_stop, color="#27ae60", lw=1.2, ls=":")
        ax.annotate(f"stop n={n_stop}", xy=(n_stop, ax.get_ylim()[1] * 0.6),
                    xytext=(6, 0), textcoords="offset points", color="#27ae60", fontsize=9)
    ax.set_xlabel("n (bootstrap iterations)")
    ax.set_ylabel("# surviving words")
    ax.set_title(title or "BS-HCT survival curve")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    if fdp is not None:
        ax2 = ax.twinx()
        ax2.plot(n, np.asarray(fdp), color="#8e44ad", lw=1.2, alpha=0.8,
                 label=r"$\mathrm{FDP}^+(n)$")
        ax2.set_ylabel(r"$\mathrm{FDP}^+$", color="#8e44ad")
        ax2.tick_params(axis="y", colors="#8e44ad")
        ax2.legend(frameon=False, loc="center right")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    if show:
        # matplotlib.use() is process-global: a previous headless call may have
        # pinned us to Agg. Detect non-interactive backends and degrade to a
        # clear message instead of emitting matplotlib's FigureCanvasAgg warning.
        non_interactive = {"agg", "pdf", "svg", "ps", "cairo", "template"}
        if matplotlib.get_backend().lower() in non_interactive:
            print(f"  [plot] backend '{matplotlib.get_backend()}' is "
                  f"non-interactive; figure saved to {out_path} "
                  f"(run with a GUI backend to display it)")
        else:
            try:
                plt.show()
            except Exception:
                print(f"  [plot] interactive display unavailable; "
                      f"see saved file {out_path}")
    plt.close(fig)
    return out_path
