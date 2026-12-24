# -*- coding: utf-8 -*-
"""bshct.bootstrap - document-/cluster-level bootstrap and the survival curve.

The resampling unit is configurable:
* blocks=None   -> resample matrix rows (document/chunk level)
* blocks=array  -> resample unique block ids (cluster level); all rows of a
  chosen block enter together, so chunks of the same source document are
  never split. This is the pseudo-replication fix for chunked corpora.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from .counts import CountMatrices
from .hc import hct_full, hct_on_counts


def _bootstrap_counts(
    D: sparse.csr_matrix,
    rng: np.random.Generator,
    blocks: np.ndarray | None = None,
) -> np.ndarray:
    """Resample resampling units with replacement; return summed counts over vocab."""
    n = D.shape[0]
    if blocks is None:
        idx = rng.integers(0, n, size=n)
        return np.asarray(D[idx].sum(axis=0)).ravel()
    uniq = np.unique(blocks)
    chosen = rng.choice(uniq, size=len(uniq), replace=True)
    rows = np.concatenate([np.flatnonzero(blocks == b) for b in chosen])
    return np.asarray(D[rows].sum(axis=0)).ravel()


@dataclass
class SurvivalResult:
    curve: list[int]                    # N_hat(n), n = 0..B  (n=0 = full-data HCT)
    selections: list[int]               # |S_n| per resample
    stable_words: list[str]             # words surviving all B resamples
    word_survival: dict[str, int]       # selected-count per word across resamples
    fail_n: np.ndarray                  # first n at which each word drops out (0 = never selected)
    B: int
    gamma0: float
    initial: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def stable_at(self, n: int) -> np.ndarray:
        """Boolean mask of words surviving levels 1..n (exact first-n intersection)."""
        return self.fail_n > n


def run_survival(
    mats: CountMatrices,
    B: int = 200,
    gamma0: float = 0.35,
    seed: int = 0,
    blocks1: np.ndarray | None = None,
    blocks2: np.ndarray | None = None,
    verbose: bool = True,
) -> SurvivalResult:
    """Bootstrap survival curve N_hat(n) for a period pair.

    At step n keep words selected by HCT in *all* of the first n resamples,
    so N_hat(n) is non-increasing. `blocks1`/`blocks2` optionally give the
    cluster (source-document) id of each matrix row; when provided,
    resampling draws whole clusters (pseudo-replication-safe bootstrap).

    Null calibration calls this same function on within-period null pairs
    and takes the pointwise maximum of the returned curves for N0_hat(n).
    """
    rng = np.random.default_rng(seed)
    initial = hct_full(mats, gamma0=gamma0)
    survive = initial["mask"].copy()
    curve = [int(survive.sum())]
    selections: list[int] = []
    counts = np.zeros(len(mats.vocab), dtype=np.int32)
    # fail_n semantics: 0 = never in the level-0 candidate set (excluded from
    # all stable sets); B+1 = survived every resample; n = dropped at step n.
    fail_n = np.zeros(len(mats.vocab), dtype=np.int32)
    fail_n[initial["mask"]] = B + 1

    for n in range(1, B + 1):
        c1 = _bootstrap_counts(mats.D1, rng, blocks1)
        c2 = _bootstrap_counts(mats.D2, rng, blocks2)
        mask, _, _, _ = hct_on_counts(c1, c2, gamma0=gamma0)
        counts += mask
        dropped = survive & ~mask
        fail_n[dropped] = n
        survive &= mask
        curve.append(int(survive.sum()))
        selections.append(int(mask.sum()))
        if verbose and (n % 50 == 0 or n == B):
            print(f"  n={n:4d}  |S_n|={mask.sum():6d}  N_hat(n)={survive.sum():6d}")

    sel_idx = np.flatnonzero(survive)
    stable_words = [mats.vocab[j] for j in sel_idx]
    word_survival = {
        mats.vocab[j]: int(counts[j]) for j in np.flatnonzero(counts)
    }
    return SurvivalResult(
        curve=curve,
        selections=selections,
        stable_words=stable_words,
        word_survival=word_survival,
        fail_n=fail_n,
        B=B,
        gamma0=gamma0,
        initial=initial,
        meta={
            "vocab_size": len(mats.vocab),
            "docs_1": mats.docs_1,
            "docs_2": mats.docs_2,
            "tokens_1": mats.n_tokens_1,
            "tokens_2": mats.n_tokens_2,
            "min_count": mats.min_count,
            "seed": int(seed),
            "resample_unit": "cluster" if blocks1 is not None else "document",
            "n_blocks_1": int(len(np.unique(blocks1))) if blocks1 is not None else mats.docs_1,
            "n_blocks_2": int(len(np.unique(blocks2))) if blocks2 is not None else mats.docs_2,
            "selection_rate_first_10": float(np.mean(selections[:10])) if selections else 0.0,
        },
    )
