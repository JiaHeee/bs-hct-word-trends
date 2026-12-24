# -*- coding: utf-8 -*-
"""bshct.nulls - within-period null construction, FDP+ and stopping rules."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .bootstrap import run_survival
from .counts import CountMatrices


@dataclass
class NullResult:
    curves: list[list[int]]      # one curve per null instance
    n0_curve: list[int]          # pointwise max across null instances
    kind: str = "split"          # construction used for this null


def run_split_null(
    mats: CountMatrices,
    B: int = 200,
    gamma0: float = 0.35,
    seed: int = 1,
    blocks1: np.ndarray | None = None,
    blocks2: np.ndarray | None = None,
    verbose: bool = True,
) -> NullResult:
    """BS-HCT split-construction null: shuffle each period, halve, compare halves.

    Two null instances are used - one per input period - and N0_hat(n) is the
    pointwise maximum over them (BS-HCT Section 2.3: conservative choice).

    When blocks are given, the split is cluster-aware: whole blocks are
    assigned to one side, so chunks of the same source document never appear
    on both sides of a null comparison (would contaminate the null).
    Within each null instance, bootstrap resampling stays cluster-level.
    """
    rng = np.random.default_rng(seed)
    curves: list[list[int]] = []
    for label, D, blocks in (("period1", mats.D1, blocks1), ("period2", mats.D2, blocks2)):
        n = D.shape[0]
        if n < 4:
            raise ValueError(f"{label}: need >= 4 document units for a split null, got {n}")

        if blocks is not None:
            uniq = np.unique(blocks)
            if len(uniq) < 2:
                raise ValueError(f"{label}: need >= 2 blocks for a cluster-aware split null")
            perm_blocks = rng.permutation(uniq)
            half_b = len(uniq) // 2
            rows_a = np.flatnonzero(np.isin(blocks, perm_blocks[:half_b]))
            rows_b = np.flatnonzero(np.isin(blocks, perm_blocks[half_b:]))
            Da, Db = D[rows_a], D[rows_b]
            # keep original block ids within each side so the null's own
            # bootstrap still resamples whole source documents
            sub_blocks1 = blocks[rows_a]
            sub_blocks2 = blocks[rows_b]
        else:
            perm = rng.permutation(n)
            half = n // 2
            Da, Db = D[perm[:half]], D[perm[half:]]
            sub_blocks1 = sub_blocks2 = None

        m = CountMatrices(
            vocab=mats.vocab,
            word_index=mats.word_index,
            D1=Da,
            D2=Db,
            n_tokens_1=int(Da.sum()),
            n_tokens_2=int(Db.sum()),
            docs_1=int(Da.shape[0]),
            docs_2=int(Db.shape[0]),
            min_count=mats.min_count,
        )
        if verbose:
            unit = "blocks" if blocks is not None else "units"
            print(f"  [null:{label}] {Da.shape[0]} vs {Db.shape[0]} rows ({unit}-aware split)")
        res = run_survival(
            m, B=B, gamma0=gamma0, seed=int(rng.integers(1 << 31)),
            blocks1=sub_blocks1, blocks2=sub_blocks2, verbose=False,
        )
        curves.append(res.curve)

    n0 = np.maximum.reduce([np.asarray(c) for c in curves])
    return NullResult(curves=[list(map(int, c)) for c in curves],
                      n0_curve=list(map(int, n0)), kind="split")


def _independent_resample(
    D,
    blocks: np.ndarray | None,
    rng: np.random.Generator,
):
    """Draw one same-sized sample, optionally drawing whole source clusters.

    Repeated cluster draws receive fresh block ids. This is necessary because
    two copies of one source are separate draws in the null's subsequent
    bootstrap, rather than one permanently merged cluster.
    """
    if blocks is None:
        rows = rng.integers(0, D.shape[0], size=D.shape[0])
        return D[rows], None

    unique = np.unique(blocks)
    chosen = rng.choice(unique, size=len(unique), replace=True)
    row_parts = []
    new_blocks = []
    for new_id, block in enumerate(chosen):
        rows = np.flatnonzero(blocks == block)
        row_parts.append(rows)
        new_blocks.extend([new_id] * len(rows))
    rows = np.concatenate(row_parts)
    return D[rows], np.asarray(new_blocks)


def run_resample_null(
    mats: CountMatrices,
    B: int = 200,
    gamma0: float = 0.35,
    seed: int = 1,
    blocks1: np.ndarray | None = None,
    blocks2: np.ndarray | None = None,
    verbose: bool = True,
) -> NullResult:
    """Within-period null using two independent with-replacement resamples.

    Unlike the split construction, both sides retain the original number of
    independent units D. There are still two null instances (one per period),
    and their curves are combined by the same pointwise maximum.
    """
    rng = np.random.default_rng(seed)
    curves: list[list[int]] = []
    for label, D, blocks in (("period1", mats.D1, blocks1),
                             ("period2", mats.D2, blocks2)):
        Da, sub_blocks1 = _independent_resample(D, blocks, rng)
        Db, sub_blocks2 = _independent_resample(D, blocks, rng)
        m = CountMatrices(
            vocab=mats.vocab,
            word_index=mats.word_index,
            D1=Da,
            D2=Db,
            n_tokens_1=int(Da.sum()),
            n_tokens_2=int(Db.sum()),
            docs_1=int(Da.shape[0]),
            docs_2=int(Db.shape[0]),
            min_count=mats.min_count,
        )
        if verbose:
            unit = "source clusters" if blocks is not None else "units"
            n_units = len(np.unique(blocks)) if blocks is not None else D.shape[0]
            print(f"  [null:{label}] two resamples of {n_units} {unit}; "
                  f"rows {Da.shape[0]} vs {Db.shape[0]}")
        res = run_survival(
            m, B=B, gamma0=gamma0, seed=int(rng.integers(1 << 31)),
            blocks1=sub_blocks1, blocks2=sub_blocks2, verbose=False,
        )
        curves.append(res.curve)

    n0 = np.maximum.reduce([np.asarray(c) for c in curves])
    return NullResult(curves=[list(map(int, c)) for c in curves],
                      n0_curve=list(map(int, n0)), kind="resample")


def fdp_plus(curve: Sequence[int], n0_curve: Sequence[int]) -> np.ndarray:
    """FDP+ estimator, BS-HCT eq. (2):  (1 + N0_hat(n)) / max(N_hat(n), 1)."""
    n_hat = np.asarray(curve, dtype=float)
    n0 = np.asarray(n0_curve, dtype=float)
    return (1.0 + n0) / np.maximum(n_hat, 1.0)


def stopping_point(n0_curve: Sequence[int], fdp: Sequence[float], q: float | None = None):
    """BS-HCT stopping rule.

    Rule A (default): smallest n >= 1 with N0_hat(n) == 0.
    Rule B: smallest n >= 1 with FDP+(n) <= q (used if Rule A is never met).
    Returns (n_stop, rule_name).
    """
    n0 = np.asarray(n0_curve)
    for n in range(1, len(n0)):
        if n0[n] == 0:
            return n, "N0=0"
    if q is not None:
        f = np.asarray(fdp)
        ok = np.flatnonzero(f[1:] <= q)
        if ok.size:
            return int(ok[0] + 1), f"FDP+<={q}"
    return len(n0) - 1, "not met (max B used)"
