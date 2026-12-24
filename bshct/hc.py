# -*- coding: utf-8 -*-
"""bshct.hc - higher criticism thresholding (HC-dagger variant)."""
from __future__ import annotations

import numpy as np

try:
    from twosample import bin_allocation_test
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "twosample is required: pip install two-sample-binomial "
        "(scipy~=1.11.4 is compatible)"
    ) from exc

from .counts import CountMatrices


def hc_threshold(pvals: np.ndarray, gamma0: float = 0.35):
    """HC-dagger threshold.

    z_i = sqrt(N) * (i/N - p_(i)) / sqrt((i/N)(1 - i/N)),
    maximised over i <= gamma0*N with the HC-dagger restriction
    p_(i) >= 1/N (Li & Siegmund 2015; Kipnis 2022; BS-HCT).

    Returns (hc_value, t_star, i_star_1based, selected_mask).
    """
    p = np.asarray(pvals, dtype=float)
    p = p[~np.isnan(p)]
    N = p.size
    if N == 0:
        return 0.0, 1.0, None, np.zeros(0, dtype=bool)
    p_sorted = np.sort(p)
    i = np.arange(1, N + 1, dtype=float)
    denom = np.sqrt((i / N) * (1.0 - i / N))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.sqrt(N) * (i / N - p_sorted) / denom
    i_max = max(1, int(np.floor(gamma0 * N)))
    window = np.arange(N) < i_max
    valid = window & (p_sorted >= 1.0 / N)
    if not valid.any():
        valid = window
    z_valid = np.where(valid, z, -np.inf)
    k = int(np.argmax(z_valid))
    hc_val, t_star = float(z[k]), float(p_sorted[k])
    return hc_val, t_star, k + 1, np.asarray(pvals, float) <= t_star


def hct_on_counts(c1: np.ndarray, c2: np.ndarray, gamma0: float = 0.35):
    """One HCT run on two aligned count vectors. Returns (selected_mask, pvals, hc, t*)."""
    pvals = bin_allocation_test(
        np.asarray(c1, dtype=float), np.asarray(c2, dtype=float), alt="two-sided"
    )
    hc_val, t_star, i_star, mask = hc_threshold(pvals, gamma0=gamma0)
    return mask, pvals, hc_val, t_star


def hct_full(mats: CountMatrices, gamma0: float = 0.35):
    """HCT on the full (un-resampled) pair."""
    c1 = np.asarray(mats.D1.sum(axis=0)).ravel()
    c2 = np.asarray(mats.D2.sum(axis=0)).ravel()
    mask, pvals, hc_val, t_star = hct_on_counts(c1, c2, gamma0=gamma0)
    return {
        "mask": mask,
        "pvals": pvals,
        "hc": hc_val,
        "threshold": t_star,
        "n_selected": int(mask.sum()),
    }
