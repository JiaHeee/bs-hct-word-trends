# -*- coding: utf-8 -*-
"""bshct.counts - vocabulary construction and document x word count matrices."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import sparse


@dataclass
class CountMatrices:
    vocab: list[str]
    word_index: dict[str, int]
    D1: sparse.csr_matrix          # (n_docs_1, V) integer counts per document
    D2: sparse.csr_matrix
    n_tokens_1: int
    n_tokens_2: int
    docs_1: int
    docs_2: int
    min_count: int = 10


def build_count_matrices(
    docs1: Sequence, docs2: Sequence, min_count: int = 10
) -> CountMatrices:
    """Union vocabulary (filtered by total count) + per-document count matrices.

    min_count applies to the pooled count in both periods: words rarer than
    this cannot yield informative binomial tests and only inflate V.
    """
    totals: Counter = Counter()
    per_doc1: list[Counter] = []
    per_doc2: list[Counter] = []
    for group, sink in ((docs1, per_doc1), (docs2, per_doc2)):
        for d in group:
            c = Counter(d.tokens)
            sink.append(c)
            totals.update(c)

    vocab = [w for w, n in totals.items() if n >= min_count]
    vocab.sort(key=lambda w: (-totals[w], w))     # frequent first: stable ordering
    word_index = {w: i for i, w in enumerate(vocab)}

    def to_matrix(counters: list[Counter]) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for r, c in enumerate(counters):
            for w, n in c.items():
                j = word_index.get(w)
                if j is not None:
                    rows.append(r)
                    cols.append(j)
                    vals.append(n)
        return sparse.csr_matrix(
            (np.asarray(vals, dtype=np.int32), (rows, cols)),
            shape=(len(counters), len(vocab)),
            dtype=np.int32,
        )

    return CountMatrices(
        vocab=vocab,
        word_index=word_index,
        D1=to_matrix(per_doc1),
        D2=to_matrix(per_doc2),
        n_tokens_1=sum(sum(c.values()) for c in per_doc1),
        n_tokens_2=sum(sum(c.values()) for c in per_doc2),
        docs_1=len(per_doc1),
        docs_2=len(per_doc2),
        min_count=min_count,
    )


def mats_from_rows(mats: CountMatrices, rows1: np.ndarray, rows2: np.ndarray) -> CountMatrices:
    """Rebuild CountMatrices from selected document rows (shared vocabulary)."""
    D1 = mats.D1[rows1]
    D2 = mats.D2[rows2]
    return CountMatrices(
        vocab=mats.vocab,
        word_index=mats.word_index,
        D1=D1,
        D2=D2,
        n_tokens_1=int(D1.sum()),
        n_tokens_2=int(D2.sum()),
        docs_1=int(D1.shape[0]),
        docs_2=int(D2.shape[0]),
        min_count=mats.min_count,
    )
