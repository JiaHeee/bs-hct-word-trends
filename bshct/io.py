# -*- coding: utf-8 -*-
"""bshct.io - corpus loading.

Knows about the on-disk file layout (genre_year_id.txt) and nothing else.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

from .preprocess import normalize_text, tokenize

FNAME_RE = re.compile(r"^([a-z]+)_(\d{4})_\d+\.txt$")


@dataclass
class Doc:
    doc_id: str
    year: int
    genre: str
    tokens: list[str]
    source_file: str


def decade_of(year: int) -> str:
    return f"{(year // 10) * 10}s"


def load_documents(
    data_dir: str,
    genre: str | None = None,
    period: str | None = None,
    period_fn=decade_of,
    min_tokens: int = 500,
    drop_mid_sentence_caps: bool = False,
) -> list[Doc]:
    """Load corpus files, optionally filtered by genre and period label.

    min_tokens filters documents too short to contribute reliable counts
    (24.4% of the sample corpus is < 500 tokens; see reports/data-audit.md).
    """
    docs: list[Doc] = []
    for fname in sorted(os.listdir(data_dir)):
        m = FNAME_RE.match(fname)
        if not m:
            continue
        g, year = m.group(1), int(m.group(2))
        if genre is not None and g != genre:
            continue
        if period is not None and period_fn(year) != period:
            continue
        with open(os.path.join(data_dir, fname), "r", encoding="utf-8", errors="ignore") as f:
            toks = tokenize(
                normalize_text(f.read()),
                drop_mid_sentence_caps=drop_mid_sentence_caps,
            )
        if len(toks) < min_tokens:
            continue
        docs.append(
            Doc(doc_id=fname[:-4], year=year, genre=g, tokens=toks, source_file=fname)
        )
    return docs
