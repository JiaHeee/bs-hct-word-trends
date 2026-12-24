# -*- coding: utf-8 -*-
"""bshct.io_zh - Chinese corpus loading (People's Daily jsonl.gz).

Adapter layer for the cross-lingual pilot: everything downstream
(count matrices / HCT / survival / nulls) is language-agnostic and
operates on Doc objects, so only tokenization + file I/O live here.

Data source: Papersnake/people_daily_news on HuggingFace
(人民日报 1946-2025, one jsonl.gz per year, fields: date/title/author/page/text).
"""
from __future__ import annotations

import gzip
import json
import os
import re

import numpy as np

from .io import Doc

# A token is kept if it contains at least one CJK character or ASCII alnum;
# pure punctuation / whitespace tokens are dropped.
_CJK = re.compile(r"[一-鿿]")
_ASCII_ALNUM = re.compile(r"[A-Za-z0-9]")
_WS = re.compile(r"\s+")

_jieba = None


def _get_jieba():
    """Lazy-import jieba so the rest of the package has no hard dependency."""
    global _jieba
    if _jieba is None:
        import jieba

        jieba.setLogLevel(60)  # silence "Building prefix dict ..."
        _jieba = jieba
    return _jieba


def tokenize_zh(text: str) -> list[str]:
    """jieba word segmentation + light cleanup.

    - collapse whitespace
    - keep tokens containing >= 1 CJK char or ASCII alnum
    - lowercase ASCII (Latin loanwords / abbreviations)
    - no stopword removal: HCT is self-calibrating, and function-word
      shifts (e.g. 的/地/得 usage) are legitimate linguistic signals.
    """
    jb = _get_jieba()
    text = _WS.sub(" ", text)
    out: list[str] = []
    for tok in jb.cut(text):
        tok = tok.strip()
        if not tok:
            continue
        if _CJK.search(tok):
            out.append(tok)
        elif _ASCII_ALNUM.search(tok):
            out.append(tok.lower())
        # else: pure punctuation/symbol -> drop
    return out


def load_peoples_daily(
    data_dir: str,
    years: range | list[int],
    min_tokens: int = 50,
    max_per_year: int | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> list[Doc]:
    """Load People's Daily articles for the given years.

    Each article is one Doc (news articles are natural document units:
    no chunking needed, no cross-chunk pseudoreplication).

    min_tokens=50 (Chinese news items are short; 50 jieba tokens ~ 80+ chars).
    max_per_year subsamples articles per year with a fixed seed - the full
    decade is ~100k articles / >100M tokens, far more than the pilot needs
    and slow to segment; 3k articles/year already gives ~3-5M tokens/period.
    """
    rng = np.random.default_rng(seed)
    docs: list[Doc] = []
    for year in years:
        path = os.path.join(data_dir, f"{year}.jsonl.gz")
        if not os.path.exists(path):
            if verbose:
                print(f"  [warn] missing {path}, skipped")
            continue
        with gzip.open(path, "rt", encoding="utf-8") as f:
            lines = f.readlines()
        if max_per_year is not None and len(lines) > max_per_year:
            idx = rng.choice(len(lines), size=max_per_year, replace=False)
            lines = [lines[i] for i in sorted(idx)]
        n_ok = 0
        for i, line in enumerate(lines):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = rec.get("text") or ""
            toks = tokenize_zh(text)
            if len(toks) < min_tokens:
                continue
            docs.append(
                Doc(
                    doc_id=f"rmrb_{year}_{i}",
                    year=year,
                    genre="rmrb",
                    tokens=toks,
                    source_file=f"{year}.jsonl.gz#{i}",
                )
            )
            n_ok += 1
        if verbose:
            print(f"  [load] {year}: {n_ok} articles kept "
                  f"(min_tokens={min_tokens})")
    return docs
