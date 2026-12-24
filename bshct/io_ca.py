# -*- coding: utf-8 -*-
"""bshct.io_ca - Chronicling America / American Stories article loader.

Loads compact jsonl produced by code/extract_ca_articles.py
(fields: id/date/year/newspaper/state/headline/text) into Doc objects,
reusing the English tokenizer. Article-level documents are natural
resampling units - no chunking needed.
"""
from __future__ import annotations

import json
import os

from .io import Doc
from .preprocess import normalize_text, tokenize

# Legitimate short English words. Historical-newspaper OCR emits a large
# volume of 1-2 character fragments (column-split words, broken ligatures,
# "s", "t", "il", "rs", "ut"), which behave as a corpus-format confound
# rather than a linguistic signal. Keep only whitelisted short tokens.
SHORT_WORDS = {
    "a", "i", "am", "an", "as", "at", "be", "by", "do", "go", "he", "in",
    "is", "it", "me", "my", "no", "of", "on", "or", "so", "to", "up", "us",
    "we", "ah", "oh", "ox", "ex", "ye", "mr", "mrs", "dr", "st",
}


def load_ca_articles(
    data_dir: str,
    years: range | list[int],
    min_tokens: int = 30,
    max_per_year: int | None = None,
    seed: int = 0,
    verbose: bool = True,
    filter_ocr_fragments: bool = False,
) -> list[Doc]:
    """Load American Stories article records for the given years.

    min_tokens=30: newspaper articles are short; 30 tokens filters out
    briefs/adverts that carry no reliable signal.
    OCR noise is not specially cleaned beyond normalize_text - the HCT
    min_count filter drops the long tail of garbage tokens.
    """
    docs: list[Doc] = []
    for year in years:
        path = os.path.join(data_dir, f"ca_{year}.jsonl")
        if not os.path.exists(path):
            if verbose:
                print(f"  [warn] missing {path}, skipped")
            continue
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        if max_per_year is not None and len(lines) > max_per_year:
            import numpy as np

            rng = np.random.default_rng(seed)
            idx = rng.choice(len(lines), size=max_per_year, replace=False)
            lines = [lines[i] for i in sorted(idx)]
        n_ok = 0
        for i, line in enumerate(lines):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = (rec.get("headline") or "") + " " + (rec.get("text") or "")
            toks = tokenize(normalize_text(text))
            if filter_ocr_fragments:
                toks = [t for t in toks if len(t) >= 3 or t in SHORT_WORDS]
            if len(toks) < min_tokens:
                continue
            docs.append(
                Doc(
                    doc_id=f"ca_{rec.get('id', f'{year}_{i}')}",
                    year=int(rec.get("year") or year),
                    genre="ca-news",
                    tokens=toks,
                    source_file=rec.get("newspaper") or f"ca_{year}.jsonl",
                )
            )
            n_ok += 1
        if verbose:
            print(f"  [load] {year}: {n_ok} articles kept "
                  f"(min_tokens={min_tokens})")
    return docs
