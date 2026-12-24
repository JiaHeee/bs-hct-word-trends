# -*- coding: utf-8 -*-
"""bshct.preprocess - tokenization, text normalization, document chunking.

No corpus-format knowledge here; operates on raw strings and Doc sequences.
"""
from __future__ import annotations

import math
import re
from typing import Sequence

TOKEN_RE = re.compile(r"[A-Za-z]+(?:['\u2019-][A-Za-z]+)*")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?\"\n])\s+")


def tokenize(text: str, drop_mid_sentence_caps: bool = False) -> list[str]:
    """Lowercase word tokenizer keeping internal apostrophes and hyphens.

    drop_mid_sentence_caps approximates BS-HCT's spaCy NER removal without a
    model download: tokens capitalised in non-sentence-initial position are
    dropped (proper nouns, character names). It is a heuristic - it also
    drops some sentence-medial capitalised common nouns - and is exposed as
    an ablation switch rather than a default.
    """
    if not drop_mid_sentence_caps:
        return [m.group(0).lower().replace("\u2019", "'") for m in TOKEN_RE.finditer(text)]

    out: list[str] = []
    for seg in SENT_SPLIT_RE.split(text):
        for k, m in enumerate(TOKEN_RE.finditer(seg)):
            w = m.group(0)
            if k > 0 and w[0].isupper():
                continue                      # sentence-medial capitalised -> proper noun
            out.append(w.lower().replace("\u2019", "'"))
    return out


def normalize_text(text: str) -> str:
    """Historical-text artifacts only; the tokenizer handles the rest."""
    text = re.sub(r"-\s*\n\s*", "", text)          # rejoin line-break hyphenation
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return text


def chunk_documents(docs: Sequence, chunk_size: int = 5000) -> list:
    """Split long documents into ~equal contiguous chunks.

    Rationale: document-level bootstrap needs enough resampling units.
    COCA fiction has few, very long documents per decade, so chunking raises
    the unit count while keeping within-document lexical locality.
    Chunks shorter than 25% of chunk_size are merged into the previous chunk
    to avoid many tiny fragments.

    Chunks keep the original `source_file`, so source-level (cluster)
    bootstrap can still group them back together downstream.
    """
    out: list = []
    for d in docs:
        if len(d.tokens) <= chunk_size:
            out.append(d)
            continue
        n_chunks = math.ceil(len(d.tokens) / chunk_size)
        size = math.ceil(len(d.tokens) / n_chunks)
        for k in range(n_chunks):
            seg = d.tokens[k * size : (k + 1) * size]
            if not seg:
                continue
            if out and out[-1].doc_id.startswith(d.doc_id) and len(seg) < 0.25 * size:
                out[-1].tokens.extend(seg)   # merge tail fragment
                continue
            out.append(
                type(d)(
                    doc_id=f"{d.doc_id}#{k}",
                    year=d.year,
                    genre=d.genre,
                    tokens=seg,
                    source_file=d.source_file,
                )
            )
    return out


def source_blocks(docs: Sequence) -> "object":
    """Map each document to an integer block id by source_file.

    Used for cluster bootstrap: all chunks of the same original file share
    one block, so resampling never splits a source document across sides.
    """
    import numpy as np

    _, inverse = np.unique([d.source_file for d in docs], return_inverse=True)
    return inverse
