# -*- coding: utf-8 -*-
"""bshct - bootstrap-stabilized higher-criticism thresholding for temporal
word-trend detection in the COCA/COHA sample corpora.

Module map
----------
io          corpus loading (file naming conventions, Doc)
preprocess  tokenization, normalization, chunking, source-block mapping
counts      vocabulary + document x word count matrices
hc          HC-dagger thresholding on binomial-allocation p-values
bootstrap   document-/cluster-level bootstrap + survival curve N_hat(n)
nulls       within-period split null, FDP+, stopping rules
report      JSON serialisation + survival plots
pipeline    ExperimentConfig + run_period_pair (the whole flow)
"""
from .bootstrap import SurvivalResult, run_survival
from .counts import CountMatrices, build_count_matrices, mats_from_rows
from .hc import hc_threshold, hct_full, hct_on_counts
from .io import Doc, decade_of, load_documents
from .nulls import NullResult, fdp_plus, run_split_null, stopping_point
from .pipeline import ExperimentConfig, ExperimentOutput, run_period_pair
from .preprocess import chunk_documents, normalize_text, source_blocks, tokenize
from .report import plot_survival, save_results, top_stable_words

__version__ = "0.2.0"

__all__ = [
    "Doc", "load_documents", "decade_of",
    "tokenize", "normalize_text", "chunk_documents", "source_blocks",
    "CountMatrices", "build_count_matrices", "mats_from_rows",
    "hc_threshold", "hct_on_counts", "hct_full",
    "SurvivalResult", "run_survival",
    "NullResult", "run_split_null", "fdp_plus", "stopping_point",
    "ExperimentConfig", "ExperimentOutput", "run_period_pair",
    "top_stable_words", "save_results", "plot_survival",
]
