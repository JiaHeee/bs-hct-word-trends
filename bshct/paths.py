# -*- coding: utf-8 -*-
"""Project locations shared by every entry-point script.

All data and result paths are derived from one *project root*:

1. ``BSHCT_PROJECT_ROOT`` if that environment variable is set;
2. otherwise the parent of this repository, when it already contains a
   ``raw/`` directory (a checkout that lives inside a larger workspace);
3. otherwise the repository itself, so a standalone clone keeps everything
   under ``<repo>/raw`` and ``<repo>/reports``.

The Hugging Face endpoint can be pointed at a mirror with the standard
``HF_ENDPOINT`` environment variable (for example ``https://hf-mirror.com``).
"""
from __future__ import annotations

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_ENV = "BSHCT_PROJECT_ROOT"
HF_ENDPOINT_ENV = "HF_ENDPOINT"
DEFAULT_HF_ENDPOINT = "https://huggingface.co"


def project_root() -> str:
    """Root directory that holds ``raw/`` and ``reports/``."""
    env = os.environ.get(ROOT_ENV)
    if env:
        return os.path.abspath(os.path.expanduser(env))
    parent = os.path.dirname(REPO_ROOT)
    if os.path.isdir(os.path.join(parent, "raw")):
        return parent
    return REPO_ROOT


def data_dir(*parts: str) -> str:
    """``<root>/raw/<parts>``."""
    return os.path.join(project_root(), "raw", *parts)


def report_dir(*parts: str) -> str:
    """``<root>/reports/<parts>``."""
    return os.path.join(project_root(), "reports", *parts)


def hf_endpoint(override: str | None = None) -> str:
    """Base URL of the Hugging Face Hub (or a mirror), without a trailing slash."""
    url = override or os.environ.get(HF_ENDPOINT_ENV) or DEFAULT_HF_ENDPOINT
    return url.rstrip("/")
