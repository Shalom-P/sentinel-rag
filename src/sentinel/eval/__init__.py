"""Evaluation: retrieval-quality and answer-quality metrics, and a harness that
compares retrieval strategies head-to-head so improvements are *measured*."""

from __future__ import annotations

from .harness import DEFAULT_CONFIGS, evaluate, format_markdown, load_cases

__all__ = ["evaluate", "format_markdown", "load_cases", "DEFAULT_CONFIGS"]
