"""Lexical index (BM25) used as the keyword half of hybrid retrieval."""

from __future__ import annotations

from .bm25 import BM25Index

__all__ = ["BM25Index"]
