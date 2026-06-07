"""Deterministic, dependency-free TF-IDF embeddings via the hashing trick.

Why this exists: a portfolio RAG repo should *run on clone* with no model
downloads, no API keys and identical numbers everywhere. A neural bi-encoder
can't promise that. This embedder can — it hashes IDF-weighted term frequencies
into a fixed-width signed vector, so cosine similarity approximates weighted
lexical similarity. It is a real, reproducible baseline; swap in
``sentence-transformer`` for semantic recall in production.
"""

from __future__ import annotations

from math import log
from typing import Dict, Iterable, List

import numpy as np

from ..utils import content_tokens, hash_bucket, hash_sign
from .base import Embedder


class TfidfEmbedder(Embedder):
    def __init__(self, dim: int = 4096) -> None:
        self._dim = int(dim)
        self._idf: Dict[str, float] = {}
        self._default_idf: float = 1.0
        self._fitted = False

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return f"tfidf-hash-{self._dim}"

    def fit(self, corpus: Iterable[str]) -> "TfidfEmbedder":
        docs = list(corpus)
        n = len(docs)
        df: Dict[str, int] = {}
        for text in docs:
            for token in set(content_tokens(text)):
                df[token] = df.get(token, 0) + 1
        # Smoothed IDF; unseen query terms are treated as maximally informative.
        self._idf = {tok: log((n + 1) / (count + 1)) + 1.0 for tok, count in df.items()}
        self._default_idf = log((n + 1) / 1) + 1.0
        self._fitted = True
        return self

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = content_tokens(text)
        if not tokens:
            return vec
        tf: Dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1
        for tok, count in tf.items():
            idf = self._idf.get(tok, self._default_idf) if self._fitted else 1.0
            weight = (1.0 + log(count)) * idf
            vec[hash_bucket(tok, self._dim)] += hash_sign(tok) * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts: Iterable[str]) -> np.ndarray:
        rows: List[np.ndarray] = [self._embed_one(t) for t in texts]
        if not rows:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.vstack(rows)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_one(text)
