"""The embedder interface every backend implements."""

from __future__ import annotations

import abc

import numpy as np


class Embedder(abc.ABC):
    """Maps text to L2-normalized vectors (so dot product == cosine similarity)."""

    @property
    @abc.abstractmethod
    def dim(self) -> int: ...

    @property
    @abc.abstractmethod
    def name(self) -> str: ...

    def fit(self, corpus) -> "Embedder":
        """Optional corpus fit (TF-IDF learns IDF here; neural models no-op)."""
        return self

    @abc.abstractmethod
    def embed_documents(self, texts) -> np.ndarray:
        """Return an ``(n, dim)`` float32 array of normalized document vectors."""
        ...

    @abc.abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Return a single ``(dim,)`` normalized query vector."""
        ...
