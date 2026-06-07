"""Embedding backends behind a single :class:`Embedder` interface.

Default is the dependency-free :class:`TfidfEmbedder` (deterministic, offline).
Set ``SENTINEL_EMBEDDING_BACKEND=sentence-transformer`` to use a real bi-encoder.
"""

from __future__ import annotations

from ..config import Settings, get_settings
from .base import Embedder
from .tfidf import TfidfEmbedder

__all__ = ["Embedder", "TfidfEmbedder", "make_embedder"]


def make_embedder(settings: Settings = None) -> Embedder:
    settings = settings or get_settings()
    backend = settings.embedding_backend.lower()
    if backend in ("tfidf", "hash", "offline"):
        return TfidfEmbedder(dim=settings.embedding_dim)
    if backend in ("sentence-transformer", "sentence-transformers", "st"):
        from .sentence_transformer import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(model_name=settings.embedding_model)
    raise ValueError(f"Unknown embedding backend: {settings.embedding_backend!r}")
