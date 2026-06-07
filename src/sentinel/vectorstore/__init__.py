"""Vector store backends behind one interface.

* ``numpy`` — in-process, dependency-free, deterministic (default).
* ``qdrant`` — a real Qdrant collection (local-file, in-memory, or server).

``auto`` chooses Qdrant when ``SENTINEL_QDRANT_URL`` or ``SENTINEL_QDRANT_PATH``
is set (and the client is installed), otherwise NumPy.
"""

from __future__ import annotations

from ..config import Settings, get_settings
from .base import VectorRecord, VectorStore
from .numpy_store import NumpyVectorStore

__all__ = ["VectorStore", "VectorRecord", "NumpyVectorStore", "make_vector_store"]


def make_vector_store(settings: Settings = None, dim: int = 0) -> VectorStore:
    settings = settings or get_settings()
    backend = settings.vector_backend.lower()

    if backend == "auto":
        backend = "qdrant" if (settings.qdrant_url or settings.qdrant_path) else "numpy"

    if backend == "numpy":
        return NumpyVectorStore(dim=dim, name=settings.collection)
    if backend == "qdrant":
        from .qdrant_store import QdrantVectorStore

        return QdrantVectorStore(
            dim=dim,
            collection=settings.collection,
            url=settings.qdrant_url,
            path=settings.qdrant_path,
        )
    raise ValueError(f"Unknown vector backend: {settings.vector_backend!r}")
