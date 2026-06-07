"""In-process NumPy vector store (default backend).

Holds normalized vectors in a single matrix; cosine similarity is one matmul.
Metadata filtering is applied as a pre-filter mask so filtered search stays
exact. Good for tens of thousands of chunks — past that, use Qdrant.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..filters import matches
from .base import SearchHit, VectorRecord, VectorStore


class NumpyVectorStore(VectorStore):
    def __init__(self, dim: int, name: str = "sentinel_events") -> None:
        self._dim = int(dim)
        self._name = name
        self._ids: List[str] = []
        self._payloads: List[Dict[str, Any]] = []
        self._index: Dict[str, int] = {}
        self._matrix = np.zeros((0, self._dim), dtype=np.float32)

    @property
    def name(self) -> str:
        return f"numpy:{self._name}"

    def upsert(self, records: List[VectorRecord]) -> None:
        if not records:
            return
        new_rows = []
        for rec in records:
            if rec.id in self._index:
                self._matrix[self._index[rec.id]] = rec.vector
                self._payloads[self._index[rec.id]] = rec.payload
            else:
                self._index[rec.id] = len(self._ids)
                self._ids.append(rec.id)
                self._payloads.append(rec.payload)
                new_rows.append(rec.vector)
        if new_rows:
            block = np.vstack(new_rows).astype(np.float32)
            self._matrix = block if self._matrix.size == 0 else np.vstack([self._matrix, block])

    def search(
        self, query: np.ndarray, top_k: int, filt: Optional[Dict[str, Any]] = None
    ) -> List[SearchHit]:
        if self._matrix.shape[0] == 0:
            return []
        # errstate guards against spurious FP warnings some BLAS backends raise
        # for float32 matmul (e.g. Accelerate on macOS); results are unaffected.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = self._matrix @ query.astype(np.float32)

        if filt:
            candidates = [i for i, p in enumerate(self._payloads) if matches(p, filt)]
            if not candidates:
                return []
            cand = np.asarray(candidates)
            cand_scores = scores[cand]
            order = np.argsort(-cand_scores)[:top_k]
            idxs = cand[order]
        else:
            idxs = np.argsort(-scores)[:top_k]

        return [(self._ids[i], float(scores[i]), self._payloads[i]) for i in idxs]

    def count(self) -> int:
        return len(self._ids)
