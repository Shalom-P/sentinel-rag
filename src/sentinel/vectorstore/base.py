"""Vector store interface shared by the NumPy and Qdrant backends."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class VectorRecord:
    id: str
    vector: np.ndarray
    payload: Dict[str, Any]


# (id, score, payload)
SearchHit = Tuple[str, float, Dict[str, Any]]


class VectorStore(abc.ABC):
    @property
    @abc.abstractmethod
    def name(self) -> str: ...

    @abc.abstractmethod
    def upsert(self, records: List[VectorRecord]) -> None: ...

    @abc.abstractmethod
    def search(
        self, query: np.ndarray, top_k: int, filt: Optional[Dict[str, Any]] = None
    ) -> List[SearchHit]: ...

    @abc.abstractmethod
    def count(self) -> int: ...
