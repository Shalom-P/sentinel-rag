"""Real Qdrant vector store (optional backend).

Three deployment modes, all behind the same class:

* in-memory   — ``QdrantVectorStore(dim)``                  (nothing persisted)
* local file  — ``SENTINEL_QDRANT_PATH=./.qdrant``           (embedded, no server)
* server      — ``SENTINEL_QDRANT_URL=http://localhost:6333``

Our chunk ids are strings, but Qdrant point ids must be ints/UUIDs, so we use a
running integer id and stash the real id in the payload under ``_id``. The
metadata-filter dict from :mod:`sentinel.filters` is translated to a native
Qdrant ``Filter`` so server-side filtering matches the NumPy backend exactly.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..filters import matches as _py_matches
from .base import SearchHit, VectorRecord, VectorStore


class QdrantVectorStore(VectorStore):  # pragma: no cover - exercised only with qdrant installed
    def __init__(
        self,
        dim: int,
        collection: str = "sentinel_events",
        url: Optional[str] = None,
        path: Optional[str] = None,
    ) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models as qm
        except ImportError as exc:
            raise RuntimeError(
                "qdrant-client is not installed. Install the extra: pip install '.[qdrant]' "
                "(or keep the default numpy backend)."
            ) from exc

        self._qm = qm
        self._dim = int(dim)
        self._collection = collection
        if url:
            self._client = QdrantClient(url=url)
        elif path:
            self._client = QdrantClient(path=path)
        else:
            self._client = QdrantClient(location=":memory:")

        self._client.recreate_collection(
            collection_name=collection,
            vectors_config=qm.VectorParams(size=self._dim, distance=qm.Distance.COSINE),
        )
        self._next_id = 0

    @property
    def name(self) -> str:
        return f"qdrant:{self._collection}"

    def upsert(self, records: List[VectorRecord]) -> None:
        qm = self._qm
        points = []
        for rec in records:
            payload = dict(rec.payload)
            payload["_id"] = rec.id
            points.append(
                qm.PointStruct(
                    id=self._next_id,
                    vector=np.asarray(rec.vector, dtype=np.float32).tolist(),
                    payload=payload,
                )
            )
            self._next_id += 1
        if points:
            self._client.upsert(collection_name=self._collection, points=points)

    def _to_qdrant_filter(self, filt: Dict[str, Any]):
        qm = self._qm
        must = []
        for field, cond in filt.items():
            if isinstance(cond, dict):
                for op, target in cond.items():
                    if op in ("$eq", "$contains"):
                        must.append(qm.FieldCondition(key=field, match=qm.MatchValue(value=target)))
                    elif op in ("$in", "$contains_any"):
                        must.append(qm.FieldCondition(key=field, match=qm.MatchAny(any=list(target))))
                    elif op in ("$gte", "$lte", "$gt", "$lt"):
                        rng = {"$gte": "gte", "$lte": "lte", "$gt": "gt", "$lt": "lt"}[op]
                        must.append(qm.FieldCondition(key=field, range=qm.Range(**{rng: target})))
                    elif op == "$ne":
                        must.append(
                            qm.FieldCondition(key=field, match=qm.MatchExcept(**{"except": [target]}))
                        )
            else:
                must.append(qm.FieldCondition(key=field, match=qm.MatchValue(value=cond)))
        return qm.Filter(must=must) if must else None

    def search(
        self, query: np.ndarray, top_k: int, filt: Optional[Dict[str, Any]] = None
    ) -> List[SearchHit]:
        query_filter = self._to_qdrant_filter(filt) if filt else None
        hits = self._client.search(
            collection_name=self._collection,
            query_vector=np.asarray(query, dtype=np.float32).tolist(),
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )
        out: List[SearchHit] = []
        for h in hits:
            payload = dict(h.payload or {})
            rid = payload.get("_id", str(h.id))
            # Defensive: honor the python filter too (parity safety net).
            if filt and not _py_matches(payload, filt):
                continue
            out.append((rid, float(h.score), payload))
        return out

    def count(self) -> int:
        return int(self._client.count(collection_name=self._collection, exact=True).count)
