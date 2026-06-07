"""The retriever: dense + BM25 hybrid, metadata filtering, optional reranking.

Three modes, chosen by the ``mode`` argument — the eval harness compares them
head to head so the value of each stage is *measured*, not assumed:

* ``dense``         — pure top-k cosine (the "tutorial RAG" baseline).
* ``hybrid``        — dense ⊕ BM25 fused with RRF, honoring metadata filters.
* ``hybrid_rerank`` — hybrid candidates reordered by the reranker (default).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..config import Settings, get_settings
from ..embeddings.base import Embedder
from ..filters import matches
from ..index.bm25 import BM25Index
from ..schemas import Chunk, ScoredChunk
from ..vectorstore.base import VectorStore
from .fusion import reciprocal_rank_fusion
from .rerank import Reranker


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        bm25: BM25Index,
        reranker: Reranker,
        chunks_by_id: Dict[str, Chunk],
        settings: Settings = None,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.bm25 = bm25
        self.reranker = reranker
        self.chunks_by_id = chunks_by_id
        self.settings = settings or get_settings()

    def _filtered_ids(self, filt: Dict[str, Any]) -> List[str]:
        return [cid for cid, ch in self.chunks_by_id.items() if matches(ch.metadata, filt)]

    def dense(
        self, query: str, top_k: int, filt: Optional[Dict[str, Any]] = None
    ) -> List[ScoredChunk]:
        qv = self.embedder.embed_query(query)
        hits = self.store.search(qv, top_k, filt)
        out: List[ScoredChunk] = []
        for rank, (cid, score, _payload) in enumerate(hits, start=1):
            out.append(
                ScoredChunk(chunk=self.chunks_by_id[cid], score=score, scores={"dense": score}, rank=rank)
            )
        return out

    def hybrid(
        self, query: str, candidate_k: int, filt: Optional[Dict[str, Any]] = None
    ) -> List[ScoredChunk]:
        qv = self.embedder.embed_query(query)
        dense_hits = self.store.search(qv, candidate_k, filt)
        dense_scores = {cid: s for cid, s, _ in dense_hits}
        dense_ids = [cid for cid, _, _ in dense_hits]

        allowed = self._filtered_ids(filt) if filt else None
        bm25_hits = self.bm25.search(query, candidate_k, allowed_ids=allowed)
        bm25_scores = {cid: s for cid, s in bm25_hits}
        bm25_ids = [cid for cid, _ in bm25_hits]

        fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=self.settings.rrf_k)
        ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:candidate_k]

        out: List[ScoredChunk] = []
        for cid, rrf in ordered:
            out.append(
                ScoredChunk(
                    chunk=self.chunks_by_id[cid],
                    score=rrf,
                    scores={
                        "dense": dense_scores.get(cid, 0.0),
                        "bm25": bm25_scores.get(cid, 0.0),
                        "rrf": rrf,
                    },
                )
            )
        return out

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        top_k: Optional[int] = None,
        candidate_k: Optional[int] = None,
        filt: Optional[Dict[str, Any]] = None,
    ) -> List[ScoredChunk]:
        top_k = top_k or self.settings.top_k
        candidate_k = candidate_k or self.settings.candidate_k

        if mode == "dense":
            return self.dense(query, top_k, filt)

        candidates = self.hybrid(query, candidate_k, filt)

        if mode == "hybrid":
            out = candidates[:top_k]
            for rank, sc in enumerate(out, start=1):
                sc.rank = rank
            return out

        if mode == "hybrid_rerank":
            return self.reranker.rerank(query, candidates, top_k)

        raise ValueError(f"Unknown retrieval mode: {mode!r}")
