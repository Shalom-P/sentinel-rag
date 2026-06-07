"""Rerankers — the second-stage precision boost over fused candidates.

``LexicalReranker`` is the offline default: an IDF-weighted relevance score that
rewards covering the query's informative terms and matching its bigrams. It is
deterministic and needs nothing installed, yet it reliably lifts the *ordering*
of the fused candidate set (measured in the eval harness). ``CrossEncoderReranker``
swaps in a real transformer cross-encoder when you install the extra.
"""

from __future__ import annotations

import abc
from typing import Dict, List, Optional

from ..config import Settings, get_settings
from ..schemas import ScoredChunk
from ..utils import content_tokens, weighted_overlap


def _bigrams(tokens: List[str]) -> set:
    return set(zip(tokens, tokens[1:]))


class Reranker(abc.ABC):
    @property
    @abc.abstractmethod
    def name(self) -> str: ...

    @abc.abstractmethod
    def rerank(self, query: str, candidates: List[ScoredChunk], top_k: int) -> List[ScoredChunk]:
        ...


class NoopReranker(Reranker):
    @property
    def name(self) -> str:
        return "none"

    def rerank(self, query: str, candidates: List[ScoredChunk], top_k: int) -> List[ScoredChunk]:
        out = candidates[:top_k]
        for rank, sc in enumerate(out, start=1):
            sc.rank = rank
        return out


class LexicalReranker(Reranker):
    def __init__(self, idf: Optional[Dict[str, float]] = None) -> None:
        self._idf = idf or {}

    @property
    def name(self) -> str:
        return "lexical"

    def _score(self, query: str, text: str) -> float:
        qt = content_tokens(query)
        dt = content_tokens(text)
        coverage = weighted_overlap(qt, dt, self._idf)
        qb, db = _bigrams(qt), _bigrams(dt)
        bigram = (len(qb & db) / len(qb)) if qb else 0.0
        return coverage + 0.25 * bigram

    def rerank(self, query: str, candidates: List[ScoredChunk], top_k: int) -> List[ScoredChunk]:
        for sc in candidates:
            score = self._score(query, sc.chunk.text)
            sc.scores["rerank"] = score
            sc.score = score
        ranked = sorted(candidates, key=lambda c: c.scores.get("rerank", 0.0), reverse=True)[:top_k]
        for rank, sc in enumerate(ranked, start=1):
            sc.rank = rank
        return ranked


class CrossEncoderReranker(Reranker):  # pragma: no cover - optional heavy dependency
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Cross-encoder reranking needs the 'transformers' extra: "
                "pip install '.[transformers]'  (or use SENTINEL_RERANKER=lexical)."
            ) from exc
        self._model = CrossEncoder(model_name)
        self._model_name = model_name

    @property
    def name(self) -> str:
        return f"cross-encoder:{self._model_name}"

    def rerank(self, query: str, candidates: List[ScoredChunk], top_k: int) -> List[ScoredChunk]:
        pairs = [(query, sc.chunk.text) for sc in candidates]
        scores = self._model.predict(pairs)
        for sc, s in zip(candidates, scores):
            sc.scores["rerank"] = float(s)
            sc.score = float(s)
        ranked = sorted(candidates, key=lambda c: c.scores.get("rerank", 0.0), reverse=True)[:top_k]
        for rank, sc in enumerate(ranked, start=1):
            sc.rank = rank
        return ranked


def make_reranker(settings: Settings = None, idf: Optional[Dict[str, float]] = None) -> Reranker:
    settings = settings or get_settings()
    backend = settings.reranker_backend.lower()
    if backend in ("none", "off"):
        return NoopReranker()
    if backend in ("lexical", "offline"):
        return LexicalReranker(idf=idf)
    if backend in ("cross-encoder", "cross_encoder", "ce"):
        return CrossEncoderReranker(model_name=settings.cross_encoder_model)
    raise ValueError(f"Unknown reranker backend: {settings.reranker_backend!r}")
