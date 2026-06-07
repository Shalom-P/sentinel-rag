"""A small, self-contained Okapi BM25 index.

No ``rank-bm25`` dependency — it is ~40 lines and keeps the offline path
dependency-free. Supports restricting scoring to an allowed id set, which is how
metadata filtering is pushed into the keyword arm of hybrid retrieval.
"""

from __future__ import annotations

from math import log
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..utils import content_tokens


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.ids: List[str] = []
        self.id_to_idx: Dict[str, int] = {}
        self.doc_len: List[int] = []
        self.avgdl: float = 0.0
        self.idf: Dict[str, float] = {}
        self.postings: Dict[str, List[Tuple[int, int]]] = {}
        self._n = 0

    def fit(self, ids: Sequence[str], texts: Sequence[str]) -> "BM25Index":
        self.ids = list(ids)
        self.id_to_idx = {i: idx for idx, i in enumerate(self.ids)}
        self._n = len(self.ids)
        df: Dict[str, int] = {}
        total_len = 0
        for idx, text in enumerate(texts):
            tokens = content_tokens(text)
            self.doc_len.append(len(tokens))
            total_len += len(tokens)
            freqs: Dict[str, int] = {}
            for tok in tokens:
                freqs[tok] = freqs.get(tok, 0) + 1
            for tok, f in freqs.items():
                df[tok] = df.get(tok, 0) + 1
                self.postings.setdefault(tok, []).append((idx, f))
        self.avgdl = (total_len / self._n) if self._n else 0.0
        self.idf = {
            tok: log(1 + (self._n - d + 0.5) / (d + 0.5)) for tok, d in df.items()
        }
        return self

    def search(
        self, query: str, top_k: int = 10, allowed_ids: Optional[Iterable[str]] = None
    ) -> List[Tuple[str, float]]:
        if self._n == 0:
            return []
        allowed_idx = None
        if allowed_ids is not None:
            allowed_idx = {self.id_to_idx[i] for i in allowed_ids if i in self.id_to_idx}
            if not allowed_idx:
                return []

        scores: Dict[int, float] = {}
        for tok in set(content_tokens(query)):
            postings = self.postings.get(tok)
            if not postings:
                continue
            idf = self.idf.get(tok, 0.0)
            for idx, f in postings:
                if allowed_idx is not None and idx not in allowed_idx:
                    continue
                dl = self.doc_len[idx]
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
                contrib = idf * (f * (self.k1 + 1)) / denom
                scores[idx] = scores.get(idx, 0.0) + contrib

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(self.ids[idx], score) for idx, score in ranked]
