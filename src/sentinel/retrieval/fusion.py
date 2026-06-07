"""Reciprocal Rank Fusion — merge dense and lexical rankings without tuning.

RRF is robust because it ignores raw score scales (cosine vs BM25 live on
different axes) and only uses *rank*. Each list contributes ``1/(k+rank)``.
"""

from __future__ import annotations

from typing import Dict, List, Sequence


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> Dict[str, float]:
    fused: Dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return fused


def fuse_and_rank(rankings: Sequence[Sequence[str]], k: int = 60) -> List[str]:
    fused = reciprocal_rank_fusion(rankings, k=k)
    return [doc_id for doc_id, _ in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)]
