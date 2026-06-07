"""Retrieval- and answer-quality metrics, implemented from scratch.

These mirror the metrics a framework like RAGAS reports (context precision/recall,
faithfulness, answer relevance) but have zero heavy dependencies, so the numbers
are reproducible in CI. :mod:`sentinel.eval.ragas_adapter` shows how to cross-check
them against RAGAS itself when you install the extra.

Retrieval metrics take a ranked ``retrieved`` id list and a ``relevant`` id set.
Answer metrics take strings (+ the pipeline embedder for relevance). Anything
undefined for a case (e.g. recall when there are no relevant docs) returns
``None`` and is skipped by :func:`mean`.
"""

from __future__ import annotations

from math import log2
from typing import Dict, Optional, Sequence

import numpy as np

from ..utils import content_tokens, split_sentences


def mean(values: Sequence[Optional[float]]) -> float:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


# --- retrieval metrics ----------------------------------------------------

def hit_rate_at_k(retrieved: Sequence[str], relevant: set, k: int) -> Optional[float]:
    if not relevant:
        return None
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: set, k: int) -> Optional[float]:
    if not relevant:
        return None
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set, k: int) -> Optional[float]:
    if not relevant:
        return None
    topk = retrieved[:k]
    if not topk:
        return 0.0
    return sum(1 for d in topk if d in relevant) / len(topk)


def mrr(retrieved: Sequence[str], relevant: set) -> Optional[float]:
    if not relevant:
        return None
    for i, d in enumerate(retrieved, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def average_precision_at_k(retrieved: Sequence[str], relevant: set, k: int) -> Optional[float]:
    if not relevant:
        return None
    hits = 0
    score = 0.0
    for i, d in enumerate(retrieved[:k], start=1):
        if d in relevant:
            hits += 1
            score += hits / i
    denom = min(len(relevant), k)
    return score / denom if denom else 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set, k: int) -> Optional[float]:
    if not relevant:
        return None
    dcg = sum(1.0 / log2(i + 1) for i, d in enumerate(retrieved[:k], start=1) if d in relevant)
    ideal = min(len(relevant), k)
    idcg = sum(1.0 / log2(i + 1) for i in range(1, ideal + 1))
    return dcg / idcg if idcg > 0 else 0.0


def retrieval_metrics(retrieved: Sequence[str], relevant: set, k: int) -> Dict[str, Optional[float]]:
    return {
        "hit_rate": hit_rate_at_k(retrieved, relevant, k),
        "recall@k": recall_at_k(retrieved, relevant, k),
        "precision@k": precision_at_k(retrieved, relevant, k),
        "mrr": mrr(retrieved, relevant),
        "map@k": average_precision_at_k(retrieved, relevant, k),
        "ndcg@k": ndcg_at_k(retrieved, relevant, k),
    }


# --- answer metrics -------------------------------------------------------

def faithfulness(answer: str, contexts: Sequence[str], threshold: float = 0.6) -> float:
    """Fraction of answer sentences whose content tokens are covered by context.

    This is grounding, not correctness: it asks "is every claim traceable to a
    retrieved event?" — the core hallucination check.
    """
    ctx_tokens: set = set()
    for c in contexts:
        ctx_tokens |= set(content_tokens(c))
    counted = 0
    supported = 0
    for sent in split_sentences(answer):
        st = set(content_tokens(sent))
        if not st:
            continue
        counted += 1
        if len(st & ctx_tokens) / len(st) >= threshold:
            supported += 1
    return supported / counted if counted else 1.0


def answer_relevance(answer: str, question: str, embedder) -> float:
    a = embedder.embed_query(answer)
    q = embedder.embed_query(question)
    return float(max(0.0, np.dot(a, q)))


def answer_correctness(answer: str, expected_facts: Sequence[str]) -> Optional[float]:
    if not expected_facts:
        return None
    answer_lower = answer.lower()
    answer_tokens = set(content_tokens(answer))
    present = 0
    for fact in expected_facts:
        if fact.lower() in answer_lower or set(content_tokens(fact)) <= answer_tokens:
            present += 1
    return present / len(expected_facts)


def idk_correct(is_idk: bool, should_answer: bool) -> float:
    """1.0 when the system answered exactly when it should have (and abstained
    when it should have)."""
    correct = (should_answer and not is_idk) or (not should_answer and is_idk)
    return 1.0 if correct else 0.0
