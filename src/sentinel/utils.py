"""Small dependency-free helpers shared across the package.

Crucially, every "random-looking" helper here is *deterministic* (seeded or
hash-based) so that indexes, embeddings and evaluation numbers are reproducible
across processes and machines — Python's built-in ``hash()`` is salted per
process, so we never use it for anything that must be stable.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from typing import Dict, List

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")

# Tokens that carry no retrieval signal. Kept deliberately small.
STOPWORDS = frozenset(
    """a an the of in on at to for and or with without near by from into over under
    is are was were be been being this that these those it its as well show me find
    all any did do does was were what which when where who how list summarize give""".split()
)


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer used everywhere (BM25, TF-IDF, metrics)."""
    return _TOKEN_RE.findall(text.lower())


def content_tokens(text: str) -> List[str]:
    """Tokens with stopwords removed — used by lexical scoring / faithfulness."""
    return [t for t in tokenize(text) if t not in STOPWORDS]


def split_sentences(text: str) -> List[str]:
    """Naive sentence splitter (good enough for grounding checks)."""
    parts = _SENT_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def stable_hash(text: str) -> int:
    """Process-stable hash (unlike the salted built-in ``hash``)."""
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest, 16)


def hash_bucket(token: str, dim: int) -> int:
    """Map a token to a fixed bucket in ``[0, dim)`` deterministically."""
    return stable_hash(token) % dim


def hash_sign(token: str) -> float:
    """Deterministic +1/-1 sign for the signed hashing trick."""
    return 1.0 if (stable_hash("sign:" + token) & 1) == 0 else -1.0


def short_id(prefix: str, *parts: object) -> str:
    """Deterministic short id from arbitrary parts."""
    raw = "|".join(str(p) for p in parts)
    return f"{prefix}-{hashlib.md5(raw.encode('utf-8')).hexdigest()[:10]}"


# --- time helpers ---------------------------------------------------------

_DOW = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def day_of_week(d: date) -> str:
    return _DOW[d.weekday()]


def part_of_day(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 21:
        return "evening"
    return "night"


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


# --- vector helpers -------------------------------------------------------

def jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def weighted_overlap(query_tokens: List[str], doc_tokens: List[str], idf: Dict[str, float]) -> float:
    """IDF-weighted overlap of query terms present in a document.

    Returns a value in ``[0, 1]`` — the fraction of the query's IDF mass that is
    covered by the document. This is the backbone of the lexical reranker and the
    offline faithfulness metric.
    """
    if not query_tokens:
        return 0.0
    doc_set = set(doc_tokens)
    total = sum(idf.get(t, 0.0) for t in set(query_tokens))
    if total <= 0:
        # fall back to plain coverage when no idf is known
        q = set(query_tokens)
        return len(q & doc_set) / len(q) if q else 0.0
    covered = sum(idf.get(t, 0.0) for t in set(query_tokens) if t in doc_set)
    return covered / total
