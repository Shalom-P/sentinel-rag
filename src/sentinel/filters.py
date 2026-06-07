"""A tiny, backend-agnostic metadata filter language.

A filter is a dict of ``field -> constraint``. Constraints are either a scalar
(equality, or membership when the field is a list) or an operator dict:

    {"zone": "loading_dock"}                     # equality
    {"event_type": {"$in": ["near_miss", "intrusion"]}}
    {"severity_rank": {"$gte": 3}}               # high or critical
    {"objects": {"$contains": "forklift"}}       # list field membership
    {"hour": {"$gte": 19}}                        # after-hours

The same dict drives the NumPy store, the BM25 candidate restriction *and* is
translated to a native Qdrant ``Filter`` — so retrieval semantics are identical
across backends.
"""

from __future__ import annotations

from typing import Any, Dict


_OPS = {
    "$eq": lambda v, t: v == t,
    "$ne": lambda v, t: v != t,
    "$in": lambda v, t: v in t,
    "$nin": lambda v, t: v not in t,
    "$gte": lambda v, t: v is not None and v >= t,
    "$lte": lambda v, t: v is not None and v <= t,
    "$gt": lambda v, t: v is not None and v > t,
    "$lt": lambda v, t: v is not None and v < t,
    "$contains": lambda v, t: isinstance(v, (list, tuple)) and t in v,
    "$contains_any": lambda v, t: isinstance(v, (list, tuple)) and bool(set(v) & set(t)),
}


def _cmp(op: str, val: Any, target: Any) -> bool:
    try:
        fn = _OPS[op]
    except KeyError:
        raise ValueError(f"Unknown filter operator: {op}")
    # A malformed operand (e.g. {"$in": 5}) must not crash retrieval — treat it
    # as "no match" rather than raising a 500 up through the API.
    try:
        return bool(fn(val, target))
    except TypeError:
        return False


def matches(metadata: Dict[str, Any], filt: Dict[str, Any]) -> bool:
    """True iff ``metadata`` satisfies every constraint in ``filt`` (logical AND)."""
    if not filt:
        return True
    for field, cond in filt.items():
        val = metadata.get(field)
        if isinstance(cond, dict):
            for op, target in cond.items():
                if not _cmp(op, val, target):
                    return False
        else:
            if isinstance(val, (list, tuple)):
                if cond not in val:
                    return False
            elif val != cond:
                return False
    return True
