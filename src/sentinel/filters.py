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


def _cmp(op: str, val: Any, target: Any) -> bool:
    if op == "$eq":
        return val == target
    if op == "$ne":
        return val != target
    if op == "$in":
        return val in target
    if op == "$nin":
        return val not in target
    if op == "$gte":
        return val is not None and val >= target
    if op == "$lte":
        return val is not None and val <= target
    if op == "$gt":
        return val is not None and val > target
    if op == "$lt":
        return val is not None and val < target
    if op == "$contains":
        return isinstance(val, (list, tuple)) and target in val
    if op == "$contains_any":
        return isinstance(val, (list, tuple)) and bool(set(val) & set(target))
    raise ValueError(f"Unknown filter operator: {op}")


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
