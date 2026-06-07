"""Lightweight query understanding → metadata filters.

This is what lets a free-text question like *"critical PPE violations at the
loading dock on Tuesday"* turn into a precise pre-filter
``{"event_type": "ppe_violation", "zone": "loading_dock", "severity": "critical",
"date": "2026-06-02"}`` before retrieval ever runs. It is deliberately rule-based
and transparent (no model needed); a production system would back this with the
LLM, but the interface would be identical.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Dict, Optional

from ..config import Settings, get_settings
from ..utils import day_of_week, parse_date

# Natural phrase -> canonical zone.
ZONE_PHRASES = {
    "loading dock": "loading_dock",
    "loading bay": "loading_dock",
    "warehouse aisle": "warehouse_aisle",
    "aisle": "warehouse_aisle",
    "forklift lane": "forklift_lane",
    "entrance gate": "entrance_gate",
    "entrance": "entrance_gate",
    "gate": "entrance_gate",
    "packaging line": "packaging_line",
    "packaging": "packaging_line",
    "yard": "yard",
}

# Trigger phrase -> canonical event_type.
EVENT_PHRASES = {
    "ppe violation": "ppe_violation",
    "ppe": "ppe_violation",
    "hardhat": "ppe_violation",
    "hard hat": "ppe_violation",
    "hi-vis": "ppe_violation",
    "hi vis": "ppe_violation",
    "vest": "ppe_violation",
    "protective equipment": "ppe_violation",
    "near-miss": "near_miss",
    "near miss": "near_miss",
    "close call": "near_miss",
    "intrusion": "intrusion",
    "intruder": "intrusion",
    "trespass": "intrusion",
    "loiter": "loitering",
    "overspeed": "vehicle_overspeed",
    "speeding": "vehicle_overspeed",
    "over speed": "vehicle_overspeed",
    "too fast": "vehicle_overspeed",
    "unattended": "unattended_object",
    "abandoned": "unattended_object",
    "queue": "queue_buildup",
    "congestion": "queue_buildup",
    "crowd": "queue_buildup",
}

OBJECT_TERMS = ["forklift", "truck", "pallet", "backpack", "box", "person", "pedestrian"]

SEVERITY_TERMS = {"critical": "critical", "high severity": "high"}

_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_DOW = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


@lru_cache(maxsize=512)
def _pattern(phrase: str) -> "re.Pattern":
    return re.compile(r"\b" + re.escape(phrase))


def _mentions(phrase: str, text: str) -> bool:
    """Match ``phrase`` at a word start (so 'ppe' does NOT match 'happened', but
    'loiter' still matches 'loitering'). Patterns are compiled once and cached."""
    return _pattern(phrase).search(text) is not None


def _day_to_date_map(settings: Settings) -> Dict[str, str]:
    base = parse_date(settings.base_date)
    from datetime import timedelta

    out: Dict[str, str] = {}
    for offset in range(settings.num_days):
        d = base + timedelta(days=offset)
        out.setdefault(day_of_week(d).lower(), d.isoformat())
    return out


def infer_filters(query: str, settings: Optional[Settings] = None) -> Dict[str, Any]:
    """Return a (possibly empty) metadata filter inferred from the question."""
    settings = settings or get_settings()
    q = query.lower()
    filt: Dict[str, Any] = {}

    for phrase, zone in ZONE_PHRASES.items():
        if _mentions(phrase, q):
            filt["zone"] = zone
            break

    for phrase, etype in EVENT_PHRASES.items():
        if _mentions(phrase, q):
            filt["event_type"] = etype
            break

    for term, sev in SEVERITY_TERMS.items():
        if _mentions(term, q):
            filt["severity"] = sev
            break

    objs = [o for o in OBJECT_TERMS if _mentions(o, q)]
    if objs and "event_type" not in filt:
        # "forklift"/"pedestrian" usually map better to objects than to a type.
        normalized = ["person" if o == "pedestrian" else o for o in objs]
        filt["objects"] = {"$contains_any": normalized}

    m = _DATE_RE.search(q)
    if m:
        filt["date"] = m.group(1)
    else:
        day_map = _day_to_date_map(settings)
        for dow in _DOW:
            if _mentions(dow, q) and dow in day_map:
                filt["date"] = day_map[dow]
                break

    return filt
