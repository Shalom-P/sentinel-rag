"""Turn structured events into retrievable chunks.

Each event becomes exactly one chunk: a natural-language ``text`` (so it can be
matched by free-form questions) plus flat ``metadata`` (so it can be filtered by
zone / date / event type / severity before or during retrieval). Good metadata
is what makes "PPE violations near the loading dock last Tuesday" answerable.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List

from ..schemas import Chunk, Event
from ..utils import day_of_week, part_of_day

ZONE_LABELS = {
    "loading_dock": "loading dock",
    "warehouse_aisle": "warehouse aisle",
    "forklift_lane": "forklift lane",
    "entrance_gate": "entrance gate",
    "packaging_line": "packaging line",
    "yard": "yard",
}

EVENT_LABELS = {
    "ppe_violation": "PPE violation",
    "near_miss": "near-miss",
    "vehicle_overspeed": "vehicle overspeed",
    "intrusion": "intrusion",
    "loitering": "loitering",
    "unattended_object": "unattended object",
    "queue_buildup": "queue build-up",
}

PPE_PHRASES = {
    "hardhat": "a hardhat",
    "hi_vis_vest": "a hi-vis vest",
    "safety_gloves": "safety gloves",
    "safety_glasses": "safety glasses",
}

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}


def _humanize_list(items: List[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _missing_ppe_phrase(missing: List[str]) -> str:
    return _humanize_list([PPE_PHRASES.get(m, m.replace("_", " ")) for m in missing])


def describe_event(event: Event) -> str:
    """Produce the natural-language description that gets embedded and shown."""
    dt = datetime.fromisoformat(event.timestamp)
    zone = ZONE_LABELS.get(event.zone, event.zone.replace("_", " "))
    date_str = dt.date().isoformat()
    day = day_of_week(dt.date())
    part = part_of_day(dt.hour)
    time_str = dt.strftime("%H:%M")
    sev = event.severity
    conf = f"{event.confidence:.2f}"
    a = event.attributes
    tracks = event.track_ids
    et = event.event_type

    head = f"on {event.camera_id} in the {zone} on {date_str} ({day} {part}) at {time_str}"

    if et == "ppe_violation":
        who = f"track {tracks[0]}" if tracks else "a worker"
        body = (
            f"PPE violation detected {head}. A worker ({who}) was observed without "
            f"{_missing_ppe_phrase(a.get('missing_ppe', []))}."
        )
    elif et == "near_miss":
        vehicle = a.get("vehicle", "forklift").replace("_", " ")
        ta = f"track {tracks[0]}" if tracks else "a pedestrian"
        tb = f"track {tracks[1]}" if len(tracks) > 1 else "a vehicle"
        body = (
            f"Near-miss between a pedestrian ({ta}) and a {vehicle} ({tb}) in the {zone} "
            f"on {date_str} ({day} {part}) at {time_str}. Closest approach "
            f"{a.get('distance_m')} m at a closing speed of {a.get('closing_speed_kph')} km/h."
        )
    elif et == "vehicle_overspeed":
        vehicle = a.get("vehicle", "vehicle").replace("_", " ")
        body = (
            f"Vehicle overspeed {head}. A {vehicle} was tracked at {a.get('speed_kph')} km/h "
            f"in a {a.get('limit_kph')} km/h zone."
        )
    elif et == "intrusion":
        who = f"track {tracks[0]}" if tracks else "a person"
        body = (
            f"Intrusion alert {head}. A person ({who}) entered a restricted area after hours."
        )
    elif et == "loitering":
        who = f"track {tracks[0]}" if tracks else "a person"
        body = f"Loitering detected {head}. A person ({who}) dwelled for {a.get('dwell_s')} seconds."
    elif et == "unattended_object":
        obj = a.get("object_type", "object").replace("_", " ")
        body = (
            f"Unattended object ({obj}) detected {head}. The item was left for "
            f"{a.get('dwell_s')} seconds with no owner nearby."
        )
    elif et == "queue_buildup":
        body = (
            f"Queue build-up {head}. {a.get('people_count')} people were counted, above the "
            f"threshold of {a.get('threshold')}."
        )
    else:  # pragma: no cover - defensive
        body = f"{EVENT_LABELS.get(et, et)} {head}."

    return f"{body} Severity {sev}; detection confidence {conf}."


def build_metadata(event: Event) -> Dict:
    """Flatten an event into a filter-friendly metadata dict."""
    dt = datetime.fromisoformat(event.timestamp)
    a = event.attributes
    meta = {
        "event_id": event.id,
        "camera_id": event.camera_id,
        "zone": event.zone,
        "zone_label": ZONE_LABELS.get(event.zone, event.zone),
        "event_type": event.event_type,
        "event_label": EVENT_LABELS.get(event.event_type, event.event_type),
        "severity": event.severity,
        "severity_rank": SEVERITY_RANK.get(event.severity, 0),
        "timestamp": event.timestamp,
        "date": dt.date().isoformat(),
        "time": dt.strftime("%H:%M"),
        "hour": dt.hour,
        "day_of_week": day_of_week(dt.date()),
        "part_of_day": part_of_day(dt.hour),
        "objects": list(event.objects),
        "confidence": event.confidence,
        "frame_uri": event.frame_uri,
        "clip_uri": event.clip_uri,
        "track_ids": list(event.track_ids),
    }
    # Promote a few high-signal attributes for filtering / display.
    for key in (
        "missing_ppe",
        "distance_m",
        "speed_kph",
        "limit_kph",
        "dwell_s",
        "people_count",
        "object_type",
        "vehicle",
        "after_hours",
    ):
        if key in a:
            meta[key] = a[key]
    return meta


def event_to_chunk(event: Event) -> Chunk:
    description = describe_event(event)
    event.description = description
    return Chunk(
        id=f"chunk-{event.id}",
        event_id=event.id,
        text=description,
        metadata=build_metadata(event),
    )


def chunk_events(events: List[Event]) -> List[Chunk]:
    return [event_to_chunk(e) for e in events]
