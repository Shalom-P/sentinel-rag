"""Deterministic synthetic video-analytics event generator.

This stands in for the structured metadata that a real CV pipeline (object
detection + multi-object tracking + a rules/zone engine) would emit while
watching a bank of warehouse cameras for a week. It is fully seeded, so the
exact same events — and therefore the exact same index and the exact same
evaluation numbers — are produced on every machine.

Swap this out for :class:`sentinel.ingestion.cv_pipeline.YOLOCVPipeline` to run
over real footage; everything downstream is identical.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

from ..config import Settings, get_settings
from ..schemas import Event
from ..utils import parse_date

# Camera -> physical zone it watches.
CAMERA_ZONES: Dict[str, str] = {
    "cam-01": "loading_dock",
    "cam-02": "warehouse_aisle",
    "cam-03": "forklift_lane",
    "cam-04": "entrance_gate",
    "cam-05": "packaging_line",
    "cam-06": "yard",
}
ZONE_CAMERAS: Dict[str, str] = {zone: cam for cam, zone in CAMERA_ZONES.items()}

# Event type -> (relative frequency weight, zones it can occur in).
EVENT_TYPES: Dict[str, Tuple[float, List[str]]] = {
    "ppe_violation": (0.26, ["loading_dock", "packaging_line", "warehouse_aisle"]),
    "near_miss": (0.18, ["forklift_lane", "loading_dock", "warehouse_aisle"]),
    "vehicle_overspeed": (0.14, ["forklift_lane", "yard"]),
    "intrusion": (0.12, ["yard", "entrance_gate"]),
    "loitering": (0.12, ["entrance_gate", "yard"]),
    "unattended_object": (0.10, ["entrance_gate", "warehouse_aisle"]),
    "queue_buildup": (0.08, ["packaging_line", "entrance_gate"]),
}

PPE_ITEMS = ["hardhat", "hi_vis_vest", "safety_gloves", "safety_glasses"]
UNATTENDED_OBJECTS = ["backpack", "cardboard_box", "pallet", "tool_bag"]
VEHICLES = ["forklift", "box_truck", "pallet_jack"]


def _weighted_choice(rng: random.Random, items: List[Tuple[str, float]]) -> str:
    total = sum(w for _, w in items)
    r = rng.uniform(0, total)
    upto = 0.0
    for name, w in items:
        upto += w
        if r <= upto:
            return name
    return items[-1][0]


def _severity(event_type: str, attrs: Dict) -> str:
    if event_type == "ppe_violation":
        missing = len(attrs.get("missing_ppe", []))
        return "critical" if missing >= 3 else "high" if missing == 2 else "medium"
    if event_type == "near_miss":
        d = attrs.get("distance_m", 3.0)
        return "critical" if d < 1.0 else "high" if d < 2.0 else "medium"
    if event_type == "vehicle_overspeed":
        over = attrs.get("speed_kph", 0) - attrs.get("limit_kph", 10)
        return "high" if over >= 8 else "medium"
    if event_type == "intrusion":
        return "critical" if attrs.get("after_hours") else "high"
    if event_type == "unattended_object":
        return "high" if attrs.get("dwell_s", 0) >= 300 else "medium"
    if event_type == "loitering":
        return "medium" if attrs.get("dwell_s", 0) >= 240 else "low"
    if event_type == "queue_buildup":
        return "medium" if attrs.get("people_count", 0) >= 9 else "low"
    return "low"


def _attributes(rng: random.Random, event_type: str) -> Tuple[Dict, List[str]]:
    """Return (attributes, objects) for a given event type."""
    if event_type == "ppe_violation":
        k = rng.choices([1, 2, 3], weights=[5, 3, 1])[0]
        missing = sorted(rng.sample(PPE_ITEMS, k))
        return {"missing_ppe": missing}, ["person"]
    if event_type == "near_miss":
        vehicle = rng.choice(["forklift", "box_truck"])
        return (
            {
                "distance_m": round(rng.uniform(0.4, 2.8), 1),
                "closing_speed_kph": round(rng.uniform(4, 14), 1),
                "vehicle": vehicle,
            },
            ["person", vehicle],
        )
    if event_type == "vehicle_overspeed":
        vehicle = rng.choice(VEHICLES)
        limit = 10
        return (
            {"speed_kph": round(rng.uniform(12, 24), 1), "limit_kph": limit, "vehicle": vehicle},
            [vehicle],
        )
    if event_type == "intrusion":
        return {"after_hours": True, "restricted_zone": True}, ["person"]
    if event_type == "loitering":
        return {"dwell_s": rng.randint(90, 420)}, ["person"]
    if event_type == "unattended_object":
        obj = rng.choice(UNATTENDED_OBJECTS)
        return {"dwell_s": rng.randint(120, 600), "object_type": obj}, [obj]
    if event_type == "queue_buildup":
        return {"people_count": rng.randint(6, 14), "threshold": 6}, ["person"]
    return {}, ["person"]


def _hour_for(rng: random.Random, event_type: str) -> int:
    if event_type in ("intrusion",):
        # almost always after hours
        return rng.choice([19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5])
    if event_type == "loitering":
        return rng.choice([6, 7, 8, 17, 18, 19, 20, 21, 22])
    # business hours, peaked around shift changes
    return rng.choices(
        [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
        weights=[2, 4, 6, 5, 4, 4, 5, 4, 5, 5, 4, 4, 2],
    )[0]


def generate_events(settings: Settings = None) -> List[Event]:
    """Generate the deterministic event corpus described by ``settings``."""
    settings = settings or get_settings()
    rng = random.Random(settings.seed)
    base = parse_date(settings.base_date)

    type_weights = [(name, weight) for name, (weight, _) in EVENT_TYPES.items()]

    events: List[Event] = []
    for i in range(settings.num_events):
        event_type = _weighted_choice(rng, type_weights)
        zones = EVENT_TYPES[event_type][1]
        zone = rng.choice(zones)
        camera = ZONE_CAMERAS[zone]

        day = rng.randrange(settings.num_days)
        hour = _hour_for(rng, event_type)
        minute = rng.randrange(60)
        second = rng.randrange(60)
        ts = datetime.combine(base + timedelta(days=day), datetime.min.time()) + timedelta(
            hours=hour, minutes=minute, seconds=second
        )

        attrs, objects = _attributes(rng, event_type)
        severity = _severity(event_type, attrs)
        n_tracks = 2 if len(objects) > 1 else 1
        track_ids = sorted(rng.sample(range(1, 200), n_tracks))
        frame_index = rng.randint(0, 1800)
        event_id = f"evt-{i:04d}"
        date_str = ts.date().isoformat()

        events.append(
            Event(
                id=event_id,
                timestamp=ts.isoformat(timespec="seconds"),
                camera_id=camera,
                zone=zone,
                event_type=event_type,
                severity=severity,
                confidence=round(rng.uniform(0.62, 0.98), 2),
                objects=objects,
                track_ids=track_ids,
                attributes=attrs,
                frame_index=frame_index,
                frame_uri=f"frames/{camera}/{date_str}/{event_id}_f{frame_index}.jpg",
                clip_uri=f"clips/{camera}/{date_str}/{event_id}.mp4",
            )
        )

    # Stable chronological order — mirrors how events stream off the cameras.
    events.sort(key=lambda e: e.timestamp)
    return events
