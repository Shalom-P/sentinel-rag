from __future__ import annotations

from sentinel.config import get_settings
from sentinel.ingestion.chunking import chunk_events, event_to_chunk
from sentinel.ingestion.synth import generate_events


def test_generation_is_deterministic():
    a = generate_events(get_settings())
    b = generate_events(get_settings())
    assert len(a) == len(b) == get_settings().num_events
    assert [e.id for e in a] == [e.id for e in b]
    assert [e.timestamp for e in a] == [e.timestamp for e in b]


def test_events_are_chronological_and_well_formed():
    events = generate_events(get_settings())
    timestamps = [e.timestamp for e in events]
    assert timestamps == sorted(timestamps)
    for e in events[:50]:
        assert e.camera_id.startswith("cam-")
        assert 0.0 <= e.confidence <= 1.0
        assert e.severity in {"low", "medium", "high", "critical"}
        assert e.objects


def test_chunk_has_rich_filterable_metadata():
    events = generate_events(get_settings())
    chunk = event_to_chunk(events[0])
    for key in ("zone", "event_type", "date", "day_of_week", "severity", "frame_uri", "hour"):
        assert key in chunk.metadata
    assert chunk.text and chunk.text == events[0].description
    assert chunk.id == f"chunk-{events[0].id}"


def test_chunk_count_matches_event_count():
    events = generate_events(get_settings())
    chunks = chunk_events(events)
    assert len(chunks) == len(events)
    assert len({c.id for c in chunks}) == len(chunks)  # unique ids
