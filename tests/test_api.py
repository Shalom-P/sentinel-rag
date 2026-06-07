from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from sentinel.api.app import app, set_pipeline


@pytest.fixture(scope="module")
def client(pipeline):
    set_pipeline(pipeline)  # reuse the prebuilt pipeline (no re-indexing)
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["n_events"] > 0


def test_query_endpoint_returns_grounded_answer(client):
    r = client.post("/query", json={"question": "Summarize PPE violations at the loading dock on 2026-06-03"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"]
    assert body["is_idk"] is False


def test_agent_endpoint_counts(client):
    r = client.post("/agent", json={"question": "How many intrusion alerts occurred at the entrance gate on 2026-06-06?"})
    assert r.status_code == 200
    body = r.json()
    assert body["used_tool"] == "count_events"
    assert body["meta"]["count"] == 5


def test_count_endpoint(client):
    r = client.post("/events/count", json={"filters": {"event_type": "intrusion", "zone": "yard"}})
    assert r.status_code == 200
    assert r.json()["count"] > 0


def test_count_endpoint_handles_malformed_filter(client):
    # A malformed operand must return 200 with count 0, not a 500.
    r = client.post("/events/count", json={"filters": {"event_type": {"$in": 5}}})
    assert r.status_code == 200
    assert r.json()["count"] == 0
