from __future__ import annotations

import pytest

from sentinel.filters import matches
from sentinel.retrieval.fusion import fuse_and_rank, reciprocal_rank_fusion
from sentinel.retrieval.query_understanding import infer_filters


def test_malformed_filter_operands_do_not_raise():
    # A bad operand must degrade to "no match", never crash retrieval/the API.
    assert matches({"event_type": "intrusion"}, {"event_type": {"$in": 5}}) is False
    assert matches({"objects": ["person"]}, {"objects": {"$contains_any": 7}}) is False
    # Unknown operators are still a programming error and surface loudly.
    with pytest.raises(ValueError):
        matches({"x": 1}, {"x": {"$wat": 1}})


def test_infer_filters_extracts_zone_event_and_date(settings):
    f = infer_filters("Summarize PPE violations at the loading dock on 2026-06-03", settings)
    assert f == {"zone": "loading_dock", "event_type": "ppe_violation", "date": "2026-06-03"}


def test_infer_filters_word_boundary_regression(settings):
    # "ppe" must not be matched inside "happened" -> this is intrusion, not ppe.
    f = infer_filters("What intrusions happened at the entrance gate on 2026-06-04", settings)
    assert f["event_type"] == "intrusion"
    assert f["zone"] == "entrance_gate"


def test_reciprocal_rank_fusion_prefers_consensus():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    order = fuse_and_rank([["a", "b", "c"], ["b", "a", "d"]], k=60)
    # 'a' and 'b' appear high in both lists -> ranked above 'c'/'d'
    assert set(order[:2]) == {"a", "b"}
    assert fused["a"] > fused["c"]


def test_metadata_filtered_retrieval_only_returns_matching_zone(pipeline):
    scored = pipeline.retrieve_scored(
        "near-miss events", mode="hybrid", filters={"zone": "forklift_lane"}, auto_filter=False
    )
    assert scored
    assert all(sc.chunk.metadata["zone"] == "forklift_lane" for sc in scored)


def test_dense_retrieval_finds_on_topic_chunk(pipeline):
    scored = pipeline.retrieve_scored(
        "vehicle overspeed in the yard", mode="dense", auto_filter=False, top_k=10
    )
    assert any(sc.chunk.metadata["event_type"] == "vehicle_overspeed" for sc in scored)


def test_hybrid_attaches_component_scores(pipeline):
    scored = pipeline.retrieve_scored("loitering at the entrance gate", mode="hybrid", auto_filter=False)
    assert scored
    top = scored[0]
    assert "dense" in top.scores and "bm25" in top.scores and "rrf" in top.scores


def test_empty_filter_behaves_like_no_filter(pipeline):
    a = pipeline.retrieve_scored("intrusion alerts", mode="hybrid", filters={}, auto_filter=False)
    assert a  # an empty filter dict must not exclude everything
