from __future__ import annotations


def test_count_question_routes_to_exact_count_tool(pipeline):
    q = "How many PPE violations were there at the loading dock on 2026-06-03?"
    ans = pipeline.agent_query(q)
    assert ans.used_tool == "count_events"
    expected = pipeline.count(
        {"event_type": "ppe_violation", "zone": "loading_dock", "date": "2026-06-03"}
    )
    assert ans.meta["count"] == expected
    assert str(expected) in ans.answer  # the exact number is stated and grounded


def test_breakdown_question_routes_to_breakdown_tool(pipeline):
    ans = pipeline.agent_query("Which zone had the most intrusions?")
    assert ans.used_tool == "breakdown_events"
    assert ans.meta.get("breakdown")


def test_plain_question_routes_to_retrieval(pipeline):
    ans = pipeline.agent_query("Summarize loitering events at the entrance gate on 2026-06-01")
    assert ans.used_tool == "retrieve_events"
    assert ans.meta.get("trace")  # ReAct trace is recorded


def test_count_of_impossible_query_is_zero(pipeline):
    ans = pipeline.agent_query("How many PPE violations happened in the yard?")
    assert ans.used_tool == "count_events"
    assert ans.meta["count"] == 0
