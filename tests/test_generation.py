from __future__ import annotations

from sentinel.eval.metrics import faithfulness


def test_grounded_answer_has_sequential_citations(pipeline):
    ans = pipeline.query("Summarize PPE violations at the loading dock on 2026-06-03")
    assert not ans.is_idk
    assert ans.citations
    assert [c.marker for c in ans.citations] == list(range(1, len(ans.citations) + 1))
    # every citation points at a real source frame
    assert all(c.frame_uri and c.event_id for c in ans.citations)


def test_answer_is_faithful_to_retrieved_context(pipeline):
    ans = pipeline.query("Show intrusion alerts in the yard on 2026-06-01")
    assert faithfulness(ans.answer, ans.contexts) >= 0.7


def test_abstains_when_filter_yields_no_events(pipeline):
    # PPE violations never occur in the yard -> the system must say "I don't know".
    ans = pipeline.query(
        "Summarize PPE violations in the yard",
        filters={"event_type": "ppe_violation", "zone": "yard"},
        auto_filter=False,
    )
    assert ans.is_idk
    assert ans.citations == []


def test_abstains_on_irrelevant_question(pipeline):
    ans = pipeline.query("xylophone zebra quantum teapot", auto_filter=False)
    assert ans.is_idk
