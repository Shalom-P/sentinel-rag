from __future__ import annotations

from sentinel.eval import metrics
from sentinel.eval.harness import evaluate, load_cases, relevant_ids


def test_retrieval_metrics_on_toy_ranking():
    retrieved = ["a", "x", "b", "y", "c"]
    relevant = {"a", "b", "c"}
    assert metrics.mrr(retrieved, relevant) == 1.0
    assert metrics.recall_at_k(retrieved, relevant, 5) == 1.0
    assert metrics.precision_at_k(retrieved, relevant, 5) == 3 / 5
    assert metrics.hit_rate_at_k(retrieved, relevant, 1) == 1.0
    # nDCG: perfect order would be a,b,c first; this ranking is imperfect -> < 1
    assert 0.0 < metrics.ndcg_at_k(retrieved, relevant, 5) < 1.0


def test_metrics_undefined_when_no_relevant():
    assert metrics.recall_at_k(["a"], set(), 5) is None
    assert metrics.mean([None, None]) == 0.0
    assert metrics.mean([1.0, None, 0.0]) == 0.5


def test_idk_correctness_logic():
    assert metrics.idk_correct(is_idk=False, should_answer=True) == 1.0
    assert metrics.idk_correct(is_idk=True, should_answer=False) == 1.0
    assert metrics.idk_correct(is_idk=True, should_answer=True) == 0.0


def test_relevant_ids_match_filter(pipeline, settings):
    cases = load_cases(settings.eval_dir / "testcases.json")
    case = next(c for c in cases if c.id == "ans-ppe-dock")
    rel = relevant_ids(case, pipeline.chunks)
    assert rel
    assert all(
        pipeline.chunks_by_id[cid].metadata["event_type"] == "ppe_violation" for cid in rel
    )


def test_full_stack_beats_baseline_and_abstains(settings):
    summary = evaluate(settings, write=False)
    cfgs = summary["configs"]
    baseline = cfgs["baseline_dense"]["retrieval"]["recall@k"]
    full = cfgs["full"]["retrieval"]["recall@k"]
    assert full >= baseline  # the retrieval stack does not regress recall
    assert cfgs["full"]["retrieval"]["precision@k"] >= cfgs["baseline_dense"]["retrieval"]["precision@k"]
    # full stack abstains correctly on impossible queries; agent counts exactly
    assert cfgs["full"]["abstain_accuracy"] == 1.0
    assert summary["agent"]["count_exact_match"] == 1.0
