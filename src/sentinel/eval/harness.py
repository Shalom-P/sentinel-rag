"""The evaluation harness: run the test set through several retrieval strategies
and report what each one buys you.

The headline it produces — "recall@5 went from X to Y when we added hybrid search,
metadata filtering and reranking" — is computed here from real runs, not asserted.
Ground-truth relevant sets are derived from each case's ``relevant_filter`` over
the (deterministic) corpus, so the gold labels can never drift from the data.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ..config import Settings, get_settings
from ..filters import matches
from ..pipeline import RAGPipeline
from ..schemas import EvalCase
from . import metrics


@dataclass
class EvalConfig:
    name: str
    label: str
    mode: str
    auto_filter: bool


# Ablation order: each row adds exactly one technique on top of the previous,
# so the marginal value of fusion, reranking and metadata filtering is isolated.
DEFAULT_CONFIGS: List[EvalConfig] = [
    EvalConfig("baseline_dense", "Dense top-k (baseline)", "dense", False),
    EvalConfig("hybrid_fusion", "+ Hybrid fusion (BM25 + RRF)", "hybrid", False),
    EvalConfig("hybrid_rerank", "+ Reranking", "hybrid_rerank", False),
    EvalConfig("full", "+ Metadata filtering (full stack)", "hybrid_rerank", True),
]


def load_cases(path: Path) -> List[EvalCase]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [EvalCase(**row) for row in raw]


def relevant_ids(case: EvalCase, chunks) -> set:
    return {c.id for c in chunks if matches(c.metadata, case.relevant_filter)}


def _run_config(
    pipeline: RAGPipeline, cases: List[EvalCase], rel_map: Dict[str, set], cfg: EvalConfig, k: int
) -> Dict:
    ret_accum: Dict[str, list] = defaultdict(list)
    faith, arel, acorr, abstain = [], [], [], []

    for case in cases:
        if case.kind == "aggregate":
            continue
        scored = pipeline.retrieve_scored(case.question, mode=cfg.mode, auto_filter=cfg.auto_filter)
        ans = pipeline.generator.generate(case.question, scored, retrieval_mode=cfg.mode)
        abstain.append(metrics.idk_correct(ans.is_idk, case.should_answer))

        if case.kind == "answer":
            retrieved = [sc.chunk.id for sc in scored]
            for key, val in metrics.retrieval_metrics(retrieved, rel_map[case.id], k).items():
                ret_accum[key].append(val)
            faith.append(metrics.faithfulness(ans.answer, ans.contexts))
            arel.append(metrics.answer_relevance(ans.answer, case.question, pipeline.embedder))
            acorr.append(metrics.answer_correctness(ans.answer, case.expected_facts))

    return {
        "retrieval": {key: metrics.mean(vals) for key, vals in ret_accum.items()},
        "answer": {
            "faithfulness": metrics.mean(faith),
            "answer_relevance": metrics.mean(arel),
            "answer_correctness": metrics.mean(acorr),
        },
        "abstain_accuracy": metrics.mean(abstain),
    }


def _run_agent(pipeline: RAGPipeline, cases: List[EvalCase], rel_map: Dict[str, set]) -> Dict:
    details = []
    correct = 0
    total = 0
    for case in cases:
        if case.kind != "aggregate":
            continue
        total += 1
        ans = pipeline.agent_query(case.question)
        expected = len(rel_map[case.id])
        got = ans.meta.get("count")
        ok = got == expected
        correct += 1 if ok else 0
        details.append(
            {"id": case.id, "question": case.question, "expected": expected, "got": got,
             "tool": ans.used_tool, "ok": ok}
        )
    return {"count_exact_match": (correct / total if total else 0.0), "n": total, "details": details}


def evaluate(
    settings: Settings = None,
    configs: Optional[List[EvalConfig]] = None,
    write: bool = True,
) -> Dict:
    settings = settings or get_settings()
    configs = configs or DEFAULT_CONFIGS

    pipeline = RAGPipeline.build(settings)
    cases = load_cases(settings.eval_dir / "testcases.json")
    rel_map = {case.id: relevant_ids(case, pipeline.chunks) for case in cases}
    k = settings.top_k

    config_results = {cfg.name: {"label": cfg.label, **_run_config(pipeline, cases, rel_map, cfg, k)}
                      for cfg in configs}
    agent_results = _run_agent(pipeline, cases, rel_map)

    summary = {
        "meta": {
            "k": k,
            "n_cases": len(cases),
            "n_answer_cases": sum(1 for c in cases if c.kind == "answer"),
            "n_idk_cases": sum(1 for c in cases if c.kind == "idk"),
            "n_aggregate_cases": sum(1 for c in cases if c.kind == "aggregate"),
            "pipeline": pipeline.info(),
        },
        "configs": config_results,
        "agent": agent_results,
    }

    if write:
        settings.eval_dir.mkdir(parents=True, exist_ok=True)
        (settings.eval_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (settings.eval_dir / "results.md").write_text(format_markdown(summary), encoding="utf-8")

    return summary


def _f(value) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "—"


def format_markdown(summary: Dict) -> str:
    meta = summary["meta"]
    k = meta["k"]
    lines: List[str] = []
    lines.append(f"### Retrieval & answer quality (k={k})")
    lines.append("")
    header = (
        f"| Configuration | Recall@{k} | Precision@{k} | MRR | nDCG@{k} | Hit@{k} "
        "| Faithfulness | Ans. Relevance | Ans. Correctness | Abstain Acc. |"
    )
    sep = "|" + "|".join(["---"] * 10) + "|"
    lines.append(header)
    lines.append(sep)
    for cfg in summary["configs"].values():
        r = cfg["retrieval"]
        a = cfg["answer"]
        lines.append(
            "| {label} | {recall} | {prec} | {mrr} | {ndcg} | {hit} | {faith} | {arel} | {acorr} | {abst} |".format(
                label=cfg["label"],
                recall=_f(r.get("recall@k")),
                prec=_f(r.get("precision@k")),
                mrr=_f(r.get("mrr")),
                ndcg=_f(r.get("ndcg@k")),
                hit=_f(r.get("hit_rate")),
                faith=_f(a.get("faithfulness")),
                arel=_f(a.get("answer_relevance")),
                acorr=_f(a.get("answer_correctness")),
                abst=_f(cfg.get("abstain_accuracy")),
            )
        )
    lines.append("")
    agent = summary["agent"]
    pct = 100.0 * agent["count_exact_match"]
    lines.append(
        f"**Agentic aggregation:** the agent routed {agent['n']} counting questions to the exact "
        f"`count_events` tool and matched ground truth on **{pct:.0f}%** of them "
        "(a plain retrieve-then-read pipeline cannot count reliably)."
    )
    return "\n".join(lines)
