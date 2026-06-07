"""Optional RAGAS cross-check.

The self-contained metrics in :mod:`sentinel.eval.metrics` are what CI runs (no
heavy deps, fully reproducible). This adapter shows that the same evaluation maps
cleanly onto RAGAS when you want an independent, LLM-graded second opinion:

    pip install '.[eval]'
    SENTINEL_LLM_PROVIDER=ollama python -c "from sentinel.eval.ragas_adapter import run_ragas; run_ragas()"

It is imported lazily so the default install never needs ``ragas``/``datasets``.
"""

from __future__ import annotations

from typing import Dict, List

from ..config import Settings, get_settings
from ..pipeline import RAGPipeline
from .harness import load_cases


def build_ragas_dataset(settings: Settings = None) -> List[Dict]:
    """Produce the records RAGAS expects: question, answer, contexts, ground_truth."""
    settings = settings or get_settings()
    pipeline = RAGPipeline.build(settings)
    cases = load_cases(settings.eval_dir / "testcases.json")
    rows: List[Dict] = []
    for case in cases:
        if case.kind == "aggregate":
            continue
        ans = pipeline.query(case.question, mode="hybrid_rerank")
        rows.append(
            {
                "question": case.question,
                "answer": ans.answer,
                "contexts": ans.contexts,
                "ground_truth": case.reference_answer or " ".join(case.expected_facts),
            }
        )
    return rows


def run_ragas(settings: Settings = None):  # pragma: no cover - optional heavy dependency
    try:
        from datasets import Dataset  # type: ignore
        from ragas import evaluate as ragas_evaluate  # type: ignore
        from ragas.metrics import (  # type: ignore
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        raise RuntimeError("pip install '.[eval]' to run the RAGAS cross-check.") from exc

    rows = build_ragas_dataset(settings)
    dataset = Dataset.from_list(rows)
    result = ragas_evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    print(result)
    return result
