"""Tools the agent can call.

The point of having tools is that *some questions are not retrieval questions*.
"How many PPE violations happened on Tuesday?" should be answered by an exact
aggregation over the structured event store — not by an LLM eyeballing five
retrieved snippets and guessing a number. These tools provide that exactness;
the agent decides when to reach for them.
"""

from __future__ import annotations

import abc
from typing import Any, Dict, List

from ..filters import matches
from ..schemas import ScoredChunk


class Tool(abc.ABC):
    name: str = "tool"
    description: str = ""

    @abc.abstractmethod
    def run(self, **kwargs) -> Any: ...


class CountEventsTool(Tool):
    name = "count_events"
    description = "Exact count of events matching a metadata filter (a live KPI lookup)."

    def __init__(self, pipeline) -> None:
        self._pipeline = pipeline

    def run(self, filters: Dict[str, Any] = None) -> int:
        # Single source of truth for counting lives on the pipeline.
        return self._pipeline.count(filters or {})


class BreakdownTool(Tool):
    name = "breakdown_events"
    description = "Group matching events by a dimension (zone, camera, day, type) and count each."

    def __init__(self, pipeline) -> None:
        self._pipeline = pipeline

    def run(self, filters: Dict[str, Any] = None, group_by: str = "event_label") -> Dict[str, Any]:
        filters = filters or {}
        counts: Dict[str, int] = {}
        for ch in self._pipeline.chunks:
            if not matches(ch.metadata, filters):
                continue
            key = str(ch.metadata.get(group_by, "unknown"))
            counts[key] = counts.get(key, 0) + 1
        ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        return {
            "group_by": group_by,
            "counts": dict(ordered),
            "top": (ordered[0] if ordered else None),
            "total": sum(counts.values()),
        }


class RetrieveTool(Tool):
    name = "retrieve_events"
    description = "Hybrid + reranked retrieval of the most relevant events for a question."

    def __init__(self, pipeline) -> None:
        self._pipeline = pipeline

    def run(
        self,
        question: str,
        filters: Dict[str, Any] = None,
        mode: str = "hybrid_rerank",
        top_k: int = None,
    ) -> List[ScoredChunk]:
        return self._pipeline.retrieve_scored(question, mode=mode, filters=filters, top_k=top_k)
