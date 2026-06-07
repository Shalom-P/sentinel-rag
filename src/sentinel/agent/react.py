"""A ReAct-style orchestrator over the RAG core.

The agent follows the classic Thought → Action → Observation → Answer loop and
records the trace in ``answer.meta['trace']``. The *policy* (which tool to use)
is a transparent rule-based router here so the system is deterministic and
runnable offline; when an LLM provider is configured the very same tools and
trace structure are used, with the model choosing actions. This mirrors a
ReAct-over-KPIs agent, extended with retrieval.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..ingestion.chunking import EVENT_LABELS, ZONE_LABELS
from ..retrieval.query_understanding import infer_filters
from ..schemas import Answer
from .tools import BreakdownTool, CountEventsTool, RetrieveTool

COUNT_CUES = ["how many", "number of", "count of", "count the", "total number", "tally", "how often"]
BREAKDOWN_CUES = ["breakdown", "break down", "per zone", "per camera", "per day", "busiest"]
GROUP_TERMS = ["by zone", "by camera", "by day", "by type", "by date"]


def describe_filters(filters: Dict[str, Any]) -> str:
    sev = filters.get("severity")
    et = filters.get("event_type")
    type_label = EVENT_LABELS.get(et, et) if isinstance(et, str) else None
    sev_label = f"{sev}-severity " if isinstance(sev, str) else ""
    noun = f"{sev_label}{type_label} events" if type_label else f"{sev_label}events"

    desc = noun
    zone = filters.get("zone")
    if isinstance(zone, str):
        desc += f" in the {ZONE_LABELS.get(zone, zone)}"
    date = filters.get("date")
    if isinstance(date, str):
        desc += f" on {date}"
    objs = filters.get("objects")
    if isinstance(objs, dict) and objs.get("$contains_any"):
        desc += " involving " + " or ".join(objs["$contains_any"])
    return desc.strip()


class ReActAgent:
    def __init__(self, pipeline) -> None:
        self.pipeline = pipeline
        self.count_tool = CountEventsTool(pipeline)
        self.breakdown_tool = BreakdownTool(pipeline)
        self.retrieve_tool = RetrieveTool(pipeline)

    # --- routing policy ----------------------------------------------------
    def _intent(self, question: str) -> str:
        q = question.lower()
        is_breakdown = (
            any(c in q for c in BREAKDOWN_CUES)
            or any(g in q for g in GROUP_TERMS)
            or (("which" in q or "what" in q) and ("most" in q or "highest" in q or "busiest" in q))
        )
        if is_breakdown:
            return "breakdown"
        if any(c in q for c in COUNT_CUES):
            return "count"
        return "retrieve"

    def _group_dim(self, question: str) -> str:
        q = question.lower()
        if "camera" in q:
            return "camera_id"
        if "day" in q or "date" in q:
            return "day_of_week"
        if "type" in q:
            return "event_label"
        return "zone_label"

    # --- main loop ---------------------------------------------------------
    def run(self, question: str, mode: str = "hybrid_rerank", top_k: Optional[int] = None) -> Answer:
        filters = infer_filters(question, self.pipeline.settings)
        trace = [f"Thought: classify intent; inferred filters = {filters or '{}'}"]
        intent = self._intent(question)
        trace.append(f"Thought: intent = {intent}")

        if intent == "count":
            count = self.count_tool.run(filters=filters)
            trace.append(f"Action: count_events(filters={filters}) -> Observation: {count}")
            desc = describe_filters(filters)
            if count == 0:
                return Answer(
                    question=question,
                    answer=f"There were no {desc} in the indexed footage.",
                    used_tool="count_events",
                    retrieval_mode=mode,
                    is_idk=False,
                    meta={"trace": trace, "count": 0, "filters": filters},
                )
            prefix = f"Exact count: {count} {desc}."
            examples = self.retrieve_tool.run(question, filters=filters, mode=mode, top_k=min(3, top_k or 3))
            trace.append(f"Action: retrieve_events -> Observation: {len(examples)} example(s) to cite")
            ans = self.pipeline.generator.generate(
                question, examples, retrieval_mode=mode, used_tool="count_events", prefix_facts=prefix
            )
            ans.meta.update({"trace": trace, "count": count, "filters": filters})
            return ans

        if intent == "breakdown":
            dim = self._group_dim(question)
            result = self.breakdown_tool.run(filters=filters, group_by=dim)
            trace.append(f"Action: breakdown_events(group_by={dim}) -> Observation: {result['counts']}")
            if result["total"] == 0:
                return Answer(
                    question=question,
                    answer=f"There were no {describe_filters(filters) or 'matching events'} to break down.",
                    used_tool="breakdown_events",
                    retrieval_mode=mode,
                    is_idk=False,
                    meta={"trace": trace, "breakdown": {}, "filters": filters},
                )
            top = result["top"]
            counts_str = ", ".join(f"{k}: {v}" for k, v in result["counts"].items())
            prefix = f"Breakdown by {dim} — {counts_str}. Highest: {top[0]} with {top[1]}."
            examples = self.retrieve_tool.run(question, filters=filters, mode=mode, top_k=min(3, top_k or 3))
            ans = self.pipeline.generator.generate(
                question, examples, retrieval_mode=mode, used_tool="breakdown_events", prefix_facts=prefix
            )
            ans.meta.update({"trace": trace, "breakdown": result["counts"], "top": top, "filters": filters})
            return ans

        # default: retrieval-grounded answer
        scored = self.retrieve_tool.run(question, filters=filters, mode=mode, top_k=top_k)
        trace.append(f"Action: retrieve_events -> Observation: {len(scored)} result(s)")
        ans = self.pipeline.generator.generate(
            question, scored, retrieval_mode=mode, used_tool="retrieve_events"
        )
        ans.meta.update({"trace": trace, "filters": filters})
        return ans
