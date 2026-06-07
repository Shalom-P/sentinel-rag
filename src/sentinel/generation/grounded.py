"""Grounded answer generation with citations and a hard 'I don't know' guardrail.

Two design commitments make this trustworthy:

1.  **Every answer cites its sources.** Retrieved chunks are numbered ``[1..n]``
    and each maps to a :class:`~sentinel.schemas.Citation` pointing back at the
    source event, camera and frame/clip URI.
2.  **No context → no answer.** If retrieval is empty (e.g. a metadata filter
    excluded everything) or nothing clears a relevance floor, we abstain rather
    than hallucinate. This is the single most important hallucination control.

The default generator is *extractive*: it composes the answer deterministically
from the retrieved text, so it is grounded by construction. Configure a real LLM
and the same context block + system prompt are used instead.
"""

from __future__ import annotations

from typing import List, Optional

from ..config import Settings, get_settings
from ..schemas import Answer, Citation, ScoredChunk
from ..utils import content_tokens, split_sentences
from .llm import LLM

IDK_TEXT = (
    "I don't know based on the available video-analytics events — no sufficiently "
    "relevant events were retrieved for this question."
)

SYSTEM_PROMPT = (
    "You are a careful video-analytics assistant. Answer ONLY using the numbered "
    "CONTEXT events provided. Cite every claim with its source marker like [1] or "
    "[2]. If the context does not contain the answer, reply exactly: "
    f"\"{IDK_TEXT}\" Never invent events, cameras, times or counts."
)


def _snippet(text: str) -> str:
    sents = split_sentences(text)
    return sents[0] if sents else text[:180]


def build_citations(scored: List[ScoredChunk]) -> List[Citation]:
    citations: List[Citation] = []
    for i, sc in enumerate(scored, start=1):
        m = sc.chunk.metadata
        citations.append(
            Citation(
                marker=i,
                chunk_id=sc.chunk.id,
                event_id=sc.chunk.event_id,
                camera_id=m.get("camera_id", ""),
                zone=m.get("zone", ""),
                timestamp=m.get("timestamp", ""),
                event_type=m.get("event_type", ""),
                frame_uri=m.get("frame_uri", ""),
                clip_uri=m.get("clip_uri", ""),
                snippet=_snippet(sc.chunk.text),
            )
        )
    return citations


def build_context_block(scored: List[ScoredChunk]) -> str:
    lines = []
    for i, sc in enumerate(scored, start=1):
        m = sc.chunk.metadata
        meta = f"(camera {m.get('camera_id')}, {m.get('zone_label')}, {m.get('timestamp')})"
        lines.append(f"[{i}] {sc.chunk.text} {meta}")
    return "\n".join(lines)


class GroundedGenerator:
    def __init__(
        self, settings: Settings = None, llm: Optional[LLM] = None, coverage_floor: float = 0.12
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm
        self.coverage_floor = coverage_floor

    def _coverage(self, question: str, scored: List[ScoredChunk]) -> float:
        q = set(content_tokens(question))
        if not q:
            return 1.0
        best = 0.0
        for sc in scored:
            d = set(content_tokens(sc.chunk.text))
            best = max(best, len(q & d) / len(q))
        return best

    def generate(
        self,
        question: str,
        scored: List[ScoredChunk],
        retrieval_mode: str = "hybrid_rerank",
        used_tool: Optional[str] = None,
        prefix_facts: Optional[str] = None,
    ) -> Answer:
        # --- guardrail: abstain when there is nothing to ground on ----------
        # `prefix_facts` is an exact aggregate computed from the structured store
        # (e.g. a count/breakdown). It is authoritative and grounded by
        # construction, so its presence overrides the retrieval-coverage floor.
        if not prefix_facts and (not scored or self._coverage(question, scored) < self.coverage_floor):
            return Answer(
                question=question,
                answer=IDK_TEXT,
                citations=[],
                contexts=[],
                retrieval_mode=retrieval_mode,
                used_tool=used_tool,
                is_idk=True,
                meta={"reason": "no_relevant_context", "n_retrieved": len(scored)},
            )

        citations = build_citations(scored)
        contexts = [sc.chunk.text for sc in scored]

        if self.llm is not None:
            answer_text = self._llm_answer(question, scored, prefix_facts)
        else:
            answer_text = self._extractive_answer(scored, prefix_facts)

        return Answer(
            question=question,
            answer=answer_text,
            citations=citations,
            contexts=contexts,
            retrieval_mode=retrieval_mode,
            used_tool=used_tool,
            is_idk=False,
            meta={"generator": (self.llm.name if self.llm else "extractive"), "n_retrieved": len(scored)},
        )

    # --- extractive (offline default) --------------------------------------
    def _extractive_answer(self, scored: List[ScoredChunk], prefix_facts: Optional[str]) -> str:
        n = len(scored)
        etypes = {sc.chunk.metadata.get("event_label") for sc in scored}
        zones = {sc.chunk.metadata.get("zone_label") for sc in scored}
        dates = {sc.chunk.metadata.get("date") for sc in scored}

        lead = f"Retrieved {n} relevant event" + ("s" if n != 1 else "")
        if len(etypes) == 1:
            lead += f" of type {next(iter(etypes))}"
        if len(zones) == 1:
            lead += f" in the {next(iter(zones))}"
        if len(dates) == 1:
            lead += f" on {next(iter(dates))}"
        lead += ":"

        lines: List[str] = []
        if prefix_facts:
            lines.append(prefix_facts)
        lines.append(lead)
        for i, sc in enumerate(scored, start=1):
            lines.append(f"[{i}] {_snippet(sc.chunk.text)}")
        lines.append("Each [n] cites the source camera frame/clip for verification.")
        return "\n".join(lines)

    # --- LLM-backed --------------------------------------------------------
    def _llm_answer(  # pragma: no cover - requires a provider
        self, question: str, scored: List[ScoredChunk], prefix_facts: Optional[str]
    ) -> str:
        context = build_context_block(scored)
        fact_block = f"\nVERIFIED AGGREGATES:\n{prefix_facts}\n" if prefix_facts else ""
        prompt = (
            f"CONTEXT EVENTS:\n{context}\n{fact_block}\n"
            f"QUESTION: {question}\n\n"
            "Answer in 2-4 sentences, citing sources inline with [n]."
        )
        return self.llm.complete(SYSTEM_PROMPT, prompt)
