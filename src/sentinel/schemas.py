"""Typed data contracts for the whole pipeline.

The flow of types mirrors the flow of data:

    Detection ─▶ Event ─▶ Chunk ─▶ ScoredChunk ─▶ Citation ─▶ Answer

``Event`` is what a computer-vision pipeline emits. ``Chunk`` is the retrievable
unit (natural-language text + flat metadata for filtering). Everything after
that is retrieval/generation machinery.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class BBox(BaseModel):
    """Normalized bounding box (0-1) in xywh form."""

    x: float
    y: float
    w: float
    h: float


class Detection(BaseModel):
    """A single object detection within a frame (output of YOLO + a tracker)."""

    label: str
    confidence: float
    track_id: Optional[int] = None
    bbox: Optional[BBox] = None


class Event(BaseModel):
    """A structured video-analytics event — the output of the CV pipeline.

    This is the multimodal hinge: ``frame_uri``/``clip_uri`` point at the visual
    evidence, while the structured fields make the event filterable and the
    eventual ``description`` makes it retrievable by natural language.
    """

    id: str
    timestamp: str                      # ISO-8601, e.g. "2026-06-02T08:14:00"
    camera_id: str
    zone: str
    event_type: str                     # ppe_violation, near_miss, intrusion, ...
    severity: str                       # low | medium | high | critical
    confidence: float
    objects: List[str] = Field(default_factory=list)
    track_ids: List[int] = Field(default_factory=list)
    attributes: Dict[str, Any] = Field(default_factory=dict)
    frame_index: int = 0
    frame_uri: str = ""
    clip_uri: str = ""
    description: Optional[str] = None    # filled in by the chunker


class Chunk(BaseModel):
    """The retrievable unit: NL text + flattened metadata for filtered search."""

    id: str
    event_id: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ScoredChunk(BaseModel):
    """A chunk with retrieval scores attached (dense, bm25, rrf, rerank ...)."""

    chunk: Chunk
    score: float = 0.0
    scores: Dict[str, float] = Field(default_factory=dict)
    rank: Optional[int] = None


class Citation(BaseModel):
    """A grounded pointer back to the source event / frame."""

    marker: int                         # the [n] used inline in the answer
    chunk_id: str
    event_id: str
    camera_id: str
    zone: str
    timestamp: str
    event_type: str
    frame_uri: str
    clip_uri: str
    snippet: str


class Answer(BaseModel):
    """The final, grounded response returned to a caller."""

    question: str
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    contexts: List[str] = Field(default_factory=list)
    retrieval_mode: str = "hybrid_rerank"
    used_tool: Optional[str] = None
    is_idk: bool = False
    meta: Dict[str, Any] = Field(default_factory=dict)


# --- evaluation contracts -------------------------------------------------

class EvalCase(BaseModel):
    """One row of the evaluation set.

    ``relevant_filter`` is a metadata predicate that *defines* the ground-truth
    relevant set: at eval time we apply it across every chunk, so the gold set
    stays correct even if the (deterministic) dataset is regenerated. This avoids
    brittle hard-coded id lists.
    """

    id: str
    question: str
    kind: str = "answer"                # answer | aggregate | idk
    relevant_filter: Dict[str, Any] = Field(default_factory=dict)
    should_answer: bool = True
    expected_facts: List[str] = Field(default_factory=list)
    reference_answer: Optional[str] = None
    expected_tool: Optional[str] = None
    expected_count: Optional[int] = None
    notes: Optional[str] = None
