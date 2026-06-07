"""``RAGPipeline`` — the one object that wires the whole system together.

    events -> chunks -> embeddings -> vector store --\
                     \-> BM25 index ------------------+-> Retriever (hybrid+rerank)
                                                          -> GroundedGenerator -> Answer
                                                          ReActAgent wraps all of it

Construct it with :meth:`RAGPipeline.build` (loads events from disk, or
generates the deterministic synthetic corpus in memory) and then call
:meth:`query` / :meth:`agent_query`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .agent.react import ReActAgent
from .config import Settings, get_settings
from .embeddings import make_embedder
from .filters import matches
from .generation import GroundedGenerator, make_llm
from .index.bm25 import BM25Index
from .ingestion.chunking import chunk_events
from .ingestion.cv_pipeline import load_events
from .retrieval.query_understanding import infer_filters
from .retrieval.retriever import Retriever
from .schemas import Answer, Chunk, Event
from .vectorstore import make_vector_store
from .vectorstore.base import VectorRecord


def read_events(path: Path) -> List[Event]:
    events: List[Event] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(Event.model_validate_json(line))
    return events


def write_events(events: List[Event], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for event in events:
            fh.write(event.model_dump_json() + "\n")


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        events: List[Event],
        chunks: List[Chunk],
        embedder,
        store,
        bm25: BM25Index,
        reranker,
        generator: GroundedGenerator,
    ) -> None:
        self.settings = settings
        self.events = events
        self.events_by_id = {e.id: e for e in events}
        self.chunks = chunks
        self.chunks_by_id = {c.id: c for c in chunks}
        self.embedder = embedder
        self.store = store
        self.bm25 = bm25
        self.reranker = reranker
        self.generator = generator
        self.retriever = Retriever(embedder, store, bm25, reranker, self.chunks_by_id, settings)
        self.agent = ReActAgent(self)

    # --- construction ------------------------------------------------------
    @classmethod
    def from_events(cls, events: List[Event], settings: Settings = None) -> "RAGPipeline":
        settings = settings or get_settings()
        if settings.max_events:
            events = events[: settings.max_events]

        chunks = chunk_events(events)
        texts = [c.text for c in chunks]
        ids = [c.id for c in chunks]

        embedder = make_embedder(settings).fit(texts)
        vectors = embedder.embed_documents(texts)

        store = make_vector_store(settings, dim=embedder.dim)
        records = [
            VectorRecord(id=c.id, vector=vectors[i], payload={**c.metadata, "text": c.text})
            for i, c in enumerate(chunks)
        ]
        store.upsert(records)

        bm25 = BM25Index(k1=settings.bm25_k1, b=settings.bm25_b).fit(ids, texts)
        reranker = make_reranker_for(settings, bm25)
        generator = GroundedGenerator(settings, llm=make_llm(settings))

        return cls(settings, events, chunks, embedder, store, bm25, reranker, generator)

    @classmethod
    def build(cls, settings: Settings = None) -> "RAGPipeline":
        """Load events from disk if present, otherwise generate them in memory."""
        settings = settings or get_settings()
        if settings.events_path.exists():
            events = read_events(settings.events_path)
        else:
            events = load_events(settings)
        return cls.from_events(events, settings)

    # --- core operations ---------------------------------------------------
    def _resolve_filters(
        self, question: str, filters: Optional[Dict[str, Any]], auto_filter: bool
    ) -> Dict[str, Any]:
        if filters is not None:
            return filters
        if auto_filter:
            return infer_filters(question, self.settings)
        return {}

    def retrieve_scored(
        self,
        question: str,
        mode: str = "hybrid_rerank",
        filters: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        auto_filter: bool = True,
    ):
        filt = self._resolve_filters(question, filters, auto_filter)
        return self.retriever.retrieve(question, mode=mode, top_k=top_k, filt=filt)

    def query(
        self,
        question: str,
        mode: str = "hybrid_rerank",
        filters: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        auto_filter: bool = True,
    ) -> Answer:
        scored = self.retrieve_scored(
            question, mode=mode, filters=filters, top_k=top_k, auto_filter=auto_filter
        )
        return self.generator.generate(question, scored, retrieval_mode=mode)

    def agent_query(self, question: str, mode: str = "hybrid_rerank", top_k: Optional[int] = None) -> Answer:
        return self.agent.run(question, mode=mode, top_k=top_k)

    def count(self, filters: Optional[Dict[str, Any]] = None) -> int:
        filters = filters or {}
        return sum(1 for ch in self.chunks if matches(ch.metadata, filters))

    def info(self) -> Dict[str, Any]:
        return {
            "n_events": len(self.events),
            "n_chunks": len(self.chunks),
            "embedder": self.embedder.name,
            "vector_store": self.store.name,
            "reranker": self.reranker.name,
            "generator": (self.generator.llm.name if self.generator.llm else "extractive"),
            **self.settings.describe(),
        }


def make_reranker_for(settings: Settings, bm25: BM25Index):
    # Imported here to keep the module import graph shallow.
    from .retrieval.rerank import make_reranker

    return make_reranker(settings, idf=bm25.idf)
