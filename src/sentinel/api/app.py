"""FastAPI service.

    GET  /                  service + backend info
    GET  /health            readiness probe
    POST /query             grounded RAG answer (hybrid + rerank by default)
    POST /agent             agentic answer (routes to count/breakdown/retrieve)
    POST /events/count      exact count for a metadata filter
    GET  /eval/summary      last evaluation results, if present

The pipeline is built once, lazily, on first use and cached — so import is cheap
and tests can inject a prebuilt pipeline.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..config import get_settings
from ..pipeline import RAGPipeline
from ..schemas import Answer

_PIPELINE: Optional[RAGPipeline] = None
_PIPELINE_LOCK = threading.Lock()


def get_pipeline() -> RAGPipeline:
    # Double-checked locking: FastAPI runs sync routes in a threadpool, so two
    # concurrent first requests must not each build (and index) a pipeline.
    global _PIPELINE
    if _PIPELINE is None:
        with _PIPELINE_LOCK:
            if _PIPELINE is None:
                _PIPELINE = RAGPipeline.build(get_settings())
    return _PIPELINE


def set_pipeline(pipeline: RAGPipeline) -> None:
    """Inject a prebuilt pipeline (used by tests to avoid re-indexing)."""
    global _PIPELINE
    _PIPELINE = pipeline


class QueryRequest(BaseModel):
    question: str = Field(..., examples=["Summarize PPE violations at the loading dock on 2026-06-02"])
    mode: str = "hybrid_rerank"
    top_k: Optional[int] = None
    filters: Optional[Dict[str, Any]] = None
    auto_filter: bool = True


class AgentRequest(BaseModel):
    question: str = Field(..., examples=["How many near-miss events happened in the forklift lane on 2026-06-03?"])
    mode: str = "hybrid_rerank"
    top_k: Optional[int] = None


class CountRequest(BaseModel):
    filters: Dict[str, Any] = Field(default_factory=dict)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Sentinel-RAG",
        version="0.1.0",
        description="Multimodal, agentic RAG over video-analytics events.",
    )

    @app.get("/")
    def root() -> Dict[str, Any]:
        return {
            "service": "sentinel-rag",
            "version": "0.1.0",
            "docs": "/docs",
            "pipeline": get_pipeline().info(),
        }

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", **get_pipeline().info()}

    @app.post("/query", response_model=Answer)
    def query(req: QueryRequest) -> Answer:
        return get_pipeline().query(
            req.question,
            mode=req.mode,
            top_k=req.top_k,
            filters=req.filters,
            auto_filter=req.auto_filter,
        )

    @app.post("/agent", response_model=Answer)
    def agent(req: AgentRequest) -> Answer:
        return get_pipeline().agent_query(req.question, mode=req.mode, top_k=req.top_k)

    @app.post("/events/count")
    def count(req: CountRequest) -> Dict[str, Any]:
        n = get_pipeline().count(req.filters)
        return {"count": n, "filters": req.filters}

    @app.get("/eval/summary")
    def eval_summary() -> Dict[str, Any]:
        path = get_settings().eval_dir / "results.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="No eval results yet. Run: sentinel eval")
        return json.loads(path.read_text(encoding="utf-8"))

    return app


app = create_app()
