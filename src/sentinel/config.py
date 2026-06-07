"""Central configuration.

Everything is overridable by environment variable so the same code runs in three
modes without edits:

* **offline (default)** — deterministic TF-IDF embeddings, an in-process NumPy
  vector store, a lexical reranker and an extractive grounded generator. No
  downloads, no services, no keys. This is what CI and the tests exercise.
* **production** — set ``SENTINEL_EMBEDDING_BACKEND=sentence-transformer``,
  ``SENTINEL_VECTOR_BACKEND=qdrant``, ``SENTINEL_RERANKER=cross-encoder`` and
  ``SENTINEL_LLM_PROVIDER=ollama|openai|anthropic``.
* **anything in between** — the backends are independent, so you can turn on
  Qdrant while keeping the offline embedder, etc.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

PACKAGE_ROOT = Path(__file__).resolve().parent          # .../src/sentinel
REPO_ROOT = PACKAGE_ROOT.parent.parent                  # repo root


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_opt(name: str) -> Optional[str]:
    value = os.environ.get(name)
    return value or None


@dataclass
class Settings:
    """Resolved configuration. Construct via :func:`get_settings`."""

    # --- storage layout ----------------------------------------------------
    data_dir: Path = field(
        default_factory=lambda: Path(_env("SENTINEL_DATA_DIR", str(REPO_ROOT / "data")))
    )

    # --- synthetic dataset (deterministic) ---------------------------------
    seed: int = field(default_factory=lambda: _env_int("SENTINEL_SEED", 1234))
    num_events: int = field(default_factory=lambda: _env_int("SENTINEL_NUM_EVENTS", 360))
    base_date: str = field(default_factory=lambda: _env("SENTINEL_BASE_DATE", "2026-06-01"))
    num_days: int = field(default_factory=lambda: _env_int("SENTINEL_NUM_DAYS", 7))
    max_events: Optional[int] = field(
        default_factory=lambda: (
            int(os.environ["SENTINEL_MAX_EVENTS"]) if os.environ.get("SENTINEL_MAX_EVENTS") else None
        )
    )

    # --- embeddings --------------------------------------------------------
    # tfidf (offline default) | sentence-transformer
    embedding_backend: str = field(
        default_factory=lambda: _env("SENTINEL_EMBEDDING_BACKEND", "tfidf")
    )
    embedding_model: str = field(
        default_factory=lambda: _env("SENTINEL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    embedding_dim: int = field(default_factory=lambda: _env_int("SENTINEL_EMBEDDING_DIM", 4096))

    # --- vector store ------------------------------------------------------
    # auto | numpy | qdrant   (auto -> qdrant only if SENTINEL_QDRANT_URL/PATH set)
    vector_backend: str = field(default_factory=lambda: _env("SENTINEL_VECTOR_BACKEND", "auto"))
    qdrant_url: Optional[str] = field(default_factory=lambda: _env_opt("SENTINEL_QDRANT_URL"))
    qdrant_path: Optional[str] = field(default_factory=lambda: _env_opt("SENTINEL_QDRANT_PATH"))
    collection: str = field(default_factory=lambda: _env("SENTINEL_COLLECTION", "sentinel_events"))

    # --- lexical index (BM25) ---------------------------------------------
    bm25_k1: float = field(default_factory=lambda: _env_float("SENTINEL_BM25_K1", 1.5))
    bm25_b: float = field(default_factory=lambda: _env_float("SENTINEL_BM25_B", 0.75))

    # --- retrieval ---------------------------------------------------------
    top_k: int = field(default_factory=lambda: _env_int("SENTINEL_TOP_K", 5))
    candidate_k: int = field(default_factory=lambda: _env_int("SENTINEL_CANDIDATE_K", 24))
    rrf_k: int = field(default_factory=lambda: _env_int("SENTINEL_RRF_K", 60))
    # lexical (offline default) | cross-encoder | none
    reranker_backend: str = field(default_factory=lambda: _env("SENTINEL_RERANKER", "lexical"))
    cross_encoder_model: str = field(
        default_factory=lambda: _env(
            "SENTINEL_CROSS_ENCODER", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
    )

    # --- generation --------------------------------------------------------
    # extractive (offline default) | ollama | openai | anthropic
    llm_provider: str = field(default_factory=lambda: _env("SENTINEL_LLM_PROVIDER", "extractive"))
    llm_model: str = field(default_factory=lambda: _env("SENTINEL_LLM_MODEL", "llama3.1"))
    ollama_url: str = field(
        default_factory=lambda: _env("SENTINEL_OLLAMA_URL", "http://localhost:11434")
    )
    # Grounding guardrail: if the best retrieval score is below this, answer "I don't know".
    idk_min_score: float = field(default_factory=lambda: _env_float("SENTINEL_IDK_MIN_SCORE", 0.06))

    # --- derived (computed) -----------------------------------------------
    events_path: Path = field(init=False)
    eval_dir: Path = field(init=False)
    index_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.events_path = self.data_dir / "events" / "events.jsonl"
        self.eval_dir = self.data_dir / "eval"
        self.index_dir = self.data_dir / "index"

    def describe(self) -> dict:
        """A small, log-friendly snapshot of the active backends."""
        return {
            "embedding_backend": self.embedding_backend,
            "embedding_dim": self.embedding_dim,
            "vector_backend": self.vector_backend,
            "reranker_backend": self.reranker_backend,
            "llm_provider": self.llm_provider,
            "top_k": self.top_k,
            "candidate_k": self.candidate_k,
        }


def get_settings(**overrides) -> Settings:
    """Return settings resolved from the environment, with optional overrides.

    ``get_settings(top_k=8, llm_provider="ollama")`` is the canonical way to
    tweak a single run without mutating global state.
    """
    settings = Settings()
    if overrides:
        settings = replace(settings, **overrides)
    return settings
