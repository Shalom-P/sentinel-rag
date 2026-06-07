"""Optional neural embeddings (sentence-transformers bi-encoder).

Enabled with ``SENTINEL_EMBEDDING_BACKEND=sentence-transformer``. Imported
lazily so the default offline path never requires torch.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .base import Embedder


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "sentence-transformers is not installed. Install the extra: "
                "pip install '.[transformers]'  (or keep the default tfidf backend)."
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._model_name = model_name
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return f"st:{self._model_name}"

    def embed_documents(self, texts: Iterable[str]) -> np.ndarray:  # pragma: no cover
        vecs = self._model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return vecs.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:  # pragma: no cover
        vec = self._model.encode(
            [text], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )[0]
        return vec.astype(np.float32)
