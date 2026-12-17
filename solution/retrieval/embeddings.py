"""Dense embeddings with sentence-transformers (BAAI/bge-base-en-v1.5 by default).

The model is loaded once per process (lazily) and vectors are L2-normalised, so the inner
product used by FAISS equals cosine similarity.
"""
from __future__ import annotations

import threading

import numpy as np

# bge models recommend this prefix for short search queries (not for the stored passages).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    try:        # cached model first: no network round trips on every start
                        self._model = SentenceTransformer(self.model_name, local_files_only=True)
                    except Exception:  # noqa: BLE001 - not cached yet: download it once
                        self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dim(self) -> int:
        model = self._load()
        getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        return int(getter())

    def _prefix(self) -> str:
        return BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self._load().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False,
                                   convert_to_numpy=True)
        return np.ascontiguousarray(vecs, dtype="float32")

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        vecs = self._load().encode([self._prefix() + t for t in texts], batch_size=32, normalize_embeddings=True,
                                   show_progress_bar=False, convert_to_numpy=True)
        return np.ascontiguousarray(vecs, dtype="float32")
