"""Cross-encoder reranking (cross-encoder/ms-marco-MiniLM-L6-v2 by default). Loaded once, lazily."""
from __future__ import annotations

import threading


class Reranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    try:        # cached model first: no network round trips on every start
                        self._model = CrossEncoder(self.model_name, local_files_only=True)
                    except Exception:  # noqa: BLE001 - not cached yet: download it once
                        self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Raw relevance logits, one per document (higher is more relevant)."""
        if not documents:
            return []
        scores = self._load().predict([(query, d) for d in documents], show_progress_bar=False, batch_size=32)
        return [float(s) for s in scores]
