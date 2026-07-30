"""Shared sentence-transformer embedder with a safe lazy-loading fallback."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

backend_root = Path(__file__).resolve().parents[2]
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional dependency may be missing
    SentenceTransformer = None


class LazyEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            if SentenceTransformer is None:
                raise RuntimeError("sentence-transformers is not available")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts):
        return self._load().encode(texts, convert_to_numpy=True)


embedder = LazyEmbedder()
