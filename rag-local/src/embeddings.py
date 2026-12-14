"""Embeddings locales con sentence-transformers, siempre en CPU."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_ROOT / ".env")


class Embedder:
    """Vectoriza textos en CPU para dejar la VRAM libre al LLM."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        # RTX 3070 de 8 GB: la VRAM queda reservada para Ollama y su caché KV.
        self.device = "cpu"
        self.model = SentenceTransformer(self.model_name, device=self.device)

    def embed(self, texts: str | list[str]) -> list[float] | list[list[float]]:
        single = isinstance(texts, str)
        payload = [texts] if single else list(texts)
        vectors = self.model.encode(
            payload,
            convert_to_numpy=True,
            normalize_embeddings=True,
            device=self.device,
        )
        as_lists = [vector.tolist() for vector in vectors]
        return as_lists[0] if single else as_lists

    @property
    def dimension(self) -> int:
        getter = getattr(self.model, "get_embedding_dimension", None)
        if getter is None:
            getter = self.model.get_sentence_embedding_dimension
        return int(getter())
