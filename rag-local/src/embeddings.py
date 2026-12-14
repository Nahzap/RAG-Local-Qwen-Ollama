"""Local embeddings with sentence-transformers, always on CPU."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_ROOT / ".env")


class Embedder:
    """Embed text on CPU so GPU VRAM stays free for the LLM."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        # Keep VRAM reserved for Ollama and its KV cache (e.g. 8 GB laptop GPUs).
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
