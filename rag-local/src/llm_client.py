"""Cliente HTTP contra el servidor local de Ollama."""

from __future__ import annotations

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_ROOT / ".env")


class LLMClient:
    """Genera texto con un modelo cuantizado servido por Ollama."""

    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        self.model = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")
        self.num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "4096"))

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        # API nativo: con qwen3.5, el endpoint /v1 puede vaciar `content` por thinking.
        base = self.base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        url = f"{base}/api/chat"
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"num_ctx": self.num_ctx},
        }
        try:
            response = requests.post(url, json=body, timeout=300)
        except requests.RequestException as exc:
            raise RuntimeError(
                "Ollama no está activo o no responde en "
                f"{url}. Arranca el servicio y descarga el modelo con "
                f"`ollama pull {self.model}`."
            ) from exc
        if not response.ok:
            raise RuntimeError(
                f"Ollama respondió HTTP {response.status_code} "
                f"para el modelo `{self.model}`: {response.text}"
            )

        message = response.json().get("message") or {}
        content = message.get("content") or ""
        if not content:
            raise RuntimeError("Ollama devolvió una respuesta vacía.")
        return content
