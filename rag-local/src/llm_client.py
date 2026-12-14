"""HTTP client for the local Ollama server."""

from __future__ import annotations

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_ROOT / ".env")


class LLMClient:
    """Generate text with a quantized model served by Ollama."""

    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        self.model = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")
        self.num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "4096"))

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        # Native API: with qwen3.5, the /v1 endpoint can empty `content` due to thinking.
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
                "Ollama is not running or not reachable at "
                f"{url}. Start the service and pull the model with "
                f"`ollama pull {self.model}`."
            ) from exc
        if not response.ok:
            raise RuntimeError(
                f"Ollama returned HTTP {response.status_code} "
                f"for model `{self.model}`: {response.text}"
            )

        message = response.json().get("message") or {}
        content = message.get("content") or ""
        if not content:
            raise RuntimeError("Ollama returned an empty response.")
        return content
