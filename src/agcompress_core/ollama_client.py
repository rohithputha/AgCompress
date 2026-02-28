from __future__ import annotations

import json
from urllib import request

from .config import MemoryConfig


class OllamaClient:
    def __init__(self, config: MemoryConfig) -> None:
        self._cfg = config

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self._cfg.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": self._cfg.ollama_num_ctx,
                "num_predict": self._cfg.ollama_num_predict,
                "temperature": self._cfg.ollama_temperature,
            },
        }
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self._cfg.ollama_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=self._cfg.ollama_timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        return data.get("response", "")

    def embed_attribute(self, text: str) -> list[float]:
        payload = {
            "model": self._cfg.ollama_embedding_model,
            "prompt": text,
        }
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self._cfg.ollama_embedding_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=self._cfg.ollama_embedding_timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        embedding = data.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise ValueError("Embedding response missing non-empty 'embedding' vector")
        return [float(x) for x in embedding]
