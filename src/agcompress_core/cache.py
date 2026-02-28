from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Dict, Optional

from .types import CompressionPatch, Message


def build_compression_cache_key(
    *,
    old_turns: list[Message],
    mode: str,
    model: str,
    prompt_version: str,
    relevance_threshold: float,
    existing_slots: dict[str, str] | None = None,
) -> str:
    payload = {
        "mode": mode,
        "model": model,
        "prompt_version": prompt_version,
        "relevance_threshold": relevance_threshold,
        "existing_slots": existing_slots or {},
        "turns": [
            {"id": t.id, "role": t.role, "content": t.content, "sequence_no": t.sequence_no}
            for t in old_turns
        ],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class InMemoryCompressionCache:
    def __init__(self) -> None:
        self._store: Dict[str, dict] = {}

    def get(self, key: str) -> Optional[dict]:
        return self._store.get(key)

    def put(self, key: str, patch: CompressionPatch) -> None:
        self._store[key] = asdict(patch)
