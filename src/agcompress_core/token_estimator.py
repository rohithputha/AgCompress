from __future__ import annotations

from .types import Message


def estimate_tokens_for_text(text: str) -> int:
    # Rough heuristic: 1 token ~= 0.75 words.
    # words / 0.75 -> ~1.33 * words
    words = len(text.split())
    return max(1, int(words * 1.33))


def estimate_tokens_for_messages(messages: list[Message]) -> int:
    total = 0
    for m in messages:
        total += estimate_tokens_for_text(m.content) + 4
    return total
