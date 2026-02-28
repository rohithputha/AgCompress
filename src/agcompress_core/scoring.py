from __future__ import annotations

import hashlib
import re

from .types import Message, TurnScore

STOPWORDS = {
    "the", "a", "an", "and", "or", "is", "are", "to", "of", "in", "on", "for",
    "with", "this", "that", "it", "as", "be", "by", "at", "from", "was", "were",
}


def tokenize(text: str) -> set[str]:
    raw = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    return {t for t in raw if t not in STOPWORDS and len(t) > 1}


def _query_hash(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]


def score_turns(query: str, turns: list[Message]) -> list[TurnScore]:
    q = tokenize(query)
    qn = max(len(q), 1)
    out: list[TurnScore] = []
    qh = _query_hash(query)

    for idx, turn in enumerate(turns):
        age_in_turns = len(turns) - idx
        recency_score = 1.0 / (1.0 + age_in_turns * 0.1)
        overlap = len(tokenize(turn.content) & q) / qn
        final = 0.6 * recency_score + 0.4 * overlap
        out.append(
            TurnScore(
                branch_id=turn.branch_id,
                turn_id=turn.id,
                recency_score=recency_score,
                overlap_score=overlap,
                final_score=final,
                query_hash=qh,
            )
        )
    return out
