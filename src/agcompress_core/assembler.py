from __future__ import annotations

import re

from .token_estimator import estimate_tokens_for_messages, estimate_tokens_for_text
from .types import ContextPayload, MemoryState, Message


_DEF_FACT_HINTS = (
    "budget",
    "deadline",
    "date",
    "eta",
    "cost",
    "owner",
    "priority",
    "goal",
    "decision",
    "status",
)


def _effective_sequence(turn: Message, fallback_index: int) -> int:
    if turn.sequence_no > 0:
        return turn.sequence_no
    return fallback_index + 1


def _extract_structured_claims(content: str, max_claims: int = 4) -> list[str]:
    claims: list[str] = []

    for m in re.findall(r"\$[0-9][0-9,]*(?:\.[0-9]+)?", content):
        claims.append(f"money={m}")
    for m in re.findall(r"\b[0-9]+(?:\.[0-9]+)?%\b", content):
        claims.append(f"percent={m}")
    for m in re.findall(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b", content):
        claims.append(f"date={m}")

    for sentence in re.split(r"[\n.!?]+", content):
        s = " ".join(sentence.split())
        if not s:
            continue
        low = s.lower()
        if any(h in low for h in _DEF_FACT_HINTS):
            claims.append(s[:120])
        if len(claims) >= max_claims:
            break

    unique: list[str] = []
    seen: set[str] = set()
    for c in claims:
        if c not in seen:
            seen.add(c)
            unique.append(c)
        if len(unique) >= max_claims:
            break
    return unique


def _trim_words(words: list[str], n: int) -> str:
    if n <= 0 or not words:
        return ""
    return " ".join(words[: min(n, len(words))])


def _project_message_for_budget(message: Message, token_limit: int) -> Message:
    token_limit = max(token_limit, 1)
    if estimate_tokens_for_text(message.content) + 4 <= token_limit:
        return message

    words = message.content.split()
    if not words:
        projected = "[TRIMMED]"
        return Message(
            id=message.id,
            branch_id=message.branch_id,
            role=message.role,
            content=projected,
            sequence_no=message.sequence_no,
            timestamp=message.timestamp,
        )

    allowed_words = max(6, int(max(token_limit - 8, 1) / 1.33))
    head_n = max(2, allowed_words // 3)
    tail_n = max(2, allowed_words // 3)
    claims = _extract_structured_claims(message.content, max_claims=4)

    for _ in range(6):
        head_text = _trim_words(words, head_n)
        tail_words = words[-tail_n:] if tail_n < len(words) else words
        tail_text = " ".join(tail_words)
        claims_text = "; ".join(claims[:2]) if claims else ""

        projected = (
            "[TRIMMED]\n"
            f"HEAD: {head_text}\n"
            f"TAIL: {tail_text}"
        )
        if claims_text:
            projected += f"\nCLAIMS: {claims_text}"

        if estimate_tokens_for_text(projected) + 4 <= token_limit:
            return Message(
                id=message.id,
                branch_id=message.branch_id,
                role=message.role,
                content=projected,
                sequence_no=message.sequence_no,
                timestamp=message.timestamp,
            )

        if head_n > 2:
            head_n -= 1
        if tail_n > 2:
            tail_n -= 1

    fallback_words = max(1, int(max(token_limit - 6, 1) / 1.33))
    projected = f"[TRIMMED] {_trim_words(words, fallback_words)}"
    return Message(
        id=message.id,
        branch_id=message.branch_id,
        role=message.role,
        content=projected,
        sequence_no=message.sequence_no,
        timestamp=message.timestamp,
    )


def _build_sliding_raw_window(
    *,
    full_history: list[Message],
    memory: MemoryState,
    raw_window_token_limit: int,
) -> list[Message]:
    boundary = max(memory.meta.compressed_through_revision + 1, 1)

    candidates: list[tuple[int, Message]] = []
    for idx, turn in enumerate(full_history):
        seq = _effective_sequence(turn, idx)
        if seq >= boundary:
            candidates.append((seq, turn))

    if not candidates:
        return []

    hard_limit = max(raw_window_token_limit, 1)

    # Always keep newest K turns when possible (K = recent_window).
    min_message_tokens = 5
    max_force_keep = hard_limit // min_message_tokens
    force_keep_n = max(0, min(memory.recent_window, len(candidates), max_force_keep if max_force_keep > 0 else 0))

    selected: list[tuple[int, Message]] = []
    selected_ids: set[str] = set()
    used_tokens = 0

    mandatory = candidates[-force_keep_n:] if force_keep_n > 0 else []
    if mandatory:
        per_turn_budget = max(1, hard_limit // len(mandatory))
        for seq, turn in mandatory:
            projected = _project_message_for_budget(turn, per_turn_budget)
            est = estimate_tokens_for_text(projected.content) + 4
            if used_tokens + est > hard_limit:
                continue
            selected.append((seq, projected))
            selected_ids.add(turn.id)
            used_tokens += est

    # Fill remaining budget from newest to oldest.
    for seq, turn in reversed(candidates):
        if turn.id in selected_ids:
            continue
        remaining = hard_limit - used_tokens
        if remaining <= 0:
            break
        projected = _project_message_for_budget(turn, remaining)
        est = estimate_tokens_for_text(projected.content) + 4
        if used_tokens + est <= hard_limit:
            selected.append((seq, projected))
            selected_ids.add(turn.id)
            used_tokens += est

    selected.sort(key=lambda x: x[0])
    return [m for _, m in selected]


def _memory_appendix(memory: MemoryState, raw_window: list[Message]) -> str:
    active_slots = [s for s in memory.slots.values() if s.status == "active"]
    slot_lines = "\n".join(f"- {s.slot_key}: {s.value}" for s in active_slots)
    if not slot_lines:
        slot_lines = "\n".join(f"- Fact: {f.text}" for f in memory.facts if f.status == "active")

    raw_lines = "\n".join(
        f"- [{m.sequence_no}] {m.role}: {m.content[:140].replace(chr(10), ' ')}"
        for m in raw_window
    )

    latest_summary = memory.summaries[-1].text if memory.summaries else "(none)"
    boundary = max(memory.meta.compressed_through_revision + 1, 1)
    return (
        "## SLIDING RAW WINDOW (Highest Priority)\n"
        f"- Boundary revision: {boundary}\n"
        f"- Included turns: {len(raw_window)}\n"
        f"{raw_lines or '- (none)'}\n\n"
        "## ACTIVE SLOT TRUTH (Second Priority)\n"
        f"{slot_lines or '- Fact: (none)'}\n\n"
        "## COMPRESSED SUMMARY (Lowest Priority)\n"
        f"{latest_summary}\n\n"
        "Conflict rule: latest raw turns override active slots; raw/slots override compressed summary.\n"
    )


def assemble_context(
    full_history: list[Message],
    memory: MemoryState,
    current_query: str,
    model_context_window: int,
    *,
    raw_window_token_limit: int | None = None,
) -> ContextPayload:
    _ = current_query  # reserved for future query-aware trimming policy
    ratio_limit = int(max(model_context_window, 1) * 0.30)
    window_limit = max(raw_window_token_limit if raw_window_token_limit is not None else ratio_limit, 1)

    messages = _build_sliding_raw_window(
        full_history=full_history,
        memory=memory,
        raw_window_token_limit=window_limit,
    )
    selected_turn_ids = [t.id for t in messages]

    token_est = estimate_tokens_for_messages(messages)
    token_ratio = token_est / max(model_context_window, 1)

    return ContextPayload(
        branch_id=memory.branch_id,
        system_appendix=_memory_appendix(memory, messages),
        messages=messages,
        token_estimate=token_est,
        token_ratio=token_ratio,
        selected_turn_ids=selected_turn_ids,
    )
