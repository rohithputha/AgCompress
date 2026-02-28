from __future__ import annotations

import re
import uuid

from .json_repair import parse_json_with_repair
from .prompt import build_single_pass_prompt
from .scoring import score_turns
from .token_estimator import estimate_tokens_for_text
from .types import CompressionPatch, Message


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _ids_to_compress(old_turns: list[Message], relevance: dict[str, float], threshold: float) -> list[str]:
    _ = relevance
    _ = threshold
    # A successful compression run covers the full planned prefix.
    return [t.id for t in old_turns]


def _extract_structured_claims(content: str, max_claims: int = 3) -> list[str]:
    claims: list[str] = []
    for money in re.findall(r"\$[0-9][0-9,]*(?:\.[0-9]+)?", content):
        claims.append(f"money={money}")
    for date in re.findall(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b", content):
        claims.append(f"date={date}")
    for pct in re.findall(r"\b[0-9]+(?:\.[0-9]+)?%\b", content):
        claims.append(f"percent={pct}")
    return claims[:max_claims]


def _trim_words(words: list[str], n: int) -> str:
    if n <= 0 or not words:
        return ""
    return " ".join(words[: min(n, len(words))])


def _project_turn_content(content: str, token_limit: int) -> str:
    token_limit = max(token_limit, 1)
    if estimate_tokens_for_text(content) <= token_limit:
        return content

    words = content.split()
    if not words:
        return "[TRIMMED]"

    allowed_words = max(8, int(max(token_limit - 6, 1) / 1.33))
    head_n = max(3, allowed_words // 3)
    tail_n = max(3, allowed_words // 3)
    claims = _extract_structured_claims(content, max_claims=3)
    claims_text = "; ".join(claims)

    body = (
        "[TRIMMED]\n"
        f"HEAD: {_trim_words(words, head_n)}\n"
        f"TAIL: {' '.join(words[-tail_n:])}"
    )
    if claims_text:
        body += f"\nCLAIMS: {claims_text}"

    if estimate_tokens_for_text(body) <= token_limit:
        return body

    fallback_words = max(3, int(max(token_limit - 4, 1) / 1.33))
    return f"[TRIMMED] {_trim_words(words, fallback_words)}"


def _project_old_turns_for_prompt(
    *,
    current_query: str,
    old_turns: list[Message],
    existing_slots: dict[str, str] | None,
    compression_prompt_token_budget: int | None,
) -> list[Message]:
    if compression_prompt_token_budget is None or compression_prompt_token_budget <= 0:
        return list(old_turns)
    if not old_turns:
        return []

    prompt = build_single_pass_prompt(current_query, old_turns, existing_slots)
    if estimate_tokens_for_text(prompt) <= compression_prompt_token_budget:
        return list(old_turns)

    per_turn_limit = max(24, int((compression_prompt_token_budget * 0.65) / max(len(old_turns), 1)))
    projected: list[Message] = []
    for turn in old_turns:
        projected.append(
            Message(
                id=turn.id,
                branch_id=turn.branch_id,
                role=turn.role,
                content=_project_turn_content(turn.content, per_turn_limit),
                sequence_no=turn.sequence_no,
                timestamp=turn.timestamp,
            )
        )

    # Progressive tightening until prompt fits budget or we hit a stable floor.
    for _ in range(4):
        prompt = build_single_pass_prompt(current_query, projected, existing_slots)
        if estimate_tokens_for_text(prompt) <= compression_prompt_token_budget:
            return projected
        per_turn_limit = max(16, int(per_turn_limit * 0.8))
        projected = [
            Message(
                id=t.id,
                branch_id=t.branch_id,
                role=t.role,
                content=_project_turn_content(t.content, per_turn_limit),
                sequence_no=t.sequence_no,
                timestamp=t.timestamp,
            )
            for t in projected
        ]
    return projected


def _normalize_relevance(
    *,
    relevance_raw,
    old_turns: list[Message],
    current_query: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    id_to_idx = {t.id: i for i, t in enumerate(old_turns)}
    if isinstance(relevance_raw, dict):
        for raw_key, raw_val in relevance_raw.items():
            try:
                score = clamp01(float(raw_val))
            except Exception:
                continue

            idx = None
            key = str(raw_key).strip()
            if key in id_to_idx:
                idx = id_to_idx[key]
            else:
                try:
                    idx = int(key)
                except ValueError:
                    m = re.search(r"\d+", key)
                    if m is not None:
                        idx = int(m.group(0))
            if idx is None:
                continue
            if 0 <= idx < len(old_turns):
                out[str(idx)] = score

    if out:
        return out

    # Deterministic fallback so malformed relevance never blocks merges.
    scored = score_turns(current_query, old_turns)
    return {str(i): clamp01(s.final_score) for i, s in enumerate(scored)}


def _fallback_summary(*, current_query: str, old_turns: list[Message]) -> str:
    if not old_turns:
        return f"Compressed summary unavailable for query: {current_query}."
    tail = old_turns[-2:] if len(old_turns) >= 2 else old_turns
    parts = []
    for t in tail:
        snippet = " ".join(t.content.split())[:120]
        parts.append(f"{t.role}: {snippet}")
    return " | ".join(parts)


def _fallback_fact_candidates(old_turns: list[Message]) -> list[dict[str, str]]:
    joined = "\n".join(t.content for t in old_turns)
    out: list[dict[str, str]] = []

    budget_matches = re.findall(r"\bbudget\b[^$\n]{0,30}(\$[0-9][0-9,]*(?:\.[0-9]+)?)", joined, flags=re.IGNORECASE)
    if budget_matches:
        out.append(
            {
                "op": "update",
                "type": "constraint",
                "entity": "main",
                "attribute": "budget",
                "value": budget_matches[-1],
                "qualifiers": "",
            }
        )

    deadline_matches = re.findall(
        r"\bdeadline\b[^0-9\n]{0,20}((?:19|20)\d{2}-\d{2}-\d{2})",
        joined,
        flags=re.IGNORECASE,
    )
    if deadline_matches:
        out.append(
            {
                "op": "update",
                "type": "constraint",
                "entity": "main",
                "attribute": "deadline",
                "value": deadline_matches[-1],
                "qualifiers": "",
            }
        )
    return out


def run_single_pass_compression(
    *,
    branch_id: str,
    current_query: str,
    old_turns: list[Message],
    mode: str,
    relevance_threshold: float,
    generate_fn,
    existing_slots: dict[str, str] | None = None,
    compression_prompt_token_budget: int | None = None,
) -> CompressionPatch:
    prompt_turns = _project_old_turns_for_prompt(
        current_query=current_query,
        old_turns=old_turns,
        existing_slots=existing_slots,
        compression_prompt_token_budget=compression_prompt_token_budget,
    )
    prompt = build_single_pass_prompt(current_query, prompt_turns, existing_slots)
    raw = generate_fn(prompt)
    try:
        data = parse_json_with_repair(raw)
    except Exception:
        data = {}

    relevance_raw = data.get("relevance", {})
    relevance = _normalize_relevance(
        relevance_raw=relevance_raw,
        old_turns=old_turns,
        current_query=current_query,
    )

    facts = [str(x).strip() for x in data.get("facts", []) if str(x).strip()]
    candidates_raw = data.get("fact_candidates", [])
    fact_candidates = []
    for c in candidates_raw:
        if not isinstance(c, dict):
            continue
        normalized = {
            "op": str(c.get("op", "update")).strip().lower(),
            "type": str(c.get("type", "fact")).strip().lower(),
            "entity": str(c.get("entity", "main")).strip().lower(),
            "attribute": str(c.get("attribute", "value")).strip().lower(),
            "value": str(c.get("value", "")).strip(),
            "qualifiers": str(c.get("qualifiers", "")).strip().lower(),
        }
        if normalized["value"]:
            fact_candidates.append(normalized)

    if not fact_candidates:
        fact_candidates = _fallback_fact_candidates(old_turns)

    summary = str(data.get("summary", "")).strip()
    if not summary:
        summary = _fallback_summary(current_query=current_query, old_turns=old_turns)

    compressed_turn_ids = _ids_to_compress(old_turns, relevance, relevance_threshold)
    return CompressionPatch(
        branch_id=branch_id,
        facts=facts,
        fact_candidates=fact_candidates,
        summary=summary,
        relevance=relevance,
        compressed_turn_ids=compressed_turn_ids,
        mode="aggressive" if mode == "aggressive" else "light",
    )
