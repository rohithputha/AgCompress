from __future__ import annotations

import math
import re
import uuid
from dataclasses import replace
from typing import Callable, Dict, List, Literal, Optional

from .types import (
    AliasMethod,
    AttributeAliasDecision,
    AttributeAliasEvent,
    EvidenceRecord,
    FactSlot,
    MemoryFact,
    MemoryState,
    StateChangeEvent,
    utc_now_iso,
)

def _normalize_attribute(raw: str) -> str:
    x = re.sub(r"\s+", "_", raw.strip().lower())
    x = re.sub(r"[^a-z0-9_]", "", x)
    return x


def _attribute_tokens(attr: str) -> set[str]:
    return {tok for tok in attr.split("_") if tok}


def _candidate_attributes(memory: Optional[MemoryState]) -> set[str]:
    candidates: set[str] = set()
    if memory is None:
        return candidates

    for decision in memory.attribute_aliases.values():
        if decision.canonical_attribute:
            candidates.add(decision.canonical_attribute)

    for skey in memory.slots.keys():
        # Slot format: type:entity:attribute:qualifiers
        parts = skey.split(":")
        if len(parts) >= 3 and parts[2]:
            candidates.add(parts[2])
    return candidates


def _default_embed_attribute(text: str, dims: int = 64) -> list[float]:
    normalized = _normalize_attribute(text)
    vec = [0.0] * dims
    if not normalized:
        vec[0] = 1.0
        return vec

    for i, ch in enumerate(normalized):
        vec[(ord(ch) + 31 * i) % dims] += 1.0
    for i in range(len(normalized) - 1):
        vec[(ord(normalized[i]) * 33 + ord(normalized[i + 1])) % dims] += 1.5
    return vec


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _embed_with_cache(
    text: str,
    *,
    memory: Optional[MemoryState],
    embed_fn: Callable[[str], list[float]],
) -> list[float]:
    if memory is not None and text in memory.attribute_embedding_cache:
        return memory.attribute_embedding_cache[text]
    vector = [float(x) for x in embed_fn(text)]
    if memory is not None:
        memory.attribute_embedding_cache[text] = vector
    return vector


def _record_alias_decision(
    memory: Optional[MemoryState],
    *,
    raw_attribute: str,
    canonical_attribute: str,
    method: AliasMethod,
    confidence: float,
    needs_resolution: bool,
) -> None:
    if memory is None:
        return

    existing = memory.attribute_aliases.get(raw_attribute)
    changed = (
        existing is None
        or existing.canonical_attribute != canonical_attribute
        or existing.method != method
        or existing.needs_resolution != needs_resolution
    )

    decision = AttributeAliasDecision(
        raw_attribute=raw_attribute,
        canonical_attribute=canonical_attribute,
        method=method,
        confidence=max(0.0, min(1.0, float(confidence))),
        needs_resolution=needs_resolution,
    )
    memory.attribute_aliases[raw_attribute] = decision

    if changed:
        memory.attribute_alias_events.append(
            AttributeAliasEvent(
                id=str(uuid.uuid4()),
                branch_id=memory.branch_id,
                raw_attribute=raw_attribute,
                canonical_attribute=canonical_attribute,
                method=decision.method,
                confidence=decision.confidence,
                needs_resolution=needs_resolution,
            )
        )


def canonicalize_attribute(
    raw: str,
    *,
    memory: Optional[MemoryState] = None,
    embed_fn: Optional[Callable[[str], list[float]]] = None,
    similarity_threshold: float = 0.85,
    similarity_margin: float = 0.05,
) -> str:
    norm = _normalize_attribute(raw)
    if not norm:
        norm = "value"

    if memory is not None:
        cached = memory.attribute_aliases.get(norm)
        if cached is not None:
            return cached.canonical_attribute

    candidates = _candidate_attributes(memory)
    if norm in candidates:
        _record_alias_decision(
            memory,
            raw_attribute=norm,
            canonical_attribute=norm,
            method="exact",
            confidence=1.0,
            needs_resolution=False,
        )
        return norm

    if not candidates:
        _record_alias_decision(
            memory,
            raw_attribute=norm,
            canonical_attribute=norm,
            method="new",
            confidence=0.0,
            needs_resolution=True,
        )
        return norm

    # Lexical containment first: "budget" should map to "initial_budget" if that
    # canonical key already exists in branch memory.
    norm_tokens = _attribute_tokens(norm)
    lexical_best: tuple[str, float] | None = None
    if norm_tokens:
        for c in sorted(candidates):
            c_tokens = _attribute_tokens(c)
            if not c_tokens:
                continue
            if not (norm_tokens.issubset(c_tokens) or c_tokens.issubset(norm_tokens)):
                continue
            overlap = len(norm_tokens.intersection(c_tokens))
            union = len(norm_tokens.union(c_tokens))
            if overlap == 0 or union == 0:
                continue
            score = overlap / union
            if lexical_best is None or score > lexical_best[1]:
                lexical_best = (c, score)
        if lexical_best is not None and lexical_best[1] >= 0.50:
            lexical_attr = lexical_best[0]
            confidence = min(0.99, 0.80 + (0.19 * lexical_best[1]))
            _record_alias_decision(
                memory,
                raw_attribute=norm,
                canonical_attribute=lexical_attr,
                method="dynamic",
                confidence=confidence,
                needs_resolution=False,
            )
            return lexical_attr

    embed = embed_fn or _default_embed_attribute
    try:
        source_vec = _embed_with_cache(norm, memory=memory, embed_fn=embed)
        scored: list[tuple[str, float]] = []
        for c in sorted(candidates):
            cvec = _embed_with_cache(c, memory=memory, embed_fn=embed)
            scored.append((c, _cosine_similarity(source_vec, cvec)))
        scored.sort(key=lambda x: x[1], reverse=True)
    except Exception:
        _record_alias_decision(
            memory,
            raw_attribute=norm,
            canonical_attribute=norm,
            method="new",
            confidence=0.0,
            needs_resolution=True,
        )
        return norm

    best_attr, best_score = scored[0]
    second_score = scored[1][1] if len(scored) > 1 else -1.0
    high_confidence = best_score >= similarity_threshold and (best_score - second_score) >= similarity_margin
    if high_confidence:
        _record_alias_decision(
            memory,
            raw_attribute=norm,
            canonical_attribute=best_attr,
            method="dynamic",
            confidence=best_score,
            needs_resolution=False,
        )
        return best_attr

    _record_alias_decision(
        memory,
        raw_attribute=norm,
        canonical_attribute=norm,
        method="new",
        confidence=max(0.0, best_score),
        needs_resolution=True,
    )
    return norm


def slot_key(*, item_type: str, entity: str, attribute: str, qualifiers: str = "") -> str:
    item = item_type.strip().lower()
    ent = entity.strip().lower() or "main"
    attr = _normalize_attribute(attribute) or "value"
    q = qualifiers.strip().lower()
    return f"{item}:{ent}:{attr}:{q}"


def _split_slot_key(skey: str) -> tuple[str, str, str, str]:
    parts = skey.split(":", 3)
    if len(parts) < 4:
        parts = parts + [""] * (4 - len(parts))
    return parts[0], parts[1], parts[2], parts[3]


def _match_existing_slot_key(
    memory: MemoryState,
    *,
    entity: str,
    attribute: str,
    qualifiers: str,
) -> str | None:
    best_key: str | None = None
    best_version = -1
    for key, slot in memory.slots.items():
        _item_type, ent, attr, qual = _split_slot_key(key)
        if ent != entity or attr != attribute or qual != qualifiers:
            continue
        if slot.status != "active":
            continue
        if slot.version > best_version:
            best_version = slot.version
            best_key = key
    return best_key


def apply_fact_candidate(
    memory: MemoryState,
    candidate: Dict[str, str],
    source_turn_ids: List[str],
    *,
    embed_fn: Optional[Callable[[str], list[float]]] = None,
    similarity_threshold: float = 0.85,
    similarity_margin: float = 0.05,
) -> None:
    op = candidate.get("op", "update").strip().lower()
    entity = (candidate.get("entity", "main") or "main").strip().lower() or "main"
    qualifiers = (candidate.get("qualifiers", "") or "").strip().lower()
    item_type = (candidate.get("type", "fact") or "fact").strip().lower() or "fact"
    canonical_attribute = canonicalize_attribute(
        candidate.get("attribute", "value"),
        memory=memory,
        embed_fn=embed_fn,
        similarity_threshold=similarity_threshold,
        similarity_margin=similarity_margin,
    )
    existing_key = _match_existing_slot_key(
        memory,
        entity=entity,
        attribute=canonical_attribute,
        qualifiers=qualifiers,
    )
    skey = existing_key or slot_key(
        item_type=item_type,
        entity=entity,
        attribute=canonical_attribute,
        qualifiers=qualifiers,
    )
    value = candidate.get("value", "").strip()
    now = utc_now_iso()

    ev = EvidenceRecord(
        id=str(uuid.uuid4()),
        branch_id=memory.branch_id,
        slot_key=skey,
        claim_text=value,
        source_turn_ids=source_turn_ids,
    )
    memory.evidence_log.append(ev)

    prev = memory.slots.get(skey)
    if op == "retract":
        if prev is not None:
            if prev.source_fact_id:
                for old in memory.facts:
                    if old.id == prev.source_fact_id and old.status == "active":
                        old.status = "retracted"
                        old.updated_at = now
                        break
            memory.slots[skey] = replace(prev, status="retracted", version=prev.version + 1, updated_at=now)
            memory.change_log.append(
                StateChangeEvent(
                    id=str(uuid.uuid4()),
                    branch_id=memory.branch_id,
                    slot_key=skey,
                    op="retract",
                    previous_value=prev.value,
                    new_value=None,
                    source_evidence_id=ev.id,
                )
            )
        return

    # create/update path: one active value per slot_key
    previous_fact_id = None
    if prev is not None and prev.status == "active":
        previous_fact_id = prev.source_fact_id
        memory.change_log.append(
            StateChangeEvent(
                id=str(uuid.uuid4()),
                branch_id=memory.branch_id,
                slot_key=skey,
                op="supersede",
                previous_value=prev.value,
                new_value=value,
                source_evidence_id=ev.id,
            )
        )
        change_op: Literal["create", "update"] = "update"
        version = prev.version + 1
    else:
        change_op = "create"
        version = 1

    fact = MemoryFact(
        id=str(uuid.uuid4()),
        branch_id=memory.branch_id,
        fact_key=skey,
        text=value,
        source_turn_ids=source_turn_ids,
        status="active",
        created_at=now,
        updated_at=now,
    )
    memory.facts.append(fact)
    if previous_fact_id:
        for old in memory.facts:
            if old.id == previous_fact_id and old.status == "active":
                old.status = "superseded"
                old.superseded_by = fact.id
                old.updated_at = now
                break

    memory.slots[skey] = FactSlot(
        slot_key=skey,
        branch_id=memory.branch_id,
        value=value,
        value_type=prev.value_type if prev is not None else item_type,
        status="active",
        version=version,
        source_fact_id=fact.id,
        updated_at=now,
    )
    memory.change_log.append(
        StateChangeEvent(
            id=str(uuid.uuid4()),
            branch_id=memory.branch_id,
            slot_key=skey,
            op=change_op,
            previous_value=prev.value if prev else None,
            new_value=value,
            source_evidence_id=ev.id,
        )
    )
