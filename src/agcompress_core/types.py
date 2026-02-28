from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

Role = Literal["user", "assistant"]
CompressionMode = Literal["none", "light", "aggressive"]
FactStatus = Literal["active", "superseded", "retracted"]
AliasMethod = Literal["exact", "dynamic", "new"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class Message:
    id: str
    branch_id: str
    role: Role
    content: str
    sequence_no: int = 0
    timestamp: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class MemoryFact:
    id: str
    branch_id: str
    fact_key: str
    text: str
    source_turn_ids: List[str]
    status: FactStatus = "active"
    superseded_by: Optional[str] = None
    confidence: Optional[float] = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class FactSlot:
    slot_key: str
    branch_id: str
    value: str
    value_type: str
    status: FactStatus = "active"
    version: int = 1
    source_fact_id: Optional[str] = None
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class EvidenceRecord:
    id: str
    branch_id: str
    slot_key: str
    claim_text: str
    source_turn_ids: List[str]
    confidence: Optional[float] = None
    extracted_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class StateChangeEvent:
    id: str
    branch_id: str
    slot_key: str
    op: Literal["create", "update", "retract", "supersede"]
    previous_value: Optional[str] = None
    new_value: Optional[str] = None
    source_evidence_id: Optional[str] = None
    created_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class AttributeAliasDecision:
    raw_attribute: str
    canonical_attribute: str
    method: AliasMethod
    confidence: float
    needs_resolution: bool = False
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class AttributeAliasEvent:
    id: str
    branch_id: str
    raw_attribute: str
    canonical_attribute: str
    method: AliasMethod
    confidence: float
    needs_resolution: bool = False
    created_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class MemorySummary:
    id: str
    branch_id: str
    text: str
    source_turn_range: Dict[str, int]
    created_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class TurnScore:
    branch_id: str
    turn_id: str
    recency_score: float
    overlap_score: float
    final_score: float
    query_hash: str
    computed_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class CompressionMeta:
    revision: int = 0
    conversation_revision: int = 0
    compressed_through_revision: int = 0
    dirty: bool = False
    failures: int = 0
    in_flight: bool = False
    last_run_id: Optional[str] = None
    last_mode: Optional[Literal["light", "aggressive"]] = None
    last_run_at: Optional[str] = None
    last_duration_ms: Optional[int] = None


@dataclass(slots=True)
class MemoryState:
    branch_id: str
    facts: List[MemoryFact] = field(default_factory=list)
    slots: Dict[str, FactSlot] = field(default_factory=dict)
    evidence_log: List[EvidenceRecord] = field(default_factory=list)
    change_log: List[StateChangeEvent] = field(default_factory=list)
    summaries: List[MemorySummary] = field(default_factory=list)
    turn_scores: List[TurnScore] = field(default_factory=list)
    attribute_aliases: Dict[str, AttributeAliasDecision] = field(default_factory=dict)
    attribute_alias_events: List[AttributeAliasEvent] = field(default_factory=list)
    attribute_embedding_cache: Dict[str, List[float]] = field(default_factory=dict)
    recent_window: int = 6
    relevance_threshold: float = 0.45
    compressed_turn_ids: List[str] = field(default_factory=list)
    meta: CompressionMeta = field(default_factory=CompressionMeta)


@dataclass(slots=True)
class CompressionPatch:
    branch_id: str
    facts: List[str]
    summary: str
    relevance: Dict[str, float]
    compressed_turn_ids: List[str]
    mode: Literal["light", "aggressive"]
    fact_candidates: List[Dict[str, str]] = field(default_factory=list)


@dataclass(slots=True)
class ContextPayload:
    branch_id: str
    system_appendix: str
    messages: List[Message]
    token_estimate: int
    token_ratio: float
    selected_turn_ids: List[str]


@dataclass(slots=True)
class CompressionRunPlan:
    run_id: str
    branch_id: str
    base_memory_revision: int
    base_conversation_revision: int
    target_through_revision: int
    mode: Literal["light", "aggressive"]
    relevance_threshold: float
    current_query: str
    old_turns: List[Message]
    existing_slots: Dict[str, str] = field(default_factory=dict)
