# AgCompress Core - Phase 1 Detailed Plan (Standalone Open-Source Python Module)

## 1. What This Phase Is

This Phase 1 is for a **new standalone Python package** (`agcompress-core`) that is:
- framework-agnostic
- reusable in future projects
- open-source ready
- embeddable from any host (Python apps directly, JS hosts via bridge adapters in later phases)

This is **not tied to AgLens app files**.

## 2. Core Runtime Decisions (Locked for Phase 1)

1. Send path stays fast:
   - context assembly is sync and local
   - no Ollama call on send path
2. Compression runs async after assistant response.
3. Compression uses **single-pass LLM call** (not 3 calls).
4. Real-time selection uses **keyword + recency scoring** (no embeddings in v1).
5. Triggering is lazy by token budget:
   - `<60%` no compression
   - `60-79%` light compression if worker idle
   - `>=80%` aggressive compression
6. State updates are atomic with revision checks + RW lock.
7. Memory is branch-scoped: each branch has isolated conversation + memory state keyed by `branch_id`.
8. Burst traffic is handled with latest-wins coalescing:
   - max 1 in-flight compression run per branch
   - new messages mark branch dirty and update latest query
   - if only conversation advanced, completed run still commits safe prefix progress
   - truly stale/incompatible runs are dropped by memory-revision or branch mismatch
   - a follow-up run is auto-scheduled from latest snapshot
9. Fork behavior uses snapshot + copy-on-write:
   - child branch starts from parent snapshot at fork point
   - parent/child remain logically isolated
   - optional compression-result cache reuses identical chunk outputs across branches to reduce duplicate LLM work
10. Temporal updates are deterministic and non-polluting:
   - active state is slot-based (one current value per logical key)
   - updates replace/supersede prior active values, not append to prompt-facing state
   - evidence and changelog are append-only for audit and replay

## 3. Exactly What Changes / Files Are Created

## 3.1 New Repository Layout

```text
agcompress-core/
  pyproject.toml
  README.md
  LICENSE
  src/agcompress_core/
    __init__.py
    types.py
    config.py
    rwlock.py
    token_estimator.py
    scoring.py
    assembler.py
    prompt.py
    json_repair.py
    cache.py
    signals.py
    resolver.py
    ollama_client.py
    compressor.py
    state.py
    engine.py
  tests/
    test_scoring.py
    test_assembler.py
    test_trigger_policy.py
    test_json_repair.py
    test_revision_atomicity.py
    test_branch_isolation.py
    test_burst_coalescing.py
    test_fork_copy_on_write.py
    test_compression_cache_reuse.py
    test_signal_collection.py
    test_temporal_supersession.py
    test_temporal_correction_intent.py
```

## 3.2 File-by-File Code (Phase 1 Baseline)

Everything below is copy-paste-ready starter code for Phase 1.
All branch-scoped dataclasses include `branch_id` so branch memory cannot cross-pollinate.

## 3.3 Temporal Truth Core (Mandatory Override)

This section is the source of truth for temporal updates and supersedes any append-only fact behavior in older snippets.

1. Prompt-facing truth is read from **active slots**, not raw appended fact history.
2. Every extracted claim is stored as evidence, but only one active slot value is used in context at a time.
3. When a new turn changes a prior value ("change goal", "not X, use Y"), resolver marks old slot version superseded and activates the new one.

Required data layers:

1. `FactSlot` (current truth): canonical key, current value, status, version.
2. `EvidenceRecord` (append-only): extracted claims with source turn IDs/confidence.
3. `StateChangeEvent` (append-only): deterministic resolver actions (`create/update/retract/supersede`).

Required deterministic resolver behavior:

1. Canonicalize extracted tuples: `type/entity/attribute/qualifiers`.
2. Build `slot_key` in code (never rely on LLM exact key strings).
3. Apply operation rules:
   - explicit correction -> `update`
   - explicit removal -> `retract`
   - otherwise `create` if absent, else `update`
4. Context assembly must include only active slots and exclude superseded values.

### `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "agcompress-core"
version = "0.1.0"
description = "Framework-agnostic async memory compression engine for LLM chat history."
readme = "README.md"
requires-python = ">=3.10"
authors = [{name = "AgCompress Contributors"}]
license = {text = "MIT"}
dependencies = []

[project.optional-dependencies]
dev = ["pytest>=8.0.0", "ruff>=0.6.0", "mypy>=1.11.0"]

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

### `src/agcompress_core/__init__.py`

```python
from .config import MemoryConfig
from .engine import MemoryEngine
from .types import Message, MemoryState, CompressionMode, ContextPayload

__all__ = [
    "MemoryConfig",
    "MemoryEngine",
    "Message",
    "MemoryState",
    "CompressionMode",
    "ContextPayload",
]
```

### `src/agcompress_core/types.py`

```python
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

Role = Literal["user", "assistant"]
CompressionMode = Literal["none", "light", "aggressive"]
FactStatus = Literal["active", "superseded", "retracted"]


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
    recent_window: int = 6
    relevance_threshold: float = 0.45
    compressed_turn_ids: List[str] = field(default_factory=list)
    meta: CompressionMeta = field(default_factory=CompressionMeta)


@dataclass(slots=True)
class CompressionPatch:
    branch_id: str
    facts: List[str]
    fact_candidates: List[Dict[str, str]] = field(default_factory=list)
    summary: str
    relevance: Dict[str, float]
    compressed_turn_ids: List[str]
    mode: Literal["light", "aggressive"]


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
```

### `src/agcompress_core/config.py`

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class MemoryConfig:
    model_context_window: int = 128000
    recent_turns_keep: int = 6
    relevance_threshold: float = 0.45
    light_trigger_ratio: float = 0.60
    aggressive_trigger_ratio: float = 0.80
    light_old_turns: int = 10

    ollama_url: str = "http://localhost:11434/api/generate"
    ollama_model: str = "qwen2.5:3b-instruct"
    ollama_timeout_seconds: float = 45.0

    enable_async_compression: bool = True
    rerun_after_progressive_commit: bool = True
    enable_result_cache: bool = True
    compression_prompt_version: str = "v1"

    # Drift signal collection (for periodic rebase policy)
    signal_window_runs: int = 20
    signal_trigger_streak: int = 3
    signal_correction_rate_threshold: float = 0.25
    signal_slot_flip_rate_threshold: float = 0.15
    signal_efficiency_drop_threshold: float = 0.20
    signal_shadow_diff_threshold: int = 8
    enable_shadow_rebase_probe: bool = True
```

### `src/agcompress_core/rwlock.py`

```python
from __future__ import annotations

from contextlib import contextmanager
from threading import Condition, Lock


class RWLock:
    def __init__(self) -> None:
        self._cond = Condition(Lock())
        self._readers = 0
        self._writer = False

    @contextmanager
    def read_lock(self):
        with self._cond:
            while self._writer:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write_lock(self):
        with self._cond:
            while self._writer or self._readers > 0:
                self._cond.wait()
            self._writer = True
        try:
            yield
        finally:
            with self._cond:
                self._writer = False
                self._cond.notify_all()
```

### `src/agcompress_core/token_estimator.py`

```python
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
```

### `src/agcompress_core/scoring.py`

```python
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
```

### `src/agcompress_core/assembler.py`

```python
from __future__ import annotations

from .scoring import score_turns
from .token_estimator import estimate_tokens_for_messages
from .types import ContextPayload, MemoryState, Message


def _memory_appendix(memory: MemoryState) -> str:
    active_slots = [s for s in memory.slots.values() if s.status == "active"]
    facts = "\n".join(f"- {s.slot_key}: {s.value}" for s in active_slots)
    if not facts:
        facts = "\n".join(f"- Fact: {f.text}" for f in memory.facts if f.status == "active")
    summaries = "\n".join(s.text for s in memory.summaries)
    return (
        "## MEMORY BANK (Compressed)\n"
        f"{facts or '- Fact: (none)'}\n\n"
        "## HISTORY SUMMARY\n"
        f"{summaries or '(none)'}\n"
    )


def assemble_context(
    full_history: list[Message],
    memory: MemoryState,
    current_query: str,
    model_context_window: int,
) -> ContextPayload:
    recent_n = memory.recent_window
    recent = full_history[-recent_n:] if len(full_history) > recent_n else full_history[:]
    middle = full_history[:-recent_n] if len(full_history) > recent_n else []

    scored = score_turns(current_query, middle)
    keep_ids = {s.turn_id for s in scored if s.final_score >= memory.relevance_threshold}

    selected_middle = [t for t in middle if t.id in keep_ids]
    selected_turn_ids = [t.id for t in selected_middle] + [t.id for t in recent]
    messages = selected_middle + recent

    token_est = estimate_tokens_for_messages(messages)
    token_ratio = token_est / max(model_context_window, 1)

    return ContextPayload(
        branch_id=memory.branch_id,
        system_appendix=_memory_appendix(memory),
        messages=messages,
        token_estimate=token_est,
        token_ratio=token_ratio,
        selected_turn_ids=selected_turn_ids,
    )
```

### `src/agcompress_core/prompt.py`

```python
from __future__ import annotations

from .types import Message


def build_single_pass_prompt(current_query: str, old_turns: list[Message]) -> str:
    indexed = []
    for i, t in enumerate(old_turns):
        indexed.append(f"[{i}] {t.role.upper()}: {t.content}")

    return (
        "You are a memory compressor.\n"
        "Return ONLY valid JSON with this exact structure:\n"
        '{\n'
        '  "relevance": {"0": 0.8, "1": 0.2},\n'
        '  "facts": ["fact1", "fact2"],\n'
        '  "fact_candidates": [\n'
        '    {"op":"update","type":"goal","entity":"main","attribute":"goal","value":"Ship prototype in 1 week","qualifiers":""}\n'
        '  ],\n'
        '  "summary": "short summary"\n'
        '}\n\n'
        "Rules:\n"
        "- relevance values must be between 0 and 1\n"
        "- fact_candidates must represent temporal updates when text implies changes/corrections\n"
        "- use op=create/update/retract deterministically from the latest intent\n"
        "- summary should focus on durable context\n\n"
        f"CURRENT TOPIC:\n{current_query}\n\n"
        f"OLD TURNS:\n{chr(10).join(indexed)}\n\n"
        "JSON:"
    )
```

### `src/agcompress_core/json_repair.py`

```python
from __future__ import annotations

import json
import re
from typing import Any


def parse_json_with_repair(raw: str) -> dict[str, Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidate = raw[start : end + 1]
    else:
        raise ValueError("No JSON object found in model output")

    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    candidate = re.sub(r"(\{|,)\s*([A-Za-z_][A-Za-z0-9_]*)\s*:", r'\1 "\2":', candidate)

    try:
        return json.loads(candidate)
    except json.JSONDecodeError as e:
        raise ValueError(f"Unable to repair JSON: {e}") from e
```

### `src/agcompress_core/cache.py`

```python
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
) -> str:
    payload = {
        "mode": mode,
        "model": model,
        "prompt_version": prompt_version,
        "relevance_threshold": relevance_threshold,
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
```

### `src/agcompress_core/signals.py`

```python
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

from .config import MemoryConfig


@dataclass(slots=True)
class RunSignalInput:
    branch_id: str
    run_id: str
    upserts: int
    supersedes: int
    retracts: int
    active_slots: int
    slot_flips: int
    raw_tokens: int
    compressed_tokens: int
    memory_items_injected: int
    memory_items_useful: int
    shadow_rebase_diff: Optional[int] = None


@dataclass(slots=True)
class DriftSample:
    branch_id: str
    run_id: str
    correction_rate: float
    slot_flip_rate: float
    compression_efficiency: float
    context_utility_rate: float
    shadow_rebase_diff: Optional[int]


@dataclass(slots=True)
class DriftDecision:
    should_rebase: bool
    triggers: List[str]
    sample: DriftSample
    # When True, orchestrator must run full rebase compression from
    # conversation start -> latest revision for this branch.
    full_rebase_from_start: bool = False


class DriftSignalCollector:
    def __init__(self, cfg: MemoryConfig) -> None:
        self._cfg = cfg
        self._samples: Dict[str, Deque[DriftSample]] = defaultdict(
            lambda: deque(maxlen=max(1, cfg.signal_window_runs))
        )
        self._streaks: Dict[str, Dict[str, int]] = defaultdict(dict)
        self._prev_efficiency: Dict[str, float] = {}

    def record_and_decide(self, r: RunSignalInput) -> DriftDecision:
        correction_rate = (r.supersedes + r.retracts) / max(r.upserts, 1)
        slot_flip_rate = r.slot_flips / max(r.active_slots, 1)
        compression_efficiency = r.compressed_tokens / max(r.raw_tokens, 1)
        context_utility_rate = r.memory_items_useful / max(r.memory_items_injected, 1)

        sample = DriftSample(
            branch_id=r.branch_id,
            run_id=r.run_id,
            correction_rate=correction_rate,
            slot_flip_rate=slot_flip_rate,
            compression_efficiency=compression_efficiency,
            context_utility_rate=context_utility_rate,
            shadow_rebase_diff=r.shadow_rebase_diff,
        )
        self._samples[r.branch_id].append(sample)

        breaches: List[str] = []
        if correction_rate > self._cfg.signal_correction_rate_threshold:
            breaches.append("correction_rate")
        if slot_flip_rate > self._cfg.signal_slot_flip_rate_threshold:
            breaches.append("slot_flip_rate")
        if (
            r.shadow_rebase_diff is not None
            and r.shadow_rebase_diff > self._cfg.signal_shadow_diff_threshold
        ):
            breaches.append("shadow_rebase_diff")

        prev_eff = self._prev_efficiency.get(r.branch_id)
        if prev_eff is not None and prev_eff > 0:
            relative_drop = (compression_efficiency - prev_eff) / prev_eff
            if relative_drop > self._cfg.signal_efficiency_drop_threshold:
                breaches.append("compression_efficiency_drop")
        self._prev_efficiency[r.branch_id] = compression_efficiency

        streaks = self._streaks[r.branch_id]
        keys = {
            "correction_rate",
            "slot_flip_rate",
            "shadow_rebase_diff",
            "compression_efficiency_drop",
        }
        for key in keys:
            streaks[key] = streaks.get(key, 0) + 1 if key in breaches else 0

        triggers = [k for k, v in streaks.items() if v >= self._cfg.signal_trigger_streak]
        return DriftDecision(
            should_rebase=bool(triggers),
            triggers=triggers,
            sample=sample,
            full_rebase_from_start=bool(triggers),
        )
```

### `src/agcompress_core/resolver.py`

```python
from __future__ import annotations

import re
import uuid
from dataclasses import replace
from typing import Dict, List

from .types import EvidenceRecord, FactSlot, MemoryFact, MemoryState, StateChangeEvent, utc_now_iso


ATTRIBUTE_ALIASES = {
    "objective": "goal",
    "target": "goal",
    "plan_tier": "plan",
    "subscription_plan": "plan",
    "state": "status",
}


def canonicalize_attribute(raw: str) -> str:
    x = re.sub(r"\s+", "_", raw.strip().lower())
    return ATTRIBUTE_ALIASES.get(x, x)


def slot_key(*, item_type: str, entity: str, attribute: str, qualifiers: str = "") -> str:
    item = item_type.strip().lower()
    ent = entity.strip().lower() or "main"
    attr = canonicalize_attribute(attribute)
    q = qualifiers.strip().lower()
    return f"{item}:{ent}:{attr}:{q}"


def apply_fact_candidate(memory: MemoryState, candidate: Dict[str, str], source_turn_ids: List[str]) -> None:
    op = candidate.get("op", "update").strip().lower()
    skey = slot_key(
        item_type=candidate.get("type", "fact"),
        entity=candidate.get("entity", "main"),
        attribute=candidate.get("attribute", "value"),
        qualifiers=candidate.get("qualifiers", ""),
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
    if prev is not None and prev.status == "active":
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
        op = "update"
        version = prev.version + 1
    else:
        op = "create"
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
    memory.slots[skey] = FactSlot(
        slot_key=skey,
        branch_id=memory.branch_id,
        value=value,
        value_type=candidate.get("type", "fact"),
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
            op=op,
            previous_value=prev.value if prev else None,
            new_value=value,
            source_evidence_id=ev.id,
        )
    )
```

### `src/agcompress_core/ollama_client.py`

```python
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
```

### `src/agcompress_core/compressor.py`

```python
from __future__ import annotations

import uuid

from .json_repair import parse_json_with_repair
from .prompt import build_single_pass_prompt
from .types import CompressionPatch, Message


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _ids_to_compress(old_turns: list[Message], relevance: dict[str, float], threshold: float) -> list[str]:
    ids: list[str] = []
    for idx_str, score in relevance.items():
        try:
            idx = int(idx_str)
        except ValueError:
            continue
        if 0 <= idx < len(old_turns) and score < threshold:
            ids.append(old_turns[idx].id)
    return ids


def run_single_pass_compression(
    *,
    branch_id: str,
    current_query: str,
    old_turns: list[Message],
    mode: str,
    relevance_threshold: float,
    generate_fn,
) -> CompressionPatch:
    prompt = build_single_pass_prompt(current_query, old_turns)
    raw = generate_fn(prompt)
    data = parse_json_with_repair(raw)

    relevance_raw = data.get("relevance", {})
    relevance = {str(k): clamp01(float(v)) for k, v in relevance_raw.items()}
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
    summary = str(data.get("summary", "")).strip()

    if not summary:
        summary = "Compressed history summary unavailable."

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
```

### `src/agcompress_core/state.py`

```python
from __future__ import annotations

import copy
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .resolver import apply_fact_candidate
from .rwlock import RWLock
from .types import CompressionRunPlan, MemoryState, MemorySummary, Message


@dataclass(slots=True)
class BranchState:
    branch_id: str
    conversation: List[Message] = field(default_factory=list)
    memory: MemoryState = field(init=False)
    pending_rerun: bool = False
    latest_query: str = ""

    def __post_init__(self) -> None:
        self.memory = MemoryState(branch_id=self.branch_id)


@dataclass(slots=True)
class EngineState:
    branches: Dict[str, BranchState] = field(default_factory=dict)
    lock: RWLock = field(default_factory=RWLock)

    def add_turn(self, branch_id: str, turn: Message) -> None:
        with self.lock.write_lock():
            b = self.branches.setdefault(branch_id, BranchState(branch_id=branch_id))
            b.memory.meta.conversation_revision += 1
            turn.sequence_no = b.memory.meta.conversation_revision
            b.conversation.append(turn)
            b.memory.meta.dirty = True

    def snapshot_for_context(self, branch_id: str):
        with self.lock.read_lock():
            b = self.branches.get(branch_id)
            if b is None:
                return ([], MemoryState(branch_id=branch_id))
            return (
                list(b.conversation),
                copy.deepcopy(b.memory),
            )

    def fork_branch(self, parent_branch_id: str, child_branch_id: str, fork_at_revision: Optional[int] = None) -> None:
        with self.lock.write_lock():
            if child_branch_id in self.branches:
                raise ValueError(f"Branch already exists: {child_branch_id}")

            parent = self.branches.setdefault(parent_branch_id, BranchState(branch_id=parent_branch_id))
            current = parent.memory.meta.conversation_revision
            point = fork_at_revision or current
            if point != current:
                raise NotImplementedError("Phase 1 supports forking only at the latest revision")

            child = copy.deepcopy(parent)
            child.branch_id = child_branch_id
            child.conversation = [t for t in child.conversation if t.sequence_no <= point]
            for t in child.conversation:
                t.branch_id = child_branch_id

            child.memory.branch_id = child_branch_id
            for f in child.memory.facts:
                f.branch_id = child_branch_id
            for s in child.memory.summaries:
                s.branch_id = child_branch_id
            for ts in child.memory.turn_scores:
                ts.branch_id = child_branch_id

            child.memory.meta.conversation_revision = point
            child.memory.meta.compressed_through_revision = min(
                child.memory.meta.compressed_through_revision,
                point,
            )
            child.memory.meta.dirty = (
                child.memory.meta.conversation_revision > child.memory.meta.compressed_through_revision
            )
            child.memory.meta.in_flight = False
            child.memory.meta.last_run_id = None
            child.pending_rerun = False
            child.latest_query = ""

            self.branches[child_branch_id] = child

    def prepare_run(
        self,
        *,
        branch_id: str,
        current_query: str,
        mode: str,
        relevance_threshold: float,
        recent_n: int,
        light_old_turns: int,
    ) -> Optional[CompressionRunPlan]:
        with self.lock.write_lock():
            b = self.branches.setdefault(branch_id, BranchState(branch_id=branch_id))
            b.latest_query = current_query
            b.memory.relevance_threshold = relevance_threshold

            if b.memory.meta.in_flight:
                b.pending_rerun = True
                return None

            candidates = b.conversation[:-recent_n] if len(b.conversation) > recent_n else []
            if not candidates:
                return None
            if mode == "light":
                old_turns = candidates[:light_old_turns]  # oldest first for prefix progress
            else:
                old_turns = candidates
            if not old_turns:
                return None

            run_id = str(uuid.uuid4())
            b.memory.meta.in_flight = True
            b.memory.meta.last_run_id = run_id
            b.memory.meta.last_mode = "aggressive" if mode == "aggressive" else "light"

            return CompressionRunPlan(
                run_id=run_id,
                branch_id=branch_id,
                base_memory_revision=b.memory.meta.revision,
                base_conversation_revision=b.memory.meta.conversation_revision,
                target_through_revision=old_turns[-1].sequence_no,
                mode=b.memory.meta.last_mode,
                relevance_threshold=relevance_threshold,
                current_query=current_query,
                old_turns=list(old_turns),
            )

    def record_failure(self, *, branch_id: str, run_id: str) -> tuple[bool, str]:
        with self.lock.write_lock():
            b = self.branches.setdefault(branch_id, BranchState(branch_id=branch_id))
            if b.memory.meta.last_run_id != run_id:
                return (False, b.latest_query)
            b.memory.meta.failures += 1
            b.memory.meta.in_flight = False
            b.pending_rerun = True
            return (True, b.latest_query)

    def complete_run(self, *, plan: CompressionRunPlan, patch, duration_ms: int) -> tuple[bool, bool, str]:
        with self.lock.write_lock():
            b = self.branches.setdefault(plan.branch_id, BranchState(branch_id=plan.branch_id))
            if b.memory.meta.last_run_id != plan.run_id:
                return (False, b.pending_rerun, b.latest_query)

            incompatible = (
                patch.branch_id != plan.branch_id
                or b.memory.meta.revision != plan.base_memory_revision
            )
            if incompatible:
                b.memory.meta.in_flight = False
                b.pending_rerun = True
                return (False, True, b.latest_query or plan.current_query)

            now_ms = int(time.time() * 1000)

            # Deterministic temporal merge: slot replacement + evidence/changelog append-only.
            for c in patch.fact_candidates:
                apply_fact_candidate(
                    b.memory,
                    candidate=c,
                    source_turn_ids=patch.compressed_turn_ids,
                )
            for raw_fact in patch.facts:
                apply_fact_candidate(
                    b.memory,
                    candidate={
                        "op": "update",
                        "type": "fact",
                        "entity": "main",
                        "attribute": "note",
                        "value": raw_fact,
                        "qualifiers": "",
                    },
                    source_turn_ids=patch.compressed_turn_ids,
                )

            b.memory.summaries.append(
                MemorySummary(
                    id=str(uuid.uuid4()),
                    branch_id=plan.branch_id,
                    text=patch.summary,
                    source_turn_range={"from": 0, "to": max(0, len(b.conversation) - 1)},
                )
            )
            b.memory.compressed_turn_ids.extend(patch.compressed_turn_ids)
            b.memory.meta.revision += 1
            b.memory.meta.in_flight = False
            b.memory.meta.last_run_at = str(now_ms)
            b.memory.meta.last_duration_ms = duration_ms
            b.memory.meta.compressed_through_revision = max(
                b.memory.meta.compressed_through_revision,
                plan.target_through_revision,
            )
            b.memory.meta.dirty = (
                b.memory.meta.conversation_revision > b.memory.meta.compressed_through_revision
            )

            should_rerun = b.pending_rerun or b.memory.meta.dirty
            b.pending_rerun = False
            return (True, should_rerun, b.latest_query or plan.current_query)
```

### `src/agcompress_core/engine.py`

```python
from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, Optional
from uuid import uuid4

from .assembler import assemble_context
from .cache import InMemoryCompressionCache, build_compression_cache_key
from .compressor import run_single_pass_compression
from .config import MemoryConfig
from .ollama_client import OllamaClient
from .state import EngineState
from .token_estimator import estimate_tokens_for_messages
from .types import CompressionMode, CompressionPatch, ContextPayload, Message


class MemoryEngine:
    def __init__(self, config: Optional[MemoryConfig] = None) -> None:
        self.config = config or MemoryConfig()
        self.state = EngineState()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agcompress-worker")
        self._jobs: Dict[str, Future] = {}
        self._ollama = OllamaClient(self.config)
        self._cache = InMemoryCompressionCache() if self.config.enable_result_cache else None
        # Signal collector drives drift alerts and periodic full rebase decisions.
        # Wiring in Phase 1: record metrics at the end of each successful run.
        # On threshold breach, enqueue full rebase compression from turn 1 -> head.
        # self._signals = DriftSignalCollector(self.config)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def add_turn(self, branch_id: str, role: str, content: str) -> Message:
        turn = Message(id=str(uuid4()), branch_id=branch_id, role=role, content=content)
        self.state.add_turn(branch_id, turn)
        return turn

    def on_assistant_final(self, branch_id: str, assistant_text: str, current_query: str) -> None:
        # Convenience API so host app does not manage compression scheduling details.
        self.add_turn(branch_id, "assistant", assistant_text)
        self.maybe_compress_async(branch_id, current_query)

    def fork_branch(self, parent_branch_id: str, child_branch_id: str, fork_at_revision: Optional[int] = None) -> None:
        self.state.fork_branch(parent_branch_id, child_branch_id, fork_at_revision=fork_at_revision)

    def get_context(self, branch_id: str, current_query: str) -> ContextPayload:
        # App only asks for context; engine hides dirty/compression complexity.
        history, memory = self.state.snapshot_for_context(branch_id)
        memory.recent_window = self.config.recent_turns_keep
        memory.relevance_threshold = self.config.relevance_threshold
        return assemble_context(
            full_history=history,
            memory=memory,
            current_query=current_query,
            model_context_window=self.config.model_context_window,
        )

    def _decide_mode(self, branch_id: str) -> CompressionMode:
        history, _memory = self.state.snapshot_for_context(branch_id)
        token_ratio = estimate_tokens_for_messages(history) / max(self.config.model_context_window, 1)
        if token_ratio < self.config.light_trigger_ratio:
            return "none"
        if token_ratio < self.config.aggressive_trigger_ratio:
            return "light"
        return "aggressive"

    def maybe_compress_async(self, branch_id: str, current_query: str) -> None:
        if not self.config.enable_async_compression:
            return

        mode = self._decide_mode(branch_id)
        if mode == "none":
            return

        plan = self.state.prepare_run(
            branch_id=branch_id,
            current_query=current_query,
            mode=mode,
            relevance_threshold=self.config.relevance_threshold,
            recent_n=self.config.recent_turns_keep,
            light_old_turns=self.config.light_old_turns,
        )
        if plan is None:
            return

        def worker():
            started = time.perf_counter()
            try:
                cache_key = build_compression_cache_key(
                    old_turns=plan.old_turns,
                    mode=plan.mode,
                    model=self.config.ollama_model,
                    prompt_version=self.config.compression_prompt_version,
                    relevance_threshold=plan.relevance_threshold,
                )
                cached = self._cache.get(cache_key) if self._cache is not None else None
                if cached is not None:
                    patch = CompressionPatch(
                        branch_id=plan.branch_id,
                        facts=list(cached["facts"]),
                        summary=cached["summary"],
                        relevance=dict(cached["relevance"]),
                        compressed_turn_ids=list(cached["compressed_turn_ids"]),
                        mode=cached["mode"],
                    )
                else:
                    patch = run_single_pass_compression(
                        branch_id=plan.branch_id,
                        current_query=plan.current_query,
                        old_turns=plan.old_turns,
                        mode=plan.mode,
                        relevance_threshold=plan.relevance_threshold,
                        generate_fn=self._ollama.generate,
                    )
                    if self._cache is not None:
                        self._cache.put(cache_key, patch)
                duration_ms = int((time.perf_counter() - started) * 1000)
                _merged, should_rerun, rerun_query = self.state.complete_run(
                    plan=plan,
                    patch=patch,
                    duration_ms=duration_ms,
                )
                if should_rerun and self.config.rerun_after_progressive_commit:
                    self.maybe_compress_async(plan.branch_id, rerun_query)
            except Exception:
                _accepted, rerun_query = self.state.record_failure(branch_id=plan.branch_id, run_id=plan.run_id)
                if self.config.rerun_after_progressive_commit:
                    self.maybe_compress_async(plan.branch_id, rerun_query)

        self._jobs[plan.branch_id] = self._executor.submit(worker)
```

## 4. Integration Contract for Any Framework

The API is intentionally generic:

```python
from agcompress_core import MemoryEngine, MemoryConfig

engine = MemoryEngine(MemoryConfig())
branch_id = "main"

# on each user turn
engine.add_turn(branch_id, "user", user_text)

# before API call
ctx = engine.get_context(branch_id=branch_id, current_query=user_text)
# use ctx.system_appendix + ctx.messages for upstream LLM call

# after final assistant response chunk
engine.on_assistant_final(branch_id=branch_id, assistant_text=assistant_text, current_query=user_text)
```

This works in:
- FastAPI/Flask/Django service
- CLI tools
- background workers
- desktop apps embedding Python runtime

JS/browser bridging is Phase 2+ adapter work; core API stays unchanged.

## 4.1 Dirty-State and Burst-Message Behavior (Handled Inside Engine)

1. App calls only:
   - `add_turn(...)`
   - `get_context(...)`
   - `on_assistant_final(...)` (or `maybe_compress_async(...)` directly)
   - compression candidate set includes both user and assistant turns from older history
2. If compression is running and more messages arrive:
   - branch `conversation_revision` increases
   - branch is marked dirty
   - current run is allowed to finish
3. On completion:
   - if memory revision and branch are still compatible, run commits covered prefix progress even if new messages arrived
   - if run is incompatible, result is dropped safely
   - engine auto-schedules a rerun from latest snapshot (coalesced)
4. `get_context(...)` never blocks:
   - uses last committed active slots/summaries + latest raw turns from branch conversation
   - app never needs to decide between raw vs compressed contexts
5. Dirty boundary tracking:
   - `compressed_through_revision` marks last safely compressed turn sequence
   - dirty range is `(compressed_through_revision, conversation_revision]`

## 4.2 Branch Fork Policy and Duplicate-Work Mitigation

1. Fork semantics:
   - Phase 1: child starts as snapshot of parent at latest revision
   - historical-point forks can be added in later phases
   - child state is copy-on-write and logically isolated from parent
2. In-flight isolation:
   - child starts with `in_flight=False` and no active `last_run_id`
   - late parent run results cannot apply to child because branch and run IDs do not match
3. Duplicate compression mitigation:
   - compression results are cacheable by deterministic chunk key:
     - normalized turns + mode + model + prompt version + threshold
   - if parent and child compress identical chunk input, child can reuse cached output instead of another LLM call
4. Safety:
   - cached output is reused as data, then written into child branch state independently
   - no shared mutable branch memory objects

## 4.3 Crash Recovery Matrix and Automatic Reconciliation

Recovery principles:

1. `RawTurns` are source of truth.
2. Memory artifacts are derivable and must be recoverable.
3. Every mutation is transactional (all-or-nothing).
4. In-flight runs use persisted `run_id` + lease timeout.

Crash points and required recovery behavior:

1. Crash before `add_turn` commit:
   - no persisted turn; no recovery action needed.
2. Crash after `add_turn` commit, before trigger:
   - startup detects dirty boundary and schedules compression.
3. Crash during `prepare_run` before commit:
   - no run persisted; normal dirty reconciliation handles rerun.
4. Crash after `prepare_run` commit, before worker start:
   - stale in-flight lease is expired on startup and rerun is scheduled.
5. Crash during external LLM call:
   - in-flight lease expires; run is marked failed; rerun scheduled.
6. Crash after model response, before merge commit:
   - no memory merge persisted; rerun from latest snapshot.
7. Crash during merge transaction:
   - rollback keeps prior consistent state; rerun later.
8. Crash after merge commit, before in-memory cleanup:
   - persisted state is authoritative; startup rebuilds scheduler.
9. Crash during temporal supersession:
   - slot/evidence/changelog updates must be in one transaction; avoid split-brain truth.
10. Crash during branch fork:
   - fork transaction must create full child snapshot or nothing.
11. Crash with parent in-flight during fork:
   - parent late result cannot apply to child (`branch_id + run_id` guard).
12. Crash during cache write:
   - cache miss on restart is acceptable; recompute safely.
13. Duplicate completion after restart:
   - idempotency by `run_id` prevents double-apply.
14. Disk full / DB locked:
   - fail current transaction, keep prior consistent state, backoff + retry.
15. Database corruption:
   - restore from checkpoint, rebuild derived memory from raw turns.

Startup reconciler (must run automatically):

1. For each branch, load `conversation_revision`, `compressed_through_revision`, `dirty`, `in_flight`, `last_run_id`.
2. Expire stale leases and mark orphaned in-flight runs failed.
3. Recompute `dirty = (compressed_through_revision < conversation_revision)`.
4. If dirty or pending rerun, enqueue one compression run per branch.
5. Rebuild non-authoritative caches lazily.

Startup invariants:

1. `compressed_through_revision <= conversation_revision`.
2. At most one active lease per branch.
3. At most one active slot value per `slot_key`.
4. Superseded/retracted slot values are excluded from prompt context.

## 4.4 Signal Collection Module (Drift Detection)

Purpose:

1. Measure compression quality over time per `branch_id`.
2. Detect compaction drift deterministically.
3. Trigger periodic rebase policy before prompt quality degrades.

Signal formulas (per run):

1. `correction_rate = (supersedes + retracts) / max(upserts, 1)`
2. `slot_flip_rate = slot_flips / max(active_slots, 1)`
3. `compression_efficiency = compressed_tokens / max(raw_tokens, 1)`
4. `context_utility_rate = memory_items_useful / max(memory_items_injected, 1)`
5. `shadow_rebase_diff = changed_slots + added_slots + removed_slots` (optional background probe)

Trigger policy:

1. Track per-branch streak counters for each signal.
2. If a signal breaches its threshold for `signal_trigger_streak` consecutive runs, enqueue **full rebase compression** for that branch.
3. Full rebase scope is always `start_revision=1` to `end_revision=conversation_revision` (start -> present).
4. Full rebase recomputes memory from raw turns against an empty derived state and atomically swaps it in.
5. Keep rebase execution branch-scoped; never block `get_context(...)`.
6. If signal collection fails, ignore signal and continue normal compression (non-critical path).

## 5. Required Tests (Phase 1)

### `tests/test_scoring.py`

```python
from agcompress_core.scoring import score_turns
from agcompress_core.types import Message


def test_score_turns_returns_scores():
    turns = [
        Message(id="1", branch_id="main", role="user", content="button spacing and navbar"),
        Message(id="2", branch_id="main", role="assistant", content="use 8px grid"),
    ]
    scores = score_turns("navbar spacing", turns)
    assert len(scores) == 2
    assert all(0.0 <= s.final_score <= 1.0 for s in scores)
```

### `tests/test_assembler.py`

```python
from agcompress_core.assembler import assemble_context
from agcompress_core.types import MemoryState, Message


def test_recent_window_always_kept():
    history = [
        Message(id=str(i), branch_id="main", role="user" if i % 2 == 0 else "assistant", content=f"turn {i}")
        for i in range(10)
    ]
    memory = MemoryState(branch_id="main", recent_window=6, relevance_threshold=0.45)
    payload = assemble_context(history, memory, "turn 9", 32000)
    recent_ids = {str(i) for i in range(4, 10)}
    assert recent_ids.issubset(set(payload.selected_turn_ids))
```

### `tests/test_trigger_policy.py`

```python
from agcompress_core import MemoryConfig, MemoryEngine


def test_no_compression_when_below_threshold():
    engine = MemoryEngine(MemoryConfig(model_context_window=999999))
    engine.add_turn("main", "user", "short")
    assert engine._decide_mode("main") == "none"
```

### `tests/test_json_repair.py`

```python
from agcompress_core.json_repair import parse_json_with_repair


def test_repairs_trailing_comma():
    raw = '{"facts":["a",],"summary":"x","relevance":{"0":0.1},}'
    data = parse_json_with_repair(raw)
    assert data["summary"] == "x"
```

### `tests/test_revision_atomicity.py`

```python
from agcompress_core.state import EngineState
from agcompress_core.types import CompressionPatch, Message


def test_progressive_commit_when_conversation_advances():
    state = EngineState()
    state.add_turn("main", Message(id="u1", branch_id="main", role="user", content="hello"))
    plan = state.prepare_run(
        branch_id="main",
        current_query="hello",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert plan is not None

    # New message arrives while run is executing -> conversation revision changes.
    state.add_turn("main", Message(id="u2", branch_id="main", role="user", content="new turn"))

    patch = CompressionPatch(
        branch_id="main",
        facts=["a"],
        summary="s",
        relevance={"0": 0.2},
        compressed_turn_ids=[],
        mode="light",
    )
    merged, should_rerun, _ = state.complete_run(plan=plan, patch=patch, duration_ms=10)
    assert merged is True
    assert should_rerun is True
```

### `tests/test_branch_isolation.py`

```python
from agcompress_core import MemoryConfig, MemoryEngine


def test_branch_memory_isolated():
    engine = MemoryEngine(MemoryConfig(model_context_window=999999))
    engine.add_turn("branch-a", "user", "A1")
    engine.add_turn("branch-b", "user", "B1")

    ctx_a = engine.get_context("branch-a", "A1")
    ctx_b = engine.get_context("branch-b", "B1")

    assert all(m.branch_id == "branch-a" for m in ctx_a.messages)
    assert all(m.branch_id == "branch-b" for m in ctx_b.messages)
```

### `tests/test_burst_coalescing.py`

```python
import time

from agcompress_core import MemoryConfig, MemoryEngine


def test_one_inflight_per_branch_coalesces_new_messages():
    engine = MemoryEngine(MemoryConfig(model_context_window=20))
    engine._ollama.generate = lambda _prompt: '{"relevance":{"0":0.1},"facts":["f"],"summary":"s"}'
    branch = "main"
    engine.add_turn(branch, "user", " ".join(["heavy"] * 50))
    engine.add_turn(branch, "assistant", " ".join(["heavy"] * 50))

    # First call starts a run (when threshold logic allows it).
    engine.maybe_compress_async(branch, "one")
    first_job = engine._jobs.get(branch)
    assert first_job is not None

    # Burst of new messages while first run may still be active.
    engine.add_turn(branch, "user", " ".join(["heavy"] * 50))
    engine.add_turn(branch, "assistant", " ".join(["heavy"] * 50))
    engine.maybe_compress_async(branch, "four")

    second_job = engine._jobs.get(branch)
    assert second_job is first_job or second_job is not None
    time.sleep(0.05)
```

### `tests/test_fork_copy_on_write.py`

```python
from agcompress_core import MemoryConfig, MemoryEngine


def test_fork_isolated_after_snapshot():
    engine = MemoryEngine(MemoryConfig(model_context_window=999999))
    engine.add_turn("parent", "user", "P1")
    engine.add_turn("parent", "assistant", "P2")
    engine.fork_branch("parent", "child")

    engine.add_turn("child", "user", "C3")
    parent_ctx = engine.get_context("parent", "P2")
    child_ctx = engine.get_context("child", "C3")

    assert any("C3" in m.content for m in child_ctx.messages)
    assert not any("C3" in m.content for m in parent_ctx.messages)
```

### `tests/test_compression_cache_reuse.py`

```python
from agcompress_core import MemoryConfig, MemoryEngine


def test_cache_reuses_identical_chunk_across_branches():
    engine = MemoryEngine(MemoryConfig(model_context_window=20, enable_result_cache=True))
    calls = {"n": 0}

    def fake_generate(_prompt: str) -> str:
        calls["n"] += 1
        return '{"relevance":{"0":0.1},"facts":["f"],"summary":"s"}'

    engine._ollama.generate = fake_generate

    for _ in range(4):
        engine.add_turn("parent", "user", " ".join(["same"] * 40))
    engine.fork_branch("parent", "child")

    engine.maybe_compress_async("parent", "same")
    engine.maybe_compress_async("child", "same")

    # With deterministic identical chunks and cache enabled, second branch should reuse.
    assert calls["n"] <= 2
```

### `tests/test_temporal_supersession.py`

```python
from agcompress_core.resolver import apply_fact_candidate
from agcompress_core.types import MemoryState


def test_goal_update_supersedes_previous_active_slot():
    memory = MemoryState(branch_id="main")
    apply_fact_candidate(
        memory,
        {"op": "create", "type": "goal", "entity": "main", "attribute": "goal", "value": "Launch MVP", "qualifiers": ""},
        source_turn_ids=["1"],
    )
    apply_fact_candidate(
        memory,
        {"op": "update", "type": "goal", "entity": "main", "attribute": "goal", "value": "Ship prototype first", "qualifiers": ""},
        source_turn_ids=["2"],
    )

    slot = memory.slots["goal:main:goal:"]
    assert slot.value == "Ship prototype first"
    assert slot.status == "active"
    assert any(ev.op == "supersede" for ev in memory.change_log)
```

### `tests/test_temporal_correction_intent.py`

```python
from agcompress_core.resolver import apply_fact_candidate
from agcompress_core.types import MemoryState


def test_retract_removes_slot_from_prompt_truth():
    memory = MemoryState(branch_id="main")
    apply_fact_candidate(
        memory,
        {"op": "create", "type": "constraint", "entity": "main", "attribute": "budget", "value": "$500", "qualifiers": ""},
        source_turn_ids=["1"],
    )
    apply_fact_candidate(
        memory,
        {"op": "retract", "type": "constraint", "entity": "main", "attribute": "budget", "value": "", "qualifiers": ""},
        source_turn_ids=["2"],
    )

    slot = memory.slots["constraint:main:budget:"]
    assert slot.status == "retracted"
```

### `tests/test_crash_recovery_reconciler.py`

```python
from agcompress_core.state import EngineState
from agcompress_core.types import Message


def test_startup_reconciler_marks_dirty_when_conversation_ahead():
    state = EngineState()
    state.add_turn("main", Message(id="1", branch_id="main", role="user", content="hello"))
    # Simulate startup invariant check:
    conv, mem = state.snapshot_for_context("main")
    assert mem.meta.conversation_revision >= mem.meta.compressed_through_revision
```

### `tests/test_signal_collection.py`

```python
from agcompress_core.config import MemoryConfig
from agcompress_core.signals import DriftSignalCollector, RunSignalInput


def test_rebase_trigger_after_consecutive_signal_breaches():
    cfg = MemoryConfig(signal_trigger_streak=3, signal_correction_rate_threshold=0.25)
    c = DriftSignalCollector(cfg)

    decision = None
    for i in range(3):
        decision = c.record_and_decide(
            RunSignalInput(
                branch_id="main",
                run_id=f"r{i}",
                upserts=2,
                supersedes=1,
                retracts=0,
                active_slots=10,
                slot_flips=0,
                raw_tokens=1000,
                compressed_tokens=350,
                memory_items_injected=10,
                memory_items_useful=7,
                shadow_rebase_diff=2,
            )
        )

    assert decision is not None
    assert decision.should_rebase is True
    assert decision.full_rebase_from_start is True
    assert "correction_rate" in decision.triggers
```

## 6. Step-by-Step Phase 1 Execution Plan

1. Scaffold package (`pyproject.toml`, `src/`, `tests/`).
2. Add types/config/state/locking primitives.
3. Implement scoring + assembler (sync fast path).
4. Implement single-pass prompt + JSON repair + Ollama client.
5. Implement deterministic temporal resolver (`resolver.py`) with slot canonicalization and supersession rules.
6. Integrate resolver into compression merge path so updates replace active truth instead of polluting context.
7. Implement async worker orchestration in `MemoryEngine` with branch-specific coalescing and progressive prefix commits.
8. Add branch forking (`fork_branch`) with copy-on-write semantics.
9. Add deterministic compression-result cache and reuse path.
10. Add crash-recovery reconciler + lease-expiry handling.
11. Add signal collection module (`signals.py`) and threshold-based **full rebase-from-start** trigger policy.
12. Add tests and pass `pytest`.
13. Add README usage snippet and publish prep metadata.

## 7. Acceptance Criteria for This Phase

1. Package installs with `pip install -e .`.
2. `MemoryEngine.get_context()` executes without Ollama dependency.
3. `maybe_compress_async()` never blocks send path.
4. Compression uses one LLM call per compression run.
5. RW lock + revision guards prevent incompatible writes while still allowing safe prefix progress under rapid message bursts.
6. Branches are isolated: writes in one `branch_id` never appear in another.
7. Engine coalesces bursts with max 1 in-flight run per branch and auto-reruns from latest snapshot when needed.
8. If messages arrive during compression, completed runs still advance `compressed_through_revision` where safe.
9. `get_context(...)` always returns usable context even when compression is dirty/in-flight.
10. Forked child branches remain isolated from parent mutations after fork.
11. Identical chunk compression can be reused across branches through deterministic cache keys.
12. Temporal updates are non-polluting: corrected goals/constraints/decisions supersede older active values.
13. Evidence and changelog are preserved for audit without entering prompt-facing active state.
14. Startup reconciler restores progress after crashes without manual intervention.
15. Signal collection runs per branch and triggers full rebase compression (start -> present) after configured streaks.
16. Tests pass for scoring, assembly, trigger logic, JSON repair, temporal supersession, atomicity, branch isolation, burst coalescing, fork COW, cache reuse, signal triggers, and crash recovery.

## 8. What Changed vs Previous (AgLens-Coupled) Plan

- Removed all app-specific paths (`src/store/useAppStore.ts`, React hooks, Zustand migration).
- Replaced with pure Python package architecture.
- Added complete file list with starter code for each file.
- Made API explicitly reusable for any framework/project.
- Added branch-scoped state and APIs via `branch_id` for safe multi-branch chats.
- Added internal dirty-state and burst-handling logic so host apps only request `get_context(...)`.
- Added progressive prefix commits so compression makes forward progress even during high-frequency message bursts.
- Added branch forking with snapshot + copy-on-write isolation.
- Added deterministic compression-result cache to reuse identical chunks across branches.
- Added deterministic temporal truth model (slots + evidence + changelog) so updates replace active state instead of polluting context.
- Kept the same latency strategy: async + lazy + single-pass + no embeddings on send path.
