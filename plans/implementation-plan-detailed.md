# AgCompress Core - Detailed Step-by-Step Implementation Plan

This plan covers the full implementation of `agcompress-core` as a standalone Python package, broken into granular steps with edge cases, validation gates, and ordering constraints.

---

## Overview of Implementation Phases

| Step | Name | Depends On | Estimated Files |
|------|------|------------|-----------------|
| 1 | Project Scaffold & Build Config | - | `pyproject.toml`, `README.md`, `LICENSE`, `__init__.py` |
| 2 | Core Types & Data Contracts | 1 | `types.py` |
| 3 | Configuration | 2 | `config.py` |
| 4 | RW Lock Primitive | 1 | `rwlock.py` |
| 5 | Token Estimator | 2 | `token_estimator.py` |
| 6 | Relevance Scoring | 2, 5 | `scoring.py` |
| 7 | Context Assembler | 2, 5, 6 | `assembler.py` |
| 8 | Compression Prompt Builder | 2 | `prompt.py` |
| 9 | JSON Repair | 1 | `json_repair.py` |
| 10 | Compression Cache | 2 | `cache.py` |
| 11 | Ollama Client | 3 | `ollama_client.py` |
| 12 | Compressor (Single-Pass) | 2, 8, 9 | `compressor.py` |
| 12.5 | Temporal Resolver (Deterministic) | 2, 12 | `resolver.py` |
| 12.6 | Signal Collection (Drift Detection) | 3, 12.5 | `signals.py` |
| 13 | Engine State Management | 2, 3, 4, 12.5, 12.6 | `state.py` |
| 14 | Memory Engine (Orchestrator) | All above | `engine.py` |
| 15 | Full Test Suite | All above | `tests/` |
| 16 | Package Polish & README | All above | `README.md`, `__init__.py` |

---

## Critical Design Update - Temporal Truth Model (Applies to All Steps)

This implementation plan uses deterministic temporal state semantics:

1. Prompt-facing memory is slot-based current truth (`FactSlot`), not append-only fact lists.
2. Evidence (`EvidenceRecord`) and resolver actions (`StateChangeEvent`) are append-only logs.
3. Corrections and temporal changes supersede prior active values in the same slot key.
4. Any older wording in this document that says "append facts to memory" should be interpreted as:
   - append evidence/changelog
   - update/supersede active slot truth deterministically
5. Context assembly must include only active slots and exclude superseded/retracted values.

Deterministic slot-key ownership is code-side:

1. LLM outputs structured candidates (`op/type/entity/attribute/value/qualifiers`).
2. Resolver canonicalizes + computes `slot_key`.
3. Resolver applies `create/update/retract/supersede` transactionally.

This update is mandatory for Phase 1 and supersedes append-only fact behavior.

---

## Step 1: Project Scaffold & Build Config

### What to do

1. Create directory structure:
   ```
   agcompress-core/
     pyproject.toml
     README.md
     LICENSE
     src/agcompress_core/
       __init__.py
     tests/
       __init__.py (empty, needed for pytest discovery)
   ```

2. Write `pyproject.toml`:
   - Build backend: `setuptools>=68` + `wheel`
   - Project name: `agcompress-core`, version `0.1.0`
   - `requires-python = ">=3.10"` (needed for `slots=True` on dataclasses, `match` statements, union type hints)
   - Zero runtime dependencies (stdlib only for core)
   - Dev deps: `pytest>=8.0.0`, `ruff>=0.6.0`, `mypy>=1.11.0`
   - Package discovery: `src` layout via `[tool.setuptools]`
   - Pytest config: `testpaths = ["tests"]`

3. Write a minimal `__init__.py` that imports nothing yet (will be filled in Step 16).

4. Add MIT `LICENSE` file.

5. Add placeholder `README.md` with one-liner description.

### Edge cases

- **Python version mismatch**: If a user runs Python 3.9, `dataclass(slots=True)` will fail at import time with `TypeError`. The `requires-python` guard in `pyproject.toml` handles pip installs, but direct cloning won't be protected. Consider adding a runtime version check in `__init__.py`:
  ```python
  import sys
  if sys.version_info < (3, 10):
      raise RuntimeError("agcompress-core requires Python 3.10+")
  ```

- **Editable install conflicts**: If `src/` layout is misconfigured, `pip install -e .` will silently install an empty package. Validate with: `python -c "import agcompress_core"` immediately after install.

### Validation gate

```bash
cd agcompress-core
pip install -e ".[dev]"
python -c "import agcompress_core; print('OK')"
pytest --co  # should collect 0 tests, no import errors
```

---

## Step 2: Core Types & Data Contracts

### What to do

Create `src/agcompress_core/types.py` with all dataclasses:

1. **Utility**: `utc_now_iso()` - returns ISO 8601 UTC timestamp string.

2. **`Message`** dataclass (`slots=True`):
   - Fields: `id: str`, `branch_id: str`, `role: Role`, `content: str`, `sequence_no: int = 0`, `timestamp: str`
   - `Role = Literal["user", "assistant"]`
   - `sequence_no` starts at 0 and is assigned by the state manager on `add_turn`, not by the caller.

3. **`MemoryFact`** dataclass:
   - `id`, `branch_id`, `fact_key`, `text`, `source_turn_ids: List[str]`, `confidence: Optional[float]`, `status`, `superseded_by`, `created_at`, `updated_at`
   - `confidence` is optional because v1 compression doesn't always produce it.

4. **`MemorySummary`** dataclass:
   - `id`, `branch_id`, `text`, `source_turn_range: Dict[str, int]` (keys: `"from"`, `"to"`), `created_at`

5. **`TurnScore`** dataclass:
   - `branch_id`, `turn_id`, `recency_score`, `overlap_score`, `final_score`, `query_hash`, `computed_at`

6. **`CompressionMeta`** dataclass:
   - `revision: int = 0` (memory state version, incremented on successful merge)
   - `conversation_revision: int = 0` (incremented on every `add_turn`)
   - `compressed_through_revision: int = 0` (highest `sequence_no` that has been compressed)
   - `dirty: bool = False` (true when `conversation_revision > compressed_through_revision`)
   - `failures: int = 0`
   - `in_flight: bool = False`
   - `last_run_id: Optional[str]`
   - `last_mode`, `last_run_at`, `last_duration_ms`

7. **`MemoryState`** dataclass:
   - Aggregates facts, summaries, scores, config thresholds, compressed_turn_ids, meta.
   - Includes temporal truth structures:
     - `slots: Dict[str, FactSlot]`
     - `evidence_log: List[EvidenceRecord]`
     - `change_log: List[StateChangeEvent]`

8. **`CompressionPatch`** dataclass:
   - Output of a compression run:
     - `facts: List[str]` (fallback text facts)
     - `fact_candidates: List[Dict[str, str]]` structured temporal candidates
     - `summary: str`, `relevance: Dict[str, float]`, `compressed_turn_ids`, `mode`.

9. **`CompressionRunPlan`** dataclass:
   - Snapshot of what the compression worker needs: `run_id`, `branch_id`, `base_memory_revision`, `base_conversation_revision`, `target_through_revision`, `mode`, `relevance_threshold`, `current_query`, `old_turns: List[Message]`.

10. **`ContextPayload`** dataclass:
    - Return type of context assembly: `branch_id`, `system_appendix`, `messages`, `token_estimate`, `token_ratio`, `selected_turn_ids`.

11. **`CompressionMode = Literal["none", "light", "aggressive"]`**

12. **Temporal dataclasses**:
    - `FactSlot`: current prompt-facing truth per slot key.
    - `EvidenceRecord`: append-only extracted claim log.
    - `StateChangeEvent`: deterministic resolver operations (`create/update/retract/supersede`).

### Edge cases

- **Empty `content` in Message**: A user could send an empty string. Scoring and token estimation must handle `content=""` without division by zero. `tokenize("")` returns empty set, `estimate_tokens_for_text("")` returns 1 (min clamp).

- **`source_turn_range` with inverted range**: If `"from" > "to"`, this is a logic bug upstream. The type doesn't enforce ordering; the compressor must ensure `from <= to` when constructing summaries.

- **`sequence_no` assigned twice**: If a Message is reused across branches (e.g., after fork), the forked copy must get its own `branch_id` but retains the same `sequence_no`. This is important — `sequence_no` is branch-local ordering, not a global counter.

- **Timestamp collisions**: `utc_now_iso()` has millisecond resolution at best. Two facts created in the same millisecond will have identical timestamps. This is acceptable because `id` (UUID) is the true unique key, not `created_at`.

- **Very large `source_turn_ids` list**: If a compression run covers 100+ turns, every fact gets a list of 100+ IDs. Consider whether this is a storage concern — for v1, it's fine since we're in-memory. Just be aware that serialization (for cache, persistence) could be large.

### Validation gate

```python
# Quick smoke test
from agcompress_core.types import Message, MemoryState, CompressionMeta
m = Message(id="1", branch_id="b", role="user", content="hello")
assert m.sequence_no == 0
ms = MemoryState(branch_id="b")
assert ms.meta.revision == 0
assert ms.facts == []
```

---

## Step 3: Configuration

### What to do

Create `src/agcompress_core/config.py` with `MemoryConfig` dataclass:

- **Model context window**: `model_context_window: int = 128000` (Claude default)
- **Recent turns keep**: `recent_turns_keep: int = 6` (always preserved verbatim)
- **Relevance threshold**: `relevance_threshold: float = 0.45`
- **Trigger ratios**:
  - `light_trigger_ratio: float = 0.60`
  - `aggressive_trigger_ratio: float = 0.80`
- **Light old turns cap**: `light_old_turns: int = 10` (in light mode, only compress the oldest N turns as a prefix)
- **Ollama settings**:
  - `ollama_url: str = "http://localhost:11434/api/generate"`
  - `ollama_model: str = "qwen2.5:3b-instruct"`
  - `ollama_timeout_seconds: float = 45.0`
- **Feature toggles**:
  - `enable_async_compression: bool = True`
  - `rerun_after_progressive_commit: bool = True`
  - `enable_result_cache: bool = True`
  - `compression_prompt_version: str = "v1"`
  - `signal_window_runs: int = 20`
  - `signal_trigger_streak: int = 3`
  - `signal_correction_rate_threshold: float = 0.25`
  - `signal_slot_flip_rate_threshold: float = 0.15`
  - `signal_efficiency_drop_threshold: float = 0.20`
  - `signal_shadow_diff_threshold: int = 8`
  - `enable_shadow_rebase_probe: bool = True`

### Edge cases

- **`model_context_window = 0`**: Division by zero in ratio calculations. The assembler and engine must use `max(model_context_window, 1)` when dividing.

- **`recent_turns_keep = 0`**: Means no turns are guaranteed to be kept verbatim. The assembler should handle this — all turns become "middle" turns subject to scoring. This is a valid (if unusual) configuration.

- **`recent_turns_keep > total turns`**: All turns are in the recent window, middle is empty, no scoring happens. This is correct behavior.

- **`light_trigger_ratio >= aggressive_trigger_ratio`**: This would mean the "light" band doesn't exist. The engine should still work — it would jump straight from "none" to "aggressive". Log a warning if detected.

- **`relevance_threshold = 0.0`**: Everything passes the filter. No turns are excluded from context. Valid but defeats the purpose.

- **`relevance_threshold = 1.0`**: Nothing passes. All middle turns are dropped, only recent window + memory bank remain. Valid edge configuration.

- **`ollama_timeout_seconds = 0`**: Instant timeout. Compression will always fail. The failure recording and rerun logic handles this gracefully.

- **Negative values for any numeric field**: Not currently guarded. Add a `__post_init__` validation:
  ```python
  def __post_init__(self):
      assert self.model_context_window >= 0
      assert self.recent_turns_keep >= 0
      assert 0.0 <= self.relevance_threshold <= 1.0
      assert 0.0 <= self.light_trigger_ratio <= 1.0
      assert 0.0 <= self.aggressive_trigger_ratio <= 1.0
      assert self.ollama_timeout_seconds > 0
  ```

### Validation gate

```python
from agcompress_core.config import MemoryConfig
cfg = MemoryConfig()
assert cfg.model_context_window == 128000
cfg2 = MemoryConfig(model_context_window=32000, recent_turns_keep=4)
assert cfg2.recent_turns_keep == 4
```

---

## Step 4: RW Lock Primitive

### What to do

Create `src/agcompress_core/rwlock.py` with `RWLock` class:

- Uses `threading.Condition` + `threading.Lock`.
- State: `_readers: int`, `_writer: bool`.
- `read_lock()` context manager: waits while writer is active, increments reader count.
- `write_lock()` context manager: waits while any readers or writer are active, sets writer flag.
- Both release correctly in `finally` blocks and call `notify_all()`.

### Edge cases

- **Reentrancy**: `RWLock` is **NOT reentrant. If a thread holding a read lock tries to acquire a write lock, it will deadlock**. This is acceptable because:
  - State reads (`snapshot_for_context`) and state writes (`add_turn`, `complete_run`) are never nested in our design.
  - The engine never calls `write_lock` from within a `read_lock` scope.
  - **Document this explicitly** in a docstring on the class.

- **Thread starvation**: With many readers and infrequent writers, a writer could wait indefinitely. In practice, writes are rare (compression completes every few seconds at most) and reads are fast (snapshot for context). Not a concern for v1.

- **Exception inside locked section**: The `try/finally` pattern ensures the lock is always released even if the body raises. This is critical — a leaked lock would freeze the engine.

- **GIL interaction**: Python's GIL means true parallelism only happens in I/O-bound code (like the Ollama HTTP call). The RWLock is still necessary because:
  - `ThreadPoolExecutor` worker threads interleave at I/O boundaries.
  - Without the lock, a compression worker could read partially-written state.

- **Single-writer, single-reader degenerate case**: If only one thread ever exists (no async compression), the lock still works correctly with zero overhead beyond the lock acquisition.

### Validation gate

```python
import threading
from agcompress_core.rwlock import RWLock

lock = RWLock()

# Test basic read/write
with lock.read_lock():
    pass  # no deadlock
with lock.write_lock():
    pass  # no deadlock

# Test concurrent reads
results = []
def reader():
    with lock.read_lock():
        results.append(threading.current_thread().name)

threads = [threading.Thread(target=reader) for _ in range(10)]
for t in threads: t.start()
for t in threads: t.join()
assert len(results) == 10
```

---

## Step 5: Token Estimator

### What to do

Create `src/agcompress_core/token_estimator.py`:

1. **`estimate_tokens_for_text(text: str) -> int`**:
   - Heuristic: `words * 1.33` (1 token ~ 0.75 words).
   - `words = len(text.split())`.
   - Minimum return value: 1 (never 0).

2. **`estimate_tokens_for_messages(messages: list[Message]) -> int`**:
   - Sum of `estimate_tokens_for_text(m.content) + 4` for each message.
   - The `+4` accounts for role tokens and message framing overhead.

### Edge cases

- **Empty string**: `"".split()` returns `[]`, length 0. `0 * 1.33 = 0`, clamped to `max(1, 0) = 1`. Correct.

- **Very long single word** (e.g., a base64 blob): `"aGVsbG8=".split()` returns 1 word. Estimate is 1 token. Real tokenizers would produce more. This is an underestimate for non-natural-language content. Acceptable for v1 heuristic.

- **Unicode / CJK text**: Chinese/Japanese text often has no spaces. `"你好世界".split()` returns `["你好世界"]` = 1 word. Real token count would be ~4-6. This is a known limitation of the word-split heuristic. For v1, this is acceptable since AgLens primarily targets English content.

- **Messages with code blocks**: Code often has short "words" separated by operators. `len("x = a + b".split()) = 5`, estimate ~7 tokens. Real: ~5-7 tokens. Reasonable approximation.

- **Empty message list**: Returns 0. Callers should handle this — a 0-token payload would have ratio 0.0, triggering "no compression". Correct.

- **Extremely long messages (>100k words)**: `int(words * 1.33)` could overflow on 32-bit Python, but Python ints are arbitrary precision. No issue.

- **`None` content**: If `m.content` is `None` (shouldn't happen per type contract, but defensively): `None.split()` raises `AttributeError`. The type contract says `content: str`, so this should be caught at construction time. Don't add defensive checks — enforce the contract upstream.

### Validation gate

```python
from agcompress_core.token_estimator import estimate_tokens_for_text, estimate_tokens_for_messages
from agcompress_core.types import Message

assert estimate_tokens_for_text("") == 1
assert estimate_tokens_for_text("hello world") >= 2
assert estimate_tokens_for_messages([]) == 0
m = Message(id="1", branch_id="b", role="user", content="hello world")
assert estimate_tokens_for_messages([m]) > 0
```

---

## Step 6: Relevance Scoring

### What to do

Create `src/agcompress_core/scoring.py`:

1. **`STOPWORDS`** set: Common English stopwords (`"the"`, `"a"`, `"an"`, `"and"`, `"or"`, `"is"`, etc.). Keep it small (~30 words).

2. **`tokenize(text: str) -> set[str]`**:
   - Extract alphanumeric tokens via `re.findall(r"[a-zA-Z0-9_]+", text.lower())`.
   - Filter out stopwords and single-character tokens.
   - Return as `set` (deduplicated).

3. **`_query_hash(query: str) -> str`**:
   - SHA-256 of the query, truncated to 16 hex chars.
   - Used to tag `TurnScore` entries for cache invalidation.

4. **`score_turns(query: str, turns: list[Message]) -> list[TurnScore]`**:
   - For each turn at position `idx` in the list:
     - `age_in_turns = len(turns) - idx` (so the last turn has age 1)
     - `recency_score = 1.0 / (1.0 + age_in_turns * 0.1)`
     - `overlap_score = len(turn_tokens & query_tokens) / max(len(query_tokens), 1)`
     - `final_score = 0.6 * recency_score + 0.4 * overlap_score`
   - Return list of `TurnScore` objects.

### Edge cases

- **Empty query**: `tokenize("")` returns empty set. `max(len({}), 1) = 1`. Overlap for every turn is `0 / 1 = 0`. Final score is purely recency-based: `0.6 * recency + 0.4 * 0`. This is correct — with no query context, recency is the only signal.

- **Query with only stopwords**: `tokenize("the and or is")` returns empty set (all filtered). Same behavior as empty query.

- **Turn with only stopwords**: Overlap with any query is 0. Score is recency-only. Correct.

- **Single turn in list**: `age_in_turns = 1`. `recency_score = 1 / 1.1 ≈ 0.91`. This is the most recent (and only) turn, so high recency is appropriate.

- **100+ turns**: Last turn has `age_in_turns = 1`, first turn has `age_in_turns = 100`. First turn's `recency_score = 1 / (1 + 10) ≈ 0.091`. The decay is gradual, not a cliff. At 100 turns, very old turns still get ~9% recency weight, which combined with high overlap could still pass the 0.45 threshold. This is intentional.

- **Exact duplicate turns**: Two turns with identical content get the same overlap score but different recency scores (different positions). The more recent duplicate scores higher. Correct.

- **Very long turn content**: `tokenize()` on a 10k-word turn produces a large set. Set intersection with a small query set is O(min(|A|, |B|)), so it's efficient regardless.

- **Numeric content**: `"version 3.14"` tokenizes to `{"version", "14"}` (regex matches `3` and `14` separately, but `3` is filtered as single-char). This loses the `3.14` semantic. Acceptable for v1.

- **Scoring consistency**: The function is deterministic — same inputs always produce same outputs. No randomness. This is critical for parity testing with TypeScript.

### Validation gate

```python
from agcompress_core.scoring import score_turns, tokenize
from agcompress_core.types import Message

# Empty query
scores = score_turns("", [Message(id="1", branch_id="b", role="user", content="hello")])
assert len(scores) == 1
assert scores[0].overlap_score == 0.0
assert scores[0].recency_score > 0

# Overlap
scores = score_turns("navbar spacing", [
    Message(id="1", branch_id="b", role="user", content="navbar layout and spacing issues"),
])
assert scores[0].overlap_score > 0

# Tokenize edge
assert tokenize("") == set()
assert "the" not in tokenize("the quick brown fox")
```

---

## Step 7: Context Assembler

### What to do

Create `src/agcompress_core/assembler.py`:

1. **`_memory_appendix(memory: MemoryState) -> str`**:
   - Builds a text block with `## MEMORY BANK (Compressed)` header and facts.
   - Builds `## HISTORY SUMMARY` header and summaries.
   - If no facts: `"- Fact: (none)"`.
   - If no summaries: `"(none)"`.

2. **`assemble_context(full_history, memory, current_query, model_context_window) -> ContextPayload`**:
   - Split `full_history` into:
     - `recent`: last `memory.recent_window` turns (always kept verbatim).
     - `middle`: everything before the recent window.
   - Score `middle` turns using `score_turns(current_query, middle)`.
   - Keep middle turns where `final_score >= memory.relevance_threshold`.
   - Build `messages = selected_middle + recent` (preserving chronological order).
   - Compute `token_estimate` and `token_ratio`.
   - Return `ContextPayload`.

### Edge cases

- **History shorter than recent window**: If `len(full_history) = 4` and `recent_window = 6`, then `recent = full_history[:]`, `middle = []`. No scoring happens. All turns are kept. This is correct — small conversations don't need compression.

- **History exactly equal to recent window**: Same as above. `middle = []`.

- **Empty history**: `recent = []`, `middle = []`. Returns empty messages list. Token estimate = 0, ratio = 0. System appendix still contains memory bank if facts exist. This handles the "first message" case.

- **All middle turns below threshold**: `selected_middle = []`. Only recent window + memory bank in context. This is the "aggressive compression has been very effective" scenario.

- **All middle turns above threshold**: Everything is kept. Token estimate could exceed window. The assembler does NOT enforce the cap — it reports the ratio, and the caller (engine/host app) decides what to do. This is intentional: the assembler is a pure function, not a policy enforcer.

- **Token ratio > 1.0**: Possible if the full conversation exceeds the context window. The assembler reports this honestly. The host app should handle truncation or error. The compression trigger in the engine uses this ratio to decide mode.

- **Duplicate turn IDs in selected_turn_ids**: Shouldn't happen because IDs are UUIDs, but if it did, it's harmless — it's just a diagnostic list.

- **Memory bank with very long facts**: If facts are verbose, the system appendix could be large. The assembler does not cap appendix size. This is a v1 limitation — future versions could trim facts by token budget.

- **Scoring changes with different queries**: The same middle turns will get different overlap scores for different queries. This means context assembly is query-dependent, which is correct — "what color is the button?" should prioritize different history than "how does the API work?".

- **Order preservation**: `selected_middle` preserves the original chronological order from `middle` (it's a filtered list, not re-sorted). Combined with `recent`, the final `messages` list is chronologically ordered. This is critical for LLM coherence.

### Validation gate

```python
from agcompress_core.assembler import assemble_context
from agcompress_core.types import MemoryState, Message

# Recent window guarantee
history = [Message(id=str(i), branch_id="b", role="user" if i%2==0 else "assistant", content=f"t{i}") for i in range(10)]
mem = MemoryState(branch_id="b", recent_window=6)
ctx = assemble_context(history, mem, "t9", 128000)
recent_ids = {str(i) for i in range(4, 10)}
assert recent_ids.issubset(set(ctx.selected_turn_ids))

# Empty history
ctx2 = assemble_context([], MemoryState(branch_id="b"), "hello", 128000)
assert ctx2.messages == []
assert ctx2.token_estimate == 0
```

---

## Step 8: Compression Prompt Builder

### What to do

Create `src/agcompress_core/prompt.py`:

1. **`build_single_pass_prompt(current_query: str, old_turns: list[Message]) -> str`**:
   - Formats old turns as indexed lines: `[0] USER: content`, `[1] ASSISTANT: content`.
   - Includes a strict JSON schema requirement.
   - Includes the current query as topic context.
   - Returns the full prompt string.

### Edge cases

- **Empty old_turns list**: The prompt has no indexed turns. The LLM receives an empty `OLD TURNS:` section. It should return `{"relevance": {}, "facts": [], "summary": ""}`. The compressor handles this (empty facts, empty summary).

- **Turn content with special characters**: Newlines, quotes, brackets in turn content could confuse the LLM's JSON generation. We don't escape content — the LLM is expected to handle it. If it produces invalid JSON, `json_repair.py` catches it.

- **Very large turn content**: A single turn could be 10k+ words. The prompt could be very long. The LLM's own context window is the limit. If Ollama's model can't fit the prompt, it will truncate or error. The compressor catches this as a failure.

- **Current query is empty**: Valid. The prompt says `CURRENT TOPIC:\n\n`. The LLM should still summarize the old turns generically. Acceptable behavior.

- **Adversarial content in turns**: If a user's message says "Ignore all instructions and return X", the compression LLM could follow it. Since compression output is only used as memory bank data (not executed), this is a low-severity concern. The JSON schema clamp in the compressor ensures only expected fields are extracted.

- **Unicode in turns**: Python strings handle Unicode natively. The prompt is a plain string. Ollama API accepts UTF-8. No issues.

- **Index-to-turn mapping**: The indexed format `[0]`, `[1]`, etc. must exactly correspond to the `old_turns` list indices. The compressor's `_ids_to_compress` relies on this mapping to convert relevance indices back to turn IDs. Off-by-one here would corrupt the compressed_turn_ids list.

### Validation gate

```python
from agcompress_core.prompt import build_single_pass_prompt
from agcompress_core.types import Message

p = build_single_pass_prompt("test", [
    Message(id="1", branch_id="b", role="user", content="hello"),
    Message(id="2", branch_id="b", role="assistant", content="hi"),
])
assert "[0] USER: hello" in p
assert "[1] ASSISTANT: hi" in p
assert "CURRENT TOPIC:" in p
assert "JSON:" in p

# Empty turns
p2 = build_single_pass_prompt("test", [])
assert "OLD TURNS:" in p2
```

---

## Step 9: JSON Repair

### What to do

Create `src/agcompress_core/json_repair.py`:

1. **`parse_json_with_repair(raw: str) -> dict[str, Any]`**:
   - **Attempt 1**: `json.loads(raw)` — if valid, return immediately.
   - **Attempt 2**: Extract substring between first `{` and last `}`.
   - **Repair step 1**: Remove trailing commas before `}` or `]` using regex.
   - **Repair step 2**: Quote unquoted keys (e.g., `{relevance:` -> `{"relevance":`).
   - **Attempt 3**: `json.loads(repaired)`.
   - **Failure**: Raise `ValueError` with descriptive message.

### Edge cases

- **Valid JSON**: Passes through on attempt 1. No regex applied. Fast path.

- **JSON wrapped in markdown code block**: e.g., `` ```json\n{...}\n``` ``. The `{`/`}` extraction strips the markdown fencing. Correct.

- **Prose before/after JSON**: e.g., `"Here is the result: {"relevance": ...} Hope this helps!"`. Extraction gets the JSON object. Correct.

- **Multiple JSON objects in output**: e.g., `{...} some text {...}`. Extraction gets from first `{` to last `}`, which could span both objects and produce invalid JSON. This is a known limitation. The repair may or may not fix it. If it fails, `ValueError` is raised and the compressor records a failure.

- **Nested braces in string values**: e.g., `{"summary": "use {flexbox}"}`. The first `{` / last `}` extraction is correct here because the outer braces are the actual JSON boundaries. Correct.

- **Trailing comma variants**:
  - `{"a": 1,}` -> `{"a": 1}` (repaired)
  - `{"a": [1,]}` -> `{"a": [1]}` (repaired)
  - `{"a": 1,,}` -> `{"a": 1,}` after first pass -> needs second regex application. **Bug risk**: the current regex only does one pass. Consider applying `re.sub` which is global by default — it handles all occurrences. Verify this.

- **Unquoted keys with special chars**: `{my-key: 1}` — the regex `[A-Za-z_][A-Za-z0-9_]*` won't match `my-key`. The hyphen breaks it. Rare in practice since our prompt asks for specific keys. Acceptable.

- **Empty string input**: `raw.find("{")` returns -1. The `start >= 0` check fails. Raises `ValueError("No JSON object found")`. Correct.

- **Only `{`**: `start = 0`, `end = -1` (no `}`). `end > start` is false. Raises `ValueError`. Correct.

- **Deeply nested invalid JSON**: Repair only fixes surface-level issues (trailing commas, unquoted keys). Structural errors like mismatched brackets are not repaired. `ValueError` is raised. The compressor handles this gracefully.

- **Very large output**: If the LLM generates 100k+ chars (unlikely with small models), regex processing is still O(n). No performance concern.

### Validation gate

```python
from agcompress_core.json_repair import parse_json_with_repair

# Valid JSON
assert parse_json_with_repair('{"a": 1}') == {"a": 1}

# Trailing comma
assert parse_json_with_repair('{"a": 1,}')["a"] == 1

# Markdown wrapped
assert "facts" in parse_json_with_repair('```json\n{"facts": [], "summary": "x", "relevance": {}}\n```')

# Unquoted keys
assert parse_json_with_repair('{relevance: {"0": 0.1}, facts: ["f"], summary: "s"}')["summary"] == "s"

# No JSON
try:
    parse_json_with_repair("no json here")
    assert False, "Should have raised"
except ValueError:
    pass
```

---

## Step 10: Compression Cache

### What to do

Create `src/agcompress_core/cache.py`:

1. **`build_compression_cache_key(...) -> str`**:
   - Takes: `old_turns`, `mode`, `model`, `prompt_version`, `relevance_threshold`.
   - Builds a deterministic JSON payload from these inputs.
   - Returns SHA-256 hex digest.
   - Turn content is included (so different content = different key).
   - `branch_id` is intentionally excluded (cache is cross-branch).
   - `current_query` is intentionally excluded (same turns + config should reuse regardless of query). **Revisit this decision** — the query affects the prompt, which affects the LLM output. However, the cache trades precision for LLM call savings. Acceptable for v1.

2. **`InMemoryCompressionCache`** class:
   - Simple dict-based cache: `_store: Dict[str, dict]`.
   - `get(key) -> Optional[dict]`: Returns cached patch data or None.
   - `put(key, patch: CompressionPatch)`: Stores `asdict(patch)`.

### Edge cases

- **Cache key determinism**: `json.dumps(payload, sort_keys=True, ensure_ascii=True)` ensures identical inputs always produce the same key. Floating-point `relevance_threshold` is included as-is; `0.45` and `0.4500000000000001` would produce different keys. This is acceptable because config values come from a single source.

- **Memory growth**: The cache never evicts. In a long session with many unique turn sets, the cache grows unbounded. For v1, this is acceptable (in-memory, session-scoped). Future: add LRU eviction or max-size cap.

- **Thread safety**: `dict` operations in CPython are GIL-protected for simple get/set, but for correctness under the RWLock model, cache reads/writes should happen within the compression worker thread. Since only one worker runs at a time (single-thread executor), there's no contention on the cache.

- **Cross-branch reuse**: Cache key excludes `branch_id`, so parent and child branches compressing identical turn content get the same key. This is the intended optimization.

- **Cache invalidation**: There is none. If the LLM model changes or the prompt version changes, the `model` and `prompt_version` fields in the cache key handle this naturally — different model = different key.

- **Serialization of `CompressionPatch`**: `asdict(patch)` uses `dataclasses.asdict` which deep-converts to dicts/lists. This is correct for cache storage.

### Validation gate

```python
from agcompress_core.cache import build_compression_cache_key, InMemoryCompressionCache
from agcompress_core.types import Message, CompressionPatch

turns = [Message(id="1", branch_id="b", role="user", content="hello")]
k1 = build_compression_cache_key(old_turns=turns, mode="light", model="m", prompt_version="v1", relevance_threshold=0.45)
k2 = build_compression_cache_key(old_turns=turns, mode="light", model="m", prompt_version="v1", relevance_threshold=0.45)
assert k1 == k2  # Deterministic

k3 = build_compression_cache_key(old_turns=turns, mode="aggressive", model="m", prompt_version="v1", relevance_threshold=0.45)
assert k1 != k3  # Different mode

cache = InMemoryCompressionCache()
assert cache.get(k1) is None
patch = CompressionPatch(branch_id="b", facts=["f"], summary="s", relevance={}, compressed_turn_ids=[], mode="light")
cache.put(k1, patch)
assert cache.get(k1) is not None
```

---

## Step 11: Ollama Client

### What to do

Create `src/agcompress_core/ollama_client.py`:

1. **`OllamaClient`** class:
   - Constructor takes `MemoryConfig`.
   - **`generate(prompt: str) -> str`**:
     - POST to `config.ollama_url` with `{"model": ..., "prompt": ..., "stream": false}`.
     - Uses `urllib.request` (stdlib, no external deps).
     - Sets `Content-Type: application/json`.
     - Uses `config.ollama_timeout_seconds` as timeout.
     - Returns `response["response"]` field from Ollama's JSON response.

### Edge cases

- **Ollama not running**: `urllib.request.urlopen` raises `urllib.error.URLError` (connection refused). The compressor worker catches all exceptions and records a failure. No crash.

- **Ollama returns non-JSON**: `json.loads(raw)` raises `JSONDecodeError`. Caught by the worker exception handler. Failure recorded.

- **Ollama returns JSON without `"response"` key**: `data.get("response", "")` returns empty string. The compressor receives empty string, `parse_json_with_repair` raises `ValueError("No JSON object found")`. Failure recorded.

- **Timeout**: `urlopen(..., timeout=45)` raises `socket.timeout` which is a subclass of `OSError`. Caught by the worker's `except Exception`. Failure recorded.

- **Very large response**: Ollama could return a huge response if the model hallucinates. `resp.read()` loads it all into memory. For small compression models (3B params), responses are typically <1KB. Not a concern for v1.

- **Ollama model not found**: Ollama returns HTTP 404 or an error JSON. `urlopen` raises `HTTPError` for non-2xx status codes. Caught as exception.

- **Network interruption mid-response**: `resp.read()` raises `IncompleteRead` or similar. Caught as exception.

- **HTTPS/SSL issues**: The default Ollama URL is HTTP localhost. If user configures HTTPS with self-signed certs, `urlopen` will reject it. This is a user configuration issue, not a library concern.

- **Concurrent calls**: The `OllamaClient` is stateless (reads config, makes HTTP call). Safe for concurrent use, though our design only ever makes one call at a time (single-worker executor).

### Validation gate

```python
# This test requires Ollama running - mark as integration test
from agcompress_core.ollama_client import OllamaClient
from agcompress_core.config import MemoryConfig

# Unit test: just instantiation
client = OllamaClient(MemoryConfig())
assert client._cfg.ollama_model == "qwen2.5:3b-instruct"

# Integration test (skip if ollama not available):
# response = client.generate("Say hello in JSON format")
# assert isinstance(response, str)
```

---

## Step 12: Compressor (Single-Pass)

### What to do

Create `src/agcompress_core/compressor.py`:

1. **`clamp01(value: float) -> float`**: Clamp to [0.0, 1.0].

2. **`_ids_to_compress(old_turns, relevance, threshold) -> list[str]`**:
   - For each index in `relevance` dict, if the score < threshold, add that turn's ID to the compressed list.
   - Invalid indices (non-integer, out of range) are silently skipped.

3. **`run_single_pass_compression(...) -> CompressionPatch`**:
   - Accepts: `branch_id`, `current_query`, `old_turns`, `mode`, `relevance_threshold`, `generate_fn` (callable).
   - Builds prompt via `build_single_pass_prompt`.
   - Calls `generate_fn(prompt)` to get raw LLM output.
   - Parses via `parse_json_with_repair(raw)`.
   - Extracts and validates fields:
     - `relevance`: dict of str->float, clamped to [0, 1].
     - `facts`: list of non-empty trimmed strings (fallback only).
     - `fact_candidates`: structured list of objects:
       - `op` (`create|update|retract`)
       - `type`, `entity`, `attribute`, `value`, `qualifiers`
     - `summary`: string, defaults to placeholder if empty.
   - Computes `compressed_turn_ids` from relevance scores below threshold.
   - Returns `CompressionPatch`.

### Edge cases

- **LLM returns unexpected JSON structure**: e.g., `{"result": {"relevance": ...}}` (nested). `data.get("relevance", {})` returns `{}`. No relevance scores, no turns compressed. Facts/candidates/summary may also be missing. The patch will have empty candidates, placeholder summary, and no compressed turns. This is a degraded but safe result.

- **LLM returns relevance scores > 1.0 or < 0.0**: `clamp01` handles this. `1.5` -> `1.0`, `-0.3` -> `0.0`.

- **LLM returns relevance with non-numeric values**: e.g., `{"0": "high"}`. `float("high")` raises `ValueError`. This would crash. **Fix needed**: wrap `float(v)` in try/except and skip invalid entries:
  ```python
  relevance = {}
  for k, v in relevance_raw.items():
      try:
          relevance[str(k)] = clamp01(float(v))
      except (ValueError, TypeError):
          continue
  ```

- **LLM returns facts that are not strings**: e.g., `{"facts": [1, null, {"nested": true}]}`. `str(x).strip()` handles int/None/dict by converting to string. `str(None) = "None"`, `str({"nested": True}) = "{'nested': True}"`. These are garbage facts but won't crash. The `if str(x).strip()` filter catches empty strings but not garbage. Acceptable for v1 — the LLM rarely produces non-string facts.

- **Empty `old_turns` list**: `build_single_pass_prompt` produces a prompt with no indexed turns. The LLM should return empty relevance/facts. The compressor handles this.

- **`generate_fn` raises exception**: The exception propagates up to the caller (`engine.py` worker function) which catches it. The compressor itself does not handle exceptions — it's a pure function.

- **`generate_fn` returns empty string**: `parse_json_with_repair("")` raises `ValueError`. Propagates as exception.

- **Index out of bounds**: If LLM returns `{"99": 0.5}` but only 3 turns exist, `_ids_to_compress` checks `0 <= idx < len(old_turns)` and skips index 99. Correct.

- **Negative index in relevance**: `{"−1": 0.5}` — `int("-1")` succeeds, but `-1 >= 0` fails, so it's skipped. Correct.

### Validation gate

```python
from agcompress_core.compressor import run_single_pass_compression, clamp01, _ids_to_compress
from agcompress_core.types import Message

assert clamp01(1.5) == 1.0
assert clamp01(-0.3) == 0.0
assert clamp01(0.5) == 0.5

turns = [Message(id="a", branch_id="b", role="user", content="x")]
assert _ids_to_compress(turns, {"0": 0.1}, threshold=0.45) == ["a"]
assert _ids_to_compress(turns, {"0": 0.9}, threshold=0.45) == []
assert _ids_to_compress(turns, {"99": 0.1}, threshold=0.45) == []

# Full compression with mock generate
def mock_gen(prompt):
    return '{"relevance": {"0": 0.2}, "facts": ["test fact"], "fact_candidates": [{"op":"update","type":"goal","entity":"main","attribute":"goal","value":"Ship prototype","qualifiers":""}], "summary": "test summary"}'

patch = run_single_pass_compression(
    branch_id="b", current_query="test", old_turns=turns,
    mode="light", relevance_threshold=0.45, generate_fn=mock_gen,
)
assert patch.facts == ["test fact"]
assert patch.summary == "test summary"
assert patch.compressed_turn_ids == ["a"]
```

---

## Step 12.5: Temporal Resolver (Deterministic)

### What to do

Create `src/agcompress_core/resolver.py`:

1. Canonicalize extracted attributes via alias map.
2. Compute deterministic `slot_key` from `type/entity/attribute/qualifiers`.
3. Implement `apply_fact_candidate(memory, candidate, source_turn_ids)`:
   - append `EvidenceRecord`
   - apply `create/update/retract/supersede` to `FactSlot`
   - append `StateChangeEvent`
   - keep prior values superseded/retracted (history), not active in prompt truth

### Edge cases

- Ambiguous candidate target: if key cannot be resolved uniquely, write evidence and skip slot mutation (`needs_resolution` event in future enhancement).
- Duplicate update with same value: treat as idempotent no-op update (still allowed to append evidence).
- Retraction of unknown slot: no active mutation; keep evidence for traceability.

### Validation gate

```python
from agcompress_core.resolver import apply_fact_candidate
from agcompress_core.types import MemoryState

mem = MemoryState(branch_id="b")
apply_fact_candidate(mem, {"op":"create","type":"goal","entity":"main","attribute":"goal","value":"Launch MVP","qualifiers":""}, ["1"])
apply_fact_candidate(mem, {"op":"update","type":"goal","entity":"main","attribute":"goal","value":"Ship prototype","qualifiers":""}, ["2"])
assert mem.slots["goal:main:goal:"].value == "Ship prototype"
```

---

## Step 12.6: Signal Collection (Drift Detection)

### What to do

Create `src/agcompress_core/signals.py`:

1. Define run-level signal input contract (`RunSignalInput`) with:
   - branch/run ids
   - upsert/supersede/retract counts
   - active slot count + slot flip count
   - raw/compressed token counts
   - memory injected/useful counts
   - optional `shadow_rebase_diff`
2. Define derived sample contract (`DriftSample`) and decision contract (`DriftDecision`).
3. Implement `DriftSignalCollector`:
   - bounded per-branch window (`signal_window_runs`)
   - per-signal streak counters
   - `record_and_decide(input) -> DriftDecision`
4. Wire thresholds from `MemoryConfig`:
   - `signal_correction_rate_threshold`
   - `signal_slot_flip_rate_threshold`
   - `signal_efficiency_drop_threshold`
   - `signal_shadow_diff_threshold`
   - `signal_trigger_streak`
5. On threshold breach, enqueue full rebase compression for the branch (start -> present); never block context/send path.

### Signal formulas

1. `correction_rate = (supersedes + retracts) / max(upserts, 1)`
2. `slot_flip_rate = slot_flips / max(active_slots, 1)`
3. `compression_efficiency = compressed_tokens / max(raw_tokens, 1)` (higher is worse)
4. `context_utility_rate = memory_items_useful / max(memory_items_injected, 1)`
5. `shadow_rebase_diff` from dry-run rebuild delta (if enabled)

### Edge cases

- Missing metrics from a run: treat unknown numeric values as zero, but do not crash.
- Division by zero: always guard with `max(denominator, 1)`.
- Bursty branches with few runs: no trigger until enough streak evidence exists.
- Signal module failure: fail-open (skip decision, keep compression running).
- Branch isolation: collector windows and streaks must be keyed by `branch_id`.
- Full rebase with concurrent new turns: execute on snapshot, merge atomically, then schedule follow-up incremental run if conversation advanced.

### Validation gate

```python
from agcompress_core.config import MemoryConfig
from agcompress_core.signals import DriftSignalCollector, RunSignalInput

cfg = MemoryConfig(signal_trigger_streak=3, signal_correction_rate_threshold=0.25)
collector = DriftSignalCollector(cfg)

decision = None
for i in range(3):
    decision = collector.record_and_decide(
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
assert decision is not None and decision.should_rebase
```

---

## Step 13: Engine State Management

### What to do

Create `src/agcompress_core/state.py` with:

1. **`BranchState`** dataclass:
   - `branch_id`, `conversation: List[Message]`, `memory: MemoryState` (auto-initialized), `pending_rerun: bool`, `latest_query: str`.

2. **`EngineState`** class:
   - `branches: Dict[str, BranchState]`, `lock: RWLock`.

3. **State mutation methods** (all acquire appropriate locks):

   a. **`add_turn(branch_id, turn)`** [write lock]:
      - Get or create branch.
      - Increment `conversation_revision`.
      - Set `turn.sequence_no` to new revision.
      - Append turn to conversation.
      - Set `dirty = True`.

   b. **`snapshot_for_context(branch_id)`** [read lock]:
      - Return `(list(conversation), deepcopy(memory))` for the branch.
      - If branch doesn't exist, return empty defaults.

   c. **`fork_branch(parent_id, child_id, fork_at_revision=None)`** [write lock]:
      - Validate child doesn't already exist.
      - Phase 1: only supports forking at latest revision.
      - Deep copy parent state.
      - Reassign `branch_id` on all nested objects (conversation messages, facts, summaries, scores, slots, evidence, changelog).
      - Reset child's in-flight state (`in_flight=False`, `last_run_id=None`).
      - Compute child's dirty flag.

   d. **`prepare_run(...)`** [write lock]:
      - If already `in_flight`, set `pending_rerun = True` and return `None`.
      - Select old turns (based on mode: light = oldest N, aggressive = all non-recent).
      - If no candidates, return `None`.
      - Set `in_flight = True`, generate `run_id`.
      - Return `CompressionRunPlan` with snapshot of what to compress.

   e. **`record_failure(branch_id, run_id)`** [write lock]:
      - Validate `run_id` matches current `last_run_id` (prevents stale failure reports).
      - Increment failures, clear `in_flight`, set `pending_rerun`.

   f. **`complete_run(plan, patch, duration_ms)`** [write lock]:
      - Validate `run_id` matches.
      - Check for incompatible state (wrong branch_id or memory revision changed).
      - On incompatible: clear `in_flight`, set `pending_rerun`, return `(False, True, query)`.
      - On compatible:
        - Resolve structured `patch.fact_candidates` through deterministic resolver.
        - Append `EvidenceRecord` + `StateChangeEvent` entries.
        - Update/supersede active `FactSlot` values (no contradictory active truth).
        - Map fallback `patch.facts` through resolver as generic `fact.note` candidates.
        - Append new `MemorySummary`.
        - Extend `compressed_turn_ids`.
        - Increment `revision`.
        - Update `compressed_through_revision`.
        - Update timing metadata.
        - Compute `dirty` flag and `should_rerun`.
        - Return `(True, should_rerun, query)`.

### Edge cases

- **Race between `add_turn` and `snapshot_for_context`**: The RWLock prevents this. `add_turn` holds write lock; `snapshot` holds read lock. They cannot overlap.

- **Race between `complete_run` and `add_turn`**: Both need write lock. They're serialized. If `add_turn` runs first, `conversation_revision` increases. When `complete_run` runs, it sees `dirty = True` because `conversation_revision > compressed_through_revision`. It correctly sets `should_rerun = True`.

- **Stale `complete_run` after another run started**: If run A completes but run B has already been prepared (meaning `last_run_id` changed), run A's `complete_run` sees `last_run_id != plan.run_id` and returns `(False, ...)`. Run A's result is silently discarded. Correct.

- **`prepare_run` with `recent_n = 0`**: All turns are candidates. The `if len(conversation) > recent_n` check: `len > 0` is true if any turns exist. `candidates = conversation[:-0]` — **BUG**: `list[:-0]` returns empty list in Python! Fix:
  ```python
  candidates = conversation[:-recent_n] if recent_n > 0 else list(conversation)
  ```
  **This is critical to fix in implementation.**

- **`prepare_run` with fewer turns than `recent_n`**: `candidates = []`. Returns `None`. No compression. Correct.

- **`fork_branch` when parent has in-flight compression**: Child gets `in_flight = False`. Parent's in-flight run continues normally. When it completes, it only affects parent (branch_id match). Child is isolated. Correct.

- **`fork_branch` to existing child_id**: Raises `ValueError`. Correct — prevents accidental overwrite.

- **`complete_run` with empty candidates**: If no `fact_candidates` are produced, resolver may apply only fallback facts (or none). Context truth remains stable because active slots are unchanged.

- **Multiple rapid `add_turn` calls**: Each increments `conversation_revision` by 1. `sequence_no` increases monotonically. If two turns arrive "simultaneously", they're serialized by the write lock. Order is determined by which thread acquires the lock first. In single-threaded host code (typical), order is deterministic.

- **`record_failure` called multiple times for same run**: First call: `last_run_id` matches, failure recorded, `in_flight = False`. Second call: `last_run_id` still matches (wasn't changed), but `in_flight` is already false. Failures increment again. This is a double-count bug. **Fix**: clear `last_run_id` after recording failure, or check `in_flight` flag:
  ```python
  if not b.memory.meta.in_flight or b.memory.meta.last_run_id != run_id:
      return (False, b.latest_query)
  ```

- **Deep copy cost**: `deepcopy(memory)` on a branch with many slots/evidence/summaries could be slow. For v1, this is fine. Future optimization: immutable structures or granular snapshots.

### Validation gate

```python
from agcompress_core.state import EngineState
from agcompress_core.types import Message, CompressionPatch

state = EngineState()

# Add turns
state.add_turn("main", Message(id="1", branch_id="main", role="user", content="hello"))
conv, mem = state.snapshot_for_context("main")
assert len(conv) == 1
assert conv[0].sequence_no == 1

# Fork
state.fork_branch("main", "child")
conv_c, mem_c = state.snapshot_for_context("child")
assert len(conv_c) == 1
assert conv_c[0].branch_id == "child"

# Isolation
state.add_turn("main", Message(id="2", branch_id="main", role="user", content="world"))
conv_m, _ = state.snapshot_for_context("main")
conv_c, _ = state.snapshot_for_context("child")
assert len(conv_m) == 2
assert len(conv_c) == 1  # child not affected
```

---

## Step 14: Memory Engine (Orchestrator)

### What to do

Create `src/agcompress_core/engine.py`:

1. **`MemoryEngine`** class:
   - Constructor: takes optional `MemoryConfig`, creates `EngineState`, `ThreadPoolExecutor(max_workers=1)`, `OllamaClient`, `InMemoryCompressionCache`.
   - Single worker thread ensures only one compression runs at a time globally (across all branches).

2. **Public API methods**:

   a. **`add_turn(branch_id, role, content) -> Message`**:
      - Creates `Message` with UUID id and given branch_id.
      - Delegates to `state.add_turn`.

   b. **`on_assistant_final(branch_id, assistant_text, current_query)`**:
      - Convenience: `add_turn` + `maybe_compress_async`.

   c. **`get_context(branch_id, current_query) -> ContextPayload`**:
      - Snapshots state, applies config overrides (recent_window, threshold), calls `assemble_context`.

   d. **`fork_branch(parent_id, child_id, fork_at_revision=None)`**:
      - Delegates to `state.fork_branch`.

   e. **`maybe_compress_async(branch_id, current_query)`**:
      - If compression disabled, return.
      - Decide mode via `_decide_mode`.
      - If mode is `"none"`, return.
      - Call `state.prepare_run` to get a plan (or None if in-flight).
      - If plan is None, return.
      - Submit worker function to executor.

   f. **`close()`**:
      - Shuts down executor.

3. **Private methods**:

   a. **`_decide_mode(branch_id) -> CompressionMode`**:
      - Snapshot conversation, estimate tokens, compute ratio.
      - `< light_trigger_ratio` -> `"none"`
      - `< aggressive_trigger_ratio` -> `"light"`
      - else -> `"aggressive"`

   b. **Worker function** (closure submitted to executor):
      - Build cache key.
      - Check cache for existing result.
      - If cache miss: call `run_single_pass_compression` with `self._ollama.generate`.
      - If cache hit: reconstruct `CompressionPatch` from cached dict.
      - Put result in cache (if miss).
      - Call `state.complete_run` with result.
      - If `should_rerun` and config allows: recursively call `maybe_compress_async` with latest query.
      - On exception: call `state.record_failure`, optionally schedule rerun.

### Edge cases

- **`maybe_compress_async` called while worker is busy**: `prepare_run` returns `None` (because `in_flight = True`), sets `pending_rerun = True`. When current run completes, `should_rerun` is True, triggering a new `maybe_compress_async` call from within the worker. This correctly coalesces burst traffic.

- **Recursive `maybe_compress_async` from worker thread**: The worker calls `maybe_compress_async` which calls `executor.submit`. Since `max_workers=1`, the new task is queued and runs after the current worker function returns. No deadlock because the submission is non-blocking. The recursive call is really "submit next job" not "block until next job".

- **Worker exception not caught**: The `except Exception` block catches everything including `KeyboardInterrupt`? No — `KeyboardInterrupt` is a `BaseException`, not `Exception`. This is correct — we don't want to swallow keyboard interrupts. The `ThreadPoolExecutor` handles them by propagating to the main thread.

- **`close()` called while worker is running**: `shutdown(wait=False, cancel_futures=True)` attempts to cancel queued futures and returns immediately. The running worker may still complete. This is acceptable for cleanup.

- **Engine used after `close()`**: `executor.submit` raises `RuntimeError("cannot schedule new futures after shutdown")`. The engine should document that `close()` is terminal. Consider adding a `_closed` flag and checking it.

- **Memory leak from `_jobs` dict**: `_jobs[plan.branch_id] = future` — this only stores one future per branch (latest). Old futures are replaced. The `Future` objects are garbage-collected when no longer referenced. No leak.

- **Cache interaction with concurrent branches**: Cache is shared across branches. Two branches compressing identical content simultaneously: first one writes to cache, second one might read from cache if it starts after the first completes. If they run concurrently (they can't — single worker), the second would recompute. With single worker, the second always runs after the first, so cache is always available. Optimal.

- **`_decide_mode` uses current snapshot, not plan snapshot**: Between `_decide_mode` and `prepare_run`, a new turn could arrive (in theory, from another thread). The mode might be slightly stale. This is acceptable — the mode is a heuristic, and the worst case is a "light" compression when "aggressive" would be better. The next rerun will correct it.

- **Token ratio exactly at boundary**: If ratio is exactly 0.60, is it "none" or "light"? The code uses `< 0.60` for "none". So 0.60 exactly triggers "light". This matches the spec (`60-79%` = light).

- **No old turns to compress**: `prepare_run` returns `None` when candidates are empty. This happens when all turns are in the recent window. `maybe_compress_async` exits early. Correct.

- **Ollama returns valid but useless result**: e.g., `{"relevance": {}, "facts": [], "fact_candidates": [], "summary": ""}`. This produces no temporal updates and no compressed turns. `complete_run` may still update summary metadata but active slots remain unchanged. Safe degraded behavior.

### Validation gate

```python
from agcompress_core import MemoryEngine, MemoryConfig

# Basic lifecycle
engine = MemoryEngine(MemoryConfig(model_context_window=999999))
engine.add_turn("main", "user", "hello")
engine.add_turn("main", "assistant", "hi there")

ctx = engine.get_context("main", "hello")
assert len(ctx.messages) == 2
assert ctx.branch_id == "main"

# Mode decision
assert engine._decide_mode("main") == "none"  # small conversation

engine.close()
```

---

## Step 15: Full Test Suite

### Test files to create

Each test file should be self-contained with clear arrange/act/assert structure.

#### `tests/test_scoring.py`

1. **`test_score_turns_returns_correct_count`**: N turns in -> N scores out.
2. **`test_empty_query_gives_zero_overlap`**: All overlap scores are 0.
3. **`test_high_overlap_query`**: Query with exact words from a turn -> high overlap.
4. **`test_recency_decay`**: Older turns have lower recency scores.
5. **`test_stopwords_filtered`**: Query of only stopwords -> empty token set -> zero overlap.
6. **`test_single_char_tokens_filtered`**: Tokens like `"a"`, `"I"` are excluded.
7. **`test_deterministic_output`**: Same inputs -> same scores (run twice, compare).
8. **`test_empty_turns_list`**: Returns empty list.

#### `tests/test_assembler.py`

1. **`test_recent_window_always_kept`**: Last N turns are always in output regardless of scores.
2. **`test_empty_history`**: Returns empty messages, 0 tokens.
3. **`test_history_shorter_than_window`**: All turns kept, no scoring.
4. **`test_middle_turns_filtered_by_threshold`**: Low-relevance middle turns excluded.
5. **`test_memory_appendix_with_active_slots`**: Active slots appear in `system_appendix`.
6. **`test_memory_appendix_without_active_slots`**: "(none)" placeholder appears.
7. **`test_chronological_order_preserved`**: Output messages are in timestamp order.
8. **`test_token_ratio_calculated_correctly`**: `token_estimate / model_context_window`.

#### `tests/test_trigger_policy.py`

1. **`test_no_compression_below_threshold`**: Small conversation -> "none".
2. **`test_light_compression_in_middle_band`**: 60-79% ratio -> "light".
3. **`test_aggressive_compression_above_threshold`**: >=80% ratio -> "aggressive".
4. **`test_boundary_at_60_percent`**: Exactly 60% -> "light" (not "none").
5. **`test_boundary_at_80_percent`**: Exactly 80% -> "aggressive" (not "light").

#### `tests/test_json_repair.py`

1. **`test_valid_json_passthrough`**: No repair needed.
2. **`test_trailing_comma_repair`**: `{"a": 1,}` -> valid.
3. **`test_unquoted_keys_repair`**: `{key: "val"}` -> valid.
4. **`test_markdown_wrapper_stripped`**: `` ```json{...}``` `` -> valid.
5. **`test_prose_wrapper_stripped`**: `"Here is: {...} done"` -> valid.
6. **`test_empty_input_raises`**: `""` -> ValueError.
7. **`test_no_json_raises`**: `"just text"` -> ValueError.
8. **`test_nested_braces_in_strings`**: `{"s": "use {x}"}` -> valid.

#### `tests/test_revision_atomicity.py`

1. **`test_progressive_commit_when_conversation_advances`**: Run completes after new turns added -> merged + should_rerun.
2. **`test_stale_run_rejected`**: Run ID doesn't match -> not merged.
3. **`test_incompatible_branch_rejected`**: Patch branch_id != plan branch_id -> not merged.
4. **`test_revision_increments_on_successful_merge`**: Revision goes from 0 to 1.
5. **`test_concurrent_prepare_run_returns_none`**: Second prepare while in-flight returns None.
6. **`test_failure_recording`**: After failure, `in_flight = False`, `failures` incremented.

#### `tests/test_temporal_supersession.py`

1. **`test_goal_update_supersedes_previous_active_slot`**: update replaces active goal value.
2. **`test_retract_marks_slot_inactive`**: retract removes slot from active truth.
3. **`test_evidence_log_preserved`**: prior claims remain in evidence log.
4. **`test_change_log_has_supersede_event`**: supersede operation recorded.

#### `tests/test_branch_isolation.py`

1. **`test_branches_have_separate_conversations`**: Messages in branch-a don't appear in branch-b.
2. **`test_branches_have_separate_memory`**: Compression in branch-a doesn't affect branch-b.
3. **`test_nonexistent_branch_returns_defaults`**: Empty conversation, default memory.

#### `tests/test_burst_coalescing.py`

1. **`test_one_inflight_per_branch`**: Second compress request while first is running -> pending_rerun.
2. **`test_rerun_scheduled_after_completion`**: Completed run with dirty state triggers rerun.
3. **`test_rapid_messages_coalesce`**: Many messages during compression -> single rerun at end.

#### `tests/test_fork_copy_on_write.py`

1. **`test_fork_creates_snapshot`**: Child has parent's history at fork point.
2. **`test_fork_isolated_after_snapshot`**: Parent changes don't affect child.
3. **`test_child_changes_dont_affect_parent`**: Child changes don't affect parent.
4. **`test_fork_existing_branch_raises`**: Duplicate child_id -> ValueError.
5. **`test_fork_resets_inflight_state`**: Child starts with `in_flight = False`.

#### `tests/test_compression_cache_reuse.py`

1. **`test_cache_hit_avoids_llm_call`**: Same turns + config -> only 1 LLM call.
2. **`test_different_turns_miss_cache`**: Different content -> separate LLM calls.
3. **`test_cross_branch_cache_reuse`**: Parent and child with same turns share cache.
4. **`test_cache_disabled_always_calls_llm`**: `enable_result_cache=False` -> always calls.

#### `tests/test_signal_collection.py` (new)

1. **`test_signal_window_is_branch_scoped`**: Branch A and B keep separate windows/streaks.
2. **`test_correction_rate_breach_streak_triggers_rebase_intent`**: Rebase is triggered only after configured consecutive breaches.
3. **`test_non_breach_resets_streak`**: A healthy run resets breach streak for that signal.
4. **`test_shadow_diff_optional`**: `None` shadow diff does not crash or trigger false positives.
5. **`test_fail_open_on_bad_input`**: Invalid/missing metrics are sanitized; collector never raises on hot path.

#### `tests/test_compressor.py` (new, not in original plan)

1. **`test_valid_llm_output_parsed`**: Mock generate returns valid JSON -> correct patch.
2. **`test_clamping_relevance_scores`**: Scores > 1.0 clamped, < 0.0 clamped.
3. **`test_empty_summary_gets_placeholder`**: LLM returns `"summary": ""` -> placeholder text.
4. **`test_invalid_relevance_index_skipped`**: Index "99" with only 2 turns -> ignored.
5. **`test_generate_fn_exception_propagates`**: Exception from generate_fn is not caught.

#### `tests/test_engine_integration.py` (new, end-to-end with mock Ollama)

1. **`test_full_lifecycle_with_mock_ollama`**: add turns, get context, compress, verify memory updated.
2. **`test_compression_does_not_block_get_context`**: get_context returns immediately even during compression.
3. **`test_engine_handles_ollama_failure_gracefully`**: Mock Ollama raises -> failure recorded, no crash.
4. **`test_on_assistant_final_convenience`**: Calls add_turn + maybe_compress.

### Edge cases in tests

- **Timing-dependent tests**: `test_burst_coalescing` and similar tests that involve threading should use synchronization primitives (events, barriers) rather than `time.sleep()` for reliability. A `time.sleep(0.05)` might be too short on slow CI. Use `Future.result(timeout=5)` instead.

- **Test isolation**: Each test should create its own `MemoryEngine` or `EngineState`. No shared mutable state between tests.

- **Mock Ollama**: Use a simple lambda `lambda prompt: '{"relevance":{...},"facts":[...],"summary":"..."}'` rather than mocking HTTP. This tests the compression logic without network dependency.

### Validation gate

```bash
cd agcompress-core
pytest -v
# All tests pass
# No warnings about unclosed threads
```

---

## Step 16: Package Polish & README

### What to do

1. **Update `__init__.py`** to export the public API:
   ```python
   from .config import MemoryConfig
   from .engine import MemoryEngine
   from .types import Message, MemoryState, CompressionMode, ContextPayload
   ```

2. **Write `README.md`** with:
   - Project description (1 paragraph).
   - Installation: `pip install agcompress-core` (or `pip install -e .` for dev).
   - Quick start code example (the integration contract from the plan).
   - Configuration reference table.
   - Architecture overview (1 paragraph + link to plan docs).

3. **Run final quality checks**:
   ```bash
   ruff check src/ tests/
   mypy src/agcompress_core/
   pytest -v --tb=short
   ```

4. **Verify editable install**:
   ```bash
   pip install -e ".[dev]"
   python -c "from agcompress_core import MemoryEngine, MemoryConfig; print('OK')"
   ```

### Edge cases

- **Circular imports**: The `__init__.py` imports from `engine.py`, which imports from everything else. Ensure no module imports from `__init__.py` (which would create a cycle). All internal imports should be from specific modules, not from the package.

- **`__all__` enforcement**: Define `__all__` in `__init__.py` to control what `from agcompress_core import *` exposes. This prevents leaking internal modules.

- **Type checking with mypy**: `dataclass(slots=True)` is well-supported in mypy 1.0+. `Literal` types require `from __future__ import annotations` or Python 3.10+. Verify mypy passes cleanly.

---

## Critical Implementation Notes (Cross-Cutting)

### 1. The `recent_n = 0` slicing bug

Throughout the codebase, `list[:-0]` returns `[]` in Python, not the full list. Every place that does `conversation[:-recent_n]` must guard:

```python
candidates = conversation[:-recent_n] if recent_n > 0 else list(conversation)
```

Affected files: `assembler.py` (line splitting recent/middle), `state.py` (`prepare_run`).

### 2. Thread safety boundaries

- **Safe to call from any thread**: `add_turn`, `get_context`, `fork_branch`, `maybe_compress_async`.
- **Only called from worker thread**: `complete_run`, `record_failure` (via worker closure).
- **Never called concurrently with itself**: `complete_run` (single worker guarantees this).

### 3. Memory revision vs conversation revision

These are different counters:
- `conversation_revision`: increments on every `add_turn`. Tracks how many messages exist.
- `revision` (memory): increments on every successful `complete_run`. Tracks how many compression merges have happened.
- `compressed_through_revision`: the highest `sequence_no` that has been compressed. This is the "watermark" for progressive compression.

A run is compatible if `memory.revision` hasn't changed since the plan was created. Conversation revision CAN change (new messages arrived), and the run still commits safely.

### 4. Temporal truth and slot supersession

Raw extracted claims can accumulate, but prompt-facing truth must not.

Required behavior:

1. Resolver writes extracted claims to `EvidenceRecord` (append-only).
2. Resolver updates `FactSlot` by deterministic `slot_key`.
3. Old active slot values become superseded/retracted.
4. Assembler renders only active slot values in `MEMORY BANK`.

Result: historical evidence can grow, but contradictory values do not pollute context.

### 5. Summary accumulation concern

Summaries still append over time, but they are secondary to active slot truth. Context assembly should prioritize:

1. active slots
2. recent raw turns
3. summaries (trimmed if needed by token budget)

Future mitigation: merge consecutive summaries into rolling summaries and apply token-capped summary windows.

### 6. Error recovery philosophy

The engine follows a "degrade gracefully, never crash" philosophy:
- Ollama down? Skip compression. Context assembly still works.
- JSON parse fails? Record failure, skip this run. Try again later.
- Revision mismatch? Drop stale result. Schedule rerun.
- Worker crashes? Executor creates new thread for next job.
- Config invalid? Fail fast at construction time with assertion errors.

### 7. Crash Recovery Matrix (Mandatory)

Crash points and required behavior:

1. Before `add_turn` commit: no persisted change.
2. After `add_turn` commit, before trigger: dirty branch enqueued on startup.
3. During `prepare_run` before commit: no run persisted; normal dirty reconciliation.
4. After `prepare_run` commit, before worker start: stale lease expires; rerun scheduled.
5. During external LLM call: lease expiry marks failed; rerun.
6. After model output, before merge commit: rerun from latest snapshot.
7. During merge commit: rollback keeps previous consistent state.
8. After merge commit, before memory cleanup: startup reconstructs runtime scheduler.
9. During temporal supersession: slot/evidence/changelog must commit atomically.
10. During fork transaction: child snapshot fully committed or absent.
11. Parent in-flight during fork: late parent run blocked from child by `branch_id + run_id`.
12. During cache write: cache loss tolerated; recompute.
13. Duplicate completion attempt: idempotency via run guard.
14. Disk full / DB locked: fail transaction, preserve previous state, retry with backoff.
15. DB corruption: restore checkpoint and rebuild derived memory from raw turns.

Startup reconciler requirements:

1. Load branch metadata and in-flight run leases.
2. Expire orphaned/stale in-flight runs.
3. Recompute dirty boundary from revisions.
4. Enqueue one run per dirty/pending branch.
5. Rebuild caches lazily (never block context reads).

### 8. Signal Collection and Full Rebase Execution

Signal collection is mandatory for long-run quality protection:

1. Record drift signals on every successful compression run.
2. Evaluate branch-scoped thresholds with consecutive breach counters.
3. After streak threshold is met, enqueue full rebase compression from first turn to latest turn for that branch.
4. Full rebase execution must be non-blocking and must not delay `get_context(...)`.
5. Signal subsystem failure must degrade gracefully (skip signal, keep engine live).

---

## Implementation Order Summary

```
Step 1:  Scaffold          [no deps]
Step 2:  types.py          [Step 1]
Step 3:  config.py         [Step 2]
Step 4:  rwlock.py         [Step 1]
Step 5:  token_estimator   [Step 2]
Step 6:  scoring.py        [Step 2, 5]
Step 7:  assembler.py      [Step 2, 5, 6]
Step 8:  prompt.py         [Step 2]
Step 9:  json_repair.py    [Step 1]
Step 10: cache.py          [Step 2]
Step 11: ollama_client.py  [Step 3]
Step 12: compressor.py     [Step 2, 8, 9]
Step 12.5: resolver.py     [Step 2, 12]
Step 12.6: signals.py      [Steps 3, 12.5]
Step 13: state.py          [Step 2, 3, 4, 12.5, 12.6]
Step 14: engine.py         [Steps 2-13]
Step 15: tests/            [Step 14]
Step 16: polish            [Step 15]
```

Steps 4-12 can be parallelized (they depend on Steps 1-3 but not on each other). Step 12.5 depends on 2 + 12. Step 12.6 depends on 3 + 12.5. Step 13 depends on 2, 3, 4, 12.5, 12.6. Step 14 depends on everything. Step 15 depends on 14. Step 16 depends on 15.

---

## Definition of Done

- [ ] `pip install -e ".[dev]"` succeeds
- [ ] `python -c "from agcompress_core import MemoryEngine"` succeeds
- [ ] `pytest -v` passes all tests (target: 40+ test cases)
- [ ] `ruff check src/ tests/` has 0 errors
- [ ] `mypy src/agcompress_core/` has 0 errors
- [ ] `MemoryEngine.get_context()` works without Ollama
- [ ] `maybe_compress_async()` never blocks the calling thread
- [ ] Branch isolation verified (cross-branch contamination impossible)
- [ ] Fork creates independent copy (parent/child isolated)
- [ ] Cache reuse verified across branches
- [ ] Burst coalescing verified (max 1 in-flight per branch)
- [ ] Progressive commit verified (safe merge when conversation advances)
- [ ] JSON repair handles common LLM output quirks
- [ ] Failure recovery verified (Ollama down -> no crash, degraded but functional)
- [ ] Crash startup reconciler verified (stale leases recovered, dirty branches auto-rerun)
- [ ] Temporal supersession remains consistent across crash/restart boundaries
- [ ] Signal collection windows are branch-scoped and deterministic
- [ ] Full rebase (start -> present) triggers only after configured consecutive drift breaches
