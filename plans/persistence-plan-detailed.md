# AgCompress Persistence Plan (Detailed)

## 1. Goals

This plan defines a local persistence layer for `agcompress-core` that guarantees:

1. Crash-safe state transitions.
2. Deterministic temporal truth (`latest wins` for active slots).
3. Branch isolation (`branch_id` scoped data).
4. Fast context reads for send path.
5. Replay/rebuild ability from raw turns.

This plan is designed for beta quality and explicitly supports your context precedence:

`latest raw window > active slots > compressed summary`

---

## 2. Storage Engine Choice

Use **SQLite** with **WAL mode**.

Why:

1. Local-first, zero external dependency.
2. Transactional guarantees for atomic merges.
3. Good read/write concurrency for one writer + many readers.
4. Easy schema migration and backup.

Required pragmas:

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;
```

If you prioritize maximum durability over latency, use `synchronous = FULL`.

---

## 3. Data Model (Hybrid)

Use two layers:

1. **Append-only event/log layer** for recovery/audit.
2. **Materialized state layer** for fast reads.

### 3.1 Core tables

```sql
CREATE TABLE branches (
  branch_id TEXT PRIMARY KEY,
  parent_branch_id TEXT,
  fork_revision INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  FOREIGN KEY(parent_branch_id) REFERENCES branches(branch_id)
);

CREATE TABLE branch_meta (
  branch_id TEXT PRIMARY KEY,
  conversation_revision INTEGER NOT NULL DEFAULT 0,
  compressed_through_revision INTEGER NOT NULL DEFAULT 0,
  memory_revision INTEGER NOT NULL DEFAULT 0,
  dirty INTEGER NOT NULL DEFAULT 0,
  in_flight INTEGER NOT NULL DEFAULT 0,
  last_run_id TEXT,
  last_mode TEXT,
  last_run_at TEXT,
  last_duration_ms INTEGER,
  failures INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL,
  FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
);

CREATE TABLE turns (
  branch_id TEXT NOT NULL,
  sequence_no INTEGER NOT NULL,
  turn_id TEXT NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY(branch_id, sequence_no),
  UNIQUE(branch_id, turn_id),
  FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
);
CREATE INDEX idx_turns_branch_seq_desc ON turns(branch_id, sequence_no DESC);

CREATE TABLE slot_state (
  branch_id TEXT NOT NULL,
  slot_key TEXT NOT NULL,
  value TEXT NOT NULL,
  value_type TEXT NOT NULL,
  status TEXT NOT NULL,
  version INTEGER NOT NULL,
  source_fact_id TEXT,
  source_sequence_no INTEGER,
  updated_at TEXT NOT NULL,
  PRIMARY KEY(branch_id, slot_key),
  FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
);
CREATE INDEX idx_slot_state_branch_status ON slot_state(branch_id, status);

CREATE TABLE memory_facts (
  fact_id TEXT PRIMARY KEY,
  branch_id TEXT NOT NULL,
  fact_key TEXT NOT NULL,
  text TEXT NOT NULL,
  status TEXT NOT NULL,
  superseded_by TEXT,
  source_turn_ids_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
);

CREATE TABLE evidence_log (
  evidence_id TEXT PRIMARY KEY,
  branch_id TEXT NOT NULL,
  slot_key TEXT NOT NULL,
  claim_text TEXT NOT NULL,
  source_turn_ids_json TEXT NOT NULL,
  source_sequence_no INTEGER,
  confidence REAL,
  extracted_at TEXT NOT NULL,
  FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
);
CREATE INDEX idx_evidence_branch_slot ON evidence_log(branch_id, slot_key, extracted_at);

CREATE TABLE change_log (
  event_id TEXT PRIMARY KEY,
  branch_id TEXT NOT NULL,
  slot_key TEXT NOT NULL,
  op TEXT NOT NULL,
  previous_value TEXT,
  new_value TEXT,
  source_evidence_id TEXT,
  source_sequence_no INTEGER,
  created_at TEXT NOT NULL,
  FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
);
CREATE INDEX idx_change_branch_slot ON change_log(branch_id, slot_key, created_at);

CREATE TABLE summaries (
  summary_id TEXT PRIMARY KEY,
  branch_id TEXT NOT NULL,
  text TEXT NOT NULL,
  source_from_revision INTEGER NOT NULL,
  source_to_revision INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
);
CREATE INDEX idx_summaries_branch_to_rev ON summaries(branch_id, source_to_revision DESC);
```

### 3.2 Run/lease tables

```sql
CREATE TABLE compression_runs (
  run_id TEXT PRIMARY KEY,
  branch_id TEXT NOT NULL,
  run_type TEXT NOT NULL, -- incremental | full_rebase
  mode TEXT NOT NULL,     -- light | aggressive
  base_memory_revision INTEGER NOT NULL,
  base_conversation_revision INTEGER NOT NULL,
  target_through_revision INTEGER NOT NULL,
  status TEXT NOT NULL,   -- prepared | running | committed | failed | stale
  error TEXT,
  started_at TEXT,
  finished_at TEXT,
  duration_ms INTEGER,
  FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
);
CREATE INDEX idx_runs_branch_status ON compression_runs(branch_id, status);

CREATE TABLE run_leases (
  branch_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  lease_owner TEXT NOT NULL,
  lease_expires_at TEXT NOT NULL,
  heartbeat_at TEXT NOT NULL,
  FOREIGN KEY(branch_id) REFERENCES branches(branch_id),
  FOREIGN KEY(run_id) REFERENCES compression_runs(run_id)
);
```

### 3.3 Optional cache/checkpoint tables

```sql
CREATE TABLE compression_cache (
  cache_key TEXT PRIMARY KEY,
  model TEXT NOT NULL,
  prompt_version TEXT NOT NULL,
  patch_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE checkpoints (
  checkpoint_id TEXT PRIMARY KEY,
  branch_id TEXT NOT NULL,
  at_memory_revision INTEGER NOT NULL,
  slot_state_json TEXT NOT NULL,
  meta_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
);
```

---

## 4. Locking and Lease Model

A **lease** is time-limited ownership of merge rights for a branch.

Rules:

1. At most one active lease per branch.
2. Only lease owner `run_id` may commit.
3. Lease has TTL (for example 30s) + heartbeat.
4. If lease expires, run is considered orphaned/stale.

Recommended fields:

1. `lease_expires_at` (hard TTL).
2. `heartbeat_at` (liveness).
3. `lease_owner` (worker id/process id).

---

## 5. Transaction Protocols

### 5.1 `add_turn`

Single transaction:

1. Ensure branch rows exist (`branches`, `branch_meta`).
2. Increment `conversation_revision`.
3. Insert turn with new `sequence_no`.
4. Set `dirty = 1`.
5. Commit.

Properties:

1. No turn without matching revision advance.
2. Crash-safe: either both turn+revision exist, or none.

### 5.2 `prepare_run`

Single transaction:

1. Read `branch_meta`.
2. If `in_flight=1` and unexpired lease exists: set `pending_rerun` flag (in memory) and exit.
3. Insert `compression_runs(status='prepared')`.
4. Insert/replace `run_leases` with TTL.
5. Set `in_flight=1`, `last_run_id=run_id`.
6. Commit.

### 5.3 `commit_run` (incremental)

Single transaction with CAS checks:

1. Verify `run_id` equals lease owner.
2. Verify `memory_revision == base_memory_revision`.
3. Verify run status in (`prepared`,`running`).
4. Apply resolver outputs:
   - append `evidence_log`
   - append `change_log`
   - upsert `slot_state` (`latest sequence wins`)
   - append `memory_facts` with supersession metadata
5. Insert summary row.
6. Update `compressed_through_revision = max(old, target_through_revision)`.
7. Increment `memory_revision`.
8. Recompute `dirty = conversation_revision > compressed_through_revision`.
9. Mark run `committed`, clear lease, set `in_flight=0`.
10. Commit.

If CAS mismatch:

1. Mark run `stale`.
2. Clear lease/in_flight.
3. Keep `dirty=1`.

### 5.4 `commit_full_rebase`

Single transaction:

1. Verify lease + run CAS.
2. Build new derived state from raw turns `1..conversation_revision`.
3. Write rebuilt slot/fact/summary state to temp tables.
4. Swap temp -> live tables atomically.
5. Set `compressed_through_revision = conversation_revision`.
6. Increment `memory_revision`.
7. Mark run committed, clear lease.

If failure, rollback entire transaction.

---

## 6. Temporal Correctness Rules

1. Each claim carries `source_sequence_no`.
2. Resolver applies **latest sequence wins** for same `slot_key`.
3. Equal sequence tie-breaker: deterministic op precedence (`retract > update > create`).
4. Superseded values remain in logs but not active in `slot_state`.
5. Context builder must read only `slot_state.status='active'`.

---

## 7. Read Path (Low Latency)

### 7.1 `get_context`

Query order:

1. Fetch latest raw window by token budget from `turns` descending sequence.
2. Fetch active slots from `slot_state`.
3. Fetch recent summary slice from `summaries`.

Assembly precedence:

1. latest raw window
2. active slots
3. compressed summary

Conflict rule:

1. If raw latest contradicts active slot, raw latest wins for current request.
2. Queue lightweight repair update to slot state asynchronously.

### 7.2 Suggested indices for read path

1. `turns(branch_id, sequence_no DESC)`
2. `slot_state(branch_id, status)`
3. `summaries(branch_id, source_to_revision DESC)`

---

## 8. Fork and Branch Isolation

Fork transaction:

1. Create child branch row with `parent_branch_id` + `fork_revision`.
2. Copy turns up to fork revision.
3. Copy materialized memory rows with rewritten `branch_id`.
4. Clear child in-flight/lease state.
5. Commit.

Invariants:

1. Parent late run cannot write into child (`branch_id + run_id` guard).
2. No shared mutable rows between branches.
3. Cache reuse is allowed only at patch-data level, never by shared state pointers.

---

## 9. Crash Recovery (Automatic)

Startup reconciler:

1. Scan `run_leases` for expired leases.
2. Mark orphan runs `failed` or `stale`.
3. Clear `in_flight` for branches with stale leases.
4. Recompute `dirty` from revisions.
5. Enqueue at most one run per dirty branch.

Crash points handled:

1. Before `add_turn` commit: no-op.
2. After `add_turn` commit before scheduling: dirty replay fixes it.
3. During run prepare: no lease/run or rollback.
4. During model call: lease timeout -> rerun.
5. During merge: rollback keeps prior consistent state.
6. After merge commit before cleanup: reconciler rebuilds runtime queues.

---

## 10. Migrations and Versioning

Add schema version table:

```sql
CREATE TABLE schema_version (
  version INTEGER PRIMARY KEY,
  applied_at TEXT NOT NULL
);
```

Policy:

1. Forward-only migrations with numbered SQL files (`migrations/001_*.sql`).
2. Each migration in its own transaction.
3. App refuses to start on unknown future version.
4. Add backup-before-migrate for beta safety.

---

## 11. Retention and Compaction

Retention policy:

1. Keep all raw turns by default in beta (max debuggability).
2. Keep full logs (`evidence_log`, `change_log`) for audit.
3. Periodically compact summaries (merge older summaries into larger epochs).
4. Optional pruning mode for non-beta profiles:
   - keep raw turns for last `N` revisions
   - keep checkpoints for long history recovery

---

## 12. Observability

Persist metrics per run:

1. `duration_ms`
2. `input_turn_count`
3. `patch_size`
4. `slot_updates`
5. `stale_conflict_count`
6. `parse_failures`

Quality telemetry:

1. stale leakage count
2. latest-truth correctness count
3. correction rate by slot type

---

## 13. Test Plan (Persistence-Specific)

### 13.1 Unit tests

1. `add_turn` atomicity.
2. CAS mismatch produces stale run and no partial writes.
3. Lease ownership enforced.
4. Latest sequence wins in slot update.

### 13.2 Integration tests

1. Crash during merge rollback.
2. Restart reconciler recovers orphan leases.
3. Branch fork isolation across concurrent parent runs.
4. Full rebase swap correctness.

### 13.3 Fault-injection tests

1. Simulate DB locked.
2. Simulate disk-full write failure.
3. Simulate process kill between prepare and run start.

---

## 14. Phased Rollout

### Phase A (must-have beta)

1. SQLite schema (`branches`, `branch_meta`, `turns`, `slot_state`, `evidence_log`, `change_log`, `summaries`, `compression_runs`, `run_leases`).
2. Transaction protocols for `add_turn`, `prepare_run`, `commit_run`.
3. Startup reconciler.

### Phase B

1. Full rebase transactional swap.
2. Persistent compression cache.
3. Checkpoints.

### Phase C

1. Retention controls.
2. Advanced migration tooling.
3. Export/import utilities.

---

## 15. Definition of Done

1. No partial state after crash/fault injection tests.
2. Startup auto-recovers stale in-flight runs.
3. Context read p95 remains low under concurrent background compression.
4. Branch isolation proven under fork + concurrent parent run completion.
5. Full rebase produces deterministic slot state from raw turns.
6. Temporal correctness gates pass (`latest truth` dominates, stale leakage bounded).

