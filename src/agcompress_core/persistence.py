from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Generator, Iterable, Literal, cast

from .types import (
    AliasMethod,
    AttributeAliasDecision,
    AttributeAliasEvent,
    CompressionMeta,
    CompressionPatch,
    CompressionRunPlan,
    EvidenceRecord,
    FactStatus,
    FactSlot,
    MemoryFact,
    MemoryState,
    MemorySummary,
    Message,
    Role,
    StateChangeEvent,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bool_to_int(value: bool) -> int:
    return 1 if value else 0


def _load_json_list(value: str | None) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(v) for v in parsed]


def _dump_json_list(values: Iterable[str]) -> str:
    return json.dumps([str(v) for v in values], ensure_ascii=True, separators=(",", ":"))


def _safe_int(value: object, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, (str, bytes, bytearray)):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _safe_iso_to_epoch_ms(value: object) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _coerce_role(value: object) -> Role:
    role = str(value)
    if role in ("user", "assistant"):
        return cast(Role, role)
    return "assistant"


def _coerce_fact_status(value: object) -> FactStatus:
    status = str(value)
    if status in ("active", "superseded", "retracted"):
        return cast(FactStatus, status)
    return "active"


def _coerce_change_op(value: object) -> Literal["create", "update", "retract", "supersede"]:
    op = str(value)
    if op in ("create", "update", "retract", "supersede"):
        return cast(Literal["create", "update", "retract", "supersede"], op)
    return "update"


def _coerce_alias_method(value: object) -> AliasMethod:
    method = str(value)
    if method in ("exact", "dynamic", "new"):
        return cast(AliasMethod, method)
    return "new"


@dataclass(slots=True)
class PersistedBranch:
    branch_id: str
    parent_branch_id: str | None
    fork_revision: int
    conversation: list[Message]
    memory: MemoryState
    latest_query: str
    pending_rerun: bool
    consecutive_failures: int
    next_retry_not_before_ms: int
    compression_paused_until_user_turn: bool
    lease_expires_at_ms: int | None


class SQLitePersistence:
    _LATEST_SCHEMA_VERSION = 1

    def __init__(
        self,
        *,
        db_path: str,
        lease_ttl_ms: int = 30_000,
        busy_timeout_ms: int = 5_000,
        lease_owner: str | None = None,
    ) -> None:
        self.db_path = db_path
        self.lease_ttl_ms = max(1, lease_ttl_ms)
        self.busy_timeout_ms = max(1, busy_timeout_ms)
        self.lease_owner = lease_owner or f"pid-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._ensure_parent_dir()
        self.initialize()

    def _ensure_parent_dir(self) -> None:
        parent = Path(self.db_path).expanduser().resolve().parent
        parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=max(self.busy_timeout_ms / 1000.0, 0.1))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms};")
        return conn

    @contextmanager
    def _tx(self) -> Generator[sqlite3.Connection, None, None]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_version (
                  version INTEGER PRIMARY KEY,
                  applied_at TEXT NOT NULL
                );
                """
            )
            row = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
            current = _safe_int(row["v"] if row is not None else 0)
            if current > self._LATEST_SCHEMA_VERSION:
                raise RuntimeError(
                    f"Unsupported schema version {current}; binary supports up to {self._LATEST_SCHEMA_VERSION}"
                )
            if current < 1:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS branches (
                      branch_id TEXT PRIMARY KEY,
                      parent_branch_id TEXT,
                      fork_revision INTEGER NOT NULL DEFAULT 0,
                      created_at TEXT NOT NULL,
                      FOREIGN KEY(parent_branch_id) REFERENCES branches(branch_id)
                    );

                    CREATE TABLE IF NOT EXISTS branch_meta (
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
                      latest_query TEXT NOT NULL DEFAULT '',
                      pending_rerun INTEGER NOT NULL DEFAULT 0,
                      consecutive_failures INTEGER NOT NULL DEFAULT 0,
                      next_retry_not_before_ms INTEGER NOT NULL DEFAULT 0,
                      compression_paused_until_user_turn INTEGER NOT NULL DEFAULT 0,
                      compressed_turn_ids_json TEXT NOT NULL DEFAULT '[]',
                      updated_at TEXT NOT NULL,
                      FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
                    );

                    CREATE TABLE IF NOT EXISTS turns (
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
                    CREATE INDEX IF NOT EXISTS idx_turns_branch_seq_desc
                      ON turns(branch_id, sequence_no DESC);

                    CREATE TABLE IF NOT EXISTS slot_state (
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
                    CREATE INDEX IF NOT EXISTS idx_slot_state_branch_status
                      ON slot_state(branch_id, status);

                    CREATE TABLE IF NOT EXISTS memory_facts (
                      fact_id TEXT PRIMARY KEY,
                      branch_id TEXT NOT NULL,
                      fact_key TEXT NOT NULL,
                      text TEXT NOT NULL,
                      status TEXT NOT NULL,
                      superseded_by TEXT,
                      source_turn_ids_json TEXT NOT NULL,
                      source_sequence_no INTEGER,
                      confidence REAL,
                      created_at TEXT NOT NULL,
                      updated_at TEXT NOT NULL,
                      FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
                    );

                    CREATE TABLE IF NOT EXISTS evidence_log (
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
                    CREATE INDEX IF NOT EXISTS idx_evidence_branch_slot
                      ON evidence_log(branch_id, slot_key, extracted_at);

                    CREATE TABLE IF NOT EXISTS change_log (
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
                    CREATE INDEX IF NOT EXISTS idx_change_branch_slot
                      ON change_log(branch_id, slot_key, created_at);

                    CREATE TABLE IF NOT EXISTS summaries (
                      summary_id TEXT PRIMARY KEY,
                      branch_id TEXT NOT NULL,
                      text TEXT NOT NULL,
                      source_from_revision INTEGER NOT NULL,
                      source_to_revision INTEGER NOT NULL,
                      created_at TEXT NOT NULL,
                      FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_summaries_branch_to_rev
                      ON summaries(branch_id, source_to_revision DESC);

                    CREATE TABLE IF NOT EXISTS compression_runs (
                      run_id TEXT PRIMARY KEY,
                      branch_id TEXT NOT NULL,
                      run_type TEXT NOT NULL,
                      mode TEXT NOT NULL,
                      base_memory_revision INTEGER NOT NULL,
                      base_conversation_revision INTEGER NOT NULL,
                      target_through_revision INTEGER NOT NULL,
                      status TEXT NOT NULL,
                      error TEXT,
                      started_at TEXT,
                      finished_at TEXT,
                      duration_ms INTEGER,
                      input_turn_count INTEGER,
                      patch_size INTEGER,
                      slot_updates INTEGER,
                      parse_failures INTEGER,
                      FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_runs_branch_status
                      ON compression_runs(branch_id, status);

                    CREATE TABLE IF NOT EXISTS run_leases (
                      branch_id TEXT PRIMARY KEY,
                      run_id TEXT NOT NULL,
                      lease_owner TEXT NOT NULL,
                      lease_expires_at TEXT NOT NULL,
                      heartbeat_at TEXT NOT NULL,
                      FOREIGN KEY(branch_id) REFERENCES branches(branch_id),
                      FOREIGN KEY(run_id) REFERENCES compression_runs(run_id)
                    );

                    CREATE TABLE IF NOT EXISTS attribute_aliases (
                      branch_id TEXT NOT NULL,
                      raw_attribute TEXT NOT NULL,
                      canonical_attribute TEXT NOT NULL,
                      method TEXT NOT NULL,
                      confidence REAL NOT NULL,
                      needs_resolution INTEGER NOT NULL,
                      updated_at TEXT NOT NULL,
                      PRIMARY KEY (branch_id, raw_attribute),
                      FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
                    );

                    CREATE TABLE IF NOT EXISTS attribute_alias_events (
                      event_id TEXT PRIMARY KEY,
                      branch_id TEXT NOT NULL,
                      raw_attribute TEXT NOT NULL,
                      canonical_attribute TEXT NOT NULL,
                      method TEXT NOT NULL,
                      confidence REAL NOT NULL,
                      needs_resolution INTEGER NOT NULL,
                      created_at TEXT NOT NULL,
                      FOREIGN KEY(branch_id) REFERENCES branches(branch_id)
                    );
                    """
                )
                conn.execute(
                    "INSERT INTO schema_version(version, applied_at) VALUES (?, ?)",
                    (1, _utc_now_iso()),
                )

    def reconcile_startup(self) -> list[str]:
        now = _utc_now_iso()
        with self._tx() as conn:
            expired = conn.execute(
                "SELECT branch_id, run_id FROM run_leases WHERE lease_expires_at <= ?",
                (now,),
            ).fetchall()
            for row in expired:
                conn.execute(
                    """
                    UPDATE compression_runs
                    SET status='stale', finished_at=?, error=COALESCE(error, 'lease_expired')
                    WHERE run_id=? AND status IN ('prepared', 'running')
                    """,
                    (now, row["run_id"]),
                )
                conn.execute("DELETE FROM run_leases WHERE branch_id=?", (row["branch_id"],))

            conn.execute(
                """
                UPDATE branch_meta
                SET in_flight=0,
                    last_run_id=CASE
                      WHEN EXISTS (SELECT 1 FROM run_leases l WHERE l.branch_id = branch_meta.branch_id)
                      THEN last_run_id
                      ELSE NULL
                    END
                WHERE in_flight=1
                  AND NOT EXISTS (SELECT 1 FROM run_leases l WHERE l.branch_id = branch_meta.branch_id)
                """
            )
            conn.execute(
                """
                UPDATE branch_meta
                SET dirty=CASE
                    WHEN conversation_revision > compressed_through_revision THEN 1
                    ELSE 0
                END,
                updated_at=?
                """,
                (now,),
            )
            dirty_rows = conn.execute("SELECT branch_id FROM branch_meta WHERE dirty=1").fetchall()
            return [str(r["branch_id"]) for r in dirty_rows]

    def _upsert_branch_and_meta(
        self,
        conn: sqlite3.Connection,
        *,
        branch_id: str,
        parent_branch_id: str | None,
        fork_revision: int,
        meta: CompressionMeta,
        latest_query: str,
        pending_rerun: bool,
        consecutive_failures: int,
        next_retry_not_before_ms: int,
        compression_paused_until_user_turn: bool,
        compressed_turn_ids: list[str],
    ) -> None:
        now = _utc_now_iso()
        conn.execute(
            """
            INSERT INTO branches(branch_id, parent_branch_id, fork_revision, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(branch_id) DO UPDATE SET
              parent_branch_id=excluded.parent_branch_id,
              fork_revision=excluded.fork_revision
            """,
            (branch_id, parent_branch_id, int(fork_revision), now),
        )
        conn.execute(
            """
            INSERT INTO branch_meta(branch_id, updated_at)
            VALUES (?, ?)
            ON CONFLICT(branch_id) DO NOTHING
            """,
            (branch_id, now),
        )
        conn.execute(
            """
            UPDATE branch_meta
            SET conversation_revision=?,
                compressed_through_revision=?,
                memory_revision=?,
                dirty=?,
                in_flight=?,
                last_run_id=?,
                last_mode=?,
                last_run_at=?,
                last_duration_ms=?,
                failures=?,
                latest_query=?,
                pending_rerun=?,
                consecutive_failures=?,
                next_retry_not_before_ms=?,
                compression_paused_until_user_turn=?,
                compressed_turn_ids_json=?,
                updated_at=?
            WHERE branch_id=?
            """,
            (
                int(meta.conversation_revision),
                int(meta.compressed_through_revision),
                int(meta.revision),
                _bool_to_int(meta.dirty),
                _bool_to_int(meta.in_flight),
                meta.last_run_id,
                meta.last_mode,
                meta.last_run_at,
                meta.last_duration_ms,
                int(meta.failures),
                latest_query,
                _bool_to_int(pending_rerun),
                int(consecutive_failures),
                int(next_retry_not_before_ms),
                _bool_to_int(compression_paused_until_user_turn),
                _dump_json_list(compressed_turn_ids),
                now,
                branch_id,
            ),
        )

    def persist_add_turn(
        self,
        *,
        branch_id: str,
        parent_branch_id: str | None,
        fork_revision: int,
        turn: Message,
        meta: CompressionMeta,
        latest_query: str,
        pending_rerun: bool,
        consecutive_failures: int,
        next_retry_not_before_ms: int,
        compression_paused_until_user_turn: bool,
        compressed_turn_ids: list[str],
    ) -> None:
        with self._tx() as conn:
            self._upsert_branch_and_meta(
                conn,
                branch_id=branch_id,
                parent_branch_id=parent_branch_id,
                fork_revision=fork_revision,
                meta=meta,
                latest_query=latest_query,
                pending_rerun=pending_rerun,
                consecutive_failures=consecutive_failures,
                next_retry_not_before_ms=next_retry_not_before_ms,
                compression_paused_until_user_turn=compression_paused_until_user_turn,
                compressed_turn_ids=compressed_turn_ids,
            )
            conn.execute(
                """
                INSERT INTO turns(branch_id, sequence_no, turn_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(branch_id, sequence_no) DO UPDATE SET
                  turn_id=excluded.turn_id,
                  role=excluded.role,
                  content=excluded.content,
                  created_at=excluded.created_at
                """,
                (
                    branch_id,
                    int(turn.sequence_no),
                    turn.id,
                    turn.role,
                    turn.content,
                    turn.timestamp,
                ),
            )

    def persist_branch_meta(
        self,
        *,
        branch_id: str,
        parent_branch_id: str | None,
        fork_revision: int,
        meta: CompressionMeta,
        latest_query: str,
        pending_rerun: bool,
        consecutive_failures: int,
        next_retry_not_before_ms: int,
        compression_paused_until_user_turn: bool,
        compressed_turn_ids: list[str],
    ) -> None:
        with self._tx() as conn:
            self._upsert_branch_and_meta(
                conn,
                branch_id=branch_id,
                parent_branch_id=parent_branch_id,
                fork_revision=fork_revision,
                meta=meta,
                latest_query=latest_query,
                pending_rerun=pending_rerun,
                consecutive_failures=consecutive_failures,
                next_retry_not_before_ms=next_retry_not_before_ms,
                compression_paused_until_user_turn=compression_paused_until_user_turn,
                compressed_turn_ids=compressed_turn_ids,
            )

    def persist_prepare_run(
        self,
        *,
        branch_id: str,
        parent_branch_id: str | None,
        fork_revision: int,
        meta: CompressionMeta,
        latest_query: str,
        pending_rerun: bool,
        consecutive_failures: int,
        next_retry_not_before_ms: int,
        compression_paused_until_user_turn: bool,
        compressed_turn_ids: list[str],
        plan: CompressionRunPlan,
    ) -> int:
        started_dt = datetime.now(timezone.utc)
        started_at = started_dt.isoformat()
        expires_dt = started_dt + timedelta(milliseconds=self.lease_ttl_ms)
        expires = expires_dt.isoformat()

        with self._tx() as conn:
            lease_row = conn.execute(
                """
                SELECT run_id, lease_expires_at
                FROM run_leases
                WHERE branch_id=?
                """,
                (branch_id,),
            ).fetchone()
            if lease_row is not None:
                existing_run_id = str(lease_row["run_id"])
                existing_expires = str(lease_row["lease_expires_at"])
                if existing_expires > started_at and existing_run_id != plan.run_id:
                    raise RuntimeError(f"lease_held:{branch_id}")
                if existing_expires <= started_at:
                    conn.execute(
                        """
                        UPDATE compression_runs
                        SET status='stale',
                            finished_at=?,
                            error=COALESCE(error, 'lease_expired')
                        WHERE run_id=?
                          AND status IN ('prepared', 'running')
                        """,
                        (started_at, existing_run_id),
                    )
                    conn.execute(
                        "DELETE FROM run_leases WHERE branch_id=?",
                        (branch_id,),
                    )

            self._upsert_branch_and_meta(
                conn,
                branch_id=branch_id,
                parent_branch_id=parent_branch_id,
                fork_revision=fork_revision,
                meta=meta,
                latest_query=latest_query,
                pending_rerun=pending_rerun,
                consecutive_failures=consecutive_failures,
                next_retry_not_before_ms=next_retry_not_before_ms,
                compression_paused_until_user_turn=compression_paused_until_user_turn,
                compressed_turn_ids=compressed_turn_ids,
            )
            conn.execute(
                """
                INSERT INTO compression_runs(
                  run_id, branch_id, run_type, mode,
                  base_memory_revision, base_conversation_revision,
                  target_through_revision, status, started_at, input_turn_count
                ) VALUES (?, ?, 'incremental', ?, ?, ?, ?, 'prepared', ?, ?)
                """,
                (
                    plan.run_id,
                    plan.branch_id,
                    plan.mode,
                    int(plan.base_memory_revision),
                    int(plan.base_conversation_revision),
                    int(plan.target_through_revision),
                    started_at,
                    len(plan.old_turns),
                ),
            )
            conn.execute(
                """
                INSERT INTO run_leases(branch_id, run_id, lease_owner, lease_expires_at, heartbeat_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(branch_id) DO UPDATE SET
                  run_id=excluded.run_id,
                  lease_owner=excluded.lease_owner,
                  lease_expires_at=excluded.lease_expires_at,
                  heartbeat_at=excluded.heartbeat_at
                """,
                (branch_id, plan.run_id, self.lease_owner, expires, started_at),
            )
        return int(expires_dt.timestamp() * 1000)

    def _replace_memory_tables(
        self,
        conn: sqlite3.Connection,
        *,
        branch_id: str,
        memory: MemoryState,
    ) -> None:
        conn.execute("DELETE FROM slot_state WHERE branch_id=?", (branch_id,))
        conn.execute("DELETE FROM memory_facts WHERE branch_id=?", (branch_id,))
        conn.execute("DELETE FROM evidence_log WHERE branch_id=?", (branch_id,))
        conn.execute("DELETE FROM change_log WHERE branch_id=?", (branch_id,))
        conn.execute("DELETE FROM summaries WHERE branch_id=?", (branch_id,))
        conn.execute("DELETE FROM attribute_aliases WHERE branch_id=?", (branch_id,))
        conn.execute("DELETE FROM attribute_alias_events WHERE branch_id=?", (branch_id,))

        for slot in memory.slots.values():
            conn.execute(
                """
                INSERT INTO slot_state(
                  branch_id, slot_key, value, value_type, status,
                  version, source_fact_id, source_sequence_no, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    slot.branch_id,
                    slot.slot_key,
                    slot.value,
                    slot.value_type,
                    slot.status,
                    int(slot.version),
                    slot.source_fact_id,
                    None,
                    slot.updated_at,
                ),
            )

        for fact in memory.facts:
            conn.execute(
                """
                INSERT INTO memory_facts(
                  fact_id, branch_id, fact_key, text, status, superseded_by,
                  source_turn_ids_json, source_sequence_no, confidence, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact.id,
                    fact.branch_id,
                    fact.fact_key,
                    fact.text,
                    fact.status,
                    fact.superseded_by,
                    _dump_json_list(fact.source_turn_ids),
                    None,
                    fact.confidence,
                    fact.created_at,
                    fact.updated_at,
                ),
            )

        for ev in memory.evidence_log:
            conn.execute(
                """
                INSERT INTO evidence_log(
                  evidence_id, branch_id, slot_key, claim_text,
                  source_turn_ids_json, source_sequence_no, confidence, extracted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev.id,
                    ev.branch_id,
                    ev.slot_key,
                    ev.claim_text,
                    _dump_json_list(ev.source_turn_ids),
                    None,
                    ev.confidence,
                    ev.extracted_at,
                ),
            )

        for ch in memory.change_log:
            conn.execute(
                """
                INSERT INTO change_log(
                  event_id, branch_id, slot_key, op, previous_value,
                  new_value, source_evidence_id, source_sequence_no, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ch.id,
                    ch.branch_id,
                    ch.slot_key,
                    ch.op,
                    ch.previous_value,
                    ch.new_value,
                    ch.source_evidence_id,
                    None,
                    ch.created_at,
                ),
            )

        for summary in memory.summaries:
            from_rev = int(summary.source_turn_range.get("from", 0))
            to_rev = int(summary.source_turn_range.get("to", 0))
            conn.execute(
                """
                INSERT INTO summaries(
                  summary_id, branch_id, text,
                  source_from_revision, source_to_revision, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (summary.id, summary.branch_id, summary.text, from_rev, to_rev, summary.created_at),
            )

        for raw_attr, decision in memory.attribute_aliases.items():
            conn.execute(
                """
                INSERT INTO attribute_aliases(
                  branch_id, raw_attribute, canonical_attribute,
                  method, confidence, needs_resolution, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    branch_id,
                    raw_attr,
                    decision.canonical_attribute,
                    decision.method,
                    float(decision.confidence),
                    _bool_to_int(decision.needs_resolution),
                    decision.updated_at,
                ),
            )

        for event in memory.attribute_alias_events:
            conn.execute(
                """
                INSERT INTO attribute_alias_events(
                  event_id, branch_id, raw_attribute, canonical_attribute,
                  method, confidence, needs_resolution, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    event.branch_id,
                    event.raw_attribute,
                    event.canonical_attribute,
                    event.method,
                    float(event.confidence),
                    _bool_to_int(event.needs_resolution),
                    event.created_at,
                ),
            )

    def persist_committed_run(
        self,
        *,
        branch_id: str,
        parent_branch_id: str | None,
        fork_revision: int,
        memory: MemoryState,
        meta: CompressionMeta,
        latest_query: str,
        pending_rerun: bool,
        consecutive_failures: int,
        next_retry_not_before_ms: int,
        compression_paused_until_user_turn: bool,
        compressed_turn_ids: list[str],
        plan: CompressionRunPlan,
        patch: CompressionPatch,
        duration_ms: int,
    ) -> None:
        now = _utc_now_iso()
        with self._tx() as conn:
            lease_row = conn.execute(
                """
                SELECT run_id, lease_owner, lease_expires_at
                FROM run_leases
                WHERE branch_id=?
                """,
                (branch_id,),
            ).fetchone()
            if lease_row is None:
                raise RuntimeError(f"missing_lease:{branch_id}")
            if str(lease_row["run_id"]) != plan.run_id:
                raise RuntimeError(f"lease_run_mismatch:{branch_id}")
            if str(lease_row["lease_owner"]) != self.lease_owner:
                raise RuntimeError(f"lease_owner_mismatch:{branch_id}")
            if str(lease_row["lease_expires_at"]) <= now:
                raise RuntimeError(f"lease_expired:{branch_id}")

            run_row = conn.execute(
                """
                SELECT branch_id, status, base_memory_revision
                FROM compression_runs
                WHERE run_id=?
                """,
                (plan.run_id,),
            ).fetchone()
            if run_row is None:
                raise RuntimeError(f"missing_run:{plan.run_id}")
            if str(run_row["branch_id"]) != branch_id:
                raise RuntimeError(f"run_branch_mismatch:{plan.run_id}")
            if str(run_row["status"]) not in ("prepared", "running"):
                raise RuntimeError(f"run_not_active:{plan.run_id}")
            if _safe_int(run_row["base_memory_revision"]) != int(plan.base_memory_revision):
                raise RuntimeError(f"run_base_mismatch:{plan.run_id}")

            meta_row = conn.execute(
                """
                SELECT memory_revision
                FROM branch_meta
                WHERE branch_id=?
                """,
                (branch_id,),
            ).fetchone()
            if meta_row is None:
                raise RuntimeError(f"missing_branch_meta:{branch_id}")
            if _safe_int(meta_row["memory_revision"]) != int(plan.base_memory_revision):
                raise RuntimeError(f"meta_base_mismatch:{branch_id}")

            self._upsert_branch_and_meta(
                conn,
                branch_id=branch_id,
                parent_branch_id=parent_branch_id,
                fork_revision=fork_revision,
                meta=meta,
                latest_query=latest_query,
                pending_rerun=pending_rerun,
                consecutive_failures=consecutive_failures,
                next_retry_not_before_ms=next_retry_not_before_ms,
                compression_paused_until_user_turn=compression_paused_until_user_turn,
                compressed_turn_ids=compressed_turn_ids,
            )
            self._replace_memory_tables(conn, branch_id=branch_id, memory=memory)
            conn.execute(
                """
                UPDATE compression_runs
                SET status='committed',
                    finished_at=?,
                    duration_ms=?,
                    patch_size=?,
                    slot_updates=?,
                    error=NULL
                WHERE run_id=?
                """,
                (
                    now,
                    int(duration_ms),
                    len(patch.facts) + len(patch.fact_candidates),
                    len(memory.slots),
                    plan.run_id,
                ),
            )
            conn.execute("DELETE FROM run_leases WHERE branch_id=? AND run_id=?", (branch_id, plan.run_id))

    def persist_run_terminal_state(
        self,
        *,
        branch_id: str,
        parent_branch_id: str | None,
        fork_revision: int,
        meta: CompressionMeta,
        latest_query: str,
        pending_rerun: bool,
        consecutive_failures: int,
        next_retry_not_before_ms: int,
        compression_paused_until_user_turn: bool,
        compressed_turn_ids: list[str],
        run_id: str,
        status: str,
        error: str | None,
        duration_ms: int | None,
    ) -> None:
        now = _utc_now_iso()
        with self._tx() as conn:
            run_row = conn.execute(
                """
                SELECT branch_id, status
                FROM compression_runs
                WHERE run_id=?
                """,
                (run_id,),
            ).fetchone()
            if run_row is None:
                raise RuntimeError(f"missing_run:{run_id}")
            if str(run_row["branch_id"]) != branch_id:
                raise RuntimeError(f"run_branch_mismatch:{run_id}")

            self._upsert_branch_and_meta(
                conn,
                branch_id=branch_id,
                parent_branch_id=parent_branch_id,
                fork_revision=fork_revision,
                meta=meta,
                latest_query=latest_query,
                pending_rerun=pending_rerun,
                consecutive_failures=consecutive_failures,
                next_retry_not_before_ms=next_retry_not_before_ms,
                compression_paused_until_user_turn=compression_paused_until_user_turn,
                compressed_turn_ids=compressed_turn_ids,
            )
            conn.execute(
                """
                UPDATE compression_runs
                SET status=?,
                    error=?,
                    finished_at=?,
                    duration_ms=COALESCE(?, duration_ms)
                WHERE run_id=?
                  AND status IN ('prepared', 'running')
                """,
                (status, error, now, duration_ms, run_id),
            )
            conn.execute("DELETE FROM run_leases WHERE branch_id=? AND run_id=?", (branch_id, run_id))

    def persist_full_branch_snapshot(
        self,
        *,
        branch_id: str,
        parent_branch_id: str | None,
        fork_revision: int,
        conversation: list[Message],
        memory: MemoryState,
        latest_query: str,
        pending_rerun: bool,
        consecutive_failures: int,
        next_retry_not_before_ms: int,
        compression_paused_until_user_turn: bool,
        compressed_turn_ids: list[str],
    ) -> None:
        with self._tx() as conn:
            self._upsert_branch_and_meta(
                conn,
                branch_id=branch_id,
                parent_branch_id=parent_branch_id,
                fork_revision=fork_revision,
                meta=memory.meta,
                latest_query=latest_query,
                pending_rerun=pending_rerun,
                consecutive_failures=consecutive_failures,
                next_retry_not_before_ms=next_retry_not_before_ms,
                compression_paused_until_user_turn=compression_paused_until_user_turn,
                compressed_turn_ids=compressed_turn_ids,
            )
            conn.execute("DELETE FROM turns WHERE branch_id=?", (branch_id,))
            for turn in conversation:
                conn.execute(
                    """
                    INSERT INTO turns(branch_id, sequence_no, turn_id, role, content, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        turn.branch_id,
                        int(turn.sequence_no),
                        turn.id,
                        turn.role,
                        turn.content,
                        turn.timestamp,
                    ),
                )
            self._replace_memory_tables(conn, branch_id=branch_id, memory=memory)

    def load_branches(self) -> dict[str, PersistedBranch]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT b.branch_id,
                       b.parent_branch_id,
                       b.fork_revision,
                       m.conversation_revision,
                       m.compressed_through_revision,
                       m.memory_revision,
                       m.dirty,
                       m.in_flight,
                       m.last_run_id,
                       m.last_mode,
                       m.last_run_at,
                       m.last_duration_ms,
                       m.failures,
                       m.latest_query,
                       m.pending_rerun,
                       m.consecutive_failures,
                       m.next_retry_not_before_ms,
                       m.compression_paused_until_user_turn,
                       m.compressed_turn_ids_json,
                       l.lease_expires_at
                FROM branches b
                LEFT JOIN branch_meta m ON b.branch_id = m.branch_id
                LEFT JOIN run_leases l ON b.branch_id = l.branch_id
                ORDER BY b.created_at ASC
                """
            ).fetchall()

            out: dict[str, PersistedBranch] = {}
            for row in rows:
                branch_id = str(row["branch_id"])
                memory = MemoryState(branch_id=branch_id)
                memory.meta = CompressionMeta(
                    revision=_safe_int(row["memory_revision"]),
                    conversation_revision=_safe_int(row["conversation_revision"]),
                    compressed_through_revision=_safe_int(row["compressed_through_revision"]),
                    dirty=bool(_safe_int(row["dirty"])),
                    failures=_safe_int(row["failures"]),
                    in_flight=bool(_safe_int(row["in_flight"])),
                    last_run_id=row["last_run_id"],
                    last_mode=row["last_mode"],
                    last_run_at=row["last_run_at"],
                    last_duration_ms=row["last_duration_ms"],
                )
                memory.compressed_turn_ids = _load_json_list(row["compressed_turn_ids_json"])

                turn_rows = conn.execute(
                    """
                    SELECT turn_id, role, content, sequence_no, created_at
                    FROM turns
                    WHERE branch_id=?
                    ORDER BY sequence_no ASC
                    """,
                    (branch_id,),
                ).fetchall()
                conversation = [
                    Message(
                        id=str(r["turn_id"]),
                        branch_id=branch_id,
                        role=_coerce_role(r["role"]),
                        content=str(r["content"]),
                        sequence_no=_safe_int(r["sequence_no"]),
                        timestamp=str(r["created_at"]),
                    )
                    for r in turn_rows
                ]

                slot_rows = conn.execute(
                    """
                    SELECT slot_key, value, value_type, status, version, source_fact_id, updated_at
                    FROM slot_state WHERE branch_id=?
                    """,
                    (branch_id,),
                ).fetchall()
                for r in slot_rows:
                    slot = FactSlot(
                        slot_key=str(r["slot_key"]),
                        branch_id=branch_id,
                        value=str(r["value"]),
                        value_type=str(r["value_type"]),
                        status=_coerce_fact_status(r["status"]),
                        version=_safe_int(r["version"], 1),
                        source_fact_id=r["source_fact_id"],
                        updated_at=str(r["updated_at"]),
                    )
                    memory.slots[slot.slot_key] = slot

                fact_rows = conn.execute(
                    """
                    SELECT fact_id, fact_key, text, status, superseded_by,
                           source_turn_ids_json, confidence, created_at, updated_at
                    FROM memory_facts WHERE branch_id=?
                    ORDER BY created_at ASC
                    """,
                    (branch_id,),
                ).fetchall()
                memory.facts = [
                    MemoryFact(
                        id=str(r["fact_id"]),
                        branch_id=branch_id,
                        fact_key=str(r["fact_key"]),
                        text=str(r["text"]),
                        source_turn_ids=_load_json_list(r["source_turn_ids_json"]),
                        status=_coerce_fact_status(r["status"]),
                        superseded_by=r["superseded_by"],
                        confidence=r["confidence"],
                        created_at=str(r["created_at"]),
                        updated_at=str(r["updated_at"]),
                    )
                    for r in fact_rows
                ]

                evidence_rows = conn.execute(
                    """
                    SELECT evidence_id, slot_key, claim_text, source_turn_ids_json, confidence, extracted_at
                    FROM evidence_log WHERE branch_id=?
                    ORDER BY extracted_at ASC
                    """,
                    (branch_id,),
                ).fetchall()
                memory.evidence_log = [
                    EvidenceRecord(
                        id=str(r["evidence_id"]),
                        branch_id=branch_id,
                        slot_key=str(r["slot_key"]),
                        claim_text=str(r["claim_text"]),
                        source_turn_ids=_load_json_list(r["source_turn_ids_json"]),
                        confidence=r["confidence"],
                        extracted_at=str(r["extracted_at"]),
                    )
                    for r in evidence_rows
                ]

                change_rows = conn.execute(
                    """
                    SELECT event_id, slot_key, op, previous_value, new_value, source_evidence_id, created_at
                    FROM change_log WHERE branch_id=?
                    ORDER BY created_at ASC
                    """,
                    (branch_id,),
                ).fetchall()
                memory.change_log = [
                    StateChangeEvent(
                        id=str(r["event_id"]),
                        branch_id=branch_id,
                        slot_key=str(r["slot_key"]),
                        op=_coerce_change_op(r["op"]),
                        previous_value=r["previous_value"],
                        new_value=r["new_value"],
                        source_evidence_id=r["source_evidence_id"],
                        created_at=str(r["created_at"]),
                    )
                    for r in change_rows
                ]

                summary_rows = conn.execute(
                    """
                    SELECT summary_id, text, source_from_revision, source_to_revision, created_at
                    FROM summaries WHERE branch_id=?
                    ORDER BY source_to_revision ASC, created_at ASC
                    """,
                    (branch_id,),
                ).fetchall()
                memory.summaries = [
                    MemorySummary(
                        id=str(r["summary_id"]),
                        branch_id=branch_id,
                        text=str(r["text"]),
                        source_turn_range={
                            "from": _safe_int(r["source_from_revision"]),
                            "to": _safe_int(r["source_to_revision"]),
                        },
                        created_at=str(r["created_at"]),
                    )
                    for r in summary_rows
                ]

                alias_rows = conn.execute(
                    """
                    SELECT raw_attribute, canonical_attribute, method, confidence,
                           needs_resolution, updated_at
                    FROM attribute_aliases WHERE branch_id=?
                    """,
                    (branch_id,),
                ).fetchall()
                for r in alias_rows:
                    raw = str(r["raw_attribute"])
                    memory.attribute_aliases[raw] = AttributeAliasDecision(
                        raw_attribute=raw,
                        canonical_attribute=str(r["canonical_attribute"]),
                        method=_coerce_alias_method(r["method"]),
                        confidence=float(r["confidence"]),
                        needs_resolution=bool(_safe_int(r["needs_resolution"])),
                        updated_at=str(r["updated_at"]),
                    )

                alias_event_rows = conn.execute(
                    """
                    SELECT event_id, raw_attribute, canonical_attribute,
                           method, confidence, needs_resolution, created_at
                    FROM attribute_alias_events WHERE branch_id=?
                    ORDER BY created_at ASC
                    """,
                    (branch_id,),
                ).fetchall()
                memory.attribute_alias_events = [
                    AttributeAliasEvent(
                        id=str(r["event_id"]),
                        branch_id=branch_id,
                        raw_attribute=str(r["raw_attribute"]),
                        canonical_attribute=str(r["canonical_attribute"]),
                        method=_coerce_alias_method(r["method"]),
                        confidence=float(r["confidence"]),
                        needs_resolution=bool(_safe_int(r["needs_resolution"])),
                        created_at=str(r["created_at"]),
                    )
                    for r in alias_event_rows
                ]

                out[branch_id] = PersistedBranch(
                    branch_id=branch_id,
                    parent_branch_id=row["parent_branch_id"],
                    fork_revision=_safe_int(row["fork_revision"]),
                    conversation=conversation,
                    memory=memory,
                    latest_query=str(row["latest_query"] or ""),
                    pending_rerun=bool(_safe_int(row["pending_rerun"])),
                    consecutive_failures=_safe_int(row["consecutive_failures"]),
                    next_retry_not_before_ms=_safe_int(row["next_retry_not_before_ms"]),
                    compression_paused_until_user_turn=bool(_safe_int(row["compression_paused_until_user_turn"])),
                    lease_expires_at_ms=_safe_iso_to_epoch_ms(row["lease_expires_at"]),
                )
            return out
        finally:
            conn.close()

    def load_branch(self, branch_id: str) -> PersistedBranch | None:
        return self.load_branches().get(branch_id)
