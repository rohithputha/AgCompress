from __future__ import annotations

import sqlite3
import time

from agcompress_core import MemoryConfig, MemoryEngine
from agcompress_core.types import CompressionPatch


def _cfg(db_path: str) -> MemoryConfig:
    return MemoryConfig(
        model_context_window=999999,
        enable_async_compression=False,
        persistence_db_path=db_path,
    )


def _cfg_with_ttl(db_path: str, lease_ttl_ms: int) -> MemoryConfig:
    return MemoryConfig(
        model_context_window=999999,
        enable_async_compression=False,
        persistence_db_path=db_path,
        persistence_lease_ttl_ms=lease_ttl_ms,
    )


def test_persistence_roundtrip_reloads_branch_memory(tmp_path):
    db_path = str(tmp_path / "memory.sqlite3")

    engine = MemoryEngine(_cfg(db_path))
    turn = engine.add_turn("main", "user", "Ship target is 2026-03-15")

    plan = engine.state.prepare_run(
        branch_id="main",
        current_query="target",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert plan is not None

    merged, _, _ = engine.state.complete_run(
        plan=plan,
        patch=CompressionPatch(
            branch_id="main",
            facts=["target date is 2026-03-15"],
            summary="Target date captured",
            relevance={turn.id: 1.0},
            compressed_turn_ids=[turn.id],
            mode="light",
        ),
        duration_ms=15,
    )
    assert merged is True
    engine.close()

    reloaded = MemoryEngine(_cfg(db_path))
    ctx = reloaded.get_context("main", "target")

    branch = reloaded.state.branches["main"]
    assert any("2026-03-15" in m.content for m in branch.conversation)
    assert branch.memory.meta.conversation_revision == 1
    assert branch.memory.meta.compressed_through_revision == 1
    assert branch.memory.meta.revision == 1
    assert branch.memory.summaries and branch.memory.summaries[-1].text == "Target date captured"
    assert "Target date captured" in ctx.system_appendix
    reloaded.close()


def test_startup_reconciler_expires_orphan_lease_and_marks_dirty(tmp_path):
    db_path = str(tmp_path / "lease.sqlite3")

    engine = MemoryEngine(_cfg(db_path))
    engine.add_turn("main", "user", "hello")
    plan = engine.state.prepare_run(
        branch_id="main",
        current_query="hello",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert plan is not None

    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "UPDATE run_leases SET lease_expires_at=? WHERE branch_id=?",
            ("2000-01-01T00:00:00+00:00", "main"),
        )
        conn.commit()
    finally:
        conn.close()

    engine.close()

    reloaded = MemoryEngine(_cfg(db_path))
    branch = reloaded.state.branches["main"]
    assert branch.memory.meta.in_flight is False
    assert branch.memory.meta.dirty is True

    conn = sqlite3.connect(db_path)
    try:
        status_row = conn.execute("SELECT status FROM compression_runs WHERE run_id=?", (plan.run_id,)).fetchone()
        assert status_row is not None
        assert status_row[0] == "stale"
    finally:
        conn.close()
    reloaded.close()



def test_retry_runtime_state_survives_restart(tmp_path):
    db_path = str(tmp_path / "retry.sqlite3")

    engine = MemoryEngine(_cfg(db_path))
    engine.add_turn("main", "user", "hello")
    plan = engine.state.prepare_run(
        branch_id="main",
        current_query="hello",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert plan is not None

    accepted, _, retry_delay_ms = engine.state.record_failure(
        branch_id="main",
        run_id=plan.run_id,
        backoff_base_ms=200,
        backoff_max_ms=2000,
        jitter_ratio=0.0,
        min_retry_interval_ms=150,
        max_consecutive_failures=6,
        failure_cooldown_ms=30000,
    )
    assert accepted is True
    assert retry_delay_ms is not None
    engine.close()

    reloaded = MemoryEngine(_cfg(db_path))
    branch = reloaded.state.branches["main"]
    assert branch.consecutive_failures == 1
    assert branch.pending_rerun is True
    assert branch.next_retry_not_before_ms > 0
    assert branch.memory.meta.in_flight is False
    reloaded.close()


def test_prepare_run_recovers_after_lease_expiry_post_restart(tmp_path):
    db_path = str(tmp_path / "lease-expiry-recover.sqlite3")

    writer = MemoryEngine(_cfg_with_ttl(db_path, lease_ttl_ms=150))
    writer.add_turn("main", "user", "hello")
    plan = writer.state.prepare_run(
        branch_id="main",
        current_query="hello",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert plan is not None
    writer.close()

    reloaded = MemoryEngine(_cfg_with_ttl(db_path, lease_ttl_ms=150))
    try:
        assert reloaded.state.branches["main"].memory.meta.in_flight is True
        time.sleep(0.35)
        retry_plan = reloaded.state.prepare_run(
            branch_id="main",
            current_query="hello",
            mode="light",
            relevance_threshold=0.45,
            recent_n=0,
            light_old_turns=10,
        )
        assert retry_plan is not None
    finally:
        reloaded.close()
