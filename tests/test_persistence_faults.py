from __future__ import annotations

import copy
import sqlite3

import pytest

from agcompress_core import MemoryConfig, MemoryEngine
from agcompress_core.types import CompressionPatch


def _cfg(db_path: str, *, busy_timeout_ms: int = 200) -> MemoryConfig:
    return MemoryConfig(
        model_context_window=999999,
        persistence_db_path=db_path,
        persistence_busy_timeout_ms=busy_timeout_ms,
        enable_async_compression=False,
    )


def test_add_turn_rolls_back_when_database_is_locked(tmp_path):
    db_path = str(tmp_path / "locked.sqlite3")

    engine = MemoryEngine(_cfg(db_path, busy_timeout_ms=50))
    try:
        engine.add_turn("main", "user", "first")

        lock_conn = sqlite3.connect(db_path, timeout=0.01)
        try:
            lock_conn.execute("PRAGMA journal_mode = WAL;")
            lock_conn.execute("BEGIN IMMEDIATE;")
            with pytest.raises(sqlite3.OperationalError):
                engine.add_turn("main", "user", "second")
        finally:
            lock_conn.rollback()
            lock_conn.close()

        branch = engine.state.branches["main"]
        assert branch.memory.meta.conversation_revision == 1
        assert len(branch.conversation) == 1

        read_conn = sqlite3.connect(db_path)
        try:
            count = read_conn.execute(
                "SELECT COUNT(*) FROM turns WHERE branch_id='main'"
            ).fetchone()[0]
            assert count == 1
        finally:
            read_conn.close()
    finally:
        engine.close()


def test_add_turn_rolls_back_on_write_failure(monkeypatch, tmp_path):
    db_path = str(tmp_path / "write-fail.sqlite3")
    engine = MemoryEngine(_cfg(db_path))
    try:
        store = engine.state.store
        assert store is not None

        def _boom(*args, **kwargs):
            _ = args, kwargs
            raise OSError("disk full")

        monkeypatch.setattr(store, "persist_add_turn", _boom)

        with pytest.raises(OSError):
            engine.add_turn("main", "user", "should fail")

        branch = engine.state.branches["main"]
        assert branch.memory.meta.conversation_revision == 0
        assert branch.memory.meta.dirty is False
        assert len(branch.conversation) == 0
    finally:
        engine.close()


def test_complete_run_rolls_back_on_persist_failure(monkeypatch, tmp_path):
    db_path = str(tmp_path / "commit-fail.sqlite3")
    engine = MemoryEngine(_cfg(db_path))
    try:
        turn = engine.add_turn("main", "user", "budget is $20,000")
        plan = engine.state.prepare_run(
            branch_id="main",
            current_query="budget",
            mode="light",
            relevance_threshold=0.45,
            recent_n=0,
            light_old_turns=10,
        )
        assert plan is not None

        branch = engine.state.branches["main"]
        before_revision = branch.memory.meta.revision
        before_through = branch.memory.meta.compressed_through_revision
        before_summary_count = len(branch.memory.summaries)
        before_fact_count = len(branch.memory.facts)
        assert branch.memory.meta.in_flight is True

        store = engine.state.store
        assert store is not None

        def _boom(*args, **kwargs):
            _ = args, kwargs
            raise OSError("simulated commit crash")

        monkeypatch.setattr(store, "persist_committed_run", _boom)

        with pytest.raises(OSError):
            engine.state.complete_run(
                plan=plan,
                patch=CompressionPatch(
                    branch_id="main",
                    facts=["budget is $20,000"],
                    summary="Budget set",
                    relevance={turn.id: 1.0},
                    compressed_turn_ids=[turn.id],
                    mode="light",
                ),
                duration_ms=10,
            )

        branch_after = engine.state.branches["main"]
        assert branch_after.memory.meta.revision == before_revision
        assert branch_after.memory.meta.compressed_through_revision == before_through
        assert len(branch_after.memory.summaries) == before_summary_count
        assert len(branch_after.memory.facts) == before_fact_count
        assert branch_after.memory.meta.in_flight is True

        read_conn = sqlite3.connect(db_path)
        try:
            row = read_conn.execute(
                "SELECT status FROM compression_runs WHERE run_id=?",
                (plan.run_id,),
            ).fetchone()
            assert row is not None
            assert row[0] == "prepared"
        finally:
            read_conn.close()
    finally:
        engine.close()


def test_complete_run_invalid_patch_rolls_back_when_terminal_persist_fails(monkeypatch, tmp_path):
    db_path = str(tmp_path / "terminal-fail-invalid.sqlite3")
    engine = MemoryEngine(_cfg(db_path))
    try:
        turn = engine.add_turn("main", "user", "hello")
        plan = engine.state.prepare_run(
            branch_id="main",
            current_query="hello",
            mode="light",
            relevance_threshold=0.45,
            recent_n=0,
            light_old_turns=10,
        )
        assert plan is not None

        branch = engine.state.branches["main"]
        before_meta = copy.deepcopy(branch.memory.meta)
        before_pending = branch.pending_rerun

        store = engine.state.store
        assert store is not None

        def _boom(*args, **kwargs):
            _ = args, kwargs
            raise OSError("terminal write failed")

        monkeypatch.setattr(store, "persist_run_terminal_state", _boom)

        with pytest.raises(OSError):
            engine.state.complete_run(
                plan=plan,
                patch=CompressionPatch(
                    branch_id="main",
                    facts=[],
                    summary="",
                    relevance={},
                    compressed_turn_ids=[],
                    mode="light",
                ),
                duration_ms=10,
            )

        branch_after = engine.state.branches["main"]
        assert branch_after.memory.meta == before_meta
        assert branch_after.pending_rerun == before_pending
    finally:
        engine.close()


def test_complete_run_rolls_back_on_db_cas_guard_failure(tmp_path):
    db_path = str(tmp_path / "cas-guard-fail.sqlite3")
    engine = MemoryEngine(_cfg(db_path))
    try:
        turn = engine.add_turn("main", "user", "budget is $20,000")
        plan = engine.state.prepare_run(
            branch_id="main",
            current_query="budget",
            mode="light",
            relevance_threshold=0.45,
            recent_n=0,
            light_old_turns=10,
        )
        assert plan is not None

        branch = engine.state.branches["main"]
        before_revision = branch.memory.meta.revision
        before_through = branch.memory.meta.compressed_through_revision
        assert branch.memory.meta.in_flight is True

        conn = sqlite3.connect(db_path)
        try:
            conn.execute("DELETE FROM run_leases WHERE branch_id=?", ("main",))
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(RuntimeError, match="missing_lease"):
            engine.state.complete_run(
                plan=plan,
                patch=CompressionPatch(
                    branch_id="main",
                    facts=["budget is $20,000"],
                    summary="Budget set",
                    relevance={turn.id: 1.0},
                    compressed_turn_ids=[turn.id],
                    mode="light",
                ),
                duration_ms=10,
            )

        branch_after = engine.state.branches["main"]
        assert branch_after.memory.meta.revision == before_revision
        assert branch_after.memory.meta.compressed_through_revision == before_through
        assert branch_after.memory.meta.in_flight is True
    finally:
        engine.close()
