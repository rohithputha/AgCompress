from __future__ import annotations

import time

from agcompress_core import MemoryConfig, MemoryEngine


def _cfg(
    db_path: str,
    *,
    enable_async: bool,
    enable_startup_auto_rerun: bool = True,
    lease_ttl_ms: int = 30000,
) -> MemoryConfig:
    return MemoryConfig(
        model_context_window=999999,
        persistence_db_path=db_path,
        enable_async_compression=enable_async,
        enable_startup_auto_rerun=enable_startup_auto_rerun,
        persistence_lease_ttl_ms=lease_ttl_ms,
    )


def test_startup_auto_rerun_schedules_dirty_branch(monkeypatch, tmp_path):
    db_path = str(tmp_path / "startup-rerun.sqlite3")

    writer = MemoryEngine(_cfg(db_path, enable_async=False))
    writer.add_turn("main", "user", "Need memory compression rerun")
    writer.close()

    calls: list[tuple[str, str]] = []

    def _fake_maybe_compress_async(self, branch_id: str, current_query: str) -> None:
        calls.append((branch_id, current_query))

    monkeypatch.setattr(MemoryEngine, "maybe_compress_async", _fake_maybe_compress_async)

    reader = MemoryEngine(_cfg(db_path, enable_async=True, enable_startup_auto_rerun=True))
    try:
        assert calls == [("main", "Need memory compression rerun")]
    finally:
        reader.close()


def test_startup_auto_rerun_respects_disable_flag(monkeypatch, tmp_path):
    db_path = str(tmp_path / "startup-rerun-off.sqlite3")

    writer = MemoryEngine(_cfg(db_path, enable_async=False))
    writer.add_turn("main", "user", "Need memory compression rerun")
    writer.close()

    calls: list[tuple[str, str]] = []

    def _fake_maybe_compress_async(self, branch_id: str, current_query: str) -> None:
        calls.append((branch_id, current_query))

    monkeypatch.setattr(MemoryEngine, "maybe_compress_async", _fake_maybe_compress_async)

    reader = MemoryEngine(_cfg(db_path, enable_async=True, enable_startup_auto_rerun=False))
    try:
        assert calls == []
    finally:
        reader.close()


def test_startup_auto_rerun_delayed_for_unexpired_lease(monkeypatch, tmp_path):
    db_path = str(tmp_path / "startup-rerun-delayed.sqlite3")

    writer = MemoryEngine(_cfg(db_path, enable_async=False, lease_ttl_ms=150))
    writer.add_turn("main", "user", "Need delayed lease recovery")
    plan = writer.state.prepare_run(
        branch_id="main",
        current_query="Need delayed lease recovery",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert plan is not None
    writer.close()

    calls: list[tuple[str, str]] = []

    def _fake_maybe_compress_async(self, branch_id: str, current_query: str) -> None:
        calls.append((branch_id, current_query))

    monkeypatch.setattr(MemoryEngine, "maybe_compress_async", _fake_maybe_compress_async)

    reader = MemoryEngine(_cfg(db_path, enable_async=True, enable_startup_auto_rerun=True, lease_ttl_ms=150))
    try:
        assert calls == []
        time.sleep(0.35)
        assert calls == [("main", "Need delayed lease recovery")]
    finally:
        reader.close()
