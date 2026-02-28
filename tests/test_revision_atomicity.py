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
        compressed_turn_ids=["u1"],
        mode="light",
    )
    merged, should_rerun, _ = state.complete_run(plan=plan, patch=patch, duration_ms=10)
    assert merged is True
    assert should_rerun is True


def test_invalid_patch_is_rejected_and_marks_rerun():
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

    patch = CompressionPatch(
        branch_id="main",
        facts=[],
        summary="",
        relevance={},
        compressed_turn_ids=[],
        mode="light",
    )
    merged, should_rerun, _ = state.complete_run(plan=plan, patch=patch, duration_ms=10)
    assert merged is False
    assert should_rerun is True


def test_prepare_run_respects_token_budget():
    state = EngineState()
    for i in range(1, 4):
        state.add_turn("main", Message(id=f"u{i}", branch_id="main", role="user", content=" ".join(["heavy"] * 40)))

    plan = state.prepare_run(
        branch_id="main",
        current_query="heavy",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
        light_old_turn_token_budget=70,
    )
    assert plan is not None
    assert len(plan.old_turns) == 1


def test_complete_run_applies_retention_caps_for_raw_facts_and_summaries():
    state = EngineState()
    state.add_turn("main", Message(id="u1", branch_id="main", role="user", content="hello"))

    plan1 = state.prepare_run(
        branch_id="main",
        current_query="hello",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert plan1 is not None
    patch1 = CompressionPatch(
        branch_id="main",
        facts=["f1", "f2", "f3"],
        summary="s1",
        relevance={"0": 0.2},
        compressed_turn_ids=["u1"],
        mode="light",
    )
    merged1, _, _ = state.complete_run(
        plan=plan1,
        patch=patch1,
        duration_ms=10,
        max_summaries_retained=1,
        max_raw_facts_retained=2,
    )
    assert merged1 is True

    state.add_turn("main", Message(id="u2", branch_id="main", role="user", content="follow up"))
    plan2 = state.prepare_run(
        branch_id="main",
        current_query="follow up",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert plan2 is not None
    patch2 = CompressionPatch(
        branch_id="main",
        facts=["f4"],
        summary="s2",
        relevance={"0": 0.2},
        compressed_turn_ids=["u2"],
        mode="light",
    )
    merged2, _, _ = state.complete_run(
        plan=plan2,
        patch=patch2,
        duration_ms=10,
        max_summaries_retained=1,
        max_raw_facts_retained=2,
    )
    assert merged2 is True

    memory = state.branches["main"].memory
    raw_facts = [f for f in memory.facts if f.fact_key.startswith("raw:")]
    assert len(raw_facts) <= 2
    assert len(memory.summaries) == 1


def test_partial_coverage_patch_advances_watermark_only_to_covered_turn():
    state = EngineState()
    for i in range(1, 4):
        state.add_turn("main", Message(id=f"u{i}", branch_id="main", role="user", content=f"m{i}"))

    plan = state.prepare_run(
        branch_id="main",
        current_query="m",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert plan is not None
    assert [t.id for t in plan.old_turns] == ["u1", "u2", "u3"]

    patch = CompressionPatch(
        branch_id="main",
        facts=["f"],
        summary="ok",
        relevance={"0": 0.1},
        compressed_turn_ids=["u1"],
        mode="light",
    )
    merged, _, _ = state.complete_run(plan=plan, patch=patch, duration_ms=10)
    assert merged is True
    assert state.branches["main"].memory.meta.compressed_through_revision == 1


def test_record_failure_sets_backoff_and_blocks_immediate_prepare_run():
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

    accepted, _, retry_delay_ms = state.record_failure(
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
    assert retry_delay_ms >= 150

    blocked = state.prepare_run(
        branch_id="main",
        current_query="hello",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert blocked is None


def test_max_consecutive_failures_pauses_until_new_user_turn():
    state = EngineState()
    state.add_turn("main", Message(id="u1", branch_id="main", role="user", content="hello"))

    # Trigger first failure.
    plan1 = state.prepare_run(
        branch_id="main",
        current_query="hello",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert plan1 is not None
    accepted1, _, retry_delay1 = state.record_failure(
        branch_id="main",
        run_id=plan1.run_id,
        backoff_base_ms=100,
        backoff_max_ms=1000,
        jitter_ratio=0.0,
        min_retry_interval_ms=100,
        max_consecutive_failures=2,
        failure_cooldown_ms=5000,
    )
    assert accepted1 is True
    assert retry_delay1 is not None

    # Force next retry window to open, then trigger second failure -> pause.
    b = state.branches["main"]
    b.next_retry_not_before_ms = 0
    plan2 = state.prepare_run(
        branch_id="main",
        current_query="hello",
        mode="light",
        relevance_threshold=0.45,
        recent_n=0,
        light_old_turns=10,
    )
    assert plan2 is not None
    accepted2, _, retry_delay2 = state.record_failure(
        branch_id="main",
        run_id=plan2.run_id,
        backoff_base_ms=100,
        backoff_max_ms=1000,
        jitter_ratio=0.0,
        min_retry_interval_ms=100,
        max_consecutive_failures=2,
        failure_cooldown_ms=5000,
    )
    assert accepted2 is True
    assert retry_delay2 is None
    assert b.compression_paused_until_user_turn is True

    # A new user turn unpauses compression.
    state.add_turn("main", Message(id="u2", branch_id="main", role="user", content="new info"))
    assert b.compression_paused_until_user_turn is False
    assert b.consecutive_failures == 0
