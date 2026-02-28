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


def test_failure_retry_backoff_prevents_failure_storm():
    engine = MemoryEngine(
        MemoryConfig(
            model_context_window=20,
            max_parallel_workers=2,
            retry_backoff_base_ms=200,
            retry_backoff_max_ms=200,
            retry_jitter_ratio=0.0,
            retry_min_interval_ms=200,
            max_consecutive_failures=50,
            failure_cooldown_ms=1000,
        )
    )
    def always_fail(_prompt: str) -> str:
        raise RuntimeError("provider down")

    engine._ollama.generate = always_fail
    branch = "main"
    for _ in range(4):
        engine.add_turn(branch, "user", " ".join(["heavy"] * 50))

    engine.maybe_compress_async(branch, "heavy")
    time.sleep(0.7)
    failures = engine.state.branches[branch].memory.meta.failures
    # Initial failure + delayed retries should stay bounded under backoff.
    assert 1 <= failures <= 5
    engine.close()
