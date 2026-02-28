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
