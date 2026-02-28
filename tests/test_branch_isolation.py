from agcompress_core import MemoryConfig, MemoryEngine


def test_branch_memory_isolated():
    engine = MemoryEngine(MemoryConfig(model_context_window=999999))
    engine.add_turn("branch-a", "user", "A1")
    engine.add_turn("branch-b", "user", "B1")

    ctx_a = engine.get_context("branch-a", "A1")
    ctx_b = engine.get_context("branch-b", "B1")

    assert all(m.branch_id == "branch-a" for m in ctx_a.messages)
    assert all(m.branch_id == "branch-b" for m in ctx_b.messages)
