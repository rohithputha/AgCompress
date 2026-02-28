from agcompress_core import MemoryConfig, MemoryEngine
from agcompress_core.resolver import apply_fact_candidate


def test_fork_isolated_after_snapshot():
    engine = MemoryEngine(MemoryConfig(model_context_window=999999))
    engine.add_turn("parent", "user", "P1")
    engine.add_turn("parent", "assistant", "P2")
    engine.fork_branch("parent", "child")

    engine.add_turn("child", "user", "C3")
    parent_ctx = engine.get_context("parent", "P2")
    child_ctx = engine.get_context("child", "C3")

    assert any("C3" in m.content for m in child_ctx.messages)
    assert not any("C3" in m.content for m in parent_ctx.messages)


def test_fork_rewrites_nested_memory_branch_ids():
    engine = MemoryEngine(MemoryConfig(model_context_window=999999))
    engine.add_turn("parent", "user", "Budget is 20k")
    parent_memory = engine.state.branches["parent"].memory
    apply_fact_candidate(
        parent_memory,
        {
            "op": "create",
            "type": "constraint",
            "entity": "main",
            "attribute": "budget",
            "value": "20k",
            "qualifiers": "",
        },
        source_turn_ids=["1"],
    )

    engine.fork_branch("parent", "child")
    child_memory = engine.state.branches["child"].memory

    assert child_memory.branch_id == "child"
    assert all(s.branch_id == "child" for s in child_memory.slots.values())
    assert all(e.branch_id == "child" for e in child_memory.evidence_log)
    assert all(c.branch_id == "child" for c in child_memory.change_log)
