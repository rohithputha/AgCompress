from agcompress_core.resolver import apply_fact_candidate
from agcompress_core.types import MemoryState


def test_goal_update_supersedes_previous_active_slot():
    memory = MemoryState(branch_id="main")
    apply_fact_candidate(
        memory,
        {"op": "create", "type": "goal", "entity": "main", "attribute": "goal", "value": "Launch MVP", "qualifiers": ""},
        source_turn_ids=["1"],
    )
    apply_fact_candidate(
        memory,
        {"op": "update", "type": "goal", "entity": "main", "attribute": "goal", "value": "Ship prototype first", "qualifiers": ""},
        source_turn_ids=["2"],
    )

    slot = memory.slots["goal:main:goal:"]
    assert slot.value == "Ship prototype first"
    assert slot.status == "active"
    assert any(ev.op == "supersede" for ev in memory.change_log)
