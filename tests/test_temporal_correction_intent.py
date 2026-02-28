from agcompress_core.resolver import apply_fact_candidate
from agcompress_core.types import MemoryState


def test_retract_removes_slot_from_prompt_truth():
    memory = MemoryState(branch_id="main")
    apply_fact_candidate(
        memory,
        {"op": "create", "type": "constraint", "entity": "main", "attribute": "budget", "value": "$500", "qualifiers": ""},
        source_turn_ids=["1"],
    )
    apply_fact_candidate(
        memory,
        {"op": "retract", "type": "constraint", "entity": "main", "attribute": "budget", "value": "", "qualifiers": ""},
        source_turn_ids=["2"],
    )

    slot = memory.slots["constraint:main:budget:"]
    assert slot.status == "retracted"
