from agcompress_core.resolver import apply_fact_candidate
from agcompress_core.types import MemoryState


def _embed_stub(text: str) -> list[float]:
    vectors = {
        "budget": [1.0, 0.0],
        "deadline": [0.0, 1.0],
        "spend_cap": [0.99, 0.01],
        "allocation_rule": [0.7, 0.7],
    }
    return vectors.get(text, [0.0, 0.0])


def test_high_confidence_dynamic_mapping_merges_to_existing_canonical_key():
    memory = MemoryState(branch_id="main")
    apply_fact_candidate(
        memory,
        {"op": "create", "type": "constraint", "entity": "main", "attribute": "budget", "value": "20k", "qualifiers": ""},
        source_turn_ids=["1"],
    )
    apply_fact_candidate(
        memory,
        {"op": "update", "type": "constraint", "entity": "main", "attribute": "spend cap", "value": "25k", "qualifiers": ""},
        source_turn_ids=["2"],
        embed_fn=_embed_stub,
        similarity_threshold=0.85,
        similarity_margin=0.05,
    )

    assert memory.slots["constraint:main:budget:"].value == "25k"
    decision = memory.attribute_aliases["spend_cap"]
    assert decision.canonical_attribute == "budget"
    assert decision.method == "dynamic"
    assert decision.needs_resolution is False


def test_low_confidence_dynamic_mapping_creates_new_key_and_marks_resolution():
    memory = MemoryState(branch_id="main")
    apply_fact_candidate(
        memory,
        {"op": "create", "type": "constraint", "entity": "main", "attribute": "budget", "value": "20k", "qualifiers": ""},
        source_turn_ids=["1"],
    )
    apply_fact_candidate(
        memory,
        {"op": "create", "type": "constraint", "entity": "main", "attribute": "allocation rule", "value": "finance-policy", "qualifiers": ""},
        source_turn_ids=["2"],
        embed_fn=_embed_stub,
        similarity_threshold=0.85,
        similarity_margin=0.05,
    )

    assert "constraint:main:allocation_rule:" in memory.slots
    decision = memory.attribute_aliases["allocation_rule"]
    assert decision.canonical_attribute == "allocation_rule"
    assert decision.method == "new"
    assert decision.needs_resolution is True


def test_cached_alias_decision_reused_without_embedding_call():
    memory = MemoryState(branch_id="main")
    apply_fact_candidate(
        memory,
        {"op": "create", "type": "constraint", "entity": "main", "attribute": "budget", "value": "20k", "qualifiers": ""},
        source_turn_ids=["1"],
    )
    apply_fact_candidate(
        memory,
        {"op": "update", "type": "constraint", "entity": "main", "attribute": "spend cap", "value": "25k", "qualifiers": ""},
        source_turn_ids=["2"],
        embed_fn=_embed_stub,
        similarity_threshold=0.85,
        similarity_margin=0.05,
    )

    apply_fact_candidate(
        memory,
        {"op": "update", "type": "constraint", "entity": "main", "attribute": "spend cap", "value": "30k", "qualifiers": ""},
        source_turn_ids=["3"],
        embed_fn=None,
    )

    assert memory.slots["constraint:main:budget:"].value == "30k"


def test_lexical_containment_maps_to_existing_canonical_attribute():
    memory = MemoryState(branch_id="main")
    apply_fact_candidate(
        memory,
        {"op": "create", "type": "constraint", "entity": "main", "attribute": "initial budget", "value": "20k", "qualifiers": ""},
        source_turn_ids=["1"],
    )
    apply_fact_candidate(
        memory,
        {"op": "update", "type": "constraint", "entity": "main", "attribute": "budget", "value": "25k", "qualifiers": ""},
        source_turn_ids=["2"],
    )

    assert "constraint:main:initial_budget:" in memory.slots
    assert "constraint:main:budget:" not in memory.slots
    assert memory.slots["constraint:main:initial_budget:"].value == "25k"


def test_type_drift_reuses_existing_slot_key_for_same_entity_and_attribute():
    memory = MemoryState(branch_id="main")
    apply_fact_candidate(
        memory,
        {"op": "create", "type": "goal", "entity": "main", "attribute": "owner", "value": "Alex", "qualifiers": ""},
        source_turn_ids=["1"],
    )
    apply_fact_candidate(
        memory,
        {"op": "update", "type": "constraint", "entity": "main", "attribute": "owner", "value": "Priya", "qualifiers": ""},
        source_turn_ids=["2"],
    )

    assert "goal:main:owner:" in memory.slots
    assert "constraint:main:owner:" not in memory.slots
    assert memory.slots["goal:main:owner:"].value == "Priya"
