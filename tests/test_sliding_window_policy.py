from agcompress_core.assembler import assemble_context
from agcompress_core.types import FactSlot, MemoryState, MemorySummary, Message


def _turn(i: int, content: str) -> Message:
    return Message(
        id=str(i),
        branch_id="main",
        role="user" if i % 2 else "assistant",
        content=content,
        sequence_no=i,
    )


def test_boundary_starts_at_compressed_through_plus_one():
    history = [_turn(i, f"turn {i}") for i in range(1, 11)]
    memory = MemoryState(branch_id="main")
    memory.meta.compressed_through_revision = 5

    payload = assemble_context(
        history,
        memory,
        "latest",
        32000,
        raw_window_token_limit=5000,
    )

    assert payload.selected_turn_ids == ["6", "7", "8", "9", "10"]


def test_latest_first_fill_when_token_cap_is_small():
    # Each turn is ~40 words * 1.33 ≈ 53 tokens + 4 overhead = ~57 tokens.
    # With a 70-token limit only one turn should fit, chosen from the newest end.
    history = [_turn(i, f"turn {i} " + "heavy " * 40) for i in range(1, 9)]
    memory = MemoryState(branch_id="main")

    payload = assemble_context(
        history,
        memory,
        "latest",
        32000,
        raw_window_token_limit=70,
    )

    # Fill starts from latest backward.
    assert len(payload.selected_turn_ids) >= 1
    assert payload.selected_turn_ids[-1] == "8"


def test_oversized_message_is_trimmed_into_head_tail_claims():
    # 4000 words ≈ 5320 tokens — well above the 2500-token limit.
    content = " ".join(f"word{i}" for i in range(4000))
    history = [_turn(1, content)]
    memory = MemoryState(branch_id="main")

    payload = assemble_context(
        history,
        memory,
        "topic",
        32000,
        raw_window_token_limit=2500,
    )

    # The window must contain at least one chunk.
    assert len(payload.messages) >= 1
    # Oversized turns are represented by a trimmed projection.
    msg = payload.messages[0]
    assert "[TRIMMED]" in msg.content
    assert "HEAD:" in msg.content
    assert "TAIL:" in msg.content
    assert msg.id == "1"


def test_force_keep_last_k_turns_from_latest_end():
    history = [_turn(i, f"turn {i}") for i in range(1, 11)]
    memory = MemoryState(branch_id="main")
    memory.recent_window = 6

    payload = assemble_context(
        history,
        memory,
        "latest",
        32000,
        raw_window_token_limit=120,
    )

    selected_ids = set(payload.selected_turn_ids)
    # Newest turns are prioritized and kept even under small budgets.
    for tid in {"10", "9", "8"}:
        assert tid in selected_ids


def test_appendix_precedence_order_is_raw_then_slots_then_summary():
    history = [_turn(1, "latest raw statement")]
    memory = MemoryState(branch_id="main")
    memory.slots["goal:main:goal:"] = FactSlot(
        slot_key="goal:main:goal:",
        branch_id="main",
        value="Ship v1",
        value_type="goal",
    )
    memory.summaries.append(
        MemorySummary(
            id="s1",
            branch_id="main",
            text="Older compressed summary text.",
            source_turn_range={"from": 1, "to": 1},
        )
    )

    payload = assemble_context(
        history,
        memory,
        "goal",
        32000,
        raw_window_token_limit=100,
    )
    appendix = payload.system_appendix
    i_raw = appendix.find("## SLIDING RAW WINDOW")
    i_slots = appendix.find("## ACTIVE SLOT TRUTH")
    i_summary = appendix.find("## COMPRESSED SUMMARY")
    assert i_raw >= 0 and i_slots > i_raw and i_summary > i_slots
