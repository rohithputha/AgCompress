from agcompress_core.assembler import assemble_context
from agcompress_core.types import MemoryState, Message


def test_recent_window_always_kept():
    history = [
        Message(id=str(i), branch_id="main", role="user" if i % 2 == 0 else "assistant", content=f"turn {i}")
        for i in range(10)
    ]
    memory = MemoryState(branch_id="main", recent_window=6, relevance_threshold=0.45)
    payload = assemble_context(history, memory, "turn 9", 32000)
    recent_ids = {str(i) for i in range(4, 10)}
    assert recent_ids.issubset(set(payload.selected_turn_ids))
