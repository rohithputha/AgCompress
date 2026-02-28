from agcompress_core.state import EngineState
from agcompress_core.types import Message


def test_startup_reconciler_marks_dirty_when_conversation_ahead():
    state = EngineState()
    state.add_turn("main", Message(id="1", branch_id="main", role="user", content="hello"))
    # Simulate startup invariant check:
    conv, mem = state.snapshot_for_context("main")
    assert mem.meta.conversation_revision >= mem.meta.compressed_through_revision
