from agcompress_core.scoring import score_turns
from agcompress_core.types import Message


def test_score_turns_returns_scores():
    turns = [
        Message(id="1", branch_id="main", role="user", content="button spacing and navbar"),
        Message(id="2", branch_id="main", role="assistant", content="use 8px grid"),
    ]
    scores = score_turns("navbar spacing", turns)
    assert len(scores) == 2
    assert all(0.0 <= s.final_score <= 1.0 for s in scores)
