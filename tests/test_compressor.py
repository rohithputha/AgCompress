from agcompress_core.compressor import run_single_pass_compression
from agcompress_core.types import Message


def _turn(i: int, content: str = "t") -> Message:
    return Message(id=str(i), branch_id="main", role="user", content=content, sequence_no=i)


def test_compressor_falls_back_on_empty_summary():
    def fake_generate(_prompt: str) -> str:
        return '{"relevance":{"0":0.2},"facts":["f"],"summary":""}'

    patch = run_single_pass_compression(
        branch_id="main",
        current_query="q",
        old_turns=[_turn(1)],
        mode="light",
        relevance_threshold=0.45,
        generate_fn=fake_generate,
    )

    assert patch.summary


def test_compressor_marks_full_old_turn_batch_as_compressed():
    def fake_generate(_prompt: str) -> str:
        return '{"relevance":{"0":0.2,"1":0.9},"facts":["f"],"summary":"ok"}'

    patch = run_single_pass_compression(
        branch_id="main",
        current_query="q",
        old_turns=[_turn(1), _turn(2)],
        mode="light",
        relevance_threshold=0.45,
        generate_fn=fake_generate,
    )

    assert patch.compressed_turn_ids == ["1", "2"]


def test_compressor_falls_back_when_relevance_keys_are_unusable():
    def fake_generate(_prompt: str) -> str:
        return '{"relevance":{"turn-A":"high"},"facts":[],"summary":"ok"}'

    patch = run_single_pass_compression(
        branch_id="main",
        current_query="q",
        old_turns=[_turn(1), _turn(2)],
        mode="light",
        relevance_threshold=0.45,
        generate_fn=fake_generate,
    )

    assert set(patch.relevance.keys()) == {"0", "1"}
    assert patch.summary == "ok"


def test_compressor_trims_prompt_turns_when_budget_is_small():
    seen_prompt = {"text": ""}

    def fake_generate(prompt: str) -> str:
        seen_prompt["text"] = prompt
        return '{"relevance":{"0":0.2},"facts":[],"summary":"ok"}'

    run_single_pass_compression(
        branch_id="main",
        current_query="q",
        old_turns=[_turn(1, " ".join(["verylong"] * 400))],
        mode="light",
        relevance_threshold=0.45,
        generate_fn=fake_generate,
        compression_prompt_token_budget=120,
    )

    assert "[TRIMMED]" in seen_prompt["text"]
