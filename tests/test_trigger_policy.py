from agcompress_core import MemoryConfig, MemoryEngine


def test_no_compression_when_below_threshold():
    engine = MemoryEngine(MemoryConfig(model_context_window=999999))
    engine.add_turn("main", "user", "short")
    assert engine._decide_mode("main") == "none"
