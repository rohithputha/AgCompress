from agcompress_core.config import MemoryConfig
from agcompress_core.signals import DriftSignalCollector, RunSignalInput


def test_rebase_trigger_after_consecutive_signal_breaches():
    cfg = MemoryConfig(signal_trigger_streak=3, signal_correction_rate_threshold=0.25)
    c = DriftSignalCollector(cfg)

    decision = None
    for i in range(3):
        decision = c.record_and_decide(
            RunSignalInput(
                branch_id="main",
                run_id=f"r{i}",
                upserts=2,
                supersedes=1,
                retracts=0,
                active_slots=10,
                slot_flips=0,
                raw_tokens=1000,
                compressed_tokens=350,
                memory_items_injected=10,
                memory_items_useful=7,
                shadow_rebase_diff=2,
            )
        )

    assert decision is not None
    assert decision.should_rebase is True
    assert decision.full_rebase_from_start is True
    assert "correction_rate" in decision.triggers
