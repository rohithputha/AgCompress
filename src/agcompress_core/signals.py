from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

from .config import MemoryConfig


@dataclass(slots=True)
class RunSignalInput:
    branch_id: str
    run_id: str
    upserts: int
    supersedes: int
    retracts: int
    active_slots: int
    slot_flips: int
    raw_tokens: int
    compressed_tokens: int
    memory_items_injected: int
    memory_items_useful: int
    shadow_rebase_diff: Optional[int] = None


@dataclass(slots=True)
class DriftSample:
    branch_id: str
    run_id: str
    correction_rate: float
    slot_flip_rate: float
    compression_efficiency: float
    context_utility_rate: float
    shadow_rebase_diff: Optional[int]


@dataclass(slots=True)
class DriftDecision:
    should_rebase: bool
    triggers: List[str]
    sample: DriftSample
    # When True, orchestrator must run full rebase compression from
    # conversation start -> latest revision for this branch.
    full_rebase_from_start: bool = False


class DriftSignalCollector:
    def __init__(self, cfg: MemoryConfig) -> None:
        self._cfg = cfg
        self._samples: Dict[str, Deque[DriftSample]] = defaultdict(
            lambda: deque(maxlen=max(1, cfg.signal_window_runs))
        )
        self._streaks: Dict[str, Dict[str, int]] = defaultdict(dict)
        self._prev_efficiency: Dict[str, float] = {}

    def record_and_decide(self, r: RunSignalInput) -> DriftDecision:
        correction_rate = (r.supersedes + r.retracts) / max(r.upserts, 1)
        slot_flip_rate = r.slot_flips / max(r.active_slots, 1)
        compression_efficiency = r.compressed_tokens / max(r.raw_tokens, 1)
        context_utility_rate = r.memory_items_useful / max(r.memory_items_injected, 1)

        sample = DriftSample(
            branch_id=r.branch_id,
            run_id=r.run_id,
            correction_rate=correction_rate,
            slot_flip_rate=slot_flip_rate,
            compression_efficiency=compression_efficiency,
            context_utility_rate=context_utility_rate,
            shadow_rebase_diff=r.shadow_rebase_diff,
        )
        self._samples[r.branch_id].append(sample)

        breaches: List[str] = []
        if correction_rate > self._cfg.signal_correction_rate_threshold:
            breaches.append("correction_rate")
        if slot_flip_rate > self._cfg.signal_slot_flip_rate_threshold:
            breaches.append("slot_flip_rate")
        if (
            r.shadow_rebase_diff is not None
            and r.shadow_rebase_diff > self._cfg.signal_shadow_diff_threshold
        ):
            breaches.append("shadow_rebase_diff")

        prev_eff = self._prev_efficiency.get(r.branch_id)
        if prev_eff is not None and prev_eff > 0:
            relative_drop = (compression_efficiency - prev_eff) / prev_eff
            if relative_drop > self._cfg.signal_efficiency_drop_threshold:
                breaches.append("compression_efficiency_drop")
        self._prev_efficiency[r.branch_id] = compression_efficiency

        streaks = self._streaks[r.branch_id]
        keys = {
            "correction_rate",
            "slot_flip_rate",
            "shadow_rebase_diff",
            "compression_efficiency_drop",
        }
        for key in keys:
            streaks[key] = streaks.get(key, 0) + 1 if key in breaches else 0

        triggers = [k for k, v in streaks.items() if v >= self._cfg.signal_trigger_streak]
        return DriftDecision(
            should_rebase=bool(triggers),
            triggers=triggers,
            sample=sample,
            full_rebase_from_start=bool(triggers),
        )
