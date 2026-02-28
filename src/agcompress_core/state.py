from __future__ import annotations

import copy
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .persistence import PersistedBranch, SQLitePersistence
from .resolver import apply_fact_candidate
from .rwlock import RWLock
from .token_estimator import estimate_tokens_for_text
from .types import CompressionMeta, CompressionRunPlan, MemoryFact, MemoryState, MemorySummary, Message


@dataclass(slots=True)
class BranchState:
    branch_id: str
    parent_branch_id: str | None = None
    fork_revision: int = 0
    conversation: List[Message] = field(default_factory=list)
    memory: MemoryState = field(init=False)
    pending_rerun: bool = False
    latest_query: str = ""
    consecutive_failures: int = 0
    next_retry_not_before_ms: int = 0
    compression_paused_until_user_turn: bool = False
    lease_expires_at_ms: int = 0

    def __post_init__(self) -> None:
        self.memory = MemoryState(branch_id=self.branch_id)


@dataclass(slots=True)
class EngineState:
    branches: Dict[str, BranchState] = field(default_factory=dict)
    lock: RWLock = field(default_factory=RWLock)
    store: SQLitePersistence | None = None

    def __post_init__(self) -> None:
        if self.store is None:
            return
        self.store.reconcile_startup()
        loaded = self.store.load_branches()
        self.branches = {branch_id: self._hydrate_branch(pb) for branch_id, pb in loaded.items()}

    def _hydrate_branch(self, persisted: PersistedBranch) -> BranchState:
        branch = BranchState(
            branch_id=persisted.branch_id,
            parent_branch_id=persisted.parent_branch_id,
            fork_revision=persisted.fork_revision,
        )
        branch.conversation = list(persisted.conversation)
        branch.memory = persisted.memory
        branch.pending_rerun = persisted.pending_rerun
        branch.latest_query = persisted.latest_query
        branch.consecutive_failures = persisted.consecutive_failures
        branch.next_retry_not_before_ms = persisted.next_retry_not_before_ms
        branch.compression_paused_until_user_turn = persisted.compression_paused_until_user_turn
        branch.lease_expires_at_ms = persisted.lease_expires_at_ms or 0
        return branch

    def _persist_branch_meta_locked(self, b: BranchState) -> None:
        if self.store is None:
            return
        self.store.persist_branch_meta(
            branch_id=b.branch_id,
            parent_branch_id=b.parent_branch_id,
            fork_revision=b.fork_revision,
            meta=b.memory.meta,
            latest_query=b.latest_query,
            pending_rerun=b.pending_rerun,
            consecutive_failures=b.consecutive_failures,
            next_retry_not_before_ms=b.next_retry_not_before_ms,
            compression_paused_until_user_turn=b.compression_paused_until_user_turn,
            compressed_turn_ids=b.memory.compressed_turn_ids,
        )

    def _persist_add_turn_locked(self, b: BranchState, turn: Message) -> None:
        if self.store is None:
            return
        self.store.persist_add_turn(
            branch_id=b.branch_id,
            parent_branch_id=b.parent_branch_id,
            fork_revision=b.fork_revision,
            turn=turn,
            meta=b.memory.meta,
            latest_query=b.latest_query,
            pending_rerun=b.pending_rerun,
            consecutive_failures=b.consecutive_failures,
            next_retry_not_before_ms=b.next_retry_not_before_ms,
            compression_paused_until_user_turn=b.compression_paused_until_user_turn,
            compressed_turn_ids=b.memory.compressed_turn_ids,
        )

    def _persist_prepare_run_locked(self, b: BranchState, plan: CompressionRunPlan) -> None:
        if self.store is None:
            return
        b.lease_expires_at_ms = self.store.persist_prepare_run(
            branch_id=b.branch_id,
            parent_branch_id=b.parent_branch_id,
            fork_revision=b.fork_revision,
            meta=b.memory.meta,
            latest_query=b.latest_query,
            pending_rerun=b.pending_rerun,
            consecutive_failures=b.consecutive_failures,
            next_retry_not_before_ms=b.next_retry_not_before_ms,
            compression_paused_until_user_turn=b.compression_paused_until_user_turn,
            compressed_turn_ids=b.memory.compressed_turn_ids,
            plan=plan,
        )

    def _persist_committed_run_locked(
        self,
        b: BranchState,
        *,
        plan: CompressionRunPlan,
        patch,
        duration_ms: int,
    ) -> None:
        if self.store is None:
            return
        self.store.persist_committed_run(
            branch_id=b.branch_id,
            parent_branch_id=b.parent_branch_id,
            fork_revision=b.fork_revision,
            memory=b.memory,
            meta=b.memory.meta,
            latest_query=b.latest_query,
            pending_rerun=b.pending_rerun,
            consecutive_failures=b.consecutive_failures,
            next_retry_not_before_ms=b.next_retry_not_before_ms,
            compression_paused_until_user_turn=b.compression_paused_until_user_turn,
            compressed_turn_ids=b.memory.compressed_turn_ids,
            plan=plan,
            patch=patch,
            duration_ms=duration_ms,
        )
        b.lease_expires_at_ms = 0

    def _persist_run_terminal_state_locked(
        self,
        b: BranchState,
        *,
        run_id: str,
        status: str,
        error: str | None,
        duration_ms: int | None,
    ) -> None:
        if self.store is None:
            return
        self.store.persist_run_terminal_state(
            branch_id=b.branch_id,
            parent_branch_id=b.parent_branch_id,
            fork_revision=b.fork_revision,
            meta=b.memory.meta,
            latest_query=b.latest_query,
            pending_rerun=b.pending_rerun,
            consecutive_failures=b.consecutive_failures,
            next_retry_not_before_ms=b.next_retry_not_before_ms,
            compression_paused_until_user_turn=b.compression_paused_until_user_turn,
            compressed_turn_ids=b.memory.compressed_turn_ids,
            run_id=run_id,
            status=status,
            error=error,
            duration_ms=duration_ms,
        )
        b.lease_expires_at_ms = 0

    def _persist_full_snapshot_locked(self, b: BranchState) -> None:
        if self.store is None:
            return
        self.store.persist_full_branch_snapshot(
            branch_id=b.branch_id,
            parent_branch_id=b.parent_branch_id,
            fork_revision=b.fork_revision,
            conversation=b.conversation,
            memory=b.memory,
            latest_query=b.latest_query,
            pending_rerun=b.pending_rerun,
            consecutive_failures=b.consecutive_failures,
            next_retry_not_before_ms=b.next_retry_not_before_ms,
            compression_paused_until_user_turn=b.compression_paused_until_user_turn,
            compressed_turn_ids=b.memory.compressed_turn_ids,
        )

    def add_turn(self, branch_id: str, turn: Message) -> None:
        with self.lock.write_lock():
            b = self.branches.setdefault(branch_id, BranchState(branch_id=branch_id))
            prev_meta = copy.deepcopy(b.memory.meta)
            prev_runtime = (
                b.pending_rerun,
                b.latest_query,
                b.consecutive_failures,
                b.next_retry_not_before_ms,
                b.compression_paused_until_user_turn,
            )
            prev_len = len(b.conversation)

            if turn.role == "user":
                # A new user turn resets cooldown/pause state so compression can resume.
                b.consecutive_failures = 0
                b.next_retry_not_before_ms = 0
                b.compression_paused_until_user_turn = False
            b.memory.meta.conversation_revision += 1
            turn.sequence_no = b.memory.meta.conversation_revision
            b.conversation.append(turn)
            b.memory.meta.dirty = True

            try:
                self._persist_add_turn_locked(b, turn)
            except Exception:
                b.memory.meta = prev_meta
                b.pending_rerun = prev_runtime[0]
                b.latest_query = prev_runtime[1]
                b.consecutive_failures = prev_runtime[2]
                b.next_retry_not_before_ms = prev_runtime[3]
                b.compression_paused_until_user_turn = prev_runtime[4]
                if len(b.conversation) > prev_len:
                    b.conversation.pop()
                raise

    def snapshot_for_context(self, branch_id: str):
        with self.lock.read_lock():
            b = self.branches.get(branch_id)
            if b is None:
                return ([], MemoryState(branch_id=branch_id))
            slim_memory = MemoryState(
                branch_id=b.memory.branch_id,
                facts=[f for f in b.memory.facts if f.status == "active"],
                slots=dict(b.memory.slots),
                summaries=list(b.memory.summaries[-1:]),
                recent_window=b.memory.recent_window,
                relevance_threshold=b.memory.relevance_threshold,
                compressed_turn_ids=list(b.memory.compressed_turn_ids),
                meta=CompressionMeta(
                    revision=b.memory.meta.revision,
                    conversation_revision=b.memory.meta.conversation_revision,
                    compressed_through_revision=b.memory.meta.compressed_through_revision,
                    dirty=b.memory.meta.dirty,
                    failures=b.memory.meta.failures,
                    in_flight=b.memory.meta.in_flight,
                    last_run_id=b.memory.meta.last_run_id,
                    last_mode=b.memory.meta.last_mode,
                    last_run_at=b.memory.meta.last_run_at,
                    last_duration_ms=b.memory.meta.last_duration_ms,
                ),
            )
            return (
                list(b.conversation),
                slim_memory,
            )

    def dirty_branches_for_rerun(self) -> list[tuple[str, str]]:
        with self.lock.read_lock():
            out: list[tuple[str, str]] = []
            for b in self.branches.values():
                if not b.memory.meta.dirty or b.memory.meta.in_flight:
                    continue
                query = b.latest_query.strip()
                if not query:
                    for turn in reversed(b.conversation):
                        if turn.role == "user" and turn.content.strip():
                            query = turn.content.strip()
                            break
                if not query and b.conversation:
                    query = b.conversation[-1].content.strip()
                out.append((b.branch_id, query))
            return out

    def startup_rerun_schedule(self) -> tuple[list[tuple[str, str]], list[tuple[str, str, int]]]:
        with self.lock.read_lock():
            immediate: list[tuple[str, str]] = []
            delayed: list[tuple[str, str, int]] = []
            now_ms = int(time.time() * 1000)
            for b in self.branches.values():
                if not b.memory.meta.dirty:
                    continue
                query = b.latest_query.strip()
                if not query:
                    for turn in reversed(b.conversation):
                        if turn.role == "user" and turn.content.strip():
                            query = turn.content.strip()
                            break
                if not query and b.conversation:
                    query = b.conversation[-1].content.strip()

                if not b.memory.meta.in_flight:
                    immediate.append((b.branch_id, query))
                    continue

                if b.lease_expires_at_ms > now_ms:
                    delayed.append((b.branch_id, query, max(50, b.lease_expires_at_ms - now_ms + 50)))
                else:
                    immediate.append((b.branch_id, query))
            return (immediate, delayed)

    def _refresh_from_store_if_needed_locked(self, b: BranchState) -> None:
        if self.store is None:
            return
        self.store.reconcile_startup()
        persisted = self.store.load_branch(b.branch_id)
        if persisted is None:
            return
        b.parent_branch_id = persisted.parent_branch_id
        b.fork_revision = persisted.fork_revision
        b.memory.meta = persisted.memory.meta
        b.pending_rerun = persisted.pending_rerun
        b.latest_query = persisted.latest_query or b.latest_query
        b.consecutive_failures = persisted.consecutive_failures
        b.next_retry_not_before_ms = persisted.next_retry_not_before_ms
        b.compression_paused_until_user_turn = persisted.compression_paused_until_user_turn
        b.lease_expires_at_ms = persisted.lease_expires_at_ms or 0

    def fork_branch(self, parent_branch_id: str, child_branch_id: str, fork_at_revision: Optional[int] = None) -> None:
        with self.lock.write_lock():
            if child_branch_id in self.branches:
                raise ValueError(f"Branch already exists: {child_branch_id}")

            parent = self.branches.setdefault(parent_branch_id, BranchState(branch_id=parent_branch_id))
            current = parent.memory.meta.conversation_revision
            point = fork_at_revision or current
            if point != current:
                raise NotImplementedError("Phase 1 supports forking only at the latest revision")

            child = copy.deepcopy(parent)
            child.branch_id = child_branch_id
            child.parent_branch_id = parent_branch_id
            child.fork_revision = point
            child.conversation = [t for t in child.conversation if t.sequence_no <= point]
            for t in child.conversation:
                t.branch_id = child_branch_id

            child.memory.branch_id = child_branch_id
            for f in child.memory.facts:
                f.branch_id = child_branch_id
            for s in child.memory.summaries:
                s.branch_id = child_branch_id
            for ts in child.memory.turn_scores:
                ts.branch_id = child_branch_id
            for slot in child.memory.slots.values():
                slot.branch_id = child_branch_id
            for ev in child.memory.evidence_log:
                ev.branch_id = child_branch_id
            for ch in child.memory.change_log:
                ch.branch_id = child_branch_id
            for aev in child.memory.attribute_alias_events:
                aev.branch_id = child_branch_id

            child.memory.meta.conversation_revision = point
            child.memory.meta.compressed_through_revision = min(
                child.memory.meta.compressed_through_revision,
                point,
            )
            child.memory.meta.dirty = (
                child.memory.meta.conversation_revision > child.memory.meta.compressed_through_revision
            )
            child.memory.meta.in_flight = False
            child.memory.meta.last_run_id = None
            child.pending_rerun = False
            child.latest_query = ""
            child.consecutive_failures = 0
            child.next_retry_not_before_ms = 0
            child.compression_paused_until_user_turn = False

            self.branches[child_branch_id] = child
            try:
                # Ensure parent row exists before child insert because child branch has FK to parent.
                self._persist_full_snapshot_locked(parent)
                self._persist_full_snapshot_locked(child)
            except Exception:
                self.branches.pop(child_branch_id, None)
                raise

    def _patch_is_acceptable(self, *, plan: CompressionRunPlan, patch) -> bool:
        if patch.branch_id != plan.branch_id:
            return False
        if not str(patch.summary).strip():
            return False
        if not patch.compressed_turn_ids:
            return False
        planned_turn_ids = {t.id for t in plan.old_turns}
        if not planned_turn_ids:
            return False
        if not set(patch.compressed_turn_ids).issubset(planned_turn_ids):
            return False
        if not (patch.relevance or patch.facts or patch.fact_candidates):
            return False
        return True

    def prepare_run(
        self,
        *,
        branch_id: str,
        current_query: str,
        mode: str,
        relevance_threshold: float,
        recent_n: int,
        light_old_turns: int,
        aggressive_old_turns: int = 20,
        light_old_turn_token_budget: int | None = None,
        aggressive_old_turn_token_budget: int | None = None,
    ) -> Optional[CompressionRunPlan]:
        with self.lock.write_lock():
            b = self.branches.setdefault(branch_id, BranchState(branch_id=branch_id))
            previous_query = b.latest_query
            b.latest_query = current_query
            b.memory.relevance_threshold = relevance_threshold

            if b.memory.meta.in_flight:
                now_ms = int(time.time() * 1000)
                if b.lease_expires_at_ms <= 0 or now_ms >= b.lease_expires_at_ms:
                    self._refresh_from_store_if_needed_locked(b)
                b.pending_rerun = True
                if b.memory.meta.in_flight:
                    self._persist_branch_meta_locked(b)
                    return None
                b.pending_rerun = False
            if b.compression_paused_until_user_turn:
                self._persist_branch_meta_locked(b)
                return None
            now_ms = int(time.time() * 1000)
            if now_ms < b.next_retry_not_before_ms:
                self._persist_branch_meta_locked(b)
                return None

            compressed_through = b.memory.meta.compressed_through_revision
            if recent_n <= 0:
                window_candidates = list(b.conversation)
            elif len(b.conversation) > recent_n:
                window_candidates = b.conversation[:-recent_n]
            elif len(b.conversation) > 1:
                # Preserve at least the newest turn when history is shorter than the recent window.
                window_candidates = b.conversation[:-1]
            else:
                window_candidates = []

            candidates = [t for t in window_candidates if t.sequence_no > compressed_through]
            if not candidates:
                self._persist_branch_meta_locked(b)
                return None
            if mode == "light":
                max_turns = max(1, light_old_turns)
                token_budget = light_old_turn_token_budget
            else:
                # Aggressive uses a larger batch but same oldest-first direction as light.
                # Progressive reruns advance through the history in cap-sized chunks.
                max_turns = max(1, aggressive_old_turns)
                token_budget = aggressive_old_turn_token_budget

            old_turns: list[Message] = []
            used_tokens = 0
            for turn in candidates:
                if len(old_turns) >= max_turns:
                    break
                est = estimate_tokens_for_text(turn.content) + 4
                if token_budget is not None:
                    if old_turns and used_tokens + est > token_budget:
                        break
                    if not old_turns and est > token_budget:
                        # Always make forward progress even if one turn is huge.
                        old_turns.append(turn)
                        break
                old_turns.append(turn)
                used_tokens += est
            if not old_turns:
                self._persist_branch_meta_locked(b)
                return None

            run_id = str(uuid.uuid4())
            prev_in_flight = b.memory.meta.in_flight
            prev_last_run_id = b.memory.meta.last_run_id
            prev_last_mode = b.memory.meta.last_mode

            b.memory.meta.in_flight = True
            b.memory.meta.last_run_id = run_id
            b.memory.meta.last_mode = "aggressive" if mode == "aggressive" else "light"

            existing_slots = {
                skey: s.value
                for skey, s in b.memory.slots.items()
                if s.status == "active"
            }

            plan = CompressionRunPlan(
                run_id=run_id,
                branch_id=branch_id,
                base_memory_revision=b.memory.meta.revision,
                base_conversation_revision=b.memory.meta.conversation_revision,
                target_through_revision=old_turns[-1].sequence_no,
                mode=b.memory.meta.last_mode,
                relevance_threshold=relevance_threshold,
                current_query=current_query,
                old_turns=list(old_turns),
                existing_slots=existing_slots,
            )

            try:
                self._persist_prepare_run_locked(b, plan)
            except Exception:
                b.memory.meta.in_flight = prev_in_flight
                b.memory.meta.last_run_id = prev_last_run_id
                b.memory.meta.last_mode = prev_last_mode
                b.latest_query = previous_query
                raise

            return plan

    def record_failure(
        self,
        *,
        branch_id: str,
        run_id: str,
        backoff_base_ms: int,
        backoff_max_ms: int,
        jitter_ratio: float,
        min_retry_interval_ms: int,
        max_consecutive_failures: int,
        failure_cooldown_ms: int,
    ) -> tuple[bool, str, int | None]:
        with self.lock.write_lock():
            b = self.branches.setdefault(branch_id, BranchState(branch_id=branch_id))
            if b.memory.meta.last_run_id != run_id:
                return (False, b.latest_query, None)
            prev_meta = copy.deepcopy(b.memory.meta)
            prev_pending_rerun = b.pending_rerun
            prev_consecutive_failures = b.consecutive_failures
            prev_next_retry_not_before_ms = b.next_retry_not_before_ms
            prev_pause = b.compression_paused_until_user_turn
            now_ms = int(time.time() * 1000)
            b.memory.meta.failures += 1
            b.memory.meta.in_flight = False
            b.consecutive_failures += 1

            if b.consecutive_failures >= max(1, max_consecutive_failures):
                cooldown_ms = max(min_retry_interval_ms, failure_cooldown_ms)
                b.compression_paused_until_user_turn = True
                b.next_retry_not_before_ms = now_ms + cooldown_ms
                b.pending_rerun = False
                try:
                    self._persist_run_terminal_state_locked(
                        b,
                        run_id=run_id,
                        status="failed",
                        error="failure_cooldown",
                        duration_ms=None,
                    )
                except Exception:
                    b.memory.meta = prev_meta
                    b.pending_rerun = prev_pending_rerun
                    b.consecutive_failures = prev_consecutive_failures
                    b.next_retry_not_before_ms = prev_next_retry_not_before_ms
                    b.compression_paused_until_user_turn = prev_pause
                    raise
                return (True, b.latest_query, None)

            base = max(1, backoff_base_ms)
            upper_bound = max(max(1, backoff_max_ms), min_retry_interval_ms)
            backoff = min(
                max(base * (2 ** max(b.consecutive_failures - 1, 0)), min_retry_interval_ms),
                upper_bound,
            )
            jitter_span = int(backoff * max(0.0, jitter_ratio))
            jitter = random.randint(-jitter_span, jitter_span) if jitter_span > 0 else 0
            delay_ms = max(min_retry_interval_ms, min(backoff + jitter, upper_bound))
            b.next_retry_not_before_ms = now_ms + delay_ms
            b.pending_rerun = True
            try:
                self._persist_run_terminal_state_locked(
                    b,
                    run_id=run_id,
                    status="failed",
                    error="run_exception",
                    duration_ms=None,
                )
            except Exception:
                b.memory.meta = prev_meta
                b.pending_rerun = prev_pending_rerun
                b.consecutive_failures = prev_consecutive_failures
                b.next_retry_not_before_ms = prev_next_retry_not_before_ms
                b.compression_paused_until_user_turn = prev_pause
                raise
            return (True, b.latest_query, delay_ms)

    def complete_run(
        self,
        *,
        plan: CompressionRunPlan,
        patch,
        duration_ms: int,
        attribute_embed_fn: Optional[Callable[[str], list[float]]] = None,
        attribute_similarity_threshold: float = 0.85,
        attribute_similarity_margin: float = 0.05,
        max_summaries_retained: int | None = None,
        max_raw_facts_retained: int | None = None,
    ) -> tuple[bool, bool, str]:
        with self.lock.write_lock():
            b = self.branches.setdefault(plan.branch_id, BranchState(branch_id=plan.branch_id))
            if b.memory.meta.last_run_id != plan.run_id:
                return (False, b.pending_rerun, b.latest_query)

            pre_meta_for_terminal = copy.deepcopy(b.memory.meta)
            pre_pending_for_terminal = b.pending_rerun
            pre_lease_for_terminal = b.lease_expires_at_ms

            incompatible = (
                patch.branch_id != plan.branch_id
                or b.memory.meta.revision != plan.base_memory_revision
            )
            if incompatible:
                b.memory.meta.in_flight = False
                b.pending_rerun = True
                try:
                    self._persist_run_terminal_state_locked(
                        b,
                        run_id=plan.run_id,
                        status="stale",
                        error="cas_mismatch",
                        duration_ms=duration_ms,
                    )
                except Exception:
                    b.memory.meta = pre_meta_for_terminal
                    b.pending_rerun = pre_pending_for_terminal
                    b.lease_expires_at_ms = pre_lease_for_terminal
                    raise
                return (False, True, b.latest_query or plan.current_query)

            if not self._patch_is_acceptable(plan=plan, patch=patch):
                b.memory.meta.failures += 1
                b.memory.meta.in_flight = False
                b.pending_rerun = True
                try:
                    self._persist_run_terminal_state_locked(
                        b,
                        run_id=plan.run_id,
                        status="failed",
                        error="invalid_patch",
                        duration_ms=duration_ms,
                    )
                except Exception:
                    b.memory.meta = pre_meta_for_terminal
                    b.pending_rerun = pre_pending_for_terminal
                    b.lease_expires_at_ms = pre_lease_for_terminal
                    raise
                return (False, True, b.latest_query or plan.current_query)

            now_ms = int(time.time() * 1000)
            pre_memory = copy.deepcopy(b.memory)
            pre_pending_rerun = b.pending_rerun
            pre_consecutive_failures = b.consecutive_failures
            pre_next_retry_not_before_ms = b.next_retry_not_before_ms
            pre_pause = b.compression_paused_until_user_turn

            # Deterministic temporal merge: slot replacement + evidence/changelog append-only.
            try:
                for c in patch.fact_candidates:
                    apply_fact_candidate(
                        b.memory,
                        candidate=c,
                        source_turn_ids=patch.compressed_turn_ids,
                        embed_fn=attribute_embed_fn,
                        similarity_threshold=attribute_similarity_threshold,
                        similarity_margin=attribute_similarity_margin,
                    )
                # Raw facts are freeform text strings — store each as a separate MemoryFact
                # without routing through apply_fact_candidate, which would collapse them all
                # into a single slot:main:note: key (only the last fact would survive).
                for raw_fact in patch.facts:
                    if raw_fact:
                        b.memory.facts.append(
                            MemoryFact(
                                id=str(uuid.uuid4()),
                                branch_id=plan.branch_id,
                                fact_key=f"raw:{uuid.uuid4().hex[:10]}",
                                text=raw_fact,
                                source_turn_ids=list(patch.compressed_turn_ids),
                                status="active",
                            )
                        )
                if max_raw_facts_retained is not None and max_raw_facts_retained >= 0:
                    non_raw_facts = [f for f in b.memory.facts if not f.fact_key.startswith("raw:")]
                    raw_facts = [f for f in b.memory.facts if f.fact_key.startswith("raw:")]
                    if len(raw_facts) > max_raw_facts_retained:
                        raw_facts = raw_facts[-max_raw_facts_retained:]
                    b.memory.facts = non_raw_facts + raw_facts

                b.memory.summaries.append(
                    MemorySummary(
                        id=str(uuid.uuid4()),
                        branch_id=plan.branch_id,
                        text=patch.summary,
                        source_turn_range={"from": 0, "to": max(0, len(b.conversation) - 1)},
                    )
                )
                if max_summaries_retained is not None and max_summaries_retained >= 0:
                    if len(b.memory.summaries) > max_summaries_retained:
                        b.memory.summaries = b.memory.summaries[-max_summaries_retained:]
                b.memory.compressed_turn_ids.extend(patch.compressed_turn_ids)
                b.memory.meta.revision += 1
                b.memory.meta.in_flight = False
                b.consecutive_failures = 0
                b.next_retry_not_before_ms = 0
                b.compression_paused_until_user_turn = False
                b.memory.meta.last_run_at = str(now_ms)
                b.memory.meta.last_duration_ms = duration_ms
                seq_by_id = {t.id: t.sequence_no for t in plan.old_turns}
                covered_sequences = [seq_by_id[tid] for tid in patch.compressed_turn_ids if tid in seq_by_id]
                covered_through = max(covered_sequences) if covered_sequences else b.memory.meta.compressed_through_revision
                b.memory.meta.compressed_through_revision = max(
                    b.memory.meta.compressed_through_revision,
                    covered_through,
                )
                b.memory.meta.dirty = (
                    b.memory.meta.conversation_revision > b.memory.meta.compressed_through_revision
                )

                should_rerun = b.pending_rerun or b.memory.meta.dirty
                b.pending_rerun = False

                self._persist_committed_run_locked(
                    b,
                    plan=plan,
                    patch=patch,
                    duration_ms=duration_ms,
                )
            except Exception:
                b.memory = pre_memory
                b.pending_rerun = pre_pending_rerun
                b.consecutive_failures = pre_consecutive_failures
                b.next_retry_not_before_ms = pre_next_retry_not_before_ms
                b.compression_paused_until_user_turn = pre_pause
                raise

            return (True, should_rerun, b.latest_query or plan.current_query)
