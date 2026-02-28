from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, Optional
from uuid import uuid4

from .assembler import assemble_context
from .cache import InMemoryCompressionCache, build_compression_cache_key
from .compressor import run_single_pass_compression
from .config import MemoryConfig
from .ollama_client import OllamaClient
from .persistence import SQLitePersistence
from .state import EngineState
from .token_estimator import estimate_tokens_for_messages
from .types import CompressionMode, CompressionPatch, ContextPayload, Message, Role


class MemoryEngine:
    def __init__(self, config: Optional[MemoryConfig] = None) -> None:
        self.config = config or MemoryConfig()
        self._store = (
            SQLitePersistence(
                db_path=self.config.persistence_db_path,
                lease_ttl_ms=self.config.persistence_lease_ttl_ms,
                busy_timeout_ms=self.config.persistence_busy_timeout_ms,
                lease_owner=self.config.persistence_lease_owner,
            )
            if self.config.persistence_db_path
            else None
        )
        self.state = EngineState(store=self._store)
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, self.config.max_parallel_workers),
            thread_name_prefix="agcompress-worker",
        )
        self._jobs: Dict[str, Future] = {}
        self._retry_timers: Dict[str, threading.Timer] = {}
        self._retry_lock = threading.Lock()
        self._ollama = OllamaClient(self.config)
        self._cache = InMemoryCompressionCache() if self.config.enable_result_cache else None
        # Signal collector drives drift alerts and periodic full rebase decisions.
        # Wiring in Phase 1: record metrics at the end of each successful run.
        # On threshold breach, enqueue full rebase compression from turn 1 -> head.
        # self._signals = DriftSignalCollector(self.config)
        self._schedule_startup_reruns()

    def close(self) -> None:
        with self._retry_lock:
            for timer in self._retry_timers.values():
                timer.cancel()
            self._retry_timers.clear()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def add_turn(self, branch_id: str, role: Role, content: str) -> Message:
        turn = Message(id=str(uuid4()), branch_id=branch_id, role=role, content=content)
        self.state.add_turn(branch_id, turn)
        return turn

    def on_assistant_final(self, branch_id: str, assistant_text: str, current_query: str) -> None:
        # Convenience API so host app does not manage compression scheduling details.
        self.add_turn(branch_id, "assistant", assistant_text)
        self.maybe_compress_async(branch_id, current_query)

    def fork_branch(self, parent_branch_id: str, child_branch_id: str, fork_at_revision: Optional[int] = None) -> None:
        self.state.fork_branch(parent_branch_id, child_branch_id, fork_at_revision=fork_at_revision)

    def get_context(self, branch_id: str, current_query: str) -> ContextPayload:
        # App only asks for context; engine hides dirty/compression complexity.
        history, memory = self.state.snapshot_for_context(branch_id)
        memory.recent_window = self.config.recent_turns_keep
        memory.relevance_threshold = self.config.relevance_threshold
        effective_window = self._effective_context_window()
        raw_window_token_limit = self.config.raw_window_token_limit
        if raw_window_token_limit is None:
            raw_window_token_limit = int(max(effective_window, 1) * self.config.raw_window_ratio)
        return assemble_context(
            full_history=history,
            memory=memory,
            current_query=current_query,
            model_context_window=effective_window,
            raw_window_token_limit=raw_window_token_limit,
        )

    def _effective_context_window(self) -> int:
        # Align policy with the actual generation context budget.
        configured = max(self.config.model_context_window, 1)
        model_ctx = self.config.ollama_num_ctx
        if model_ctx is None or model_ctx <= 0:
            return configured
        return max(1, min(configured, model_ctx))

    def _decide_mode(self, branch_id: str) -> CompressionMode:
        history, _memory = self.state.snapshot_for_context(branch_id)
        token_ratio = estimate_tokens_for_messages(history) / max(self._effective_context_window(), 1)
        if token_ratio < self.config.light_trigger_ratio:
            return "none"
        if token_ratio < self.config.aggressive_trigger_ratio:
            return "light"
        return "aggressive"

    def maybe_compress_async(self, branch_id: str, current_query: str) -> None:
        if not self.config.enable_async_compression:
            return

        self._clear_retry_timer(branch_id)

        mode = self._decide_mode(branch_id)
        if mode == "none":
            return

        plan = self.state.prepare_run(
            branch_id=branch_id,
            current_query=current_query,
            mode=mode,
            relevance_threshold=self.config.relevance_threshold,
            recent_n=self.config.recent_turns_keep,
            light_old_turns=self.config.light_old_turns,
            aggressive_old_turns=self.config.max_old_turns_aggressive,
            light_old_turn_token_budget=self.config.light_old_turn_token_budget,
            aggressive_old_turn_token_budget=self.config.aggressive_old_turn_token_budget,
        )
        if plan is None:
            return

        def worker():
            started = time.perf_counter()
            try:
                cache_key = build_compression_cache_key(
                    old_turns=plan.old_turns,
                    mode=plan.mode,
                    model=self.config.ollama_model,
                    prompt_version=self.config.compression_prompt_version,
                    relevance_threshold=plan.relevance_threshold,
                    existing_slots=plan.existing_slots,
                )
                cached = self._cache.get(cache_key) if self._cache is not None else None
                if cached is not None:
                    patch = CompressionPatch(
                        branch_id=plan.branch_id,
                        facts=list(cached["facts"]),
                        fact_candidates=list(cached.get("fact_candidates", [])),
                        summary=cached["summary"],
                        relevance=dict(cached["relevance"]),
                        compressed_turn_ids=list(cached["compressed_turn_ids"]),
                        mode=cached["mode"],
                    )
                else:
                    patch = run_single_pass_compression(
                        branch_id=plan.branch_id,
                        current_query=plan.current_query,
                        old_turns=plan.old_turns,
                        mode=plan.mode,
                        relevance_threshold=plan.relevance_threshold,
                        generate_fn=self._ollama.generate,
                        existing_slots=plan.existing_slots,
                        compression_prompt_token_budget=int(max(self.config.ollama_num_ctx, 1) * 0.75),
                    )
                    if self._cache is not None:
                        self._cache.put(cache_key, patch)
                duration_ms = int((time.perf_counter() - started) * 1000)
                merged, should_rerun, rerun_query = self.state.complete_run(
                    plan=plan,
                    patch=patch,
                    duration_ms=duration_ms,
                    attribute_embed_fn=self._ollama.embed_attribute,
                    attribute_similarity_threshold=self.config.attribute_similarity_threshold,
                    attribute_similarity_margin=self.config.attribute_similarity_margin,
                    max_summaries_retained=self.config.max_summaries_retained,
                    max_raw_facts_retained=self.config.max_raw_facts_retained,
                )
                if should_rerun and self.config.rerun_after_progressive_commit:
                    if merged:
                        self.maybe_compress_async(plan.branch_id, rerun_query)
                    else:
                        self._schedule_retry(plan.branch_id, rerun_query, self.config.retry_min_interval_ms)
            except Exception:
                _accepted, rerun_query, retry_delay_ms = self.state.record_failure(
                    branch_id=plan.branch_id,
                    run_id=plan.run_id,
                    backoff_base_ms=self.config.retry_backoff_base_ms,
                    backoff_max_ms=self.config.retry_backoff_max_ms,
                    jitter_ratio=self.config.retry_jitter_ratio,
                    min_retry_interval_ms=self.config.retry_min_interval_ms,
                    max_consecutive_failures=self.config.max_consecutive_failures,
                    failure_cooldown_ms=self.config.failure_cooldown_ms,
                )
                if self.config.rerun_after_progressive_commit and retry_delay_ms is not None:
                    self._schedule_retry(plan.branch_id, rerun_query, retry_delay_ms)

        self._jobs[plan.branch_id] = self._executor.submit(worker)

    def _clear_retry_timer(self, branch_id: str) -> None:
        with self._retry_lock:
            timer = self._retry_timers.pop(branch_id, None)
        if timer is not None:
            timer.cancel()

    def _schedule_retry(self, branch_id: str, current_query: str, delay_ms: int) -> None:
        delay_s = max(0.0, delay_ms / 1000.0)

        def _retry() -> None:
            self.maybe_compress_async(branch_id, current_query)

        timer = threading.Timer(delay_s, _retry)
        timer.daemon = True
        with self._retry_lock:
            prior = self._retry_timers.get(branch_id)
            if prior is not None:
                prior.cancel()
            self._retry_timers[branch_id] = timer
        timer.start()

    def _schedule_startup_reruns(self) -> None:
        if not self.config.enable_async_compression or not self.config.enable_startup_auto_rerun:
            return
        immediate, delayed = self.state.startup_rerun_schedule()
        for branch_id, query in immediate:
            self.maybe_compress_async(branch_id, query)
        for branch_id, query, delay_ms in delayed:
            self._schedule_retry(branch_id, query, delay_ms)
