from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class MemoryConfig:
    model_context_window: int = 128000
    recent_turns_keep: int = 6
    relevance_threshold: float = 0.45
    light_trigger_ratio: float = 0.60
    aggressive_trigger_ratio: float = 0.80
    light_old_turns: int = 10
    max_old_turns_aggressive: int = 20
    light_old_turn_token_budget: int = 2048
    aggressive_old_turn_token_budget: int = 4096

    ollama_url: str = "http://localhost:11434/api/generate"
    ollama_model: str = "qwen2.5:3b-instruct"
    ollama_timeout_seconds: float = 45.0
    ollama_num_ctx: int = 8192
    ollama_num_predict: int = 1024
    ollama_temperature: float = 0.1
    ollama_embedding_url: str = "http://localhost:11434/api/embeddings"
    ollama_embedding_model: str = "all-minilm:latest"
    ollama_embedding_timeout_seconds: float = 10.0

    enable_async_compression: bool = True
    max_parallel_workers: int = 4
    rerun_after_progressive_commit: bool = True
    enable_result_cache: bool = True
    compression_prompt_version: str = "v1"
    retry_backoff_base_ms: int = 250
    retry_backoff_max_ms: int = 10000
    retry_jitter_ratio: float = 0.20
    retry_min_interval_ms: int = 200
    max_consecutive_failures: int = 6
    failure_cooldown_ms: int = 30000
    attribute_similarity_threshold: float = 0.85
    attribute_similarity_margin: float = 0.05

    # Sliding raw context window policy for send-time assembly.
    raw_window_ratio: float = 0.30
    raw_window_token_limit: int | None = None

    # Retention caps for non-authoritative artifacts.
    max_summaries_retained: int = 20
    max_raw_facts_retained: int = 200

    # Drift signal collection (for periodic rebase policy)
    signal_window_runs: int = 20
    signal_trigger_streak: int = 3
    signal_correction_rate_threshold: float = 0.25
    signal_slot_flip_rate_threshold: float = 0.15
    signal_efficiency_drop_threshold: float = 0.20
    signal_shadow_diff_threshold: int = 8
    enable_shadow_rebase_probe: bool = True

    # Optional SQLite persistence for crash-safe branch/memory state.
    # Keep disabled by default for fully in-memory mode.
    persistence_db_path: str | None = None
    persistence_lease_ttl_ms: int = 30000
    persistence_busy_timeout_ms: int = 5000
    persistence_lease_owner: str | None = None
    enable_startup_auto_rerun: bool = True
