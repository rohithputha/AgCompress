#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agcompress_core import MemoryConfig, MemoryEngine
from agcompress_core.compressor import run_single_pass_compression
from agcompress_core.ollama_client import OllamaClient


@dataclass(slots=True)
class BenchCase:
    name: str
    query: str
    turns: list[tuple[str, str]]
    expected_latest: str | None = None
    expected_old: str | None = None


@dataclass(slots=True)
class BenchResult:
    case_name: str
    branch_id: str
    merged: bool
    json_valid: bool
    total_latency_ms: float
    model_latency_ms: float
    stale_failure: bool | None
    error: str | None


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * (pct / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(values) - 1)
    weight = rank - lo
    ordered = sorted(values)
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def make_long_text(prefix: str, repeat: int) -> str:
    parts: list[str] = []
    for i in range(repeat):
        parts.append(
            f"{prefix} segment {i} includes roadmap, budget, owners, and constraints for reliable memory compression behavior."
        )
    return " ".join(parts)


def build_cases() -> list[BenchCase]:
    very_long = make_long_text("LongPrompt", 700)
    huge = make_long_text("HugePrompt", 1200)
    return [
        BenchCase(
            name="budget-correction",
            query="budget and planning",
            turns=[
                ("user", "Budget is $20,000 and timeline is 2026-05-01."),
                ("assistant", "Captured budget and timeline."),
                ("user", "Correction: budget is now $25,000."),
            ],
            expected_latest="$25,000",
            expected_old="$20,000",
        ),
        BenchCase(
            name="deadline-correction",
            query="deadline updates",
            turns=[
                ("user", "Deadline is 2026-04-10."),
                ("assistant", "Noted deadline."),
                ("user", "Update that: deadline moved to 2026-04-24."),
            ],
            expected_latest="2026-04-24",
            expected_old="2026-04-10",
        ),
        BenchCase(
            name="owner-correction",
            query="owner assignment",
            turns=[
                ("user", "Owner is Alex for this migration."),
                ("assistant", "Owner recorded."),
                ("user", "Correction: owner is Priya, not Alex."),
            ],
            expected_latest="Priya",
            expected_old="Alex",
        ),
        BenchCase(
            name="long-prompt-correction",
            query="long prompt budget correction",
            turns=[
                ("user", very_long + " Initial budget is $300,000."),
                ("assistant", "Acknowledged long project context."),
                ("user", "Correction after review: budget is $360,000."),
            ],
            expected_latest="$360,000",
            expected_old="$300,000",
        ),
        BenchCase(
            name="huge-prompt-deadline",
            query="huge prompt deadline correction",
            turns=[
                ("user", huge + " Final deadline is 2026-08-01."),
                ("assistant", "Got it."),
                ("user", "Correction: final deadline is 2026-09-15."),
            ],
            expected_latest="2026-09-15",
            expected_old="2026-08-01",
        ),
        BenchCase(
            name="non-correction-baseline",
            query="status and goals",
            turns=[
                ("user", "Goal is launch beta in Q3 and keep cost under $50,000."),
                ("assistant", "Understood."),
                ("user", "Priority is reliability over speed."),
            ],
        ),
    ]


def _section(text: str, header: str, until: str) -> str:
    start = text.find(header)
    if start < 0:
        return ""
    start += len(header)
    end = text.find(until, start)
    if end < 0:
        end = len(text)
    return text[start:end]


def stale_failure_for_case(case: BenchCase, appendix: str) -> bool | None:
    if not case.expected_latest or not case.expected_old:
        return None
    raw = _section(
        appendix,
        "## SLIDING RAW WINDOW (Highest Priority)",
        "## ACTIVE SLOT TRUTH (Second Priority)",
    )
    active = _section(
        appendix,
        "## ACTIVE SLOT TRUTH (Second Priority)",
        "## COMPRESSED SUMMARY (Lowest Priority)",
    )
    latest_present = case.expected_latest in raw or case.expected_latest in active
    old_active = case.expected_old in active
    return (not latest_present) or old_active


def run_once(
    *,
    engine: MemoryEngine,
    client: OllamaClient,
    case: BenchCase,
    branch_id: str,
    compression_prompt_budget: int,
    max_progressive_runs: int,
) -> BenchResult:
    for role, content in case.turns:
        engine.add_turn(branch_id, role, content)

    started = time.perf_counter()
    total_model_latency_ms = 0.0
    json_valid = True
    merged_any = False
    runs_executed = 0
    should_rerun = True

    try:
        while runs_executed < max(1, max_progressive_runs):
            plan = engine.state.prepare_run(
                branch_id=branch_id,
                current_query=case.query,
                mode="aggressive",
                relevance_threshold=engine.config.relevance_threshold,
                recent_n=0,
                light_old_turns=engine.config.light_old_turns,
                aggressive_old_turns=engine.config.max_old_turns_aggressive,
                light_old_turn_token_budget=engine.config.light_old_turn_token_budget,
                aggressive_old_turn_token_budget=engine.config.aggressive_old_turn_token_budget,
            )
            if plan is None:
                break
            runs_executed += 1
            step_model_latency_ms = 0.0
            step_json_valid = False

            def generate_fn(prompt: str) -> str:
                nonlocal step_model_latency_ms, step_json_valid
                step_start = time.perf_counter()
                raw = client.generate(prompt)
                step_model_latency_ms = (time.perf_counter() - step_start) * 1000.0
                try:
                    json.loads(raw)
                    step_json_valid = True
                except Exception:
                    step_json_valid = False
                return raw

            patch = run_single_pass_compression(
                branch_id=branch_id,
                current_query=case.query,
                old_turns=plan.old_turns,
                mode=plan.mode,
                relevance_threshold=plan.relevance_threshold,
                generate_fn=generate_fn,
                existing_slots=plan.existing_slots,
                compression_prompt_token_budget=compression_prompt_budget,
            )
            total_model_latency_ms += step_model_latency_ms
            json_valid = json_valid and step_json_valid

            merged, should_rerun, _ = engine.state.complete_run(
                plan=plan,
                patch=patch,
                duration_ms=int((time.perf_counter() - started) * 1000.0),
            )
            merged_any = merged_any or merged
            if not should_rerun:
                break
    except Exception as exc:
        return BenchResult(
            case_name=case.name,
            branch_id=branch_id,
            merged=merged_any,
            json_valid=json_valid,
            total_latency_ms=(time.perf_counter() - started) * 1000.0,
            model_latency_ms=total_model_latency_ms,
            stale_failure=None,
            error=f"{type(exc).__name__}: {exc}",
        )

    if runs_executed == 0:
        return BenchResult(
            case_name=case.name,
            branch_id=branch_id,
            merged=False,
            json_valid=False,
            total_latency_ms=(time.perf_counter() - started) * 1000.0,
            model_latency_ms=0.0,
            stale_failure=None,
            error="no_plan",
        )

    if should_rerun and runs_executed >= max(1, max_progressive_runs):
        return BenchResult(
            case_name=case.name,
            branch_id=branch_id,
            merged=merged_any,
            json_valid=json_valid,
            total_latency_ms=(time.perf_counter() - started) * 1000.0,
            model_latency_ms=total_model_latency_ms,
            stale_failure=None,
            error="max_progressive_runs_reached",
        )

    total_latency_ms = (time.perf_counter() - started) * 1000.0
    ctx = engine.get_context(branch_id, case.query)
    stale_failure = stale_failure_for_case(case, ctx.system_appendix)

    return BenchResult(
        case_name=case.name,
        branch_id=branch_id,
        merged=merged_any,
        json_valid=json_valid,
        total_latency_ms=total_latency_ms,
        model_latency_ms=total_model_latency_ms,
        stale_failure=stale_failure,
        error=None,
    )


def summarize(results: Iterable[BenchResult]) -> dict[str, object]:
    items = list(results)
    latencies = [r.total_latency_ms for r in items if r.error is None]
    model_latencies = [r.model_latency_ms for r in items if r.error is None]
    json_valid_rate = (
        sum(1 for r in items if r.json_valid) / len(items)
        if items
        else 0.0
    )
    correction_items = [r for r in items if r.stale_failure is not None]
    stale_failures = sum(1 for r in correction_items if r.stale_failure)
    stale_truth_rate = (
        stale_failures / len(correction_items)
        if correction_items
        else 0.0
    )
    return {
        "runs": len(items),
        "successful_runs": sum(1 for r in items if r.error is None),
        "errors": [
            {
                "branch_id": r.branch_id,
                "case": r.case_name,
                "error": r.error,
            }
            for r in items
            if r.error is not None
        ],
        "latency_ms": {
            "p50": percentile(latencies, 50.0),
            "p95": percentile(latencies, 95.0),
            "mean": statistics.fmean(latencies) if latencies else 0.0,
        },
        "model_latency_ms": {
            "p50": percentile(model_latencies, 50.0),
            "p95": percentile(model_latencies, 95.0),
            "mean": statistics.fmean(model_latencies) if model_latencies else 0.0,
        },
        "json_validity_rate": json_valid_rate,
        "stale_truth_rate": stale_truth_rate,
        "correction_cases": len(correction_items),
        "stale_truth_failures": stale_failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end 3B compression benchmarks with release gates.")
    parser.add_argument("--model", default="qwen2.5:3b-instruct")
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--ollama-num-ctx", type=int, default=8192)
    parser.add_argument("--max-p95-latency-ms", type=float, default=12000.0)
    parser.add_argument("--min-json-validity-rate", type=float, default=0.90)
    parser.add_argument("--max-stale-truth-rate", type=float, default=0.20)
    parser.add_argument("--max-progressive-runs", type=int, default=6)
    parser.add_argument(
        "--report-path",
        default=str(ROOT / "benchmark_results" / "benchmark_3b_latest.json"),
    )
    parser.add_argument("--no-persistence", action="store_true")
    args = parser.parse_args()

    db_path = None
    if not args.no_persistence:
        db_path = str(Path(tempfile.gettempdir()) / f"agcompress-bench-{int(time.time())}.sqlite3")

    cfg = MemoryConfig(
        ollama_model=args.model,
        ollama_url=args.ollama_url,
        ollama_num_ctx=args.ollama_num_ctx,
        enable_async_compression=False,
        persistence_db_path=db_path,
    )

    engine = MemoryEngine(cfg)
    client = OllamaClient(cfg)

    cases = build_cases()
    results: list[BenchResult] = []

    try:
        for idx in range(max(0, args.warmup)):
            warm_case = cases[idx % len(cases)]
            run_once(
                engine=engine,
                client=client,
                case=warm_case,
                branch_id=f"warmup-{idx}",
                compression_prompt_budget=int(max(args.ollama_num_ctx, 1) * 0.75),
                max_progressive_runs=args.max_progressive_runs,
            )

        for iteration in range(max(1, args.iterations)):
            for case in cases:
                branch_id = f"bench-{iteration}-{case.name}"
                result = run_once(
                    engine=engine,
                    client=client,
                    case=case,
                    branch_id=branch_id,
                    compression_prompt_budget=int(max(args.ollama_num_ctx, 1) * 0.75),
                    max_progressive_runs=args.max_progressive_runs,
                )
                results.append(result)
                status = "ok" if result.error is None else "err"
                print(
                    f"[{status}] {result.branch_id} total={result.total_latency_ms:.1f}ms "
                    f"model={result.model_latency_ms:.1f}ms json={result.json_valid} "
                    f"stale_failure={result.stale_failure}"
                )

        summary = summarize(results)
        gates = {
            "p95_latency": summary["latency_ms"]["p95"] <= args.max_p95_latency_ms,
            "json_validity": summary["json_validity_rate"] >= args.min_json_validity_rate,
            "stale_truth": summary["stale_truth_rate"] <= args.max_stale_truth_rate,
        }
        summary["release_gates"] = {
            "thresholds": {
                "max_p95_latency_ms": args.max_p95_latency_ms,
                "min_json_validity_rate": args.min_json_validity_rate,
                "max_stale_truth_rate": args.max_stale_truth_rate,
            },
            "results": gates,
            "passed": all(gates.values()),
        }

        report_path = Path(args.report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print("\\nSummary:")
        print(json.dumps(summary, indent=2))
        print(f"\\nWrote report: {report_path}")
        return 0 if summary["release_gates"]["passed"] else 2
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
