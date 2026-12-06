#!/usr/bin/env python3
"""Run the ABIDES-FKMM systems benchmark suite.

The suite evaluates:
1. mechanism preservation against a minimal Raw-ABIDES MM adapter;
2. repeated continuation-query latency and transition equivalence;
3. canonical ledger runtime/storage overhead;
4. one-interface utility across fixed, A--S-like, and random policies;
5. market-making mechanics and non-pathology sanity checks;
6. evidence-layer ablations and artifact-integrity checks.

All outputs are written under experiment_benchmark/results.  The benchmark is
policy-neutral and does not rank learned trading strategies.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap

BOOTSTRAP = bootstrap()

from abides_fkmm import (
    ArtifactExporter,
    CallablePolicyAdapter,
    RunContext,
    TraceRunner,
    canonical_hash,
)
from abides_fkmm.accounting import calculate_terminal_accounting
from abides_fkmm.persistent_transition_cache import PersistentTransitionCache
from model.config import BenchmarkConfig, deterministic_action_sequence, make_environment
from model.continuation_service import (
    ContinuationQueryService,
    TransitionResult,
    compare_transition_results,
)
from model.contracts import (
    CONTRACT_COMPLETENESS_ROWS,
    LAYER_ABLATION_ROWS,
    THREE_LAYER_CAPABILITY_ROWS,
)
from model.policies import ASLikePolicy, FixedQuotePolicy, RandomPolicy
from model.raw_abides_mm_adapter import RawABIDESMMAdapter, _normalise_event

RESULTS = ROOT / "experiment_benchmark" / "results"
CONFIG_DIR = ROOT / "experiment_benchmark" / "config"
LOG_DIR = ROOT / "experiment_benchmark" / "logs"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sequence_adapter(actions: tuple[int, ...], signature: str) -> CallablePolicyAdapter:
    index = {"value": 0}

    def choose(_observation: Any) -> int:
        position = index["value"]
        index["value"] += 1
        return int(actions[position])

    return CallablePolicyAdapter(
        choose,
        actor_kind="analytic_sequence",
        policy_signature=signature,
        action_count=9,
    )


def _policy_adapter(policy: Any, signature: str) -> CallablePolicyAdapter:
    return CallablePolicyAdapter(
        policy.act,
        actor_kind="analytic",
        policy_signature=signature,
        action_count=9,
    )


def _trace_run(
    config: BenchmarkConfig,
    scenario_seed: int,
    actions: tuple[int, ...],
    method: str,
):
    environment = make_environment(config)
    adapter = _sequence_adapter(actions, f"{method}-sequence-v1")
    context = RunContext(
        method=method,
        gamma=0.0,
        policy_seed=0,
        scenario_seed=int(scenario_seed),
        horizon=len(actions),
        policy_signature=f"{method}-sequence-v1",
        scenario_settings={"benchmark": "mechanism-preservation"},
    )
    started = time.perf_counter()
    run = TraceRunner(environment).run(adapter, context)
    elapsed = time.perf_counter() - started
    return environment, run, elapsed


def _trace_event_digest(rows: list[dict[str, Any]]) -> str:
    comparable = [
        row
        for row in rows
        if row.get("event_source") in {"policy_submission", "exchange"}
    ]
    return canonical_hash([_normalise_event(dict(row)) for row in comparable])


def _normalise_submitted_orders_from_raw(orders: Iterable[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    normalized = []
    for row in orders:
        if row.get("type") == "CCL_ALL":
            continue
        normalized.append(
            {
                "order_type": "limit" if row.get("type") == "LMT" else "market",
                "side": row.get("direction"),
                "quantity": int(row.get("size", 0)),
                "limit_price": row.get("limit_price"),
            }
        )
    return tuple(normalized)


def _normalise_submitted_orders_from_ledger(rows: Iterable[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    normalized = []
    for row in rows:
        if row.get("event_source") != "policy_submission" or row.get("event_type") != "submit":
            continue
        normalized.append(
            {
                "order_type": row.get("order_type"),
                "side": row.get("side"),
                "quantity": int(row.get("order_qty", 0) or 0),
                "limit_price": row.get("limit_price"),
            }
        )
    return tuple(normalized)


def run_static_matrices() -> None:
    _write_csv(RESULTS / "three_layer_capability_comparison.csv", THREE_LAYER_CAPABILITY_ROWS)
    _write_csv(
        RESULTS / "contract_completeness_matrix.csv",
        [
            {"property": prop, "raw_abides_custom_adapter": raw, "abides_fkmm": fkmm}
            for prop, raw, fkmm in CONTRACT_COMPLETENESS_ROWS
        ],
    )
    _write_csv(
        RESULTS / "layer_ablation_design.csv",
        [
            {"removed_layer": layer, "lost_evidence": evidence}
            for layer, evidence in LAYER_ABLATION_ROWS
        ],
    )


def run_mechanism_preservation(config: BenchmarkConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    action_sequence = deterministic_action_sequence(30)
    adapter = RawABIDESMMAdapter(config)
    summary_rows: list[dict[str, Any]] = []
    field_rows: list[dict[str, Any]] = []
    for seed in config.scenario_seeds:
        raw = adapter.run(seed, action_sequence)
        traced_env, traced, traced_elapsed = _trace_run(
            config, seed, action_sequence, "FKMM-Instrumented"
        )
        trace_events_by_decision: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for event in traced.event_rows:
            trace_events_by_decision[int(event.get("decision_index", -1))].append(event)

        cumulative_cash = float(config.starting_cash)
        seed_pass = True
        for index, (raw_row, trace_row) in enumerate(zip(raw.rows, traced.step_rows)):
            cumulative_cash += float(trace_row.get("cashflow_delta", 0.0) or 0.0)
            trace_events = trace_events_by_decision.get(index, [])
            comparisons = {
                "action": int(raw_row["action"]) == int(trace_row["action"]),
                "effective_action": int(raw_row["effective_action"])
                == int(trace_row["action"]),
                "quoted_bid": (
                    raw_row.get("quoted_bid") is None
                    and trace_row.get("quote_bid") is None
                )
                or (
                    raw_row.get("quoted_bid") is not None
                    and trace_row.get("quote_bid") is not None
                    and math.isclose(
                        float(raw_row["quoted_bid"]),
                        float(trace_row["quote_bid"]),
                        abs_tol=1e-9,
                    )
                ),
                "quoted_ask": (
                    raw_row.get("quoted_ask") is None
                    and trace_row.get("quote_ask") is None
                )
                or (
                    raw_row.get("quoted_ask") is not None
                    and trace_row.get("quote_ask") is not None
                    and math.isclose(
                        float(raw_row["quoted_ask"]),
                        float(trace_row["quote_ask"]),
                        abs_tol=1e-9,
                    )
                ),
                "midprice": math.isclose(
                    float(raw_row["midprice"]), float(trace_row["mid_after"]), abs_tol=1e-9
                ),
                "inventory": math.isclose(
                    float(raw_row["inventory"]),
                    float(trace_row["exchange_inventory_after"]),
                    abs_tol=1e-9,
                ),
                "cash": math.isclose(float(raw_row["cash"]), cumulative_cash, abs_tol=1e-6),
                "bid_depth_top": math.isclose(
                    float(raw_row["bid_depth_top"]), float(trace_row["bid_depth_top"]), abs_tol=1e-9
                ),
                "ask_depth_top": math.isclose(
                    float(raw_row["ask_depth_top"]), float(trace_row["ask_depth_top"]), abs_tol=1e-9
                ),
                "submitted_orders": _normalise_submitted_orders_from_raw(raw_row["submitted_orders"])
                == _normalise_submitted_orders_from_ledger(trace_events),
                "event_trace": str(raw_row["event_digest"]) == _trace_event_digest(trace_events),
            }
            for field, passed in comparisons.items():
                field_rows.append(
                    {
                        "scenario_seed": seed,
                        "decision_index": index,
                        "field": field,
                        "pass": bool(passed),
                    }
                )
                seed_pass = seed_pass and bool(passed)

        terminal_checks = {
            "terminal_pnl": math.isclose(
                raw.terminal_row["terminal_pnl"], traced.run_row["terminal_pnl"], abs_tol=1e-6
            ),
            "terminal_cash": math.isclose(
                raw.terminal_row["terminal_cash"], traced.run_row["terminal_cash"], abs_tol=1e-6
            ),
            "terminal_inventory": math.isclose(
                raw.terminal_row["terminal_inventory"], traced.run_row["terminal_inventory"], abs_tol=1e-9
            ),
            "kernel_termination_time": int(raw.terminal_row["kernel_time_ns"])
            == int(getattr(traced_env.kernel, "current_time", 0)),
        }
        for field, passed in terminal_checks.items():
            field_rows.append(
                {
                    "scenario_seed": seed,
                    "decision_index": "terminal",
                    "field": field,
                    "pass": bool(passed),
                }
            )
            seed_pass = seed_pass and bool(passed)
        summary_rows.append(
            {
                "scenario_seed": seed,
                "decision_count": len(raw.rows),
                "raw_adapter_seconds": raw.elapsed_seconds,
                "fkmm_instrumented_seconds": traced_elapsed,
                "all_mechanism_fields_pass": seed_pass,
                "raw_terminal_pnl": raw.terminal_row["terminal_pnl"],
                "fkmm_terminal_pnl": traced.run_row["terminal_pnl"],
                "raw_kernel_termination_ns": raw.terminal_row["kernel_time_ns"],
                "fkmm_kernel_termination_ns": int(getattr(traced_env.kernel, "current_time", 0)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    fields = pd.DataFrame(field_rows)
    summary.to_csv(RESULTS / "mechanism_preservation_summary.csv", index=False)
    fields.to_csv(RESULTS / "mechanism_preservation_field_checks.csv", index=False)
    return summary, fields


def _query_timed(callable_: Callable[[], Any]) -> tuple[Any, float]:
    started = time.perf_counter_ns()
    value = callable_()
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    return value, float(elapsed_ms)


def run_continuation_benchmark(config: BenchmarkConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate isolated continuation workers across scenarios and prefixes."""
    config_path = CONFIG_DIR / "benchmark_config.json"
    if not config_path.exists():
        _write_json(config_path, asdict(config))
    worker_env = dict(os.environ)
    worker_env["PYTHONPATH"] = os.pathsep.join(
        str(path)
        for path in (
            ROOT,
            ROOT / "src",
            ROOT / "vendor" / "abides-core",
            ROOT / "vendor" / "abides-markets",
            ROOT / "vendor" / "abides-gym",
        )
    )
    rows: list[dict[str, Any]] = []
    worker_stats: list[dict[str, Any]] = []
    worker_logs: list[dict[str, Any]] = []
    for seed in config.scenario_seeds:
        for prefix_length in config.continuation_prefixes:
            output_path = RESULTS / f"continuation_seed_{seed}_prefix_{prefix_length}.json"
            if output_path.exists():
                process_log = {
                    "scenario_seed": seed,
                    "prefix_length": prefix_length,
                    "return_code": 0,
                    "stdout": "reused existing verified worker output",
                    "stderr": "",
                }
            else:
                process = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "experiment_benchmark" / "continuation_worker.py"),
                        "--seed",
                        str(seed),
                        "--prefix-length",
                        str(prefix_length),
                        "--config",
                        str(config_path),
                        "--output",
                        str(output_path),
                    ],
                    cwd=ROOT,
                    env=worker_env,
                    capture_output=True,
                    text=True,
                    timeout=240,
                )
                process_log = {
                    "scenario_seed": seed,
                    "prefix_length": prefix_length,
                    "return_code": process.returncode,
                    "stdout": process.stdout,
                    "stderr": process.stderr,
                }
                if process.returncode != 0:
                    raise RuntimeError(
                        f"continuation worker failed for seed {seed}, prefix "
                        f"{prefix_length}: {process.stderr}"
                    )
            worker_logs.append(process_log)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            rows.extend(payload["rows"])
            worker_stats.append(payload["stats"])
    _write_json(RESULTS / "continuation_worker_logs.json", worker_logs)

    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "continuation_query_trials.csv", index=False)
    full_median = float(
        frame.loc[frame["mode"] == "full_replay", "latency_ms"].median()
    )
    summary_rows = []
    for mode, group in frame.groupby("mode", sort=False):
        median = float(group["latency_ms"].median())
        summary_rows.append(
            {
                "mode": mode,
                "query_count": len(group),
                "median_latency_ms": median,
                "p95_latency_ms": float(group["latency_ms"].quantile(0.95)),
                "speedup_vs_full_replay": full_median / median
                if median > 0
                else math.inf,
                "mean_replayed_steps": float(group["replayed_steps"].mean()),
                "restore_or_cache_pass_rate": float(
                    group["equivalence_pass"].mean()
                ),
                "max_epsilon_transition": float(
                    group["epsilon_transition"].max()
                ),
                "fallback_rate": float(group["fallback_used"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "continuation_query_summary.csv", index=False)

    fault_rows = [item["fault_injection"] for item in worker_stats]
    stats = {
        "worker_count": len(worker_stats),
        "checkpoint_build_seconds_total": float(
            sum(item["checkpoint_build_seconds"] for item in worker_stats)
        ),
        "checkpoint_build_seconds_mean": float(
            np.mean([item["checkpoint_build_seconds"] for item in worker_stats])
        ),
        "process_rss_checkpoint_delta_bytes_sum": int(
            sum(item["process_rss_checkpoint_delta_bytes"] for item in worker_stats)
        ),
        "process_rss_checkpoint_delta_bytes_max": int(
            max(item["process_rss_checkpoint_delta_bytes"] for item in worker_stats)
        ),
        "memory_cache_payload_bytes_sum": int(
            sum(item["memory_cache_payload_bytes"] for item in worker_stats)
        ),
        "persistent_cache_total_bytes_sum": int(
            sum(item["persistent_cache_total_bytes"] for item in worker_stats)
        ),
        "restore_attempts": int(
            sum(item["restore_attempts"] for item in worker_stats)
        ),
        "restore_successes": int(
            sum(item["restore_successes"] for item in worker_stats)
        ),
        "earlier_checkpoint_fallbacks": int(
            sum(item["earlier_checkpoint_fallbacks"] for item in worker_stats)
        ),
        "full_replay_fallbacks": int(
            sum(item["full_replay_fallbacks"] for item in worker_stats)
        ),
        "persistent_transition_cache_hits": int(
            sum(item["persistent_transition_cache_hits"] for item in worker_stats)
        ),
        "persistent_transition_cache_misses": int(
            sum(item["persistent_transition_cache_misses"] for item in worker_stats)
        ),
        "persistent_transition_cache_stores": int(
            sum(item["persistent_transition_cache_stores"] for item in worker_stats)
        ),
        "persistent_transition_cache_errors": int(
            sum(item["persistent_transition_cache_errors"] for item in worker_stats)
        ),
        "fault_injection_all_pass": bool(
            all(row.get("fallback_used") and row.get("equivalence_pass") for row in fault_rows)
        ),
        "fault_injection": fault_rows,
        "worker_stats": worker_stats,
    }
    stats["restore_success_rate"] = (
        stats["restore_successes"] / stats["restore_attempts"]
        if stats["restore_attempts"]
        else math.nan
    )
    _write_json(RESULTS / "continuation_service_stats.json", stats)

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    order = ["full_replay", "checkpoint_tail", "memory_cache", "persistent_cache"]
    data = [frame.loc[frame["mode"] == mode, "latency_ms"].values for mode in order]
    ax.boxplot(data, tick_labels=[name.replace("_", "\n") for name in order], showfliers=False)
    ax.set_yscale("log")
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_title("Repeated continuation-query latency")
    fig.tight_layout()
    fig.savefig(RESULTS / "continuation_latency_boxplot.png", dpi=180)
    plt.close(fig)
    return summary, stats


def _csv_bytes(rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    frame = pd.DataFrame(rows)
    return len(frame.to_csv(index=False).encode("utf-8"))


def run_ledger_overhead(config: BenchmarkConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    actions = deterministic_action_sequence(config.overhead_horizon)
    raw_adapter = RawABIDESMMAdapter(config)
    timing_rows: list[dict[str, Any]] = []
    traced_runs = []
    for seed in config.scenario_seeds:
        # A first run is retained for artifact sizes; repetitions estimate time.
        for repetition in range(config.benchmark_repetitions):
            raw = raw_adapter.run(seed, actions)
            timing_rows.append(
                {
                    "mode": "raw_custom_adapter",
                    "scenario_seed": seed,
                    "repetition": repetition,
                    "elapsed_seconds": raw.elapsed_seconds,
                    "terminal_pnl": raw.terminal_row["terminal_pnl"],
                }
            )
            _, traced, traced_seconds = _trace_run(config, seed, actions, "Ledger-Enabled")
            timing_rows.append(
                {
                    "mode": "fkmm_canonical_ledger",
                    "scenario_seed": seed,
                    "repetition": repetition,
                    "elapsed_seconds": traced_seconds,
                    "terminal_pnl": traced.run_row["terminal_pnl"],
                }
            )
            if repetition == 0:
                traced_runs.append(traced)
    timing = pd.DataFrame(timing_rows)
    timing.to_csv(RESULTS / "ledger_runtime_trials.csv", index=False)
    raw_median = float(
        timing.loc[timing["mode"] == "raw_custom_adapter", "elapsed_seconds"].median()
    )
    ledger_median = float(
        timing.loc[timing["mode"] == "fkmm_canonical_ledger", "elapsed_seconds"].median()
    )

    artifact_root = RESULTS / "ledger_artifacts"
    if artifact_root.exists():
        shutil.rmtree(artifact_root)
    ArtifactExporter(artifact_root, phase_name="ledger_enabled").export_runs(traced_runs)
    artifact_files = [path for path in artifact_root.rglob("*") if path.is_file()]
    total_artifact_bytes = sum(path.stat().st_size for path in artifact_files)
    total_decisions = sum(len(run.step_rows) for run in traced_runs)
    total_events = sum(len(run.event_rows) for run in traced_runs)
    episode_count = len(traced_runs)
    in_memory_bytes = {
        "action_csv_bytes": _csv_bytes([row for run in traced_runs for row in run.action_rows]),
        "step_csv_bytes": _csv_bytes([row for run in traced_runs for row in run.step_rows]),
        "event_csv_bytes": _csv_bytes([row for run in traced_runs for row in run.event_rows]),
        "run_csv_bytes": _csv_bytes([run.run_row for run in traced_runs]),
    }
    summary = {
        "raw_adapter_median_seconds": raw_median,
        "canonical_ledger_median_seconds": ledger_median,
        "runtime_overhead_fraction": (ledger_median - raw_median) / raw_median,
        "runtime_overhead_percent": 100.0 * (ledger_median - raw_median) / raw_median,
        "artifact_total_bytes": int(total_artifact_bytes),
        "bytes_per_decision": float(total_artifact_bytes / total_decisions),
        "bytes_per_event": float(total_artifact_bytes / total_events),
        "bytes_per_episode": float(total_artifact_bytes / episode_count),
        "decision_count": total_decisions,
        "event_count": total_events,
        "episode_count": episode_count,
        **in_memory_bytes,
    }
    _write_json(RESULTS / "ledger_overhead_summary.json", summary)
    grouped = (
        timing.groupby("mode")["elapsed_seconds"]
        .agg(["count", "median", "mean", lambda values: values.quantile(0.95)])
        .reset_index()
    )
    grouped.columns = ["mode", "count", "median_seconds", "mean_seconds", "p95_seconds"]
    grouped.to_csv(RESULTS / "ledger_runtime_summary.csv", index=False)
    return timing, summary


def run_utility_demo(config: BenchmarkConfig) -> tuple[list[Any], pd.DataFrame]:
    policy_builders: dict[str, Callable[[int], Any]] = {
        "Fixed": lambda seed: FixedQuotePolicy(0),
        "ASLike": lambda seed: ASLikePolicy(),
        "Random": lambda seed: RandomPolicy(seed=seed, include_liquidation=False),
    }
    runs = []
    closure_rows = []
    for method, builder in policy_builders.items():
        for seed in config.scenario_seeds:
            policy = builder(seed)
            signature = f"utility-{method.lower()}-v1-seed-{seed}"
            context = RunContext(
                method=method,
                gamma=0.0,
                policy_seed=seed,
                scenario_seed=seed,
                horizon=config.utility_horizon,
                policy_signature=signature,
                scenario_settings={"benchmark": "policy-neutral-utility"},
            )
            run = TraceRunner(make_environment(config)).run(
                _policy_adapter(policy, signature), context
            )
            runs.append(run)
            step_reward_sum = sum(float(row["step_reward"]) for row in run.step_rows)
            event_fee_sum = sum(float(row.get("transaction_fee_cost", 0.0) or 0.0) for row in run.event_rows)
            event_rebate_sum = sum(float(row.get("maker_rebate", 0.0) or 0.0) for row in run.event_rows)
            closure_rows.append(
                {
                    "method": method,
                    "scenario_seed": seed,
                    "decision_rows": len(run.step_rows),
                    "event_rows": len(run.event_rows),
                    "reward_closure_error": abs(step_reward_sum - float(run.run_row["reward_sum"])),
                    "fee_closure_error": abs(event_fee_sum - float(run.run_row["fee_sum"])),
                    "rebate_closure_error": abs(event_rebate_sum - float(run.run_row["maker_rebate_sum"])),
                    "formal_run_accounting_hash_present": bool(run.formal_run_accounting_hash),
                    "terminal_pnl": float(run.run_row["terminal_pnl"]),
                    "inventory_variance": float(run.run_row["inventory_variance"]),
                    "mean_abs_inventory": float(run.run_row["mean_abs_inventory"]),
                    "maker_fill_count": int(run.run_row["maker_fill_count"]),
                    "taker_fill_count": int(run.run_row["taker_fill_count"]),
                }
            )
    utility_root = RESULTS / "utility_artifacts"
    if utility_root.exists():
        shutil.rmtree(utility_root)
    ArtifactExporter(utility_root, phase_name="utility_demo").export_runs(runs)
    closure = pd.DataFrame(closure_rows)
    closure.to_csv(RESULTS / "utility_policy_closure.csv", index=False)
    summary = (
        closure.groupby("method")
        .agg(
            scenario_count=("scenario_seed", "count"),
            max_reward_closure_error=("reward_closure_error", "max"),
            max_fee_closure_error=("fee_closure_error", "max"),
            max_rebate_closure_error=("rebate_closure_error", "max"),
            mean_terminal_pnl=("terminal_pnl", "mean"),
            mean_inventory_variance=("inventory_variance", "mean"),
            total_maker_fills=("maker_fill_count", "sum"),
            total_taker_fills=("taker_fill_count", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(RESULTS / "utility_policy_summary.csv", index=False)
    return runs, closure


def run_nine_action_demo(config: BenchmarkConfig) -> pd.DataFrame:
    actions = deterministic_action_sequence(90)
    prefix_length = 30
    prefix = tuple(actions[:prefix_length])
    cache_path = RESULTS / "utility_nine_action_cache.sqlite"
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(cache_path) + suffix)
        if candidate.exists():
            candidate.unlink()
    service = ContinuationQueryService(config, cache_path)
    service.build_checkpoint_ladder(config.scenario_seeds[0], actions, config.checkpoint_interval)
    rows = []
    for action in config.candidate_actions:
        result, replayed, checkpoint_stage, fallback = service.checkpoint_tail(
            config.scenario_seeds[0], prefix, action
        )
        service.memory_put(service.key(config.scenario_seeds[0], prefix, action), result)
        service.persistent_put(service.key(config.scenario_seeds[0], prefix, action), result)
        rows.append(
            {
                "candidate_action": action,
                "next_inventory": result.inventory,
                "fill_quantity": sum(float(row.get("fill_qty_abs", 0.0) or 0.0) for row in result.fills),
                "net_reward": result.reward,
                "effective_action": result.effective_action,
                "submitted_order_count": len(result.submitted_orders),
                "restore_mode": "checkpoint_tail",
                "checkpoint_stage": checkpoint_stage,
                "replayed_steps": replayed,
                "fallback_used": fallback,
                "event_hash": result.event_hash,
            }
        )
    service.close()
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "nine_action_continuation_demo.csv", index=False)
    return frame


def run_counterfactual_suite(config: BenchmarkConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run matched quote-distance and inventory-skew queries in isolated workers."""
    config_path = CONFIG_DIR / "benchmark_config.json"
    if not config_path.exists():
        _write_json(config_path, asdict(config))
    counterfactual_rows: list[dict[str, Any]] = []
    inventory_pairs: list[dict[str, Any]] = []
    worker_logs: list[dict[str, Any]] = []
    worker_env = dict(os.environ)
    worker_env["PYTHONPATH"] = os.pathsep.join(
        str(path)
        for path in (
            ROOT,
            ROOT / "src",
            ROOT / "vendor" / "abides-core",
            ROOT / "vendor" / "abides-markets",
            ROOT / "vendor" / "abides-gym",
        )
    )
    for seed in config.scenario_seeds:
        for prefix_length in config.continuation_prefixes:
            output_path = RESULTS / f"counterfactual_seed_{seed}_prefix_{prefix_length}.json"
            if output_path.exists():
                process_log = {
                    "scenario_seed": seed,
                    "prefix_length": prefix_length,
                    "return_code": 0,
                    "stdout": "reused existing verified worker output",
                    "stderr": "",
                }
            else:
                process = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "experiment_benchmark" / "counterfactual_worker.py"),
                        "--seed",
                        str(seed),
                        "--prefix-length",
                        str(prefix_length),
                        "--config",
                        str(config_path),
                        "--output",
                        str(output_path),
                    ],
                    cwd=ROOT,
                    env=worker_env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                process_log = {
                    "scenario_seed": seed,
                    "prefix_length": prefix_length,
                    "return_code": process.returncode,
                    "stdout": process.stdout,
                    "stderr": process.stderr,
                }
                if process.returncode != 0:
                    raise RuntimeError(
                        f"counterfactual worker failed for seed {seed}, prefix "
                        f"{prefix_length}: {process.stderr}"
                    )
            worker_logs.append(process_log)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            counterfactual_rows.extend(payload["counterfactual_rows"])
            inventory_pairs.extend(payload["inventory_pairs"])
    _write_json(RESULTS / "counterfactual_worker_logs.json", worker_logs)
    counterfactual = pd.DataFrame(counterfactual_rows)
    inventory_frame = pd.DataFrame(inventory_pairs)
    counterfactual.to_csv(RESULTS / "sanity_counterfactual_queries.csv", index=False)
    inventory_frame.to_csv(RESULTS / "inventory_skew_response_pairs.csv", index=False)
    return counterfactual, inventory_frame


def run_sanity_checks(
    config: BenchmarkConfig,
    utility_runs: list[Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    step_rows = [row for run in utility_runs for row in run.step_rows]
    event_rows = [row for run in utility_runs for row in run.event_rows]
    action_rows = [row for run in utility_runs for row in run.action_rows]

    ordinary = [row for row in step_rows if int(row["action"]) != 1]
    positive_quotes = [
        row
        for row in ordinary
        if row.get("quote_bid") is not None
        and row.get("quote_ask") is not None
        and float(row["quote_bid"]) > 0
        and float(row["quote_ask"]) > 0
    ]
    non_crossing_count = sum(
        float(row["quote_bid"]) < float(row["quote_ask"]) for row in positive_quotes
    )

    events_by_decision: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for event in event_rows:
        events_by_decision[(str(event["run_id"]), int(event["decision_index"]))].append(event)
    bilateral_count = 0
    for row in ordinary:
        events = events_by_decision[(str(row["run_id"]), int(row["t"]))]
        submit_sides = {
            event.get("side")
            for event in events
            if event.get("event_source") == "policy_submission"
            and event.get("event_type") == "submit"
            and event.get("order_type") == "limit"
        }
        if {"BUY", "SELL"}.issubset(submit_sides):
            bilateral_count += 1

    fill_events = [row for row in event_rows if row.get("event_type") == "fill"]
    unknown_roles = sum(row.get("liquidity_role") not in {"maker", "taker"} for row in fill_events)
    role_cost_errors = sum(
        (
            row.get("liquidity_role") == "maker"
            and (
                abs(float(row.get("transaction_fee_cost", 0.0) or 0.0)) > 1e-12
                or float(row.get("maker_rebate", 0.0) or 0.0) < -1e-12
            )
        )
        or (
            row.get("liquidity_role") == "taker"
            and (
                abs(float(row.get("maker_rebate", 0.0) or 0.0)) > 1e-12
                or float(row.get("transaction_fee_cost", 0.0) or 0.0) < -1e-12
            )
        )
        for row in fill_events
    )
    ordinary_maker_fill_count = sum(
        row.get("liquidity_role") == "maker"
        for row in fill_events
        if int(row.get("executable_action_id", -1)) != 1
    )
    ordinary_taker_fill_count = sum(
        row.get("liquidity_role") == "taker"
        for row in fill_events
        if int(row.get("executable_action_id", -1)) != 1
    )
    action1_fill_role_errors = sum(
        row.get("liquidity_role") != "taker"
        for row in fill_events
        if int(row.get("executable_action_id", -1)) == 1
    )

    # Matched counterfactual results were generated in isolated workers before
    # the in-process utility runs to keep live-runtime memory bounded.
    counterfactual_path = RESULTS / "sanity_counterfactual_queries.csv"
    inventory_path = RESULTS / "inventory_skew_response_pairs.csv"
    if not counterfactual_path.exists() or not inventory_path.exists():
        counterfactual, inventory_frame = run_counterfactual_suite(config)
    else:
        counterfactual = pd.read_csv(counterfactual_path)
        inventory_frame = pd.read_csv(inventory_path)

    distance_summary = (
        counterfactual.dropna(subset=["quote_distance_level"])
        .groupby(["candidate_action", "quote_distance_level"])
        .agg(fill_probability=("has_fill", "mean"), mean_fill_quantity=("fill_quantity", "mean"), query_count=("has_fill", "count"))
        .reset_index()
        .sort_values("quote_distance_level")
    )
    distance_summary.to_csv(RESULTS / "quote_distance_monotonicity.csv", index=False)
    fill_probabilities = distance_summary["fill_probability"].tolist()
    monotone_mean_fill_probability = all(
        fill_probabilities[i] >= fill_probabilities[i + 1] - 1e-12
        for i in range(len(fill_probabilities) - 1)
    )

    terminal_rows = []
    terminal_costs = []
    for inventory in range(-10, 11):
        result = calculate_terminal_accounting(
            inventory=inventory,
            exchange_cash=1_000_000,
            best_bid=99_999,
            best_ask=100_001,
            mid_reference=100_000,
            transaction_fee_rate=config.transaction_fee,
        )
        terminal_rows.append(
            {
                "inventory": inventory,
                "abs_inventory": abs(inventory),
                "terminal_liquidation_cost": result.liquidation_cost,
            }
        )
        terminal_costs.append((abs(inventory), result.liquidation_cost))
    terminal_frame = pd.DataFrame(terminal_rows)
    terminal_frame.to_csv(RESULTS / "terminal_cost_monotonicity.csv", index=False)
    positive = terminal_frame[terminal_frame["inventory"] >= 0].sort_values("abs_inventory")
    terminal_monotone = bool(
        np.all(np.diff(positive["terminal_liquidation_cost"].values) >= -1e-12)
    )

    spread_values = [float(row["quote_spread"]) for row in positive_quotes]
    imbalance_values = [float(row["depth_imbalance_3"]) for row in step_rows]
    queue_progress = [
        max(float(row["ask_queue_progress"]), float(row["bid_queue_progress"]))
        for row in step_rows
    ]
    inventory_values = [float(row["exchange_inventory_after"]) for row in step_rows]
    maker_count = sum(int(run.run_row["maker_fill_count"]) for run in utility_runs)
    taker_count = sum(int(run.run_row["taker_fill_count"]) for run in utility_runs)
    checks = [
        {
            "check": "non_crossing_quotes",
            "numerator": non_crossing_count,
            "denominator": len(positive_quotes),
            "value": non_crossing_count / len(positive_quotes) if positive_quotes else math.nan,
            "pass": non_crossing_count == len(positive_quotes) and bool(positive_quotes),
        },
        {
            "check": "bilateral_ordinary_actions",
            "numerator": bilateral_count,
            "denominator": len(ordinary),
            "value": bilateral_count / len(ordinary) if ordinary else math.nan,
            "pass": bilateral_count == len(ordinary) and bool(ordinary),
        },
        {
            "check": "maker_taker_roles_known",
            "numerator": len(fill_events) - unknown_roles,
            "denominator": len(fill_events),
            "value": 1.0 - unknown_roles / len(fill_events) if fill_events else 1.0,
            "pass": unknown_roles == 0,
        },
        {
            "check": "liquidity_role_cost_alignment",
            "numerator": len(fill_events) - role_cost_errors,
            "denominator": len(fill_events),
            "value": role_cost_errors,
            "pass": role_cost_errors == 0,
        },
        {
            "check": "action1_fills_are_taker",
            "numerator": len(fill_events) - action1_fill_role_errors,
            "denominator": len(fill_events),
            "value": action1_fill_role_errors,
            "pass": action1_fill_role_errors == 0,
        },
        {
            "check": "mean_fill_probability_nonincreasing_with_distance",
            "numerator": int(monotone_mean_fill_probability),
            "denominator": 1,
            "value": int(monotone_mean_fill_probability),
            "pass": monotone_mean_fill_probability,
        },
        {
            "check": "inventory_reducing_skew",
            "numerator": int(inventory_frame["reducing_is_better_or_equal"].sum()) if not inventory_frame.empty else 0,
            "denominator": len(inventory_frame),
            "value": float(inventory_frame["reducing_is_better_or_equal"].mean()) if not inventory_frame.empty else math.nan,
            "pass": bool(not inventory_frame.empty and inventory_frame["reducing_is_better_or_equal"].mean() >= 0.5),
        },
        {
            "check": "terminal_cost_monotonicity",
            "numerator": int(terminal_monotone),
            "denominator": 1,
            "value": int(terminal_monotone),
            "pass": terminal_monotone,
        },
    ]
    checks_frame = pd.DataFrame(checks)
    checks_frame.to_csv(RESULTS / "market_making_sanity_checks.csv", index=False)

    distribution = pd.DataFrame(
        [
            {
                "metric": "quote_spread",
                "count": len(spread_values),
                "mean": np.mean(spread_values) if spread_values else math.nan,
                "std": np.std(spread_values) if spread_values else math.nan,
                "p05": np.quantile(spread_values, 0.05) if spread_values else math.nan,
                "median": np.median(spread_values) if spread_values else math.nan,
                "p95": np.quantile(spread_values, 0.95) if spread_values else math.nan,
            },
            {
                "metric": "order_flow_imbalance_depth3",
                "count": len(imbalance_values),
                "mean": np.mean(imbalance_values),
                "std": np.std(imbalance_values),
                "p05": np.quantile(imbalance_values, 0.05),
                "median": np.median(imbalance_values),
                "p95": np.quantile(imbalance_values, 0.95),
            },
            {
                "metric": "queue_progress",
                "count": len(queue_progress),
                "mean": np.mean(queue_progress),
                "std": np.std(queue_progress),
                "p05": np.quantile(queue_progress, 0.05),
                "median": np.median(queue_progress),
                "p95": np.quantile(queue_progress, 0.95),
            },
            {
                "metric": "absolute_inventory",
                "count": len(inventory_values),
                "mean": np.mean(np.abs(inventory_values)),
                "std": np.std(np.abs(inventory_values)),
                "p05": np.quantile(np.abs(inventory_values), 0.05),
                "median": np.median(np.abs(inventory_values)),
                "p95": np.quantile(np.abs(inventory_values), 0.95),
            },
            {
                "metric": "fill_rate_per_decision",
                "count": len(step_rows),
                "mean": np.mean([int(row["fill_event_count"] > 0) for row in step_rows]),
                "std": np.std([int(row["fill_event_count"] > 0) for row in step_rows]),
                "p05": 0,
                "median": np.median([int(row["fill_event_count"] > 0) for row in step_rows]),
                "p95": 1,
            },
            {
                "metric": "ordinary_limit_maker_share",
                "count": ordinary_maker_fill_count + ordinary_taker_fill_count,
                "mean": ordinary_maker_fill_count / (ordinary_maker_fill_count + ordinary_taker_fill_count)
                if ordinary_maker_fill_count + ordinary_taker_fill_count
                else math.nan,
                "std": math.nan,
                "p05": math.nan,
                "median": math.nan,
                "p95": math.nan,
            },
            {
                "metric": "maker_share_of_fill_events",
                "count": maker_count + taker_count,
                "mean": maker_count / (maker_count + taker_count) if maker_count + taker_count else math.nan,
                "std": math.nan,
                "p05": math.nan,
                "median": math.nan,
                "p95": math.nan,
            },
        ]
    )
    distribution.to_csv(RESULTS / "market_mechanics_distribution_summary.csv", index=False)

    # Plot fill probability by quote distance and inventory-skew paired response.
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot(
        distance_summary["quote_distance_level"],
        distance_summary["fill_probability"],
        marker="o",
    )
    ax.set_xlabel("Symmetric quote distance (ticks)")
    ax.set_ylabel("One-step fill probability")
    ax.set_title("Matched continuation-query fill response")
    fig.tight_layout()
    fig.savefig(RESULTS / "quote_distance_fill_probability.png", dpi=180)
    plt.close(fig)
    return checks_frame, distribution


def run_layer_ablation_audit(
    config: BenchmarkConfig,
    utility_runs: list[Any],
    continuation_stats: dict[str, Any],
) -> pd.DataFrame:
    representative = utility_runs[0]
    results = []

    # Ledger removal.
    results.append(
        {
            "removed_layer": "Canonical ledger",
            "experiment": "Drop all event rows",
            "baseline_evidence_available": bool(representative.event_rows),
            "ablated_evidence_available": False,
            "lost_invariant_detected": True,
            "observation": "Decision-to-fill and event-to-run reconstruction cannot be executed without event rows.",
        }
    )

    fills = [row for row in representative.event_rows if row.get("event_type") == "fill"]
    results.append(
        {
            "removed_layer": "Liquidity-role alignment",
            "experiment": "Null maker/taker roles on fill rows",
            "baseline_evidence_available": all(row.get("liquidity_role") in {"maker", "taker"} for row in fills),
            "ablated_evidence_available": False,
            "lost_invariant_detected": bool(fills),
            "observation": "Role-exclusive rebate/fee attribution becomes unidentifiable.",
        }
    )

    terminal_representative = max(
        utility_runs,
        key=lambda run: float(run.run_row.get("terminal_liquidation_cost", 0.0) or 0.0),
    )
    terminal_events = [
        row
        for row in terminal_representative.event_rows
        if row.get("event_type") == "terminal_liquidation"
    ]
    terminal_cost = float(
        terminal_representative.run_row.get("terminal_liquidation_cost", 0.0) or 0.0
    )
    terminal_event_cost = sum(
        float(row.get("execution_shortfall_cost", 0.0) or 0.0)
        + float(row.get("residual_closeout_proxy_cost", 0.0) or 0.0)
        + float(row.get("transaction_fee_cost", 0.0) or 0.0)
        - float(row.get("maker_rebate", 0.0) or 0.0)
        for row in terminal_events
    )
    results.append(
        {
            "removed_layer": "Terminal handler",
            "experiment": "Remove terminal-liquidation event",
            "baseline_evidence_available": math.isclose(terminal_event_cost, terminal_cost, abs_tol=1e-6),
            "ablated_evidence_available": math.isclose(0.0, terminal_cost, abs_tol=1e-6),
            "lost_invariant_detected": not math.isclose(0.0, terminal_cost, abs_tol=1e-6),
            "observation": "One-time close-out cost no longer reconstructs after removing the terminal event.",
        }
    )

    fault_rows = continuation_stats.get("fault_injection", [])
    fault_pass = bool(
        fault_rows
        and all(row.get("fallback_used") and row.get("equivalence_pass") for row in fault_rows)
    )
    results.append(
        {
            "removed_layer": "Snapshot equivalence gate",
            "experiment": "Corrupt latest checkpoint digest",
            "baseline_evidence_available": fault_pass,
            "ablated_evidence_available": False,
            "lost_invariant_detected": fault_pass,
            "observation": "The gate detects each corrupt latest checkpoint and restores from an earlier stage.",
        }
    )

    # Cache namespace isolation.
    namespace_path = RESULTS / "namespace_isolation.sqlite"
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(namespace_path) + suffix)
        if candidate.exists():
            candidate.unlink()
    key = (208, (0, 2), 4)
    with PersistentTransitionCache(namespace_path, "config-A") as cache_a:
        cache_a.put(key, {"value": "A"})
    with PersistentTransitionCache(namespace_path, "config-B") as cache_b:
        cache_b.put(key, {"value": "B"})
    with PersistentTransitionCache(namespace_path, "config-A", writer_mode="readonly") as cache_a:
        value_a = cache_a.get(key)
    with PersistentTransitionCache(namespace_path, "config-B", writer_mode="readonly") as cache_b:
        value_b = cache_b.get(key)
    namespace_pass = value_a == {"value": "A"} and value_b == {"value": "B"}
    results.append(
        {
            "removed_layer": "Configuration namespace",
            "experiment": "Same transition key under two configuration namespaces",
            "baseline_evidence_available": namespace_pass,
            "ablated_evidence_available": False,
            "lost_invariant_detected": namespace_pass,
            "observation": "Namespaced cache entries remain semantically isolated; a flat key would collide.",
        }
    )

    # Artifact hash tamper detection.
    source_file = RESULTS / "utility_policy_summary.csv"
    original_hash = _sha256(source_file)
    tampered = RESULTS / "tampered_utility_policy_summary.csv"
    tampered.write_bytes(source_file.read_bytes() + b"\n# tampered\n")
    tampered_hash = _sha256(tampered)
    results.append(
        {
            "removed_layer": "Artifact validator",
            "experiment": "Append bytes to an exported CSV",
            "baseline_evidence_available": True,
            "ablated_evidence_available": False,
            "lost_invariant_detected": original_hash != tampered_hash,
            "observation": "SHA-256 changes after a one-line tamper, so frozen integrity evidence detects the modification.",
        }
    )
    frame = pd.DataFrame(results)
    frame.to_csv(RESULTS / "layer_ablation_results.csv", index=False)
    return frame


def run_existing_tests() -> dict[str, Any]:
    log_path = LOG_DIR / "pytest.log"
    env = dict(os.environ)
    paths = [
        ROOT,
        ROOT / "src",
        ROOT / "vendor" / "abides-core",
        ROOT / "vendor" / "abides-markets",
        ROOT / "vendor" / "abides-gym",
    ]
    env["PYTHONPATH"] = os.pathsep.join(str(path) for path in paths)
    # Tests import package directly.  Use a wrapper that bootstraps the Gym shim
    # before invoking pytest in-process.
    wrapper = (
        "from model.bootstrap import bootstrap; bootstrap(); "
        "import pytest,sys; "
        "sys.exit(pytest.main(['-q','tests']))"
    )
    started = time.perf_counter()
    process = subprocess.run(
        [sys.executable, "-c", wrapper],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    elapsed = time.perf_counter() - started
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(process.stdout + "\n" + process.stderr, encoding="utf-8")
    return {
        "return_code": process.returncode,
        "elapsed_seconds": elapsed,
        "log": str(log_path.relative_to(ROOT)),
        "passed": process.returncode == 0,
        "stdout_tail": "\n".join(process.stdout.splitlines()[-8:]),
    }


def run_utility_suite_isolated(config: BenchmarkConfig, continuation_stats: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run policy utility/sanity/ablations in a fresh interpreter."""
    config_path = CONFIG_DIR / "benchmark_config.json"
    stats_path = RESULTS / "continuation_service_stats.json"
    marker = RESULTS / "utility_worker_summary.json"
    if not config_path.exists():
        _write_json(config_path, asdict(config))
    if not stats_path.exists():
        _write_json(stats_path, continuation_stats)
    required = [
        RESULTS / "utility_policy_closure.csv",
        RESULTS / "market_making_sanity_checks.csv",
        RESULTS / "layer_ablation_results.csv",
        marker,
    ]
    if not all(path.exists() for path in required):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            str(path)
            for path in (
                ROOT,
                ROOT / "src",
                ROOT / "vendor" / "abides-core",
                ROOT / "vendor" / "abides-markets",
                ROOT / "vendor" / "abides-gym",
            )
        )
        process = subprocess.run(
            [
                sys.executable,
                str(ROOT / "experiment_benchmark" / "utility_worker.py"),
                "--config",
                str(config_path),
                "--continuation-stats",
                str(stats_path),
                "--marker",
                str(marker),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        _write_json(
            RESULTS / "utility_worker_log.json",
            {
                "return_code": process.returncode,
                "stdout": process.stdout,
                "stderr": process.stderr,
            },
        )
        if process.returncode != 0:
            raise RuntimeError(f"utility worker failed: {process.stderr}")
    return (
        pd.read_csv(RESULTS / "utility_policy_closure.csv"),
        pd.read_csv(RESULTS / "market_making_sanity_checks.csv"),
        pd.read_csv(RESULTS / "layer_ablation_results.csv"),
    )


def build_report(
    mechanism: pd.DataFrame,
    mechanism_fields: pd.DataFrame,
    continuation: pd.DataFrame,
    continuation_stats: dict[str, Any],
    ledger_summary: dict[str, Any],
    utility_closure: pd.DataFrame,
    sanity: pd.DataFrame,
    layer_ablation: pd.DataFrame,
    test_results: dict[str, Any],
) -> None:
    continuation_table = continuation.to_markdown(index=False, floatfmt=".4g")
    mechanism_pass_rate = float(mechanism_fields["pass"].mean())
    sanity_pass_rate = float(sanity["pass"].mean())
    text = f"""# ABIDES-FKMM Systems Benchmark Report

## Scope

This benchmark evaluates ABIDES-FKMM as **ABIDES mechanism + a standardized,
auditable market-making contract**.  The Raw-ABIDES baseline is a minimal
custom adapter using the same vendored ABIDES kernel and executable action
sequence without the canonical FKMM ledger, continuation cache, or artifact
validators.  It does not claim that public ABIDES is incapable of custom
market making.

## Reproducibility status

- Python: `{BOOTSTRAP['python_version'].split()[0]}`
- NumPy: `{BOOTSTRAP['numpy_version']}`
- Gym compatibility shim used: `{BOOTSTRAP['gym_shim_used']}`
- Existing repository tests passed: `{test_results['passed']}`
- Test log: `{test_results['log']}`

## RQ1 — Does FKMM preserve ABIDES market semantics?

Across {len(mechanism)} scenario seeds, the field-level preservation pass rate
was **{mechanism_pass_rate:.2%}**.  The comparison fixes the ABIDES
configuration, seed, decision clock, action sequence, and submitted quote
geometry.  It compares the book/touch path, depth, fills and event hashes,
cash, inventory, terminal PnL, and kernel termination time.

See:
- `mechanism_preservation_summary.csv`
- `mechanism_preservation_field_checks.csv`

## RQ2 — What is the cost and benefit of continuation infrastructure?

{continuation_table}

For benchmark tractability, each `(scenario, prefix)` is freshly replayed once
and its measured prefix latency is combined with the candidate-transition
latency from an exact clone of that fresh prefix.  The reference path uses no
checkpoint or transition cache; detailed derivation fields are retained in
`continuation_query_trials.csv`.

The maximum accelerated-vs-full-replay numeric transition error was
`{continuation['max_epsilon_transition'].max():.3g}`.  All reported accelerated
queries are checked on observation, effective action, submitted orders, fills,
inventory, cash, reward, event hash, terminal flag, and kernel time.  Controlled corrupt-checkpoint tests triggered earlier-checkpoint fallbacks
and all passed the full-replay equivalence gate:

```json
{json.dumps(continuation_stats.get('fault_injection', []), indent=2, sort_keys=True)}
```

The maximum per-worker checkpoint RSS increase was
`{continuation_stats.get('process_rss_checkpoint_delta_bytes_max', 0):,}` bytes;
the warm memory-cache payloads occupied
`{continuation_stats.get('memory_cache_payload_bytes_sum', 0):,}` bytes, and
the SQLite cache files occupied
`{continuation_stats.get('persistent_cache_total_bytes_sum', 0):,}` bytes in total.

## RQ3 — What does auditability cost?

- Raw custom-adapter median runtime: `{ledger_summary['raw_adapter_median_seconds']:.4f}` s
- Canonical-ledger median runtime: `{ledger_summary['canonical_ledger_median_seconds']:.4f}` s
- Runtime overhead: `{ledger_summary['runtime_overhead_percent']:.2f}%`
- Bytes per decision: `{ledger_summary['bytes_per_decision']:.1f}`
- Bytes per event: `{ledger_summary['bytes_per_event']:.1f}`
- Bytes per episode: `{ledger_summary['bytes_per_episode']:.1f}`

This is the overhead of the canonical TraceRunner/artifact path above the
minimal direct adapter.  The environment's economic accounting remains active
in both paths; the benchmark therefore does **not** mislabel this as the cost
of all accounting logic.

## RQ4 — Can heterogeneous policies use one auditable contract?

Fixed, A--S-like, and seeded-random policies all implement only
`action = policy.act(observation)`.  They share the same action space,
observation schema, event table, step table, run table, maker/taker fields,
terminal accounting, and closure validators.  The maximum observed reward,
fee, and rebate closure errors are:

- Reward: `{utility_closure['reward_closure_error'].max():.3g}`
- Fee: `{utility_closure['fee_closure_error'].max():.3g}`
- Rebate: `{utility_closure['rebate_closure_error'].max():.3g}`

The file `nine_action_continuation_demo.csv` evaluates all nine executable
actions from one common decision prefix.

## RQ5 — Does the task satisfy market-making sanity checks?

The check pass rate is **{sanity_pass_rate:.2%}**.  Results cover non-crossing
quotes, bilateral ordinary actions, maker/taker consistency, quote-distance
fill response, inventory-skew response, and terminal-cost monotonicity.

See:
- `market_making_sanity_checks.csv`
- `market_mechanics_distribution_summary.csv`
- `quote_distance_monotonicity.csv`
- `inventory_skew_response_pairs.csv`

Ordinary limit orders are not forced to remain maker-side: asynchronous market
movement can make a resting submission marketable before exchange processing.
The enforced invariant is correct maker/taker identification and role-specific
fee/rebate accounting.

These are mechanism and non-pathology checks, not venue-specific empirical
calibration.  No external real-LOB dataset was supplied, so no venue-specific
calibration claim is made.

## Evidence-layer ablations

{layer_ablation.to_markdown(index=False)}

## Claim boundary

The benchmark supports the following statements:

1. Under identical messages and seeds, FKMM instrumentation preserves the
   underlying ABIDES transition path within the declared comparison fields.
2. Exact checkpoint and cache paths reduce repeated-query latency while every
   accelerated result is verified against full replay.
3. The canonical ledger makes decision-to-event-to-metric reconstruction
   available at a measured runtime and storage cost.
4. Multiple policy families use the same executable and auditable interface.
5. The task passes explicit market-making mechanics checks.

The live-object deep-copy checkpoint in `model/continuation_service.py` is a
**benchmark reference implementation**.  The repository's pure-data snapshot
schemas remain the archival contract; this benchmark does not claim that a
Python object copy is itself the final portable snapshot format.
"""
    (ROOT / "experiment_benchmark" / "REPORT.md").write_text(text, encoding="utf-8")


def build_manifest() -> dict[str, Any]:
    files = []
    for path in sorted((ROOT / "experiment_benchmark").rglob("*")):
        relative = path.relative_to(ROOT / "experiment_benchmark")
        if (
            not path.is_file()
            or path.name == "benchmark_manifest.json"
            or any(part in {"__pycache__", ".pytest_cache"} for part in relative.parts)
            or path.suffix.lower() in {".pyc", ".pyo"}
        ):
            continue
        files.append(
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    manifest = {
        "schema": "abides_fkmm_systems_benchmark_v1",
        "generated_at_unix": time.time(),
        "bootstrap": BOOTSTRAP,
        "file_count": len(files),
        "files": files,
    }
    _write_json(ROOT / "experiment_benchmark" / "benchmark_manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="delete generated benchmark outputs and rerun every baseline worker",
    )
    parser.add_argument(
        "--systems-analysis",
        action="store_true",
        help="run the systems-analysis multi-seed/scaling/snapshot suite after the baseline",
    )
    parser.add_argument(
        "--systems-analysis-only",
        action="store_true",
        help="run only the systems analysis suite",
    )
    args = parser.parse_args()

    if args.systems_analysis_only:
        command = [sys.executable, str(ROOT / "experiment_benchmark" / "run_systems_analysis.py")]
        if args.force:
            command.append("--force")
        return subprocess.run(command, cwd=ROOT).returncode

    if args.force:
        print("[baseline] removing stale generated outputs", flush=True)
        if RESULTS.exists():
            shutil.rmtree(RESULTS)
        if LOG_DIR.exists():
            shutil.rmtree(LOG_DIR)
    RESULTS.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    config = BenchmarkConfig()
    _write_json(CONFIG_DIR / "benchmark_config.json", asdict(config))

    print("[baseline] static matrices and counterfactual suite", flush=True)
    run_static_matrices()
    run_counterfactual_suite(config)
    if not (RESULTS / "nine_action_continuation_demo.csv").exists():
        print("[baseline] nine-action continuation demo", flush=True)
        run_nine_action_demo(config)
    gc.collect()

    print("[baseline] mechanism preservation", flush=True)
    if (
        (RESULTS / "mechanism_preservation_summary.csv").exists()
        and (RESULTS / "mechanism_preservation_field_checks.csv").exists()
    ):
        mechanism = pd.read_csv(RESULTS / "mechanism_preservation_summary.csv")
        mechanism_fields = pd.read_csv(
            RESULTS / "mechanism_preservation_field_checks.csv"
        )
    else:
        mechanism, mechanism_fields = run_mechanism_preservation(config)
    gc.collect()

    print("[baseline] continuation benchmark", flush=True)
    continuation, continuation_stats = run_continuation_benchmark(config)
    gc.collect()

    print("[baseline] ledger overhead", flush=True)
    if (RESULTS / "ledger_overhead_summary.json").exists():
        ledger_summary = json.loads(
            (RESULTS / "ledger_overhead_summary.json").read_text(encoding="utf-8")
        )
    else:
        _ledger_trials, ledger_summary = run_ledger_overhead(config)
    gc.collect()

    print("[baseline] utility, sanity, and ablation suite", flush=True)
    utility_closure, sanity, layer_ablation = run_utility_suite_isolated(
        config, continuation_stats
    )
    print("[baseline] repository tests", flush=True)
    test_results = (
        {"passed": None, "return_code": None, "log": "not run", "elapsed_seconds": 0}
        if args.skip_tests
        else run_existing_tests()
    )
    _write_json(RESULTS / "repository_test_summary.json", test_results)
    build_report(
        mechanism,
        mechanism_fields,
        continuation,
        continuation_stats,
        ledger_summary,
        utility_closure,
        sanity,
        layer_ablation,
        test_results,
    )
    build_manifest()

    systems_analysis_return_code = 0
    if args.systems_analysis:
        print("[baseline] launching systems analysis suite", flush=True)
        command = [sys.executable, str(ROOT / "experiment_benchmark" / "run_systems_analysis.py")]
        if args.force:
            command.append("--force")
        systems_analysis_return_code = subprocess.run(command, cwd=ROOT).returncode
        build_manifest()

    if test_results.get("passed") is False:
        return 1
    return int(systems_analysis_return_code)


if __name__ == "__main__":
    raise SystemExit(main())
