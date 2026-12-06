#!/usr/bin/env python3
"""Isolated workers for the systems_analysis ABIDES-FKMM systems evaluation."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap
bootstrap()

from abides_fkmm import CallablePolicyAdapter, RunContext, TraceRunner
from model.config import BenchmarkConfig, deterministic_action_sequence, make_environment
from model.continuation_service import (
    ContinuationQueryService,
    _deep_size,
    compare_transition_results,
)
from model.portable_snapshot import (
    PortableReplaySnapshot,
    capture_portable_replay_snapshot,
    restore_portable_replay_snapshot,
)
from model.raw_abides_mm_adapter import RawABIDESMMAdapter


def _public_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalise_config(raw: dict[str, Any]) -> BenchmarkConfig:
    payload = dict(raw)
    for key in ("scenario_seeds", "continuation_prefixes", "candidate_actions"):
        if key in payload:
            payload[key] = tuple(payload[key])
    return BenchmarkConfig(**payload)


def _timed(fn):
    started = time.perf_counter_ns()
    value = fn()
    return value, (time.perf_counter_ns() - started) / 1_000_000.0


def _sequence_adapter(actions: tuple[int, ...], signature: str) -> CallablePolicyAdapter:
    cursor = {"index": 0}

    def choose(_observation: Any) -> int:
        index = cursor["index"]
        cursor["index"] += 1
        return int(actions[index])

    return CallablePolicyAdapter(
        choose,
        actor_kind="analytic_sequence",
        policy_signature=signature,
        action_count=9,
    )


def _trace_run(config: BenchmarkConfig, seed: int, actions: tuple[int, ...]):
    signature = f"systems_analysis-scale-sequence-{seed}-{len(actions)}"
    context = RunContext(
        method="Systems Analysis-Canonical-Ledger",
        gamma=0.0,
        policy_seed=0,
        scenario_seed=int(seed),
        horizon=len(actions),
        policy_signature=signature,
        scenario_settings={"benchmark": "systems_analysis-scaling"},
    )
    environment = make_environment(config)
    started = time.perf_counter()
    run = TraceRunner(environment).run(
        _sequence_adapter(actions, signature), context
    )
    return environment, run, time.perf_counter() - started


def _frame_bytes(rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    return len(pd.DataFrame(rows).to_csv(index=False).encode("utf-8"))


def _delete_cache(path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(path) + suffix)
        if candidate.exists():
            candidate.unlink()


def run_robustness(task: dict[str, Any], output: Path) -> None:
    config = _normalise_config(task["config"])
    seed = int(task["seed"])
    prefixes = tuple(int(x) for x in task["prefixes"])
    actions = tuple(int(x) for x in task["actions"])
    repetitions = int(task["repetitions"])
    cache_path = output.with_suffix(".sqlite")
    _delete_cache(cache_path)
    service = ContinuationQueryService(config, cache_path)
    sequence = deterministic_action_sequence(max(prefixes))
    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss
    (ladder, build_ms) = _timed(
        lambda: service.build_checkpoint_ladder(seed, sequence, config.checkpoint_interval)
    )
    rss_after = process.memory_info().rss
    rows: list[dict[str, Any]] = []
    all_equivalent = True
    try:
        for prefix_length in prefixes:
            prefix = tuple(sequence[:prefix_length])
            for repetition in range(repetitions):
                prefix_environment, prefix_latency_ms = _timed(
                    lambda prefix=prefix: service.replay_prefix(seed, prefix)
                )
                for action in actions:
                    reference, candidate_latency_ms = _timed(
                        lambda action=action, prefix_environment=prefix_environment, prefix=prefix: service.candidate_from_prefix_environment(
                            prefix_environment, seed, prefix, action
                        )
                    )
                    accelerated_payload, tail_latency_ms = _timed(
                        lambda action=action, prefix=prefix: service.checkpoint_tail(
                            seed, prefix, action
                        )
                    )
                    accelerated, replayed_steps, checkpoint_stage, fallback = accelerated_payload
                    gate = compare_transition_results(accelerated, reference)
                    all_equivalent = all_equivalent and bool(gate["equivalence_pass"])
                    common = {
                        "scenario_seed": seed,
                        "prefix_length": prefix_length,
                        "candidate_action": action,
                        "repetition": repetition,
                        "cache_state": "cold" if repetition == 0 else "warm",
                    }
                    rows.append(
                        {
                            **common,
                            "mode": "full_replay",
                            "latency_ms": prefix_latency_ms + candidate_latency_ms,
                            "prefix_replay_latency_ms": prefix_latency_ms,
                            "candidate_step_latency_ms": candidate_latency_ms,
                            "replayed_steps": prefix_length,
                            "checkpoint_stage": 0,
                            "fallback_used": False,
                            "epsilon_transition": 0.0,
                            "equivalence_pass": True,
                        }
                    )
                    rows.append(
                        {
                            **common,
                            "mode": "checkpoint_tail",
                            "latency_ms": tail_latency_ms,
                            "prefix_replay_latency_ms": math.nan,
                            "candidate_step_latency_ms": math.nan,
                            "replayed_steps": replayed_steps,
                            "checkpoint_stage": checkpoint_stage,
                            "fallback_used": fallback,
                            **gate,
                        }
                    )
                    del reference, accelerated
                del prefix_environment
                gc.collect()
    finally:
        stats = service.stats()
        service.close()
        _delete_cache(cache_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "schema": "abides_fkmm_systems_analysis_robustness_worker_v1",
                "rows": rows,
                "stats": {
                    **stats,
                    "scenario_seed": seed,
                    "checkpoint_build_ms": build_ms,
                    "checkpoint_count": len(ladder),
                    "rss_before_bytes": rss_before,
                    "rss_after_bytes": rss_after,
                    "rss_checkpoint_delta_bytes": max(0, rss_after - rss_before),
                    "all_equivalent": all_equivalent,
                },
            },
            indent=2,
            sort_keys=True,
            allow_nan=True,
        )
        + "\n",
        encoding="utf-8",
    )


def run_scaling(task: dict[str, Any], output: Path) -> None:
    config = _normalise_config(task["config"])
    seed = int(task["seed"])
    horizon = int(task["horizon"])
    repetitions = int(task.get("repetitions", 3))
    action = int(task.get("representative_action", 4))
    sequence = deterministic_action_sequence(horizon)
    prefix = tuple(sequence)
    cache_path = output.with_suffix(".sqlite")
    _delete_cache(cache_path)
    service = ContinuationQueryService(config, cache_path)
    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss
    (_, build_ms) = _timed(
        lambda: service.build_checkpoint_ladder(seed, sequence, config.checkpoint_interval)
    )
    rss_after = process.memory_info().rss
    rows: list[dict[str, Any]] = []
    all_equivalent = True
    try:
        for repetition in range(repetitions):
            prefix_environment, prefix_latency_ms = _timed(
                lambda: service.replay_prefix(seed, prefix)
            )
            reference, candidate_latency_ms = _timed(
                lambda prefix_environment=prefix_environment: service.candidate_from_prefix_environment(
                    prefix_environment, seed, prefix, action
                )
            )
            accelerated_payload, tail_latency_ms = _timed(
                lambda: service.checkpoint_tail(seed, prefix, action)
            )
            accelerated, replayed_steps, checkpoint_stage, fallback = accelerated_payload
            gate = compare_transition_results(accelerated, reference)
            all_equivalent = all_equivalent and bool(gate["equivalence_pass"])
            base = {
                "dimension": task["dimension"],
                "level": task["level"],
                "scenario_seed": seed,
                "horizon": horizon,
                "repetition": repetition,
                "agent_count_declared": int(task.get("agent_count_declared", 0)),
                "event_intensity_multiplier": float(task.get("event_intensity_multiplier", 1.0)),
            }
            rows.extend(
                [
                    {
                        **base,
                        "mode": "full_replay",
                        "elapsed_ms": prefix_latency_ms + candidate_latency_ms,
                        "replayed_steps": horizon,
                        "checkpoint_stage": 0,
                        "event_count": math.nan,
                        "kernel_message_count": math.nan,
                        "kernel_messages_per_decision": math.nan,
                        "ledger_bytes": math.nan,
                        "terminal_pnl": math.nan,
                        "epsilon_transition": 0.0,
                        "equivalence_pass": True,
                    },
                    {
                        **base,
                        "mode": "checkpoint_tail",
                        "elapsed_ms": tail_latency_ms,
                        "replayed_steps": replayed_steps,
                        "checkpoint_stage": checkpoint_stage,
                        "event_count": math.nan,
                        "kernel_message_count": math.nan,
                        "kernel_messages_per_decision": math.nan,
                        "ledger_bytes": math.nan,
                        "terminal_pnl": math.nan,
                        **gate,
                    },
                ]
            )
            del prefix_environment, reference, accelerated
            gc.collect()

        raw = RawABIDESMMAdapter(config).run(seed, sequence)
        trace_environment, trace_run, trace_seconds = _trace_run(config, seed, sequence)
        raw_events = sum(len(row.get("fills", ())) for row in raw.rows)
        kernel_message_count = int(getattr(trace_environment.kernel, "ttl_messages", 0) or 0)
        ledger_bytes = (
            _frame_bytes(list(trace_run.action_rows))
            + _frame_bytes(list(trace_run.step_rows))
            + _frame_bytes(list(trace_run.event_rows))
            + _frame_bytes([trace_run.run_row])
        )
        common = {
            "dimension": task["dimension"],
            "level": task["level"],
            "scenario_seed": seed,
            "horizon": horizon,
            "repetition": 0,
            "agent_count_declared": int(task.get("agent_count_declared", 0)),
            "event_intensity_multiplier": float(task.get("event_intensity_multiplier", 1.0)),
            "replayed_steps": horizon,
            "checkpoint_stage": 0,
            "epsilon_transition": 0.0,
            "equivalence_pass": True,
        }
        rows.extend(
            [
                {
                    **common,
                    "mode": "raw_custom_adapter",
                    "elapsed_ms": raw.elapsed_seconds * 1000.0,
                    "event_count": raw_events,
                    "kernel_message_count": math.nan,
                    "kernel_messages_per_decision": math.nan,
                    "ledger_bytes": 0,
                    "terminal_pnl": float(raw.terminal_row["terminal_pnl"]),
                },
                {
                    **common,
                    "mode": "fkmm_canonical_ledger",
                    "elapsed_ms": trace_seconds * 1000.0,
                    "event_count": len(trace_run.event_rows),
                    "kernel_message_count": kernel_message_count,
                    "kernel_messages_per_decision": kernel_message_count / max(1, horizon),
                    "ledger_bytes": ledger_bytes,
                    "terminal_pnl": float(trace_run.run_row["terminal_pnl"]),
                },
            ]
        )
    finally:
        stats = service.stats()
        service.close()
        _delete_cache(cache_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "schema": "abides_fkmm_systems_analysis_scaling_worker_v1",
                "task": task,
                "rows": rows,
                "stats": {
                    **stats,
                    "checkpoint_build_ms": build_ms,
                    "rss_before_bytes": rss_before,
                    "rss_after_bytes": rss_after,
                    "rss_checkpoint_delta_bytes": max(0, rss_after - rss_before),
                    "all_equivalent": all_equivalent,
                },
            },
            indent=2,
            sort_keys=True,
            allow_nan=True,
        )
        + "\n",
        encoding="utf-8",
    )


def run_snapshot(task: dict[str, Any], output: Path) -> None:
    config = _normalise_config(task["config"])
    seed = int(task["seed"])
    prefixes = tuple(int(x) for x in task["prefixes"])
    repetitions = int(task.get("repetitions", 3))
    action = int(task.get("representative_action", 4))
    sequence = deterministic_action_sequence(max(prefixes))
    cache_path = output.with_suffix(".sqlite")
    _delete_cache(cache_path)
    service = ContinuationQueryService(config, cache_path)
    rows: list[dict[str, Any]] = []
    portability_samples: list[dict[str, Any]] = []
    try:
        for prefix_length in prefixes:
            prefix = tuple(sequence[:prefix_length])
            for repetition in range(repetitions):
                prefix_environment, full_replay_ms = _timed(
                    lambda prefix=prefix: service.replay_prefix(seed, prefix)
                )
                reference, reference_candidate_ms = _timed(
                    lambda prefix_environment=prefix_environment, prefix=prefix: service.candidate_from_prefix_environment(
                        prefix_environment, seed, prefix, action
                    )
                )
                live_clone, live_capture_ms = _timed(
                    lambda prefix_environment=prefix_environment: copy.deepcopy(prefix_environment)
                )
                live_bytes = _deep_size(live_clone)
                live_result, live_candidate_ms = _timed(
                    lambda live_clone=live_clone, prefix=prefix: service.candidate_from_prefix_environment(
                        live_clone, seed, prefix, action
                    )
                )
                live_gate = compare_transition_results(live_result, reference)

                snapshot, pure_capture_ms = _timed(
                    lambda prefix_environment=prefix_environment, prefix=prefix: capture_portable_replay_snapshot(
                        prefix_environment,
                        config,
                        seed,
                        prefix,
                        metadata={"benchmark": "systems_analysis-pure-data-snapshot"},
                    )
                )
                json_bytes, serialize_ms = _timed(snapshot.to_json_bytes)
                decoded, deserialize_ms = _timed(
                    lambda json_bytes=json_bytes: PortableReplaySnapshot.from_json_bytes(json_bytes)
                )
                restored, pure_restore_ms = _timed(
                    lambda decoded=decoded: restore_portable_replay_snapshot(decoded)
                )
                pure_result, pure_candidate_ms = _timed(
                    lambda restored=restored, prefix=prefix: service.candidate_from_prefix_environment(
                        restored, seed, prefix, action
                    )
                )
                pure_gate = compare_transition_results(pure_result, reference)
                common = {
                    "scenario_seed": seed,
                    "prefix_length": prefix_length,
                    "repetition": repetition,
                    "candidate_action": action,
                    "full_replay_prefix_ms": full_replay_ms,
                    "reference_candidate_ms": reference_candidate_ms,
                }
                rows.extend(
                    [
                        {
                            **common,
                            "snapshot_mode": "live_object_deepcopy",
                            "capture_ms": live_capture_ms,
                            "serialize_ms": math.nan,
                            "deserialize_ms": math.nan,
                            "restore_ms": live_capture_ms,
                            "candidate_ms": live_candidate_ms,
                            "snapshot_bytes": live_bytes,
                            **live_gate,
                        },
                        {
                            **common,
                            "snapshot_mode": "portable_pure_data_replay_restore",
                            "capture_ms": pure_capture_ms,
                            "serialize_ms": serialize_ms,
                            "deserialize_ms": deserialize_ms,
                            "restore_ms": pure_restore_ms,
                            "candidate_ms": pure_candidate_ms,
                            "snapshot_bytes": len(json_bytes),
                            **pure_gate,
                        },
                    ]
                )
                if repetition == 0:
                    sample_path = output.parent / f"portable_snapshot_seed_{seed}_prefix_{prefix_length}.json"
                    sample_path.write_bytes(json_bytes)
                    portability_samples.append(
                        {
                            "scenario_seed": seed,
                            "prefix_length": prefix_length,
                            "snapshot_path": _public_path(sample_path),
                            "state_digest": decoded.state_digest,
                            "candidate_action": action,
                            "reference_cache_value": reference.cache_value(),
                        }
                    )
                del prefix_environment, live_clone, restored
                gc.collect()
    finally:
        service.close()
        _delete_cache(cache_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "schema": "abides_fkmm_systems_analysis_snapshot_worker_v1",
                "rows": rows,
                "portability_samples": portability_samples,
            },
            indent=2,
            sort_keys=True,
            allow_nan=True,
        )
        + "\n",
        encoding="utf-8",
    )


def run_market(task: dict[str, Any], output: Path) -> None:
    config = _normalise_config(task["config"])
    seed = int(task["seed"])
    horizon = int(task.get("horizon", 60))
    sequence = deterministic_action_sequence(horizon)
    environment = make_environment(config)
    observation = environment.reset(seed=seed)
    queue_imbalances = [float(np.asarray(observation).reshape(-1)[3])]
    spreads: list[float] = []
    mids: list[float] = []
    event_count = 0
    fill_count = 0
    maker_fill_count = 0
    taker_fill_count = 0
    non_crossing_pass = True
    strict_bilateral_pass = True
    unconstrained_bilateral_pass = True
    capacity_projection_pass = True
    one_sided_capacity_projection_count = 0
    unconstrained_ordinary_action_count = 0
    role_consistency_pass = True
    ordinary_action_count = 0
    start = time.perf_counter()
    last_info: dict[str, Any] = {}
    for action in sequence:
        observation, _reward, done, info = environment.step(int(action))
        last_info = dict(info)
        queue_imbalances.append(float(np.asarray(observation).reshape(-1)[3]))
        spreads.append(float(info.get("spread", 0.0)))
        mids.append(float(info.get("midprice", 0.0)))
        events = [dict(row) for row in info.get("exchange_events", ())]
        event_count += len(events)
        for event in events:
            if event.get("event_type") == "fill":
                fill_count += 1
                role = event.get("liquidity_role")
                role_consistency_pass = role_consistency_pass and role in {"maker", "taker"}
                maker_fill_count += int(role == "maker")
                taker_fill_count += int(role == "taker")
        if int(action) != 1:
            ordinary_action_count += 1
            bid = info.get("quoted_bid")
            ask = info.get("quoted_ask")
            if bid is not None and ask is not None:
                non_crossing_pass = non_crossing_pass and float(bid) < float(ask)
            submitted_sides = {
                row.get("direction")
                for row in info.get("executable_orders", ())
                if row.get("type") == "LMT"
            }
            is_bilateral = submitted_sides == {"BUY", "SELL"}
            strict_bilateral_pass = strict_bilateral_pass and is_bilateral
            mapping_reason = str(info.get("action_mapping", {}).get("mapping_reason", "") or "")
            inventory_before = float(info.get("inventory_before", 0.0) or 0.0)
            if mapping_reason in {"buy_inventory_capacity", "sell_inventory_capacity"}:
                one_sided_capacity_projection_count += int(not is_bilateral)
                expected_capacity_projection = (
                    mapping_reason == "buy_inventory_capacity"
                    and submitted_sides == {"SELL"}
                    and inventory_before >= float(config.inventory_limit)
                ) or (
                    mapping_reason == "sell_inventory_capacity"
                    and submitted_sides == {"BUY"}
                    and inventory_before <= -float(config.inventory_limit)
                )
                capacity_projection_pass = capacity_projection_pass and expected_capacity_projection
            else:
                unconstrained_ordinary_action_count += 1
                unconstrained_bilateral_pass = unconstrained_bilateral_pass and is_bilateral
        if done:
            break
    terminal_reward, terminal_info = environment.finalize_episode()
    elapsed = time.perf_counter() - start
    q = np.asarray(queue_imbalances, dtype=float)
    mid_changes = np.diff(np.asarray(mids, dtype=float)) if len(mids) > 1 else np.asarray([])
    result = {
        "profile": task["profile"],
        "scenario_seed": seed,
        "horizon": horizon,
        "elapsed_seconds": elapsed,
        "declared_background_agents": int(task.get("declared_background_agents", 0)),
        "event_intensity_multiplier": float(task.get("event_intensity_multiplier", 1.0)),
        "event_count": event_count,
        "events_per_decision": event_count / max(1, horizon),
        "kernel_message_count": int(getattr(environment.kernel, "ttl_messages", 0) or 0),
        "kernel_messages_per_decision": int(getattr(environment.kernel, "ttl_messages", 0) or 0) / max(1, horizon),
        "fill_count": fill_count,
        "maker_fill_count": maker_fill_count,
        "taker_fill_count": taker_fill_count,
        "queue_imbalance_mean": float(np.mean(q)),
        "queue_imbalance_std": float(np.std(q)),
        "queue_imbalance_min": float(np.min(q)),
        "queue_imbalance_max": float(np.max(q)),
        "queue_imbalance_unique_1e6": int(len(set(np.round(q, 6).tolist()))),
        "queue_imbalance_nonconstant": bool(np.std(q) > 1.0e-9),
        "spread_mean": float(np.mean(spreads)) if spreads else math.nan,
        "spread_p95": float(np.quantile(spreads, 0.95)) if spreads else math.nan,
        "mid_change_std": float(np.std(mid_changes)) if len(mid_changes) else 0.0,
        "non_crossing_pass": bool(non_crossing_pass),
        "strict_bilateral_pass": bool(strict_bilateral_pass),
        "unconstrained_bilateral_pass": bool(unconstrained_bilateral_pass),
        "capacity_projection_pass": bool(capacity_projection_pass),
        "one_sided_capacity_projection_count": int(one_sided_capacity_projection_count),
        "unconstrained_ordinary_action_count": int(unconstrained_ordinary_action_count),
        "role_consistency_pass": bool(role_consistency_pass),
        "ordinary_action_count": ordinary_action_count,
        "terminal_inventory": float(terminal_info.get("inventory", math.nan)),
        "terminal_pnl": float(terminal_info.get("terminal_pnl", math.nan)),
        "terminal_reward": float(terminal_reward),
        "terminal_liquidation_cost": float(terminal_info.get("terminal_liquidation_cost", 0.0)),
        "observation_space_violation_count": int(last_info.get("observation_space_violation_count", 0)),
        "invalid_limit_price_count": int(last_info.get("invalid_limit_price_count", 0)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "schema": "abides_fkmm_systems_analysis_market_worker_v1",
                "task": task,
                "result": result,
            },
            indent=2,
            sort_keys=True,
            allow_nan=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("robustness", "scaling", "snapshot", "market"), required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = _load_json(args.task)
    if args.mode == "robustness":
        run_robustness(task, args.output)
    elif args.mode == "scaling":
        run_scaling(task, args.output)
    elif args.mode == "snapshot":
        run_snapshot(task, args.output)
    else:
        run_market(task, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
