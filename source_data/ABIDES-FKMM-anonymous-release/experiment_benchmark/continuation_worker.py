#!/usr/bin/env python3
"""Isolated continuation-query performance/equivalence benchmark worker."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap
bootstrap()

from model.config import BenchmarkConfig, deterministic_action_sequence
from model.continuation_service import ContinuationQueryService, compare_transition_results


def _load_config(path: Path) -> BenchmarkConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("scenario_seeds", "continuation_prefixes", "candidate_actions"):
        if key in payload:
            payload[key] = tuple(payload[key])
    return BenchmarkConfig(**payload)


def _timed(fn):
    started = time.perf_counter_ns()
    value = fn()
    return value, (time.perf_counter_ns() - started) / 1_000_000.0


def _cache_total_bytes(path: Path) -> int:
    total = 0
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(path) + suffix)
        if candidate.exists():
            total += candidate.stat().st_size
    return total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prefix-length", type=int, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = _load_config(args.config)
    prefix_length = int(args.prefix_length)
    if prefix_length not in config.continuation_prefixes:
        raise ValueError("prefix length is outside benchmark configuration")
    all_actions = deterministic_action_sequence(max(config.continuation_prefixes))
    prefix = tuple(all_actions[:prefix_length])
    cache_path = args.output.with_suffix(".sqlite")
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(cache_path) + suffix)
        if candidate.exists():
            candidate.unlink()

    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss
    service = ContinuationQueryService(config, cache_path)
    build_started = time.perf_counter()
    service.build_checkpoint_ladder(args.seed, prefix, config.checkpoint_interval)
    build_seconds = time.perf_counter() - build_started
    rss_after = process.memory_info().rss

    references = {}
    rows: list[dict[str, Any]] = []
    try:
        # A fresh full replay establishes the prefix once.  Candidate latency is
        # measured from an exact clone of that full-replayed state.  The reported
        # full-replay query latency is prefix replay + candidate transition; the
        # common prefix timing is reused across actions only to keep benchmark
        # generation tractable.
        (prefix_environment, prefix_latency_ms) = _timed(
            lambda: service.replay_prefix(args.seed, prefix)
        )
        for action in config.candidate_actions:
            (reference, candidate_latency_ms) = _timed(
                lambda action=action: service.candidate_from_prefix_environment(
                    prefix_environment, args.seed, prefix, action
                )
            )
            references[action] = reference
            rows.append(
                {
                    "mode": "full_replay",
                    "scenario_seed": args.seed,
                    "prefix_length": prefix_length,
                    "candidate_action": action,
                    "repetition": 0,
                    "latency_ms": prefix_latency_ms + candidate_latency_ms,
                    "prefix_replay_latency_ms": prefix_latency_ms,
                    "candidate_step_latency_ms": candidate_latency_ms,
                    "replayed_steps": prefix_length,
                    "checkpoint_stage": 0,
                    "fallback_used": False,
                    "epsilon_transition": 0.0,
                    "equivalence_pass": True,
                    "reference_derivation": "fresh full replay to prefix plus exact candidate clone",
                }
            )
        del prefix_environment
        gc.collect()

        for action, reference in references.items():
            (payload, latency_ms) = _timed(
                lambda action=action: service.checkpoint_tail(
                    args.seed, prefix, action
                )
            )
            result, tail_steps, checkpoint_stage, fallback = payload
            rows.append(
                {
                    "mode": "checkpoint_tail",
                    "scenario_seed": args.seed,
                    "prefix_length": prefix_length,
                    "candidate_action": action,
                    "repetition": 0,
                    "latency_ms": latency_ms,
                    "replayed_steps": tail_steps,
                    "checkpoint_stage": checkpoint_stage,
                    "fallback_used": fallback,
                    "reference_derivation": "compared with independent full replay",
                    **compare_transition_results(result, reference),
                }
            )
            service.memory_put(service.key(args.seed, prefix, action), reference)
            service.persistent_put(service.key(args.seed, prefix, action), reference)
            gc.collect()

        for action, reference in references.items():
            key = service.key(args.seed, prefix, action)
            result, latency_ms = _timed(lambda key=key: service.memory_get(key))
            if result is None:
                raise RuntimeError("memory cache miss after warm-up")
            rows.append(
                {
                    "mode": "memory_cache",
                    "scenario_seed": args.seed,
                    "prefix_length": prefix_length,
                    "candidate_action": action,
                    "repetition": 0,
                    "latency_ms": latency_ms,
                    "replayed_steps": 0,
                    "checkpoint_stage": prefix_length,
                    "fallback_used": False,
                    **compare_transition_results(result, reference),
                }
            )
            result, latency_ms = _timed(lambda key=key: service.persistent_get(key))
            if result is None:
                raise RuntimeError("persistent cache miss after warm-up")
            rows.append(
                {
                    "mode": "persistent_cache",
                    "scenario_seed": args.seed,
                    "prefix_length": prefix_length,
                    "candidate_action": action,
                    "repetition": 0,
                    "latency_ms": latency_ms,
                    "replayed_steps": 0,
                    "checkpoint_stage": prefix_length,
                    "fallback_used": False,
                    **compare_transition_results(result, reference),
                }
            )

        ladder = service.checkpoints[args.seed]
        latest_stage = max(stage for stage in ladder if stage <= prefix_length)
        original_digest = ladder[latest_stage].capture_digest
        ladder[latest_stage].capture_digest = "fault-injected-digest"
        injected_result, tail, used_stage, fallback = service.checkpoint_tail(
            args.seed, prefix, 0
        )
        ladder[latest_stage].capture_digest = original_digest
        fault = {
            "fault_injected": True,
            "corrupted_stage": latest_stage,
            "fallback_stage": used_stage,
            "replayed_steps": tail,
            "fallback_used": fallback,
            **compare_transition_results(injected_result, references[0]),
        }

        stats = service.stats()
        stats.update(
            {
                "scenario_seed": args.seed,
                "prefix_length": prefix_length,
                "checkpoint_build_seconds": build_seconds,
                "process_rss_before_checkpoint_bytes": rss_before,
                "process_rss_after_checkpoint_bytes": rss_after,
                "process_rss_checkpoint_delta_bytes": max(0, rss_after - rss_before),
                "persistent_cache_total_bytes": _cache_total_bytes(cache_path),
                "memory_cache_payload_bytes": sum(
                    len(pickle.dumps(value.cache_value(), protocol=pickle.HIGHEST_PROTOCOL))
                    for value in service.memory_cache.values()
                ),
                "fault_injection": fault,
            }
        )
    finally:
        service.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "schema": "abides_fkmm_continuation_benchmark_worker_v1",
                "scenario_seed": args.seed,
                "prefix_length": prefix_length,
                "rows": rows,
                "stats": stats,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    # Numeric storage statistics are retained in JSON; cache binaries are not
    # required for reproducing the benchmark and are removed from the package.
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(cache_path) + suffix)
        if candidate.exists():
            candidate.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
