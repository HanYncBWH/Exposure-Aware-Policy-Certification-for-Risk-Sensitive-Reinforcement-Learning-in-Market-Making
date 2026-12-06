"""Benchmarks for correctness-preserving simulator and cache accelerations."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from abides_fkmm import canonical_hash
from abides_gym.envs.core_environment import AbidesGymCoreEnv
from model.config import deterministic_action_sequence, make_environment
from model.continuation_service import (
    ContinuationQueryService,
    clear_checkpoint_ladder_cache,
    compare_transition_results,
)

from .config import AIRLConfig, make_profile_config


def _episode_trial(
    config: AIRLConfig,
    *,
    scenario_seed: int,
    optimized: bool,
) -> tuple[float, str]:
    environment = make_environment(
        make_profile_config(
            config.training_market_profile,
            checkpoint_interval=config.checkpoint_interval,
            horizon=config.horizon,
        )
    )
    observation = environment.reset(seed=int(scenario_seed))
    semantic_rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for decision, action in enumerate(
        deterministic_action_sequence(config.horizon)
    ):
        if optimized:
            next_observation, reward, done, info = environment.step(int(action))
        else:
            environment.gym_agent.copy_raw_state_on_wakeup = True
            next_observation, reward, done, info = AbidesGymCoreEnv.step(
                environment, int(action)
            )
            environment.step_index += 1
            environment._pending_policy_decision = {}
        semantic_rows.append(
            {
                "decision_index": decision,
                "observation": np.asarray(next_observation)
                .astype(float)
                .reshape(-1)
                .tolist(),
                "reward": float(reward),
                "done": bool(done),
                "info_sha256": canonical_hash(info),
            }
        )
        observation = next_observation
        if done:
            break
    elapsed = time.perf_counter() - started
    return elapsed, canonical_hash(
        {
            "terminal_observation": np.asarray(observation)
            .astype(float)
            .reshape(-1)
            .tolist(),
            "steps": semantic_rows,
        }
    )


def benchmark_step_fusion(
    config: AIRLConfig, *, repetitions: int = 3
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for repetition in range(int(repetitions)):
        # Use the first frozen training seeds rather than unusually quiet
        # synthetic seeds, so the reported speedup reflects the paper workload.
        scenario_seed = config.seed_scan_start + config.seed_scan_step * repetition
        order = (False, True) if repetition % 2 == 0 else (True, False)
        results = {}
        for optimized in order:
            elapsed, semantic_hash = _episode_trial(
                config,
                scenario_seed=scenario_seed,
                optimized=optimized,
            )
            results[optimized] = (elapsed, semantic_hash)
        legacy_seconds, legacy_hash = results[False]
        optimized_seconds, optimized_hash = results[True]
        rows.append(
            {
                "repetition": repetition,
                "scenario_seed": scenario_seed,
                "legacy_four_deepcopy_seconds": legacy_seconds,
                "optimized_fused_zero_copy_seconds": optimized_seconds,
                "speedup": legacy_seconds / optimized_seconds,
                "legacy_semantic_sha256": legacy_hash,
                "optimized_semantic_sha256": optimized_hash,
                "semantic_hash_equal": legacy_hash == optimized_hash,
            }
        )
    return {
        "trials": rows,
        "summary": {
            "repetition_count": len(rows),
            "median_speedup": float(np.median([row["speedup"] for row in rows])),
            "minimum_speedup": float(np.min([row["speedup"] for row in rows])),
            "all_semantic_hashes_equal": all(
                bool(row["semantic_hash_equal"]) for row in rows
            ),
            "optimization": (
                "fused read-only raw-state parsing removes four redundant "
                "deepcopies and one redundant agent-buffer deepcopy"
            ),
        },
    }


def benchmark_checkpoint_ladder_cache(
    config: AIRLConfig, *, output_directory: Path
) -> dict[str, Any]:
    clear_checkpoint_ladder_cache()
    environment_config = make_profile_config(
        config.training_market_profile,
        checkpoint_interval=config.checkpoint_interval,
        horizon=config.horizon,
    )
    scenario_seed = 796
    actions = deterministic_action_sequence(config.horizon)
    times: list[float] = []
    hits: list[bool] = []
    services = []
    for index in range(2):
        service = ContinuationQueryService(
            environment_config,
            output_directory / f"ladder_cache_{index}.sqlite",
            reuse_checkpoint_ladders=True,
            measure_checkpoint_memory=False,
        )
        started = time.perf_counter()
        service.build_checkpoint_ladder(
            scenario_seed, actions, config.checkpoint_interval
        )
        times.append(time.perf_counter() - started)
        hits.append(service.last_checkpoint_ladder_cache_hit)
        services.append(service)
    try:
        prefix = tuple(actions[:20])
        accelerated, *_ = services[1].checkpoint_tail(
            scenario_seed, prefix, 4
        )
        reference, _ = services[0].full_replay(
            scenario_seed, prefix, 4
        )
        comparison = compare_transition_results(accelerated, reference)
    finally:
        for service in services:
            service.close()
        for path in output_directory.glob("ladder_cache_*.sqlite*"):
            path.unlink()
    return {
        "cold_build_seconds": times[0],
        "cache_hit_seconds": times[1],
        "speedup": times[0] / max(times[1], 1.0e-12),
        "cold_build_cache_hit": hits[0],
        "second_build_cache_hit": hits[1],
        "transition_equivalence": comparison,
        "cache_key": (
            "environment config + scenario seed + full action prefix + "
            "checkpoint interval + action-contract hash"
        ),
    }
