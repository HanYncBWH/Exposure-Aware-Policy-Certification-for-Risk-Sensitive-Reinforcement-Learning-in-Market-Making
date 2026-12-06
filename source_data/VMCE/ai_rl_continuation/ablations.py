"""Checkpoint, rollout-depth, cache, and fault-injection ablations."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from abides_fkmm.action_contract import valid_action_mask
from model.continuation_service import ContinuationQueryService
from .branching import (
    BranchState,
    compare_candidate_rollouts,
    corrupt_latest_checkpoint,
    evaluate_candidate_rollout,
)
from .config import AIRLConfig, make_profile_config


def checkpoint_interval_ablation(
    config: AIRLConfig,
    branch_states: Sequence[BranchState],
    behavior_episode_rows: Sequence[Mapping[str, Any]],
    *,
    rollout_policy: Any,
    bootstrap_agent: Any,
    output_directory: Path,
    max_scenarios: int = 10,
) -> list[dict[str, Any]]:
    """Measure interval 10/20/40 at fixed branches and H=5.

    Full replay remains the reference for every cell.  The reported memory is
    the recursive in-process estimate of all checkpoint objects in a ladder,
    not a serialized byte count.
    """

    output_directory.mkdir(parents=True, exist_ok=True)
    episode_actions = {
        (str(row["split"]), str(row["market_profile"]), int(row["scenario_seed"])): tuple(
            int(action) for action in row["action_sequence"]
        )
        for row in behavior_episode_rows
    }
    grouped: dict[tuple[str, str, int], list[BranchState]] = {}
    for state in branch_states:
        grouped.setdefault((state.split, state.market_profile, state.scenario_seed), []).append(state)
    scenario_keys = sorted(grouped)[: int(max_scenarios)]
    rows: list[dict[str, Any]] = []
    for interval in config.checkpoint_interval_ablation:
        for split, profile, scenario_seed in scenario_keys:
            env_config = make_profile_config(
                profile, checkpoint_interval=int(interval), horizon=config.horizon
            )
            cache_path = output_directory / f"interval_{interval}_{profile}_{scenario_seed}.sqlite"
            service = ContinuationQueryService(env_config, cache_path)
            actions = episode_actions[(split, profile, scenario_seed)]
            started = time.perf_counter_ns()
            ladder = service.build_checkpoint_ladder(scenario_seed, actions, int(interval))
            build_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            memory_bytes = int(service.stats()["checkpoint_memory_bytes_estimate"])
            try:
                for original_branch in sorted(grouped[(split, profile, scenario_seed)], key=lambda x: x.decision_index):
                    prefix = original_branch.prefix
                    # Distance is relative to the interval under test.
                    latest_stage = max(stage for stage in ladder if stage <= len(prefix))
                    distance = len(prefix) - latest_stage
                    branch = BranchState(
                        split=original_branch.split,
                        market_profile=original_branch.market_profile,
                        scenario_seed=original_branch.scenario_seed,
                        decision_index=original_branch.decision_index,
                        prefix=prefix,
                        observation=original_branch.observation,
                        behavior_action=original_branch.behavior_action,
                        distance_to_checkpoint=distance,
                        distance_stratum=("0" if distance == 0 else "1-5" if distance <= 5 else "6-10" if distance <= 10 else "11+"),
                    )
                    start = time.perf_counter_ns()
                    full_env = service.replay_prefix(scenario_seed, prefix)
                    full_prefix_ms = (time.perf_counter_ns() - start) / 1_000_000.0
                    start = time.perf_counter_ns()
                    tail_env, replayed, stage, fallback, gate = service.restore_prefix_environment(
                        scenario_seed, prefix
                    )
                    tail_prefix_ms = (time.perf_counter_ns() - start) / 1_000_000.0
                    full_results = []
                    tail_results = []
                    start = time.perf_counter_ns()
                    for action in config.branch_candidate_actions:
                        full_results.append(
                            evaluate_candidate_rollout(
                                full_env,
                                branch,
                                action,
                                config.rollout_selector_horizon,
                                rollout_policy,
                                bootstrap_agent,
                                config,
                            )
                        )
                    full_candidate_ms = (time.perf_counter_ns() - start) / 1_000_000.0
                    start = time.perf_counter_ns()
                    for action in config.branch_candidate_actions:
                        tail_results.append(
                            evaluate_candidate_rollout(
                                tail_env,
                                branch,
                                action,
                                config.rollout_selector_horizon,
                                rollout_policy,
                                bootstrap_agent,
                                config,
                            )
                        )
                    tail_candidate_ms = (time.perf_counter_ns() - start) / 1_000_000.0
                    comparisons = [
                        compare_candidate_rollouts(tail, full)
                        for tail, full in zip(tail_results, full_results)
                    ]
                    full_total = full_prefix_ms + full_candidate_ms
                    tail_total = tail_prefix_ms + tail_candidate_ms
                    delta_per_branch = full_total - tail_total
                    amortization = build_ms / delta_per_branch if delta_per_branch > 0 else math.inf
                    rows.append(
                        {
                            "checkpoint_interval": int(interval),
                            "split": split,
                            "market_profile": profile,
                            "scenario_seed": int(scenario_seed),
                            "decision_index": int(branch.decision_index),
                            "prefix_length": len(prefix),
                            "distance_to_checkpoint": int(distance),
                            "rollout_horizon": int(config.rollout_selector_horizon),
                            "checkpoint_count": len(ladder),
                            "checkpoint_build_ms": float(build_ms),
                            "checkpoint_memory_bytes_estimate": memory_bytes,
                            "full_branch_total_ms": float(full_total),
                            "tail_branch_total_ms": float(tail_total),
                            "speedup": float(full_total / tail_total) if tail_total > 0 else math.inf,
                            "replayed_steps": int(replayed),
                            "checkpoint_stage": int(stage),
                            "fallback": bool(fallback),
                            "gate_passed": bool(gate),
                            "all_candidate_equivalent": all(c["rollout_equivalence_pass"] for c in comparisons),
                            "maximum_target_epsilon": max(float(c["epsilon_target"]) for c in comparisons),
                            "amortization_branches": float(amortization),
                            "amortization_candidate_queries": float(amortization * config.action_count),
                        }
                    )
            finally:
                service.close()
                for suffix in ("", "-wal", "-shm"):
                    candidate = Path(str(cache_path) + suffix)
                    if candidate.exists():
                        candidate.unlink()
    return rows


def checkpoint_fault_experiment(
    config: AIRLConfig,
    branch_states: Sequence[BranchState],
    behavior_episode_rows: Sequence[Mapping[str, Any]],
    *,
    rollout_policy: Any,
    bootstrap_agent: Any,
    output_directory: Path,
    max_scenarios: int = 10,
) -> list[dict[str, Any]]:
    """Show that an ungated corrupted checkpoint can pollute AI targets.

    The latest checkpoint at decision 20 is modified while retaining its old
    digest.  The gated path must reject it and reproduce full replay.  The
    controlled ungated path accepts it so the experiment can measure downstream
    target and action-selection damage.
    """

    output_directory.mkdir(parents=True, exist_ok=True)
    episode_actions = {
        (str(row["split"]), str(row["market_profile"]), int(row["scenario_seed"])): tuple(
            int(action) for action in row["action_sequence"]
        )
        for row in behavior_episode_rows
    }
    candidates = [state for state in branch_states if state.decision_index == 20]
    candidates = sorted(candidates, key=lambda state: (state.market_profile, state.scenario_seed))[:max_scenarios]
    rows: list[dict[str, Any]] = []
    for branch in candidates:
        key = (branch.split, branch.market_profile, branch.scenario_seed)
        env_config = make_profile_config(
            branch.market_profile,
            checkpoint_interval=config.checkpoint_interval,
            horizon=config.horizon,
        )
        cache_path = output_directory / f"fault_{branch.market_profile}_{branch.scenario_seed}.sqlite"
        service = ContinuationQueryService(env_config, cache_path)
        service.build_checkpoint_ladder(
            branch.scenario_seed, episode_actions[key], config.checkpoint_interval
        )
        try:
            full_env = service.replay_prefix(branch.scenario_seed, branch.prefix)
            full_results = [
                evaluate_candidate_rollout(
                    full_env,
                    branch,
                    action,
                    config.rollout_selector_horizon,
                    rollout_policy,
                    bootstrap_agent,
                    config,
                )
                for action in config.branch_candidate_actions
            ]
            fault = corrupt_latest_checkpoint(service, 20)
            gated_env, gated_replayed, gated_stage, gated_fallback, gated_gate = service.restore_prefix_environment(
                branch.scenario_seed, branch.prefix, verify_equivalence_gate=True
            )
            gated_results = [
                evaluate_candidate_rollout(
                    gated_env,
                    branch,
                    action,
                    config.rollout_selector_horizon,
                    rollout_policy,
                    bootstrap_agent,
                    config,
                )
                for action in config.branch_candidate_actions
            ]
            ungated_env, ungated_replayed, ungated_stage, ungated_fallback, ungated_gate = service.restore_prefix_environment(
                branch.scenario_seed, branch.prefix, verify_equivalence_gate=False
            )
            ungated_results = [
                evaluate_candidate_rollout(
                    ungated_env,
                    branch,
                    action,
                    config.rollout_selector_horizon,
                    rollout_policy,
                    bootstrap_agent,
                    config,
                )
                for action in config.branch_candidate_actions
            ]
            full_targets = np.asarray([result.target_value for result in full_results], dtype=float)
            gated_targets = np.asarray([result.target_value for result in gated_results], dtype=float)
            ungated_targets = np.asarray([result.target_value for result in ungated_results], dtype=float)
            valid_mask = valid_action_mask(
                branch.observation, action_count=config.action_count
            )
            full_action = int(np.argmax(np.where(valid_mask, full_targets, -np.inf)))
            gated_action = int(np.argmax(np.where(valid_mask, gated_targets, -np.inf)))
            ungated_action = int(
                np.argmax(np.where(valid_mask, ungated_targets, -np.inf))
            )
            full_best_set = set(
                int(index)
                for index in np.flatnonzero(
                    valid_mask
                    & np.isclose(
                        full_targets,
                        float(np.max(full_targets[valid_mask])),
                        rtol=0.0,
                        atol=config.exact_optimality_tolerance,
                    )
                )
            )
            gated_best_set = set(
                int(index)
                for index in np.flatnonzero(
                    valid_mask
                    & np.isclose(
                        gated_targets,
                        float(np.max(gated_targets[valid_mask])),
                        rtol=0.0,
                        atol=config.exact_optimality_tolerance,
                    )
                )
            )
            ungated_best_set = set(
                int(index)
                for index in np.flatnonzero(
                    valid_mask
                    & np.isclose(
                        ungated_targets,
                        float(np.max(ungated_targets[valid_mask])),
                        rtol=0.0,
                        atol=config.exact_optimality_tolerance,
                    )
                )
            )
            gated_comparisons = [
                compare_candidate_rollouts(gated, full)
                for gated, full in zip(gated_results, full_results)
            ]
            ungated_comparisons = [
                compare_candidate_rollouts(ungated, full)
                for ungated, full in zip(ungated_results, full_results)
            ]
            rows.append(
                {
                    "market_profile": branch.market_profile,
                    "scenario_seed": int(branch.scenario_seed),
                    "decision_index": int(branch.decision_index),
                    "fault": fault["fault"],
                    "removed_pending_event": fault["removed_pending_event"],
                    "reference_selected_action": full_action,
                    "gated_selected_action": gated_action,
                    "ungated_selected_action": ungated_action,
                    "reference_optimal_action_set": sorted(full_best_set),
                    "gated_optimal_action_set": sorted(gated_best_set),
                    "ungated_optimal_action_set": sorted(ungated_best_set),
                    "gated_optimal_action_set_preserved": gated_best_set
                    == full_best_set,
                    "ungated_optimal_action_set_changed": ungated_best_set
                    != full_best_set,
                    "gated_action_preserved": gated_action == full_action,
                    "ungated_action_changed": ungated_action != full_action,
                    "gated_maximum_target_epsilon": float(np.max(np.abs(gated_targets - full_targets))),
                    "ungated_maximum_target_epsilon": float(np.max(np.abs(ungated_targets - full_targets))),
                    "gated_all_candidate_equivalent": all(c["rollout_equivalence_pass"] for c in gated_comparisons),
                    "ungated_all_candidate_equivalent": all(c["rollout_equivalence_pass"] for c in ungated_comparisons),
                    "gated_replayed_steps": int(gated_replayed),
                    "gated_checkpoint_stage": int(gated_stage),
                    "gated_fallback": bool(gated_fallback),
                    "gated_digest_pass": bool(gated_gate),
                    "ungated_replayed_steps": int(ungated_replayed),
                    "ungated_checkpoint_stage": int(ungated_stage),
                    "ungated_fallback": bool(ungated_fallback),
                    "ungated_digest_pass": bool(ungated_gate),
                    "full_target_vector": full_targets.tolist(),
                    "gated_target_vector": gated_targets.tolist(),
                    "ungated_target_vector": ungated_targets.tolist(),
                }
            )
        finally:
            service.close()
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(str(cache_path) + suffix)
                if candidate.exists():
                    candidate.unlink()
    return rows
