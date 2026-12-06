"""Dense counterfactual branch generation and continuation equivalence gates."""

from __future__ import annotations

import copy
import hashlib
import heapq
import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from abides_fkmm import (
    PersistentTransitionCache,
    canonical_hash,
    contract_sha256,
    is_action_valid,
    stable_config_hash,
    valid_action_mask,
)
from model.config import BenchmarkConfig, make_environment
from model.continuation_service import (
    ContinuationQueryService,
    TransitionResult,
    _event_hash,
    _extract_result,
    capture_global_counters,
    compare_transition_results,
    restore_global_counters,
)
from .config import AIRLConfig, make_profile_config
from .networks import transform_observation


@dataclass(frozen=True)
class BranchState:
    split: str
    market_profile: str
    scenario_seed: int
    decision_index: int
    prefix: tuple[int, ...]
    observation: tuple[float, ...]
    behavior_action: int
    distance_to_checkpoint: int
    distance_stratum: str


@dataclass(frozen=True)
class CandidateRollout:
    scenario_seed: int
    decision_index: int
    prefix: tuple[int, ...]
    candidate_action: int
    rollout_horizon_requested: int
    rollout_steps: int
    observation: tuple[float, ...]
    next_observation: tuple[float, ...]
    action_sequence: tuple[int, ...]
    rewards: tuple[float, ...]
    discounted_return_raw: float
    target_value: float
    done: bool
    first_transition: TransitionResult
    event_hashes: tuple[str, ...]
    terminal_pnl: float | None
    terminal_liquidation_cost: float
    inventory_after: float
    cash_after: float

    def semantic_row(self, *, branch: BranchState) -> dict[str, Any]:
        first = self.first_transition
        return {
            "split": branch.split,
            "market_profile": branch.market_profile,
            "scenario_seed": self.scenario_seed,
            "decision_index": self.decision_index,
            "prefix_hash": canonical_hash(list(self.prefix)),
            "prefix_length": len(self.prefix),
            "checkpoint_distance": branch.distance_to_checkpoint,
            "checkpoint_distance_stratum": branch.distance_stratum,
            "behavior_action": branch.behavior_action,
            "candidate_action": self.candidate_action,
            "action_valid": bool(
                is_action_valid(
                    self.observation,
                    self.candidate_action,
                )
            ),
            "rollout_horizon": self.rollout_horizon_requested,
            "rollout_steps": self.rollout_steps,
            "observation": list(self.observation),
            "observation_transformed": transform_observation(self.observation).astype(float).tolist(),
            "first_reward": float(self.rewards[0]),
            "discounted_return_raw": float(self.discounted_return_raw),
            "next_observation": list(self.next_observation),
            "next_observation_transformed": transform_observation(self.next_observation).astype(float).tolist(),
            "done": bool(self.done),
            "inventory": float(first.inventory),
            "cash": float(first.cash),
            "submitted_orders": list(first.submitted_orders),
            "fills": list(first.fills),
            "event_hash": first.event_hash,
            "rollout_event_hash": canonical_hash(list(self.event_hashes)),
            "target_value": float(self.target_value),
            "effective_action": int(first.effective_action),
            "action_sequence": list(self.action_sequence),
            "terminal_pnl": self.terminal_pnl,
            "terminal_liquidation_cost": float(self.terminal_liquidation_cost),
            "inventory_after_rollout": float(self.inventory_after),
            "cash_after_rollout": float(self.cash_after),
        }


def _distance_stratum(distance: int) -> str:
    if distance == 0:
        return "0"
    if 1 <= distance <= 5:
        return "1-5"
    if 6 <= distance <= 10:
        return "6-10"
    return "11+"


def collect_branch_states(
    config: AIRLConfig,
    scenario_seeds: Sequence[int],
    behavior_policy: Any,
    *,
    split: str,
    profile_name: str,
) -> tuple[list[BranchState], list[dict[str, Any]]]:
    environment_config = make_profile_config(
        profile_name,
        checkpoint_interval=config.checkpoint_interval,
        horizon=config.horizon,
    )
    branch_indices = set(int(value) for value in config.branch_decision_indices)
    states: list[BranchState] = []
    episode_rows: list[dict[str, Any]] = []
    for scenario_seed in scenario_seeds:
        environment = make_environment(environment_config)
        observation = environment.reset(seed=int(scenario_seed))
        actions: list[int] = []
        rewards: list[float] = []
        inventories: list[float] = []
        last_info: Mapping[str, Any] = {}
        for decision_index in range(config.horizon):
            action = int(behavior_policy.act(observation))
            if decision_index in branch_indices:
                distance = decision_index % config.checkpoint_interval
                states.append(
                    BranchState(
                        split=str(split),
                        market_profile=str(profile_name),
                        scenario_seed=int(scenario_seed),
                        decision_index=int(decision_index),
                        prefix=tuple(actions),
                        observation=tuple(np.asarray(observation, dtype=float).reshape(-1).tolist()),
                        behavior_action=action,
                        distance_to_checkpoint=int(distance),
                        distance_stratum=_distance_stratum(int(distance)),
                    )
                )
            next_observation, reward, done, info = environment.step(action)
            if decision_index == config.horizon - 1 and not done:
                terminal_reward, terminal_info = environment.finalize_episode()
                reward = float(reward) + float(terminal_reward)
                info = terminal_info
                done = True
            actions.append(action)
            rewards.append(float(reward))
            inventories.append(float(info.get("exchange_inventory", 0.0)))
            observation = next_observation
            last_info = info
            if done:
                break
        episode_rows.append(
            {
                "split": str(split),
                "market_profile": str(profile_name),
                "scenario_seed": int(scenario_seed),
                "action_sequence": actions,
                "action_sequence_hash": canonical_hash(actions),
                "raw_episode_reward": float(sum(rewards)),
                "terminal_pnl": float(last_info.get("terminal_pnl") or sum(rewards)),
                "terminal_liquidation_cost": float(last_info.get("terminal_liquidation_cost", 0.0)),
                "mean_abs_inventory": float(np.mean(np.abs(inventories))) if inventories else 0.0,
            }
        )
    expected = len(scenario_seeds) * len(config.branch_decision_indices)
    if len(states) != expected:
        raise RuntimeError(f"collected {len(states)} branch states; expected {expected}")
    observed_strata = {
        stratum: sum(state.distance_stratum == stratum for state in states)
        for stratum in ("0", "1-5", "6-10", "11+")
    }
    target_per_stratum = len(scenario_seeds)
    if any(observed_strata[stratum] != target_per_stratum for stratum in observed_strata):
        raise RuntimeError(f"branch-state strata are not balanced: {observed_strata}")
    return states, episode_rows


def _clone_at_branch(prefix_environment: Any) -> Any:
    counters = getattr(prefix_environment, "_benchmark_global_counters", capture_global_counters())
    restore_global_counters(counters)
    return copy.deepcopy(prefix_environment)


def evaluate_candidate_rollout(
    prefix_environment: Any,
    branch: BranchState,
    candidate_action: int,
    rollout_horizon: int,
    rollout_policy: Any,
    bootstrap_agent: Any,
    config: AIRLConfig,
    *,
    clone_prefix: bool = True,
) -> CandidateRollout:
    if clone_prefix:
        environment = _clone_at_branch(prefix_environment)
    else:
        counters = getattr(
            prefix_environment,
            "_benchmark_global_counters",
            capture_global_counters(),
        )
        restore_global_counters(counters)
        environment = prefix_environment
    observation = np.asarray(branch.observation, dtype=np.float32).reshape(-1, 1)
    rewards: list[float] = []
    actions: list[int] = []
    event_hashes: list[str] = []
    first_transition: TransitionResult | None = None
    last_info: Mapping[str, Any] = {}
    done = False
    requested_horizon = int(rollout_horizon)
    max_steps = min(requested_horizon, config.horizon - branch.decision_index)
    for rollout_step in range(max_steps):
        action = int(candidate_action) if rollout_step == 0 else int(rollout_policy.act(observation))
        output = environment.step(action)
        next_observation, reward, step_done, info = output
        global_decision = branch.decision_index + rollout_step
        if global_decision == config.horizon - 1 and not step_done:
            terminal_reward, terminal_info = environment.finalize_episode()
            reward = float(reward) + float(terminal_reward)
            info = terminal_info
            step_done = True
            output = (next_observation, reward, step_done, info)
        result = _extract_result(
            environment,
            branch.scenario_seed,
            tuple(branch.prefix) + tuple(actions),
            action,
            output,
        )
        if first_transition is None:
            first_transition = result
        rewards.append(float(reward))
        actions.append(action)
        event_hashes.append(result.event_hash)
        observation = next_observation
        last_info = info
        done = bool(step_done)
        if done:
            break
    if first_transition is None:
        raise RuntimeError("candidate rollout executed zero steps")
    discounted = sum((config.discount**index) * reward for index, reward in enumerate(rewards))
    target_scaled = discounted * config.reward_scale
    if not done:
        online_values = bootstrap_agent.q_values(observation, target=False)
        mask = valid_action_mask(observation, action_count=config.action_count)
        best_action = int(np.argmax(np.where(mask, online_values, -np.inf)))
        target_values = bootstrap_agent.q_values(observation, target=True)
        target_scaled += (
            config.discount ** len(rewards)
        ) * float(target_values[best_action])
    return CandidateRollout(
        scenario_seed=branch.scenario_seed,
        decision_index=branch.decision_index,
        prefix=branch.prefix,
        candidate_action=int(candidate_action),
        rollout_horizon_requested=requested_horizon,
        rollout_steps=len(rewards),
        observation=branch.observation,
        next_observation=tuple(np.asarray(observation, dtype=float).reshape(-1).tolist()),
        action_sequence=tuple(actions),
        rewards=tuple(rewards),
        discounted_return_raw=float(discounted),
        target_value=float(target_scaled),
        done=bool(done),
        first_transition=first_transition,
        event_hashes=tuple(event_hashes),
        terminal_pnl=(
            None if last_info.get("terminal_pnl") is None else float(last_info["terminal_pnl"])
        ),
        terminal_liquidation_cost=float(last_info.get("terminal_liquidation_cost", 0.0)),
        inventory_after=float(last_info.get("exchange_inventory", first_transition.inventory)),
        cash_after=float(last_info.get("cash", first_transition.cash)),
    )


def compare_candidate_rollouts(
    accelerated: CandidateRollout,
    reference: CandidateRollout,
    *,
    tolerance: float = 1.0e-9,
) -> dict[str, Any]:
    transition_gate = compare_transition_results(
        accelerated.first_transition, reference.first_transition, tolerance=tolerance
    )
    numeric = [
        abs(accelerated.discounted_return_raw - reference.discounted_return_raw),
        abs(accelerated.target_value - reference.target_value),
        abs(accelerated.inventory_after - reference.inventory_after),
        abs(accelerated.cash_after - reference.cash_after),
    ]
    numeric.extend(
        abs(a - b)
        for a, b in zip(accelerated.next_observation, reference.next_observation)
    )
    epsilon = max(numeric, default=0.0)
    exact = {
        "action_sequence": accelerated.action_sequence == reference.action_sequence,
        "rewards": accelerated.rewards == reference.rewards,
        "event_hashes": accelerated.event_hashes == reference.event_hashes,
        "done": accelerated.done == reference.done,
        "rollout_steps": accelerated.rollout_steps == reference.rollout_steps,
    }
    passed = bool(
        transition_gate["equivalence_pass"]
        and epsilon <= tolerance
        and all(exact.values())
    )
    return {
        **transition_gate,
        "epsilon_rollout": float(epsilon),
        "epsilon_target": float(abs(accelerated.target_value - reference.target_value)),
        "rollout_equivalence_pass": passed,
        **{f"exact_rollout_{key}": value for key, value in exact.items()},
    }


def _annotate_selected_actions(rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    keys = ("split", "market_profile", "scenario_seed", "decision_index", "rollout_horizon")
    for row in rows:
        grouped.setdefault(tuple(row[key] for key in keys), []).append(row)
    for group_rows in grouped.values():
        ordered = sorted(group_rows, key=lambda row: int(row["candidate_action"]))
        valid_rows = [row for row in ordered if bool(row.get("action_valid", True))]
        if not valid_rows:
            raise RuntimeError("counterfactual state has no valid candidate actions")
        values = np.asarray(
            [float(row["target_value"]) for row in valid_rows], dtype=float
        )
        valid_actions = np.asarray(
            [int(row["candidate_action"]) for row in valid_rows], dtype=int
        )
        selected = int(valid_actions[int(np.argmax(values))])
        top = np.sort(values)[::-1]
        margin = float(top[0] - top[1]) if len(top) > 1 else math.inf
        maximum = float(np.max(values))
        best_set = sorted(
            int(action)
            for action, value in zip(valid_actions, values)
            if math.isclose(float(value), maximum, rel_tol=0.0, abs_tol=1.0e-12)
        )
        for row in ordered:
            row["selected_best_action"] = selected
            row["top_two_target_margin"] = margin
            row["optimal_action_set"] = best_set
            row["optimal_action_set_size"] = len(best_set)


def semantic_jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    order_keys = (
        "split",
        "market_profile",
        "scenario_seed",
        "decision_index",
        "rollout_horizon",
        "candidate_action",
    )
    sorted_rows = sorted(rows, key=lambda row: tuple(row[key] for key in order_keys))
    return "".join(
        json.dumps(dict(row), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        for row in sorted_rows
    ).encode("utf-8")


def dataset_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(semantic_jsonl_bytes(rows)).hexdigest()


def generate_counterfactual_dataset(
    config: AIRLConfig,
    branch_states: Sequence[BranchState],
    behavior_episode_rows: Sequence[Mapping[str, Any]],
    rollout_policy: Any,
    bootstrap_agent: Any,
    *,
    output_directory: Path,
    reuse_checkpoint_ladders: bool = True,
    measure_checkpoint_memory: bool = True,
    max_workers: int = 1,
    audit_target_cache: bool = True,
) -> dict[str, Any]:
    """Build byte-identical full-replay and checkpoint-tail training datasets."""

    output_directory.mkdir(parents=True, exist_ok=True)
    scenario_keys = sorted(
        {
            (state.split, state.market_profile, int(state.scenario_seed))
            for state in branch_states
        }
    )
    workers = min(max(1, int(max_workers)), max(1, len(scenario_keys)))
    if workers > 1:
        tasks = []
        worker_root = output_directory / "parallel_workers"
        for split, profile, scenario_seed in scenario_keys:
            tasks.append(
                (
                    config,
                    tuple(
                        state
                        for state in branch_states
                        if state.split == split
                        and state.market_profile == profile
                        and int(state.scenario_seed) == scenario_seed
                    ),
                    tuple(
                        dict(row)
                        for row in behavior_episode_rows
                        if str(row["split"]) == split
                        and str(row["market_profile"]) == profile
                        and int(row["scenario_seed"]) == scenario_seed
                    ),
                    rollout_policy,
                    bootstrap_agent,
                    worker_root / f"{split}_{profile}_{scenario_seed}",
                    reuse_checkpoint_ladders,
                    measure_checkpoint_memory,
                    False,
                )
            )
        with ProcessPoolExecutor(max_workers=workers) as executor:
            parts = list(executor.map(_counterfactual_scenario_worker, tasks))
        combined = _combine_counterfactual_parts(
            config,
            parts,
            bootstrap_agent=bootstrap_agent,
            output_directory=output_directory,
            parallel_worker_count=workers,
            audit_target_cache=audit_target_cache,
        )
        if worker_root.exists():
            shutil.rmtree(worker_root)
        return combined
    episode_actions = {
        (str(row["split"]), str(row["market_profile"]), int(row["scenario_seed"])): tuple(
            int(action) for action in row["action_sequence"]
        )
        for row in behavior_episode_rows
    }
    states_by_scenario: dict[tuple[str, str, int], list[BranchState]] = {}
    for state in branch_states:
        states_by_scenario.setdefault(
            (state.split, state.market_profile, state.scenario_seed), []
        ).append(state)

    full_rows: list[dict[str, Any]] = []
    tail_rows: list[dict[str, Any]] = []
    execution_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    max_transition_epsilon = 0.0
    max_rollout_epsilon = 0.0
    max_target_epsilon = 0.0
    all_equivalent = True
    cache_namespace_payload = {
        "experiment": config.experiment_name,
        "discount": config.discount,
        "reward_scale": config.reward_scale,
        "rollout_horizons": list(config.rollout_horizons),
        "bootstrap_model": bootstrap_agent.metadata()["online_sha256"],
        "action_contract_sha256": contract_sha256(),
    }
    cache_path = output_directory / "counterfactual_target_cache.sqlite"
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(cache_path) + suffix)
        if candidate.exists():
            candidate.unlink()
    target_cache = (
        PersistentTransitionCache(
            cache_path, stable_config_hash(cache_namespace_payload)
        )
        if audit_target_cache
        else None
    )
    memory_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    cache_rows: list[dict[str, Any]] = []

    try:
        for scenario_key in sorted(states_by_scenario):
            split, profile, scenario_seed = scenario_key
            environment_config = make_profile_config(
                profile,
                checkpoint_interval=config.checkpoint_interval,
                horizon=config.horizon,
            )
            cache_file = output_directory / f"service_{split}_{profile}_{scenario_seed}.sqlite"
            service = ContinuationQueryService(
                environment_config,
                cache_file,
                reuse_checkpoint_ladders=reuse_checkpoint_ladders,
                measure_checkpoint_memory=measure_checkpoint_memory,
            )
            action_sequence = episode_actions[scenario_key]
            build_start = time.perf_counter_ns()
            ladder = service.build_checkpoint_ladder(
                scenario_seed, action_sequence, config.checkpoint_interval
            )
            checkpoint_build_ms = (time.perf_counter_ns() - build_start) / 1_000_000.0
            checkpoint_rows.append(
                {
                    "split": split,
                    "market_profile": profile,
                    "scenario_seed": scenario_seed,
                    "checkpoint_interval": config.checkpoint_interval,
                    "checkpoint_count": len(ladder),
                    "checkpoint_build_ms": checkpoint_build_ms,
                    "checkpoint_memory_bytes_estimate": int(service.stats()["checkpoint_memory_bytes_estimate"]),
                    "checkpoint_ladder_cache_hit": bool(
                        service.last_checkpoint_ladder_cache_hit
                    ),
                }
            )
            try:
                for branch in sorted(
                    states_by_scenario[scenario_key], key=lambda value: value.decision_index
                ):
                    prefix = branch.prefix
                    # Prefix state is independent of rollout horizon.  Replaying
                    # it three times for H={1,5,10} was exact but redundant.
                    full_start = time.perf_counter_ns()
                    full_prefix_environment = service.replay_prefix(
                        scenario_seed, prefix
                    )
                    full_prefix_ms = (
                        time.perf_counter_ns() - full_start
                    ) / 1_000_000.0
                    tail_start = time.perf_counter_ns()
                    (
                        tail_prefix_environment,
                        replayed_steps,
                        checkpoint_stage,
                        fallback_used,
                        gate_passed,
                    ) = service.restore_prefix_environment(
                        scenario_seed, prefix
                    )
                    tail_prefix_ms = (
                        time.perf_counter_ns() - tail_start
                    ) / 1_000_000.0
                    for rollout_horizon in config.rollout_horizons:
                        full_candidates: list[CandidateRollout] = []
                        tail_candidates: list[CandidateRollout] = []
                        comparisons: list[dict[str, Any]] = []
                        full_candidate_total_ms = 0.0
                        tail_candidate_total_ms = 0.0
                        for action in config.branch_candidate_actions:
                            started = time.perf_counter_ns()
                            full_result = evaluate_candidate_rollout(
                                full_prefix_environment,
                                branch,
                                action,
                                rollout_horizon,
                                rollout_policy,
                                bootstrap_agent,
                                config,
                            )
                            full_ms = (time.perf_counter_ns() - started) / 1_000_000.0
                            started = time.perf_counter_ns()
                            tail_result = evaluate_candidate_rollout(
                                tail_prefix_environment,
                                branch,
                                action,
                                rollout_horizon,
                                rollout_policy,
                                bootstrap_agent,
                                config,
                            )
                            tail_ms = (time.perf_counter_ns() - started) / 1_000_000.0
                            full_candidate_total_ms += full_ms
                            tail_candidate_total_ms += tail_ms
                            comparison = compare_candidate_rollouts(tail_result, full_result)
                            comparisons.append(comparison)
                            max_transition_epsilon = max(
                                max_transition_epsilon,
                                float(comparison["epsilon_transition"]),
                            )
                            max_rollout_epsilon = max(
                                max_rollout_epsilon,
                                float(comparison["epsilon_rollout"]),
                            )
                            max_target_epsilon = max(
                                max_target_epsilon,
                                float(comparison["epsilon_target"]),
                            )
                            all_equivalent = all_equivalent and bool(
                                comparison["rollout_equivalence_pass"]
                            )
                            full_candidates.append(full_result)
                            tail_candidates.append(tail_result)
                            execution_rows.extend(
                                [
                                    {
                                        "split": split,
                                        "market_profile": profile,
                                        "scenario_seed": scenario_seed,
                                        "decision_index": branch.decision_index,
                                        "prefix_length": len(prefix),
                                        "checkpoint_distance": branch.distance_to_checkpoint,
                                        "checkpoint_distance_stratum": branch.distance_stratum,
                                        "rollout_horizon": rollout_horizon,
                                        "candidate_action": action,
                                        "mode": "full_replay",
                                        "prefix_latency_ms": full_prefix_ms,
                                        "candidate_latency_ms": full_ms,
                                        "replayed_steps": len(prefix),
                                        "checkpoint_stage": 0,
                                        "fallback": False,
                                        "gate_passed": True,
                                        "equivalence_pass": True,
                                        "epsilon_transition": 0.0,
                                        "epsilon_rollout": 0.0,
                                        "epsilon_target": 0.0,
                                    },
                                    {
                                        "split": split,
                                        "market_profile": profile,
                                        "scenario_seed": scenario_seed,
                                        "decision_index": branch.decision_index,
                                        "prefix_length": len(prefix),
                                        "checkpoint_distance": branch.distance_to_checkpoint,
                                        "checkpoint_distance_stratum": branch.distance_stratum,
                                        "rollout_horizon": rollout_horizon,
                                        "candidate_action": action,
                                        "mode": "checkpoint_tail",
                                        "prefix_latency_ms": tail_prefix_ms,
                                        "candidate_latency_ms": tail_ms,
                                        "replayed_steps": replayed_steps,
                                        "checkpoint_stage": checkpoint_stage,
                                        "fallback": fallback_used,
                                        "gate_passed": gate_passed,
                                        "equivalence_pass": comparison["rollout_equivalence_pass"],
                                        "epsilon_transition": comparison["epsilon_transition"],
                                        "epsilon_rollout": comparison["epsilon_rollout"],
                                        "epsilon_target": comparison["epsilon_target"],
                                    },
                                ]
                            )
                        for result in full_candidates:
                            full_rows.append(result.semantic_row(branch=branch))
                        for result in tail_candidates:
                            tail_rows.append(result.semantic_row(branch=branch))

                        # A complete nine-action branch is the end-to-end unit.
                        execution_rows.extend(
                            [
                                {
                                    "split": split,
                                    "market_profile": profile,
                                    "scenario_seed": scenario_seed,
                                    "decision_index": branch.decision_index,
                                    "prefix_length": len(prefix),
                                    "checkpoint_distance": branch.distance_to_checkpoint,
                                    "checkpoint_distance_stratum": branch.distance_stratum,
                                    "rollout_horizon": rollout_horizon,
                                    "candidate_action": -1,
                                    "mode": "full_replay_branch_total",
                                    "prefix_latency_ms": full_prefix_ms,
                                    "candidate_latency_ms": full_candidate_total_ms,
                                    "branch_total_latency_ms": full_prefix_ms + full_candidate_total_ms,
                                    "replayed_steps": len(prefix),
                                    "checkpoint_stage": 0,
                                    "fallback": False,
                                    "gate_passed": True,
                                    "equivalence_pass": True,
                                    "epsilon_transition": 0.0,
                                    "epsilon_rollout": 0.0,
                                    "epsilon_target": 0.0,
                                },
                                {
                                    "split": split,
                                    "market_profile": profile,
                                    "scenario_seed": scenario_seed,
                                    "decision_index": branch.decision_index,
                                    "prefix_length": len(prefix),
                                    "checkpoint_distance": branch.distance_to_checkpoint,
                                    "checkpoint_distance_stratum": branch.distance_stratum,
                                    "rollout_horizon": rollout_horizon,
                                    "candidate_action": -1,
                                    "mode": "checkpoint_tail_branch_total",
                                    "prefix_latency_ms": tail_prefix_ms,
                                    "candidate_latency_ms": tail_candidate_total_ms,
                                    "branch_total_latency_ms": tail_prefix_ms + tail_candidate_total_ms,
                                    "replayed_steps": replayed_steps,
                                    "checkpoint_stage": checkpoint_stage,
                                    "fallback": fallback_used,
                                    "gate_passed": gate_passed,
                                    "equivalence_pass": all(
                                        row["rollout_equivalence_pass"]
                                        for row in comparisons
                                    ),
                                    "epsilon_transition": max(
                                        row["epsilon_transition"]
                                        for row in comparisons
                                    ),
                                    "epsilon_rollout": max(
                                        row["epsilon_rollout"]
                                        for row in comparisons
                                    ),
                                    "epsilon_target": max(
                                        row["epsilon_target"]
                                        for row in comparisons
                                    ),
                                },
                            ]
                        )
                        # Populate the memory table now. SQLite is written once
                        # in a transaction after generation, avoiding one
                        # autocommit per candidate target.
                        for row in tail_rows[-len(config.branch_candidate_actions) :]:
                            key = (
                                row["split"],
                                row["market_profile"],
                                row["scenario_seed"],
                                row["decision_index"],
                                row["rollout_horizon"],
                                row["candidate_action"],
                            )
                            memory_cache[key] = dict(row)
            finally:
                service.close()
                for suffix in ("", "-wal", "-shm"):
                    candidate = Path(str(cache_file) + suffix)
                    if candidate.exists():
                        candidate.unlink()
        _annotate_selected_actions(full_rows)
        _annotate_selected_actions(tail_rows)
        # Refresh memory values after state-level optimal sets are known so
        # both cache tiers store the exact semantic dataset row.
        memory_cache = {
            (
                row["split"],
                row["market_profile"],
                row["scenario_seed"],
                row["decision_index"],
                row["rollout_horizon"],
                row["candidate_action"],
            ): dict(row)
            for row in tail_rows
        }
        if target_cache is not None:
            target_cache.put_many(list(memory_cache.items()))
        key_names = (
            "split",
            "market_profile",
            "scenario_seed",
            "decision_index",
            "rollout_horizon",
            "candidate_action",
        )
        for key in sorted(memory_cache, key=str):
            start = time.perf_counter_ns()
            memory_value = memory_cache.get(key)
            memory_ms = (time.perf_counter_ns() - start) / 1_000_000.0
            start = time.perf_counter_ns()
            persistent_value = (
                target_cache.get(key) if target_cache is not None else None
            )
            persistent_ms = (
                (time.perf_counter_ns() - start) / 1_000_000.0
                if target_cache is not None
                else 0.0
            )
            common = dict(zip(key_names, key))
            cache_rows.extend(
                [
                    {
                        **common,
                        "mode": "memory_cache_lookup",
                        "latency_ms": memory_ms,
                        "hit": memory_value is not None,
                    },
                    *(
                        [
                            {
                                **common,
                                "mode": "sqlite_cache_lookup",
                                "latency_ms": persistent_ms,
                                "hit": persistent_value is not None,
                            }
                        ]
                        if target_cache is not None
                        else []
                    ),
                ]
            )
    finally:
        if target_cache is None:
            cache_stats = {
                "persistent_transition_cache_enabled": 0,
                "persistent_transition_cache_entries": 0,
            }
        else:
            cache_stats = target_cache.stats()
            target_cache.close()

    full_semantic_bytes = semantic_jsonl_bytes(full_rows)
    tail_semantic_bytes = semantic_jsonl_bytes(tail_rows)
    if full_semantic_bytes != tail_semantic_bytes:
        raise RuntimeError("full-replay and checkpoint-tail semantic datasets differ")
    full_hash = hashlib.sha256(full_semantic_bytes).hexdigest()
    tail_hash = hashlib.sha256(tail_semantic_bytes).hexdigest()
    action_group_keys = (
        "split",
        "market_profile",
        "scenario_seed",
        "decision_index",
        "rollout_horizon",
    )
    full_selected = {
        tuple(row[key] for key in action_group_keys): int(row["selected_best_action"])
        for row in full_rows
    }
    tail_selected = {
        tuple(row[key] for key in action_group_keys): int(row["selected_best_action"])
        for row in tail_rows
    }
    action_agreement = sum(
        full_selected[key] == tail_selected[key] for key in full_selected
    )
    full_best_sets = {
        tuple(row[key] for key in action_group_keys): tuple(row["optimal_action_set"])
        for row in full_rows
    }
    tail_best_sets = {
        tuple(row[key] for key in action_group_keys): tuple(row["optimal_action_set"])
        for row in tail_rows
    }
    best_set_equal = sum(
        full_best_sets[key] == tail_best_sets[key] for key in full_best_sets
    )
    summary = {
        "schema": "abides_fkmm_counterfactual_dataset_summary_v1",
        "semantic_row_count": len(full_rows),
        "branch_state_count": len(branch_states),
        "paired_rollout_count": len(full_rows),
        "full_dataset_sha256": full_hash,
        "checkpoint_dataset_sha256": tail_hash,
        "dataset_byte_identical": full_hash == tail_hash,
        "transition_equivalence_pass": bool(all_equivalent),
        "rollout_equivalence_pass": bool(
            all_equivalent and max_rollout_epsilon == 0.0
        ),
        "target_equivalence_pass": bool(
            all_equivalent and max_target_epsilon == 0.0
        ),
        "maximum_transition_epsilon": float(max_transition_epsilon),
        "maximum_rollout_epsilon": float(max_rollout_epsilon),
        "maximum_target_epsilon": float(max_target_epsilon),
        "action_selection_agreement_count": int(action_agreement),
        "action_selection_state_count": len(full_selected),
        "action_selection_agreement_rate": float(action_agreement / max(1, len(full_selected))),
        "optimal_action_set_equality_count": int(best_set_equal),
        "optimal_action_set_state_count": len(full_best_sets),
        "optimal_action_set_equality_rate": float(
            best_set_equal / max(1, len(full_best_sets))
        ),
        "action_contract_sha256": contract_sha256(),
        "cache_stats": cache_stats,
        "memory_cache_entries": len(memory_cache),
    }
    return {
        "full_rows": full_rows,
        "checkpoint_rows": tail_rows,
        "execution_rows": execution_rows,
        "cache_rows": cache_rows,
        "checkpoint_build_rows": checkpoint_rows,
        "summary": summary,
        "cache_path": str(cache_path),
        "full_semantic_bytes": full_semantic_bytes,
        "tail_semantic_bytes": tail_semantic_bytes,
    }


def _counterfactual_scenario_worker(
    payload: tuple[
        AIRLConfig,
        Sequence[BranchState],
        Sequence[Mapping[str, Any]],
        Any,
        Any,
        Path,
        bool,
        bool,
        bool,
    ],
) -> dict[str, Any]:
    (
        config,
        states,
        episodes,
        rollout_policy,
        bootstrap_agent,
        directory,
        reuse_checkpoint_ladders,
        measure_checkpoint_memory,
        audit_target_cache,
    ) = payload
    result = generate_counterfactual_dataset(
        config,
        states,
        episodes,
        rollout_policy,
        bootstrap_agent,
        output_directory=directory,
        reuse_checkpoint_ladders=reuse_checkpoint_ladders,
        measure_checkpoint_memory=measure_checkpoint_memory,
        max_workers=1,
        audit_target_cache=audit_target_cache,
    )
    # These are reconstructed once after deterministic global sorting.
    result.pop("full_semantic_bytes", None)
    result.pop("tail_semantic_bytes", None)
    return result


def _combine_counterfactual_parts(
    config: AIRLConfig,
    parts: Sequence[Mapping[str, Any]],
    *,
    bootstrap_agent: Any,
    output_directory: Path,
    parallel_worker_count: int,
    audit_target_cache: bool,
) -> dict[str, Any]:
    full_rows = [dict(row) for part in parts for row in part["full_rows"]]
    tail_rows = [
        dict(row) for part in parts for row in part["checkpoint_rows"]
    ]
    execution_rows = [
        dict(row) for part in parts for row in part["execution_rows"]
    ]
    cache_rows = [dict(row) for part in parts for row in part["cache_rows"]]
    checkpoint_rows = [
        dict(row) for part in parts for row in part["checkpoint_build_rows"]
    ]
    full_semantic_bytes = semantic_jsonl_bytes(full_rows)
    tail_semantic_bytes = semantic_jsonl_bytes(tail_rows)
    if full_semantic_bytes != tail_semantic_bytes:
        raise RuntimeError("parallel full/tail semantic datasets differ")
    full_hash = hashlib.sha256(full_semantic_bytes).hexdigest()
    tail_hash = hashlib.sha256(tail_semantic_bytes).hexdigest()
    action_group_keys = (
        "split",
        "market_profile",
        "scenario_seed",
        "decision_index",
        "rollout_horizon",
    )
    full_selected = {
        tuple(row[key] for key in action_group_keys): int(
            row["selected_best_action"]
        )
        for row in full_rows
    }
    tail_selected = {
        tuple(row[key] for key in action_group_keys): int(
            row["selected_best_action"]
        )
        for row in tail_rows
    }
    full_best_sets = {
        tuple(row[key] for key in action_group_keys): tuple(
            row["optimal_action_set"]
        )
        for row in full_rows
    }
    tail_best_sets = {
        tuple(row[key] for key in action_group_keys): tuple(
            row["optimal_action_set"]
        )
        for row in tail_rows
    }
    cache_path = output_directory / "counterfactual_target_cache.sqlite"
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(cache_path) + suffix)
        if candidate.exists():
            candidate.unlink()
    namespace = stable_config_hash(
        {
            "experiment": config.experiment_name,
            "discount": config.discount,
            "reward_scale": config.reward_scale,
            "rollout_horizons": list(config.rollout_horizons),
            "bootstrap_model": bootstrap_agent.metadata()["online_sha256"],
            "action_contract_sha256": contract_sha256(),
            "parallel_combined": True,
        }
    )
    target_cache = (
        PersistentTransitionCache(cache_path, namespace)
        if audit_target_cache
        else None
    )
    key_names = (
        "split",
        "market_profile",
        "scenario_seed",
        "decision_index",
        "rollout_horizon",
        "candidate_action",
    )
    if target_cache is not None:
        entries = [
            (tuple(row[key] for key in key_names), dict(row))
            for row in tail_rows
        ]
        target_cache.put_many(entries)
        for key, _value in entries:
            started = time.perf_counter_ns()
            restored = target_cache.get(key)
            latency_ms = (
                time.perf_counter_ns() - started
            ) / 1_000_000.0
            cache_rows.append(
                {
                    **dict(zip(key_names, key)),
                    "mode": "sqlite_cache_lookup",
                    "latency_ms": latency_ms,
                    "hit": restored is not None,
                }
            )
        cache_stats = target_cache.stats()
        target_cache.close()
    else:
        cache_stats = {
            "persistent_transition_cache_enabled": 0,
            "persistent_transition_cache_entries": 0,
        }
    maximum_transition_epsilon = max(
        float(part["summary"]["maximum_transition_epsilon"])
        for part in parts
    )
    maximum_rollout_epsilon = max(
        float(part["summary"]["maximum_rollout_epsilon"])
        for part in parts
    )
    maximum_target_epsilon = max(
        float(part["summary"]["maximum_target_epsilon"])
        for part in parts
    )
    action_agreement = sum(
        full_selected[key] == tail_selected[key] for key in full_selected
    )
    best_set_equal = sum(
        full_best_sets[key] == tail_best_sets[key] for key in full_best_sets
    )
    all_equivalent = all(
        bool(part["summary"]["transition_equivalence_pass"])
        and bool(part["summary"]["rollout_equivalence_pass"])
        and bool(part["summary"]["target_equivalence_pass"])
        for part in parts
    )
    summary = {
        "schema": "abides_fkmm_counterfactual_dataset_summary_v2_parallel",
        "semantic_row_count": len(full_rows),
        "branch_state_count": len(
            {
                (
                    row["split"],
                    row["market_profile"],
                    row["scenario_seed"],
                    row["decision_index"],
                )
                for row in full_rows
            }
        ),
        "paired_rollout_count": len(full_rows),
        "full_dataset_sha256": full_hash,
        "checkpoint_dataset_sha256": tail_hash,
        "dataset_byte_identical": True,
        "transition_equivalence_pass": all_equivalent,
        "rollout_equivalence_pass": all_equivalent
        and maximum_rollout_epsilon == 0.0,
        "target_equivalence_pass": all_equivalent
        and maximum_target_epsilon == 0.0,
        "maximum_transition_epsilon": maximum_transition_epsilon,
        "maximum_rollout_epsilon": maximum_rollout_epsilon,
        "maximum_target_epsilon": maximum_target_epsilon,
        "action_selection_agreement_count": int(action_agreement),
        "action_selection_state_count": len(full_selected),
        "action_selection_agreement_rate": float(
            action_agreement / max(1, len(full_selected))
        ),
        "optimal_action_set_equality_count": int(best_set_equal),
        "optimal_action_set_state_count": len(full_best_sets),
        "optimal_action_set_equality_rate": float(
            best_set_equal / max(1, len(full_best_sets))
        ),
        "action_contract_sha256": contract_sha256(),
        "cache_stats": cache_stats,
        "memory_cache_entries": len(tail_rows),
        "parallel_worker_count": int(parallel_worker_count),
        "scenario_partition_count": len(parts),
    }
    return {
        "full_rows": full_rows,
        "checkpoint_rows": tail_rows,
        "execution_rows": execution_rows,
        "cache_rows": cache_rows,
        "checkpoint_build_rows": checkpoint_rows,
        "summary": summary,
        "cache_path": str(cache_path),
        "full_semantic_bytes": full_semantic_bytes,
        "tail_semantic_bytes": tail_semantic_bytes,
    }


def corrupt_latest_checkpoint(service: ContinuationQueryService, stage: int) -> dict[str, Any]:
    """Inject transition-relevant corruption while retaining the old digest."""

    record = service.checkpoints[next(iter(service.checkpoints))][int(stage)]
    environment = record.environment
    queue = getattr(getattr(environment, "kernel", None), "messages", None)
    removed = None
    if queue is not None and getattr(queue, "queue", None):
        removed = queue.queue.pop(0)
        heapq.heapify(queue.queue)
    environment.best_bid = int(environment.best_bid) + 25
    environment.best_ask = max(1, int(environment.best_ask) - 25)
    environment.last_mid = float(environment.last_mid) + 25.0
    return {
        "fault": "drop_pending_event_and_shift_touch",
        "removed_pending_event": removed is not None,
        "capture_digest_retained": record.capture_digest,
    }
