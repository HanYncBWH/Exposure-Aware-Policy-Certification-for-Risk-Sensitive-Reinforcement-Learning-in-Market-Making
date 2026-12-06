"""RNG-isolated online planning for causal ABIDES-FKMM policy evidence.

The legacy online selector deep-copies the live simulator, including its future
random streams.  That is a useful sample-path oracle, but it can inspect the
same stochastic realization that live execution will subsequently encounter.
This module adds a non-clairvoyant protocol: every planning rollout is made on
a clone whose future RNG streams are deterministically reseeded, while the live
environment is never reseeded or advanced by planning.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Mapping, Sequence

import numpy as np

from abides_fkmm.action_contract import valid_action_mask
from model.config import make_environment
from model.continuation_service import capture_global_counters, restore_global_counters

from .branching import BranchState, evaluate_candidate_rollout
from .conditional_sperl import reseed_future_randomness
from .config import AIRLConfig, make_profile_config


PLANNING_MODES = (
    "execution_stream",
    "independent_forks",
    "shuffled_targets",
)


def stable_planning_seed(base_seed: int, *parts: Any) -> int:
    label = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(f"{int(base_seed)}|{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


def planner_method_name(mode: str, horizon: int, replications: int) -> str:
    labels = {
        "execution_stream": "ExecutionStreamOracle",
        "independent_forks": "IndependentFork",
        "shuffled_targets": "ShuffledTargetControl",
    }
    if mode not in labels:
        raise ValueError(f"unknown planning mode: {mode}")
    return f"Online-Selector-H{int(horizon)}-{labels[mode]}-K{int(replications)}"


def select_action_with_rollouts(
    config: AIRLConfig,
    environment: Any,
    observation: Any,
    prefix: Sequence[int],
    *,
    profile_name: str,
    scenario_seed: int,
    decision_index: int,
    rollout_policy: Any,
    bootstrap_agent: Any,
    planning_mode: str,
    planning_replications: int,
    planner_seed: int,
) -> dict[str, Any]:
    """Select one action without mutating or reseeding the live environment."""

    if planning_mode not in PLANNING_MODES:
        raise ValueError(f"planning_mode must be one of {PLANNING_MODES}")
    replications = int(planning_replications)
    if replications < 1:
        raise ValueError("planning_replications must be positive")
    if planning_mode == "execution_stream" and replications != 1:
        raise ValueError("execution_stream is a single-sample-path oracle (K=1)")

    observation_array = np.asarray(observation, dtype=float).reshape(-1)
    valid_mask = valid_action_mask(observation_array, action_count=config.action_count)
    valid_actions = [int(index) for index in np.flatnonzero(valid_mask)]
    branch = BranchState(
        split="online_selector_test",
        market_profile=str(profile_name),
        scenario_seed=int(scenario_seed),
        decision_index=int(decision_index),
        prefix=tuple(int(value) for value in prefix),
        observation=tuple(observation_array.tolist()),
        behavior_action=-1,
        distance_to_checkpoint=0,
        distance_stratum="live",
    )
    live_counters = capture_global_counters()
    environment._benchmark_global_counters = live_counters
    target_samples: dict[int, list[float]] = {
        action: [] for action in valid_actions
    }
    fork_seeds: list[int] = []
    rng_labels: set[str] = set()
    started = time.perf_counter_ns()
    try:
        for replica in range(replications):
            fork_seed = stable_planning_seed(
                int(planner_seed),
                profile_name,
                int(scenario_seed),
                int(decision_index),
                int(replica),
            )
            fork_seeds.append(fork_seed)
            for action in valid_actions:
                planning_environment = copy.deepcopy(environment)
                planning_environment._benchmark_global_counters = live_counters
                if planning_mode != "execution_stream":
                    rng_labels.update(
                        reseed_future_randomness(planning_environment, fork_seed)
                    )
                result = evaluate_candidate_rollout(
                    planning_environment,
                    branch,
                    int(action),
                    int(config.rollout_selector_horizon),
                    rollout_policy,
                    bootstrap_agent,
                    config,
                    clone_prefix=False,
                )
                target_samples[action].append(float(result.target_value))
                restore_global_counters(live_counters)
    finally:
        restore_global_counters(live_counters)
    planning_ms = (time.perf_counter_ns() - started) / 1_000_000.0

    means = np.full(config.action_count, -np.inf, dtype=float)
    standard_errors = np.full(config.action_count, math.nan, dtype=float)
    for action, samples in target_samples.items():
        values = np.asarray(samples, dtype=float)
        means[action] = float(np.mean(values))
        standard_errors[action] = (
            0.0
            if len(values) == 1
            else float(np.std(values, ddof=1) / math.sqrt(len(values)))
        )
    selection_scores = means.copy()
    if planning_mode == "shuffled_targets":
        # Deterministic negative control: preserve the score distribution but
        # rotate its action association within the valid action set.
        valid_scores = selection_scores[valid_actions].copy()
        selection_scores[valid_actions] = np.roll(valid_scores, 1)
    selected_action = int(np.argmax(selection_scores))
    raw_best_action = int(np.argmax(means))
    finite_scores = np.sort(selection_scores[valid_mask])
    top_two_margin = (
        float(finite_scores[-1] - finite_scores[-2])
        if len(finite_scores) > 1
        else math.inf
    )
    best_score = float(selection_scores[selected_action])
    best_set = [
        int(action)
        for action in valid_actions
        if np.isclose(
            selection_scores[action],
            best_score,
            rtol=0.0,
            atol=config.exact_optimality_tolerance,
        )
    ]
    return {
        "selected_action": selected_action,
        "raw_best_action": raw_best_action,
        "valid_actions": valid_actions,
        "target_means": [
            None if not np.isfinite(value) else float(value) for value in means
        ],
        "target_standard_errors": [
            None if not np.isfinite(value) else float(value)
            for value in standard_errors
        ],
        "selection_scores": [
            None if not np.isfinite(value) else float(value)
            for value in selection_scores
        ],
        "optimal_action_set": best_set,
        "top_two_margin": top_two_margin,
        "fork_seeds": fork_seeds,
        "future_rng_labels": sorted(rng_labels),
        "planning_latency_ms": float(planning_ms),
        "planning_execution_rng_isolated": planning_mode != "execution_stream",
    }


def evaluate_rng_isolated_selector_episode(
    config: AIRLConfig,
    *,
    profile_name: str,
    scenario_seed: int,
    rollout_policy: Any,
    bootstrap_agent: Any,
    planning_mode: str,
    planning_replications: int,
    planner_seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one held-out episode under a declared planning RNG protocol."""

    method = planner_method_name(
        planning_mode, config.rollout_selector_horizon, planning_replications
    )
    environment = make_environment(
        make_profile_config(
            profile_name,
            checkpoint_interval=config.checkpoint_interval,
            horizon=config.horizon,
        )
    )
    observation = environment.reset(seed=int(scenario_seed))
    prefix: list[int] = []
    rewards: list[float] = []
    inventories: list[float] = []
    query_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    invalid_steps = 0
    active_steps = 0
    liquidation_steps = 0
    withdrawal_steps = 0
    total_planning_ms = 0.0
    final_info: Mapping[str, Any] = {}
    episode_started = time.perf_counter()
    for decision_index in range(config.horizon):
        observation_before = np.asarray(observation, dtype=float).copy()
        decision = select_action_with_rollouts(
            config,
            environment,
            observation_before,
            prefix,
            profile_name=profile_name,
            scenario_seed=int(scenario_seed),
            decision_index=int(decision_index),
            rollout_policy=rollout_policy,
            bootstrap_agent=bootstrap_agent,
            planning_mode=planning_mode,
            planning_replications=int(planning_replications),
            planner_seed=int(planner_seed),
        )
        action = int(decision["selected_action"])
        total_planning_ms += float(decision["planning_latency_ms"])
        query_rows.append(
            {
                "method": method,
                "market_profile": str(profile_name),
                "scenario_seed": int(scenario_seed),
                "decision_index": int(decision_index),
                "prefix_length": len(prefix),
                "rollout_horizon": int(config.rollout_selector_horizon),
                "planning_mode": planning_mode,
                "planning_replications": int(planning_replications),
                "planner_seed": int(planner_seed),
                **decision,
            }
        )
        next_observation, reward, done, info = environment.step(action)
        if decision_index == config.horizon - 1 and not done:
            terminal_reward, terminal_info = environment.finalize_episode()
            reward = float(reward) + float(terminal_reward)
            info = terminal_info
            done = True
        prefix.append(action)
        invalid_steps += int(not bool(info.get("action_valid", True)))
        active_steps += int(bool(info.get("active_quoting", False)))
        liquidation_steps += int(bool(info.get("liquidation_executed", False)))
        withdrawal_steps += int(bool(info.get("withdrawal_executed", False)))
        inventory = float(info.get("exchange_inventory", 0.0))
        rewards.append(float(reward))
        inventories.append(inventory)
        step_rows.append(
            {
                "method": method,
                "training_seed": -1,
                "market_profile": str(profile_name),
                "scenario_seed": int(scenario_seed),
                "decision_index": int(decision_index),
                "requested_action": action,
                "executed_action": int(info.get("executed_action_id", action)),
                "action_valid": bool(info.get("action_valid", True)),
                "normalized_inventory_before": float(
                    observation_before.reshape(-1)[0]
                ),
                "reward": float(reward),
                "inventory": inventory,
                "planning_mode": planning_mode,
                "planning_replications": int(planning_replications),
            }
        )
        observation = next_observation
        final_info = info
        if done:
            break

    inventory_array = np.asarray(inventories, dtype=float)
    reward_sum = float(sum(rewards))
    inventory_penalty = float(
        config.inventory_penalty * np.sum(inventory_array**2)
    )
    maker_count = int(final_info.get("maker_fill_event_count", 0))
    taker_count = int(final_info.get("taker_fill_event_count", 0))
    fill_count = maker_count + taker_count
    terminal_pnl = final_info.get("terminal_pnl")
    run_row = {
        "method": method,
        "training_seed": -1,
        "gamma": None,
        "market_profile": str(profile_name),
        "scenario_seed": int(scenario_seed),
        "raw_net_pnl": float(reward_sum if terminal_pnl is None else terminal_pnl),
        "reward_sum_including_terminal": reward_sum,
        "canonical_objective": reward_sum - inventory_penalty,
        "inventory_penalty": inventory_penalty,
        "mean_abs_inventory": float(np.mean(np.abs(inventory_array))),
        "inventory_variance": float(np.var(inventory_array)),
        "terminal_liquidation_cost": float(
            final_info.get("terminal_liquidation_cost", 0.0)
        ),
        "maker_fill_count": maker_count,
        "taker_fill_count": taker_count,
        "fill_count": fill_count,
        "maker_share": float(maker_count / fill_count) if fill_count else math.nan,
        "requested_action_coverage": len(set(prefix)),
        "action_coverage": len(set(prefix)),
        "active_quoting_rate": active_steps / max(1, len(prefix)),
        "liquidation_rate": liquidation_steps / max(1, len(prefix)),
        "invalid_action_request_rate": invalid_steps / max(1, len(prefix)),
        "withdrawal_rate": withdrawal_steps / max(1, len(prefix)),
        "elapsed_seconds": time.perf_counter() - episode_started,
        "planning_elapsed_seconds": total_planning_ms / 1000.0,
        "planning_mode": planning_mode,
        "planning_replications": int(planning_replications),
        "planner_seed": int(planner_seed),
        "planning_execution_rng_isolated": planning_mode != "execution_stream",
    }
    return run_row, query_rows, step_rows


def _selector_worker(
    payload: tuple[
        AIRLConfig,
        str,
        int,
        Any,
        Any,
        str,
        int,
        int,
    ]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    (
        config,
        profile_name,
        scenario_seed,
        rollout_policy,
        bootstrap_agent,
        planning_mode,
        planning_replications,
        planner_seed,
    ) = payload
    return evaluate_rng_isolated_selector_episode(
        config,
        profile_name=profile_name,
        scenario_seed=int(scenario_seed),
        rollout_policy=rollout_policy,
        bootstrap_agent=bootstrap_agent,
        planning_mode=planning_mode,
        planning_replications=int(planning_replications),
        planner_seed=int(planner_seed),
    )


def evaluate_rng_isolated_rollout_selector(
    config: AIRLConfig,
    scenario_profile_pairs: Sequence[tuple[str, int]],
    *,
    rollout_policy: Any,
    bootstrap_agent: Any,
    planning_mode: str,
    planning_replications: int,
    planner_seed: int = 20260808,
    max_workers: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate a protocol over scenario clusters, optionally in parallel."""

    tasks = [
        (
            config,
            str(profile),
            int(seed),
            rollout_policy,
            bootstrap_agent,
            str(planning_mode),
            int(planning_replications),
            int(planner_seed),
        )
        for profile, seed in scenario_profile_pairs
    ]
    workers = min(max(1, int(max_workers)), max(1, len(tasks)))
    if workers == 1:
        results = [_selector_worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_selector_worker, tasks))
    return (
        [run for run, _queries, _steps in results],
        [row for _run, queries, _steps in results for row in queries],
        [row for _run, _queries, steps in results for row in steps],
    )
