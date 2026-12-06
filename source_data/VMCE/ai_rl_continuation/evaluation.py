"""Held-out policy evaluation and rollout-selector verification."""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from abides_fkmm.action_contract import valid_action_mask
from model.config import make_environment
from model.continuation_service import ContinuationQueryService, capture_global_counters, restore_global_counters
from model.policies import ASLikePolicy, FixedQuotePolicy
from .branching import BranchState, compare_candidate_rollouts, evaluate_candidate_rollout
from .config import AIRLConfig, make_profile_config


@dataclass(frozen=True)
class NamedPolicy:
    method: str
    policy: Any
    training_seed: int
    gamma: float | None = None


def run_policy_episode(
    config: AIRLConfig,
    named_policy: NamedPolicy,
    *,
    scenario_seed: int,
    profile_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    environment_config = make_profile_config(
        profile_name,
        checkpoint_interval=config.checkpoint_interval,
        horizon=config.horizon,
    )
    environment = make_environment(environment_config)
    observation = environment.reset(seed=int(scenario_seed))
    rewards: list[float] = []
    inventories: list[float] = []
    step_rows: list[dict[str, Any]] = []
    requested_action_counts = np.zeros(config.action_count, dtype=int)
    executed_action_counts = np.zeros(config.action_count, dtype=int)
    active_quote_steps = 0
    liquidation_steps = 0
    invalid_request_steps = 0
    withdrawal_steps = 0
    started = time.perf_counter()
    final_info: Mapping[str, Any] = {}
    for decision_index in range(config.horizon):
        observation_before = np.asarray(observation, dtype=float).copy()
        requested_action = int(named_policy.policy.act(observation_before))
        next_observation, reward, done, info = environment.step(requested_action)
        if decision_index == config.horizon - 1 and not done:
            terminal_reward, terminal_info = environment.finalize_episode()
            reward = float(reward) + float(terminal_reward)
            info = terminal_info
            done = True
        inventory = float(info.get("exchange_inventory", 0.0))
        executed_action = int(info.get("executed_action_id", requested_action))
        action_valid = bool(info.get("action_valid", True))
        active_quoting = bool(info.get("active_quoting", executed_action != 1))
        liquidation_executed = bool(
            info.get("liquidation_executed", executed_action == 1)
        )
        withdrawal_executed = bool(info.get("withdrawal_executed", False))
        rewards.append(float(reward))
        inventories.append(inventory)
        requested_action_counts[requested_action] += 1
        executed_action_counts[executed_action] += 1
        active_quote_steps += int(active_quoting)
        liquidation_steps += int(liquidation_executed)
        invalid_request_steps += int(not action_valid)
        withdrawal_steps += int(withdrawal_executed)
        step_rows.append(
            {
                "method": named_policy.method,
                "training_seed": named_policy.training_seed,
                "gamma": named_policy.gamma,
                "market_profile": profile_name,
                "scenario_seed": int(scenario_seed),
                "decision_index": decision_index,
                "requested_action": requested_action,
                "executed_action": executed_action,
                "action_valid": action_valid,
                "action_semantic": str(info.get("action_semantic", "")),
                "active_quoting": active_quoting,
                "liquidation_executed": liquidation_executed,
                "withdrawal_executed": withdrawal_executed,
                "normalized_inventory_before": float(
                    observation_before.reshape(-1)[0]
                ),
                "reward": float(reward),
                "inventory": inventory,
                "cash": float(info.get("cash", 0.0)),
                "maker_fill_event_count": int(info.get("maker_fill_event_count", 0)),
                "taker_fill_event_count": int(info.get("taker_fill_event_count", 0)),
                "terminal": bool(done),
            }
        )
        observation = next_observation
        final_info = info
        if done:
            break
    inventory_array = np.asarray(inventories, dtype=float)
    reward_sum = float(sum(rewards))
    inventory_penalty = float(config.inventory_penalty * np.sum(inventory_array**2))
    objective = reward_sum - inventory_penalty
    maker_count = int(final_info.get("maker_fill_event_count", 0))
    taker_count = int(final_info.get("taker_fill_event_count", 0))
    fill_count = maker_count + taker_count
    step_count = len(rewards)
    row = {
        "method": named_policy.method,
        "training_seed": named_policy.training_seed,
        "gamma": named_policy.gamma,
        "market_profile": profile_name,
        "scenario_seed": int(scenario_seed),
        "raw_net_pnl": float(final_info.get("terminal_pnl") or reward_sum),
        "reward_sum_including_terminal": reward_sum,
        "canonical_objective": objective,
        "inventory_penalty": inventory_penalty,
        "mean_abs_inventory": float(np.mean(np.abs(inventory_array))),
        "inventory_variance": float(np.var(inventory_array)),
        "terminal_liquidation_cost": float(final_info.get("terminal_liquidation_cost", 0.0)),
        "maker_fill_count": maker_count,
        "taker_fill_count": taker_count,
        "fill_count": fill_count,
        "maker_share": float(maker_count / fill_count) if fill_count else math.nan,
        "requested_action_coverage": int(np.count_nonzero(requested_action_counts)),
        "action_coverage": int(np.count_nonzero(executed_action_counts)),
        "active_quoting_rate": active_quote_steps / max(1, step_count),
        "liquidation_rate": liquidation_steps / max(1, step_count),
        "invalid_action_request_rate": invalid_request_steps / max(1, step_count),
        "withdrawal_rate": withdrawal_steps / max(1, step_count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return row, step_rows


def build_named_policies(
    ordinary_agents: Mapping[int, Any],
    counterfactual_agents: Mapping[int, Any],
    simple_sperl_critics: Mapping[int, Any],
    config: AIRLConfig,
) -> list[NamedPolicy]:
    policies: list[NamedPolicy] = [
        NamedPolicy("Fixed", FixedQuotePolicy(), -1, None),
        NamedPolicy("A-S-like", ASLikePolicy(), -1, None),
    ]
    for seed in sorted(ordinary_agents):
        policies.append(
            NamedPolicy("Ordinary-DDQN", ordinary_agents[seed], int(seed), None)
        )
    for seed in sorted(counterfactual_agents):
        policies.append(
            NamedPolicy("Counterfactual-DDQN", counterfactual_agents[seed], int(seed), None)
        )
    for seed in sorted(simple_sperl_critics):
        critic = simple_sperl_critics[seed]
        for gamma in config.simple_sperl_gammas:
            from .simple_sperl import SimpleSPERLPolicy

            policies.append(
                NamedPolicy(
                    f"SimpleSPERL-gamma-{gamma:g}",
                    SimpleSPERLPolicy(critic, float(gamma)),
                    int(seed),
                    float(gamma),
                )
            )
    return policies


def evaluate_policy_grid(
    config: AIRLConfig,
    policies: Sequence[NamedPolicy],
    profile_seed_pairs: Sequence[tuple[str, int]],
    *,
    max_workers: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = [
        (config, policy, tuple(profile_seed_pairs))
        for policy in policies
    ]
    workers = min(max(1, int(max_workers)), max(1, len(tasks)))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_evaluate_named_policy_worker, tasks))
        return (
            [row for runs, _steps in results for row in runs],
            [row for _runs, steps in results for row in steps],
        )
    run_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    for policy in policies:
        for profile, scenario_seed in profile_seed_pairs:
            run, steps = run_policy_episode(
                config,
                policy,
                scenario_seed=int(scenario_seed),
                profile_name=str(profile),
            )
            run_rows.append(run)
            step_rows.extend(steps)
    return run_rows, step_rows


def _evaluate_named_policy_worker(
    payload: tuple[AIRLConfig, NamedPolicy, Sequence[tuple[str, int]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    config, policy, pairs = payload
    run_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    for profile, scenario_seed in pairs:
        run, steps = run_policy_episode(
            config,
            policy,
            scenario_seed=int(scenario_seed),
            profile_name=str(profile),
        )
        run_rows.append(run)
        step_rows.extend(steps)
    return run_rows, step_rows


def summarize_policy_results(
    config: AIRLConfig,
    run_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, float | None], list[Mapping[str, Any]]] = {}
    for row in run_rows:
        key = (str(row["method"]), str(row["market_profile"]), row.get("gamma"))
        grouped.setdefault(key, []).append(row)
    output: list[dict[str, Any]] = []
    rng = np.random.RandomState(20260726)
    for (method, profile, gamma), rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        objectives = np.asarray([float(row["canonical_objective"]) for row in rows])
        pnls = np.asarray([float(row["raw_net_pnl"]) for row in rows])
        training_seeds = sorted({int(row["training_seed"]) for row in rows})
        scenario_seeds = sorted({int(row["scenario_seed"]) for row in rows})
        objective_by_pair = {
            (int(row["training_seed"]), int(row["scenario_seed"])): float(
                row["canonical_objective"]
            )
            for row in rows
        }
        objective_matrix = np.asarray(
            [
                [
                    objective_by_pair[(training_seed, scenario_seed)]
                    for scenario_seed in scenario_seeds
                ]
                for training_seed in training_seeds
            ],
            dtype=float,
        )
        training_indices = rng.randint(
            0,
            len(training_seeds),
            size=(config.bootstrap_resamples, len(training_seeds)),
        )
        scenario_indices = rng.randint(
            0,
            len(scenario_seeds),
            size=(config.bootstrap_resamples, len(scenario_seeds)),
        )
        bootstrap_means = np.mean(
            objective_matrix[
                training_indices[:, :, None], scenario_indices[:, None, :]
            ],
            axis=(1, 2),
        )
        quantile = float(np.quantile(objectives, config.cvar_alpha))
        downside = objectives[objectives <= quantile]
        output.append(
            {
                "method": method,
                "market_profile": profile,
                "gamma": gamma,
                "run_count": len(rows),
                "training_seed_count": len(training_seeds),
                "scenario_seed_count": len({int(row["scenario_seed"]) for row in rows}),
                "canonical_objective_mean": float(np.mean(objectives)),
                "canonical_objective_median": float(np.median(objectives)),
                "canonical_objective_ci_low": float(np.quantile(bootstrap_means, 0.025)),
                "canonical_objective_ci_high": float(np.quantile(bootstrap_means, 0.975)),
                "worst_decile_objective": quantile,
                "cvar_10_objective": float(np.mean(downside)),
                "raw_net_pnl_mean": float(np.mean(pnls)),
                "mean_abs_inventory": float(np.mean([row["mean_abs_inventory"] for row in rows])),
                "inventory_variance": float(np.mean([row["inventory_variance"] for row in rows])),
                "terminal_liquidation_cost": float(np.mean([row["terminal_liquidation_cost"] for row in rows])),
                "maker_share": float(np.nanmean([row["maker_share"] for row in rows])),
                "fill_count": float(np.mean([row["fill_count"] for row in rows])),
                "action_coverage": float(np.mean([row["action_coverage"] for row in rows])),
                "active_quoting_rate": float(
                    np.mean([row["active_quoting_rate"] for row in rows])
                ),
                "liquidation_rate": float(
                    np.mean([row["liquidation_rate"] for row in rows])
                ),
                "invalid_action_request_rate": float(
                    np.mean([row["invalid_action_request_rate"] for row in rows])
                ),
                "withdrawal_rate": float(
                    np.mean([row["withdrawal_rate"] for row in rows])
                ),
            }
        )
    return output


def evaluate_online_rollout_selector(
    config: AIRLConfig,
    scenario_profile_pairs: Sequence[tuple[str, int]],
    *,
    rollout_policy: Any,
    bootstrap_agent: Any,
    output_directory: Path,
    max_workers: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate a live-checkpoint rollout selector against full replay at every step."""

    workers = min(
        max(1, int(max_workers)), max(1, len(scenario_profile_pairs))
    )
    if workers > 1:
        tasks = [
            (
                config,
                (str(profile), int(seed)),
                rollout_policy,
                bootstrap_agent,
                output_directory,
            )
            for profile, seed in scenario_profile_pairs
        ]
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_online_selector_worker, tasks))
        return (
            [row for runs, _queries in results for row in runs],
            [row for _runs, queries in results for row in queries],
        )
    run_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    for profile_name, scenario_seed in scenario_profile_pairs:
        environment_config = make_profile_config(
            profile_name,
            checkpoint_interval=config.checkpoint_interval,
            horizon=config.horizon,
        )
        service_path = output_directory / f"selector_{profile_name}_{scenario_seed}.sqlite"
        service = ContinuationQueryService(environment_config, service_path)
        environment = make_environment(environment_config)
        observation = environment.reset(seed=int(scenario_seed))
        prefix: list[int] = []
        rewards: list[float] = []
        inventories: list[float] = []
        final_info: Mapping[str, Any] = {}
        agreement = 0
        best_set_equality = 0
        invalid_request_steps = 0
        active_quote_steps = 0
        liquidation_steps = 0
        withdrawal_steps = 0
        live_total_ms = 0.0
        full_total_ms = 0.0
        try:
            for decision_index in range(config.horizon):
                branch = BranchState(
                    split="rollout_selector_test",
                    market_profile=profile_name,
                    scenario_seed=int(scenario_seed),
                    decision_index=decision_index,
                    prefix=tuple(prefix),
                    observation=tuple(np.asarray(observation, dtype=float).reshape(-1).tolist()),
                    behavior_action=-1,
                    distance_to_checkpoint=0,
                    distance_stratum="live",
                )
                live_counters = capture_global_counters()
                environment._benchmark_global_counters = live_counters
                start = time.perf_counter_ns()
                live_results = [
                    evaluate_candidate_rollout(
                        environment,
                        branch,
                        action,
                        config.rollout_selector_horizon,
                        rollout_policy,
                        bootstrap_agent,
                        config,
                    )
                    for action in config.branch_candidate_actions
                ]
                live_ms = (time.perf_counter_ns() - start) / 1_000_000.0
                start = time.perf_counter_ns()
                full_environment = service.replay_prefix(int(scenario_seed), tuple(prefix))
                full_results = [
                    evaluate_candidate_rollout(
                        full_environment,
                        branch,
                        action,
                        config.rollout_selector_horizon,
                        rollout_policy,
                        bootstrap_agent,
                        config,
                    )
                    for action in config.branch_candidate_actions
                ]
                full_ms = (time.perf_counter_ns() - start) / 1_000_000.0
                live_targets = np.asarray([result.target_value for result in live_results])
                full_targets = np.asarray([result.target_value for result in full_results])
                valid_mask = valid_action_mask(
                    observation, action_count=config.action_count
                )
                live_masked = np.where(valid_mask, live_targets, -np.inf)
                full_masked = np.where(valid_mask, full_targets, -np.inf)
                live_action = int(np.argmax(live_masked))
                full_action = int(np.argmax(full_masked))
                live_best = set(
                    int(index)
                    for index in np.flatnonzero(
                        valid_mask
                        & np.isclose(
                            live_targets,
                            float(np.max(live_masked)),
                            rtol=0.0,
                            atol=config.exact_optimality_tolerance,
                        )
                    )
                )
                full_best = set(
                    int(index)
                    for index in np.flatnonzero(
                        valid_mask
                        & np.isclose(
                            full_targets,
                            float(np.max(full_masked)),
                            rtol=0.0,
                            atol=config.exact_optimality_tolerance,
                        )
                    )
                )
                comparison = [
                    compare_candidate_rollouts(live, full)
                    for live, full in zip(live_results, full_results)
                ]
                equivalent = all(row["rollout_equivalence_pass"] for row in comparison)
                if live_action == full_action:
                    agreement += 1
                if live_best == full_best:
                    best_set_equality += 1
                live_total_ms += live_ms
                full_total_ms += full_ms
                query_rows.append(
                    {
                        "market_profile": profile_name,
                        "scenario_seed": int(scenario_seed),
                        "decision_index": decision_index,
                        "prefix_length": len(prefix),
                        "rollout_horizon": config.rollout_selector_horizon,
                        "live_selected_action": live_action,
                        "full_replay_selected_action": full_action,
                        "action_agreement": live_action == full_action,
                        "live_optimal_action_set": sorted(live_best),
                        "full_replay_optimal_action_set": sorted(full_best),
                        "optimal_action_set_equality": live_best == full_best,
                        "valid_action_count": int(np.sum(valid_mask)),
                        "all_candidate_rollouts_equivalent": equivalent,
                        "maximum_target_epsilon": max(row["epsilon_target"] for row in comparison),
                        "live_checkpoint_latency_ms": live_ms,
                        "full_replay_latency_ms": full_ms,
                        "speedup": full_ms / live_ms if live_ms > 0.0 else math.inf,
                        "top_two_margin": float(
                            np.sort(live_targets[valid_mask])[-1]
                            - np.sort(live_targets[valid_mask])[-2]
                        ),
                    }
                )
                restore_global_counters(live_counters)
                next_observation, reward, done, info = environment.step(live_action)
                if decision_index == config.horizon - 1 and not done:
                    terminal_reward, terminal_info = environment.finalize_episode()
                    reward = float(reward) + float(terminal_reward)
                    info = terminal_info
                    done = True
                prefix.append(live_action)
                invalid_request_steps += int(not bool(info.get("action_valid", True)))
                active_quote_steps += int(bool(info.get("active_quoting", False)))
                liquidation_steps += int(bool(info.get("liquidation_executed", False)))
                withdrawal_steps += int(bool(info.get("withdrawal_executed", False)))
                rewards.append(float(reward))
                inventories.append(float(info.get("exchange_inventory", 0.0)))
                observation = next_observation
                final_info = info
                if done:
                    break
        finally:
            service.close()
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(str(service_path) + suffix)
                if candidate.exists():
                    candidate.unlink()
        inv = np.asarray(inventories, dtype=float)
        reward_sum = float(sum(rewards))
        run_rows.append(
            {
                "method": "Online-Rollout-Selector-H5",
                "training_seed": -1,
                "gamma": None,
                "market_profile": profile_name,
                "scenario_seed": int(scenario_seed),
                "raw_net_pnl": float(final_info.get("terminal_pnl") or reward_sum),
                "reward_sum_including_terminal": reward_sum,
                "canonical_objective": reward_sum - config.inventory_penalty * float(np.sum(inv**2)),
                "inventory_penalty": config.inventory_penalty * float(np.sum(inv**2)),
                "mean_abs_inventory": float(np.mean(np.abs(inv))),
                "inventory_variance": float(np.var(inv)),
                "terminal_liquidation_cost": float(final_info.get("terminal_liquidation_cost", 0.0)),
                "maker_fill_count": int(final_info.get("maker_fill_event_count", 0)),
                "taker_fill_count": int(final_info.get("taker_fill_event_count", 0)),
                "fill_count": int(final_info.get("maker_fill_event_count", 0)) + int(final_info.get("taker_fill_event_count", 0)),
                "maker_share": (
                    float(final_info.get("maker_fill_event_count", 0))
                    / max(1, int(final_info.get("maker_fill_event_count", 0)) + int(final_info.get("taker_fill_event_count", 0)))
                ),
                "action_coverage": len(set(prefix)),
                "requested_action_coverage": len(set(prefix)),
                "active_quoting_rate": active_quote_steps / max(1, len(prefix)),
                "liquidation_rate": liquidation_steps / max(1, len(prefix)),
                "invalid_action_request_rate": invalid_request_steps / max(1, len(prefix)),
                "withdrawal_rate": withdrawal_steps / max(1, len(prefix)),
                "elapsed_seconds": (live_total_ms + full_total_ms) / 1000.0,
                "selector_action_agreement_rate": agreement / max(1, len(prefix)),
                "selector_optimal_action_set_equality_rate": best_set_equality
                / max(1, len(prefix)),
                "selector_live_checkpoint_total_ms": live_total_ms,
                "selector_full_replay_total_ms": full_total_ms,
                "selector_pipeline_speedup": full_total_ms / live_total_ms if live_total_ms > 0.0 else math.inf,
            }
        )
    return run_rows, query_rows


def _online_selector_worker(
    payload: tuple[AIRLConfig, tuple[str, int], Any, Any, Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    config, pair, rollout_policy, bootstrap_agent, output_directory = payload
    return evaluate_online_rollout_selector(
        config,
        (pair,),
        rollout_policy=rollout_policy,
        bootstrap_agent=bootstrap_agent,
        output_directory=output_directory,
        max_workers=1,
    )
