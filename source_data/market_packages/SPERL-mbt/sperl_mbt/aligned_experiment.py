from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .aligned_config import AlignedExperimentConfig
from .aligned_environment import (
    AlignedRolloutBatch,
    rollout_aligned_policy,
)
from .aligned_io import AlignedResultWriter
from .aligned_model import (
    actions_for_steps,
    aligned_baseline_policy,
    aligned_policy_residuals,
    fit_aligned_critics,
)
from .aligned_training import train_aligned_unit
from .paired_inference import metric_estimate, paired_matrices, paired_summary


def aligned_source_sha256() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    package_root = root.parent
    paths = [
        root / "aligned_config.py",
        root / "aligned_environment.py",
        root / "aligned_io.py",
        root / "aligned_model.py",
        root / "aligned_training.py",
    ]
    paths.extend((package_root / "mbt_gym-main" / "mbt_gym").rglob("*.py"))
    for path in sorted(paths, key=lambda x: x.relative_to(package_root).as_posix()):
        digest.update(path.relative_to(package_root).as_posix().encode())
        digest.update(path.read_bytes())
    for function in (array_signature, _validation):
        digest.update(function.__name__.encode())
        digest.update(inspect.getsource(function).encode())
    return digest.hexdigest()


def aligned_unit_config_sha256(config, horizon, gamma, method, policy_seed) -> str:
    scoped = config.for_horizon(horizon)
    resolved_config = json.dumps(
        {
            "schema": scoped.schema,
            "regime": dataclasses.asdict(scoped.regime),
            "horizon": int(horizon),
            "gamma": float(gamma),
            "method": method,
            "policy_seed": int(policy_seed),
            "train_scenario_seeds": scoped.train_scenario_seeds,
            "validation_scenario_seeds": scoped.validation_scenario_seeds,
            "iterations": scoped.iterations,
            "execution": dataclasses.asdict(scoped.execution),
            "training": dataclasses.asdict(scoped.training),
        },
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return hashlib.sha256(resolved_config).hexdigest()


def array_signature(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        values = np.ascontiguousarray(np.round(np.asarray(array, dtype=np.float64), 12), dtype="<f8")
        digest.update(values.tobytes())
    return digest.hexdigest()


def _validation(checkpoints, *, method, gamma, horizon, policy_seed, config):
    rows, batches = [], []
    outcomes = np.zeros((len(checkpoints), len(config.validation_scenario_seeds)))
    objective_statistics = np.zeros_like(outcomes)
    signatures = np.empty(outcomes.shape, dtype="U64")
    market_signatures = np.empty(outcomes.shape, dtype="U64")
    for index, checkpoint in enumerate(checkpoints):
        policy = checkpoint.policy(horizon, config)
        batch = rollout_aligned_policy(
            policy, horizon=horizon, seeds=config.validation_scenario_seeds, config=config
        )
        states, _actions, steps, _outcomes = batch.flat_transitions()
        executable = aligned_policy_residuals(
            policy, checkpoint.critic, mode=method, gamma=gamma,
            states=states, steps=steps, local=False,
        )
        local = aligned_policy_residuals(
            policy, checkpoint.critic, mode=method, gamma=gamma,
            states=states, steps=steps, local=True,
        )
        rows.append(
            {
                "regime": config.regime.name, "horizon": horizon, "gamma": gamma,
                "method": method, "policy_seed": policy_seed, "iteration": checkpoint.iteration,
                "policy_signature": checkpoint.policy_signature, **batch.summary(gamma),
                "executable_residual_p95": float(np.quantile(executable, 0.95)),
                "local_residual_p95": float(np.quantile(local, 0.95)), "selected": 0,
            }
        )
        batches.append(batch)
        outcomes[index] = batch.terminal_outcome
        objective_statistics[index] = batch.objective_statistic
        for seed_index in range(len(config.validation_scenario_seeds)):
            signatures[index, seed_index] = array_signature(
                batch.effective_actions[seed_index], batch.market_actions[seed_index]
            )
            market_signatures[index, seed_index] = array_signature(batch.market_actions[seed_index])
    return rows, batches, outcomes, objective_statistics, signatures, market_signatures


def _select(rows, config):
    if "horizon" in rows[0]:
        config = config.for_horizon(int(rows[0]["horizon"]))
    limit = config.selector.executable_residual_limit
    feasible = [i for i, row in enumerate(rows) if row["executable_residual_p95"] <= limit]
    if feasible:
        best = max(rows[i]["mean_variance_objective"] for i in feasible)
        pool = [i for i in feasible if best - rows[i]["mean_variance_objective"] <= config.selector.objective_tolerance]
    else:
        residual = min(row["executable_residual_p95"] for row in rows)
        pool = [i for i, row in enumerate(rows) if abs(row["executable_residual_p95"] - residual) <= config.selector.objective_tolerance]
        best = max(rows[i]["mean_variance_objective"] for i in pool)
        pool = [i for i in pool if best - rows[i]["mean_variance_objective"] <= config.selector.objective_tolerance]
    if config.selector.risk_tiebreak and len(pool) > 1:
        risk = np.zeros(len(rows), dtype=np.float64)
        for metric, weight in zip((
            "inventory_variance",
            "mean_absolute_inventory",
            "terminal_liquidation_cost",
        ), config.selector.risk_weights):
            values = np.asarray([row[metric] for row in rows], dtype=np.float64)
            span = float(values.max() - values.min())
            if span > 0.0:
                risk += float(weight) * (values - values.min()) / span
        best_risk = min(risk[index] for index in pool)
        pool = [
            index for index in pool if abs(risk[index] - best_risk) <= 1.0e-12
        ]
        return max(pool, key=lambda i: rows[i]["iteration"])
    return max(pool, key=lambda i: (rows[i]["cost_aware_pnl"], rows[i]["iteration"]))


def _episode_rows(batch, *, method, gamma, horizon, policy_seed, selector_mode, selected_iteration, policy, critic, config):
    states, _actions, steps, _outcomes = batch.flat_transitions()
    if policy_seed == -1:
        executable = np.zeros((len(batch.seeds), horizon))
        local = np.zeros_like(executable)
    else:
        executable = aligned_policy_residuals(
            policy, critic, mode=method, gamma=gamma, states=states, steps=steps, local=False
        ).reshape(len(batch.seeds), horizon)
        local = aligned_policy_residuals(
            policy, critic, mode=method, gamma=gamma, states=states, steps=steps, local=True
        ).reshape(len(batch.seeds), horizon)
    output = []
    for i, scenario_seed in enumerate(batch.seeds):
        output.append(
            {
                "regime": config.regime.name, "horizon": horizon, "gamma": gamma,
                "method": method, "policy_seed": policy_seed, "scenario_seed": scenario_seed,
                "selector_mode": selector_mode, "selected_iteration": selected_iteration,
                "terminal_outcome": float(batch.terminal_outcome[i]),
                "objective_statistic": float(batch.objective_statistic[i]),
                "gross_pnl": float(batch.gross_pnl[i]),
                "inventory_variance": float(batch.inventory_variance[i]),
                "mean_absolute_inventory": float(batch.mean_absolute_inventory[i]),
                "terminal_liquidation_cost": float(batch.terminal_liquidation_cost[i]),
                "executable_residual_p95": float(np.quantile(executable[i], 0.95)),
                "local_residual_p95": float(np.quantile(local[i], 0.95)),
                "quote_skew": float(batch.quote_skew[i]),
                "maker_fill_rate": float(batch.maker_fill_rate[i]),
                "spread_capture": float(batch.spread_capture[i]),
                "maker_rebate": float(batch.maker_rebate[i]),
                "taker_fee": float(batch.taker_fee[i]),
                "adverse_selection_cost": float(batch.adverse_selection_cost[i]),
                "threshold_liquidation_count": float(batch.threshold_liquidation_count[i]),
                "lifecycle_violation_count": int(batch.lifecycle_violation_count),
                "effective_action_signature": array_signature(
                    batch.effective_actions[i], batch.market_actions[i]
                ),
            }
        )
    return output


def _test_metrics(rows):
    frame = pd.DataFrame(rows)
    output = []
    for keys, group in frame.groupby(["regime", "horizon", "gamma", "method", "selector_mode"], sort=True):
        x = group["objective_statistic"].to_numpy(float)
        objective_matrix = group.pivot(
            index="policy_seed", columns="scenario_seed", values="objective_statistic"
        ).sort_index().sort_index(axis=1).to_numpy(float)
        mean_variance_objective = metric_estimate(
            objective_matrix, float(keys[2]), "within_policy_mean_variance"
        )
        row = {
            "regime": keys[0], "horizon": int(keys[1]), "gamma": float(keys[2]),
            "method": keys[3], "selector_mode": keys[4], "sample_count": len(group),
            "objective_mean": float(np.mean(x)),
            "aggregate_mean_variance_objective": mean_variance_objective,
            "mean_variance_objective": mean_variance_objective,
            "cost_aware_pnl": float(group["terminal_outcome"].mean()),
        }
        for metric in (
            "inventory_variance", "mean_absolute_inventory", "terminal_liquidation_cost",
            "executable_residual_p95", "local_residual_p95", "quote_skew", "maker_fill_rate",
            "spread_capture", "maker_rebate", "taker_fee", "adverse_selection_cost",
            "threshold_liquidation_count", "lifecycle_violation_count",
        ):
            row[metric] = float(group[metric].mean())
        output.append(row)
    return output


def _learned_policy_metrics(rows):
    frame = pd.DataFrame(rows)
    frame = frame[
        (frame.selector_mode == "selector_on")
        & (frame.gamma > 0)
        & frame.method.isin(("matched_ac", "sperl_f_only", "full_sperl"))
    ]
    output = []
    for keys, group in frame.groupby(
        ["regime", "horizon", "gamma", "method", "policy_seed"], sort=True
    ):
        values = group.objective_statistic.to_numpy(float)
        gamma = float(keys[2])
        row = {
            "regime": keys[0],
            "horizon": int(keys[1]),
            "gamma": gamma,
            "method": keys[3],
            "policy_seed": int(keys[4]),
            "scenario_count": int(len(group)),
            "objective_mean": float(np.mean(values)),
            "aggregate_mean_variance_objective": float(
                np.mean(values) - 0.5 * gamma * np.var(values)
            ),
            "cost_aware_pnl": float(group.terminal_outcome.mean()),
        }
        for metric in (
            "inventory_variance",
            "mean_absolute_inventory",
            "terminal_liquidation_cost",
            "executable_residual_p95",
            "local_residual_p95",
        ):
            row[metric] = float(group[metric].mean())
        output.append(row)
    return output


def _learned_method_separation(rows):
    policy = pd.DataFrame(_learned_policy_metrics(rows))
    if policy.empty:
        return []
    metrics = (
        "objective_mean",
        "aggregate_mean_variance_objective",
        "cost_aware_pnl",
        "inventory_variance",
        "mean_absolute_inventory",
        "terminal_liquidation_cost",
    )
    lower_is_better = {
        "inventory_variance",
        "mean_absolute_inventory",
        "terminal_liquidation_cost",
    }
    output = []
    for (regime, horizon, gamma), group in policy.groupby(
        ["regime", "horizon", "gamma"], sort=True
    ):
        full = group[group.method == "full_sperl"]
        for comparator in ("matched_ac", "sperl_f_only"):
            paired = full.merge(
                group[group.method == comparator],
                on=["regime", "horizon", "gamma", "policy_seed"],
                suffixes=("_full", "_other"),
            )
            for metric in metrics:
                difference = (
                    paired[f"{metric}_full"].to_numpy(float)
                    - paired[f"{metric}_other"].to_numpy(float)
                )
                advantage = -difference if metric in lower_is_better else difference
                output.append(
                    {
                        "regime": regime,
                        "horizon": int(horizon),
                        "gamma": float(gamma),
                        "contrast": f"full_sperl_minus_{comparator}",
                        "metric": metric,
                        "pair_count": int(len(advantage)),
                        "paired_mean_advantage": float(np.mean(advantage)),
                        "win_rate": float(np.mean(advantage > 0.0)),
                        "tie_rate": float(np.mean(advantage == 0.0)),
                    }
                )
    return output


def _paired_statistics(rows):
    frame = pd.DataFrame(rows)
    frame = frame[(frame.selector_mode == "selector_on") & (frame.gamma > 0)]
    metric_specs = (
        ("mean_variance_objective", "objective_statistic", "within_policy_mean_variance", "maximize"),
        ("cost_aware_pnl", "terminal_outcome", "arithmetic_mean", "maximize"),
        ("inventory_variance", "inventory_variance", "arithmetic_mean", "minimize"),
        ("mean_absolute_inventory", "mean_absolute_inventory", "arithmetic_mean", "minimize"),
        ("terminal_liquidation_cost", "terminal_liquidation_cost", "arithmetic_mean", "minimize"),
    )
    output = []
    for (regime, horizon, gamma), group in frame.groupby(
        ["regime", "horizon", "gamma"], sort=True
    ):
        for comparator in ("sperl_f_only", "matched_ac"):
            for metric, column, estimator, direction in metric_specs:
                left, right = paired_matrices(
                    group,
                    lhs_method="full_sperl",
                    rhs_method=comparator,
                    value_column=column,
                )
                output.append(
                    {
                        "regime": regime,
                        "horizon": int(horizon),
                        "gamma": float(gamma),
                        "selector_mode": "selector_on",
                        "metric": metric,
                        "contrast": f"full_sperl_minus_{comparator}",
                        "estimator": estimator,
                        **paired_summary(
                            left,
                            right,
                            gamma=float(gamma),
                            estimator=estimator,
                            direction=direction,
                        ),
                    }
                )
    return output


def _objective_multiplicity(rows):
    output = [
        dict(row) for row in rows if row["metric"] == "mean_variance_objective"
    ]
    count = len(output)
    if count == 0:
        return output
    p_values = np.asarray([row["p_value"] for row in output], dtype=np.float64)
    order = np.argsort(p_values, kind="stable")
    holm = np.empty(count, dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * p_values[index]))
        holm[index] = running
    benjamini_hochberg = np.empty(count, dtype=np.float64)
    running = 1.0
    for rank in range(count - 1, -1, -1):
        index = order[rank]
        running = min(running, min(1.0, count * p_values[index] / (rank + 1)))
        benjamini_hochberg[index] = running
    for index, row in enumerate(output):
        row["multiplicity_family_size"] = count
        row["holm_adjusted_p_value"] = float(holm[index])
        row["benjamini_hochberg_q_value"] = float(benjamini_hochberg[index])
    return output


def _training_summary(rows, iterations):
    frame = pd.DataFrame(rows)
    output = []
    for keys, group in frame.groupby(["regime", "horizon", "gamma", "method", "policy_seed"], sort=True):
        output.append(
            {
                "regime": keys[0], "horizon": int(keys[1]), "gamma": float(keys[2]),
                "method": keys[3], "policy_seed": int(keys[4]),
                "distinct_checkpoints": int(group.policy_signature.nunique()),
                "expected_checkpoints": iterations, "nan_inf_count": int(group.nan_inf_count.sum()),
                "action_support_violation_count": int(group.action_support_violation_count.sum()),
                "lifecycle_violation_count": int(group.lifecycle_violation_count.sum()),
                "actor_update_norm": float(group.actor_update_norm.mean()),
                "projection_loss": float(group.projection_loss.mean()),
                "critic_coefficient_maximum": float(group.critic_coefficient_maximum.max()),
            }
        )
    return output


def _gamma_zero(test_batches, config):
    output = []
    for horizon in config.horizons:
        for comparator in ("sperl_f_only", "matched_ac"):
            left_objectives, right_objectives = [], []
            left_pnl, right_pnl, agreements = [], [], []
            for seed in config.policy_seeds:
                left = test_batches[(horizon, 0.0, "full_sperl", seed, "selector_on")]
                right = test_batches[(horizon, 0.0, comparator, seed, "selector_on")]
                left_objectives.extend(left.objective_statistic)
                right_objectives.extend(right.objective_statistic)
                left_pnl.extend(left.terminal_outcome)
                right_pnl.extend(right.terminal_outcome)
                agreements.append(np.mean((left.effective_actions == right.effective_actions) & (left.market_actions[:, :, None] == right.market_actions[:, :, None])))
            output.append(
                {
                    "regime": config.regime.name, "horizon": horizon,
                    "contrast": f"full_sperl_minus_{comparator}",
                    "objective_difference": float(
                        np.mean(left_objectives) - np.mean(right_objectives)
                    ),
                    "pnl_difference": float(np.mean(left_pnl) - np.mean(right_pnl)),
                    "effective_action_agreement": float(np.mean(agreements)),
                }
            )
    return output


def _selector_effects(test_batches, config):
    output = []
    for horizon in config.horizons:
        horizon_config = config.for_horizon(horizon)
        for gamma in config.gamma_values:
            for method in config.learned_methods:
                on_objective, off_objective = [], []
                on_pnl, off_pnl, agreement = [], [], []
                for seed in config.policy_seeds:
                    left = test_batches[(horizon, gamma, method, seed, "selector_on")]
                    right = test_batches[(horizon, gamma, method, seed, "selector_off")]
                    on_objective.extend(left.objective_statistic)
                    off_objective.extend(right.objective_statistic)
                    on_pnl.extend(left.terminal_outcome)
                    off_pnl.extend(right.terminal_outcome)
                    agreement.append(np.mean((left.effective_actions == right.effective_actions) & (left.market_actions[:, :, None] == right.market_actions[:, :, None])))
                on_objective = np.asarray(on_objective)
                off_objective = np.asarray(off_objective)
                output.append(
                    {
                        "regime": config.regime.name, "horizon": horizon, "gamma": gamma, "method": method,
                        "objective_difference": float(
                            np.mean(on_objective)
                            - 0.5 * gamma * np.var(on_objective)
                            - np.mean(off_objective)
                            + 0.5 * gamma * np.var(off_objective)
                        ),
                        "pnl_difference": float(np.mean(on_pnl) - np.mean(off_pnl)),
                        "effective_action_agreement": float(np.mean(agreement)),
                    }
                )
    return output


def _selection_distribution(validation_summaries):
    output = []
    frame = pd.DataFrame(validation_summaries)
    for keys, group in frame.groupby(
        ["regime", "horizon", "gamma", "method", "selected_iteration"],
        sort=True,
    ):
        output.append(
            {
                "regime": keys[0],
                "horizon": int(keys[1]),
                "gamma": float(keys[2]),
                "method": keys[3],
                "selected_iteration": int(keys[4]),
                "count": len(group),
            }
        )
    return output


def _build_unit(task):
    (
        config,
        output_root,
        cache_root,
        source_sha,
        horizon,
        gamma,
        method,
        policy_seed,
    ) = task
    horizon_config = config.for_horizon(horizon)
    writer = AlignedResultWriter(Path(output_root), cache_root=Path(cache_root))
    checkpoints, updates = train_aligned_unit(
        method=method,
        gamma=gamma,
        horizon=horizon,
        policy_seed=policy_seed,
        config=horizon_config,
        initial_theta=None,
    )
    candidates, _batches, outcomes, objective_statistics, signatures, market_signatures = _validation(
        checkpoints,
        method=method,
        gamma=gamma,
        horizon=horizon,
        policy_seed=policy_seed,
        config=horizon_config,
    )
    writer.write_checkpoints(horizon, gamma, method, policy_seed, checkpoints)
    writer.write_validation(
        horizon,
        gamma,
        method,
        policy_seed,
        outcomes,
        objective_statistics,
        signatures,
        market_signatures,
    )
    writer.write_unit(
        horizon,
        gamma,
        method,
        policy_seed,
        {
            "schema": "sperl_mbt_aligned_unit_v3",
            "data_config_sha256": aligned_unit_config_sha256(
                config, horizon, gamma, method, policy_seed
            ),
            "data_source_sha256": source_sha,
            "train_updates": updates,
            "validation_candidates": candidates,
        },
    )
    return horizon, gamma, method, policy_seed


def run_aligned_experiment(
    config: AlignedExperimentConfig,
    output_root: Path,
    config_path: Path,
    cache_root: Path | None = None,
    workers: int = 1,
    validation_only: bool = False,
):
    writer = AlignedResultWriter(output_root, cache_root=cache_root)
    source_sha = aligned_source_sha256()
    train_rows, validation_rows, validation_summaries, test_rows = [], [], [], []
    selected, test_batches = {}, {}
    specs = [
        (horizon, gamma, method, policy_seed)
        for horizon in config.horizons
        for gamma in config.gamma_values
        for method in config.learned_methods
        for policy_seed in config.policy_seeds
    ]
    missing = []
    for horizon, gamma, method, policy_seed in specs:
        checkpoint_path, validation_path, unit_path = writer.paths(
            horizon, gamma, method, policy_seed
        )
        resumable = False
        if checkpoint_path.exists() and validation_path.exists() and unit_path.exists():
            record = writer.read_unit(horizon, gamma, method, policy_seed)
            resumable = (
                record.get("data_config_sha256")
                == aligned_unit_config_sha256(
                    config, horizon, gamma, method, policy_seed
                )
                and record.get("data_source_sha256") == source_sha
            )
        if not resumable:
            missing.append((horizon, gamma, method, policy_seed))
    tasks = [
        (
            config,
            str(output_root),
            str(cache_root if cache_root is not None else output_root / "units"),
            source_sha,
            horizon,
            gamma,
            method,
            policy_seed,
        )
        for horizon, gamma, method, policy_seed in missing
    ]
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        for task in tasks:
            result = _build_unit(task)
            print(json.dumps({"horizon": result[0], "gamma": result[1], "method": result[2], "policy_seed": result[3], "resumed": False}), flush=True)
    elif tasks:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_build_unit, task) for task in tasks]
            for future in as_completed(futures):
                result = future.result()
                print(json.dumps({"horizon": result[0], "gamma": result[1], "method": result[2], "policy_seed": result[3], "resumed": False}), flush=True)
    for horizon in config.horizons:
        horizon_config = config.for_horizon(horizon)
        for gamma in config.gamma_values:
            for method in config.learned_methods:
                for policy_seed in config.policy_seeds:
                    record = writer.read_unit(horizon, gamma, method, policy_seed)
                    checkpoints = writer.load_checkpoints(
                        horizon, gamma, method, policy_seed, horizon_config
                    )
                    updates = record["train_updates"]
                    candidates = record["validation_candidates"]
                    for row in candidates:
                        row["selected"] = 0
                    selected_index = _select(candidates, config)
                    candidates[selected_index]["selected"] = 1
                    summary = {
                        "regime": config.regime.name, "horizon": horizon, "gamma": gamma,
                        "method": method, "policy_seed": policy_seed,
                        "selected_iteration": checkpoints[selected_index].iteration,
                        "selected_checkpoint_executable_residual_p95": candidates[selected_index]["executable_residual_p95"],
                        "selected_checkpoint_local_residual_p95": candidates[selected_index]["local_residual_p95"],
                        "selected_checkpoint_objective": candidates[selected_index]["mean_variance_objective"],
                        "selected_vs_final_objective_difference": candidates[selected_index]["mean_variance_objective"] - candidates[-1]["mean_variance_objective"],
                    }
                    selected[(horizon, gamma, method, policy_seed)] = (checkpoints[selected_index], checkpoints[-1])
                    train_rows.extend(updates)
                    validation_rows.extend(candidates)
                    validation_summaries.append(summary)
                    if (horizon, gamma, method, policy_seed) not in missing:
                        print(json.dumps({"regime": config.regime.name, "horizon": horizon, "gamma": gamma, "method": method, "policy_seed": policy_seed, "selected_iteration": checkpoints[selected_index].iteration, "resumed": True}), flush=True)

    distribution = _selection_distribution(validation_summaries)
    if validation_only:
        output_rows = {
            "train_updates.csv": train_rows,
            "train_summary.csv": _training_summary(train_rows, config.iterations),
            "validation_candidates.csv": validation_rows,
            "validation_summary.csv": validation_summaries,
            "selected_iteration_distribution.csv": distribution,
        }
        for name, rows in output_rows.items():
            writer.write_csv(name, rows)
        return {
            "training_unit_count": config.training_unit_count,
            "validation_candidate_count": config.training_unit_count * config.iterations,
        }

    for horizon in config.horizons:
        horizon_config = config.for_horizon(horizon)
        for gamma in config.gamma_values:
            for method in ("fixed", "heuristic", "avellaneda_stoikov"):
                policy = aligned_baseline_policy(method, horizon=horizon, gamma=gamma, config=horizon_config)
                validation = rollout_aligned_policy(policy, horizon=horizon, seeds=config.validation_scenario_seeds, config=horizon_config)
                states, actions, steps, outcomes = validation.flat_transitions()
                critic = fit_aligned_critics(states, actions, steps, outcomes, horizon=horizon, gamma=gamma, config=horizon_config)
                batch = rollout_aligned_policy(policy, horizon=horizon, seeds=config.test_scenario_seeds, config=horizon_config)
                test_rows.extend(_episode_rows(batch, method=method, gamma=gamma, horizon=horizon, policy_seed=-1, selector_mode="selector_on", selected_iteration=-1, policy=policy, critic=critic, config=horizon_config))
            for method in config.learned_methods:
                for policy_seed in config.policy_seeds:
                    for selector_mode, checkpoint in zip(("selector_on", "selector_off"), selected[(horizon, gamma, method, policy_seed)]):
                        policy = checkpoint.policy(horizon, horizon_config)
                        batch = rollout_aligned_policy(policy, horizon=horizon, seeds=config.test_scenario_seeds, config=horizon_config)
                        test_batches[(horizon, gamma, method, policy_seed, selector_mode)] = batch
                        test_rows.extend(_episode_rows(batch, method=method, gamma=gamma, horizon=horizon, policy_seed=policy_seed, selector_mode=selector_mode, selected_iteration=checkpoint.iteration, policy=policy, critic=checkpoint.critic, config=horizon_config))

    paired_statistics = _paired_statistics(test_rows)
    output_rows = {
        "train_updates.csv": train_rows,
        "train_summary.csv": _training_summary(train_rows, config.iterations),
        "validation_candidates.csv": validation_rows,
        "validation_summary.csv": validation_summaries,
        "selected_iteration_distribution.csv": distribution,
        "test_runs.csv": test_rows,
        "test_metrics.csv": _test_metrics(test_rows),
        "learned_policy_seed_metrics.csv": _learned_policy_metrics(test_rows),
        "learned_method_separation.csv": _learned_method_separation(test_rows),
        "paired_statistics.csv": paired_statistics,
        "paired_objective_multiplicity.csv": _objective_multiplicity(
            paired_statistics
        ),
        "gamma0_equivalence.csv": _gamma_zero(test_batches, config),
        "selector_effects.csv": _selector_effects(test_batches, config),
    }
    for name, rows in output_rows.items():
        writer.write_csv(name, rows)
    return {
        "training_unit_count": config.training_unit_count,
        "validation_candidate_count": config.training_unit_count * config.iterations,
    }
