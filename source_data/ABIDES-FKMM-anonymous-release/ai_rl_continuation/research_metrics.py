"""Tie-aware learning metrics and paired clustered inference."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from abides_fkmm.action_contract import valid_action_mask


STATE_KEYS = (
    "split",
    "market_profile",
    "scenario_seed",
    "decision_index",
    "rollout_horizon",
)


def state_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(row.get(key) for key in STATE_KEYS)


def group_action_rows(
    rows: Iterable[Mapping[str, Any]],
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[state_key(row)].append(dict(row))
    return dict(grouped)


def _best_set(
    actions: np.ndarray,
    values: np.ndarray,
    *,
    tolerance: float,
) -> tuple[int, ...]:
    maximum = float(np.max(values))
    return tuple(
        sorted(
            int(action)
            for action, value in zip(actions, values)
            if maximum - float(value) <= float(tolerance)
        )
    )


def margin_thresholds(
    rows: Sequence[Mapping[str, Any]],
    *,
    exact_tolerance: float,
) -> dict[str, float]:
    margins: list[float] = []
    for state_rows in group_action_rows(rows).values():
        valid = [row for row in state_rows if bool(row.get("action_valid", True))]
        values = np.sort(
            np.asarray([float(row["target_value"]) for row in valid], dtype=float)
        )[::-1]
        if len(values) > 1:
            margin = float(values[0] - values[1])
            if margin > float(exact_tolerance):
                margins.append(margin)
    if not margins:
        return {"low_high_boundary": 0.0, "high_boundary": 0.0}
    return {
        "low_high_boundary": float(np.quantile(margins, 1.0 / 3.0)),
        "high_boundary": float(np.quantile(margins, 2.0 / 3.0)),
    }


def _margin_stratum(
    margin: float,
    thresholds: Mapping[str, float],
    *,
    exact_tolerance: float,
) -> str:
    if margin <= float(exact_tolerance):
        return "tie"
    if margin <= float(thresholds["low_high_boundary"]):
        return "low_margin"
    if margin <= float(thresholds["high_boundary"]):
        return "medium_margin"
    return "high_margin"


def _random_top_k_membership(action_count: int, best_count: int, k: int) -> float:
    n = int(action_count)
    m = int(best_count)
    k = min(int(k), n)
    if m <= 0 or n <= 0:
        return math.nan
    if k > n - m:
        return 1.0
    return float(1.0 - math.comb(n - m, k) / math.comb(n, k))


def evaluate_action_quality(
    agent: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    exact_tolerance: float,
    epsilon_tolerance: float,
    thresholds: Mapping[str, float] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate predictions without collapsing tied target optima."""

    grouped = group_action_rows(rows)
    if thresholds is None:
        thresholds = margin_thresholds(rows, exact_tolerance=exact_tolerance)
    state_metrics: list[dict[str, Any]] = []
    prediction_errors: list[float] = []
    for key, state_rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        ordered = sorted(state_rows, key=lambda row: int(row["candidate_action"]))
        observation = ordered[0]["observation"]
        mask = valid_action_mask(observation)
        valid_rows = [
            row
            for row in ordered
            if bool(row.get("action_valid", True))
            and bool(mask[int(row["candidate_action"])])
        ]
        actions = np.asarray(
            [int(row["candidate_action"]) for row in valid_rows], dtype=int
        )
        targets = np.asarray(
            [float(row["target_value"]) for row in valid_rows], dtype=float
        )
        predicted_all = np.asarray(agent.q_values(observation), dtype=float)
        predicted = predicted_all[actions]
        state_errors = predicted - targets
        prediction_errors.extend(state_errors.tolist())
        target_best = _best_set(
            actions, targets, tolerance=float(exact_tolerance)
        )
        epsilon_best = _best_set(
            actions, targets, tolerance=float(epsilon_tolerance)
        )
        predicted_order = actions[np.argsort(predicted)[::-1]]
        predicted_action = int(predicted_order[0])
        selected_value = float(
            targets[int(np.flatnonzero(actions == predicted_action)[0])]
        )
        target_ordered = np.sort(targets)[::-1]
        margin = (
            float(target_ordered[0] - target_ordered[1])
            if len(target_ordered) > 1
            else math.inf
        )
        exact_argmax_action = int(actions[int(np.argmax(targets))])
        row = {
            **dict(zip(STATE_KEYS, key)),
            "valid_action_count": len(actions),
            "target_optimal_action_set": list(target_best),
            "epsilon_optimal_action_set": list(epsilon_best),
            "target_optimal_action_set_size": len(target_best),
            "epsilon_optimal_action_set_size": len(epsilon_best),
            "unique_optimum": len(target_best) == 1,
            "tie": len(target_best) > 1,
            "all_valid_actions_tied": len(target_best) == len(actions),
            "predicted_action": predicted_action,
            "legacy_exact_argmax_action": exact_argmax_action,
            "legacy_exact_argmax_agreement": predicted_action
            == exact_argmax_action,
            "unique_optimum_agreement": (
                predicted_action == target_best[0] if len(target_best) == 1 else None
            ),
            "best_set_membership": predicted_action in target_best,
            "epsilon_best_set_membership": predicted_action in epsilon_best,
            "top_3_contains_optimal": bool(
                set(int(value) for value in predicted_order[:3]).intersection(
                    target_best
                )
            ),
            "top_3_contains_epsilon_optimal": bool(
                set(int(value) for value in predicted_order[:3]).intersection(
                    epsilon_best
                )
            ),
            "regret": float(np.max(targets) - selected_value),
            "state_target_mae": float(np.mean(np.abs(state_errors))),
            "state_target_rmse": float(np.sqrt(np.mean(state_errors**2))),
            "top_two_target_margin": margin,
            "margin_stratum": _margin_stratum(
                margin,
                thresholds,
                exact_tolerance=exact_tolerance,
            ),
            "random_exact_argmax_baseline": 1.0 / len(actions),
            "random_best_set_membership_baseline": len(target_best) / len(actions),
            "random_epsilon_best_set_membership_baseline": len(epsilon_best)
            / len(actions),
            "random_top_3_contains_optimal_baseline": _random_top_k_membership(
                len(actions), len(target_best), 3
            ),
        }
        state_metrics.append(row)

    errors = np.asarray(prediction_errors, dtype=float)
    summary = summarize_action_quality(state_metrics)
    summary.update(
        {
            "row_count": int(len(errors)),
            "state_count": len(state_metrics),
            "target_mae": float(np.mean(np.abs(errors))),
            "target_rmse": float(np.sqrt(np.mean(errors**2))),
            "exact_optimality_tolerance": float(exact_tolerance),
            "epsilon_optimality_tolerance": float(epsilon_tolerance),
            **{f"margin_{key}": float(value) for key, value in thresholds.items()},
        }
    )
    strata = []
    for stratum in ("tie", "low_margin", "medium_margin", "high_margin"):
        selected = [
            row for row in state_metrics if row["margin_stratum"] == stratum
        ]
        if selected:
            strata.append(
                {
                    "margin_stratum": stratum,
                    **summarize_action_quality(selected),
                }
            )
    return summary, state_metrics, strata


def summarize_action_quality(
    state_metrics: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not state_metrics:
        return {"state_count": 0}
    unique = [
        row for row in state_metrics if bool(row.get("unique_optimum", False))
    ]
    regrets = np.asarray([float(row["regret"]) for row in state_metrics])

    def mean_bool(key: str, selected: Sequence[Mapping[str, Any]]) -> float:
        return float(np.mean([bool(row[key]) for row in selected])) if selected else math.nan

    return {
        "state_count": len(state_metrics),
        "unique_optimum_state_count": len(unique),
        "tied_state_count": sum(bool(row["tie"]) for row in state_metrics),
        "tie_rate": mean_bool("tie", state_metrics),
        "all_valid_actions_tie_rate": mean_bool(
            "all_valid_actions_tied", state_metrics
        ),
        "legacy_exact_argmax_agreement_rate": mean_bool(
            "legacy_exact_argmax_agreement", state_metrics
        ),
        "unique_optimum_agreement_rate": mean_bool(
            "unique_optimum_agreement", unique
        ),
        "best_set_membership_rate": mean_bool(
            "best_set_membership", state_metrics
        ),
        "epsilon_best_set_membership_rate": mean_bool(
            "epsilon_best_set_membership", state_metrics
        ),
        "top_3_contains_optimal_rate": mean_bool(
            "top_3_contains_optimal", state_metrics
        ),
        "top_3_contains_epsilon_optimal_rate": mean_bool(
            "top_3_contains_epsilon_optimal", state_metrics
        ),
        "mean_regret": float(np.mean(regrets)),
        "median_regret": float(np.median(regrets)),
        "p90_regret": float(np.quantile(regrets, 0.90)),
        "maximum_regret": float(np.max(regrets)),
        "random_exact_argmax_baseline": float(
            np.mean(
                [float(row["random_exact_argmax_baseline"]) for row in state_metrics]
            )
        ),
        "random_best_set_membership_baseline": float(
            np.mean(
                [
                    float(row["random_best_set_membership_baseline"])
                    for row in state_metrics
                ]
            )
        ),
        "random_epsilon_best_set_membership_baseline": float(
            np.mean(
                [
                    float(row["random_epsilon_best_set_membership_baseline"])
                    for row in state_metrics
                ]
            )
        ),
        "random_top_3_contains_optimal_baseline": float(
            np.mean(
                [
                    float(row["random_top_3_contains_optimal_baseline"])
                    for row in state_metrics
                ]
            )
        ),
    }


def compare_optimal_action_sets(
    full_rows: Sequence[Mapping[str, Any]],
    tail_rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float,
) -> dict[str, Any]:
    def sets(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[Any, ...], tuple[int, ...]]:
        output: dict[tuple[Any, ...], tuple[int, ...]] = {}
        for key, state_rows in group_action_rows(rows).items():
            valid = [
                row for row in state_rows if bool(row.get("action_valid", True))
            ]
            actions = np.asarray(
                [int(row["candidate_action"]) for row in valid], dtype=int
            )
            values = np.asarray(
                [float(row["target_value"]) for row in valid], dtype=float
            )
            output[key] = _best_set(actions, values, tolerance=tolerance)
        return output

    full = sets(full_rows)
    tail = sets(tail_rows)
    if set(full) != set(tail):
        raise ValueError("full/tail state keys differ")
    equal = sum(full[key] == tail[key] for key in full)
    return {
        "state_count": len(full),
        "equal_count": int(equal),
        "equality_rate": float(equal / max(1, len(full))),
        "tolerance": float(tolerance),
    }


def paired_hierarchical_policy_bootstrap(
    run_rows: Sequence[Mapping[str, Any]],
    *,
    comparator_method: str,
    resamples: int,
    noninferiority_margin: float,
    seed: int = 20260727,
) -> list[dict[str, Any]]:
    """Paired scenario-cluster bootstrap of policy objective differences.

    Learned methods are paired by scenario and training seed.  Methods without
    a training seed (analytic policies and the online selector) are paired to
    the comparator's scenario-level mean across training seeds.
    """

    rows = [dict(row) for row in run_rows]
    profiles = sorted({str(row["market_profile"]) for row in rows})
    output: list[dict[str, Any]] = []
    rng = np.random.RandomState(int(seed))
    for profile in profiles:
        profile_rows = [
            row for row in rows if str(row["market_profile"]) == profile
        ]
        comparator_rows = [
            row
            for row in profile_rows
            if str(row["method"]) == comparator_method
        ]
        comparator_by_pair = {
            (int(row["scenario_seed"]), int(row["training_seed"])): float(
                row["canonical_objective"]
            )
            for row in comparator_rows
        }
        comparator_by_scenario: dict[int, float] = {}
        for scenario in sorted({key[0] for key in comparator_by_pair}):
            comparator_by_scenario[scenario] = float(
                np.mean(
                    [
                        value
                        for (candidate, _seed), value in comparator_by_pair.items()
                        if candidate == scenario
                    ]
                )
            )
        methods = sorted(
            {
                str(row["method"])
                for row in profile_rows
                if str(row["method"]) != comparator_method
            }
        )
        for method in methods:
            method_rows = [
                row for row in profile_rows if str(row["method"]) == method
            ]
            by_scenario: dict[int, list[float]] = defaultdict(list)
            for row in method_rows:
                scenario = int(row["scenario_seed"])
                training_seed = int(row["training_seed"])
                if (scenario, training_seed) in comparator_by_pair:
                    comparator = comparator_by_pair[(scenario, training_seed)]
                elif scenario in comparator_by_scenario:
                    comparator = comparator_by_scenario[scenario]
                else:
                    continue
                by_scenario[scenario].append(
                    float(row["canonical_objective"]) - comparator
                )
            scenarios = sorted(by_scenario)
            if not scenarios:
                continue
            observed = np.asarray(
                [value for scenario in scenarios for value in by_scenario[scenario]],
                dtype=float,
            )
            # Matrix form of the same two-level bootstrap: resample the
            # training-seed values within each scenario, then resample scenario
            # clusters.  This removes 5,000 Python nested loops per contrast.
            scenario_bootstrap = np.empty(
                (int(resamples), len(scenarios)), dtype=float
            )
            for column, scenario in enumerate(scenarios):
                values = np.asarray(by_scenario[scenario], dtype=float)
                indices = rng.randint(
                    0,
                    len(values),
                    size=(int(resamples), len(values)),
                )
                scenario_bootstrap[:, column] = np.mean(
                    values[indices], axis=1
                )
            scenario_indices = rng.randint(
                0,
                len(scenarios),
                size=(int(resamples), len(scenarios)),
            )
            bootstrap = np.mean(
                np.take_along_axis(
                    scenario_bootstrap, scenario_indices, axis=1
                ),
                axis=1,
            )
            lower = float(np.quantile(bootstrap, 0.025))
            upper = float(np.quantile(bootstrap, 0.975))
            output.append(
                {
                    "method": method,
                    "comparator_method": comparator_method,
                    "market_profile": profile,
                    "scenario_cluster_count": len(scenarios),
                    "paired_observation_count": len(observed),
                    "mean_paired_objective_difference": float(np.mean(observed)),
                    "median_paired_objective_difference": float(
                        np.median(observed)
                    ),
                    "paired_difference_ci95_low": lower,
                    "paired_difference_ci95_high": upper,
                    "noninferiority_margin": float(noninferiority_margin),
                    "noninferiority_pass": lower
                    > -float(noninferiority_margin),
                    "superiority_pass": lower > 0.0,
                    "bootstrap_resamples": int(resamples),
                    "resampling_unit": "scenario_cluster_then_training_seed",
                }
            )
    return output


def cluster_bootstrap_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_keys: Sequence[str],
    cluster_key: str,
    metric_keys: Sequence[str],
    resamples: int,
    seed: int = 20260728,
) -> list[dict[str, Any]]:
    rng = np.random.RandomState(int(seed))
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in group_keys)].append(dict(row))
    output: list[dict[str, Any]] = []
    for group, group_rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        clusters: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for row in group_rows:
            clusters[row[cluster_key]].append(row)
        cluster_ids = sorted(clusters, key=str)
        summary = dict(zip(group_keys, group))
        summary["cluster_count"] = len(cluster_ids)
        summary["row_count"] = len(group_rows)
        summary["bootstrap_resamples"] = int(resamples)
        summary["resampling_unit"] = str(cluster_key)
        for metric in metric_keys:
            values = np.asarray([float(row[metric]) for row in group_rows])
            cluster_means = np.asarray(
                [
                    np.mean(
                        [float(row[metric]) for row in clusters[cluster]]
                    )
                    for cluster in cluster_ids
                ],
                dtype=float,
            )
            cluster_counts = np.asarray(
                [len(clusters[cluster]) for cluster in cluster_ids],
                dtype=float,
            )
            selected = rng.randint(
                0,
                len(cluster_ids),
                size=(int(resamples), len(cluster_ids)),
            )
            estimates = np.sum(
                cluster_means[selected] * cluster_counts[selected], axis=1
            ) / np.sum(cluster_counts[selected], axis=1)
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_median"] = float(np.median(values))
            summary[f"{metric}_iqr"] = float(
                np.quantile(values, 0.75) - np.quantile(values, 0.25)
            )
            summary[f"{metric}_ci95_low"] = float(
                np.quantile(estimates, 0.025)
            )
            summary[f"{metric}_ci95_high"] = float(
                np.quantile(estimates, 0.975)
            )
        output.append(summary)
    return output
