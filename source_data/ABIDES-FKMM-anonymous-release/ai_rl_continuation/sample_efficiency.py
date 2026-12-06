"""Scenario-clustered dense-versus-logged sample-efficiency replication."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .config import AIRLConfig
from .fitters import train_ranked_fitted_q
from .research_metrics import evaluate_action_quality, margin_thresholds


def _logged_only(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in rows
        if int(row["candidate_action"]) == int(row["behavior_action"])
        and bool(row.get("action_valid", True))
    ]


def _scenario_subset(
    rows: Sequence[Mapping[str, Any]],
    *,
    fraction: float,
    draw: int,
) -> tuple[list[dict[str, Any]], tuple[int, ...]]:
    scenarios = sorted({int(row["scenario_seed"]) for row in rows})
    count = max(1, int(round(float(fraction) * len(scenarios))))
    rng = np.random.RandomState(29173 + 1009 * int(draw) + int(100 * fraction))
    selected = tuple(
        sorted(int(value) for value in rng.choice(scenarios, count, replace=False))
    )
    selected_set = set(selected)
    return (
        [dict(row) for row in rows if int(row["scenario_seed"]) in selected_set],
        selected,
    )


def _hierarchical_paired_bootstrap(
    state_rows: Sequence[Mapping[str, Any]],
    *,
    fraction: float,
    metric: str,
    resamples: int,
) -> dict[str, Any]:
    rows = [
        row
        for row in state_rows
        if float(row["training_fraction"]) == float(fraction)
    ]
    methods = {"dense_counterfactual", "logged_only"}
    if {str(row["method"]) for row in rows} != methods:
        raise ValueError("paired sample-efficiency bootstrap requires both methods")
    pairs = sorted(
        {
            (int(row["subset_draw"]), int(row["training_seed"]))
            for row in rows
        }
    )
    scenarios = sorted({int(row["scenario_seed"]) for row in rows})
    values: dict[tuple[int, int, int, str], list[float]] = {}
    for row in rows:
        key = (
            int(row["subset_draw"]),
            int(row["training_seed"]),
            int(row["scenario_seed"]),
            str(row["method"]),
        )
        values.setdefault(key, []).append(float(row[metric]))
    paired_differences: list[float] = []
    for draw, seed in pairs:
        dense = []
        logged = []
        for scenario in scenarios:
            dense.extend(values.get((draw, seed, scenario, "dense_counterfactual"), []))
            logged.extend(values.get((draw, seed, scenario, "logged_only"), []))
        paired_differences.append(float(np.mean(dense) - np.mean(logged)))
    rng = np.random.RandomState(83017 + int(round(100 * fraction)))
    difference_matrix = np.asarray(
        [
            [
                float(
                    np.mean(values[(draw, seed, scenario, "dense_counterfactual")])
                    - np.mean(values[(draw, seed, scenario, "logged_only")])
                )
                for scenario in scenarios
            ]
            for draw, seed in pairs
        ],
        dtype=float,
    )
    pair_indices = rng.randint(
        0, len(pairs), size=(int(resamples), len(pairs))
    )
    scenario_indices = rng.randint(
        0, len(scenarios), size=(int(resamples), len(scenarios))
    )
    bootstrap = np.mean(
        difference_matrix[
            pair_indices[:, :, None], scenario_indices[:, None, :]
        ],
        axis=(1, 2),
    )
    return {
        "training_fraction": float(fraction),
        "metric": str(metric),
        "contrast": "dense_counterfactual_minus_logged_only",
        "paired_subset_seed_count": len(pairs),
        "validation_scenario_cluster_count": len(scenarios),
        "point_difference": float(np.mean(paired_differences)),
        "ci_low": float(np.quantile(bootstrap, 0.025)),
        "ci_high": float(np.quantile(bootstrap, 0.975)),
        "probability_difference_gt_zero": float(np.mean(np.asarray(bootstrap) > 0.0)),
        "preferred_direction": (
            "higher" if metric in {"best_set_membership", "top_3_contains_optimal"} else "lower"
        ),
        "probability_dense_improves": float(
            np.mean(np.asarray(bootstrap) > 0.0)
            if metric in {"best_set_membership", "top_3_contains_optimal"}
            else np.mean(np.asarray(bootstrap) < 0.0)
        ),
        "bootstrap_resamples": int(resamples),
        "hierarchy": "subset_draw/model_seed_then_validation_scenario_cluster",
    }


def run_sample_efficiency_replication(
    config: AIRLConfig,
    training_rows: Sequence[Mapping[str, Any]],
    validation_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Run 3 fractions × 5 subsets × 5 seeds × 2 supervision modes."""

    fit_rows: list[dict[str, Any]] = []
    state_rows: list[dict[str, Any]] = []
    histories: list[dict[str, Any]] = []
    subset_manifest: list[dict[str, Any]] = []
    thresholds = margin_thresholds(
        training_rows, exact_tolerance=config.exact_optimality_tolerance
    )
    for fraction in config.sample_efficiency_fractions:
        for draw in range(config.sample_efficiency_subset_draws):
            dense, scenarios = _scenario_subset(
                training_rows, fraction=float(fraction), draw=draw
            )
            logged = _logged_only(dense)
            subset_manifest.append(
                {
                    "training_fraction": float(fraction),
                    "subset_draw": int(draw),
                    "scenario_seeds": list(scenarios),
                    "scenario_count": len(scenarios),
                    "dense_row_count": len(dense),
                    "logged_row_count": len(logged),
                    "cluster_unit": "scenario_seed",
                }
            )
            for training_seed in config.rl_training_seeds:
                for method, rows in (
                    ("dense_counterfactual", dense),
                    ("logged_only", logged),
                ):
                    agent, metadata, history = train_ranked_fitted_q(
                        config,
                        rows,
                        validation_rows,
                        training_seed=int(training_seed),
                        kind=(
                            f"sample_efficiency_{method}_fraction_{fraction:g}_"
                            f"draw_{draw}"
                        ),
                    )
                    summary, states, strata = evaluate_action_quality(
                        agent,
                        validation_rows,
                        exact_tolerance=config.exact_optimality_tolerance,
                        epsilon_tolerance=config.epsilon_optimality_tolerance,
                        thresholds=thresholds,
                    )
                    fit_rows.append(
                        {
                            "training_fraction": float(fraction),
                            "subset_draw": int(draw),
                            "training_seed": int(training_seed),
                            "method": method,
                            "training_scenario_count": len(scenarios),
                            "training_row_count": len(rows),
                            "training_action_coverage": len(
                                {int(row["candidate_action"]) for row in rows}
                            ),
                            "elapsed_seconds": float(metadata["elapsed_seconds"]),
                            **summary,
                            "margin_strata": strata,
                        }
                    )
                    state_rows.extend(
                        {
                            **row,
                            "training_fraction": float(fraction),
                            "subset_draw": int(draw),
                            "training_seed": int(training_seed),
                            "method": method,
                        }
                        for row in states
                    )
                    histories.extend(
                        {
                            **row,
                            "training_fraction": float(fraction),
                            "subset_draw": int(draw),
                            "method": method,
                        }
                        for row in history
                    )
    expected = (
        len(config.sample_efficiency_fractions)
        * config.sample_efficiency_subset_draws
        * len(config.rl_training_seeds)
        * 2
    )
    if len(fit_rows) != expected:
        raise RuntimeError(
            f"sample-efficiency fit count {len(fit_rows)} != expected {expected}"
        )
    bootstrap_rows = [
        _hierarchical_paired_bootstrap(
            state_rows,
            fraction=float(fraction),
            metric=metric,
            resamples=config.bootstrap_resamples,
        )
        for fraction in config.sample_efficiency_fractions
        for metric in (
            "best_set_membership",
            "top_3_contains_optimal",
            "regret",
            "state_target_mae",
        )
    ]
    return {
        "fit_rows": fit_rows,
        "state_rows": state_rows,
        "histories": histories,
        "subset_manifest": subset_manifest,
        "bootstrap_rows": bootstrap_rows,
        "fit_count": len(fit_rows),
        "expected_fit_count": expected,
    }
