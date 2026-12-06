"""Fresh-confirmatory economic attribution and scenario-paired inference."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np


SIGNED_OBJECTIVE_COMPONENTS: tuple[tuple[str, str, float], ...] = (
    ("spread_capture", "decision_start_spread_capture_pnl", 1.0),
    ("post_fill_move", "post_fill_price_move_pnl", 1.0),
    ("inventory_mtm", "existing_inventory_mtm_pnl", 1.0),
    ("maker_rebate", "maker_rebate", 1.0),
    ("transaction_fee", "transaction_fee", -1.0),
    ("terminal_liquidation", "terminal_liquidation_cost", -1.0),
    ("inventory_penalty", "inventory_penalty", -1.0),
)


def signed_objective_components(row: Mapping[str, Any]) -> dict[str, float]:
    """Return signed contributions whose sum is the canonical objective."""

    return {
        name: multiplier * float(row[source])
        for name, source, multiplier in SIGNED_OBJECTIVE_COMPONENTS
    }


def reconstructed_canonical_objective(row: Mapping[str, Any]) -> float:
    return float(sum(signed_objective_components(row).values()))


def canonical_closure_epsilon(row: Mapping[str, Any]) -> float:
    return abs(
        float(row["canonical_objective"])
        - reconstructed_canonical_objective(row)
    )


def scenario_paired_component_bootstrap(
    episode_rows: Sequence[Mapping[str, Any]],
    *,
    comparator_method: str,
    reference_method: str = "Ordinary-DDQN",
    evaluation_splits: Sequence[str] = ("ID", "OOD", "sparse"),
    resamples: int = 10_000,
    seed: int = 20260812,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compare one planner trajectory with the per-scenario Ordinary seed mean.

    Scenario clusters are the only bootstrap observations.  Model-seed rows are
    averaged inside each scenario before any resampling, matching the locked
    fresh-confirmatory design.
    """

    if int(resamples) < 1:
        raise ValueError("resamples must be positive")
    component_names = [name for name, _source, _sign in SIGNED_OBJECTIVE_COMPONENTS]
    metric_names = component_names + ["canonical_objective"]
    grouped: dict[tuple[str, int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in episode_rows:
        grouped[
            (
                str(row["evaluation_split"]),
                int(row["scenario_seed"]),
                str(row["method"]),
            )
        ].append(row)

    scenario_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    maximum_point_closure = 0.0
    maximum_bootstrap_closure = 0.0
    for split_index, split in enumerate(evaluation_splits):
        scenarios = sorted(
            {
                int(row["scenario_seed"])
                for row in episode_rows
                if str(row["evaluation_split"]) == str(split)
            }
        )
        if not scenarios:
            raise ValueError(f"no scenarios for evaluation split {split}")
        delta_matrix = np.zeros((len(scenarios), len(metric_names)), dtype=float)
        for scenario_index, scenario_seed in enumerate(scenarios):
            reference = grouped[(str(split), int(scenario_seed), reference_method)]
            comparator = grouped[(str(split), int(scenario_seed), comparator_method)]
            if not reference:
                raise ValueError(
                    f"missing {reference_method} rows for {split}/{scenario_seed}"
                )
            if len(comparator) != 1:
                raise ValueError(
                    f"expected one {comparator_method} row for {split}/{scenario_seed}, "
                    f"found {len(comparator)}"
                )
            reference_values = [signed_objective_components(row) for row in reference]
            comparator_values = signed_objective_components(comparator[0])
            for metric_index, metric in enumerate(metric_names):
                if metric == "canonical_objective":
                    reference_mean = float(
                        np.mean([float(row[metric]) for row in reference])
                    )
                    comparator_value = float(comparator[0][metric])
                    source_field = metric
                    multiplier = 1.0
                else:
                    reference_mean = float(
                        np.mean([values[metric] for values in reference_values])
                    )
                    comparator_value = float(comparator_values[metric])
                    _name, source_field, multiplier = next(
                        item for item in SIGNED_OBJECTIVE_COMPONENTS if item[0] == metric
                    )
                difference = comparator_value - reference_mean
                delta_matrix[scenario_index, metric_index] = difference
                scenario_rows.append(
                    {
                        "evaluation_split": str(split),
                        "scenario_seed": int(scenario_seed),
                        "component": metric,
                        "source_field": source_field,
                        "sign_multiplier": multiplier,
                        "comparator_method": comparator_method,
                        "reference_method": reference_method,
                        "comparator_run_count": len(comparator),
                        "reference_model_seed_count": len(reference),
                        "comparator_value": comparator_value,
                        "reference_seed_mean": reference_mean,
                        "paired_difference": difference,
                    }
                )
        component_sum = np.sum(delta_matrix[:, : len(component_names)], axis=1)
        canonical_delta = delta_matrix[:, -1]
        point_closure = float(np.max(np.abs(canonical_delta - component_sum)))
        maximum_point_closure = max(maximum_point_closure, point_closure)

        rng = np.random.RandomState(int(seed) + split_index)
        indices = rng.randint(
            0, len(scenarios), size=(int(resamples), len(scenarios))
        )
        bootstrap_means = np.mean(delta_matrix[indices], axis=1)
        bootstrap_component_sum = np.sum(
            bootstrap_means[:, : len(component_names)], axis=1
        )
        bootstrap_canonical = bootstrap_means[:, -1]
        bootstrap_closure = float(
            np.max(np.abs(bootstrap_canonical - bootstrap_component_sum))
        )
        maximum_bootstrap_closure = max(
            maximum_bootstrap_closure, bootstrap_closure
        )
        for metric_index, metric in enumerate(metric_names):
            deltas = delta_matrix[:, metric_index]
            draws = bootstrap_means[:, metric_index]
            summary_rows.append(
                {
                    "evaluation_split": str(split),
                    "component": metric,
                    "comparator_method": comparator_method,
                    "reference_method": reference_method,
                    "scenario_cluster_count": len(scenarios),
                    "reference_models_per_scenario": int(
                        min(
                            len(grouped[(str(split), seed_value, reference_method)])
                            for seed_value in scenarios
                        )
                    ),
                    "comparator_runs_per_scenario": 1,
                    "mean_paired_difference": float(np.mean(deltas)),
                    "median_paired_difference": float(np.median(deltas)),
                    "paired_difference_ci95_low": float(np.quantile(draws, 0.025)),
                    "paired_difference_ci95_high": float(np.quantile(draws, 0.975)),
                    "positive_scenario_count": int(np.sum(deltas > 0.0)),
                    "negative_scenario_count": int(np.sum(deltas < 0.0)),
                    "zero_scenario_count": int(np.sum(deltas == 0.0)),
                    "minimum_paired_difference": float(np.min(deltas)),
                    "maximum_paired_difference": float(np.max(deltas)),
                    "positive_difference_supported": bool(
                        np.quantile(draws, 0.025) > 0.0
                    ),
                    "negative_difference_supported": bool(
                        np.quantile(draws, 0.975) < 0.0
                    ),
                    "bootstrap_resamples": int(resamples),
                    "bootstrap_seed": int(seed) + split_index,
                    "resampling_unit": "scenario_cluster_after_reference_model_seed_mean",
                }
            )
    return (
        summary_rows,
        scenario_rows,
        {
            "maximum_scenario_component_closure_epsilon": maximum_point_closure,
            "maximum_bootstrap_draw_component_closure_epsilon": maximum_bootstrap_closure,
        },
    )
