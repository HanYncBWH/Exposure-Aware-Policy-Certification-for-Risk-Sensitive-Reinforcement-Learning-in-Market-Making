"""Scenario-cluster paired inference for matched online-planner controls."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np


def scenario_paired_policy_bootstrap(
    policy_rows: Sequence[Mapping[str, Any]],
    *,
    comparator_method: str,
    reference_method: str,
    evaluation_splits: Sequence[str] = ("ID", "OOD", "sparse"),
    metric: str = "canonical_objective",
    resamples: int = 10_000,
    seed: int = 20260813,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Average within scenario/method, then bootstrap scenario differences only."""

    if int(resamples) < 1:
        raise ValueError("resamples must be positive")
    grouped: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for row in policy_rows:
        grouped[
            (
                str(row["evaluation_split"]),
                int(row["scenario_seed"]),
                str(row["method"]),
            )
        ].append(float(row[metric]))
    summaries: list[dict[str, Any]] = []
    scenarios_output: list[dict[str, Any]] = []
    for split_index, split in enumerate(evaluation_splits):
        scenarios = sorted(
            {
                scenario_seed
                for row_split, scenario_seed, method in grouped
                if row_split == str(split)
                and method in {comparator_method, reference_method}
            }
        )
        deltas: list[float] = []
        reference_counts: list[int] = []
        comparator_counts: list[int] = []
        for scenario_seed in scenarios:
            reference = grouped[(str(split), scenario_seed, reference_method)]
            comparator = grouped[(str(split), scenario_seed, comparator_method)]
            if not reference or not comparator:
                raise ValueError(
                    f"incomplete matched contrast for {split}/{scenario_seed}: "
                    f"{comparator_method}={len(comparator)}, "
                    f"{reference_method}={len(reference)}"
                )
            reference_mean = float(np.mean(reference))
            comparator_mean = float(np.mean(comparator))
            delta = comparator_mean - reference_mean
            deltas.append(delta)
            reference_counts.append(len(reference))
            comparator_counts.append(len(comparator))
            scenarios_output.append(
                {
                    "contrast": f"{comparator_method}_minus_{reference_method}",
                    "evaluation_split": str(split),
                    "scenario_seed": int(scenario_seed),
                    "metric": metric,
                    "comparator_method": comparator_method,
                    "reference_method": reference_method,
                    "comparator_run_count": len(comparator),
                    "reference_run_count": len(reference),
                    "comparator_value": comparator_mean,
                    "reference_value": reference_mean,
                    "paired_difference": delta,
                }
            )
        values = np.asarray(deltas, dtype=float)
        rng = np.random.RandomState(int(seed) + split_index)
        indices = rng.randint(
            0, len(values), size=(int(resamples), len(values))
        )
        draws = np.mean(values[indices], axis=1)
        lower = float(np.quantile(draws, 0.025))
        upper = float(np.quantile(draws, 0.975))
        summaries.append(
            {
                "contrast": f"{comparator_method}_minus_{reference_method}",
                "evaluation_split": str(split),
                "metric": metric,
                "comparator_method": comparator_method,
                "reference_method": reference_method,
                "scenario_cluster_count": len(values),
                "comparator_runs_per_scenario_min": min(comparator_counts),
                "comparator_runs_per_scenario_max": max(comparator_counts),
                "reference_runs_per_scenario_min": min(reference_counts),
                "reference_runs_per_scenario_max": max(reference_counts),
                "mean_paired_difference": float(np.mean(values)),
                "median_paired_difference": float(np.median(values)),
                "paired_difference_ci95_low": lower,
                "paired_difference_ci95_high": upper,
                "positive_scenario_count": int(np.sum(values > 0.0)),
                "negative_scenario_count": int(np.sum(values < 0.0)),
                "zero_scenario_count": int(np.sum(values == 0.0)),
                "positive_difference_supported": bool(lower > 0.0),
                "negative_difference_supported": bool(upper < 0.0),
                "bootstrap_resamples": int(resamples),
                "bootstrap_seed": int(seed) + split_index,
                "resampling_unit": "scenario_cluster_after_within_method_mean",
            }
        )
    return summaries, scenarios_output
