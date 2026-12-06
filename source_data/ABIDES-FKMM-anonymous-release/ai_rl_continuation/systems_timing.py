"""Repeated end-to-end checkpoint pipeline timing with hierarchical CIs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .ablations import checkpoint_interval_ablation
from .branching import BranchState
from .config import AIRLConfig


def summarize_multihorizon_generation(
    execution_rows: Sequence[Mapping[str, Any]],
    checkpoint_build_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize complete H=1/5/10 generation, including ladder construction."""

    build_total_ms = float(
        sum(float(row["checkpoint_build_ms"]) for row in checkpoint_build_rows)
    )
    output: list[dict[str, Any]] = []
    horizons = sorted({int(row["rollout_horizon"]) for row in execution_rows})
    for horizon in horizons:
        full = [
            row
            for row in execution_rows
            if int(row["rollout_horizon"]) == horizon
            and row["mode"] == "full_replay_branch_total"
        ]
        tail = [
            row
            for row in execution_rows
            if int(row["rollout_horizon"]) == horizon
            and row["mode"] == "checkpoint_tail_branch_total"
        ]
        full_ms = float(sum(float(row["branch_total_latency_ms"]) for row in full))
        tail_ms = float(sum(float(row["branch_total_latency_ms"]) for row in tail))
        saving = full_ms - tail_ms
        output.append(
            {
                "rollout_horizon": int(horizon),
                "branch_count": len(full),
                "candidate_query_count": len(full) * 9,
                "checkpoint_construction_ms": build_total_ms,
                "full_replay_generation_ms": full_ms,
                "checkpoint_tail_generation_ms_excluding_build": tail_ms,
                "checkpoint_tail_complete_pipeline_ms": build_total_ms + tail_ms,
                "query_only_speedup": full_ms / tail_ms if tail_ms > 0.0 else math.inf,
                "complete_pipeline_speedup": (
                    full_ms / (build_total_ms + tail_ms)
                    if build_total_ms + tail_ms > 0.0
                    else math.inf
                ),
                "amortization_threshold_branch_queries": (
                    build_total_ms * len(full) / saving
                    if saving > 0.0
                    else math.inf
                ),
                "all_candidate_equivalent": all(
                    bool(row["equivalence_pass"]) for row in tail
                ),
                "maximum_target_epsilon": max(
                    float(row["epsilon_target"]) for row in tail
                ),
            }
        )
    return output


def _aggregate_scenario(
    rows: Sequence[Mapping[str, Any]],
    *,
    repetition: int,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str, int], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            int(row["checkpoint_interval"]),
            str(row["market_profile"]),
            int(row["scenario_seed"]),
        )
        grouped.setdefault(key, []).append(row)
    output: list[dict[str, Any]] = []
    for (interval, profile, scenario), group in sorted(grouped.items()):
        build_ms = float(group[0]["checkpoint_build_ms"])
        full_query_ms = float(sum(float(row["full_branch_total_ms"]) for row in group))
        tail_query_ms = float(sum(float(row["tail_branch_total_ms"]) for row in group))
        saving_per_branch = (full_query_ms - tail_query_ms) / len(group)
        tail_pipeline_ms = build_ms + tail_query_ms
        output.append(
            {
                "repetition": int(repetition),
                "checkpoint_interval": interval,
                "market_profile": profile,
                "scenario_seed": scenario,
                "branch_count": len(group),
                "candidate_query_count": len(group) * 9,
                "checkpoint_build_ms": build_ms,
                "full_query_pipeline_ms": full_query_ms,
                "tail_query_pipeline_ms_excluding_build": tail_query_ms,
                "tail_complete_pipeline_ms": tail_pipeline_ms,
                "complete_pipeline_speedup": (
                    full_query_ms / tail_pipeline_ms
                    if tail_pipeline_ms > 0.0
                    else float("inf")
                ),
                "amortization_threshold_branches": (
                    build_ms / saving_per_branch
                    if saving_per_branch > 0.0
                    else float("inf")
                ),
                "all_candidate_equivalent": all(
                    bool(row["all_candidate_equivalent"]) for row in group
                ),
                "maximum_target_epsilon": max(
                    float(row["maximum_target_epsilon"]) for row in group
                ),
            }
        )
    return output


def _hierarchical_ci(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    resamples: int,
    seed: int,
) -> dict[str, float]:
    repetitions = sorted({int(row["repetition"]) for row in rows})
    scenarios = sorted({int(row["scenario_seed"]) for row in rows})
    values = {
        (int(row["repetition"]), int(row["scenario_seed"])): float(row[metric])
        for row in rows
    }
    finite = [value for value in values.values() if np.isfinite(value)]
    if not finite:
        return {
            "mean": float("inf"),
            "median": float("inf"),
            "ci_low": float("inf"),
            "ci_high": float("inf"),
        }
    rng = np.random.RandomState(int(seed))
    matrix = np.asarray(
        [
            [values[(repetition, scenario)] for scenario in scenarios]
            for repetition in repetitions
        ],
        dtype=float,
    )
    repetition_indices = rng.randint(
        0,
        len(repetitions),
        size=(int(resamples), len(repetitions)),
    )
    scenario_indices = rng.randint(
        0,
        len(scenarios),
        size=(int(resamples), len(scenarios)),
    )
    sampled = matrix[
        repetition_indices[:, :, None], scenario_indices[:, None, :]
    ]
    draws = np.nanmean(
        np.where(np.isfinite(sampled), sampled, np.nan), axis=(1, 2)
    )
    draws = np.where(np.isfinite(draws), draws, np.inf)
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
    }


def run_repeated_end_to_end_timing(
    config: AIRLConfig,
    branch_states: Sequence[BranchState],
    behavior_episode_rows: Sequence[Mapping[str, Any]],
    *,
    rollout_policy: Any,
    bootstrap_agent: Any,
    output_directory: Path,
) -> dict[str, Any]:
    raw_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    for repetition in range(config.end_to_end_timing_repetitions):
        rows = checkpoint_interval_ablation(
            config,
            branch_states,
            behavior_episode_rows,
            rollout_policy=rollout_policy,
            bootstrap_agent=bootstrap_agent,
            output_directory=output_directory / f"repetition_{repetition}",
            max_scenarios=config.end_to_end_timing_scenario_count,
        )
        raw_rows.extend({**row, "repetition": repetition} for row in rows)
        scenario_rows.extend(_aggregate_scenario(rows, repetition=repetition))
    summaries: list[dict[str, Any]] = []
    for interval in config.checkpoint_interval_ablation:
        selected = [
            row
            for row in scenario_rows
            if int(row["checkpoint_interval"]) == int(interval)
        ]
        summary: dict[str, Any] = {
            "checkpoint_interval": int(interval),
            "repetition_count": len(
                {int(row["repetition"]) for row in selected}
            ),
            "scenario_count": len(
                {int(row["scenario_seed"]) for row in selected}
            ),
            "scenario_repetition_count": len(selected),
            "all_candidate_equivalent": all(
                bool(row["all_candidate_equivalent"]) for row in selected
            ),
            "maximum_target_epsilon": max(
                float(row["maximum_target_epsilon"]) for row in selected
            ),
            "bootstrap_hierarchy": "timing_repetition_then_scenario",
            "bootstrap_resamples": int(config.bootstrap_resamples),
        }
        for offset, metric in enumerate(
            (
                "checkpoint_build_ms",
                "full_query_pipeline_ms",
                "tail_query_pipeline_ms_excluding_build",
                "tail_complete_pipeline_ms",
                "complete_pipeline_speedup",
                "amortization_threshold_branches",
            )
        ):
            stats = _hierarchical_ci(
                selected,
                metric=metric,
                resamples=config.bootstrap_resamples,
                seed=50111 + 100 * int(interval) + offset,
            )
            summary.update({f"{metric}_{key}": value for key, value in stats.items()})
        summaries.append(summary)
    return {
        "raw_branch_rows": raw_rows,
        "scenario_repetition_rows": scenario_rows,
        "summary_rows": summaries,
    }
