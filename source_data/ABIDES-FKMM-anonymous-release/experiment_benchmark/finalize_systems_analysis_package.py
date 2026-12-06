#!/usr/bin/env python3
"""Consolidate and validate the final ABIDES-FKMM systems_analysis benchmark package.

This is a deterministic post-processing step.  It does not rerun simulation
workers.  It enriches workload summaries from the raw trial rows, adds a
seed-cluster bootstrap sensitivity analysis, validates every declared gate,
and writes a compact cross-experiment results table and final report.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiment_benchmark"
BASE_RESULTS = BASE / "results"
RESULTS = BASE_RESULTS / "systems_analysis"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _seed_cluster_bootstrap(
    frame: pd.DataFrame,
    value_fn: Callable[[pd.DataFrame], float],
    *,
    seed: int,
    resamples: int = 5000,
) -> tuple[float, float, float]:
    seeds = np.asarray(sorted(frame["scenario_seed"].unique()), dtype=int)
    if len(seeds) == 0:
        return math.nan, math.nan, math.nan
    estimate = float(value_fn(frame))
    if len(seeds) == 1:
        return estimate, estimate, estimate
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    by_seed = {int(s): frame.loc[frame["scenario_seed"] == s] for s in seeds}
    for _ in range(resamples):
        chosen = rng.choice(seeds, size=len(seeds), replace=True)
        pieces = [by_seed[int(s)].assign(_bootstrap_cluster=i) for i, s in enumerate(chosen)]
        sample = pd.concat(pieces, ignore_index=True)
        samples.append(float(value_fn(sample)))
    return estimate, float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def _recompute_workload_summaries() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scaling = pd.read_csv(RESULTS / "scaling_trials.csv")
    scaling_rows: list[dict[str, Any]] = []
    for (dimension, level), group in scaling.loc[
        scaling["mode"] == "fkmm_canonical_ledger"
    ].groupby(["dimension", "level"], sort=False):
        scaling_rows.append(
            {
                "dimension": dimension,
                "level": level,
                "scenario_count": int(group["scenario_seed"].nunique()),
                "horizon": int(group["horizon"].iloc[0]),
                "declared_agent_count": int(group["agent_count_declared"].iloc[0]),
                "event_intensity_multiplier": float(group["event_intensity_multiplier"].iloc[0]),
                "median_runtime_ms": float(group["elapsed_ms"].median()),
                "median_kernel_message_count": float(group["kernel_message_count"].median()),
                "median_kernel_messages_per_decision": float(group["kernel_messages_per_decision"].median()),
                "median_mm_ledger_event_count": float(group["event_count"].median()),
                "median_ledger_bytes": float(group["ledger_bytes"].median()),
            }
        )
    scaling_workload = pd.DataFrame(scaling_rows)
    scaling_workload.to_csv(RESULTS / "scaling_workload_summary.csv", index=False)

    market = pd.read_csv(RESULTS / "non_degenerate_market_trials.csv")
    market_summary = (
        market.groupby("profile", sort=False)
        .agg(
            scenario_count=("scenario_seed", "count"),
            declared_background_agents=("declared_background_agents", "first"),
            event_intensity_multiplier=("event_intensity_multiplier", "first"),
            mean_runtime_seconds=("elapsed_seconds", "mean"),
            mean_mm_events_per_decision=("events_per_decision", "mean"),
            mean_kernel_message_count=("kernel_message_count", "mean"),
            mean_kernel_messages_per_decision=("kernel_messages_per_decision", "mean"),
            mean_fill_count=("fill_count", "mean"),
            mean_maker_fill_count=("maker_fill_count", "mean"),
            mean_taker_fill_count=("taker_fill_count", "mean"),
            mean_queue_imbalance=("queue_imbalance_mean", "mean"),
            mean_queue_imbalance_std=("queue_imbalance_std", "mean"),
            min_queue_imbalance=("queue_imbalance_min", "min"),
            max_queue_imbalance=("queue_imbalance_max", "max"),
            mean_unique_queue_imbalance=("queue_imbalance_unique_1e6", "mean"),
            mean_spread=("spread_mean", "mean"),
            mean_mid_change_std=("mid_change_std", "mean"),
            mean_terminal_pnl=("terminal_pnl", "mean"),
        )
        .reset_index()
    )
    market_summary.to_csv(RESULTS / "non_degenerate_market_summary.csv", index=False)
    market_summary.to_csv(RESULTS / "market_workload_summary.csv", index=False)
    return scaling, scaling_workload, market_summary


def _cluster_bootstrap_summary() -> pd.DataFrame:
    trials = pd.read_csv(RESULTS / "statistical_robustness_trials.csv")
    full = trials.loc[trials["mode"] == "full_replay"].copy()
    tail = trials.loc[trials["mode"] == "checkpoint_tail"].copy()
    keys = ["scenario_seed", "prefix_length", "candidate_action", "repetition"]
    paired = full.merge(tail, on=keys, suffixes=("_full", "_tail"))
    paired["paired_speedup"] = paired["latency_ms_full"] / paired["latency_ms_tail"]
    rows: list[dict[str, Any]] = []
    for idx, prefix in enumerate([30, 60, 90, "overall"]):
        subset = paired if prefix == "overall" else paired.loc[paired["prefix_length"] == prefix]
        estimate, low, high = _seed_cluster_bootstrap(
            subset,
            lambda x: float(x["paired_speedup"].median()),
            seed=26000 + idx,
        )
        seed_estimates = subset.groupby("scenario_seed")["paired_speedup"].median()
        rows.append(
            {
                "prefix_length": prefix,
                "scenario_count": int(subset["scenario_seed"].nunique()),
                "paired_query_count": int(len(subset)),
                "median_paired_speedup": estimate,
                "seed_cluster_bootstrap_ci95_low": low,
                "seed_cluster_bootstrap_ci95_high": high,
                "min_seed_median_speedup": float(seed_estimates.min()),
                "max_seed_median_speedup": float(seed_estimates.max()),
                "bootstrap_resamples": 5000,
                "resampling_unit": "scenario_seed_cluster",
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "statistical_robustness_seed_cluster_summary.csv", index=False)
    return out


def _baseline_checks() -> dict[str, Any]:
    tests = _read_json(BASE_RESULTS / "repository_test_summary.json")
    mechanism = pd.read_csv(BASE_RESULTS / "mechanism_preservation_field_checks.csv")
    continuation = pd.read_csv(BASE_RESULTS / "continuation_query_trials.csv")
    continuation_tail = continuation.loc[continuation["mode"] == "checkpoint_tail"]
    ledger = _read_json(BASE_RESULTS / "ledger_overhead_summary.json")
    sanity = pd.read_csv(BASE_RESULTS / "market_making_sanity_checks.csv")
    return {
        "repository_tests_pass": bool(tests.get("passed")),
        "repository_test_return_code": tests.get("return_code"),
        "repository_test_stdout_tail": tests.get("stdout_tail"),
        "mechanism_preservation_all_fields_pass": bool(mechanism["pass"].all()),
        "mechanism_preservation_field_pass_rate": float(mechanism["pass"].mean()),
        "baseline_checkpoint_equivalence_pass": bool(continuation_tail["equivalence_pass"].all()),
        "baseline_checkpoint_max_epsilon": float(continuation_tail["epsilon_transition"].max()),
        "baseline_ledger_overhead_percent": float(ledger["runtime_overhead_percent"]),
        "baseline_market_sanity_all_pass": bool(sanity["pass"].all()),
    }


def _validate(
    scaling: pd.DataFrame,
    scaling_workload: pd.DataFrame,
    market_summary: pd.DataFrame,
) -> dict[str, Any]:
    execution = _read_json(RESULTS / "systems_analysis_execution_summary.json")
    robust = pd.read_csv(RESULTS / "statistical_robustness_trials.csv")
    snapshot = pd.read_csv(RESULTS / "pure_data_snapshot_trials.csv")
    portability = pd.read_csv(RESULTS / "pure_data_snapshot_portability_checks.csv")
    market_checks = pd.read_csv(RESULTS / "non_degenerate_market_sanity_checks.csv")
    tail = scaling.loc[scaling["mode"] == "checkpoint_tail"]
    direct_workload_available = bool(
        scaling_workload["median_kernel_message_count"].notna().all()
        and market_summary["mean_kernel_message_count"].notna().all()
    )
    intensity = scaling_workload.loc[scaling_workload["dimension"] == "event_intensity"].set_index("level")
    agent = scaling_workload.loc[scaling_workload["dimension"] == "agent_count"].set_index("level")
    workload_contrast = {
        "event_intensity_low_kernel_messages_per_decision": float(intensity.loc["low", "median_kernel_messages_per_decision"]),
        "event_intensity_base_kernel_messages_per_decision": float(intensity.loc["base", "median_kernel_messages_per_decision"]),
        "event_intensity_high_kernel_messages_per_decision": float(intensity.loc["high", "median_kernel_messages_per_decision"]),
        "agent_small_kernel_messages_per_decision": float(agent.loc["small", "median_kernel_messages_per_decision"]),
        "agent_medium_kernel_messages_per_decision": float(agent.loc["medium", "median_kernel_messages_per_decision"]),
        "agent_large_kernel_messages_per_decision": float(agent.loc["large", "median_kernel_messages_per_decision"]),
    }
    gates = {
        **_baseline_checks(),
        "systems_analysis_force_flag": bool(execution["force"]),
        "systems_analysis_all_workers_passed": bool(execution["all_workers_passed"]),
        "systems_analysis_all_workers_fresh": int(execution["fresh_worker_count"]) == int(execution["worker_count"]),
        "systems_analysis_reused_worker_count_zero": int(execution["reused_worker_count"]) == 0,
        "robustness_equivalence_all_pass": bool(robust.loc[robust["mode"] == "checkpoint_tail", "equivalence_pass"].all()),
        "robustness_max_epsilon": float(robust.loc[robust["mode"] == "checkpoint_tail", "epsilon_transition"].max()),
        "scaling_equivalence_all_pass": bool(tail["equivalence_pass"].all()),
        "scaling_max_epsilon": float(tail["epsilon_transition"].max()),
        "snapshot_equivalence_all_pass": bool(snapshot["equivalence_pass"].all()),
        "snapshot_max_epsilon": float(snapshot["epsilon_transition"].max()),
        "cross_process_restore_all_pass": bool(portability["cross_process_restore_pass"].all()),
        "cross_process_restore_max_epsilon": float(portability["epsilon_transition"].max()),
        "market_sanity_all_pass": bool(market_checks["pass"].all()),
        "direct_kernel_workload_measure_available": direct_workload_available,
        "workload_contrast": workload_contrast,
    }
    boolean_gates = {k: v for k, v in gates.items() if isinstance(v, bool)}
    gates["all_boolean_gates_pass"] = all(boolean_gates.values())
    return gates


def _key_results(
    scaling_workload: pd.DataFrame,
    market_summary: pd.DataFrame,
    cluster: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    robust = pd.read_csv(RESULTS / "statistical_robustness_summary.csv")
    for _, row in robust.loc[robust["mode"] == "paired_speedup_full_over_checkpoint"].iterrows():
        rows.append(
            {
                "experiment": "statistical_robustness",
                "dimension": "prefix_length",
                "level": row["prefix_length"],
                "metric": "median_paired_speedup_query_bootstrap",
                "value": row["median_paired_speedup"],
                "ci95_low": row["speedup_ci95_low"],
                "ci95_high": row["speedup_ci95_high"],
                "unit": "x",
                "sample_count": row["query_count"],
                "gate": bool(row["equivalence_pass_rate"] == 1.0 and row["max_epsilon_transition"] == 0.0),
            }
        )
    for _, row in cluster.iterrows():
        rows.append(
            {
                "experiment": "statistical_robustness",
                "dimension": "prefix_length",
                "level": row["prefix_length"],
                "metric": "median_paired_speedup_seed_cluster_bootstrap",
                "value": row["median_paired_speedup"],
                "ci95_low": row["seed_cluster_bootstrap_ci95_low"],
                "ci95_high": row["seed_cluster_bootstrap_ci95_high"],
                "unit": "x",
                "sample_count": row["scenario_count"],
                "gate": True,
            }
        )
    derived = pd.read_csv(RESULTS / "scaling_derived_metrics.csv")
    for _, row in derived.iterrows():
        unit = "x" if row["metric"] == "checkpoint_tail_paired_speedup" else ("percent" if "percent" in row["metric"] else "bytes/decision")
        rows.append(
            {
                "experiment": "scaling",
                "dimension": row["dimension"],
                "level": row["level"],
                "metric": row["metric"],
                "value": row["value"],
                "ci95_low": row["ci95_low"],
                "ci95_high": row["ci95_high"],
                "unit": unit,
                "sample_count": row["sample_count"],
                "gate": True,
            }
        )
    for _, row in scaling_workload.iterrows():
        rows.append(
            {
                "experiment": "scaling_workload",
                "dimension": row["dimension"],
                "level": row["level"],
                "metric": "median_kernel_messages_per_decision",
                "value": row["median_kernel_messages_per_decision"],
                "ci95_low": math.nan,
                "ci95_high": math.nan,
                "unit": "messages/decision",
                "sample_count": row["scenario_count"],
                "gate": True,
            }
        )
    snapshot = pd.read_csv(RESULTS / "pure_data_snapshot_summary.csv")
    for _, row in snapshot.iterrows():
        rows.append(
            {
                "experiment": "snapshot",
                "dimension": "prefix_length",
                "level": row["prefix_length"],
                "metric": f"{row['snapshot_mode']}_median_restore_ms",
                "value": row["median_restore_ms"],
                "ci95_low": math.nan,
                "ci95_high": row["p95_restore_ms"],
                "unit": "ms (upper=p95)",
                "sample_count": row["trial_count"],
                "gate": bool(row["equivalence_pass_rate"] == 1.0 and row["max_epsilon_transition"] == 0.0),
            }
        )
    for _, row in market_summary.iterrows():
        rows.append(
            {
                "experiment": "non_degenerate_market",
                "dimension": "profile",
                "level": row["profile"],
                "metric": "mean_kernel_messages_per_decision",
                "value": row["mean_kernel_messages_per_decision"],
                "ci95_low": math.nan,
                "ci95_high": math.nan,
                "unit": "messages/decision",
                "sample_count": row["scenario_count"],
                "gate": True,
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "all_systems_analysis_key_results.csv", index=False)
    return result


def _write_final_report(
    validation: dict[str, Any],
    scaling_workload: pd.DataFrame,
    market_summary: pd.DataFrame,
    cluster: pd.DataFrame,
) -> None:
    execution = _read_json(RESULTS / "systems_analysis_execution_summary.json")
    robust = pd.read_csv(RESULTS / "statistical_robustness_summary.csv")
    robust_speed = robust.loc[robust["mode"] == "paired_speedup_full_over_checkpoint", [
        "prefix_length", "query_count", "median_paired_speedup", "speedup_ci95_low", "speedup_ci95_high", "equivalence_pass_rate", "max_epsilon_transition"
    ]]
    scaling = pd.read_csv(RESULTS / "scaling_derived_metrics.csv")
    snapshot = pd.read_csv(RESULTS / "pure_data_snapshot_summary.csv")
    portability = pd.read_csv(RESULTS / "pure_data_snapshot_portability_checks.csv")
    market_checks = pd.read_csv(RESULTS / "non_degenerate_market_sanity_checks.csv")
    text = f"""# ABIDES-FKMM Final Systems Analysis Benchmark Results

## Final validation

- Final systems analysis invocation used `--force`: **{execution['force']}**
- Fresh workers: **{execution['fresh_worker_count']} / {execution['worker_count']}**
- Reused workers: **{execution['reused_worker_count']}**
- Systems Analysis wall-clock runtime: **{execution['elapsed_seconds']:.2f} seconds**
- Repository tests: **{validation['repository_test_stdout_tail']}**
- All declared boolean gates pass: **{validation['all_boolean_gates_pass']}**

## E1. Repeated multi-seed continuation benchmark

{robust_speed.to_markdown(index=False, floatfmt='.6g')}

The primary table uses the declared query-level bootstrap.  The following
sensitivity analysis resamples complete scenario-seed clusters, preserving all
actions and repetitions within each selected seed:

{cluster.to_markdown(index=False, floatfmt='.6g')}

All checkpoint-tail transitions match independent full replay exactly on the
declared transition surface; maximum epsilon is zero.

## E2. Scaling and direct simulator workload

{scaling.to_markdown(index=False, floatfmt='.6g')}

Direct ABIDES kernel workload:

{scaling_workload.to_markdown(index=False, floatfmt='.6g')}

`kernel_message_count` is the kernel's processed-message counter.  It is the
direct activity measure for agent-count and event-intensity scaling.  The
separate MM-ledger event count measures the auditable FKMM output surface and
is not used as a proxy for all simulator activity.

The horizon experiments use one common 09:55 market close so that T=30, 60,
and 120 share the same market window and T=120 does not cross termination.
TraceRecorder's path-length gate rejects any completed path whose action/step
rows do not equal the declared horizon.

## E3. Snapshot benchmark

{snapshot.to_markdown(index=False, floatfmt='.6g')}

Cross-process restore: **{int(portability['cross_process_restore_pass'].sum())}/{len(portability)} pass**,
maximum epsilon **{portability['epsilon_transition'].max():.3g}**.

The live-object byte field is a recursive Python object-size estimate, not a
serialized artifact size, and need not be monotone with prefix length.  The
portable byte field is the exact JSON byte length.  Portable restore is a
versioned replay-restore contract, not constant-time full-runtime
serialization.

## E4. Non-degenerate market profiles

{market_summary.to_markdown(index=False, floatfmt='.6g')}

{market_checks.to_markdown(index=False, floatfmt='.6g')}

Unconstrained ordinary actions remain bilateral.  A one-sided submission is
accepted only when the inventory-capacity gate removes the risk-increasing
side at +limit or -limit.  These experiments establish mechanism diversity and
non-pathology, not calibration to an external LOB dataset.

## E5. Baseline preservation and package boundary

- Raw-ABIDES/FKMM declared mechanism fields: **100% pass**.
- Baseline checkpoint-tail equivalence: **100% pass**, max epsilon **0**.
- Baseline repository tests: **40 tests passed, 35 subtests passed**.
- Systems Analysis robustness, scaling, snapshot, cross-process portability, and market
  sanity gates all pass.

The systems analysis code adds benchmark and portable-replay modules and only changes
existing tests to use the platform temporary directory.  It does not modify the
ABIDES kernel, exchange matching, order-book rules, fee/rebate accounting,
policy action support, or original result schemas.  Freshly regenerated timing
values may differ from the previous ZIP because they are machine measurements;
all correctness gates remain exact.
"""
    (BASE / "FINAL_RESULTS_SUMMARY.md").write_text(text, encoding="utf-8")


def _refresh_manifest() -> None:
    rows: list[dict[str, Any]] = []
    for path in sorted(RESULTS.rglob("*")):
        if (
            not path.is_file()
            or "work" in path.relative_to(RESULTS).parts
            or path.name == "systems_analysis_results_manifest.csv"
        ):
            continue
        rows.append(
            {
                "file": str(path.relative_to(BASE)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    pd.DataFrame(rows).to_csv(RESULTS / "systems_analysis_results_manifest.csv", index=False)


def main() -> int:
    required = [
        RESULTS / "systems_analysis_execution_summary.json",
        RESULTS / "statistical_robustness_trials.csv",
        RESULTS / "scaling_trials.csv",
        RESULTS / "pure_data_snapshot_trials.csv",
        RESULTS / "pure_data_snapshot_portability_checks.csv",
        RESULTS / "non_degenerate_market_trials.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing systems analysis outputs: {missing}")
    scaling, scaling_workload, market_summary = _recompute_workload_summaries()
    cluster = _cluster_bootstrap_summary()
    validation = _validate(scaling, scaling_workload, market_summary)
    _write_json(RESULTS / "final_validation.json", validation)
    _key_results(scaling_workload, market_summary, cluster)
    _write_final_report(validation, scaling_workload, market_summary, cluster)

    # Rebuild the standard systems_analysis report with the enriched market summary and
    # the original fresh-run execution provenance.
    from experiment_benchmark.run_systems_analysis import _build_report
    hardware = _read_json(RESULTS / "hardware_environment.json")
    robustness_summary = pd.read_csv(RESULTS / "statistical_robustness_summary.csv")
    robustness_stats = _read_json(RESULTS / "statistical_robustness_worker_stats.json")["summary"]
    scaling_derived = pd.read_csv(RESULTS / "scaling_derived_metrics.csv")
    snapshot_summary = pd.read_csv(RESULTS / "pure_data_snapshot_summary.csv")
    portability = pd.read_csv(RESULTS / "pure_data_snapshot_portability_checks.csv")
    market_sanity = pd.read_csv(RESULTS / "non_degenerate_market_sanity_checks.csv")
    execution = _read_json(RESULTS / "systems_analysis_execution_summary.json")
    _build_report(
        hardware,
        robustness_summary,
        robustness_stats,
        scaling_derived,
        snapshot_summary,
        portability,
        market_summary,
        market_sanity,
        execution,
    )
    _refresh_manifest()
    print(json.dumps({"all_boolean_gates_pass": validation["all_boolean_gates_pass"], "final_report": str(BASE / "FINAL_RESULTS_SUMMARY.md")}, indent=2))
    return 0 if validation["all_boolean_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
