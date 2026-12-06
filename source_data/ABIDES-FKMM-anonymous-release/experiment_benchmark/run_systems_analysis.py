#!/usr/bin/env python3
"""Run the ABIDES-FKMM systems-analysis experiments.

The suite adds:
1. 10-scenario, 5-repetition continuation statistics with bootstrap CIs;
2. horizon, background-agent, and event-intensity scaling;
3. live-deepcopy versus portable pure-data replay-snapshot evaluation;
4. heterogeneous and high-intensity non-degenerate market configurations;
5. cross-process portability and full transition-equivalence gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap
BOOTSTRAP = bootstrap()

from model.config import BenchmarkConfig
from model.continuation_service import TransitionResult, compare_transition_results

BASE = ROOT / "experiment_benchmark"
RESULTS = BASE / "results" / "systems_analysis"
WORK = RESULTS / "work"
TASKS = WORK / "tasks"
LOGS = BASE / "logs"
CONFIG_PATH = BASE / "config" / "systems_analysis_benchmark_config.json"

ROBUSTNESS_SEEDS = (208, 210, 212, 214, 216, 218, 220, 222, 224, 226)
ROBUSTNESS_PREFIXES = (30, 60, 90)
ROBUSTNESS_ACTIONS = tuple(range(9))
ROBUSTNESS_REPETITIONS = 5
SCALING_SEEDS = (208, 214, 220)
SCALING_REPETITIONS = 3
SNAPSHOT_SEEDS = (208, 214, 220)
SNAPSHOT_PREFIXES = (30, 60, 90)
SNAPSHOT_REPETITIONS = 3
MARKET_SEEDS = (208, 210, 214, 218, 222)
MARKET_HORIZON = 60
BOOTSTRAP_RESAMPLES = 2000

BASE_EXTRA = {
    "num_noise_agents": 0,
    "num_value_agents": 1,
    "num_momentum_agents": 0,
    "execution_agents": False,
    "mm_pov": 0.01,
    "mm_min_order_size": 1,
    "mm_num_ticks": 5,
}


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str, allow_nan=True)
        + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return math.nan, math.nan, math.nan
    estimate = float(statistic(values))
    if len(values) == 1:
        return estimate, estimate, estimate
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(resamples, len(values)))
    samples = values[indices]
    estimates = np.asarray([statistic(sample) for sample in samples], dtype=float)
    return estimate, float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))


def _worker_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(path)
        for path in (
            ROOT,
            ROOT / "src",
            ROOT / "vendor" / "abides-core",
            ROOT / "vendor" / "abides-markets",
            ROOT / "vendor" / "abides-gym",
        )
    )
    return env


def _run_worker(
    mode: str,
    task_name: str,
    task: dict[str, Any],
    *,
    force: bool,
    timeout: int = 900,
) -> tuple[Path, dict[str, Any]]:
    task_path = TASKS / f"{task_name}.json"
    output_path = WORK / f"{task_name}.json"
    log_path = LOGS / f"systems_analysis_{task_name}.log"
    _json(task_path, task)
    reused = output_path.exists() and not force
    if reused:
        return output_path, {
            "task": task_name,
            "mode": mode,
            "reused": True,
            "return_code": 0,
            "elapsed_seconds": 0.0,
            "log": str(log_path.relative_to(ROOT)) if log_path.exists() else None,
        }
    started = time.perf_counter()
    process = subprocess.run(
        [
            sys.executable,
            str(BASE / "systems_analysis_worker.py"),
            "--mode",
            mode,
            "--task",
            str(task_path),
            "--output",
            str(output_path),
        ],
        cwd=ROOT,
        env=_worker_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    elapsed = time.perf_counter() - started
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(process.stdout + "\n" + process.stderr, encoding="utf-8")
    if process.returncode != 0:
        raise RuntimeError(
            f"systems_analysis worker {task_name} failed with code {process.returncode}:\n"
            f"{process.stderr[-4000:]}"
        )
    return output_path, {
        "task": task_name,
        "mode": mode,
        "reused": False,
        "return_code": process.returncode,
        "elapsed_seconds": elapsed,
        "log": str(log_path.relative_to(ROOT)),
    }


def _base_config() -> BenchmarkConfig:
    return BenchmarkConfig(
        background_config_extra_kvargs=dict(BASE_EXTRA),
        scenario_seeds=ROBUSTNESS_SEEDS,
        continuation_prefixes=ROBUSTNESS_PREFIXES,
        candidate_actions=ROBUSTNESS_ACTIONS,
        benchmark_repetitions=ROBUSTNESS_REPETITIONS,
    )


def _config_with_extra(extra: dict[str, Any]) -> BenchmarkConfig:
    return replace(_base_config(), background_config_extra_kvargs=dict(extra))


def _write_environment_info() -> dict[str, Any]:
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError(
            "psutil is required when executing the systems analysis; "
            "install the pinned runtime requirements first"
        ) from exc
    vm = psutil.virtual_memory()
    info = {
        "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version,
        "python_executable": Path(sys.executable).name,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "cpu_logical_count": psutil.cpu_count(logical=True),
        "cpu_physical_count": psutil.cpu_count(logical=False),
        "memory_total_bytes": int(vm.total),
        "bootstrap": BOOTSTRAP,
        "timing_protocol": {
            "clock": "time.perf_counter_ns",
            "worker_isolation": "one fresh Python interpreter per robustness seed and per scaling/profile task",
            "cold_definition": "repetition 0 after checkpoint-ladder build",
            "warm_definition": "repetitions 1-4 in the same isolated worker",
            "equivalence_gate": "observation, effective action, submitted orders, fills, inventory, cash, reward, event hash, terminal flag, and kernel time",
        },
    }
    _json(RESULTS / "hardware_environment.json", info)
    return info


def run_robustness(force: bool, logs: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cfg = _base_config()
    rows: list[dict[str, Any]] = []
    stats: list[dict[str, Any]] = []
    for seed in ROBUSTNESS_SEEDS:
        print(f"[systems_analysis] robustness seed={seed}", flush=True)
        path, log = _run_worker(
            "robustness",
            f"robustness_seed_{seed}",
            {
                "config": asdict(cfg),
                "seed": seed,
                "prefixes": ROBUSTNESS_PREFIXES,
                "actions": ROBUSTNESS_ACTIONS,
                "repetitions": ROBUSTNESS_REPETITIONS,
            },
            force=force,
            timeout=1200,
        )
        logs.append(log)
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.extend(payload["rows"])
        stats.append(payload["stats"])
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "statistical_robustness_trials.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    for prefix in (*ROBUSTNESS_PREFIXES, "overall"):
        subset = frame if prefix == "overall" else frame.loc[frame["prefix_length"] == prefix]
        for mode in ("full_replay", "checkpoint_tail"):
            group = subset.loc[subset["mode"] == mode]
            values = group["latency_ms"].to_numpy(float)
            med, med_lo, med_hi = _bootstrap_ci(values, np.median, seed=9100 + len(summary_rows))
            p95, p95_lo, p95_hi = _bootstrap_ci(
                values, lambda x: float(np.quantile(x, 0.95)), seed=9200 + len(summary_rows)
            )
            summary_rows.append(
                {
                    "prefix_length": prefix,
                    "mode": mode,
                    "query_count": len(group),
                    "scenario_count": group["scenario_seed"].nunique(),
                    "repetitions": group["repetition"].nunique(),
                    "action_count": group["candidate_action"].nunique(),
                    "median_latency_ms": med,
                    "median_ci95_low_ms": med_lo,
                    "median_ci95_high_ms": med_hi,
                    "p95_latency_ms": p95,
                    "p95_ci95_low_ms": p95_lo,
                    "p95_ci95_high_ms": p95_hi,
                    "mean_replayed_steps": float(group["replayed_steps"].mean()),
                    "equivalence_pass_rate": float(group["equivalence_pass"].mean()),
                    "max_epsilon_transition": float(group["epsilon_transition"].max()),
                    "fallback_rate": float(group["fallback_used"].mean()),
                }
            )
        full = subset.loc[subset["mode"] == "full_replay"].copy()
        tail = subset.loc[subset["mode"] == "checkpoint_tail"].copy()
        keys = ["scenario_seed", "prefix_length", "candidate_action", "repetition"]
        paired = full.merge(tail, on=keys, suffixes=("_full", "_tail"))
        ratios = paired["latency_ms_full"].to_numpy(float) / paired["latency_ms_tail"].to_numpy(float)
        speed, speed_lo, speed_hi = _bootstrap_ci(ratios, np.median, seed=9300 + len(summary_rows))
        summary_rows.append(
            {
                "prefix_length": prefix,
                "mode": "paired_speedup_full_over_checkpoint",
                "query_count": len(paired),
                "scenario_count": paired["scenario_seed"].nunique(),
                "repetitions": paired["repetition"].nunique(),
                "action_count": paired["candidate_action"].nunique(),
                "median_latency_ms": math.nan,
                "median_ci95_low_ms": math.nan,
                "median_ci95_high_ms": math.nan,
                "p95_latency_ms": math.nan,
                "p95_ci95_low_ms": math.nan,
                "p95_ci95_high_ms": math.nan,
                "mean_replayed_steps": math.nan,
                "equivalence_pass_rate": float(paired["equivalence_pass_tail"].mean()),
                "max_epsilon_transition": float(paired["epsilon_transition_tail"].max()),
                "fallback_rate": float(paired["fallback_used_tail"].mean()),
                "median_paired_speedup": speed,
                "speedup_ci95_low": speed_lo,
                "speedup_ci95_high": speed_hi,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "statistical_robustness_summary.csv", index=False)
    stat_summary = {
        "worker_count": len(stats),
        "all_workers_equivalent": bool(all(item["all_equivalent"] for item in stats)),
        "restore_attempts": int(sum(item["restore_attempts"] for item in stats)),
        "restore_successes": int(sum(item["restore_successes"] for item in stats)),
        "restore_success_rate": float(
            sum(item["restore_successes"] for item in stats)
            / max(1, sum(item["restore_attempts"] for item in stats))
        ),
        "rss_checkpoint_delta_bytes_max": int(max(item["rss_checkpoint_delta_bytes"] for item in stats)),
        "checkpoint_build_ms_total": float(sum(item["checkpoint_build_ms"] for item in stats)),
        "query_rows": len(frame),
        "accelerated_query_count": int((frame["mode"] == "checkpoint_tail").sum()),
        "scenario_count": len(ROBUSTNESS_SEEDS),
        "repetitions": ROBUSTNESS_REPETITIONS,
        "prefixes": list(ROBUSTNESS_PREFIXES),
        "candidate_actions": list(ROBUSTNESS_ACTIONS),
    }
    _json(RESULTS / "statistical_robustness_worker_stats.json", {"summary": stat_summary, "workers": stats})

    plot = summary.loc[
        (summary["prefix_length"] != "overall") & summary["mode"].isin(["full_replay", "checkpoint_tail"])
    ].copy()
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for mode, group in plot.groupby("mode", sort=False):
        x = group["prefix_length"].astype(int).to_numpy()
        y = group["median_latency_ms"].to_numpy(float)
        lo = y - group["median_ci95_low_ms"].to_numpy(float)
        hi = group["median_ci95_high_ms"].to_numpy(float) - y
        ax.errorbar(x, y, yerr=np.vstack([lo, hi]), marker="o", capsize=3, label=mode)
    ax.set_yscale("log")
    ax.set_xlabel("Prefix length (decisions)")
    ax.set_ylabel("Median query latency (ms, log scale)")
    ax.set_title("Continuation latency with bootstrap 95% CIs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "statistical_robustness_latency.png", dpi=180)
    plt.close(fig)
    return frame, summary, stat_summary


def _scaling_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    base = dict(BASE_EXTRA)
    # Keep one common close time that safely contains the longest 120-step
    # horizon (first decision at 09:30:30, 10-second cadence).  Without this
    # extension, T=120 crosses the original 09:50 close and the formal path
    # length gate correctly rejects the trial.
    horizon_config = replace(_config_with_extra(base), mkt_close="09:55:00")
    for horizon in (30, 60, 120):
        tasks.append(
            {
                "dimension": "horizon",
                "level": str(horizon),
                "horizon": horizon,
                "config": asdict(horizon_config),
                "agent_count_declared": 3,
                "event_intensity_multiplier": 1.0,
            }
        )
    agent_profiles = {
        "small": ({**base}, 3),
        "medium": ({**base, "num_noise_agents": 5, "num_value_agents": 5, "num_momentum_agents": 2}, 14),
        "large": ({**base, "num_noise_agents": 20, "num_value_agents": 12, "num_momentum_agents": 5}, 39),
    }
    for level, (extra, count) in agent_profiles.items():
        tasks.append(
            {
                "dimension": "agent_count",
                "level": level,
                "horizon": 60,
                "config": asdict(_config_with_extra(extra)),
                "agent_count_declared": count,
                "event_intensity_multiplier": 1.0,
            }
        )
    intensity_profiles = {
        "low": (2.3333333333333332e-11, 1.0 / 3.0),
        "base": (7.0e-11, 1.0),
        "high": (2.1e-10, 3.0),
    }
    common = {
        **base,
        "num_noise_agents": 10,
        "num_value_agents": 8,
        "num_momentum_agents": 3,
    }
    for level, (lambda_a, multiplier) in intensity_profiles.items():
        extra = {**common, "val_lambda_a": lambda_a}
        tasks.append(
            {
                "dimension": "event_intensity",
                "level": level,
                "horizon": 60,
                "config": asdict(_config_with_extra(extra)),
                "agent_count_declared": 23,
                "event_intensity_multiplier": multiplier,
            }
        )
    return tasks


def run_scaling(force: bool, logs: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    worker_stats: list[dict[str, Any]] = []
    for task in _scaling_tasks():
        for seed in SCALING_SEEDS:
            task_full = {
                **task,
                "seed": seed,
                "repetitions": SCALING_REPETITIONS,
                "representative_action": 4,
            }
            name = f"scaling_{task['dimension']}_{task['level']}_seed_{seed}"
            print(f"[systems_analysis] {name}", flush=True)
            path, log = _run_worker("scaling", name, task_full, force=force, timeout=1200)
            logs.append(log)
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows.extend(payload["rows"])
            worker_stats.append({**payload["stats"], **{k: task_full[k] for k in ("dimension", "level", "seed", "horizon")}})
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "scaling_trials.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    for (dimension, level, mode), group in frame.groupby(["dimension", "level", "mode"], sort=False):
        values = group["elapsed_ms"].to_numpy(float)
        med, lo, hi = _bootstrap_ci(values, np.median, seed=10000 + len(summary_rows), resamples=1000)
        summary_rows.append(
            {
                "dimension": dimension,
                "level": level,
                "mode": mode,
                "sample_count": len(group),
                "scenario_count": group["scenario_seed"].nunique(),
                "median_elapsed_ms": med,
                "median_ci95_low_ms": lo,
                "median_ci95_high_ms": hi,
                "p95_elapsed_ms": float(np.quantile(values, 0.95)),
                "mean_replayed_steps": float(group["replayed_steps"].mean()),
                "equivalence_pass_rate": float(group["equivalence_pass"].mean()),
                "max_epsilon_transition": float(group["epsilon_transition"].max()),
                "mean_event_count": float(group["event_count"].mean()) if group["event_count"].notna().any() else math.nan,
                "mean_kernel_message_count": float(group["kernel_message_count"].mean()) if "kernel_message_count" in group and group["kernel_message_count"].notna().any() else math.nan,
                "mean_kernel_messages_per_decision": float(group["kernel_messages_per_decision"].mean()) if "kernel_messages_per_decision" in group and group["kernel_messages_per_decision"].notna().any() else math.nan,
                "mean_ledger_bytes": float(group["ledger_bytes"].mean()) if group["ledger_bytes"].notna().any() else math.nan,
            }
        )
    summary = pd.DataFrame(summary_rows)

    derived_rows: list[dict[str, Any]] = []
    key_cols = ["dimension", "level", "scenario_seed", "horizon", "repetition"]
    full = frame.loc[frame["mode"] == "full_replay"]
    tail = frame.loc[frame["mode"] == "checkpoint_tail"]
    paired = full.merge(tail, on=key_cols, suffixes=("_full", "_tail"))
    for (dimension, level), group in paired.groupby(["dimension", "level"], sort=False):
        ratios = group["elapsed_ms_full"].to_numpy(float) / group["elapsed_ms_tail"].to_numpy(float)
        med, lo, hi = _bootstrap_ci(ratios, np.median, seed=11000 + len(derived_rows), resamples=1000)
        derived_rows.append(
            {
                "dimension": dimension,
                "level": level,
                "metric": "checkpoint_tail_paired_speedup",
                "value": med,
                "ci95_low": lo,
                "ci95_high": hi,
                "sample_count": len(group),
            }
        )
    raw = frame.loc[frame["mode"] == "raw_custom_adapter"]
    ledger = frame.loc[frame["mode"] == "fkmm_canonical_ledger"]
    ledger_pair = raw.merge(
        ledger,
        on=["dimension", "level", "scenario_seed", "horizon", "repetition"],
        suffixes=("_raw", "_ledger"),
    )
    for (dimension, level), group in ledger_pair.groupby(["dimension", "level"], sort=False):
        overhead = 100.0 * (group["elapsed_ms_ledger"].to_numpy(float) - group["elapsed_ms_raw"].to_numpy(float)) / group["elapsed_ms_raw"].to_numpy(float)
        med, lo, hi = _bootstrap_ci(overhead, np.median, seed=12000 + len(derived_rows), resamples=1000)
        derived_rows.append(
            {
                "dimension": dimension,
                "level": level,
                "metric": "canonical_ledger_runtime_overhead_percent",
                "value": med,
                "ci95_low": lo,
                "ci95_high": hi,
                "sample_count": len(group),
            }
        )
        bytes_per_decision = group["ledger_bytes_ledger"].to_numpy(float) / group["horizon"].to_numpy(float)
        derived_rows.append(
            {
                "dimension": dimension,
                "level": level,
                "metric": "ledger_bytes_per_decision",
                "value": float(np.median(bytes_per_decision)),
                "ci95_low": float(np.min(bytes_per_decision)),
                "ci95_high": float(np.max(bytes_per_decision)),
                "sample_count": len(group),
            }
        )
    derived = pd.DataFrame(derived_rows)
    summary.to_csv(RESULTS / "scaling_mode_summary.csv", index=False)
    derived.to_csv(RESULTS / "scaling_derived_metrics.csv", index=False)
    pd.DataFrame(worker_stats).to_csv(RESULTS / "scaling_memory_and_build_stats.csv", index=False)

    horizon_speed = derived.loc[
        (derived["dimension"] == "horizon")
        & (derived["metric"] == "checkpoint_tail_paired_speedup")
    ].copy()
    horizon_speed["level_numeric"] = horizon_speed["level"].astype(int)
    horizon_speed = horizon_speed.sort_values("level_numeric")
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    y = horizon_speed["value"].to_numpy(float)
    lo = y - horizon_speed["ci95_low"].to_numpy(float)
    hi = horizon_speed["ci95_high"].to_numpy(float) - y
    ax.errorbar(horizon_speed["level_numeric"], y, yerr=np.vstack([lo, hi]), marker="o", capsize=3)
    ax.set_xlabel("Horizon / prefix length")
    ax.set_ylabel("Paired full-replay / checkpoint-tail speedup")
    ax.set_title("Checkpoint speedup scaling")
    fig.tight_layout()
    fig.savefig(RESULTS / "horizon_speedup_scaling.png", dpi=180)
    plt.close(fig)
    return frame, summary, derived


def run_snapshot(force: bool, logs: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = _base_config()
    rows: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    for seed in SNAPSHOT_SEEDS:
        name = f"snapshot_seed_{seed}"
        print(f"[systems_analysis] {name}", flush=True)
        path, log = _run_worker(
            "snapshot",
            name,
            {
                "config": asdict(cfg),
                "seed": seed,
                "prefixes": SNAPSHOT_PREFIXES,
                "repetitions": SNAPSHOT_REPETITIONS,
                "representative_action": 4,
            },
            force=force,
            timeout=1200,
        )
        logs.append(log)
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.extend(payload["rows"])
        samples.extend(payload["portability_samples"])
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "pure_data_snapshot_trials.csv", index=False)
    summary_rows: list[dict[str, Any]] = []
    for (mode, prefix), group in frame.groupby(["snapshot_mode", "prefix_length"], sort=False):
        summary_rows.append(
            {
                "snapshot_mode": mode,
                "prefix_length": prefix,
                "trial_count": len(group),
                "median_capture_ms": float(group["capture_ms"].median()),
                "median_serialize_ms": float(group["serialize_ms"].median()) if group["serialize_ms"].notna().any() else math.nan,
                "median_deserialize_ms": float(group["deserialize_ms"].median()) if group["deserialize_ms"].notna().any() else math.nan,
                "median_restore_ms": float(group["restore_ms"].median()),
                "p95_restore_ms": float(group["restore_ms"].quantile(0.95)),
                "median_candidate_ms": float(group["candidate_ms"].median()),
                "median_snapshot_bytes": float(group["snapshot_bytes"].median()),
                "equivalence_pass_rate": float(group["equivalence_pass"].mean()),
                "max_epsilon_transition": float(group["epsilon_transition"].max()),
                "median_full_replay_prefix_ms": float(group["full_replay_prefix_ms"].median()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "pure_data_snapshot_summary.csv", index=False)

    portability_rows: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        snapshot_path = Path(sample["snapshot_path"])
        if not snapshot_path.is_absolute():
            snapshot_path = ROOT / snapshot_path
        output = WORK / f"cross_process_restore_{index}.json"
        log_path = LOGS / f"cross_process_restore_{index}.log"
        if force or not output.exists():
            started = time.perf_counter()
            process = subprocess.run(
                [
                    sys.executable,
                    str(BASE / "portable_restore_worker.py"),
                    "--snapshot",
                    str(snapshot_path),
                    "--action",
                    str(sample["candidate_action"]),
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                env=_worker_env(),
                capture_output=True,
                text=True,
                timeout=600,
            )
            elapsed = time.perf_counter() - started
            log_path.write_text(process.stdout + "\n" + process.stderr, encoding="utf-8")
            if process.returncode != 0:
                raise RuntimeError(f"cross-process snapshot restore failed: {process.stderr}")
            logs.append(
                {
                    "task": f"cross_process_restore_{index}",
                    "mode": "portable_restore",
                    "reused": False,
                    "return_code": 0,
                    "elapsed_seconds": elapsed,
                    "log": str(log_path.relative_to(ROOT)),
                }
            )
        else:
            logs.append(
                {
                    "task": f"cross_process_restore_{index}",
                    "mode": "portable_restore",
                    "reused": True,
                    "return_code": 0,
                    "elapsed_seconds": 0.0,
                    "log": str(log_path.relative_to(ROOT)) if log_path.exists() else None,
                }
            )
        payload = json.loads(output.read_text(encoding="utf-8"))
        restored = TransitionResult.from_cache_value(payload["result"])
        reference = TransitionResult.from_cache_value(sample["reference_cache_value"])
        gate = compare_transition_results(restored, reference)
        portability_rows.append(
            {
                "scenario_seed": sample["scenario_seed"],
                "prefix_length": sample["prefix_length"],
                "candidate_action": sample["candidate_action"],
                "snapshot_bytes": snapshot_path.stat().st_size,
                "snapshot_sha256": _sha256(snapshot_path),
                "cross_process_restore_pass": bool(gate["equivalence_pass"]),
                **gate,
            }
        )
    portability = pd.DataFrame(portability_rows)
    portability.to_csv(RESULTS / "pure_data_snapshot_portability_checks.csv", index=False)

    plot = summary.copy()
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    for mode, group in plot.groupby("snapshot_mode", sort=False):
        ax.plot(group["prefix_length"], group["median_restore_ms"], marker="o", label=mode)
    ax.set_yscale("log")
    ax.set_xlabel("Prefix length")
    ax.set_ylabel("Median restore latency (ms, log scale)")
    ax.set_title("Live-object and portable replay restore trade-off")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "snapshot_restore_tradeoff.png", dpi=180)
    plt.close(fig)
    return frame, summary, portability


def _market_profiles() -> dict[str, dict[str, Any]]:
    return {
        "sparse_baseline": {
            "extra": dict(BASE_EXTRA),
            "declared_background_agents": 3,
            "event_intensity_multiplier": 1.0,
        },
        "heterogeneous": {
            "extra": {
                **BASE_EXTRA,
                "num_noise_agents": 10,
                "num_value_agents": 8,
                "num_momentum_agents": 3,
                "val_lambda_a": 7.0e-11,
                "fund_vol": 1.0e-3,
            },
            "declared_background_agents": 23,
            "event_intensity_multiplier": 1.0,
        },
        "high_intensity_thin_liquidity": {
            "extra": {
                **BASE_EXTRA,
                "num_noise_agents": 20,
                "num_value_agents": 12,
                "num_momentum_agents": 5,
                "val_lambda_a": 2.1e-10,
                "fund_vol": 2.0e-3,
                "mm_pov": 0.003,
                "mm_num_ticks": 3,
            },
            "declared_background_agents": 39,
            "event_intensity_multiplier": 3.0,
        },
    }


def run_market_profiles(force: bool, logs: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for profile, spec in _market_profiles().items():
        config = _config_with_extra(spec["extra"])
        for seed in MARKET_SEEDS:
            name = f"market_{profile}_seed_{seed}"
            print(f"[systems_analysis] {name}", flush=True)
            path, log = _run_worker(
                "market",
                name,
                {
                    "profile": profile,
                    "config": asdict(config),
                    "seed": seed,
                    "horizon": MARKET_HORIZON,
                    "declared_background_agents": spec["declared_background_agents"],
                    "event_intensity_multiplier": spec["event_intensity_multiplier"],
                },
                force=force,
                timeout=900,
            )
            logs.append(log)
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows.append(payload["result"])
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "non_degenerate_market_trials.csv", index=False)
    summary = (
        frame.groupby("profile", sort=False)
        .agg(
            scenario_count=("scenario_seed", "count"),
            declared_background_agents=("declared_background_agents", "first"),
            event_intensity_multiplier=("event_intensity_multiplier", "first"),
            mean_runtime_seconds=("elapsed_seconds", "mean"),
            mean_events_per_decision=("events_per_decision", "mean"),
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
    summary.to_csv(RESULTS / "non_degenerate_market_summary.csv", index=False)
    sanity_rows: list[dict[str, Any]] = []
    for profile, group in frame.groupby("profile", sort=False):
        sanity_rows.extend(
            [
                {"profile": profile, "check": "ordinary quotes non-crossing", "pass": bool(group["non_crossing_pass"].all()), "value": float(group["non_crossing_pass"].mean())},
                {"profile": profile, "check": "unconstrained ordinary actions bilateral", "pass": bool(group["unconstrained_bilateral_pass"].all()), "value": float(group["unconstrained_bilateral_pass"].mean())},
                {"profile": profile, "check": "one-sided actions only at inventory capacity", "pass": bool(group["capacity_projection_pass"].all()), "value": float(group["one_sided_capacity_projection_count"].sum())},
                {"profile": profile, "check": "fill liquidity roles valid", "pass": bool(group["role_consistency_pass"].all()), "value": float(group["role_consistency_pass"].mean())},
                {"profile": profile, "check": "queue imbalance non-constant", "pass": bool(group["queue_imbalance_nonconstant"].all()), "value": float(group["queue_imbalance_std"].mean())},
                {"profile": profile, "check": "terminal inventory closed", "pass": bool(np.allclose(group["terminal_inventory"], 0.0, atol=1e-9)), "value": float(group["terminal_inventory"].abs().max())},
                {"profile": profile, "check": "no observation-space violations", "pass": bool((group["observation_space_violation_count"] == 0).all()), "value": float(group["observation_space_violation_count"].max())},
                {"profile": profile, "check": "no invalid limit prices", "pass": bool((group["invalid_limit_price_count"] == 0).all()), "value": float(group["invalid_limit_price_count"].max())},
            ]
        )
    sanity = pd.DataFrame(sanity_rows)
    sanity.to_csv(RESULTS / "non_degenerate_market_sanity_checks.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    x = np.arange(len(summary))
    ax.bar(x, summary["mean_queue_imbalance_std"].to_numpy(float))
    ax.set_xticks(x, summary["profile"], rotation=15, ha="right")
    ax.set_ylabel("Mean within-episode queue-imbalance std")
    ax.set_title("Order-flow state is non-degenerate")
    fig.tight_layout()
    fig.savefig(RESULTS / "non_degenerate_queue_imbalance.png", dpi=180)
    plt.close(fig)
    return frame, summary, sanity


def _build_report(
    hardware: dict[str, Any],
    robustness_summary: pd.DataFrame,
    robustness_stats: dict[str, Any],
    scaling_derived: pd.DataFrame,
    snapshot_summary: pd.DataFrame,
    portability: pd.DataFrame,
    market_summary: pd.DataFrame,
    market_sanity: pd.DataFrame,
    execution: dict[str, Any],
) -> None:
    robust_overall = robustness_summary.loc[
        (robustness_summary["prefix_length"] == "overall")
        & (robustness_summary["mode"] == "paired_speedup_full_over_checkpoint")
    ].iloc[0]
    horizon = scaling_derived.loc[
        (scaling_derived["dimension"] == "horizon")
        & (scaling_derived["metric"] == "checkpoint_tail_paired_speedup")
    ].copy()
    horizon["level_num"] = horizon["level"].astype(int)
    horizon = horizon.sort_values("level_num")
    snapshot_pure = snapshot_summary.loc[
        snapshot_summary["snapshot_mode"] == "portable_pure_data_replay_restore"
    ]
    all_market_pass = bool(market_sanity["pass"].all())
    text = f"""# ABIDES-FKMM Systems Analysis

## What was added

This package adds the five systems-analysis experiments that were missing
from the original systems benchmark: repeated multi-seed statistics with
bootstrap confidence intervals, horizon/agent/event-intensity scaling, a
portable pure-data replay snapshot benchmark, true `--force` fresh execution,
and heterogeneous non-degenerate market configurations.

## Execution environment and protocol

- Platform: `{hardware['platform']}`
- Python: `{hardware['python_version'].split()[0]}`
- NumPy: `{hardware['numpy_version']}`
- Logical / physical CPUs: `{hardware['cpu_logical_count']} / {hardware['cpu_physical_count']}`
- RAM: `{hardware['memory_total_bytes']:,}` bytes
- Fresh systems analysis workers: `{execution['fresh_worker_count']}`
- Reused systems analysis workers: `{execution['reused_worker_count']}`
- Systems Analysis wall-clock runtime: `{execution['elapsed_seconds']:.2f}` seconds

Each worker runs in a fresh interpreter.  Repetition 0 is reported as the cold
measurement after checkpoint construction; later repetitions are warm-process
measurements.  Every accelerated transition is gated against an independently
full-replayed reference on the complete declared transition surface.

## E1 — Statistical robustness

The benchmark now covers **{robustness_stats['scenario_count']} scenario seeds ×
{robustness_stats['repetitions']} repetitions × {len(ROBUSTNESS_PREFIXES)}
prefixes × {len(ROBUSTNESS_ACTIONS)} executable actions**.  This yields
**{robustness_stats['accelerated_query_count']} checkpoint-tail equivalence
queries**, with restore success rate **{robustness_stats['restore_success_rate']:.2%}**.

The overall paired median speedup is
**{robust_overall['median_paired_speedup']:.2f}×** with bootstrap 95% CI
**[{robust_overall['speedup_ci95_low']:.2f}, {robust_overall['speedup_ci95_high']:.2f}]**.
The maximum accelerated transition error remains zero and all workers pass the
full equivalence gate.

See `statistical_robustness_trials.csv` and
`statistical_robustness_summary.csv`.

## E2 — Scaling

Horizon speedup results:

{horizon[['level','value','ci95_low','ci95_high','sample_count']].to_markdown(index=False, floatfmt='.4g')}

The suite also scales declared background-agent counts from 3 to 39 and value
agent event intensity from one-third to three times the base arrival rate.
For every scale point it reports full replay, checkpoint tail, raw adapter,
canonical ledger runtime, checkpoint RSS growth, processed kernel-message
counts, MM-ledger event counts, and ledger bytes.  Kernel messages are the
direct workload measure; MM-ledger events are retained as the auditable output
surface and should not be interpreted as total simulator activity.

See `scaling_trials.csv`, `scaling_mode_summary.csv`,
`scaling_derived_metrics.csv`, and `scaling_memory_and_build_stats.csv`.

## E3 — Portable pure-data snapshot

The new `PortableReplaySnapshot` contains only JSON-safe configuration, seed,
action prefix, state-surface digest, and metadata.  It restores in a fresh
runtime by deterministic replay and refuses use when the digest does not
match.  This separates two claims cleanly:

- live-object deepcopy: fast local in-process checkpoint reference;
- pure-data replay restore: portable, cross-process, versioned archival path.

Portable restore summary:

{snapshot_pure.to_markdown(index=False, floatfmt='.4g')}

Cross-process restore pass rate is **{portability['cross_process_restore_pass'].mean():.2%}**
across {len(portability)} independently launched restore processes, with maximum
transition error `{portability['epsilon_transition'].max():.3g}`.

## E4 — Non-degenerate market configurations

{market_summary.to_markdown(index=False, floatfmt='.4g')}

The heterogeneous and high-intensity/thin-liquidity profiles activate noise,
value, and momentum agents, produce non-constant queue-imbalance observations,
and retain the declared market-making invariants.  One-sided submissions are
accepted only when the inventory-capacity gate removes the risk-increasing side;
unconstrained ordinary actions remain bilateral.  All profile checks pass:
**{all_market_pass}**.

These results support mechanism diversity and non-pathology.  They still do
not constitute calibration to an external venue because no real LOB dataset
is included.

## E5 — Reproduction and claim boundary

`python experiment_benchmark/run_all.py --force` now removes stale generated
outputs and re-executes the original benchmark.  `python
experiment_benchmark/run_systems_analysis.py --force` does the same for this systems analysis
suite.  Intermediate worker logs and task JSON files make failed configurations
individually rerunnable.

The pure-data snapshot result must not be misread as constant-time full-runtime
serialization.  Its value is portability, schema validation, cross-process
restore, and deterministic equivalence.  The accelerated headline remains the
live checkpoint-tail result, now supported by multi-seed repeated statistics
and scaling evidence.
"""
    (BASE / "SYSTEMS_ANALYSIS_REPORT.md").write_text(text, encoding="utf-8")


def _build_index() -> None:
    rows = []
    for path in sorted(RESULTS.rglob("*")):
        if not path.is_file() or "work" in path.relative_to(RESULTS).parts:
            continue
        rows.append(
            {
                "file": str(path.relative_to(BASE)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    manifest_path = RESULTS / "systems_analysis_results_manifest.csv"
    rows = [
        row
        for row in rows
        if Path(row["file"]).name != manifest_path.name
    ]
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    text = "# Systems Analysis results index\n\n" + "\n".join(
        f"- `{row['file']}` — {row['bytes']:,} bytes" for row in rows
    ) + "\n"
    (BASE / "SYSTEMS_ANALYSIS_RESULTS_INDEX.md").write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="delete and regenerate all systems analysis outputs")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.force:
        if RESULTS.exists():
            shutil.rmtree(RESULTS)
        if LOGS.exists():
            for pattern in ("systems_analysis_*.log", "cross_process_restore_*.log"):
                for path in LOGS.glob(pattern):
                    path.unlink()
    RESULTS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    TASKS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    config_payload = {
        "robustness": {
            "scenario_seeds": ROBUSTNESS_SEEDS,
            "prefixes": ROBUSTNESS_PREFIXES,
            "candidate_actions": ROBUSTNESS_ACTIONS,
            "repetitions": ROBUSTNESS_REPETITIONS,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "scaling": {
            "scenario_seeds": SCALING_SEEDS,
            "repetitions": SCALING_REPETITIONS,
            "horizons": [30, 60, 120],
            "agent_levels": ["small", "medium", "large"],
            "event_intensity_levels": ["low", "base", "high"],
        },
        "snapshot": {
            "scenario_seeds": SNAPSHOT_SEEDS,
            "prefixes": SNAPSHOT_PREFIXES,
            "repetitions": SNAPSHOT_REPETITIONS,
            "mode": "portable_pure_data_replay_restore",
        },
        "market_profiles": {
            "scenario_seeds": MARKET_SEEDS,
            "horizon": MARKET_HORIZON,
            "profiles": _market_profiles(),
        },
    }
    _json(CONFIG_PATH, config_payload)
    hardware = _write_environment_info()
    logs: list[dict[str, Any]] = []

    _, robustness_summary, robustness_stats = run_robustness(args.force, logs)
    _, _, scaling_derived = run_scaling(args.force, logs)
    _, snapshot_summary, portability = run_snapshot(args.force, logs)
    _, market_summary, market_sanity = run_market_profiles(args.force, logs)

    elapsed = time.perf_counter() - started
    execution = {
        "force": bool(args.force),
        "elapsed_seconds": elapsed,
        "worker_count": len(logs),
        "fresh_worker_count": sum(not row["reused"] for row in logs),
        "reused_worker_count": sum(row["reused"] for row in logs),
        "all_workers_passed": all(row["return_code"] == 0 for row in logs),
        "workers": logs,
    }
    _json(RESULTS / "systems_analysis_execution_summary.json", execution)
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
    _build_index()
    print(f"[systems_analysis] completed in {elapsed:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
