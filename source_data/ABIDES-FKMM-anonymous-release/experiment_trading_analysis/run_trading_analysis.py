#!/usr/bin/env python3
"""Fresh, auditable trading analysis evidence pipeline for continuation-assisted RL."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap

RUNTIME = bootstrap()

import numpy as np
import torch

from abides_fkmm.action_contract import contract_payload, contract_sha256
from ai_rl_continuation.ablations import checkpoint_fault_experiment
from ai_rl_continuation.branching import (
    BranchState,
    collect_branch_states,
    generate_counterfactual_dataset,
    semantic_jsonl_bytes,
)
from ai_rl_continuation.conditional_sperl import (
    ConditionalSPERLPolicy,
    generate_conditional_moment_dataset,
    train_conditional_sperl,
)
from ai_rl_continuation.config import AIRLConfig, MARKET_PROFILES, make_profile_config
from ai_rl_continuation.ddqn import (
    DDQNPolicy,
    save_ddqn_agent,
    train_online_ddqn,
)
from ai_rl_continuation.evaluation import (
    NamedPolicy,
    evaluate_online_rollout_selector,
    evaluate_policy_grid,
    run_policy_episode,
    summarize_policy_results,
)
from ai_rl_continuation.fitters import train_ranked_fitted_q
from ai_rl_continuation.iterative import run_iterative_replicas
from ai_rl_continuation.networks import module_sha256
from ai_rl_continuation.portable_payloads import generate_portable_payloads
from ai_rl_continuation.performance_audit import (
    benchmark_checkpoint_ladder_cache,
    benchmark_step_fusion,
)
from ai_rl_continuation.research_metrics import (
    cluster_bootstrap_summary,
    evaluate_action_quality,
    group_action_rows,
    margin_thresholds,
    paired_hierarchical_policy_bootstrap,
)
from ai_rl_continuation.sample_efficiency import (
    run_sample_efficiency_replication,
)
from ai_rl_continuation.systems_timing import (
    run_repeated_end_to_end_timing,
    summarize_multihorizon_generation,
)
from model.config import make_environment


BASE = ROOT / "experiment_trading_analysis"
PACKAGE = BASE / "package"
LOGS = BASE / "logs"
CONTRACT = PACKAGE / "01_contract"
DATA = PACKAGE / "02_branch_and_targets"
ITERATIVE = PACKAGE / "03_iterative_ddqn"
METRICS = PACKAGE / "04_learning_metrics"
POLICY = PACKAGE / "05_policy_utility"
SYSTEMS = PACKAGE / "06_systems_evidence"
REPRO = PACKAGE / "07_reproduction"
MODELS = PACKAGE / "models"
PORTABLE = PACKAGE / "portable_json_descriptors"


def _json_clean(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_clean(value.tolist())
    if isinstance(value, np.generic):
        return _json_clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            _json_clean(payload),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _csv_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(
        _json_clean(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    materialized = [dict(row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not materialized:
        path.write_text("", encoding="utf-8")
        return
    columns: list[str] = []
    seen: set[str] = set()
    for row in materialized:
        for key in row:
            if key not in seen:
                columns.append(str(key))
                seen.add(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in materialized:
            writer.writerow(
                {key: _csv_value(row.get(key)) for key in columns}
            )


def log(message: str) -> None:
    text = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(text, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "run_trading_analysis.log").open("a", encoding="utf-8") as handle:
        handle.write(text + "\n")


def clean_outputs() -> None:
    for target in (PACKAGE, LOGS):
        resolved = target.resolve()
        if BASE.resolve() not in resolved.parents:
            raise RuntimeError(f"refusing to clean out-of-scope path: {resolved}")
        if target.exists():
            shutil.rmtree(target)
    for pattern in ("smoke_*", "profile*", "__pycache__"):
        for target in BASE.glob(pattern):
            resolved = target.resolve()
            if BASE.resolve() not in resolved.parents:
                raise RuntimeError(
                    f"refusing to clean out-of-scope scratch path: {resolved}"
                )
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
    for directory in (
        CONTRACT,
        DATA,
        ITERATIVE,
        METRICS,
        POLICY,
        SYSTEMS,
        REPRO,
        MODELS,
        PORTABLE,
        LOGS,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_tree_hash() -> str:
    roots = [
        ROOT / "src",
        ROOT / "model",
        ROOT / "ai_rl_continuation",
        ROOT / "vendor" / "abides-core",
        ROOT / "vendor" / "abides-markets",
        ROOT / "vendor" / "abides-gym",
        ROOT / "tests",
        ROOT / "tools",
        BASE / "run_trading_analysis.py",
        ROOT / "pyproject.toml",
        ROOT / "Dockerfile",
        ROOT / "compose.yaml",
        ROOT / "requirements" / "container-lock.txt",
    ]
    paths: list[Path] = []
    for root in roots:
        if root.is_file():
            paths.append(root)
        elif root.is_dir():
            paths.extend(
                path
                for path in root.rglob("*.py")
                if "__pycache__" not in path.parts
            )
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda value: value.relative_to(ROOT).as_posix()):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def scan_valid_seeds(
    config: AIRLConfig, required: int
) -> tuple[list[int], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    valid: list[int] = []
    for seed in range(
        config.seed_scan_start, config.seed_scan_stop, config.seed_scan_step
    ):
        passes: dict[str, bool] = {}
        errors: dict[str, str] = {}
        for profile in sorted(MARKET_PROFILES):
            try:
                environment = make_environment(
                    make_profile_config(profile, horizon=config.horizon)
                )
                environment.reset(seed=int(seed))
                passes[profile] = True
            except Exception as exc:
                passes[profile] = False
                errors[profile] = f"{type(exc).__name__}: {exc}"
        rows.append(
            {
                "scenario_seed": int(seed),
                "all_profiles_pass": all(passes.values()),
                **{f"{profile}_pass": passes[profile] for profile in passes},
                "errors": errors,
            }
        )
        if all(passes.values()):
            valid.append(int(seed))
        if len(valid) >= required:
            break
    if len(valid) < required:
        raise RuntimeError(f"found {len(valid)} valid seeds; required {required}")
    return valid, rows


def split_seeds(
    config: AIRLConfig, seeds: Sequence[int]
) -> dict[str, list[int]]:
    counts = (
        ("train", config.training_scenario_count),
        ("validation", config.validation_scenario_count),
        ("test_id", config.final_test_id_count),
        ("test_ood", config.final_test_ood_count),
        ("sparse_robustness", config.sparse_robustness_count),
    )
    output: dict[str, list[int]] = {}
    offset = 0
    for name, count in counts:
        output[name] = [int(value) for value in seeds[offset : offset + count]]
        offset += count
    return output


def save_torch(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def logged_only(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in rows
        if bool(row.get("action_valid", True))
        and int(row["candidate_action"]) == int(row["behavior_action"])
    ]


def target_task_statistics(
    rows: Sequence[Mapping[str, Any]], config: AIRLConfig
) -> list[dict[str, Any]]:
    grouped_output: list[dict[str, Any]] = []
    splits = sorted({str(row["split"]) for row in rows})
    horizons = sorted({int(row["rollout_horizon"]) for row in rows})
    for split in splits + ["ALL"]:
        for horizon in horizons:
            selected = [
                row
                for row in rows
                if int(row["rollout_horizon"]) == horizon
                and (split == "ALL" or str(row["split"]) == split)
            ]
            groups = group_action_rows(selected)
            state_rows: list[dict[str, Any]] = []
            for state_group in groups.values():
                valid = [
                    row
                    for row in state_group
                    if bool(row.get("action_valid", True))
                ]
                values = np.asarray(
                    [float(row["target_value"]) for row in valid], dtype=float
                )
                maximum = float(np.max(values))
                best = [
                    row
                    for row in valid
                    if maximum - float(row["target_value"])
                    <= config.exact_optimality_tolerance
                ]
                ordered = np.sort(values)[::-1]
                margin = float(ordered[0] - ordered[1])
                n = len(valid)
                m = len(best)
                random_top3 = (
                    1.0
                    if 3 > n - m
                    else 1.0 - math.comb(n - m, 3) / math.comb(n, 3)
                )
                state_rows.append(
                    {
                        "tie": m > 1,
                        "all_tie": m == n,
                        "best_count": m,
                        "valid_count": n,
                        "margin": margin,
                        "random_argmax": 1.0 / n,
                        "random_best_set": m / n,
                        "random_top3": random_top3,
                    }
                )
            margins = np.asarray([row["margin"] for row in state_rows])
            grouped_output.append(
                {
                    "split": split,
                    "rollout_horizon": horizon,
                    "state_count": len(state_rows),
                    "tie_rate": float(np.mean([row["tie"] for row in state_rows])),
                    "all_valid_actions_tie_rate": float(
                        np.mean([row["all_tie"] for row in state_rows])
                    ),
                    "random_single_argmax_baseline": float(
                        np.mean([row["random_argmax"] for row in state_rows])
                    ),
                    "random_best_set_membership_baseline": float(
                        np.mean([row["random_best_set"] for row in state_rows])
                    ),
                    "random_top3_contains_optimal_baseline": float(
                        np.mean([row["random_top3"] for row in state_rows])
                    ),
                    "top_two_target_margin_mean": float(np.mean(margins)),
                    "top_two_target_margin_median": float(np.median(margins)),
                    "top_two_target_margin_p25": float(np.quantile(margins, 0.25)),
                    "top_two_target_margin_p75": float(np.quantile(margins, 0.75)),
                }
            )
    return grouped_output


def select_behavior_agent(
    config: AIRLConfig,
    agents: Mapping[int, Any],
    validation_seeds: Sequence[int],
) -> tuple[int, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for seed, agent in sorted(agents.items()):
        for scenario_seed in validation_seeds:
            row, _ = run_policy_episode(
                config,
                NamedPolicy("Ordinary-DDQN-validation", agent, int(seed)),
                scenario_seed=int(scenario_seed),
                profile_name=config.validation_market_profile,
            )
            rows.append(row)
    means = {
        seed: float(
            np.mean(
                [
                    row["canonical_objective"]
                    for row in rows
                    if int(row["training_seed"]) == seed
                ]
            )
        )
        for seed in agents
    }
    selected = max(means, key=lambda seed: (means[seed], -seed))
    return int(selected), rows


def add_evaluation_split(rows: Sequence[dict[str, Any]], config: AIRLConfig) -> None:
    mapping = {
        config.test_id_market_profile: "ID",
        config.test_ood_market_profile: "OOD",
        config.robustness_market_profile: "sparse",
    }
    for row in rows:
        row["evaluation_split"] = mapping[str(row["market_profile"])]


def package_manifest() -> list[dict[str, Any]]:
    rows = []
    for path in sorted(
        [
            path
            for path in PACKAGE.rglob("*")
            if path.is_file() and path.name != "PACKAGE_MANIFEST.csv"
        ],
        key=lambda value: value.relative_to(PACKAGE).as_posix(),
    ):
        rows.append(
            {
                "relative_path": path.relative_to(PACKAGE).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def ensure_optimization_equivalence_preflight(
    expected_source_hash: str,
) -> dict[str, Any]:
    path = BASE / "OPTIMIZATION_EQUIVALENCE_PREFLIGHT.json"
    payload: dict[str, Any] = {}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("source_tree_sha256") != expected_source_hash
        or not bool(payload.get("all_pass"))
    ):
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "run_optimization_equivalence_suite.py"),
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (LOGS / "optimization_equivalence_preflight.log").write_text(
            result.stdout, encoding="utf-8"
        )
        if result.returncode != 0 or not path.exists():
            raise RuntimeError(
                "correctness-preserving optimization preflight failed"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("source_tree_sha256") != expected_source_hash
        or not bool(payload.get("all_pass"))
    ):
        raise RuntimeError("optimization preflight is stale or incomplete")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace only experiment_trading_analysis/package and logs",
    )
    args = parser.parse_args()
    if not args.force:
        raise SystemExit("fresh evidence generation requires --force")
    clean_outputs()
    config = AIRLConfig()
    start_contract_hash = contract_sha256()
    start_source_hash = source_tree_hash()
    started = time.perf_counter()
    write_json(CONTRACT / "action_space_and_mask_contract.json", contract_payload())
    write_json(CONTRACT / "frozen_config.json", config.to_dict())
    write_json(
        REPRO / "provenance_start.json",
        {
            "schema": "abides_fkmm_trading_analysis_provenance_v2",
            "runtime": RUNTIME,
            "platform": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cpu_count": os.cpu_count(),
            "source_tree_sha256": start_source_hash,
            "action_contract_sha256": start_contract_hash,
            "simulation_only_data": True,
            "external_market_data_used": False,
        },
    )
    try:
        log("optimization preflight: sequential/parallel semantic hashes")
        optimization_preflight = ensure_optimization_equivalence_preflight(
            start_source_hash
        )
        write_json(
            REPRO / "optimization_equivalence_preflight.json",
            optimization_preflight,
        )
        required = (
            config.training_scenario_count
            + config.validation_scenario_count
            + config.final_test_id_count
            + config.final_test_ood_count
            + config.sparse_robustness_count
        )
        log(f"seed preflight across three profiles; required={required}")
        valid_seeds, preflight_rows = scan_valid_seeds(config, required)
        splits = split_seeds(config, valid_seeds)
        write_csv(DATA / "scenario_seed_preflight.csv", preflight_rows)
        write_json(DATA / "scenario_partitions.json", splits)

        log("Phase A: retrain five ordinary DDQN replicas under frozen mask")
        ordinary_agents: dict[int, Any] = {}
        ordinary_metadata: list[dict[str, Any]] = []
        ordinary_episodes: list[dict[str, Any]] = []
        for training_seed in config.rl_training_seeds:
            agent, metadata, episodes = train_online_ddqn(
                config,
                splits["train"],
                training_seed=int(training_seed),
                profile_name=config.training_market_profile,
            )
            ordinary_agents[int(training_seed)] = agent
            ordinary_metadata.append(metadata)
            ordinary_episodes.extend(episodes)
            save_ddqn_agent(
                MODELS / f"ordinary_ddqn_seed_{training_seed}.pt",
                agent,
                metadata,
            )
        write_json(METRICS / "ordinary_ddqn_metadata.json", ordinary_metadata)
        write_csv(METRICS / "ordinary_ddqn_training_episodes.csv", ordinary_episodes)
        selected_seed, selection_rows = select_behavior_agent(
            config, ordinary_agents, splits["validation"]
        )
        behavior_agent = ordinary_agents[selected_seed]
        behavior_policy = DDQNPolicy(
            behavior_agent, f"ordinary-ddqn-seed-{selected_seed}"
        )
        write_csv(METRICS / "ordinary_validation_selection.csv", selection_rows)
        write_json(
            METRICS / "selected_behavior_policy.json",
            {
                "training_seed": selected_seed,
                "network_sha256": behavior_agent.metadata()["online_sha256"],
                "action_contract_sha256": start_contract_hash,
            },
        )

        log("Phase B: recollect exactly 360 post-contract branch states")
        branch_states: list[BranchState] = []
        behavior_episodes: list[dict[str, Any]] = []
        for split, profile, scenario_seeds in (
            ("train", config.training_market_profile, splits["train"]),
            ("validation", config.validation_market_profile, splits["validation"]),
            ("test_id", config.test_id_market_profile, splits["test_id"]),
            ("test_ood", config.test_ood_market_profile, splits["test_ood"]),
        ):
            states, episodes = collect_branch_states(
                config,
                scenario_seeds,
                behavior_policy,
                split=split,
                profile_name=profile,
            )
            branch_states.extend(states)
            behavior_episodes.extend(episodes)
        write_csv(DATA / "branch_states.csv", [asdict(state) for state in branch_states])
        write_csv(DATA / "behavior_prefix_episodes.csv", behavior_episodes)

        log("Phase C: generate 360×3×9 = 9,720 paired rollout targets")
        initial_bundle = generate_counterfactual_dataset(
            config,
            branch_states,
            behavior_episodes,
            behavior_policy,
            behavior_agent,
            output_directory=DATA / "generation_work",
            max_workers=config.parallel_worker_count,
        )
        initial_full = initial_bundle["full_rows"]
        initial_tail = initial_bundle["checkpoint_rows"]
        (DATA / "counterfactual_full_replay_9720.jsonl").write_bytes(
            initial_bundle["full_semantic_bytes"]
        )
        (DATA / "counterfactual_checkpoint_tail_9720.jsonl").write_bytes(
            initial_bundle["tail_semantic_bytes"]
        )
        write_json(DATA / "paired_dataset_summary.json", initial_bundle["summary"])
        write_csv(DATA / "paired_rollout_execution.csv", initial_bundle["execution_rows"])
        write_csv(DATA / "checkpoint_build_trials.csv", initial_bundle["checkpoint_build_rows"])
        write_csv(
            SYSTEMS / "h1_h5_h10_complete_pipeline.csv",
            summarize_multihorizon_generation(
                initial_bundle["execution_rows"],
                initial_bundle["checkpoint_build_rows"],
            ),
        )
        task_statistics = target_task_statistics(initial_full, config)
        write_csv(METRICS / "target_ties_random_baselines_and_margins.csv", task_statistics)
        initial_validation_h5 = [
            row
            for row in initial_full
            if row["split"] == "validation"
            and int(row["rollout_horizon"]) == config.iterative_rollout_horizon
        ]
        initial_train_h5 = [
            row
            for row in initial_full
            if row["split"] == "train"
            and int(row["rollout_horizon"]) == config.iterative_rollout_horizon
        ]
        initial_thresholds = margin_thresholds(
            initial_train_h5,
            exact_tolerance=config.exact_optimality_tolerance,
        )
        ordinary_action_rows = []
        ordinary_action_states = []
        for training_seed, agent in ordinary_agents.items():
            summary, states, strata = evaluate_action_quality(
                agent,
                initial_validation_h5,
                exact_tolerance=config.exact_optimality_tolerance,
                epsilon_tolerance=config.epsilon_optimality_tolerance,
                thresholds=initial_thresholds,
            )
            ordinary_action_rows.append(
                {
                    "method": "Ordinary-DDQN",
                    "training_seed": training_seed,
                    **summary,
                    "margin_strata": strata,
                }
            )
            ordinary_action_states.extend(
                {**row, "method": "Ordinary-DDQN", "training_seed": training_seed}
                for row in states
            )
        write_csv(METRICS / "ordinary_action_quality.csv", ordinary_action_rows)
        write_csv(METRICS / "ordinary_action_quality_by_state.csv", ordinary_action_states)

        log("Phase D: Q0→Q1→Q2→Q3 for five full/tail iterative replicas")
        iteration_records: list[dict[str, Any]] = []
        iteration_histories: list[dict[str, Any]] = []
        iteration_execution: list[dict[str, Any]] = []
        iterative_agents: dict[int, Any] = {}
        selected_final_rows: list[dict[str, Any]] | None = None
        train_validation_states = [
            state for state in branch_states if state.split in {"train", "validation"}
        ]
        train_validation_episodes = [
            row
            for row in behavior_episodes
            if row["split"] in {"train", "validation"}
        ]
        iterative_results = run_iterative_replicas(
            config,
            train_validation_states,
            train_validation_episodes,
            ordinary_agents,
            output_directory=ITERATIVE,
            max_workers=config.parallel_worker_count,
        )
        for training_seed in config.rl_training_seeds:
            result = iterative_results[int(training_seed)]
            iterative_agents[int(training_seed)] = result["full_agent"]
            iteration_records.extend(result["iteration_rows"])
            iteration_histories.extend(result["training_history"])
            iteration_execution.extend(result["execution_rows"])
            if int(training_seed) == selected_seed:
                selected_final_rows = result["full_rows"]
        if selected_final_rows is None:
            raise RuntimeError("selected iterative target dataset was not retained")
        write_csv(ITERATIVE / "iteration_records.csv", iteration_records)
        write_csv(ITERATIVE / "training_history.csv", iteration_histories)
        write_csv(ITERATIVE / "paired_rollout_execution.csv", iteration_execution)

        final_train_h5 = [
            row for row in selected_final_rows if row["split"] == "train"
        ]
        final_validation_h5 = [
            row for row in selected_final_rows if row["split"] == "validation"
        ]
        logged_train_h5 = logged_only(final_train_h5)
        logged_validation_h5 = logged_only(final_validation_h5)

        log("Phase E: five logged-only and five conservative-CQL baselines")
        logged_agents: dict[int, Any] = {}
        conservative_agents: dict[int, Any] = {}
        baseline_fit_rows: list[dict[str, Any]] = []
        baseline_state_rows: list[dict[str, Any]] = []
        baseline_histories: list[dict[str, Any]] = []
        final_thresholds = margin_thresholds(
            final_train_h5,
            exact_tolerance=config.exact_optimality_tolerance,
        )
        for training_seed in config.rl_training_seeds:
            for method, cql_alpha in (
                ("Logged-only-DDQN", 0.0),
                ("Conservative-CQL", config.conservative_cql_alpha),
            ):
                agent, metadata, history = train_ranked_fitted_q(
                    config,
                    logged_train_h5,
                    final_validation_h5,
                    training_seed=int(training_seed),
                    kind=method,
                    cql_alpha=float(cql_alpha),
                )
                if method == "Logged-only-DDQN":
                    logged_agents[int(training_seed)] = agent
                else:
                    conservative_agents[int(training_seed)] = agent
                summary, states, strata = evaluate_action_quality(
                    agent,
                    final_validation_h5,
                    exact_tolerance=config.exact_optimality_tolerance,
                    epsilon_tolerance=config.epsilon_optimality_tolerance,
                    thresholds=final_thresholds,
                )
                baseline_fit_rows.append(
                    {
                        "method": method,
                        "training_seed": int(training_seed),
                        **summary,
                        "margin_strata": strata,
                        "training_metadata": metadata,
                    }
                )
                baseline_state_rows.extend(
                    {**row, "method": method, "training_seed": int(training_seed)}
                    for row in states
                )
                baseline_histories.extend(
                    {**row, "method": method} for row in history
                )
                save_ddqn_agent(
                    MODELS
                    / f"{method.lower().replace('-', '_')}_seed_{training_seed}.pt",
                    agent,
                    metadata,
                )
        write_csv(METRICS / "logged_and_conservative_action_quality.csv", baseline_fit_rows)
        write_csv(METRICS / "logged_and_conservative_state_metrics.csv", baseline_state_rows)
        write_csv(METRICS / "logged_and_conservative_training_history.csv", baseline_histories)

        log("Phase F: 150 scenario-subset sample-efficiency fits")
        sample = run_sample_efficiency_replication(
            config, final_train_h5, final_validation_h5
        )
        write_csv(METRICS / "sample_efficiency_150_fits.csv", sample["fit_rows"])
        write_csv(METRICS / "sample_efficiency_state_metrics.csv", sample["state_rows"])
        write_csv(METRICS / "sample_efficiency_training_history.csv", sample["histories"])
        write_json(METRICS / "sample_efficiency_subset_manifest.json", sample["subset_manifest"])
        write_csv(METRICS / "sample_efficiency_paired_hierarchical_bootstrap.csv", sample["bootstrap_rows"])

        log("Phase G: empirical conditional-return variance dataset and 5 SPERL replicas")
        selected_iterative_agent = iterative_agents[selected_seed]
        selected_iterative_policy = DDQNPolicy(
            selected_iterative_agent,
            f"iterative-ddqn-seed-{selected_seed}-q3",
        )
        sperl_train_scenarios = set(
            splits["train"][: config.sperl_training_scenario_count]
        )
        sperl_validation_scenarios = set(
            splits["validation"][: config.sperl_validation_scenario_count]
        )
        sperl_states = [
            state
            for state in train_validation_states
            if (
                state.split == "train"
                and state.scenario_seed in sperl_train_scenarios
            )
            or (
                state.split == "validation"
                and state.scenario_seed in sperl_validation_scenarios
            )
        ]
        sperl_episodes = [
            row
            for row in train_validation_episodes
            if (
                row["split"] == "train"
                and int(row["scenario_seed"]) in sperl_train_scenarios
            )
            or (
                row["split"] == "validation"
                and int(row["scenario_seed"]) in sperl_validation_scenarios
            )
        ]
        write_json(
            DATA / "conditional_return_moment_partition.json",
            {
                "training_scenario_seeds": sorted(sperl_train_scenarios),
                "validation_scenario_seeds": sorted(sperl_validation_scenarios),
                "branch_state_count": len(sperl_states),
                "rollout_horizon": config.sperl_rollout_horizon,
                "replications_per_state_action": config.sperl_continuation_replications,
                "selection_rule": "first pre-registered seeds within each frozen partition",
            },
        )
        moments = generate_conditional_moment_dataset(
            config,
            sperl_states,
            sperl_episodes,
            rollout_policy=selected_iterative_policy,
            bootstrap_agent=selected_iterative_agent,
            output_directory=DATA / "conditional_return_moments_work",
            max_workers=config.parallel_worker_count,
        )
        write_json(DATA / "conditional_return_moment_summary.json", moments["summary"])
        write_csv(DATA / "conditional_return_moment_equivalence.csv", moments["equivalence_rows"])
        (DATA / "conditional_return_moments_full.jsonl").write_bytes(
            semantic_jsonl_bytes(moments["full_rows"])
        )
        (DATA / "conditional_return_moments_tail.jsonl").write_bytes(
            semantic_jsonl_bytes(moments["tail_rows"])
        )
        moment_train_full = [
            row for row in moments["full_rows"] if row["split"] == "train"
        ]
        moment_val_full = [
            row for row in moments["full_rows"] if row["split"] == "validation"
        ]
        moment_train_tail = [
            row for row in moments["tail_rows"] if row["split"] == "train"
        ]
        moment_val_tail = [
            row for row in moments["tail_rows"] if row["split"] == "validation"
        ]
        sperl_critics: dict[int, Any] = {}
        sperl_metadata: list[dict[str, Any]] = []
        sperl_history: list[dict[str, Any]] = []
        sperl_equivalence: list[dict[str, Any]] = []
        for training_seed in config.rl_training_seeds:
            full_critic, full_meta, full_history = train_conditional_sperl(
                config,
                moment_train_full,
                moment_val_full,
                training_seed=int(training_seed),
                kind="full_replay",
            )
            tail_critic, tail_meta, tail_history = train_conditional_sperl(
                config,
                moment_train_tail,
                moment_val_tail,
                training_seed=int(training_seed),
                kind="checkpoint_tail",
            )
            sperl_critics[int(training_seed)] = full_critic
            history_equal = [
                {key: value for key, value in row.items() if key != "kind"}
                for row in full_history
            ] == [
                {key: value for key, value in row.items() if key != "kind"}
                for row in tail_history
            ]
            sperl_equivalence.append(
                {
                    "training_seed": int(training_seed),
                    "full_network_sha256": module_sha256(full_critic.network),
                    "tail_network_sha256": module_sha256(tail_critic.network),
                    "network_hash_equal": module_sha256(full_critic.network)
                    == module_sha256(tail_critic.network),
                    "loss_history_equal": history_equal,
                    "full_validation_conditional_variance_evidence_pass": bool(
                        full_meta[
                            "validation_conditional_variance_evidence_pass"
                        ]
                    ),
                    "tail_validation_conditional_variance_evidence_pass": bool(
                        tail_meta[
                            "validation_conditional_variance_evidence_pass"
                        ]
                    ),
                }
            )
            sperl_metadata.append(full_meta)
            sperl_history.extend(
                {**row, "dataset_mode": "full_replay"} for row in full_history
            )
            sperl_history.extend(
                {**row, "dataset_mode": "checkpoint_tail"} for row in tail_history
            )
            save_torch(
                MODELS / f"conditional_sperl_full_seed_{training_seed}.pt",
                {
                    "state_dict": full_critic.network.state_dict(),
                    "metadata": full_meta,
                    "config": config.to_dict(),
                },
            )
            save_torch(
                MODELS / f"conditional_sperl_tail_seed_{training_seed}.pt",
                {
                    "state_dict": tail_critic.network.state_dict(),
                    "metadata": tail_meta,
                    "config": config.to_dict(),
                },
            )
        write_json(METRICS / "conditional_sperl_metadata.json", sperl_metadata)
        write_csv(METRICS / "conditional_sperl_training_history.csv", sperl_history)
        write_csv(METRICS / "conditional_sperl_full_tail_equivalence.csv", sperl_equivalence)

        log("Phase H: corrupted checkpoint fault and repeated systems timing")
        validation_states = [
            state for state in branch_states if state.split == "validation"
        ]
        validation_episodes = [
            row for row in behavior_episodes if row["split"] == "validation"
        ]
        fault_rows = checkpoint_fault_experiment(
            config,
            validation_states,
            validation_episodes,
            rollout_policy=selected_iterative_policy,
            bootstrap_agent=selected_iterative_agent,
            output_directory=SYSTEMS / "fault_work",
            max_scenarios=config.validation_scenario_count,
        )
        write_csv(SYSTEMS / "corrupted_checkpoint_target_action_fault.csv", fault_rows)
        timing = run_repeated_end_to_end_timing(
            config,
            validation_states,
            validation_episodes,
            rollout_policy=selected_iterative_policy,
            bootstrap_agent=selected_iterative_agent,
            output_directory=SYSTEMS / "timing_work",
        )
        write_csv(SYSTEMS / "timing_raw_branch_trials.csv", timing["raw_branch_rows"])
        write_csv(SYSTEMS / "timing_scenario_repetitions.csv", timing["scenario_repetition_rows"])
        write_csv(SYSTEMS / "timing_hierarchical_ci_and_amortization.csv", timing["summary_rows"])

        log("Phase I: full ID/OOD/sparse policy utility matrix")
        policies: list[NamedPolicy] = [
            NamedPolicy("Fixed", __import__("model.policies", fromlist=["FixedQuotePolicy"]).FixedQuotePolicy(), -1),
            NamedPolicy("A-S-like", __import__("model.policies", fromlist=["ASLikePolicy"]).ASLikePolicy(), -1),
        ]
        for seed in config.rl_training_seeds:
            policies.extend(
                [
                    NamedPolicy("Ordinary-DDQN", ordinary_agents[int(seed)], int(seed)),
                    NamedPolicy(
                        "Iterative-Counterfactual-DDQN",
                        iterative_agents[int(seed)],
                        int(seed),
                    ),
                    NamedPolicy(
                        "Conservative-CQL",
                        conservative_agents[int(seed)],
                        int(seed),
                    ),
                    NamedPolicy(
                        "Logged-only-DDQN",
                        logged_agents[int(seed)],
                        int(seed),
                    ),
                ]
            )
            for gamma in config.simple_sperl_gammas:
                policies.append(
                    NamedPolicy(
                        f"SPERL-inspired-gamma-{gamma:g}",
                        ConditionalSPERLPolicy(
                            sperl_critics[int(seed)], float(gamma)
                        ),
                        int(seed),
                        float(gamma),
                    )
                )
        evaluation_pairs = (
            [(config.test_id_market_profile, seed) for seed in splits["test_id"]]
            + [(config.test_ood_market_profile, seed) for seed in splits["test_ood"]]
            + [
                (config.robustness_market_profile, seed)
                for seed in splits["sparse_robustness"]
            ]
        )
        policy_runs, policy_steps = evaluate_policy_grid(
            config,
            policies,
            evaluation_pairs,
            max_workers=config.parallel_worker_count,
        )
        add_evaluation_split(policy_runs, config)
        add_evaluation_split(policy_steps, config)
        selector_runs, selector_queries = evaluate_online_rollout_selector(
            config,
            evaluation_pairs,
            rollout_policy=selected_iterative_policy,
            bootstrap_agent=selected_iterative_agent,
            output_directory=POLICY / "online_selector_work",
            max_workers=config.parallel_worker_count,
        )
        add_evaluation_split(selector_runs, config)
        policy_runs.extend(selector_runs)
        policy_summary = summarize_policy_results(config, policy_runs)
        cluster_summary = cluster_bootstrap_summary(
            policy_runs,
            group_keys=("method", "evaluation_split"),
            cluster_key="scenario_seed",
            metric_keys=(
                "canonical_objective",
                "raw_net_pnl",
                "mean_abs_inventory",
                "inventory_variance",
                "terminal_liquidation_cost",
                "fill_count",
                "active_quoting_rate",
                "liquidation_rate",
                "invalid_action_request_rate",
                "withdrawal_rate",
            ),
            resamples=config.bootstrap_resamples,
        )
        paired_policy = paired_hierarchical_policy_bootstrap(
            policy_runs,
            comparator_method="Ordinary-DDQN",
            resamples=config.bootstrap_resamples,
            noninferiority_margin=config.noninferiority_margin,
        )
        write_csv(POLICY / "policy_run_matrix.csv", policy_runs)
        write_csv(POLICY / "policy_step_actions.csv", policy_steps)
        write_csv(POLICY / "policy_summary_cvar_downside.csv", policy_summary)
        write_csv(POLICY / "policy_scenario_cluster_bootstrap.csv", cluster_summary)
        write_csv(POLICY / "paired_vs_ordinary_hierarchical_bootstrap.csv", paired_policy)
        write_csv(POLICY / "online_h5_selector_queries.csv", selector_queries)

        log("Phase J: nine JSON descriptors and fresh-process restore")
        portable_rows = generate_portable_payloads(ROOT, PORTABLE)
        write_csv(REPRO / "portable_fresh_process_restore.csv", portable_rows)

        log("Phase K: measured correctness-preserving speedup audit")
        step_speedup = benchmark_step_fusion(config, repetitions=3)
        ladder_speedup = benchmark_checkpoint_ladder_cache(
            config, output_directory=REPRO / "performance_work"
        )
        write_json(
            REPRO / "correctness_preserving_performance_audit.json",
            {
                "step_fusion": step_speedup,
                "checkpoint_ladder_cache": ladder_speedup,
                "parallel_worker_count": config.parallel_worker_count,
                "parallel_equivalence_protocol": (
                    "replica/scenario isolation; deterministic outputs compared "
                    "by target/model/action semantic hashes"
                ),
                "batched_sqlite_protocol": (
                    "identical pickle encoding and keys, one transaction via "
                    "executemany, every row read back from SQLite"
                ),
                "vectorized_bootstrap_protocol": (
                    "same scenario/model hierarchy represented as index "
                    "matrices; no change to cluster unit"
                ),
            },
        )

        log("Phase L: complete repository tests")
        test = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (LOGS / "pytest_fresh.log").write_text(test.stdout, encoding="utf-8")
        write_json(
            REPRO / "repository_test_result.json",
            {
                "returncode": test.returncode,
                "passed": test.returncode == 0,
                "command": [sys.executable, "-m", "pytest", "-q"],
            },
        )

        summary = initial_bundle["summary"]
        method_names = {str(row["method"]) for row in policy_runs}
        expected_methods = {
            "Fixed",
            "A-S-like",
            "Ordinary-DDQN",
            "Iterative-Counterfactual-DDQN",
            "Conservative-CQL",
            "Logged-only-DDQN",
            "SPERL-inspired-gamma-0",
            "SPERL-inspired-gamma-1",
            "SPERL-inspired-gamma-2",
            "Online-Rollout-Selector-H5",
        }
        expected_splits = {"ID", "OOD", "sparse"}
        validation = {
            "schema": "abides_fkmm_trading_analysis_final_validation_v2",
            "source_tree_sha256": start_source_hash,
            "source_tree_unchanged": source_tree_hash() == start_source_hash,
            "action_contract_sha256": start_contract_hash,
            "action_contract_unchanged": contract_sha256() == start_contract_hash,
            "branch_state_count": len(branch_states),
            "branch_state_count_is_360": len(branch_states) == 360,
            "paired_rollout_row_count_each": len(initial_full),
            "paired_rollout_count_is_9720": len(initial_full) == 9720
            and len(initial_tail) == 9720,
            "dataset_byte_identical": bool(summary["dataset_byte_identical"]),
            "transition_equivalence_pass": bool(summary["transition_equivalence_pass"]),
            "rollout_equivalence_pass": bool(summary["rollout_equivalence_pass"]),
            "target_equivalence_pass": bool(summary["target_equivalence_pass"]),
            "optimal_action_set_equality_rate": float(
                summary["optimal_action_set_equality_rate"]
            ),
            "ordinary_replica_count": len(ordinary_agents),
            "iterative_replica_count": len(iterative_agents),
            "iterative_refresh_record_count": len(iteration_records),
            "iterative_refreshes_per_seed": config.iterative_target_refreshes,
            "all_iterative_models_full_tail_equal": all(
                bool(row["model_hash_equal"]) for row in iteration_records
            ),
            "all_iterative_targets_full_tail_equal": all(
                bool(row["target_hash_equal"]) for row in iteration_records
            ),
            "all_iterative_claims_stabilization_not_convergence": all(
                not bool(row["convergence_claim"])
                and row["interpretation"] == "iterative_stabilization"
                for row in iteration_records
            ),
            "sample_efficiency_fit_count": sample["fit_count"],
            "sample_efficiency_fit_count_is_150": sample["fit_count"] == 150,
            "conditional_moment_dataset_hash_equal": bool(
                moments["summary"]["dataset_hash_equal"]
            ),
            "conditional_sperl_replica_count": len(sperl_critics),
            "conditional_sperl_network_equality_count": sum(
                bool(row["network_hash_equal"]) for row in sperl_equivalence
            ),
            "conditional_variance_evidence_pass_count": sum(
                bool(
                    row[
                        "full_validation_conditional_variance_evidence_pass"
                    ]
                )
                for row in sperl_equivalence
            ),
            "policy_methods_complete": expected_methods <= method_names,
            "policy_methods": sorted(method_names),
            "policy_splits_complete": expected_splits
            <= {str(row["evaluation_split"]) for row in policy_runs},
            "policy_splits": sorted(
                {str(row["evaluation_split"]) for row in policy_runs}
            ),
            "online_selector_scenario_count": len(selector_runs),
            "online_selector_query_count": len(selector_queries),
            "online_selector_full_tail_optimal_set_equality": all(
                bool(row["optimal_action_set_equality"])
                for row in selector_queries
            ),
            "timing_repetition_count": config.end_to_end_timing_repetitions,
            "timing_interval_count": len(timing["summary_rows"]),
            "timing_all_equivalent": all(
                bool(row["all_candidate_equivalent"])
                for row in timing["summary_rows"]
            ),
            "fault_scenario_count": len(fault_rows),
            "fault_gate_recovers_all_targets": all(
                bool(row["gated_all_candidate_equivalent"])
                and bool(row["gated_optimal_action_set_preserved"])
                for row in fault_rows
            ),
            "fault_changes_ungated_target_count": sum(
                float(row["ungated_maximum_target_epsilon"]) > 0.0
                for row in fault_rows
            ),
            "fault_changes_ungated_action_or_set_count": sum(
                bool(row["ungated_action_changed"])
                or bool(row["ungated_optimal_action_set_changed"])
                for row in fault_rows
            ),
            "portable_descriptor_count": len(portable_rows),
            "portable_restore_pass_count": sum(
                bool(row["equivalence_pass"]) for row in portable_rows
            ),
            "repository_tests_pass": test.returncode == 0,
            "dockerfile_present": (ROOT / "Dockerfile").exists(),
            "compose_present": (ROOT / "compose.yaml").exists(),
            "container_lock_present": (
                ROOT / "requirements" / "container-lock.txt"
            ).exists(),
            "step_fusion_semantic_equivalence": bool(
                step_speedup["summary"]["all_semantic_hashes_equal"]
            ),
            "step_fusion_median_speedup": float(
                step_speedup["summary"]["median_speedup"]
            ),
            "checkpoint_ladder_cache_equivalence": bool(
                ladder_speedup["transition_equivalence"]["equivalence_pass"]
            ),
            "checkpoint_ladder_cache_speedup": float(
                ladder_speedup["speedup"]
            ),
            "simulation_only_data": True,
            "external_market_data_used": False,
            "optimization_equivalence_preflight_pass": bool(
                optimization_preflight["all_pass"]
            ),
            "wall_clock_seconds": time.perf_counter() - started,
        }
        hard_gates = (
            validation["source_tree_unchanged"],
            validation["action_contract_unchanged"],
            validation["branch_state_count_is_360"],
            validation["paired_rollout_count_is_9720"],
            validation["dataset_byte_identical"],
            validation["transition_equivalence_pass"],
            validation["rollout_equivalence_pass"],
            validation["target_equivalence_pass"],
            validation["optimal_action_set_equality_rate"] == 1.0,
            validation["ordinary_replica_count"] == 5,
            validation["iterative_replica_count"] == 5,
            validation["iterative_refresh_record_count"] == 15,
            validation["all_iterative_models_full_tail_equal"],
            validation["all_iterative_targets_full_tail_equal"],
            validation["all_iterative_claims_stabilization_not_convergence"],
            validation["sample_efficiency_fit_count_is_150"],
            validation["conditional_moment_dataset_hash_equal"],
            validation["conditional_sperl_replica_count"] == 5,
            validation["conditional_sperl_network_equality_count"] == 5,
            validation["policy_methods_complete"],
            validation["policy_splits_complete"],
            validation["online_selector_scenario_count"] == 40,
            validation["online_selector_full_tail_optimal_set_equality"],
            validation["timing_repetition_count"] == 5,
            validation["timing_interval_count"] == 3,
            validation["timing_all_equivalent"],
            validation["fault_gate_recovers_all_targets"],
            validation["fault_changes_ungated_target_count"] > 0,
            validation["fault_changes_ungated_action_or_set_count"] > 0,
            validation["portable_descriptor_count"] == 9,
            validation["portable_restore_pass_count"] == 9,
            validation["repository_tests_pass"],
            validation["dockerfile_present"],
            validation["compose_present"],
            validation["container_lock_present"],
            validation["step_fusion_semantic_equivalence"],
            validation["checkpoint_ladder_cache_equivalence"],
            validation["optimization_equivalence_preflight_pass"],
        )
        validation["all_hard_reproducibility_gates_pass"] = all(hard_gates)
        validation["conditional_variance_scientific_gate_pass"] = (
            validation["conditional_variance_evidence_pass_count"] == 5
        )
        write_json(PACKAGE / "FINAL_VALIDATION.json", validation)

        metric_catalog = {
            "contract": "01_contract/action_space_and_mask_contract.json",
            "paired_9720_summary": "02_branch_and_targets/paired_dataset_summary.json",
            "tie_random_margin_metrics": "04_learning_metrics/target_ties_random_baselines_and_margins.csv",
            "iterative_refresh_metrics": "03_iterative_ddqn/iteration_records.csv",
            "sample_efficiency_150_fits": "04_learning_metrics/sample_efficiency_150_fits.csv",
            "sample_efficiency_bootstrap": "04_learning_metrics/sample_efficiency_paired_hierarchical_bootstrap.csv",
            "conditional_variance_evidence": "04_learning_metrics/conditional_sperl_metadata.json",
            "policy_matrix": "05_policy_utility/policy_run_matrix.csv",
            "policy_cvar_downside": "05_policy_utility/policy_summary_cvar_downside.csv",
            "paired_vs_ordinary": "05_policy_utility/paired_vs_ordinary_hierarchical_bootstrap.csv",
            "h1_h5_h10_pipeline": "06_systems_evidence/h1_h5_h10_complete_pipeline.csv",
            "timing_ci_amortization": "06_systems_evidence/timing_hierarchical_ci_and_amortization.csv",
            "fault_injection": "06_systems_evidence/corrupted_checkpoint_target_action_fault.csv",
            "fresh_process_restore": "07_reproduction/portable_fresh_process_restore.csv",
            "performance_audit": "07_reproduction/correctness_preserving_performance_audit.json",
            "optimization_equivalence_preflight": "07_reproduction/optimization_equivalence_preflight.json",
            "final_validation": "FINAL_VALIDATION.json",
        }
        write_json(PACKAGE / "METRIC_CATALOG.json", metric_catalog)
        report = (
            "# ABIDES-FKMM trading analysis evidence package v2\n\n"
            "This directory is a fresh post-action-contract artifact. Old behavior "
            "prefixes and old counterfactual targets were not reused.\n\n"
            f"- Frozen action contract: `{start_contract_hash}`\n"
            f"- Ordinary DDQN replicas: {len(ordinary_agents)}\n"
            f"- Iterative target refresh records: {len(iteration_records)} "
            "(fixed three refreshes per seed; stabilization, not convergence)\n"
            f"- Initial paired rollout rows: {len(initial_full)} full + "
            f"{len(initial_tail)} tail\n"
            f"- Sample-efficiency fits: {sample['fit_count']}\n"
            f"- Conditional SPERL replicas: {len(sperl_critics)} full/tail pairs\n"
            f"- Policy runs: {len(policy_runs)} across ID/OOD/sparse\n"
            f"- Repeated timing: {config.end_to_end_timing_repetitions} repetitions\n"
            f"- Hard reproducibility gates: "
            f"{'PASS' if validation['all_hard_reproducibility_gates_pass'] else 'FAIL'}\n"
            f"- Conditional variance scientific gate: "
            f"{'PASS' if validation['conditional_variance_scientific_gate_pass'] else 'FAIL'}\n\n"
            "See `METRIC_CATALOG.json` for the canonical location of each result. "
            "A methodological gate can pass even when a policy is not superior; "
            "utility and non-inferiority claims must follow the reported confidence "
            "intervals rather than being forced by validation.\n"
        )
        (PACKAGE / "README.md").write_text(report, encoding="utf-8")
        write_csv(PACKAGE / "PACKAGE_MANIFEST.csv", package_manifest())
        log(
            "completed fresh package; hard gates="
            f"{validation['all_hard_reproducibility_gates_pass']}, "
            "conditional variance="
            f"{validation['conditional_variance_scientific_gate_pass']}"
        )
        return 0 if validation["all_hard_reproducibility_gates_pass"] else 2
    except Exception:
        error = traceback.format_exc()
        log(error)
        write_json(
            PACKAGE / "FAILED_RUN.json",
            {
                "failed": True,
                "traceback": error,
                "source_tree_unchanged": source_tree_hash() == start_source_hash,
                "action_contract_unchanged": contract_sha256()
                == start_contract_hash,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        write_csv(PACKAGE / "PACKAGE_MANIFEST.csv", package_manifest())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
