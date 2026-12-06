#!/usr/bin/env python3
"""Evaluate three locked alternative K=4 planning-fork seeds on fresh ID scenarios."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap

bootstrap()

from ai_rl_continuation.config import AIRLConfig
from ai_rl_continuation.ddqn import DDQNPolicy, load_ddqn_agent
from ai_rl_continuation.matched_control import scenario_paired_policy_bootstrap
from ai_rl_continuation.nonclairvoyant import evaluate_rng_isolated_rollout_selector


PACKAGE = ROOT / "experiment_trading_analysis" / "package"
EVIDENCE_ROOT = PACKAGE / "08_environment_guided_online_policy"
CONFIRMATORY = EVIDENCE_ROOT / "02_confirmatory_online_h1_k4_n10"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_json(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean_json(item) for item in value]
    return value.item() if hasattr(value, "item") else str(value)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean_json(payload), indent=2, sort_keys=True, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )


def csv_value(value: Any) -> Any:
    value = clean_json(value)
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return value


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    values = [dict(row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not values:
        path.write_text("", encoding="utf-8")
        return
    columns: list[str] = []
    for row in values:
        for key in row:
            if key not in columns:
                columns.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in values:
            writer.writerow({column: csv_value(row.get(column)) for column in columns})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def method_for_seed(seed: int) -> str:
    return f"Online-Selector-H1-IndependentFork-K4-PlannerSeed{int(seed)}"


def action_agreement_rows(
    original_steps: list[dict[str, str]],
    alternative_steps: list[dict[str, Any]],
    seeds: list[int],
) -> list[dict[str, Any]]:
    original = {
        (int(row["scenario_seed"]), int(row["decision_index"])): int(
            row["requested_action"]
        )
        for row in original_steps
        if row["evaluation_split"] == "ID"
    }
    output: list[dict[str, Any]] = []
    for planner_seed in seeds:
        rows = [
            row
            for row in alternative_steps
            if int(row["planner_replication_seed"]) == int(planner_seed)
        ]
        agreements = sum(
            original[(int(row["scenario_seed"]), int(row["decision_index"]))]
            == int(row["requested_action"])
            for row in rows
        )
        output.append(
            {
                "comparison": f"planner_seed_{planner_seed}_vs_original_20260808",
                "planner_seed": int(planner_seed),
                "decision_count": len(rows),
                "same_selected_action_count": agreements,
                "different_selected_action_count": len(rows) - agreements,
                "selected_action_agreement_rate": agreements / max(1, len(rows)),
            }
        )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    contract_path = args.contract.resolve()
    output = args.output_directory.resolve()
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("schema") != "abides_fkmm_planner_seed_robustness_contract_v1":
        raise ValueError("unsupported planner-seed robustness contract")
    if not bool(contract.get("locked_before_execution")):
        raise ValueError("planner-seed robustness contract was not locked")
    if output.exists():
        raise RuntimeError("refusing to overwrite planner-seed robustness results")
    output.mkdir(parents=True, exist_ok=False)

    original_contract_path = (
        EVIDENCE_ROOT
        / "01_locked_confirmatory_contract"
        / "confirmatory_contract_h1_k4_n10.json"
    )
    input_paths = {
        "original_confirmatory_contract": original_contract_path,
        "confirmatory_gate": CONFIRMATORY / "confirmatory_gate.json",
        "confirmatory_policy_runs": CONFIRMATORY / "policy_runs.csv",
        "confirmatory_selector_steps": CONFIRMATORY / "selector_steps.csv",
    }
    source_paths = {
        "nonclairvoyant.py": ROOT / "ai_rl_continuation" / "nonclairvoyant.py",
        "matched_control.py": ROOT / "ai_rl_continuation" / "matched_control.py",
        "ddqn.py": ROOT / "ai_rl_continuation" / "ddqn.py",
        "branching.py": ROOT / "ai_rl_continuation" / "branching.py",
        "conditional_sperl.py": ROOT
        / "ai_rl_continuation"
        / "conditional_sperl.py",
        "action_contract.py": ROOT / "src" / "abides_fkmm" / "action_contract.py",
        "runner.py": Path(__file__).resolve(),
        "contract_locker.py": ROOT
        / "experiment_trading_analysis"
        / "lock_planner_seed_robustness_contract.py",
    }
    observed_inputs = {name: file_sha256(path) for name, path in input_paths.items()}
    observed_sources = {name: file_sha256(path) for name, path in source_paths.items()}
    if observed_inputs != contract["input_sha256"]:
        raise RuntimeError("robustness inputs differ from the locked contract")
    if observed_sources != contract["source_sha256"]:
        raise RuntimeError("robustness sources differ from the locked contract")

    selected = json.loads(
        (PACKAGE / "04_learning_metrics" / "selected_behavior_policy.json").read_text(
            encoding="utf-8"
        )
    )
    selected_seed = int(selected["training_seed"])
    iterative_path = (
        PACKAGE
        / "03_iterative_ddqn"
        / f"seed_{selected_seed}"
        / "iteration_3"
        / "model_full.pt"
    )
    model_paths = {
        "iterative_model": iterative_path,
        **{
            f"ordinary_model_seed_{seed}": PACKAGE
            / "models"
            / f"ordinary_ddqn_seed_{seed}.pt"
            for seed in range(5)
        },
    }
    observed_models = {name: file_sha256(path) for name, path in model_paths.items()}
    if observed_models != contract["frozen_artifact_sha256"]:
        raise RuntimeError("frozen models differ from robustness contract")
    config = replace(
        AIRLConfig(),
        rollout_selector_horizon=int(contract["rollout_horizon"]),
        bootstrap_resamples=int(contract["inference"]["bootstrap_resamples"]),
        parallel_worker_count=max(1, int(args.max_workers)),
    )
    iterative_agent, _metadata = load_ddqn_agent(
        iterative_path,
        learning_rate=config.online_ddqn_learning_rate,
        deterministic=config.deterministic_torch,
    )
    rollout_policy = DDQNPolicy(
        iterative_agent, f"frozen-iterative-seed-{selected_seed}"
    )
    pairs = [
        ("heterogeneous", int(seed))
        for seed in contract["scenario_partitions"]["test_id"]
    ]
    alternative_seeds = [int(seed) for seed in contract["alternative_planner_seeds"]]
    all_runs: list[dict[str, Any]] = []
    all_queries: list[dict[str, Any]] = []
    all_steps: list[dict[str, Any]] = []
    for index, planner_seed in enumerate(alternative_seeds, start=1):
        print(
            f"Planner-seed robustness {index}/{len(alternative_seeds)}: {planner_seed}",
            flush=True,
        )
        runs, queries, steps = evaluate_rng_isolated_rollout_selector(
            config,
            pairs,
            rollout_policy=rollout_policy,
            bootstrap_agent=iterative_agent,
            planning_mode=str(contract["planning_mode"]),
            planning_replications=int(contract["planning_replications"]),
            planner_seed=int(planner_seed),
            max_workers=config.parallel_worker_count,
        )
        method = method_for_seed(planner_seed)
        for collection in (runs, queries, steps):
            for row in collection:
                row["method"] = method
                row["planner_replication_seed"] = int(planner_seed)
                row["evaluation_split"] = "ID"
        all_runs.extend(runs)
        all_queries.extend(queries)
        all_steps.extend(steps)

    confirmatory_rows = read_csv(CONFIRMATORY / "policy_runs.csv")
    ordinary_rows = [
        dict(row)
        for row in confirmatory_rows
        if row["evaluation_split"] == "ID" and row["method"] == "Ordinary-DDQN"
    ]
    inference = contract["inference"]
    per_seed_contrasts: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    for planner_seed in alternative_seeds:
        rows = ordinary_rows + [
            row
            for row in all_runs
            if int(row["planner_replication_seed"]) == planner_seed
        ]
        summary, scenarios = scenario_paired_policy_bootstrap(
            rows,
            comparator_method=method_for_seed(planner_seed),
            reference_method="Ordinary-DDQN",
            evaluation_splits=("ID",),
            resamples=int(inference["bootstrap_resamples"]),
            seed=int(inference["bootstrap_seed"])
            + int(inference["per_seed_offsets"][str(planner_seed)]),
        )
        per_seed_contrasts.extend(summary)
        scenario_rows.extend(scenarios)

    average_method = "AlternativePlannerSeedAverage-H1-K4"
    averaged_rows = [dict(row) for row in all_runs]
    for row in averaged_rows:
        row["method"] = average_method
    average_contrast, average_scenarios = scenario_paired_policy_bootstrap(
        ordinary_rows + averaged_rows,
        comparator_method=average_method,
        reference_method="Ordinary-DDQN",
        evaluation_splits=("ID",),
        resamples=int(inference["bootstrap_resamples"]),
        seed=int(inference["bootstrap_seed"])
        + int(inference["planner_seed_average_offset"]),
    )
    scenario_rows.extend(average_scenarios)
    agreement = action_agreement_rows(
        read_csv(CONFIRMATORY / "selector_steps.csv"),
        all_steps,
        alternative_seeds,
    )
    write_csv(output / "alternative_planner_seed_runs.csv", all_runs)
    write_csv(output / "alternative_planner_seed_queries.csv", all_queries)
    write_csv(output / "alternative_planner_seed_steps.csv", all_steps)
    write_csv(output / "per_seed_paired_contrasts.csv", per_seed_contrasts)
    write_csv(output / "planner_seed_average_contrast.csv", average_contrast)
    write_csv(output / "scenario_seed_robustness_differences.csv", scenario_rows)
    write_csv(output / "action_agreement_vs_original_seed.csv", agreement)

    all_means_positive = all(
        float(row["mean_paired_difference"]) > 0.0 for row in per_seed_contrasts
    )
    significant_seed_count = sum(
        bool(row["positive_difference_supported"]) for row in per_seed_contrasts
    )
    average_pass = bool(average_contrast[0]["positive_difference_supported"])
    rng_failures = sum(
        not bool(row["planning_execution_rng_isolated"]) for row in all_queries
    )
    invalid_steps = sum(not bool(row["action_valid"]) for row in all_steps)
    gate = {
        "schema": "abides_fkmm_planner_seed_robustness_gate_v1",
        "contract_path": str(contract_path),
        "contract_sha256": file_sha256(contract_path),
        "alternative_planner_seeds": alternative_seeds,
        "scenario_clusters": 10,
        "run_count": len(all_runs),
        "query_count": len(all_queries),
        "step_count": len(all_steps),
        "per_seed_contrasts": per_seed_contrasts,
        "planner_seed_average_contrast": average_contrast[0],
        "all_seed_specific_mean_differences_positive": all_means_positive,
        "seed_specific_significant_count": significant_seed_count,
        "at_least_two_seed_specific_ci_gates_pass": significant_seed_count >= 2,
        "planner_seed_average_gate_pass": average_pass,
        "planning_execution_rng_isolation_failures": rng_failures,
        "invalid_action_steps": invalid_steps,
        "planner_seed_robustness_gate_pass": bool(
            all_means_positive
            and significant_seed_count >= 2
            and average_pass
            and rng_failures == 0
            and invalid_steps == 0
        ),
        "action_agreement_vs_original_seed": agreement,
        "input_sha256": observed_inputs,
        "source_sha256": observed_sources,
        "frozen_artifact_sha256": observed_models,
    }
    write_json(output / "planner_seed_robustness_gate.json", gate)
    print(json.dumps(clean_json(gate), indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
