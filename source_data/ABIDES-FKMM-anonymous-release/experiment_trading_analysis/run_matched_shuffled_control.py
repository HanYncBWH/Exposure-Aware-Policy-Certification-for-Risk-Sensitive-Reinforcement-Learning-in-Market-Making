#!/usr/bin/env python3
"""Run a fresh-scenario H=1/K=4 matched shuffled-target control."""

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
from ai_rl_continuation.nonclairvoyant import (
    evaluate_rng_isolated_rollout_selector,
)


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


def evaluation_pairs(
    partitions: Mapping[str, list[int]],
) -> tuple[list[tuple[str, int]], dict[tuple[str, int], str]]:
    specifications = (
        ("ID", "heterogeneous", "test_id"),
        ("OOD", "high_intensity_thin_liquidity", "test_ood"),
        ("sparse", "sparse_baseline", "sparse_robustness"),
    )
    pairs: list[tuple[str, int]] = []
    split_by_pair: dict[tuple[str, int], str] = {}
    for split, profile, key in specifications:
        for seed in partitions[key]:
            pair = (profile, int(seed))
            pairs.append(pair)
            split_by_pair[pair] = split
    return pairs, split_by_pair


def add_splits(
    rows: Iterable[dict[str, Any]],
    split_by_pair: Mapping[tuple[str, int], str],
) -> None:
    for row in rows:
        row["evaluation_split"] = split_by_pair[
            (str(row["market_profile"]), int(row["scenario_seed"]))
        ]


def action_divergence(
    independent_steps: list[dict[str, str]],
    shuffled_steps: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    independent = {
        (
            str(row["evaluation_split"]),
            int(row["scenario_seed"]),
            int(row["decision_index"]),
        ): int(row["requested_action"])
        for row in independent_steps
    }
    output: list[dict[str, Any]] = []
    for split in ("ID", "OOD", "sparse"):
        rows = [row for row in shuffled_steps if row["evaluation_split"] == split]
        agreements = 0
        for row in rows:
            key = (
                split,
                int(row["scenario_seed"]),
                int(row["decision_index"]),
            )
            agreements += int(
                independent[key] == int(row["requested_action"])
            )
        output.append(
            {
                "evaluation_split": split,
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
    if contract.get("schema") != "abides_fkmm_matched_shuffled_control_contract_v1":
        raise ValueError("unsupported matched-control contract schema")
    if not bool(contract.get("locked_before_execution")):
        raise ValueError("matched-control contract was not locked before execution")
    if output.exists():
        raise RuntimeError("refusing to overwrite matched-control results")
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
        "evaluation.py": ROOT / "ai_rl_continuation" / "evaluation.py",
        "branching.py": ROOT / "ai_rl_continuation" / "branching.py",
        "conditional_sperl.py": ROOT
        / "ai_rl_continuation"
        / "conditional_sperl.py",
        "action_contract.py": ROOT / "src" / "abides_fkmm" / "action_contract.py",
        "runner.py": Path(__file__).resolve(),
        "contract_locker.py": ROOT
        / "experiment_trading_analysis"
        / "lock_matched_shuffled_control_contract.py",
    }
    observed_inputs = {name: file_sha256(path) for name, path in input_paths.items()}
    observed_sources = {name: file_sha256(path) for name, path in source_paths.items()}
    if observed_inputs != contract["input_sha256"]:
        raise RuntimeError("matched-control inputs differ from the locked contract")
    if observed_sources != contract["source_sha256"]:
        raise RuntimeError("matched-control sources differ from the locked contract")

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
        raise RuntimeError("frozen models differ from the matched-control contract")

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
    pairs, split_by_pair = evaluation_pairs(contract["scenario_partitions"])
    shuffled_runs, shuffled_queries, shuffled_steps = (
        evaluate_rng_isolated_rollout_selector(
            config,
            pairs,
            rollout_policy=rollout_policy,
            bootstrap_agent=iterative_agent,
            planning_mode=str(contract["planning_mode"]),
            planning_replications=int(contract["planning_replications"]),
            planner_seed=int(contract["planner_seed"]),
            max_workers=config.parallel_worker_count,
        )
    )
    add_splits(shuffled_runs, split_by_pair)
    add_splits(shuffled_queries, split_by_pair)
    add_splits(shuffled_steps, split_by_pair)

    confirmatory_rows = read_csv(CONFIRMATORY / "policy_runs.csv")
    ordinary_method = "Ordinary-DDQN"
    independent_method = "Online-Selector-H1-IndependentFork-K4"
    shuffled_method = str(shuffled_runs[0]["method"])
    matched_rows: list[dict[str, Any]] = [dict(row) for row in confirmatory_rows]
    matched_rows.extend(shuffled_runs)
    inference = contract["inference"]
    base_seed = int(inference["bootstrap_seed"])
    offsets = inference["contrast_seed_offsets"]
    shuffled_vs_ordinary, scenario_a = scenario_paired_policy_bootstrap(
        matched_rows,
        comparator_method=shuffled_method,
        reference_method=ordinary_method,
        resamples=int(inference["bootstrap_resamples"]),
        seed=base_seed + int(offsets["shuffled_minus_ordinary"]),
    )
    independent_vs_shuffled, scenario_b = scenario_paired_policy_bootstrap(
        matched_rows,
        comparator_method=independent_method,
        reference_method=shuffled_method,
        resamples=int(inference["bootstrap_resamples"]),
        seed=base_seed + int(offsets["independent_minus_shuffled"]),
    )
    contrasts = shuffled_vs_ordinary + independent_vs_shuffled
    scenario_differences = scenario_a + scenario_b
    divergence = action_divergence(
        read_csv(CONFIRMATORY / "selector_steps.csv"), shuffled_steps
    )

    write_csv(output / "shuffled_policy_runs.csv", shuffled_runs)
    write_csv(output / "shuffled_selector_queries.csv", shuffled_queries)
    write_csv(output / "shuffled_selector_steps.csv", shuffled_steps)
    write_csv(output / "matched_policy_runs.csv", matched_rows)
    write_csv(output / "paired_matched_contrasts.csv", contrasts)
    write_csv(output / "scenario_matched_differences.csv", scenario_differences)
    write_csv(output / "action_divergence_summary.csv", divergence)

    primary_split = str(contract["primary_split"])
    primary_shuffled = next(
        row
        for row in shuffled_vs_ordinary
        if row["evaluation_split"] == primary_split
    )
    primary_mapping = next(
        row
        for row in independent_vs_shuffled
        if row["evaluation_split"] == primary_split
    )
    mapping_advantage_pass = bool(primary_mapping["positive_difference_supported"])
    shuffled_non_superiority_pass = not bool(
        primary_shuffled["positive_difference_supported"]
    )
    query_isolation_failures = sum(
        not bool(row["planning_execution_rng_isolated"])
        for row in shuffled_queries
    )
    invalid_action_steps = sum(not bool(row["action_valid"]) for row in shuffled_steps)
    gate = {
        "schema": "abides_fkmm_matched_shuffled_control_gate_v1",
        "contract_path": str(contract_path),
        "contract_sha256": file_sha256(contract_path),
        "planning_mode": contract["planning_mode"],
        "rollout_horizon": contract["rollout_horizon"],
        "planning_replications": contract["planning_replications"],
        "planner_seed": contract["planner_seed"],
        "scenario_count": len(shuffled_runs),
        "selector_query_count": len(shuffled_queries),
        "selector_step_count": len(shuffled_steps),
        "planning_execution_rng_isolation_failures": query_isolation_failures,
        "invalid_action_steps": invalid_action_steps,
        "primary_shuffled_minus_ordinary": primary_shuffled,
        "primary_independent_minus_shuffled": primary_mapping,
        "correct_mapping_advantage_gate_pass": mapping_advantage_pass,
        "shuffled_non_superiority_gate_pass": shuffled_non_superiority_pass,
        "shuffled_strictly_worse_than_ordinary": bool(
            primary_shuffled["negative_difference_supported"]
        ),
        "matched_control_evidence_gate_pass": bool(
            mapping_advantage_pass
            and shuffled_non_superiority_pass
            and query_isolation_failures == 0
            and invalid_action_steps == 0
        ),
        "all_contrasts": contrasts,
        "action_divergence": divergence,
        "input_sha256": observed_inputs,
        "source_sha256": observed_sources,
        "frozen_artifact_sha256": observed_models,
    }
    write_json(output / "matched_control_gate.json", gate)
    print(json.dumps(clean_json(gate), indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
