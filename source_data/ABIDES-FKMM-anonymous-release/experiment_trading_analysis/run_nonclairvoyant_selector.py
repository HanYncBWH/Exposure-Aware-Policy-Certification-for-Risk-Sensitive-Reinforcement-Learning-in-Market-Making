#!/usr/bin/env python3
"""Run an RNG-isolated ABIDES-FKMM selector against frozen Ordinary DDQN models."""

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
from ai_rl_continuation.evaluation import NamedPolicy, evaluate_policy_grid
from ai_rl_continuation.nonclairvoyant import (
    PLANNING_MODES,
    evaluate_rng_isolated_rollout_selector,
)
from ai_rl_continuation.research_metrics import paired_hierarchical_policy_bootstrap


PACKAGE = ROOT / "experiment_trading_analysis" / "package"


def _clean(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_clean(payload), indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, tuple, set, dict)):
        return json.dumps(_clean(value), sort_keys=True, separators=(",", ":"))
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    values = [dict(row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in values:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in values:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluation_pairs(
    partitions: Mapping[str, list[int]], scenario_limit: int | None
) -> tuple[list[tuple[str, int]], dict[tuple[str, int], str]]:
    specifications = (
        ("ID", "heterogeneous", "test_id"),
        ("OOD", "high_intensity_thin_liquidity", "test_ood"),
        ("sparse", "sparse_baseline", "sparse_robustness"),
    )
    pairs: list[tuple[str, int]] = []
    split_by_pair: dict[tuple[str, int], str] = {}
    for split, profile, key in specifications:
        seeds = [int(seed) for seed in partitions[key]]
        if scenario_limit is not None:
            seeds = seeds[: int(scenario_limit)]
        for seed in seeds:
            pair = (profile, int(seed))
            pairs.append(pair)
            split_by_pair[pair] = split
    return pairs, split_by_pair


def add_splits(
    rows: Iterable[dict[str, Any]], split_by_pair: Mapping[tuple[str, int], str]
) -> None:
    for row in rows:
        key = (str(row["market_profile"]), int(row["scenario_seed"]))
        row["evaluation_split"] = split_by_pair[key]


def scenario_delta_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordinary: dict[tuple[str, int], list[float]] = {}
    selector: dict[tuple[str, int], float] = {}
    for row in rows:
        key = (str(row["evaluation_split"]), int(row["scenario_seed"]))
        if row["method"] == "Ordinary-DDQN":
            ordinary.setdefault(key, []).append(float(row["canonical_objective"]))
        else:
            selector[key] = float(row["canonical_objective"])
    output: list[dict[str, Any]] = []
    for split in ("ID", "OOD", "sparse"):
        deltas = [
            selector[key] - float(sum(values) / len(values))
            for key, values in ordinary.items()
            if key[0] == split and key in selector
        ]
        if not deltas:
            continue
        output.append(
            {
                "evaluation_split": split,
                "scenario_cluster_count": len(deltas),
                "mean_delta_vs_ordinary_seed_mean": float(sum(deltas) / len(deltas)),
                "minimum_delta": float(min(deltas)),
                "maximum_delta": float(max(deltas)),
                "positive_scenario_count": sum(delta > 0.0 for delta in deltas),
                "negative_scenario_count": sum(delta < 0.0 for delta in deltas),
            }
        )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--contract", type=Path)
    parser.add_argument(
        "--planning-mode", choices=PLANNING_MODES, default="independent_forks"
    )
    parser.add_argument("--planning-replications", type=int, default=4)
    parser.add_argument("--rollout-horizon", type=int, default=5)
    parser.add_argument("--planner-seed", type=int, default=20260808)
    parser.add_argument("--scenario-limit", type=int, default=2)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--bootstrap-resamples", type=int, default=5000)
    parser.add_argument("--minimum-clusters-per-split", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=True)
    contract = None
    if args.contract is not None:
        contract = json.loads(args.contract.read_text(encoding="utf-8"))
        if contract.get("schema") != "abides_fkmm_nonclairvoyant_locked_contract_v1":
            raise ValueError("unsupported confirmatory contract schema")
        if not bool(contract.get("locked_before_execution")):
            raise ValueError("confirmatory contract is not declared locked")
        planning_mode = str(contract["planning_mode"])
        planning_replications = int(contract["planning_replications"])
        rollout_horizon = int(contract["rollout_horizon"])
        planner_seed = int(contract["planner_seed"])
        bootstrap_resamples = int(contract["bootstrap_resamples"])
        minimum_clusters_per_split = int(contract["minimum_clusters_per_split"])
        partitions = contract["scenario_partitions"]
        contract_sha256 = file_sha256(args.contract)
    else:
        planning_mode = str(args.planning_mode)
        planning_replications = int(args.planning_replications)
        rollout_horizon = int(args.rollout_horizon)
        planner_seed = int(args.planner_seed)
        bootstrap_resamples = int(args.bootstrap_resamples)
        minimum_clusters_per_split = int(args.minimum_clusters_per_split)
        partitions = None
        contract_sha256 = None
    config = replace(
        AIRLConfig(),
        rollout_selector_horizon=rollout_horizon,
        bootstrap_resamples=bootstrap_resamples,
        parallel_worker_count=int(args.max_workers),
    )
    partitions_path = PACKAGE / "02_branch_and_targets" / "scenario_partitions.json"
    if partitions is None:
        partitions = json.loads(partitions_path.read_text(encoding="utf-8"))
        scenario_limit = args.scenario_limit
    else:
        scenario_limit = None
    pairs, split_by_pair = evaluation_pairs(partitions, scenario_limit)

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
        / f"iteration_{config.iterative_target_refreshes}"
        / "model_full.pt"
    )
    iterative_agent, iterative_metadata = load_ddqn_agent(
        iterative_path,
        learning_rate=config.online_ddqn_learning_rate,
        deterministic=config.deterministic_torch,
    )
    rollout_policy = DDQNPolicy(
        iterative_agent, f"frozen-iterative-seed-{selected_seed}"
    )

    ordinary_policies: list[NamedPolicy] = []
    ordinary_paths: list[Path] = []
    for seed in config.rl_training_seeds:
        path = PACKAGE / "models" / f"ordinary_ddqn_seed_{int(seed)}.pt"
        agent, _metadata = load_ddqn_agent(
            path,
            learning_rate=config.online_ddqn_learning_rate,
            deterministic=config.deterministic_torch,
        )
        ordinary_paths.append(path)
        ordinary_policies.append(NamedPolicy("Ordinary-DDQN", agent, int(seed)))

    ordinary_runs, ordinary_steps = evaluate_policy_grid(
        config,
        ordinary_policies,
        pairs,
        max_workers=config.parallel_worker_count,
    )
    selector_runs, selector_queries, selector_steps = (
        evaluate_rng_isolated_rollout_selector(
            config,
            pairs,
            rollout_policy=rollout_policy,
            bootstrap_agent=iterative_agent,
            planning_mode=planning_mode,
            planning_replications=planning_replications,
            planner_seed=planner_seed,
            max_workers=config.parallel_worker_count,
        )
    )
    add_splits(ordinary_runs, split_by_pair)
    add_splits(ordinary_steps, split_by_pair)
    add_splits(selector_runs, split_by_pair)
    add_splits(selector_queries, split_by_pair)
    add_splits(selector_steps, split_by_pair)
    policy_runs = ordinary_runs + selector_runs
    contrasts = paired_hierarchical_policy_bootstrap(
        policy_runs,
        comparator_method="Ordinary-DDQN",
        resamples=config.bootstrap_resamples,
        noninferiority_margin=config.noninferiority_margin,
        seed=planner_seed + 991,
    )
    deltas = scenario_delta_summary(policy_runs)
    minimum_cluster_gate = bool(contrasts) and all(
        int(row["scenario_cluster_count"])
        >= minimum_clusters_per_split
        for row in contrasts
    )
    pilot_signal_pass = bool(contrasts) and all(
        bool(row["superiority_pass"]) for row in contrasts
    )

    write_csv(output / "policy_runs.csv", policy_runs)
    write_csv(output / "ordinary_steps.csv", ordinary_steps)
    write_csv(output / "selector_steps.csv", selector_steps)
    write_csv(output / "selector_queries.csv", selector_queries)
    write_csv(output / "paired_vs_ordinary.csv", contrasts)
    write_csv(output / "scenario_delta_summary.csv", deltas)
    gate = {
        "schema": "abides_fkmm_nonclairvoyant_selector_pilot_v1",
        "planning_mode": planning_mode,
        "planning_execution_rng_isolated": planning_mode != "execution_stream",
        "planning_replications": planning_replications,
        "rollout_horizon": rollout_horizon,
        "planner_seed": planner_seed,
        "scenario_pairs": [
            {"market_profile": profile, "scenario_seed": seed}
            for profile, seed in pairs
        ],
        "uses_previously_evaluated_scenario_partitions": contract is None,
        "confirmatory_claim_allowed": contract is not None,
        "reason_confirmatory_claim_disallowed": (
            None
            if contract is not None
            else "pilot reuses historical test partitions; a locked fresh test is required"
        ),
        "contract_path": None if args.contract is None else str(args.contract),
        "contract_sha256": contract_sha256,
        "pilot_signal_pass": pilot_signal_pass,
        "minimum_clusters_per_split": minimum_clusters_per_split,
        "minimum_cluster_gate_pass": minimum_cluster_gate,
        "evidence_gate_pass": pilot_signal_pass
        and minimum_cluster_gate
        and planning_mode == "independent_forks",
        "contrast_rows": contrasts,
        "scenario_delta_summary": deltas,
        "model_provenance": {
            "iterative_model": str(iterative_path),
            "iterative_model_sha256": file_sha256(iterative_path),
            "iterative_online_sha256": iterative_metadata.get("online_sha256"),
            "ordinary_models": [
                {"path": str(path), "sha256": file_sha256(path)}
                for path in ordinary_paths
            ],
        },
    }
    if contract is not None:
        expected_hashes = contract["frozen_artifact_sha256"]
        observed_hashes = {
            "iterative_model": file_sha256(iterative_path),
            **{
                f"ordinary_model_seed_{index}": file_sha256(path)
                for index, path in enumerate(ordinary_paths)
            },
        }
        if observed_hashes != expected_hashes:
            raise RuntimeError("frozen model artifact hashes differ from contract")
        source_paths = {
            "nonclairvoyant.py": ROOT / "ai_rl_continuation" / "nonclairvoyant.py",
            "ddqn.py": ROOT / "ai_rl_continuation" / "ddqn.py",
            "evaluation.py": ROOT / "ai_rl_continuation" / "evaluation.py",
            "branching.py": ROOT / "ai_rl_continuation" / "branching.py",
            "conditional_sperl.py": ROOT
            / "ai_rl_continuation"
            / "conditional_sperl.py",
            "action_contract.py": ROOT / "src" / "abides_fkmm" / "action_contract.py",
            "runner.py": Path(__file__).resolve(),
        }
        observed_source_hashes = {
            name: file_sha256(path) for name, path in source_paths.items()
        }
        if observed_source_hashes != contract["frozen_source_sha256"]:
            raise RuntimeError("frozen source hashes differ from contract")
        gate["frozen_source_sha256"] = observed_source_hashes
        primary_splits = [str(value) for value in contract["primary_splits"]]
        contrast_by_split = {
            {"heterogeneous": "ID", "high_intensity_thin_liquidity": "OOD", "sparse_baseline": "sparse"}[
                str(row["market_profile"])
            ]: row
            for row in contrasts
        }
        gate["primary_splits"] = primary_splits
        gate["confirmatory_primary_gate_pass"] = all(
            split in contrast_by_split
            and int(contrast_by_split[split]["scenario_cluster_count"])
            >= minimum_clusters_per_split
            and bool(contrast_by_split[split]["superiority_pass"])
            for split in primary_splits
        )
    write_json(output / "pilot_gate.json", gate)
    print(json.dumps(_clean(gate), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
