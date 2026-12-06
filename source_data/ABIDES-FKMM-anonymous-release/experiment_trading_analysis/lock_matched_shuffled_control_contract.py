#!/usr/bin/env python3
"""Lock an H=1/K=4 shuffled-target control on the fresh scenario partitions."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "experiment_trading_analysis" / "package"
EVIDENCE_ROOT = PACKAGE / "08_environment_guided_online_policy"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output.resolve()
    result_root = output.parent.parent
    result_directory = result_root / "02_results"
    if result_directory.exists():
        raise RuntimeError("matched-control results exist before contract lock")
    original_contract_path = (
        EVIDENCE_ROOT
        / "01_locked_confirmatory_contract"
        / "confirmatory_contract_h1_k4_n10.json"
    )
    confirmatory_directory = EVIDENCE_ROOT / "02_confirmatory_online_h1_k4_n10"
    input_paths = {
        "original_confirmatory_contract": original_contract_path,
        "confirmatory_gate": confirmatory_directory / "confirmatory_gate.json",
        "confirmatory_policy_runs": confirmatory_directory / "policy_runs.csv",
        "confirmatory_selector_steps": confirmatory_directory / "selector_steps.csv",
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
        "runner.py": ROOT
        / "experiment_trading_analysis"
        / "run_matched_shuffled_control.py",
        "contract_locker.py": Path(__file__).resolve(),
    }
    missing = [str(path) for path in (*input_paths.values(), *source_paths.values()) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing matched-control inputs or sources: {missing}")
    original_contract = json.loads(original_contract_path.read_text(encoding="utf-8"))
    model_paths = {
        "iterative_model": PACKAGE
        / "03_iterative_ddqn"
        / "seed_1"
        / "iteration_3"
        / "model_full.pt",
        **{
            f"ordinary_model_seed_{seed}": PACKAGE
            / "models"
            / f"ordinary_ddqn_seed_{seed}.pt"
            for seed in range(5)
        },
    }
    observed_models = {name: file_sha256(path) for name, path in model_paths.items()}
    if observed_models != original_contract["frozen_artifact_sha256"]:
        raise RuntimeError("frozen model hashes differ from the original confirmatory contract")
    payload = {
        "schema": "abides_fkmm_matched_shuffled_control_contract_v1",
        "locked_before_execution": True,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim": "Correct action-to-future mapping is necessary for the fresh confirmatory planner gain.",
        "source_confirmatory_contract_sha256": file_sha256(original_contract_path),
        "planning_mode": "shuffled_targets",
        "rollout_horizon": 1,
        "planning_replications": 4,
        "planner_seed": 20260808,
        "scenario_partitions": original_contract["scenario_partitions"],
        "primary_split": "ID",
        "secondary_splits": ["OOD", "sparse"],
        "matched_factors": [
            "fresh scenario partitions",
            "rollout horizon H=1",
            "planning replications K=4",
            "planner seed",
            "candidate-action common random numbers",
            "frozen continuation model",
            "execution-future RNG isolation",
            "canonical objective",
        ],
        "intervention": "Rotate the action association of the K=4 rollout-mean scores within the valid action set while preserving their numerical distribution.",
        "inference": {
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 20260813,
            "contrast_seed_offsets": {
                "shuffled_minus_ordinary": 0,
                "independent_minus_shuffled": 100,
            },
            "resampling_unit": "scenario_cluster after within-method mean",
            "ordinary_rule": "mean five frozen model seeds within each scenario",
            "independent_planner_rule": "one stored confirmatory trajectory per scenario",
            "shuffled_control_rule": "one new matched-control trajectory per scenario",
        },
        "primary_gates": {
            "correct_mapping_advantage": "ID 95% CI lower bound for independent planner minus shuffled control is greater than zero",
            "shuffled_non_superiority": "ID 95% CI lower bound for shuffled control minus Ordinary-DDQN is not greater than zero",
            "both_required": True,
        },
        "frozen_artifact_sha256": observed_models,
        "input_sha256": {name: file_sha256(path) for name, path in input_paths.items()},
        "source_sha256": {name: file_sha256(path) for name, path in source_paths.items()},
    }
    write_json(output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
