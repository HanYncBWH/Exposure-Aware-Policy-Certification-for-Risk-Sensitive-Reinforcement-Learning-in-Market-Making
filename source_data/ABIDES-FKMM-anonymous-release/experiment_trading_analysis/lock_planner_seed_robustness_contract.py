#!/usr/bin/env python3
"""Lock an ID-only alternative-planning-seed robustness panel."""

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
    if (result_root / "02_results").exists():
        raise RuntimeError("planner-seed robustness results exist before contract lock")
    confirmatory = EVIDENCE_ROOT / "02_confirmatory_online_h1_k4_n10"
    original_contract_path = (
        EVIDENCE_ROOT
        / "01_locked_confirmatory_contract"
        / "confirmatory_contract_h1_k4_n10.json"
    )
    input_paths = {
        "original_confirmatory_contract": original_contract_path,
        "confirmatory_gate": confirmatory / "confirmatory_gate.json",
        "confirmatory_policy_runs": confirmatory / "policy_runs.csv",
        "confirmatory_selector_steps": confirmatory / "selector_steps.csv",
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
        "runner.py": ROOT
        / "experiment_trading_analysis"
        / "run_planner_seed_robustness.py",
        "contract_locker.py": Path(__file__).resolve(),
    }
    missing = [str(path) for path in (*input_paths.values(), *source_paths.values()) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing robustness inputs or sources: {missing}")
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
    model_hashes = {name: file_sha256(path) for name, path in model_paths.items()}
    if model_hashes != original_contract["frozen_artifact_sha256"]:
        raise RuntimeError("frozen models differ from the original confirmatory contract")
    payload = {
        "schema": "abides_fkmm_planner_seed_robustness_contract_v1",
        "locked_before_execution": True,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim": "The ID policy advantage is robust to replacing the original K=4 planning-fork streams with three predeclared alternative planner seeds.",
        "scope": "post-confirmatory Monte Carlo decision robustness on the same ten fresh ID scenario clusters",
        "original_planner_seed": 20260808,
        "alternative_planner_seeds": [20260809, 20260810, 20260811],
        "planning_mode": "independent_forks",
        "rollout_horizon": 1,
        "planning_replications": 4,
        "scenario_partitions": {"test_id": original_contract["scenario_partitions"]["test_id"]},
        "inference": {
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 20260816,
            "per_seed_offsets": {
                "20260809": 0,
                "20260810": 10,
                "20260811": 20,
            },
            "planner_seed_average_offset": 100,
            "resampling_unit": "scenario cluster after averaging Ordinary model seeds",
        },
        "gates": {
            "planner_seed_average_ci_lower_greater_than_zero": True,
            "all_three_seed_specific_mean_differences_positive": True,
            "at_least_two_of_three_seed_specific_ci_lowers_greater_than_zero": True,
            "all_rng_isolation_and_action_validity_audits_pass": True,
        },
        "frozen_artifact_sha256": model_hashes,
        "input_sha256": {name: file_sha256(path) for name, path in input_paths.items()},
        "source_sha256": {name: file_sha256(path) for name, path in source_paths.items()},
    }
    write_json(output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
