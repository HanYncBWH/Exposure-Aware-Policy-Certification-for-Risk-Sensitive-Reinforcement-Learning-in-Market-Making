#!/usr/bin/env python3
"""Lock the fresh-confirmatory attribution design before ledger replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_ROOT = (
    ROOT
    / "experiment_trading_analysis"
    / "package"
    / "08_environment_guided_online_policy"
)
CONFIRMATORY = EVIDENCE_ROOT / "02_confirmatory_online_h1_k4_n10"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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
    result_directories = [
        result_root / "02_ledger",
        result_root / "03_component_inference",
        result_root / "04_validation",
        result_root / "05_provenance",
    ]
    if any(path.exists() for path in result_directories):
        raise RuntimeError("fresh attribution results already exist before contract lock")

    input_paths = {
        "original_confirmatory_contract": EVIDENCE_ROOT
        / "01_locked_confirmatory_contract"
        / "confirmatory_contract_h1_k4_n10.json",
        "confirmatory_gate": CONFIRMATORY / "confirmatory_gate.json",
        "policy_runs": CONFIRMATORY / "policy_runs.csv",
        "ordinary_steps": CONFIRMATORY / "ordinary_steps.csv",
        "selector_steps": CONFIRMATORY / "selector_steps.csv",
    }
    source_paths = {
        "attribution.py": ROOT / "ai_rl_continuation" / "attribution.py",
        "fresh_attribution.py": ROOT
        / "ai_rl_continuation"
        / "fresh_attribution.py",
        "trace_recorder.py": ROOT / "src" / "abides_fkmm" / "trace_recorder.py",
        "accounting.py": ROOT / "src" / "abides_fkmm" / "accounting.py",
        "runner.py": ROOT
        / "experiment_trading_analysis"
        / "run_fresh_confirmatory_attribution.py",
        "contract_locker.py": Path(__file__).resolve(),
    }
    missing = [str(path) for path in (*input_paths.values(), *source_paths.values()) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing locked inputs or sources: {missing}")

    policy_runs = read_csv(input_paths["policy_runs"])
    ordinary_steps = read_csv(input_paths["ordinary_steps"])
    selector_steps = read_csv(input_paths["selector_steps"])
    ordinary_runs = [row for row in policy_runs if row["method"] == "Ordinary-DDQN"]
    planner_runs = [row for row in policy_runs if row["method"] != "Ordinary-DDQN"]
    split_counts = {
        split: len(
            {
                int(row["scenario_seed"])
                for row in planner_runs
                if row["evaluation_split"] == split
            }
        )
        for split in ("ID", "OOD", "sparse")
    }
    expected_counts = {
        "policy_runs": 180,
        "ordinary_runs": 150,
        "planner_runs": 30,
        "ordinary_steps": 4500,
        "selector_steps": 900,
        "scenario_clusters_per_split": 10,
        "ordinary_models_per_scenario": 5,
        "planner_trajectories_per_scenario": 1,
        "decisions_per_episode": 30,
    }
    observed_counts = {
        "policy_runs": len(policy_runs),
        "ordinary_runs": len(ordinary_runs),
        "planner_runs": len(planner_runs),
        "ordinary_steps": len(ordinary_steps),
        "selector_steps": len(selector_steps),
        "scenario_clusters": split_counts,
    }
    if (
        len(policy_runs) != 180
        or len(ordinary_runs) != 150
        or len(planner_runs) != 30
        or len(ordinary_steps) != 4500
        or len(selector_steps) != 900
        or any(value != 10 for value in split_counts.values())
    ):
        raise ValueError(f"unexpected confirmatory data counts: {observed_counts}")

    payload = {
        "schema": "abides_fkmm_fresh_confirmatory_attribution_contract_v1",
        "locked_before_execution": True,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim": "The economic components reconstructed from the 180 fresh confirmatory trajectories close exactly to the stored canonical objective and identify the components behind the fresh online-planner gain.",
        "source_experiment": "fresh-seed H=1 K=4 independent-fork confirmatory evaluation",
        "expected_counts": expected_counts,
        "observed_counts_at_lock": observed_counts,
        "primary_split": "ID",
        "secondary_splits": ["OOD", "sparse"],
        "closure": {
            "identity": "J = spread_capture + post_fill_move + inventory_mtm + maker_rebate - transaction_fee - terminal_liquidation_cost - inventory_penalty",
            "episode_absolute_tolerance": 1.0e-6,
            "stored_replay_absolute_tolerance": 1.0e-6,
            "terminal_convention": "Use the confirmatory TraceRunner accounting; terminal liquidation is excluded from regular fills and charged exactly once.",
        },
        "signed_components": [
            "spread_capture",
            "post_fill_move",
            "inventory_mtm",
            "maker_rebate",
            "transaction_fee",
            "terminal_liquidation",
            "inventory_penalty",
        ],
        "inference": {
            "reference": "Ordinary-DDQN",
            "comparator": "Online-Selector-H1-IndependentFork-K4",
            "ordinary_within_scenario_rule": "mean across the five frozen Ordinary-DDQN model seeds before resampling",
            "planner_within_scenario_rule": "one frozen planner trajectory",
            "resampling_unit": "scenario_cluster",
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 20260812,
            "reported_statistics": [
                "mean paired difference",
                "95% scenario-cluster bootstrap confidence interval",
                "positive scenario count",
                "negative scenario count",
            ],
        },
        "gates": {
            "all_180_replays_equivalent": True,
            "all_episode_and_interval_closures_within_tolerance": True,
            "all_bootstrap_draw_component_sums_close_to_objective": True,
            "primary_ID_reconstructed_objective_ci_lower_greater_than_zero": True,
            "mechanism_significance_is_reported_not_forced": True,
        },
        "input_sha256": {name: file_sha256(path) for name, path in input_paths.items()},
        "source_sha256": {name: file_sha256(path) for name, path in source_paths.items()},
        "input_paths": {
            name: path.relative_to(EVIDENCE_ROOT).as_posix()
            for name, path in input_paths.items()
        },
    }
    write_json(output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
