#!/usr/bin/env python3
"""Freeze fresh scenario seeds and artifacts before confirmatory MBT evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap

bootstrap()

from ai_rl_continuation.config import AIRLConfig, MARKET_PROFILES, make_profile_config
from model.config import make_environment


PACKAGE = ROOT / "experiment_trading_analysis" / "package"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def historical_policy_seeds() -> set[int]:
    path = PACKAGE / "05_policy_utility" / "policy_run_matrix.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {int(row["scenario_seed"]) for row in csv.DictReader(handle)}


def scan_fresh_seeds(
    *, start: int, stop: int, step: int, required: int, excluded: set[int]
) -> tuple[list[int], list[dict[str, Any]]]:
    selected: list[int] = []
    audit: list[dict[str, Any]] = []
    for seed in range(int(start), int(stop), int(step)):
        if seed in excluded:
            continue
        passes: dict[str, bool] = {}
        errors: dict[str, str] = {}
        for profile in sorted(MARKET_PROFILES):
            try:
                environment = make_environment(
                    make_profile_config(profile, horizon=AIRLConfig().horizon)
                )
                environment.reset(seed=int(seed))
                passes[profile] = True
            except Exception as exc:
                passes[profile] = False
                errors[profile] = f"{type(exc).__name__}: {exc}"
        audit.append(
            {
                "scenario_seed": int(seed),
                "all_profiles_reset_pass": all(passes.values()),
                "profile_pass": passes,
                "errors": errors,
            }
        )
        if all(passes.values()):
            selected.append(int(seed))
        if len(selected) >= int(required):
            break
    if len(selected) < int(required):
        raise RuntimeError(f"found {len(selected)} fresh valid seeds; required {required}")
    return selected, audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--id-count", type=int, default=10)
    parser.add_argument("--ood-count", type=int, default=10)
    parser.add_argument("--sparse-count", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=500)
    parser.add_argument("--seed-stop", type=int, default=800)
    parser.add_argument("--seed-step", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    required = int(args.id_count) + int(args.ood_count) + int(args.sparse_count)
    excluded = historical_policy_seeds()
    selected, audit = scan_fresh_seeds(
        start=int(args.seed_start),
        stop=int(args.seed_stop),
        step=int(args.seed_step),
        required=required,
        excluded=excluded,
    )
    offset = 0
    partitions: dict[str, list[int]] = {}
    for key, count in (
        ("test_id", int(args.id_count)),
        ("test_ood", int(args.ood_count)),
        ("sparse_robustness", int(args.sparse_count)),
    ):
        partitions[key] = selected[offset : offset + count]
        offset += count

    selected_behavior = json.loads(
        (PACKAGE / "04_learning_metrics" / "selected_behavior_policy.json").read_text(
            encoding="utf-8"
        )
    )
    selected_seed = int(selected_behavior["training_seed"])
    iterative_path = (
        PACKAGE
        / "03_iterative_ddqn"
        / f"seed_{selected_seed}"
        / f"iteration_{AIRLConfig().iterative_target_refreshes}"
        / "model_full.pt"
    )
    ordinary_paths = [
        PACKAGE / "models" / f"ordinary_ddqn_seed_{seed}.pt"
        for seed in AIRLConfig().rl_training_seeds
    ]
    source_paths = {
        "nonclairvoyant.py": ROOT / "ai_rl_continuation" / "nonclairvoyant.py",
        "ddqn.py": ROOT / "ai_rl_continuation" / "ddqn.py",
        "evaluation.py": ROOT / "ai_rl_continuation" / "evaluation.py",
        "branching.py": ROOT / "ai_rl_continuation" / "branching.py",
        "conditional_sperl.py": ROOT
        / "ai_rl_continuation"
        / "conditional_sperl.py",
        "action_contract.py": ROOT / "src" / "abides_fkmm" / "action_contract.py",
        "runner.py": ROOT
        / "experiment_trading_analysis"
        / "run_nonclairvoyant_selector.py",
    }
    contract = {
        "schema": "abides_fkmm_nonclairvoyant_locked_contract_v1",
        "locked_before_execution": True,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim": (
            "ABIDES-FKMM independent-future-fork online planning improves the "
            "canonical objective relative to frozen Ordinary-DDQN without "
            "access to the execution future RNG stream"
        ),
        "planning_mode": "independent_forks",
        "planning_replications": 4,
        "rollout_horizon": 1,
        "planner_seed": 20260808,
        "bootstrap_resamples": 10000,
        "minimum_clusters_per_split": 10,
        "primary_splits": ["ID"],
        "secondary_splits": ["OOD", "sparse"],
        "primary_success_rule": (
            "scenario-cluster paired bootstrap 95% CI lower bound for "
            "selector minus Ordinary-DDQN canonical objective is greater than zero"
        ),
        "scenario_partitions": partitions,
        "fresh_seed_rule": {
            "start": int(args.seed_start),
            "stop": int(args.seed_stop),
            "step": int(args.seed_step),
            "excluded_historical_policy_seed_count": len(excluded),
            "selected_seed_count": len(selected),
        },
        "scenario_preflight": audit,
        "frozen_artifact_sha256": {
            "iterative_model": file_sha256(iterative_path),
            **{
                f"ordinary_model_seed_{index}": file_sha256(path)
                for index, path in enumerate(ordinary_paths)
            },
        },
        "frozen_source_sha256": {
            name: file_sha256(path) for name, path in source_paths.items()
        },
    }
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(contract, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(contract, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
