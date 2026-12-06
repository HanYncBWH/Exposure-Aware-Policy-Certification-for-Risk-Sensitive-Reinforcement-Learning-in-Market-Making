#!/usr/bin/env python3
"""Fresh-process final gate for the economic-attribution evidence package."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate(package: Path) -> dict[str, Any]:
    package = package.resolve()
    manifest = read_csv(package / "MANIFEST.csv")
    for row in manifest:
        path = package / row["path"]
        if not path.is_file():
            raise ValueError(f"Manifest file is missing: {row['path']}")
        if path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"Manifest byte count failed: {row['path']}")
        if sha256_file(path) != row["sha256"]:
            raise ValueError(f"Manifest hash failed: {row['path']}")

    episodes = read_csv(package / "01_ledger" / "episode_attribution.csv")
    intervals = read_csv(
        package / "01_ledger" / "decision_interval_attribution.csv"
    )
    replay = read_csv(
        package / "04_validation" / "frozen_policy_replay_equivalence.csv"
    )
    h5 = read_csv(
        package
        / "03_counterfactual_linkage"
        / "h5_decision_regret_attribution.csv"
    )
    closure = json.loads(
        (
            package / "04_validation" / "accounting_closure_summary.json"
        ).read_text(encoding="utf-8")
    )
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
    if len(episodes) != 1520:
        raise ValueError(f"Episode count is {len(episodes)}, expected 1520")
    if len(intervals) != 45_600:
        raise ValueError(
            f"Decision interval count is {len(intervals)}, expected 45600"
        )
    if len(replay) != len(episodes) or not all(
        row["replay_equivalence_pass"].lower() == "true" for row in replay
    ):
        raise ValueError("Frozen-policy replay equivalence gate failed")
    if len(h5) != 360 or not all(
        row["closure_pass"].lower() == "true" for row in h5
    ):
        raise ValueError("H=5 regret linkage gate failed")
    if {row["method"] for row in episodes} != expected_methods:
        raise ValueError("Policy method matrix is incomplete")
    if {row["evaluation_split"] for row in episodes} != {"ID", "OOD", "sparse"}:
        raise ValueError("Evaluation split matrix is incomplete")

    tolerance = float(closure["absolute_tolerance"])
    maximum_episode = max(
        float(row["episode_accounting_closure_epsilon"]) for row in episodes
    )
    maximum_interval = max(
        max(
            float(row["raw_accounting_closure_epsilon"]),
            float(row["fair_accounting_closure_epsilon"]),
            float(row["terminal_event_closure_epsilon"]),
        )
        for row in intervals
    )
    maximum_h5 = max(
        float(row["target_regret_attribution_closure_epsilon"]) for row in h5
    )
    if max(maximum_episode, maximum_interval, maximum_h5) > tolerance:
        raise ValueError("An attribution closure epsilon exceeds tolerance")
    report = {
        "status": "PASS",
        "episode_count": len(episodes),
        "decision_interval_count": len(intervals),
        "h5_branch_state_count": len(h5),
        "replay_equivalent_episode_count": len(replay),
        "manifest_entries_verified": len(manifest),
        "maximum_episode_closure_epsilon": maximum_episode,
        "maximum_interval_closure_epsilon": maximum_interval,
        "maximum_h5_regret_closure_epsilon": maximum_h5,
        "closure_tolerance": tolerance,
        "fill_time_effective_spread_status": closure[
            "fill_time_effective_spread_status"
        ],
        "policy_method_count": len(expected_methods),
        "evaluation_splits": ["ID", "OOD", "sparse"],
    }
    output = package / "04_validation" / "fresh_process_validation.json"
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    report = validate(args.package)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
