#!/usr/bin/env python3
"""Replay and decompose the 180 fresh H=1/K=4 confirmatory episodes."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap

bootstrap()

from abides_fkmm.trace_recorder import TraceRunner
from abides_fkmm.trace_records import (
    CallablePolicyAdapter,
    RunContext,
    canonical_hash,
    canonical_json,
)
from ai_rl_continuation.attribution import attribute_recorded_run
from ai_rl_continuation.config import AIRLConfig, make_profile_config
from ai_rl_continuation.fresh_attribution import (
    SIGNED_OBJECTIVE_COMPONENTS,
    canonical_closure_epsilon,
    reconstructed_canonical_objective,
    scenario_paired_component_bootstrap,
)
from model.config import make_environment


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


def run_key(row: Mapping[str, Any]) -> tuple[str, int, str, int]:
    return (
        str(row["method"]),
        int(row["training_seed"]),
        str(row["market_profile"]),
        int(row["scenario_seed"]),
    )


def load_tasks() -> list[dict[str, Any]]:
    policy_rows = read_csv(CONFIRMATORY / "policy_runs.csv")
    expected = {run_key(row): row for row in policy_rows}
    grouped: dict[tuple[str, int, str, int], list[dict[str, str]]] = {}
    for filename in ("ordinary_steps.csv", "selector_steps.csv"):
        for row in read_csv(CONFIRMATORY / filename):
            grouped.setdefault(run_key(row), []).append(row)
    if set(grouped) != set(expected):
        raise ValueError(
            f"frozen action coverage mismatch: steps={len(grouped)}, runs={len(expected)}"
        )
    tasks: list[dict[str, Any]] = []
    for key, rows in grouped.items():
        ordered = sorted(rows, key=lambda row: int(row["decision_index"]))
        if len(ordered) != 30:
            raise ValueError(f"run {key} has {len(ordered)} rather than 30 decisions")
        tasks.append(
            {
                "key": key,
                "evaluation_split": str(ordered[0]["evaluation_split"]),
                "actions": [int(row["requested_action"]) for row in ordered],
                "expected_executed_actions": [
                    int(row["executed_action"]) for row in ordered
                ],
                "expected": expected[key],
            }
        )
    return sorted(tasks, key=lambda task: str(task["key"]))


def replay_worker(payload: tuple[dict[str, Any], float]) -> dict[str, Any]:
    task, tolerance = payload
    method, training_seed, profile, scenario_seed = task["key"]
    actions = [int(value) for value in task["actions"]]
    expected = task["expected"]
    config = AIRLConfig()
    environment = make_environment(
        make_profile_config(
            profile,
            checkpoint_interval=config.checkpoint_interval,
            horizon=config.horizon,
        )
    )
    action_index = 0

    def decide(_observation: Any) -> int:
        nonlocal action_index
        if action_index >= len(actions):
            raise RuntimeError("frozen trajectory requested more than 30 actions")
        action = actions[action_index]
        action_index += 1
        return action

    signature = canonical_hash(
        {
            "kind": "fresh_confirmatory_frozen_action_replay",
            "method": method,
            "training_seed": training_seed,
            "profile": profile,
            "scenario_seed": scenario_seed,
            "actions": actions,
        }
    )
    trace = TraceRunner(environment).run(
        CallablePolicyAdapter(
            decide,
            actor_kind="fresh_confirmatory_frozen_action_replay",
            policy_signature=signature,
        ),
        RunContext(
            method=method,
            gamma=0.0,
            policy_seed=max(0, int(training_seed)),
            scenario_seed=int(scenario_seed),
            horizon=config.horizon,
            policy_signature=signature,
            policy_metadata={
                "analysis_training_seed": int(training_seed),
                "frozen_action_sha256": canonical_hash(actions),
            },
        ),
    )
    if action_index != len(actions):
        raise ValueError("replay did not consume the complete action trajectory")
    metadata = {
        "method": method,
        "training_seed": int(training_seed),
        "gamma": None,
        "market_profile": profile,
        "evaluation_split": task["evaluation_split"],
        "scenario_seed": int(scenario_seed),
        "inventory_penalty_rate": config.inventory_penalty,
        "frozen_action_sha256": canonical_hash(actions),
        "formal_run_accounting_hash": trace.formal_run_accounting_hash,
    }
    for step, requested in zip(trace.step_rows, actions):
        step.update(
            {
                "market_profile": profile,
                "evaluation_split": task["evaluation_split"],
                "requested_action": requested,
                "formal_run_accounting_hash": trace.formal_run_accounting_hash,
            }
        )
    episode, intervals, fills = attribute_recorded_run(
        step_rows=trace.step_rows,
        event_rows=trace.event_rows,
        run_metadata=metadata,
        closure_tolerance=float(tolerance),
    )
    episode["reconstructed_canonical_objective"] = reconstructed_canonical_objective(
        episode
    )
    episode["canonical_component_closure_epsilon"] = canonical_closure_epsilon(
        episode
    )
    episode["stored_canonical_objective"] = float(expected["canonical_objective"])
    episode["stored_objective_reconstruction_epsilon"] = abs(
        float(expected["canonical_objective"])
        - float(episode["reconstructed_canonical_objective"])
    )
    actual_requested = [int(row["requested_action_id"]) for row in trace.action_rows]
    actual_executed = [
        int(row["environment_executable_action_id"]) for row in trace.action_rows
    ]
    expected_executed = [int(value) for value in task["expected_executed_actions"]]
    numeric_pairs = {
        "raw_net_pnl": (
            float(trace.run_row["terminal_pnl"]),
            float(expected["raw_net_pnl"]),
        ),
        "reward_sum_including_terminal": (
            float(episode["observed_terminal_pnl"]),
            float(expected["reward_sum_including_terminal"]),
        ),
        "canonical_objective": (
            float(episode["canonical_objective"]),
            float(expected["canonical_objective"]),
        ),
        "inventory_penalty": (
            float(episode["inventory_penalty"]),
            float(expected["inventory_penalty"]),
        ),
        "mean_abs_inventory": (
            float(episode["mean_abs_inventory"]),
            float(expected["mean_abs_inventory"]),
        ),
        "inventory_variance": (
            float(episode["inventory_variance"]),
            float(expected["inventory_variance"]),
        ),
        "terminal_liquidation_cost": (
            float(episode["terminal_liquidation_cost"]),
            float(expected["terminal_liquidation_cost"]),
        ),
        "maker_fill_count": (
            float(episode["maker_fill_count"]),
            float(expected["maker_fill_count"]),
        ),
        "taker_fill_count": (
            float(episode["taker_fill_count"]),
            float(expected["taker_fill_count"]),
        ),
        "fill_count": (
            float(episode["fill_count"]),
            float(expected["fill_count"]),
        ),
    }
    differences = {
        name: abs(actual - expected_value)
        for name, (actual, expected_value) in numeric_pairs.items()
    }
    action_pass = actual_requested == actions and actual_executed == expected_executed
    maximum_difference = max(differences.values())
    replay_pass = action_pass and maximum_difference <= float(tolerance)
    if not replay_pass:
        raise ValueError(
            f"fresh frozen replay equivalence failed for {task['key']}: "
            f"action_pass={action_pass}, maximum_difference={maximum_difference}"
        )
    replay_row = {
        "method": method,
        "training_seed": int(training_seed),
        "market_profile": profile,
        "evaluation_split": task["evaluation_split"],
        "scenario_seed": int(scenario_seed),
        "frozen_action_sha256": canonical_hash(actions),
        "formal_run_accounting_hash": trace.formal_run_accounting_hash,
        "requested_action_sequence_equal": actual_requested == actions,
        "executed_action_sequence_equal": actual_executed == expected_executed,
        **{f"{name}_absolute_difference": value for name, value in differences.items()},
        "maximum_numeric_absolute_difference": maximum_difference,
        "replay_tolerance": float(tolerance),
        "replay_equivalence_pass": replay_pass,
    }
    events = [
        {
            **event,
            "analysis_training_seed": int(training_seed),
            "market_profile": profile,
            "evaluation_split": task["evaluation_split"],
        }
        for event in trace.event_rows
    ]
    return {
        "episode": episode,
        "intervals": intervals,
        "fills": fills,
        "events": events,
        "replay": replay_row,
    }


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
    if contract.get("schema") != "abides_fkmm_fresh_confirmatory_attribution_contract_v1":
        raise ValueError("unsupported attribution contract schema")
    if not bool(contract.get("locked_before_execution")):
        raise ValueError("attribution contract was not locked before execution")
    directories = {
        "ledger": output / "02_ledger",
        "inference": output / "03_component_inference",
        "validation": output / "04_validation",
        "provenance": output / "05_provenance",
    }
    if any(path.exists() for path in directories.values()):
        raise RuntimeError("refusing to overwrite existing fresh-attribution results")
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=False)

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
        "fresh_attribution.py": ROOT / "ai_rl_continuation" / "fresh_attribution.py",
        "trace_recorder.py": ROOT / "src" / "abides_fkmm" / "trace_recorder.py",
        "accounting.py": ROOT / "src" / "abides_fkmm" / "accounting.py",
        "runner.py": Path(__file__).resolve(),
        "contract_locker.py": ROOT
        / "experiment_trading_analysis"
        / "lock_fresh_confirmatory_attribution_contract.py",
    }
    observed_inputs = {name: file_sha256(path) for name, path in input_paths.items()}
    observed_sources = {name: file_sha256(path) for name, path in source_paths.items()}
    if observed_inputs != contract["input_sha256"]:
        raise RuntimeError("attribution input hashes differ from the locked contract")
    if observed_sources != contract["source_sha256"]:
        raise RuntimeError("attribution source hashes differ from the locked contract")

    tolerance = float(contract["closure"]["episode_absolute_tolerance"])
    inference = contract["inference"]
    tasks = load_tasks()
    if len(tasks) != int(contract["expected_counts"]["policy_runs"]):
        raise ValueError("replay task count differs from the locked contract")
    print(f"Fresh attribution replay: {len(tasks)} frozen episodes", flush=True)
    episode_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []
    fill_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    event_count = 0
    ledger_path = directories["ledger"] / "full_event_ledger.jsonl.gz"
    with gzip.open(ledger_path, "wt", encoding="utf-8", newline="\n") as handle:
        payloads = [(task, tolerance) for task in tasks]
        with ProcessPoolExecutor(max_workers=max(1, int(args.max_workers))) as executor:
            for index, result in enumerate(
                executor.map(replay_worker, payloads, chunksize=1), start=1
            ):
                episode_rows.append(result["episode"])
                interval_rows.extend(result["intervals"])
                fill_rows.extend(result["fills"])
                replay_rows.append(result["replay"])
                for event in result["events"]:
                    handle.write(canonical_json(event) + "\n")
                    event_count += 1
                if index % 20 == 0 or index == len(tasks):
                    print(f"Fresh attribution progress: {index}/{len(tasks)}", flush=True)

    write_csv(directories["ledger"] / "episode_attribution.csv", episode_rows)
    write_csv(
        directories["ledger"] / "decision_interval_attribution.csv", interval_rows
    )
    write_csv(directories["ledger"] / "fill_event_attribution.csv", fill_rows)
    write_csv(
        directories["validation"] / "frozen_replay_equivalence.csv", replay_rows
    )
    write_json(
        directories["ledger"] / "ledger_inventory.json",
        {
            "episode_rows": len(episode_rows),
            "decision_interval_rows": len(interval_rows),
            "regular_fill_rows": len(fill_rows),
            "full_event_ledger_rows": event_count,
            "full_event_ledger_compression": "gzip",
        },
    )

    comparator = str(inference["comparator"])
    summaries, scenario_rows, bootstrap_closure = scenario_paired_component_bootstrap(
        episode_rows,
        comparator_method=comparator,
        reference_method=str(inference["reference"]),
        evaluation_splits=("ID", "OOD", "sparse"),
        resamples=int(inference["bootstrap_resamples"]),
        seed=int(inference["bootstrap_seed"]),
    )
    write_csv(
        directories["inference"] / "paired_component_bootstrap.csv", summaries
    )
    write_csv(
        directories["inference"] / "scenario_component_differences.csv",
        scenario_rows,
    )
    mechanism_summary: list[dict[str, Any]] = []
    component_names = {name for name, _source, _sign in SIGNED_OBJECTIVE_COMPONENTS}
    for split in ("ID", "OOD", "sparse"):
        rows = [
            row
            for row in summaries
            if row["evaluation_split"] == split and row["component"] in component_names
        ]
        ordered = sorted(rows, key=lambda row: row["mean_paired_difference"], reverse=True)
        mechanism_summary.append(
            {
                "evaluation_split": split,
                "dominant_positive_mean_component": ordered[0]["component"],
                "dominant_positive_mean_difference": ordered[0]["mean_paired_difference"],
                "dominant_component_ci95_low": ordered[0]["paired_difference_ci95_low"],
                "dominant_component_ci95_high": ordered[0]["paired_difference_ci95_high"],
                "dominant_component_positive_supported": ordered[0][
                    "positive_difference_supported"
                ],
                "positive_supported_components": [
                    row["component"]
                    for row in ordered
                    if row["positive_difference_supported"]
                ],
                "ordered_mean_component_differences": {
                    row["component"]: row["mean_paired_difference"] for row in ordered
                },
            }
        )
    write_json(
        directories["inference"] / "economic_mechanism_summary.json",
        mechanism_summary,
    )

    max_episode_internal = max(
        float(row["episode_accounting_closure_epsilon"]) for row in episode_rows
    )
    max_interval = max(
        max(
            float(row["raw_accounting_closure_epsilon"]),
            float(row["fair_accounting_closure_epsilon"]),
            float(row["terminal_event_closure_epsilon"]),
        )
        for row in interval_rows
    )
    max_component = max(
        float(row["canonical_component_closure_epsilon"]) for row in episode_rows
    )
    max_stored = max(
        float(row["stored_objective_reconstruction_epsilon"])
        for row in episode_rows
    )
    max_replay = max(
        float(row["maximum_numeric_absolute_difference"]) for row in replay_rows
    )
    closure_summary = {
        "closure_tolerance": tolerance,
        "maximum_episode_internal_closure_epsilon": max_episode_internal,
        "maximum_interval_closure_epsilon": max_interval,
        "maximum_episode_component_closure_epsilon": max_component,
        "maximum_stored_objective_reconstruction_epsilon": max_stored,
        "maximum_replay_numeric_absolute_difference": max_replay,
        **bootstrap_closure,
    }
    closure_summary["all_closure_gates_pass"] = all(
        float(value) <= tolerance
        for key, value in closure_summary.items()
        if key.startswith("maximum_")
    )
    write_json(directories["validation"] / "closure_summary.json", closure_summary)

    primary_objective = next(
        row
        for row in summaries
        if row["evaluation_split"] == contract["primary_split"]
        and row["component"] == "canonical_objective"
    )
    all_replay_pass = len(replay_rows) == 180 and all(
        bool(row["replay_equivalence_pass"]) for row in replay_rows
    )
    primary_objective_pass = (
        float(primary_objective["paired_difference_ci95_low"]) > 0.0
    )
    primary_mechanism = next(
        row for row in mechanism_summary if row["evaluation_split"] == "ID"
    )
    gate = {
        "schema": "abides_fkmm_fresh_confirmatory_attribution_gate_v1",
        "contract_path": str(contract_path),
        "contract_sha256": file_sha256(contract_path),
        "episode_count": len(episode_rows),
        "interval_count": len(interval_rows),
        "event_count": event_count,
        "all_replay_equivalence_pass": all_replay_pass,
        "all_closure_gates_pass": closure_summary["all_closure_gates_pass"],
        "primary_reconstructed_objective": primary_objective,
        "primary_reconstructed_objective_gate_pass": primary_objective_pass,
        "primary_mechanism": primary_mechanism,
        "primary_mechanism_significance_pass": bool(
            primary_mechanism["positive_supported_components"]
        ),
        "fresh_attribution_evidence_chain_pass": bool(
            all_replay_pass
            and closure_summary["all_closure_gates_pass"]
            and primary_objective_pass
        ),
        "mechanism_claim_rule": "Only components whose scenario-cluster CI lower bound exceeds zero are called supported positive mechanisms; other component means remain descriptive.",
        "input_sha256": observed_inputs,
        "source_sha256": observed_sources,
    }
    write_json(directories["validation"] / "attribution_gate.json", gate)
    write_json(
        directories["provenance"] / "run_metadata.json",
        {
            "command": [sys.executable, str(Path(__file__).resolve())],
            "contract_sha256": file_sha256(contract_path),
            "parallel_workers": max(1, int(args.max_workers)),
            "policy_retraining": False,
            "frozen_action_replay": True,
            "input_sha256": observed_inputs,
            "source_sha256": observed_sources,
        },
    )
    print(json.dumps(clean_json(gate), indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
