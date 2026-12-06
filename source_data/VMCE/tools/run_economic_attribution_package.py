#!/usr/bin/env python3
"""Build the frozen-policy economic-attribution evidence package."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap

RUNTIME = bootstrap()

from abides_fkmm.trace_recorder import TraceRunner
from abides_fkmm.trace_records import (
    CallablePolicyAdapter,
    RunContext,
    canonical_hash,
    canonical_json,
)
from ai_rl_continuation.attribution import (
    DEFAULT_CLOSURE_TOLERANCE,
    attribute_interval,
    attribute_recorded_run,
)
from ai_rl_continuation.config import AIRLConfig, make_profile_config
from model.config import make_environment


BASE = ROOT / "experiment_trading_analysis"
SOURCE_PACKAGE = BASE / "package"
OUTPUT = BASE / "attribution_package"
CONTRACT = OUTPUT / "00_contract"
LEDGER = OUTPUT / "01_ledger"
POLICY = OUTPUT / "02_policy_analysis"
COUNTERFACTUAL = OUTPUT / "03_counterfactual_linkage"
VALIDATION = OUTPUT / "04_validation"
PROVENANCE = OUTPUT / "05_provenance"
LOGS = BASE / "logs"

BOOTSTRAP_RESAMPLES = 5_000
BOOTSTRAP_SEED = 20260728
REPLAY_TOLERANCE = 1.0e-6


def log(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "run_economic_attribution_package.log").open(
        "a", encoding="utf-8"
    ) as handle:
        handle.write(line + "\n")


def clean_output() -> None:
    resolved = OUTPUT.resolve()
    if resolved.parent != BASE.resolve():
        raise RuntimeError(f"refusing to clean unexpected output: {resolved}")
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    for directory in (
        CONTRACT,
        LEDGER,
        POLICY,
        COUNTERFACTUAL,
        VALIDATION,
        PROVENANCE,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def _clean_json(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean_json(item) for item in value]
    if isinstance(value, np.generic):
        return _clean_json(value.item())
    if isinstance(value, np.ndarray):
        return _clean_json(value.tolist())
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            _clean_json(payload),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _csv_value(value: Any) -> Any:
    cleaned = _clean_json(value)
    if cleaned is None:
        return ""
    if isinstance(cleaned, (dict, list)):
        return json.dumps(
            cleaned,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    return cleaned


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
            writer.writerow({column: _csv_value(row.get(column)) for column in columns})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_tree_hash() -> str:
    roots = (
        ROOT / "src",
        ROOT / "model",
        ROOT / "ai_rl_continuation",
        ROOT / "tools",
        ROOT / "tests",
        ROOT / "pyproject.toml",
    )
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(
                path
                for path in root.rglob("*.py")
                if "__pycache__" not in path.parts
            )
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(ROOT).as_posix()):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def optional_float(value: Any) -> float | None:
    text = "" if value is None else str(value).strip()
    return None if not text else float(text)


def run_key(row: Mapping[str, Any]) -> tuple[str, int, float | None, str, int]:
    return (
        str(row["method"]),
        int(row["training_seed"]),
        optional_float(row.get("gamma")),
        str(row["market_profile"]),
        int(row["scenario_seed"]),
    )


def load_replay_tasks() -> list[dict[str, Any]]:
    policy_directory = SOURCE_PACKAGE / "05_policy_utility"
    expected_rows = read_csv(policy_directory / "policy_run_matrix.csv")
    expected = {run_key(row): row for row in expected_rows}

    grouped: dict[
        tuple[str, int, float | None, str, int], list[dict[str, str]]
    ] = {}
    for row in read_csv(policy_directory / "policy_step_actions.csv"):
        grouped.setdefault(run_key(row), []).append(row)

    tasks: list[dict[str, Any]] = []
    for key, rows in grouped.items():
        ordered = sorted(rows, key=lambda row: int(row["decision_index"]))
        tasks.append(
            {
                "key": key,
                "actions": [int(row["requested_action"]) for row in ordered],
                "expected_executed_actions": [
                    int(row["executed_action"]) for row in ordered
                ],
                "evaluation_split": ordered[0]["evaluation_split"],
                "expected": expected[key],
            }
        )

    selector_rows: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in read_csv(policy_directory / "online_h5_selector_queries.csv"):
        selector_rows.setdefault(
            (str(row["market_profile"]), int(row["scenario_seed"])), []
        ).append(row)
    for (profile, scenario_seed), rows in selector_rows.items():
        key = ("Online-Rollout-Selector-H5", -1, None, profile, scenario_seed)
        ordered = sorted(rows, key=lambda row: int(row["decision_index"]))
        tasks.append(
            {
                "key": key,
                "actions": [int(row["live_selected_action"]) for row in ordered],
                "expected_executed_actions": None,
                "evaluation_split": expected[key]["evaluation_split"],
                "expected": expected[key],
            }
        )
    tasks.sort(key=lambda task: str(task["key"]))
    if len(tasks) != len(expected_rows):
        raise ValueError(
            f"Frozen action coverage is incomplete: tasks={len(tasks)}, "
            f"expected_runs={len(expected_rows)}"
        )
    if any(len(task["actions"]) != 30 for task in tasks):
        raise ValueError("Every held-out action trajectory must contain 30 decisions")
    return tasks


def _numeric_expected(row: Mapping[str, Any], key: str) -> float:
    return float(row[key])


def replay_episode_worker(task: Mapping[str, Any]) -> dict[str, Any]:
    method, training_seed, gamma, profile, scenario_seed = task["key"]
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
    index = 0

    def decide(_observation: Any) -> int:
        nonlocal index
        if index >= len(actions):
            raise RuntimeError("Frozen policy requested more actions than recorded")
        action = actions[index]
        index += 1
        return action

    signature = canonical_hash(
        {
            "kind": "frozen_heldout_action_replay",
            "method": method,
            "training_seed": training_seed,
            "gamma": gamma,
            "profile": profile,
            "scenario_seed": scenario_seed,
            "actions": actions,
        }
    )
    trace = TraceRunner(environment).run(
        CallablePolicyAdapter(
            decide,
            actor_kind="frozen_action_replay",
            policy_signature=signature,
        ),
        RunContext(
            method=method,
            gamma=0.0 if gamma is None else float(gamma),
            policy_seed=max(0, int(training_seed)),
            scenario_seed=int(scenario_seed),
            horizon=config.horizon,
            policy_signature=signature,
            policy_metadata={
                "analysis_training_seed": int(training_seed),
                "analysis_gamma": gamma,
                "frozen_action_sha256": canonical_hash(actions),
            },
        ),
    )
    if index != len(actions):
        raise ValueError("Frozen action replay did not consume the complete trajectory")

    run_metadata = {
        "method": method,
        "training_seed": int(training_seed),
        "gamma": gamma,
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
        run_metadata=run_metadata,
        closure_tolerance=DEFAULT_CLOSURE_TOLERANCE,
    )
    actual_requested = [
        int(row["requested_action_id"]) for row in trace.action_rows
    ]
    actual_executed = [
        int(row["environment_executable_action_id"]) for row in trace.action_rows
    ]
    expected_executed = task.get("expected_executed_actions")
    action_equal = actual_requested == actions and (
        expected_executed is None
        or actual_executed == [int(value) for value in expected_executed]
    )
    numeric_pairs = {
        "raw_net_pnl": (
            float(trace.run_row["terminal_pnl"]),
            _numeric_expected(expected, "raw_net_pnl"),
        ),
        "reward_sum_including_terminal": (
            float(trace.run_row["reward_sum"]),
            _numeric_expected(expected, "reward_sum_including_terminal"),
        ),
        "canonical_objective": (
            float(episode["canonical_objective"]),
            _numeric_expected(expected, "canonical_objective"),
        ),
        "inventory_penalty": (
            float(episode["inventory_penalty"]),
            _numeric_expected(expected, "inventory_penalty"),
        ),
        "mean_abs_inventory": (
            float(episode["mean_abs_inventory"]),
            _numeric_expected(expected, "mean_abs_inventory"),
        ),
        "inventory_variance": (
            float(episode["inventory_variance"]),
            _numeric_expected(expected, "inventory_variance"),
        ),
        "terminal_liquidation_cost": (
            float(episode["terminal_liquidation_cost"]),
            _numeric_expected(expected, "terminal_liquidation_cost"),
        ),
        "maker_fill_count": (
            float(episode["maker_fill_count"]),
            _numeric_expected(expected, "maker_fill_count"),
        ),
        "taker_fill_count": (
            float(episode["taker_fill_count"]),
            _numeric_expected(expected, "taker_fill_count"),
        ),
        "fill_count": (
            float(episode["fill_count"]),
            _numeric_expected(expected, "fill_count"),
        ),
    }
    differences = {
        name: abs(actual - expected_value)
        for name, (actual, expected_value) in numeric_pairs.items()
    }
    maximum_difference = max(differences.values())
    replay_pass = action_equal and maximum_difference <= REPLAY_TOLERANCE
    replay_row = {
        **{key: episode[key] for key in (
            "method",
            "training_seed",
            "gamma",
            "market_profile",
            "evaluation_split",
            "scenario_seed",
        )},
        "frozen_action_sha256": canonical_hash(actions),
        "formal_run_accounting_hash": trace.formal_run_accounting_hash,
        "requested_action_sequence_equal": actual_requested == actions,
        "executed_action_sequence_equal": (
            True
            if expected_executed is None
            else actual_executed == [int(value) for value in expected_executed]
        ),
        **{f"{name}_absolute_difference": value for name, value in differences.items()},
        "maximum_numeric_absolute_difference": maximum_difference,
        "replay_tolerance": REPLAY_TOLERANCE,
        "replay_equivalence_pass": replay_pass,
    }
    if not replay_pass:
        raise ValueError(f"Frozen replay equivalence failed: {replay_row}")
    ledger_events = []
    for event in trace.event_rows:
        ledger_events.append(
            {
                **event,
                "analysis_training_seed": int(training_seed),
                "analysis_gamma": gamma,
                "market_profile": profile,
                "evaluation_split": task["evaluation_split"],
            }
        )
    return {
        "episode": episode,
        "intervals": intervals,
        "fills": fills,
        "events": ledger_events,
        "replay": replay_row,
    }


POLICY_COMPONENTS = (
    "decision_start_spread_capture_pnl",
    "post_fill_price_move_pnl",
    "adverse_selection_cost",
    "existing_inventory_mtm_pnl",
    "maker_rebate",
    "transaction_fee",
    "net_fee_cost",
    "terminal_liquidation_cost",
    "attributed_terminal_pnl",
    "inventory_penalty",
    "canonical_objective",
    "mean_abs_inventory",
    "inventory_variance",
    "fill_count",
    "maker_fill_count",
    "taker_fill_count",
)


def _complete_matrix(
    rows: Sequence[Mapping[str, Any]], metric: str
) -> tuple[list[int], list[int], np.ndarray]:
    training_seeds = sorted({int(row["training_seed"]) for row in rows})
    scenario_seeds = sorted({int(row["scenario_seed"]) for row in rows})
    values = {
        (int(row["training_seed"]), int(row["scenario_seed"])): float(row[metric])
        for row in rows
    }
    missing = [
        (training_seed, scenario_seed)
        for training_seed in training_seeds
        for scenario_seed in scenario_seeds
        if (training_seed, scenario_seed) not in values
    ]
    if missing:
        raise ValueError(f"Incomplete policy matrix for {metric}: {missing[:3]}")
    matrix = np.asarray(
        [
            [values[(training_seed, scenario_seed)] for scenario_seed in scenario_seeds]
            for training_seed in training_seeds
        ],
        dtype=float,
    )
    return training_seeds, scenario_seeds, matrix


def policy_attribution_summary(
    episode_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[
        tuple[str, str, float | None], list[Mapping[str, Any]]
    ] = {}
    for row in episode_rows:
        grouped.setdefault(
            (str(row["method"]), str(row["evaluation_split"]), row.get("gamma")), []
        ).append(row)
    output: list[dict[str, Any]] = []
    for group_index, (key, rows) in enumerate(sorted(grouped.items(), key=str)):
        method, split, gamma = key
        summary: dict[str, Any] = {
            "method": method,
            "evaluation_split": split,
            "gamma": gamma,
            "run_count": len(rows),
            "training_seed_count": len({int(row["training_seed"]) for row in rows}),
            "scenario_seed_count": len({int(row["scenario_seed"]) for row in rows}),
        }
        rng = np.random.RandomState(BOOTSTRAP_SEED + group_index)
        for metric in POLICY_COMPONENTS:
            _training, _scenarios, matrix = _complete_matrix(rows, metric)
            seed_indices = rng.randint(
                0, matrix.shape[0], size=(BOOTSTRAP_RESAMPLES, matrix.shape[0])
            )
            scenario_indices = rng.randint(
                0, matrix.shape[1], size=(BOOTSTRAP_RESAMPLES, matrix.shape[1])
            )
            estimates = np.mean(
                matrix[
                    seed_indices[:, :, None],
                    scenario_indices[:, None, :],
                ],
                axis=(1, 2),
            )
            summary[f"{metric}_mean"] = float(np.mean(matrix))
            summary[f"{metric}_median"] = float(np.median(matrix))
            summary[f"{metric}_ci_low"] = float(np.quantile(estimates, 0.025))
            summary[f"{metric}_ci_high"] = float(np.quantile(estimates, 0.975))
        output.append(summary)
    return output


def compact_policy_attribution_table(
    summary_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return the manuscript-table mechanism summary without bootstrap internals."""

    output: list[dict[str, Any]] = []
    for row in summary_rows:
        output.append(
            {
                "method": row["method"],
                "evaluation_split": row["evaluation_split"],
                "gamma": row.get("gamma"),
                "run_count": row["run_count"],
                "training_seed_count": row["training_seed_count"],
                "scenario_seed_count": row["scenario_seed_count"],
                "spread_capture_mean": row[
                    "decision_start_spread_capture_pnl_mean"
                ],
                "post_fill_price_move_pnl_mean": row[
                    "post_fill_price_move_pnl_mean"
                ],
                "adverse_selection_cost_mean": row[
                    "adverse_selection_cost_mean"
                ],
                "inventory_mtm_pnl_mean": row[
                    "existing_inventory_mtm_pnl_mean"
                ],
                "maker_rebate_mean": row["maker_rebate_mean"],
                "transaction_fee_mean": row["transaction_fee_mean"],
                "terminal_liquidation_cost_mean": row[
                    "terminal_liquidation_cost_mean"
                ],
                "terminal_pnl_mean": row["attributed_terminal_pnl_mean"],
                "terminal_pnl_ci_low": row["attributed_terminal_pnl_ci_low"],
                "terminal_pnl_ci_high": row["attributed_terminal_pnl_ci_high"],
                "inventory_penalty_mean": row["inventory_penalty_mean"],
                "canonical_objective_mean": row["canonical_objective_mean"],
                "canonical_objective_ci_low": row[
                    "canonical_objective_ci_low"
                ],
                "canonical_objective_ci_high": row[
                    "canonical_objective_ci_high"
                ],
            }
        )
    return output


ECONOMIC_ORIENTATION = {
    "decision_start_spread_capture_pnl": 1.0,
    "post_fill_price_move_pnl": 1.0,
    "existing_inventory_mtm_pnl": 1.0,
    "maker_rebate": 1.0,
    "transaction_fee": -1.0,
    "terminal_liquidation_cost": -1.0,
    "inventory_penalty": -1.0,
    "canonical_objective": 1.0,
}


def paired_attribution_bootstrap(
    episode_rows: Sequence[Mapping[str, Any]],
    *,
    comparators: Sequence[str] = (
        "Online-Rollout-Selector-H5",
        "Iterative-Counterfactual-DDQN",
    ),
) -> list[dict[str, Any]]:
    by_method_split: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in episode_rows:
        by_method_split.setdefault(
            (str(row["method"]), str(row["evaluation_split"])), []
        ).append(row)
    output: list[dict[str, Any]] = []
    for comparator_index, comparator in enumerate(comparators):
        for split_index, split in enumerate(("ID", "OOD", "sparse")):
            ordinary_rows = by_method_split[("Ordinary-DDQN", split)]
            comparator_rows = by_method_split[(comparator, split)]
            for metric_index, (metric, orientation) in enumerate(
                ECONOMIC_ORIENTATION.items()
            ):
                ordinary_seeds, ordinary_scenarios, ordinary = _complete_matrix(
                    ordinary_rows, metric
                )
                comparator_seeds, comparator_scenarios, compared = _complete_matrix(
                    comparator_rows, metric
                )
                if ordinary_scenarios != comparator_scenarios:
                    raise ValueError("Paired bootstrap scenario sets do not match")
                rng = np.random.RandomState(
                    BOOTSTRAP_SEED
                    + 100 * comparator_index
                    + 10 * split_index
                    + metric_index
                )
                scenario_indices = rng.randint(
                    0,
                    len(ordinary_scenarios),
                    size=(BOOTSTRAP_RESAMPLES, len(ordinary_scenarios)),
                )
                if (
                    comparator_seeds == ordinary_seeds
                    and len(comparator_seeds) > 1
                ):
                    seed_indices = rng.randint(
                        0,
                        len(ordinary_seeds),
                        size=(BOOTSTRAP_RESAMPLES, len(ordinary_seeds)),
                    )
                    raw_estimates = np.mean(
                        compared[
                            seed_indices[:, :, None],
                            scenario_indices[:, None, :],
                        ]
                        - ordinary[
                            seed_indices[:, :, None],
                            scenario_indices[:, None, :],
                        ],
                        axis=(1, 2),
                    )
                    design = "paired_training_seed_and_scenario_hierarchical_bootstrap"
                else:
                    ordinary_seed_indices = rng.randint(
                        0,
                        len(ordinary_seeds),
                        size=(BOOTSTRAP_RESAMPLES, len(ordinary_seeds)),
                    )
                    comparator_seed_indices = rng.randint(
                        0,
                        len(comparator_seeds),
                        size=(BOOTSTRAP_RESAMPLES, len(comparator_seeds)),
                    )
                    ordinary_estimates = np.mean(
                        ordinary[
                            ordinary_seed_indices[:, :, None],
                            scenario_indices[:, None, :],
                        ],
                        axis=(1, 2),
                    )
                    comparator_estimates = np.mean(
                        compared[
                            comparator_seed_indices[:, :, None],
                            scenario_indices[:, None, :],
                        ],
                        axis=(1, 2),
                    )
                    raw_estimates = comparator_estimates - ordinary_estimates
                    design = "paired_scenario_hierarchical_policy_seed_bootstrap"
                oriented = orientation * raw_estimates
                raw_point = float(np.mean(compared) - np.mean(ordinary))
                oriented_point = orientation * raw_point
                output.append(
                    {
                        "comparator_method": comparator,
                        "reference_method": "Ordinary-DDQN",
                        "evaluation_split": split,
                        "metric": metric,
                        "raw_difference_comparator_minus_ordinary": raw_point,
                        "raw_difference_ci_low": float(
                            np.quantile(raw_estimates, 0.025)
                        ),
                        "raw_difference_ci_high": float(
                            np.quantile(raw_estimates, 0.975)
                        ),
                        "economic_orientation": (
                            "higher_is_better" if orientation > 0 else "lower_is_better"
                        ),
                        "oriented_improvement": oriented_point,
                        "oriented_improvement_ci_low": float(
                            np.quantile(oriented, 0.025)
                        ),
                        "oriented_improvement_ci_high": float(
                            np.quantile(oriented, 0.975)
                        ),
                        "two_sided_difference_significant": bool(
                            np.quantile(raw_estimates, 0.025) > 0.0
                            or np.quantile(raw_estimates, 0.975) < 0.0
                        ),
                        "positive_improvement_supported": bool(
                            np.quantile(oriented, 0.025) > 0.0
                        ),
                        "bootstrap_design": design,
                        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                        "bootstrap_seed": BOOTSTRAP_SEED,
                        "scenario_cluster_unit": "scenario_seed",
                    }
                )
    return output


def load_h5_tasks() -> list[dict[str, Any]]:
    data_directory = SOURCE_PACKAGE / "02_branch_and_targets"
    branches = {
        (
            row["market_profile"],
            int(row["scenario_seed"]),
            int(row["decision_index"]),
        ): json.loads(row["prefix"])
        for row in read_csv(data_directory / "branch_states.csv")
    }
    grouped: dict[
        tuple[str, int, int], list[dict[str, Any]]
    ] = {}
    with (
        data_directory / "counterfactual_checkpoint_tail_9720.jsonl"
    ).open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if int(row["rollout_horizon"]) == 5:
                key = (
                    str(row["market_profile"]),
                    int(row["scenario_seed"]),
                    int(row["decision_index"]),
                )
                grouped.setdefault(key, []).append(row)
    tasks: list[dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        if len(rows) != 9:
            raise ValueError(f"H=5 state has {len(rows)} rather than 9 action rows")
        by_action = {int(row["candidate_action"]): row for row in rows}
        behavior_action = int(rows[0]["behavior_action"])
        best_action = int(rows[0]["selected_best_action"])
        behavior = by_action[behavior_action]
        best = by_action[best_action]
        tasks.append(
            {
                "key": key,
                "prefix": branches[key],
                "behavior_action": behavior_action,
                "best_action": best_action,
                "behavior_row": behavior,
                "best_row": best,
            }
        )
    if len(tasks) != 360:
        raise ValueError(f"Expected 360 H=5 branch states, found {len(tasks)}")
    return tasks


def _native_fill_event(
    event: Mapping[str, Any], info: Mapping[str, Any], decision_index: int
) -> dict[str, Any]:
    signed = float(event.get("signed_fill_quantity", 0.0) or 0.0)
    quantity = abs(float(event.get("fill_quantity", 0.0) or 0.0))
    price = float(event.get("fill_price", 0.0) or 0.0)
    role = event.get("liquidity_role")
    notional = quantity * price
    fee = (
        notional * float(info.get("transaction_fee_rate", 0.0))
        if role == "taker"
        else 0.0
    )
    rebate = (
        notional * float(info.get("maker_rebate_rate", 0.0))
        if role == "maker"
        else 0.0
    )
    native_mid_available = event.get("mid_reference") is not None
    return {
        "event_type": "fill",
        "t_before": decision_index,
        "signed_fill_qty": signed,
        "fill_qty_abs": quantity,
        "fill_price": price,
        "liquidity_role": role,
        "transaction_fee_cost": fee,
        "maker_rebate": rebate,
        "native_mid_reference_available": native_mid_available,
        "mid_reference": (
            float(event["mid_reference"]) if native_mid_available else None
        ),
    }


DISCOUNT_COMPONENTS = (
    "decision_start_spread_capture_pnl",
    "post_fill_price_move_pnl",
    "existing_inventory_mtm_pnl",
    "maker_rebate",
    "transaction_fee",
    "terminal_liquidation_cost",
)


def replay_partial_rollout(
    *,
    profile: str,
    scenario_seed: int,
    prefix: Sequence[int],
    actions: Sequence[int],
    discount: float,
) -> dict[str, Any]:
    config = AIRLConfig()
    environment = make_environment(
        make_profile_config(
            profile,
            checkpoint_interval=config.checkpoint_interval,
            horizon=config.horizon,
        )
    )
    environment.reset(seed=int(scenario_seed))
    for decision_index, action in enumerate(prefix):
        _observation, _reward, done, _info = environment.step(int(action))
        if done:
            raise RuntimeError("Behavior prefix terminated before its branch state")
    totals = {component: 0.0 for component in DISCOUNT_COMPONENTS}
    discounted_reward = 0.0
    for offset, action in enumerate(actions):
        decision_index = len(prefix) + offset
        start_mid = float(environment.previous_mid)
        inventory_before = float(environment.previous_inventory)
        _observation, reward, done, info = environment.step(int(action))
        if done:
            raise RuntimeError("H=5 counterfactual rollout terminated unexpectedly")
        native_events = [
            _native_fill_event(event, info, decision_index)
            for event in info.get("exchange_events", ())
            if event.get("event_type") == "fill"
        ]
        step = {
            "run_id": "h5_partial_replay",
            "method": "branch_oracle",
            "gamma": 0.0,
            "seed": 1,
            "abides_scenario_seed": int(scenario_seed),
            "t": decision_index,
            "action": int(action),
            "mid_before": start_mid,
            "mid_after": float(info["midprice"]),
            "inventory_before": inventory_before,
            "inventory_after": float(info.get("inventory", 0.0)),
            "exchange_inventory_after": float(
                info.get("exchange_inventory", info.get("inventory", 0.0))
            ),
            "raw_step_reward": float(info["last_step_raw_reward"]),
            "step_reward": float(reward),
            "terminal_liquidation_reward_charge_delta": 0.0,
        }
        attribution, _fills = attribute_interval(step, native_events)
        weight = float(discount) ** offset
        for component in DISCOUNT_COMPONENTS:
            totals[component] += weight * float(attribution[component])
        discounted_reward += weight * float(reward)
    attributed_discounted_reward = (
        totals["decision_start_spread_capture_pnl"]
        + totals["post_fill_price_move_pnl"]
        + totals["existing_inventory_mtm_pnl"]
        + totals["maker_rebate"]
        - totals["transaction_fee"]
        - totals["terminal_liquidation_cost"]
    )
    epsilon = abs(discounted_reward - attributed_discounted_reward)
    if epsilon > DEFAULT_CLOSURE_TOLERANCE:
        raise ValueError(f"Discounted H=5 attribution failed to close: {epsilon}")
    return {
        **totals,
        "discounted_reward": discounted_reward,
        "discounted_attribution": attributed_discounted_reward,
        "discounted_closure_epsilon": epsilon,
    }


def h5_worker(task: Mapping[str, Any]) -> dict[str, Any]:
    profile, scenario_seed, decision_index = task["key"]
    config = AIRLConfig()
    behavior_row = task["behavior_row"]
    best_row = task["best_row"]
    behavior_actions = [int(value) for value in behavior_row["action_sequence"]]
    best_actions = [int(value) for value in best_row["action_sequence"]]
    behavior = replay_partial_rollout(
        profile=profile,
        scenario_seed=int(scenario_seed),
        prefix=task["prefix"],
        actions=behavior_actions,
        discount=config.discount,
    )
    best = (
        behavior
        if best_actions == behavior_actions
        else replay_partial_rollout(
            profile=profile,
            scenario_seed=int(scenario_seed),
            prefix=task["prefix"],
            actions=best_actions,
            discount=config.discount,
        )
    )
    behavior_target = float(behavior_row["target_value"])
    best_target = float(best_row["target_value"])
    target_regret = best_target - behavior_target
    if target_regret < -1.0e-12:
        raise ValueError("Selected best action has a lower target than behavior")

    scale = config.reward_scale
    contributions = {
        "spread_capture_contribution": scale
        * (
            best["decision_start_spread_capture_pnl"]
            - behavior["decision_start_spread_capture_pnl"]
        ),
        "adverse_selection_contribution": scale
        * (
            best["post_fill_price_move_pnl"]
            - behavior["post_fill_price_move_pnl"]
        ),
        "inventory_mtm_contribution": scale
        * (
            best["existing_inventory_mtm_pnl"]
            - behavior["existing_inventory_mtm_pnl"]
        ),
        "rebate_contribution": scale
        * (best["maker_rebate"] - behavior["maker_rebate"]),
        "fee_reduction_contribution": scale
        * (behavior["transaction_fee"] - best["transaction_fee"]),
        "terminal_cost_reduction_contribution": scale
        * (
            behavior["terminal_liquidation_cost"]
            - best["terminal_liquidation_cost"]
        ),
    }
    behavior_bootstrap = behavior_target - scale * behavior["discounted_attribution"]
    best_bootstrap = best_target - scale * best["discounted_attribution"]
    contributions["bootstrap_continuation_value_contribution"] = (
        best_bootstrap - behavior_bootstrap
    )
    closure_epsilon = abs(target_regret - sum(contributions.values()))
    if closure_epsilon > DEFAULT_CLOSURE_TOLERANCE:
        raise ValueError(f"H=5 target regret attribution failed: {closure_epsilon}")
    replay_return_epsilon = max(
        abs(float(behavior_row["discounted_return_raw"]) - behavior["discounted_reward"]),
        abs(float(best_row["discounted_return_raw"]) - best["discounted_reward"]),
    )
    if replay_return_epsilon > REPLAY_TOLERANCE:
        raise ValueError(
            f"H=5 stored/replayed discounted return mismatch: {replay_return_epsilon}"
        )
    dominant = max(contributions, key=lambda key: contributions[key])
    return {
        "split": behavior_row["split"],
        "market_profile": profile,
        "scenario_seed": int(scenario_seed),
        "decision_index": int(decision_index),
        "prefix_length": len(task["prefix"]),
        "behavior_action": int(task["behavior_action"]),
        "selected_best_action": int(task["best_action"]),
        "optimal_action_set": best_row["optimal_action_set"],
        "optimal_action_set_size": int(best_row["optimal_action_set_size"]),
        "top_two_target_margin": float(best_row["top_two_target_margin"]),
        "behavior_target": behavior_target,
        "best_target": best_target,
        "target_regret": target_regret,
        **contributions,
        "behavior_bootstrap_continuation_value": behavior_bootstrap,
        "best_bootstrap_continuation_value": best_bootstrap,
        "dominant_positive_regret_mechanism": dominant,
        "target_regret_attribution_closure_epsilon": closure_epsilon,
        "stored_vs_replayed_discounted_return_epsilon": replay_return_epsilon,
        "behavior_discounted_reward": behavior["discounted_reward"],
        "best_discounted_reward": best["discounted_reward"],
        "behavior_action_sequence": behavior_actions,
        "best_action_sequence": best_actions,
        "closure_pass": True,
    }


def h5_mechanism_summary(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    regrets = np.asarray([float(row["target_regret"]) for row in rows], dtype=float)
    threshold = float(np.quantile(regrets, 0.90))
    high = [
        row
        for row in rows
        if float(row["target_regret"]) >= threshold
        and float(row["target_regret"]) > 0.0
    ]
    contribution_names = [
        name
        for name in rows[0]
        if str(name).endswith("_contribution")
    ]
    output: list[dict[str, Any]] = []
    groups: list[tuple[str, list[Mapping[str, Any]]]] = [("all", list(rows))]
    groups.extend(
        (
            f"split:{split}",
            [row for row in rows if str(row["split"]) == split],
        )
        for split in sorted({str(row["split"]) for row in rows})
    )
    groups.append(("top_decile_positive_regret", high))
    for group_name, values in groups:
        if not values:
            continue
        mechanism_counts: dict[str, int] = {}
        for row in values:
            mechanism = str(row["dominant_positive_regret_mechanism"])
            mechanism_counts[mechanism] = mechanism_counts.get(mechanism, 0) + 1
        output.append(
            {
                "group": group_name,
                "state_count": len(values),
                "positive_regret_count": sum(
                    float(row["target_regret"]) > 0.0 for row in values
                ),
                "regret_p90_threshold_all_states": threshold,
                "mean_target_regret": float(
                    np.mean([float(row["target_regret"]) for row in values])
                ),
                "median_target_regret": float(
                    np.median([float(row["target_regret"]) for row in values])
                ),
                "dominant_mechanism_counts": mechanism_counts,
                **{
                    f"mean_{name}": float(
                        np.mean([float(row[name]) for row in values])
                    )
                    for name in contribution_names
                },
            }
        )
    return output


def write_contract() -> None:
    config_path = SOURCE_PACKAGE / "01_contract" / "frozen_config.json"
    shutil.copy2(config_path, CONTRACT / "source_frozen_config.json")
    write_json(
        CONTRACT / "decision_interval_attribution_contract.json",
        {
            "schema_version": 1,
            "name": (
                "decision-interval realized spread and adverse-selection attribution"
            ),
            "identity": (
                "DeltaW = SC + AS_PnL + existing_inventory_MTM "
                "+ maker_rebate - transaction_fee - terminal_liquidation_cost"
            ),
            "definitions": {
                "m_t_minus": "decision-start midpoint",
                "m_t_plus": "decision-end midpoint",
                "signed_fill_quantity": "positive buy; negative sell",
                "spread_capture": "sum_j dq_j * (m_t_minus - fill_price_j)",
                "post_fill_price_move_pnl": (
                    "sum_j dq_j * (m_t_plus - m_t_minus); "
                    "adverse_selection_cost is its negative"
                ),
                "existing_inventory_mtm": (
                    "inventory_before * (m_t_plus - m_t_minus)"
                ),
                "one_decision_realized_spread": (
                    "sum_j dq_j * (m_t_plus - fill_price_j)"
                ),
                "multiple_fills": (
                    "every fill is attributed separately, then signed-quantity summed"
                ),
                "terminal_liquidation": (
                    "excluded from regular spread/markout and counted once as L_T"
                ),
                "fees_rebates": (
                    "taker fee on taker notional; maker rebate on maker notional"
                ),
            },
            "fill_time_mid_rule": {
                "native_only": True,
                "fallback_not_relabelled_as_fill_time": True,
                "unavailable_representation": "null plus availability=false",
            },
            "closure": {
                "epsilon_attr": (
                    "abs(PnL - (SC + AS_PnL + IMTM + R - F - L_T))"
                ),
                "absolute_tolerance": DEFAULT_CLOSURE_TOLERANCE,
                "predeclared_before_full_replay": True,
            },
            "counterfactual_linkage": {
                "horizon": 5,
                "regret": "max_a y_t,a^(H) - y_t,behavior_action^(H)",
                "target_units": (
                    "reward_scale * discounted economic attribution "
                    "+ bootstrap continuation value"
                ),
                "high_regret_definition": (
                    "top decile of target regret across 360 frozen branch states, "
                    "restricted to positive regret"
                ),
            },
            "scope": {
                "policy_retraining": False,
                "frozen_action_replay": True,
                "evaluation_splits": ["ID", "OOD", "sparse"],
                "policy_methods": 10,
                "episodes": 1520,
            },
        },
    )


def write_method_conclusions(
    episodes: Sequence[Mapping[str, Any]],
    paired_rows: Sequence[Mapping[str, Any]],
    h5_summary: Sequence[Mapping[str, Any]],
) -> None:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in episodes:
        grouped.setdefault(
            (str(row["method"]), str(row["evaluation_split"])), []
        ).append(row)
    conclusions: list[dict[str, Any]] = []
    mechanism_components = {
        "spread_capture": ("decision_start_spread_capture_pnl", 1.0),
        "post_fill_price_move": ("post_fill_price_move_pnl", 1.0),
        "inventory_mtm": ("existing_inventory_mtm_pnl", 1.0),
        "maker_rebate": ("maker_rebate", 1.0),
        "transaction_fee": ("transaction_fee", -1.0),
        "terminal_liquidation_cost": ("terminal_liquidation_cost", -1.0),
        "inventory_penalty": ("inventory_penalty", -1.0),
    }
    for comparator in (
        "Online-Rollout-Selector-H5",
        "Iterative-Counterfactual-DDQN",
    ):
        for split in ("ID", "OOD", "sparse"):
            reference = grouped[("Ordinary-DDQN", split)]
            compared = grouped[(comparator, split)]
            contributions = {
                label: orientation
                * (
                    float(np.mean([float(row[field]) for row in compared]))
                    - float(np.mean([float(row[field]) for row in reference]))
                )
                for label, (field, orientation) in mechanism_components.items()
            }
            ordered = sorted(
                contributions.items(), key=lambda item: item[1], reverse=True
            )
            objective_ci = next(
                row
                for row in paired_rows
                if row["comparator_method"] == comparator
                and row["evaluation_split"] == split
                and row["metric"] == "canonical_objective"
            )
            component_inference: dict[str, Any] = {}
            for label, (field, _orientation) in mechanism_components.items():
                paired = next(
                    row
                    for row in paired_rows
                    if row["comparator_method"] == comparator
                    and row["evaluation_split"] == split
                    and row["metric"] == field
                )
                component_inference[label] = {
                    "oriented_improvement": paired["oriented_improvement"],
                    "oriented_95_ci": [
                        paired["oriented_improvement_ci_low"],
                        paired["oriented_improvement_ci_high"],
                    ],
                    "positive_improvement_supported": paired[
                        "positive_improvement_supported"
                    ],
                    "negative_effect_supported": bool(
                        float(paired["oriented_improvement_ci_high"]) < 0.0
                    ),
                }
            conclusions.append(
                {
                    "comparator_method": comparator,
                    "reference_method": "Ordinary-DDQN",
                    "evaluation_split": split,
                    "canonical_objective_difference": objective_ci[
                        "raw_difference_comparator_minus_ordinary"
                    ],
                    "canonical_objective_difference_ci": [
                        objective_ci["raw_difference_ci_low"],
                        objective_ci["raw_difference_ci_high"],
                    ],
                    "largest_positive_mechanism": ordered[0][0],
                    "largest_positive_mechanism_contribution": ordered[0][1],
                    "largest_negative_mechanism": ordered[-1][0],
                    "largest_negative_mechanism_contribution": ordered[-1][1],
                    "all_oriented_mechanism_contributions": contributions,
                    "component_paired_inference": component_inference,
                    "supported_positive_mechanisms": [
                        label
                        for label, value in component_inference.items()
                        if value["positive_improvement_supported"]
                    ],
                    "supported_negative_mechanisms": [
                        label
                        for label, value in component_inference.items()
                        if value["negative_effect_supported"]
                    ],
                    "claim_rule": (
                        "mechanism is descriptive unless its paired hierarchical "
                        "95% CI excludes zero"
                    ),
                }
            )
    all_h5 = next(row for row in h5_summary if row["group"] == "all")
    high_h5 = next(
        row for row in h5_summary if row["group"] == "top_decile_positive_regret"
    )
    payload = {
        "policy_level_mechanism_conclusions": conclusions,
        "h5_counterfactual_mechanism": {
            "all_states": all_h5,
            "top_decile_positive_regret": high_h5,
        },
        "interpretation_guardrails": [
            "post_fill_price_move_pnl below zero is adverse; the separate "
            "adverse_selection_cost column is its negative",
            "decision-interval markout is not relabelled as a fixed-clock market markout",
            "native fill-time effective spread is reported only when the event "
            "contains a native fill-time mid reference",
            "terminal liquidation is not double-counted as spread capture",
            "bootstrap continuation value is kept separate from realized H=5 economics",
        ],
    }
    write_json(POLICY / "mechanism_conclusions.json", payload)
    lines = [
        "# Policy mechanism conclusions",
        "",
        "All differences below are comparator minus Ordinary-DDQN. Economic "
        "components are oriented so positive values improve the objective. "
        "Mechanism labels are descriptive unless the paired hierarchical 95% CI "
        "excludes zero.",
        "",
    ]
    for row in conclusions:
        low, high = row["canonical_objective_difference_ci"]
        lines.append(
            f"- {row['comparator_method']} / {row['evaluation_split']}: "
            f"objective Δ={row['canonical_objective_difference']:.6f} "
            f"(95% CI [{low:.6f}, {high:.6f}]); largest positive component is "
            f"{row['largest_positive_mechanism']} "
            f"({row['largest_positive_mechanism_contribution']:.6f}), while the "
            f"largest offset is {row['largest_negative_mechanism']} "
            f"({row['largest_negative_mechanism_contribution']:.6f})."
        )
    lines.extend(
        [
            "",
            f"The frozen H=5 linkage covers {all_h5['state_count']} branch states. "
            f"The positive-regret top decile contains {high_h5['state_count']} states; "
            "its dominant-mechanism counts are stored in "
            "`03_counterfactual_linkage/h5_high_regret_mechanism_summary.csv`.",
            "",
        ]
    )
    (POLICY / "MECHANISM_CONCLUSIONS.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    by_key = {
        (row["comparator_method"], row["evaluation_split"]): row
        for row in conclusions
    }

    def result_sentence(method: str, split: str) -> str:
        row = by_key[(method, split)]
        low, high = row["canonical_objective_difference_ci"]
        supported = ", ".join(row["supported_positive_mechanisms"]) or "none"
        adverse = ", ".join(row["supported_negative_mechanisms"]) or "none"
        qualifier = (
            "the objective improvement is supported"
            if low > 0.0
            else "the objective interval crosses zero"
        )
        return (
            f"{method} on {split}: objective difference "
            f"{row['canonical_objective_difference']:.3f} "
            f"(paired hierarchical 95% CI [{low:.3f}, {high:.3f}]); "
            f"{qualifier}. Supported positive mechanisms: {supported}. "
            f"Supported negative mechanisms: {adverse}."
        )

    paper_lines = [
        "# Economic attribution section draft",
        "",
        "## Methods: decision-interval economic identity",
        "",
        "We used the formal event ledger to decompose every held-out decision "
        "interval into decision-start spread capture, post-fill price-move PnL, "
        "existing-inventory mark-to-market PnL, maker rebates, taker fees, and "
        "terminal liquidation cost. For signed fill quantity dq, decision-start "
        "mid m-, decision-end mid m+, and fill price p, the fill contribution is "
        "dq(m--p)+dq(m+-m-). Existing inventory contributes q-(m+-m-). "
        "Multiple fills are evaluated individually and summed. Terminal "
        "liquidation is excluded from regular spread and markout terms and enters "
        "once as L_T.",
        "",
        "The episode identity was required to satisfy |PnL-(SC+AS+IMTM+R-F-L_T)| "
        f"<= {DEFAULT_CLOSURE_TOLERANCE:g}. Policy contrasts use scenario-paired, "
        "hierarchical policy-seed bootstrap confidence intervals with 5,000 "
        "resamples. Mechanism claims are called supported only when the oriented "
        "95% interval excludes zero.",
        "",
        "## Results: policy mechanisms",
        "",
        result_sentence("Online-Rollout-Selector-H5", "ID"),
        "",
        result_sentence("Online-Rollout-Selector-H5", "OOD"),
        "",
        result_sentence("Online-Rollout-Selector-H5", "sparse"),
        "",
        result_sentence("Iterative-Counterfactual-DDQN", "ID"),
        "",
        result_sentence("Iterative-Counterfactual-DDQN", "OOD"),
        "",
        result_sentence("Iterative-Counterfactual-DDQN", "sparse"),
        "",
        "The selector result is therefore not explained by a rebate subsidy. "
        "Its supported mechanisms vary by regime: spread capture and inventory "
        "MTM in ID; post-fill price-move/adverse-selection and inventory MTM in "
        "OOD; and spread capture in sparse conditions. Iterative DDQN has favorable "
        "point estimates in ID/OOD, but its paired objective intervals cross zero "
        "and must not be described as a statistically established improvement.",
        "",
        "## Counterfactual linkage",
        "",
        f"The H=5 linkage covers {all_h5['state_count']} frozen branch states. "
        f"The top-decile positive-regret set contains {high_h5['state_count']} "
        "states. Its dominant economic mechanisms and the separate bootstrap "
        "continuation-value contribution are reported in the linked state-level "
        "table; the components close exactly to branch target regret.",
        "",
        "## Measurement limitation",
        "",
        "Regular-fill events do not contain a native fill-time midpoint. We "
        "therefore report the decision-interval markout and leave fill-time "
        "effective spread unavailable, rather than relabeling the decision-start "
        "midpoint as an event-time reference. No experiment rerun is required to "
        "support the decision-interval identity; a true fill-time metric would "
        "require new native event instrumentation and new trajectories.",
        "",
    ]
    (POLICY / "ATTRIBUTION_SECTION_DRAFT.md").write_text(
        "\n".join(paper_lines), encoding="utf-8"
    )


def write_readme(
    *,
    episode_rows: Sequence[Mapping[str, Any]],
    interval_rows: Sequence[Mapping[str, Any]],
    fill_rows: Sequence[Mapping[str, Any]],
    h5_rows: Sequence[Mapping[str, Any]],
    elapsed_seconds: float,
) -> None:
    native_available = sum(
        int(row["native_fill_time_mid_available_count"]) for row in episode_rows
    )
    maximum_episode_epsilon = max(
        float(row["episode_accounting_closure_epsilon"]) for row in episode_rows
    )
    maximum_interval_epsilon = max(
        max(
            float(row["raw_accounting_closure_epsilon"]),
            float(row["fair_accounting_closure_epsilon"]),
            float(row["terminal_event_closure_epsilon"]),
        )
        for row in interval_rows
    )
    files = {
        "contract": "00_contract/decision_interval_attribution_contract.json",
        "compressed_full_event_ledger": "01_ledger/full_event_ledger.jsonl.gz",
        "fill_attribution": "01_ledger/fill_event_attribution.csv",
        "decision_intervals": "01_ledger/decision_interval_attribution.csv",
        "episodes": "01_ledger/episode_attribution.csv",
        "policy_table": "02_policy_analysis/policy_attribution_summary.csv",
        "policy_main_table": (
            "02_policy_analysis/policy_attribution_main_table.csv"
        ),
        "paired_inference": (
            "02_policy_analysis/paired_vs_ordinary_attribution_bootstrap.csv"
        ),
        "mechanism_conclusions": "02_policy_analysis/MECHANISM_CONCLUSIONS.md",
        "attribution_section_draft": (
            "02_policy_analysis/ATTRIBUTION_SECTION_DRAFT.md"
        ),
        "h5_linkage": (
            "03_counterfactual_linkage/h5_decision_regret_attribution.csv"
        ),
        "h5_high_regret_summary": (
            "03_counterfactual_linkage/h5_high_regret_mechanism_summary.csv"
        ),
        "replay_gate": "04_validation/frozen_policy_replay_equivalence.csv",
        "fresh_validation": "04_validation/fresh_process_validation.json",
        "manifest": "MANIFEST.csv",
    }
    write_json(OUTPUT / "RESULT_INDEX.json", files)
    (OUTPUT / "README.md").write_text(
        f"""# ABIDES-FKMM economic attribution evidence package

This package extends the immutable trading analysis continuation evidence package with
a trader-facing mechanism analysis.  It does not retrain or alter any policy.
It replays the exact frozen held-out action trajectories for all ten policy
methods over ID, OOD, and sparse scenarios.

## Frozen economic identity

For each decision interval:

`DeltaW = spread capture + post-fill price move + existing-inventory MTM + maker rebate - taker fee - terminal liquidation cost`.

The midpoint convention is explicitly decision-start to decision-end. Multiple
fills are attributed separately using signed quantity and then summed. Terminal
liquidation is excluded from regular spread/markout and counted exactly once.

## Result scope and closure

- Episodes: {len(episode_rows)}
- Decision intervals: {len(interval_rows)}
- Regular fills: {len(fill_rows)}
- H=5 branch states linked to target regret: {len(h5_rows)}
- Maximum episode attribution epsilon: {maximum_episode_epsilon:.12g}
- Maximum interval attribution epsilon: {maximum_interval_epsilon:.12g}
- Predeclared absolute tolerance: {DEFAULT_CLOSURE_TOLERANCE:.12g}
- Native fill-time mid references among regular fills: {native_available}
- Build elapsed seconds: {elapsed_seconds:.3f}

Because the native regular-fill events contain no fill-time mid reference, this
package does **not** fabricate fill-time effective spread. Those fields are null
and availability is false. The supported markout is named
`decision-interval realized spread and adverse-selection attribution`.

## Directory guide

- `00_contract`: frozen definitions, tolerance, source experiment config.
- `01_ledger`: compressed complete order/fill ledger plus interval, fill, and
  episode attribution tables.
- `02_policy_analysis`: policy-level tables, hierarchical paired inference, and
  mechanism conclusions.
- `03_counterfactual_linkage`: H=5 behavior-vs-oracle regret decomposition and
  high-regret mechanism counts.
- `04_validation`: action-replay equivalence, closure summaries, and a
  fresh-process final gate.
- `05_provenance`: hashes, runtime metadata, tests, and build timing.

Use `RESULT_INDEX.json` as the machine-readable entry point.
""",
        encoding="utf-8",
    )
    write_json(
        VALIDATION / "accounting_closure_summary.json",
        {
            "episode_count": len(episode_rows),
            "decision_interval_count": len(interval_rows),
            "fill_count": len(fill_rows),
            "h5_branch_state_count": len(h5_rows),
            "maximum_episode_attribution_epsilon": maximum_episode_epsilon,
            "maximum_interval_attribution_epsilon": maximum_interval_epsilon,
            "maximum_h5_target_regret_closure_epsilon": max(
                float(row["target_regret_attribution_closure_epsilon"])
                for row in h5_rows
            ),
            "maximum_h5_stored_vs_replayed_return_epsilon": max(
                float(row["stored_vs_replayed_discounted_return_epsilon"])
                for row in h5_rows
            ),
            "absolute_tolerance": DEFAULT_CLOSURE_TOLERANCE,
            "all_closure_gates_pass": True,
            "native_fill_time_mid_available_count": native_available,
            "fill_time_effective_spread_status": (
                "unavailable_without_native_event_mid_reference"
                if native_available == 0
                else "partially_available_native_only"
            ),
        },
    )


def manifest_rows() -> list[dict[str, Any]]:
    excluded = {
        "MANIFEST.csv",
        "04_validation/fresh_process_validation.json",
        "FINAL_VALIDATION.md",
    }
    rows: list[dict[str, Any]] = []
    for path in sorted(OUTPUT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(OUTPUT).as_posix()
        if relative in excluded:
            continue
        rows.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def run() -> None:
    started = time.perf_counter()
    clean_output()
    write_contract()
    config = AIRLConfig()
    write_json(
        PROVENANCE / "run_metadata.json",
        {
            "command": ["python", "tools/run_economic_attribution_package.py"],
            "python": sys.version,
            "source_tree_sha256": source_tree_hash(),
            "source_package_path": SOURCE_PACKAGE.relative_to(ROOT).as_posix(),
            "source_package_manifest_sha256": sha256_file(
                SOURCE_PACKAGE / "PACKAGE_MANIFEST.csv"
            ),
            "attribution_tolerance": DEFAULT_CLOSURE_TOLERANCE,
            "replay_equivalence_tolerance": REPLAY_TOLERANCE,
            "parallel_workers": config.parallel_worker_count,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
    )

    log("Attribution A: replaying 1,520 frozen held-out policy episodes")
    tasks = load_replay_tasks()
    episode_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []
    fill_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    ledger_path = LEDGER / "full_event_ledger.jsonl.gz"
    event_count = 0
    with gzip.open(ledger_path, "wt", encoding="utf-8", newline="\n") as ledger_handle:
        with ProcessPoolExecutor(max_workers=config.parallel_worker_count) as executor:
            for index, result in enumerate(
                executor.map(replay_episode_worker, tasks, chunksize=1), start=1
            ):
                episode_rows.append(result["episode"])
                interval_rows.extend(result["intervals"])
                fill_rows.extend(result["fills"])
                replay_rows.append(result["replay"])
                for event in result["events"]:
                    ledger_handle.write(canonical_json(event) + "\n")
                    event_count += 1
                if index % 100 == 0:
                    log(f"Attribution A progress: {index}/{len(tasks)} episodes")
    write_csv(LEDGER / "episode_attribution.csv", episode_rows)
    write_csv(LEDGER / "decision_interval_attribution.csv", interval_rows)
    write_csv(LEDGER / "fill_event_attribution.csv", fill_rows)
    write_csv(VALIDATION / "frozen_policy_replay_equivalence.csv", replay_rows)
    write_json(
        LEDGER / "ledger_inventory.json",
        {
            "compressed_full_event_ledger_rows": event_count,
            "episode_rows": len(episode_rows),
            "decision_interval_rows": len(interval_rows),
            "regular_fill_rows": len(fill_rows),
            "compression": "gzip",
            "semantic_payload": (
                "complete submit/accept/fill/unfilled/cancel/expiry/terminal event ledger"
            ),
        },
    )

    log("Attribution B: policy summaries and paired hierarchical inference")
    policy_summary = policy_attribution_summary(episode_rows)
    compact_policy_table = compact_policy_attribution_table(policy_summary)
    paired_rows = paired_attribution_bootstrap(episode_rows)
    write_csv(POLICY / "policy_attribution_summary.csv", policy_summary)
    write_csv(
        POLICY / "policy_attribution_main_table.csv",
        compact_policy_table,
    )
    write_csv(POLICY / "paired_vs_ordinary_attribution_bootstrap.csv", paired_rows)

    log("Attribution C: replaying 360 H=5 behavior/oracle branch linkages")
    h5_tasks = load_h5_tasks()
    with ProcessPoolExecutor(max_workers=config.parallel_worker_count) as executor:
        h5_rows = list(executor.map(h5_worker, h5_tasks, chunksize=1))
    h5_summary = h5_mechanism_summary(h5_rows)
    write_csv(
        COUNTERFACTUAL / "h5_decision_regret_attribution.csv", h5_rows
    )
    write_csv(
        COUNTERFACTUAL / "h5_high_regret_mechanism_summary.csv", h5_summary
    )
    write_method_conclusions(episode_rows, paired_rows, h5_summary)

    elapsed = time.perf_counter() - started
    write_readme(
        episode_rows=episode_rows,
        interval_rows=interval_rows,
        fill_rows=fill_rows,
        h5_rows=h5_rows,
        elapsed_seconds=elapsed,
    )
    write_json(
        PROVENANCE / "build_timing.json",
        {
            "elapsed_seconds_before_fresh_validation": elapsed,
            "episode_count": len(episode_rows),
            "h5_state_count": len(h5_rows),
        },
    )

    log("Attribution D: focused tests and package manifest")
    test = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_attribution.py",
            "tests/test_trace_runner_contract.py",
            "tests/test_trace_export.py",
            "tests/test_trace_records_contract.py",
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (PROVENANCE / "focused_test_output.txt").write_text(
        test.stdout, encoding="utf-8"
    )
    write_json(
        PROVENANCE / "focused_test_result.json",
        {"returncode": test.returncode, "passed": test.returncode == 0},
    )
    if test.returncode != 0:
        raise RuntimeError("Focused attribution/trace tests failed")
    full_test = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (PROVENANCE / "full_repository_test_output.txt").write_text(
        full_test.stdout, encoding="utf-8"
    )
    write_json(
        PROVENANCE / "full_repository_test_result.json",
        {
            "returncode": full_test.returncode,
            "passed": full_test.returncode == 0,
            "command": ["python", "-m", "pytest", "-q"],
        },
    )
    if full_test.returncode != 0:
        raise RuntimeError("Full repository regression suite failed")
    write_csv(OUTPUT / "MANIFEST.csv", manifest_rows())

    validation = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "validate_economic_attribution_package.py"),
            "--package",
            str(OUTPUT.resolve()),
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (VALIDATION / "fresh_process_validation_output.txt").write_text(
        validation.stdout, encoding="utf-8"
    )
    if validation.returncode != 0:
        raise RuntimeError(
            "Fresh-process attribution package validation failed:\n"
            + validation.stdout
        )
    fresh = json.loads(
        (VALIDATION / "fresh_process_validation.json").read_text(encoding="utf-8")
    )
    final_elapsed = time.perf_counter() - started
    (OUTPUT / "FINAL_VALIDATION.md").write_text(
        f"""# Final validation

Status: **PASS**

- Frozen-policy episodes: {fresh['episode_count']}
- Decision intervals: {fresh['decision_interval_count']}
- H=5 branch states: {fresh['h5_branch_state_count']}
- Replay-equivalent episodes: {fresh['replay_equivalent_episode_count']}
- Manifest entries verified: {fresh['manifest_entries_verified']}
- Maximum episode closure epsilon: {fresh['maximum_episode_closure_epsilon']:.12g}
- Maximum interval closure epsilon: {fresh['maximum_interval_closure_epsilon']:.12g}
- Maximum H=5 regret closure epsilon: {fresh['maximum_h5_regret_closure_epsilon']:.12g}
- Absolute tolerance: {fresh['closure_tolerance']:.12g}
- Native fill-time mid status: {fresh['fill_time_effective_spread_status']}
- Total build and validation seconds: {final_elapsed:.3f}
""",
        encoding="utf-8",
    )
    log(
        "Attribution package complete: "
        f"{len(episode_rows)} episodes, {len(interval_rows)} intervals, "
        f"{len(fill_rows)} fills, {len(h5_rows)} H=5 states, "
        f"{final_elapsed:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
        help="Only the canonical attribution package output is supported.",
    )
    args = parser.parse_args()
    if args.output.resolve() != OUTPUT.resolve():
        raise ValueError(f"output must be {OUTPUT.resolve()}")
    run()


if __name__ == "__main__":
    main()
