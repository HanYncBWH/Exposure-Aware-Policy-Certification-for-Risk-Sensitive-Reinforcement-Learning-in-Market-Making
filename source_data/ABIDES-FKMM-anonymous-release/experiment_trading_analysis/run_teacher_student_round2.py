#!/usr/bin/env python3
"""Continue the fixed distillation design with one more on-policy data round."""

from __future__ import annotations

import argparse
import csv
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
from ai_rl_continuation.ddqn import DDQNPolicy, load_ddqn_agent, save_ddqn_agent
from ai_rl_continuation.distillation import (
    collect_teacher_labeled_corpus,
    train_distilled_policy,
)
from ai_rl_continuation.evaluation import NamedPolicy, evaluate_policy_grid
from ai_rl_continuation.research_metrics import paired_hierarchical_policy_bootstrap


PACKAGE = ROOT / "experiment_trading_analysis" / "package"
JSON_FIELDS = {
    "observation",
    "observation_transformed",
    "valid_actions",
    "teacher_target_means",
    "teacher_target_standard_errors",
    "teacher_optimal_action_set",
    "fork_seeds",
}


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in JSON_FIELDS:
            if key in row:
                row[key] = json.loads(row[key])
        for key in ("scenario_seed", "decision_index", "teacher_action", "source_action"):
            if key in row:
                row[key] = int(row[key])
        if "teacher_top_two_margin" in row:
            row["teacher_top_two_margin"] = float(row["teacher_top_two_margin"])
        if "planning_execution_rng_isolated" in row:
            row["planning_execution_rng_isolated"] = (
                row["planning_execution_rng_isolated"] == "True"
            )
    return rows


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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_clean(payload), indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.input_directory.resolve()
    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=True)
    planning_replications = 4
    rollout_horizon = 1
    planner_seed = 20260808
    temperature = 0.25
    scenarios_per_round = 10
    config = replace(
        AIRLConfig(),
        rollout_selector_horizon=rollout_horizon,
        parallel_worker_count=int(args.max_workers),
    )
    previous_gate = json.loads(
        (source / "distillation_gate.json").read_text(encoding="utf-8")
    )
    if (
        int(previous_gate["planning_replications"]) != planning_replications
        or int(previous_gate["rollout_horizon"]) != rollout_horizon
    ):
        raise ValueError("round-2 protocol differs from prior distillation")
    round0_rows = read_csv(source / "teacher_round0_rows.csv")
    round1_rows = read_csv(source / "teacher_round1_rows.csv")
    validation_rows = read_csv(source / "teacher_validation_rows.csv")
    selected_round1_seed = int(previous_gate["selected_round1_seed"])
    selected_student, _student_metadata = load_ddqn_agent(
        source / "models" / f"student_round_1_seed_{selected_round1_seed}.pt"
    )
    student_policy = DDQNPolicy(
        selected_student, f"distilled-round-1-seed-{selected_round1_seed}"
    )

    partitions = json.loads(
        (PACKAGE / "02_branch_and_targets" / "scenario_partitions.json").read_text(
            encoding="utf-8"
        )
    )
    round2_pairs = [
        (config.training_market_profile, int(seed))
        for seed in partitions["train"][
            2 * scenarios_per_round : 3 * scenarios_per_round
        ]
    ]
    validation_pairs = [
        (config.validation_market_profile, int(seed))
        for seed in partitions["validation"][:10]
    ]
    selected_behavior_seed = int(
        json.loads(
            (PACKAGE / "04_learning_metrics" / "selected_behavior_policy.json").read_text(
                encoding="utf-8"
            )
        )["training_seed"]
    )
    teacher_agent, _teacher_metadata = load_ddqn_agent(
        PACKAGE
        / "03_iterative_ddqn"
        / f"seed_{selected_behavior_seed}"
        / f"iteration_{config.iterative_target_refreshes}"
        / "model_full.pt"
    )
    teacher_policy = DDQNPolicy(
        teacher_agent, f"frozen-iterative-seed-{selected_behavior_seed}"
    )
    ordinary_agents: dict[int, Any] = {}
    for seed in config.rl_training_seeds:
        ordinary_agents[int(seed)], _metadata = load_ddqn_agent(
            PACKAGE / "models" / f"ordinary_ddqn_seed_{int(seed)}.pt"
        )

    round2_rows, round2_summaries = collect_teacher_labeled_corpus(
        config,
        round2_pairs,
        split="train",
        state_source="student_round_1",
        source_policy=student_policy,
        teacher_rollout_policy=teacher_policy,
        teacher_bootstrap_agent=teacher_agent,
        planning_replications=planning_replications,
        planner_seed=planner_seed,
        max_workers=config.parallel_worker_count,
    )
    combined = round0_rows + round1_rows + round2_rows
    agents: dict[int, Any] = {}
    metadata_rows: list[dict[str, Any]] = []
    histories: list[dict[str, Any]] = []
    for seed in config.rl_training_seeds:
        agent, metadata, history = train_distilled_policy(
            config,
            combined,
            validation_rows,
            training_seed=int(seed),
            temperature=temperature,
        )
        agents[int(seed)] = agent
        metadata_rows.append({**metadata, "distillation_round": 2})
        histories.extend({**row, "distillation_round": 2} for row in history)
        save_ddqn_agent(
            output / "models" / f"student_round_2_seed_{int(seed)}.pt",
            agent,
            metadata,
        )
    policies = [
        NamedPolicy("Ordinary-DDQN", agent, int(seed))
        for seed, agent in ordinary_agents.items()
    ] + [
        NamedPolicy("Distilled-Student-R2", agent, int(seed))
        for seed, agent in agents.items()
    ]
    validation_runs, _steps = evaluate_policy_grid(
        config,
        policies,
        validation_pairs,
        max_workers=config.parallel_worker_count,
    )
    for row in validation_runs:
        row["evaluation_split"] = "validation"
    contrasts = paired_hierarchical_policy_bootstrap(
        validation_runs,
        comparator_method="Ordinary-DDQN",
        resamples=config.bootstrap_resamples,
        noninferiority_margin=config.noninferiority_margin,
        seed=planner_seed + 302,
    )
    student_means = {
        seed: float(
            sum(
                float(row["canonical_objective"])
                for row in validation_runs
                if row["method"] == "Distilled-Student-R2"
                and int(row["training_seed"]) == seed
            )
            / len(validation_pairs)
        )
        for seed in config.rl_training_seeds
    }
    selected_seed = max(student_means, key=lambda seed: (student_means[seed], -seed))
    write_csv(output / "teacher_round2_rows.csv", round2_rows)
    write_csv(output / "teacher_round2_episode_summaries.csv", round2_summaries)
    write_csv(output / "student_round2_training_history.csv", histories)
    write_csv(output / "student_round2_validation_runs.csv", validation_runs)
    write_csv(output / "student_round2_validation_contrasts.csv", contrasts)
    write_json(output / "student_round2_metadata.json", metadata_rows)
    gate = {
        "schema": "abides_fkmm_teacher_student_round2_gate_v1",
        "planning_mode": "independent_forks",
        "planning_replications": planning_replications,
        "rollout_horizon": rollout_horizon,
        "temperature": temperature,
        "training_rows_total": len(combined),
        "training_unique_scenarios": len(
            {int(row["scenario_seed"]) for row in combined}
        ),
        "round2_rows": len(round2_rows),
        "all_teacher_rows_rng_isolated": all(
            bool(row["planning_execution_rng_isolated"])
            for row in combined + validation_rows
        ),
        "selected_round2_seed": int(selected_seed),
        "validation_contrasts": contrasts,
        "validation_superiority_signal": bool(contrasts)
        and all(bool(row["superiority_pass"]) for row in contrasts),
        "confirmatory_claim_allowed": False,
        "reason_confirmatory_claim_disallowed": (
            "distillation round selected on validation; fresh locked final test required"
        ),
    }
    write_json(output / "round2_gate.json", gate)
    print(json.dumps(_clean(gate), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
