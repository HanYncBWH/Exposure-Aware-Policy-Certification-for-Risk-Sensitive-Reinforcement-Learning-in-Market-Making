#!/usr/bin/env python3
"""Two-round on-policy distillation of the non-clairvoyant ABIDES teacher."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--scenarios-per-round", type=int, default=10)
    parser.add_argument("--validation-scenarios", type=int, default=10)
    parser.add_argument("--planning-replications", type=int, default=4)
    parser.add_argument("--rollout-horizon", type=int, default=1)
    parser.add_argument("--planner-seed", type=int, default=20260808)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--max-workers", type=int, default=3)
    return parser.parse_args()


def add_validation_split(rows: Iterable[dict[str, Any]]) -> None:
    for row in rows:
        row["evaluation_split"] = "validation"


def validation_seed_means(rows: list[dict[str, Any]], method: str) -> dict[int, float]:
    output: dict[int, float] = {}
    for seed in sorted(
        {int(row["training_seed"]) for row in rows if row["method"] == method}
    ):
        values = [
            float(row["canonical_objective"])
            for row in rows
            if row["method"] == method and int(row["training_seed"]) == seed
        ]
        output[seed] = float(sum(values) / len(values))
    return output


def train_replicas(
    config: AIRLConfig,
    training_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    *,
    temperature: float,
    output: Path,
    round_index: int,
) -> tuple[dict[int, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    agents: dict[int, Any] = {}
    metadata_rows: list[dict[str, Any]] = []
    histories: list[dict[str, Any]] = []
    for seed in config.rl_training_seeds:
        agent, metadata, history = train_distilled_policy(
            config,
            training_rows,
            validation_rows,
            training_seed=int(seed),
            temperature=float(temperature),
        )
        agents[int(seed)] = agent
        metadata_rows.append({**metadata, "distillation_round": int(round_index)})
        histories.extend(
            {**row, "distillation_round": int(round_index)} for row in history
        )
        save_ddqn_agent(
            output / "models" / f"student_round_{round_index}_seed_{int(seed)}.pt",
            agent,
            metadata,
        )
    return agents, metadata_rows, histories


def main() -> int:
    args = parse_args()
    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = replace(
        AIRLConfig(),
        rollout_selector_horizon=int(args.rollout_horizon),
        parallel_worker_count=int(args.max_workers),
    )
    partitions = json.loads(
        (PACKAGE / "02_branch_and_targets" / "scenario_partitions.json").read_text(
            encoding="utf-8"
        )
    )
    round_count = int(args.scenarios_per_round)
    if 2 * round_count > len(partitions["train"]):
        raise ValueError("two distillation rounds exceed frozen training scenarios")
    round0_pairs = [
        (config.training_market_profile, int(seed))
        for seed in partitions["train"][:round_count]
    ]
    round1_pairs = [
        (config.training_market_profile, int(seed))
        for seed in partitions["train"][round_count : 2 * round_count]
    ]
    validation_pairs = [
        (config.validation_market_profile, int(seed))
        for seed in partitions["validation"][: int(args.validation_scenarios)]
    ]

    selected_seed = int(
        json.loads(
            (PACKAGE / "04_learning_metrics" / "selected_behavior_policy.json").read_text(
                encoding="utf-8"
            )
        )["training_seed"]
    )
    iterative_path = (
        PACKAGE
        / "03_iterative_ddqn"
        / f"seed_{selected_seed}"
        / f"iteration_{config.iterative_target_refreshes}"
        / "model_full.pt"
    )
    teacher_agent, _teacher_metadata = load_ddqn_agent(iterative_path)
    teacher_rollout_policy = DDQNPolicy(
        teacher_agent, f"frozen-iterative-seed-{selected_seed}"
    )
    ordinary_agents: dict[int, Any] = {}
    for seed in config.rl_training_seeds:
        ordinary_agents[int(seed)], _metadata = load_ddqn_agent(
            PACKAGE / "models" / f"ordinary_ddqn_seed_{int(seed)}.pt"
        )
    behavior_policy = DDQNPolicy(
        ordinary_agents[selected_seed], f"frozen-ordinary-seed-{selected_seed}"
    )

    round0_rows, round0_summaries = collect_teacher_labeled_corpus(
        config,
        round0_pairs,
        split="train",
        state_source="ordinary_behavior",
        source_policy=behavior_policy,
        teacher_rollout_policy=teacher_rollout_policy,
        teacher_bootstrap_agent=teacher_agent,
        planning_replications=int(args.planning_replications),
        planner_seed=int(args.planner_seed),
        max_workers=config.parallel_worker_count,
    )
    validation_rows, validation_summaries = collect_teacher_labeled_corpus(
        config,
        validation_pairs,
        split="validation",
        state_source="ordinary_validation",
        source_policy=behavior_policy,
        teacher_rollout_policy=teacher_rollout_policy,
        teacher_bootstrap_agent=teacher_agent,
        planning_replications=int(args.planning_replications),
        planner_seed=int(args.planner_seed),
        max_workers=config.parallel_worker_count,
    )
    round0_agents, round0_metadata, round0_history = train_replicas(
        config,
        round0_rows,
        validation_rows,
        temperature=float(args.temperature),
        output=output,
        round_index=0,
    )
    ordinary_named = [
        NamedPolicy("Ordinary-DDQN", agent, int(seed))
        for seed, agent in ordinary_agents.items()
    ]
    round0_named = [
        NamedPolicy("Distilled-Student-R0", agent, int(seed))
        for seed, agent in round0_agents.items()
    ]
    validation_run0, _steps0 = evaluate_policy_grid(
        config,
        ordinary_named + round0_named,
        validation_pairs,
        max_workers=config.parallel_worker_count,
    )
    add_validation_split(validation_run0)
    means0 = validation_seed_means(validation_run0, "Distilled-Student-R0")
    selected_round0_seed = max(means0, key=lambda seed: (means0[seed], -seed))
    round1_source = DDQNPolicy(
        round0_agents[selected_round0_seed],
        f"distilled-round-0-seed-{selected_round0_seed}",
    )

    round1_rows, round1_summaries = collect_teacher_labeled_corpus(
        config,
        round1_pairs,
        split="train",
        state_source="student_round_0",
        source_policy=round1_source,
        teacher_rollout_policy=teacher_rollout_policy,
        teacher_bootstrap_agent=teacher_agent,
        planning_replications=int(args.planning_replications),
        planner_seed=int(args.planner_seed),
        max_workers=config.parallel_worker_count,
    )
    combined_training = round0_rows + round1_rows
    round1_agents, round1_metadata, round1_history = train_replicas(
        config,
        combined_training,
        validation_rows,
        temperature=float(args.temperature),
        output=output,
        round_index=1,
    )
    round1_named = [
        NamedPolicy("Distilled-Student-R1", agent, int(seed))
        for seed, agent in round1_agents.items()
    ]
    validation_run1, _steps1 = evaluate_policy_grid(
        config,
        ordinary_named + round1_named,
        validation_pairs,
        max_workers=config.parallel_worker_count,
    )
    add_validation_split(validation_run1)
    contrasts0 = paired_hierarchical_policy_bootstrap(
        validation_run0,
        comparator_method="Ordinary-DDQN",
        resamples=config.bootstrap_resamples,
        noninferiority_margin=config.noninferiority_margin,
        seed=int(args.planner_seed) + 300,
    )
    contrasts1 = paired_hierarchical_policy_bootstrap(
        validation_run1,
        comparator_method="Ordinary-DDQN",
        resamples=config.bootstrap_resamples,
        noninferiority_margin=config.noninferiority_margin,
        seed=int(args.planner_seed) + 301,
    )
    means1 = validation_seed_means(validation_run1, "Distilled-Student-R1")
    selected_round1_seed = max(means1, key=lambda seed: (means1[seed], -seed))

    write_csv(output / "teacher_round0_rows.csv", round0_rows)
    write_csv(output / "teacher_round1_rows.csv", round1_rows)
    write_csv(output / "teacher_validation_rows.csv", validation_rows)
    write_csv(
        output / "teacher_episode_summaries.csv",
        round0_summaries + round1_summaries + validation_summaries,
    )
    write_csv(output / "student_training_history.csv", round0_history + round1_history)
    write_csv(output / "student_validation_runs_round0.csv", validation_run0)
    write_csv(output / "student_validation_runs_round1.csv", validation_run1)
    write_csv(output / "student_validation_contrasts.csv", contrasts0 + contrasts1)
    write_json(output / "student_metadata.json", round0_metadata + round1_metadata)
    gate = {
        "schema": "abides_fkmm_teacher_student_distillation_gate_v1",
        "planning_mode": "independent_forks",
        "planning_replications": int(args.planning_replications),
        "rollout_horizon": int(args.rollout_horizon),
        "teacher_training_rows_round0": len(round0_rows),
        "teacher_training_rows_round1": len(round1_rows),
        "teacher_validation_rows": len(validation_rows),
        "all_teacher_rows_rng_isolated": all(
            bool(row["planning_execution_rng_isolated"])
            for row in combined_training + validation_rows
        ),
        "selected_round0_seed": int(selected_round0_seed),
        "selected_round1_seed": int(selected_round1_seed),
        "round0_validation_contrasts": contrasts0,
        "round1_validation_contrasts": contrasts1,
        "round1_validation_superiority_signal": bool(contrasts1)
        and all(bool(row["superiority_pass"]) for row in contrasts1),
        "confirmatory_claim_allowed": False,
        "reason_confirmatory_claim_disallowed": (
            "student architecture and round were selected on validation scenarios"
        ),
    }
    write_json(output / "distillation_gate.json", gate)
    print(json.dumps(_clean(gate), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
