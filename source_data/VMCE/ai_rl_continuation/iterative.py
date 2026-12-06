"""Fixed three-refresh iterative counterfactual Double-DQN pipeline."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from abides_fkmm import canonical_hash, contract_sha256

from .branching import (
    BranchState,
    generate_counterfactual_dataset,
    semantic_jsonl_bytes,
)
from .config import AIRLConfig
from .ddqn import DDQNAgent, DDQNPolicy, save_ddqn_agent
from .fitters import train_ranked_fitted_q
from .research_metrics import (
    compare_optimal_action_sets,
    evaluate_action_quality,
    margin_thresholds,
)


TARGET_KEY_FIELDS = (
    "split",
    "market_profile",
    "scenario_seed",
    "decision_index",
    "rollout_horizon",
    "candidate_action",
)


def policy_sha256(agent: DDQNAgent) -> str:
    metadata = agent.metadata()
    payload = {
        "online_sha256": metadata["online_sha256"],
        "target_sha256": metadata["target_sha256"],
        "feature_mean": metadata["feature_mean"],
        "feature_std": metadata["feature_std"],
        "output_mean": metadata["output_mean"],
        "output_std": metadata["output_std"],
    }
    return canonical_hash(payload)


def target_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    payload = [
        {
            **{key: row.get(key) for key in TARGET_KEY_FIELDS},
            "action_valid": bool(row.get("action_valid", True)),
            "target_value": float(row["target_value"]),
            "optimal_action_set": list(row.get("optimal_action_set", [])),
        }
        for row in sorted(
            rows,
            key=lambda row: tuple(str(row.get(key)) for key in TARGET_KEY_FIELDS),
        )
    ]
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def target_change(
    previous_rows: Sequence[Mapping[str, Any]] | None,
    current_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if previous_rows is None:
        return {
            "target_change_count": 0,
            "mean_absolute_target_change": None,
            "maximum_absolute_target_change": None,
            "best_action_set_stability": None,
        }

    def mapping(
        rows: Sequence[Mapping[str, Any]],
    ) -> dict[tuple[Any, ...], tuple[float, tuple[int, ...]]]:
        return {
            tuple(row.get(key) for key in TARGET_KEY_FIELDS): (
                float(row["target_value"]),
                tuple(int(value) for value in row.get("optimal_action_set", [])),
            )
            for row in rows
        }

    previous = mapping(previous_rows)
    current = mapping(current_rows)
    if set(previous) != set(current):
        raise ValueError("iteration target keys changed")
    changes = np.asarray(
        [abs(current[key][0] - previous[key][0]) for key in current],
        dtype=float,
    )
    state_fields = TARGET_KEY_FIELDS[:-1]

    def state_sets(
        rows: Sequence[Mapping[str, Any]],
    ) -> dict[tuple[Any, ...], tuple[int, ...]]:
        return {
            tuple(row.get(key) for key in state_fields): tuple(
                int(value) for value in row.get("optimal_action_set", [])
            )
            for row in rows
        }

    previous_sets = state_sets(previous_rows)
    current_sets = state_sets(current_rows)
    stable = np.mean(
        [previous_sets[key] == current_sets[key] for key in current_sets]
    )
    return {
        "target_change_count": len(changes),
        "mean_absolute_target_change": float(np.mean(changes)),
        "median_absolute_target_change": float(np.median(changes)),
        "p95_absolute_target_change": float(np.quantile(changes, 0.95)),
        "maximum_absolute_target_change": float(np.max(changes)),
        "best_action_set_stability": float(stable),
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )


def run_iterative_replica(
    config: AIRLConfig,
    branch_states: Sequence[BranchState],
    behavior_episode_rows: Sequence[Mapping[str, Any]],
    ordinary_agent: DDQNAgent,
    *,
    training_seed: int,
    output_directory: Path,
    heldout_evaluator: Callable[[DDQNAgent, int, int], Mapping[str, Any]]
    | None = None,
) -> dict[str, Any]:
    """Execute Q0 -> Q1 -> Q2 -> Q3 with independently verified full/tail data."""

    output_directory.mkdir(parents=True, exist_ok=True)
    current_agent = ordinary_agent
    previous_rows: Sequence[Mapping[str, Any]] | None = None
    iteration_rows: list[dict[str, Any]] = []
    training_history: list[dict[str, Any]] = []
    final_full_agent: DDQNAgent | None = None
    final_tail_agent: DDQNAgent | None = None
    final_full_rows: list[dict[str, Any]] = []
    final_tail_rows: list[dict[str, Any]] = []
    all_execution_rows: list[dict[str, Any]] = []
    for iteration in range(1, int(config.iterative_target_refreshes) + 1):
        iteration_directory = output_directory / f"iteration_{iteration}"
        rollout_policy_hash = policy_sha256(current_agent)
        rollout_policy = DDQNPolicy(
            current_agent,
            f"iterative-seed-{training_seed}-q{iteration - 1}-{rollout_policy_hash[:12]}",
        )
        iteration_config = replace(
            config,
            rollout_horizons=(int(config.iterative_rollout_horizon),),
            experiment_name=(
                f"{config.experiment_name}-iterative-seed-{training_seed}-"
                f"refresh-{iteration}"
            ),
        )
        generated = generate_counterfactual_dataset(
            iteration_config,
            branch_states,
            behavior_episode_rows,
            rollout_policy,
            current_agent,
            output_directory=iteration_directory / "generation_work",
            reuse_checkpoint_ladders=True,
            measure_checkpoint_memory=False,
            audit_target_cache=False,
        )
        full_rows = [dict(row) for row in generated["full_rows"]]
        tail_rows = [dict(row) for row in generated["checkpoint_rows"]]
        (iteration_directory / "counterfactual_full_replay.jsonl").write_bytes(
            generated["full_semantic_bytes"]
        )
        (
            iteration_directory / "counterfactual_checkpoint_tail.jsonl"
        ).write_bytes(generated["tail_semantic_bytes"])
        train_full = [row for row in full_rows if row["split"] == "train"]
        train_tail = [row for row in tail_rows if row["split"] == "train"]
        validation_full = [
            row for row in full_rows if row["split"] == "validation"
        ]
        validation_tail = [
            row for row in tail_rows if row["split"] == "validation"
        ]
        full_agent, full_metadata, full_history = train_ranked_fitted_q(
            iteration_config,
            train_full,
            validation_full,
            training_seed=int(training_seed),
            kind=f"iterative_counterfactual_full_refresh_{iteration}",
        )
        tail_agent, tail_metadata, tail_history = train_ranked_fitted_q(
            iteration_config,
            train_tail,
            validation_tail,
            training_seed=int(training_seed),
            kind=f"iterative_counterfactual_tail_refresh_{iteration}",
        )
        save_ddqn_agent(
            iteration_directory / "model_full.pt", full_agent, full_metadata
        )
        save_ddqn_agent(
            iteration_directory / "model_tail.pt", tail_agent, tail_metadata
        )
        for row in full_history:
            training_history.append(
                {
                    **row,
                    "iteration": iteration,
                    "dataset_mode": "full_replay",
                }
            )
        for row in tail_history:
            training_history.append(
                {
                    **row,
                    "iteration": iteration,
                    "dataset_mode": "checkpoint_tail",
                }
            )
        thresholds = margin_thresholds(
            train_full,
            exact_tolerance=config.exact_optimality_tolerance,
        )
        validation_summary, state_metrics, strata = evaluate_action_quality(
            full_agent,
            validation_full,
            exact_tolerance=config.exact_optimality_tolerance,
            epsilon_tolerance=config.epsilon_optimality_tolerance,
            thresholds=thresholds,
        )
        full_tail_sets = compare_optimal_action_sets(
            full_rows,
            tail_rows,
            tolerance=config.exact_optimality_tolerance,
        )
        heldout = (
            {}
            if heldout_evaluator is None
            else dict(heldout_evaluator(full_agent, int(training_seed), iteration))
        )
        change = target_change(previous_rows, full_rows)
        model_hash_equal = (
            policy_sha256(full_agent) == policy_sha256(tail_agent)
        )
        iteration_record = {
            "training_seed": int(training_seed),
            "iteration": int(iteration),
            "rollout_horizon": int(config.iterative_rollout_horizon),
            "rollout_policy_hash": rollout_policy_hash,
            "bootstrap_online_hash": current_agent.metadata()["online_sha256"],
            "bootstrap_target_hash": current_agent.metadata()["target_sha256"],
            "full_target_hash": target_sha256(full_rows),
            "tail_target_hash": target_sha256(tail_rows),
            "target_hash_equal": target_sha256(full_rows)
            == target_sha256(tail_rows),
            "full_model_hash": policy_sha256(full_agent),
            "tail_model_hash": policy_sha256(tail_agent),
            "model_hash_equal": model_hash_equal,
            "dataset_byte_identical": bool(
                generated["summary"]["dataset_byte_identical"]
            ),
            "maximum_transition_epsilon": float(
                generated["summary"]["maximum_transition_epsilon"]
            ),
            "maximum_rollout_epsilon": float(
                generated["summary"]["maximum_rollout_epsilon"]
            ),
            "maximum_target_epsilon": float(
                generated["summary"]["maximum_target_epsilon"]
            ),
            "optimal_action_set_equality_rate": float(
                full_tail_sets["equality_rate"]
            ),
            "fitted_residual_mae": float(validation_summary["target_mae"]),
            "validation_target_mae": float(validation_summary["target_mae"]),
            "validation_target_rmse": float(validation_summary["target_rmse"]),
            "validation_best_set_membership_rate": float(
                validation_summary["best_set_membership_rate"]
            ),
            "validation_unique_optimum_agreement_rate": float(
                validation_summary["unique_optimum_agreement_rate"]
            ),
            "validation_mean_regret": float(
                validation_summary["mean_regret"]
            ),
            "action_contract_sha256": contract_sha256(),
            "stopping_protocol": (
                f"fixed_{config.iterative_target_refreshes}_target_refreshes"
            ),
            "convergence_claim": False,
            "interpretation": "iterative_stabilization",
            **change,
            **heldout,
        }
        _write_json(iteration_directory / "iteration_record.json", iteration_record)
        _write_json(
            iteration_directory / "validation_action_metrics.json",
            validation_summary,
        )
        _write_json(
            iteration_directory / "validation_action_state_metrics.json",
            state_metrics,
        )
        _write_json(
            iteration_directory / "validation_margin_strata.json", strata
        )
        iteration_rows.append(iteration_record)
        all_execution_rows.extend(
            {
                **row,
                "training_seed": int(training_seed),
                "iteration": int(iteration),
            }
            for row in generated["execution_rows"]
        )
        previous_rows = full_rows
        current_agent = full_agent
        final_full_agent = full_agent
        final_tail_agent = tail_agent
        final_full_rows = full_rows
        final_tail_rows = tail_rows
    if final_full_agent is None or final_tail_agent is None:
        raise RuntimeError("iterative pipeline executed zero refreshes")
    return {
        "full_agent": final_full_agent,
        "tail_agent": final_tail_agent,
        "full_rows": final_full_rows,
        "tail_rows": final_tail_rows,
        "iteration_rows": iteration_rows,
        "training_history": training_history,
        "execution_rows": all_execution_rows,
    }


def _run_iterative_replica_worker(
    payload: tuple[
        AIRLConfig,
        Sequence[BranchState],
        Sequence[Mapping[str, Any]],
        DDQNAgent,
        int,
        Path,
    ],
) -> tuple[int, dict[str, Any]]:
    config, states, episodes, ordinary_agent, training_seed, directory = payload
    return int(training_seed), run_iterative_replica(
        config,
        states,
        episodes,
        ordinary_agent,
        training_seed=int(training_seed),
        output_directory=directory / f"seed_{training_seed}",
    )


def run_iterative_replicas(
    config: AIRLConfig,
    branch_states: Sequence[BranchState],
    behavior_episode_rows: Sequence[Mapping[str, Any]],
    ordinary_agents: Mapping[int, DDQNAgent],
    *,
    output_directory: Path,
    max_workers: int,
) -> dict[int, dict[str, Any]]:
    """Run seed replicas in isolated processes while preserving seed semantics."""

    tasks = [
        (
            config,
            tuple(branch_states),
            tuple(dict(row) for row in behavior_episode_rows),
            ordinary_agents[int(seed)],
            int(seed),
            output_directory,
        )
        for seed in config.rl_training_seeds
    ]
    workers = min(max(1, int(max_workers)), len(tasks))
    if workers == 1:
        return dict(_run_iterative_replica_worker(task) for task in tasks)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_run_iterative_replica_worker, tasks))
    return dict(results)
