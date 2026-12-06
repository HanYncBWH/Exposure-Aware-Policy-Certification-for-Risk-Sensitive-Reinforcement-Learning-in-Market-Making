"""On-policy distillation of the RNG-isolated ABIDES-FKMM rollout teacher."""

from __future__ import annotations

import copy
import math
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from abides_fkmm.action_contract import valid_action_mask
from model.config import make_environment

from .config import AIRLConfig, make_profile_config
from .ddqn import DDQNAgent
from .networks import set_global_seed, transform_observation
from .nonclairvoyant import select_action_with_rollouts


def collect_teacher_labeled_episode(
    config: AIRLConfig,
    *,
    profile_name: str,
    scenario_seed: int,
    split: str,
    state_source: str,
    source_policy: Any,
    teacher_rollout_policy: Any,
    teacher_bootstrap_agent: Any,
    planning_replications: int,
    planner_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Label every state visited by ``source_policy`` with the frozen teacher."""

    environment = make_environment(
        make_profile_config(
            profile_name,
            checkpoint_interval=config.checkpoint_interval,
            horizon=config.horizon,
        )
    )
    observation = environment.reset(seed=int(scenario_seed))
    prefix: list[int] = []
    rows: list[dict[str, Any]] = []
    rewards: list[float] = []
    inventories: list[float] = []
    teacher_agreement = 0
    total_planning_ms = 0.0
    final_info: Mapping[str, Any] = {}
    for decision_index in range(config.horizon):
        observation_before = np.asarray(observation, dtype=float).reshape(-1)
        teacher = select_action_with_rollouts(
            config,
            environment,
            observation_before,
            prefix,
            profile_name=profile_name,
            scenario_seed=int(scenario_seed),
            decision_index=int(decision_index),
            rollout_policy=teacher_rollout_policy,
            bootstrap_agent=teacher_bootstrap_agent,
            planning_mode="independent_forks",
            planning_replications=int(planning_replications),
            planner_seed=int(planner_seed),
        )
        source_action = int(source_policy.act(observation_before))
        teacher_action = int(teacher["selected_action"])
        teacher_agreement += int(source_action == teacher_action)
        total_planning_ms += float(teacher["planning_latency_ms"])
        rows.append(
            {
                "split": str(split),
                "state_source": str(state_source),
                "market_profile": str(profile_name),
                "scenario_seed": int(scenario_seed),
                "decision_index": int(decision_index),
                "observation": observation_before.astype(float).tolist(),
                "observation_transformed": transform_observation(
                    observation_before
                )
                .astype(float)
                .tolist(),
                "valid_actions": list(teacher["valid_actions"]),
                "teacher_action": teacher_action,
                "source_action": source_action,
                "source_teacher_agreement": source_action == teacher_action,
                "teacher_target_means": list(teacher["target_means"]),
                "teacher_target_standard_errors": list(
                    teacher["target_standard_errors"]
                ),
                "teacher_optimal_action_set": list(
                    teacher["optimal_action_set"]
                ),
                "teacher_top_two_margin": float(teacher["top_two_margin"]),
                "fork_seeds": list(teacher["fork_seeds"]),
                "planning_execution_rng_isolated": bool(
                    teacher["planning_execution_rng_isolated"]
                ),
            }
        )
        next_observation, reward, done, info = environment.step(source_action)
        if decision_index == config.horizon - 1 and not done:
            terminal_reward, terminal_info = environment.finalize_episode()
            reward = float(reward) + float(terminal_reward)
            info = terminal_info
            done = True
        prefix.append(source_action)
        rewards.append(float(reward))
        inventories.append(float(info.get("exchange_inventory", 0.0)))
        observation = next_observation
        final_info = info
        if done:
            break
    inventory_array = np.asarray(inventories, dtype=float)
    reward_sum = float(sum(rewards))
    return rows, {
        "split": str(split),
        "state_source": str(state_source),
        "market_profile": str(profile_name),
        "scenario_seed": int(scenario_seed),
        "step_count": len(rows),
        "source_teacher_agreement_rate": teacher_agreement / max(1, len(rows)),
        "source_canonical_objective": reward_sum
        - config.inventory_penalty * float(np.sum(inventory_array**2)),
        "source_raw_net_pnl": float(
            reward_sum
            if final_info.get("terminal_pnl") is None
            else final_info["terminal_pnl"]
        ),
        "planning_elapsed_seconds": total_planning_ms / 1000.0,
    }


def _collection_worker(payload: tuple[Any, ...]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return collect_teacher_labeled_episode(
        payload[0],
        profile_name=payload[1],
        scenario_seed=payload[2],
        split=payload[3],
        state_source=payload[4],
        source_policy=payload[5],
        teacher_rollout_policy=payload[6],
        teacher_bootstrap_agent=payload[7],
        planning_replications=payload[8],
        planner_seed=payload[9],
    )


def collect_teacher_labeled_corpus(
    config: AIRLConfig,
    scenario_profile_pairs: Sequence[tuple[str, int]],
    *,
    split: str,
    state_source: str,
    source_policy: Any,
    teacher_rollout_policy: Any,
    teacher_bootstrap_agent: Any,
    planning_replications: int,
    planner_seed: int,
    max_workers: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = [
        (
            config,
            str(profile),
            int(seed),
            str(split),
            str(state_source),
            source_policy,
            teacher_rollout_policy,
            teacher_bootstrap_agent,
            int(planning_replications),
            int(planner_seed),
        )
        for profile, seed in scenario_profile_pairs
    ]
    workers = min(max(1, int(max_workers)), max(1, len(tasks)))
    if workers == 1:
        results = [_collection_worker(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_collection_worker, tasks))
    return (
        [row for corpus, _summary in results for row in corpus],
        [summary for _corpus, summary in results],
    )


def _soft_teacher_targets(
    rows: Sequence[Mapping[str, Any]],
    *,
    action_count: int,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probabilities = np.zeros((len(rows), int(action_count)), dtype=np.float32)
    masks = np.zeros_like(probabilities, dtype=bool)
    margins = np.zeros(len(rows), dtype=np.float32)
    for index, row in enumerate(rows):
        scores = np.asarray(
            [
                -np.inf if value is None else float(value)
                for value in row["teacher_target_means"]
            ],
            dtype=float,
        )
        mask = np.isfinite(scores)
        masks[index] = mask
        centered = (scores[mask] - float(np.max(scores[mask]))) / max(
            1.0e-6, float(temperature)
        )
        weights = np.exp(np.clip(centered, -50.0, 0.0))
        probabilities[index, mask] = (weights / np.sum(weights)).astype(np.float32)
        margins[index] = float(row["teacher_top_two_margin"])
    positive = margins[margins > 0.0]
    scale = float(np.median(positive)) if len(positive) else 1.0
    confidence = np.clip(0.5 + margins / max(scale, 1.0e-6), 0.5, 3.0)
    confidence /= float(np.mean(confidence))
    return probabilities, masks, confidence.astype(np.float32)


def train_distilled_policy(
    config: AIRLConfig,
    training_rows: Sequence[Mapping[str, Any]],
    validation_rows: Sequence[Mapping[str, Any]],
    *,
    training_seed: int,
    temperature: float = 0.25,
) -> tuple[DDQNAgent, dict[str, Any], list[dict[str, Any]]]:
    """Fit a tie-aware soft policy to independent-fork teacher preferences."""

    if not training_rows or not validation_rows:
        raise ValueError("distillation requires non-empty training and validation rows")
    set_global_seed(int(training_seed), deterministic=config.deterministic_torch)
    training_features = np.asarray(
        [row["observation_transformed"] for row in training_rows], dtype=np.float32
    )
    validation_features = np.asarray(
        [row["observation_transformed"] for row in validation_rows], dtype=np.float32
    )
    feature_mean = np.mean(training_features, axis=0).astype(np.float32)
    feature_std = np.maximum(
        np.std(training_features, axis=0).astype(np.float32), 1.0e-6
    )
    train_x = (training_features - feature_mean) / feature_std
    validation_x = (validation_features - feature_mean) / feature_std
    train_targets, train_masks, train_weights = _soft_teacher_targets(
        training_rows,
        action_count=config.action_count,
        temperature=float(temperature),
    )
    validation_targets, validation_masks, _validation_weights = _soft_teacher_targets(
        validation_rows,
        action_count=config.action_count,
        temperature=float(temperature),
    )
    validation_actions = np.asarray(
        [int(row["teacher_action"]) for row in validation_rows], dtype=np.int64
    )
    agent = DDQNAgent(
        int(training_features.shape[1]),
        config.action_count,
        config.online_ddqn_hidden,
        seed=int(training_seed),
        learning_rate=config.online_ddqn_learning_rate,
        discount=config.discount,
        gradient_clip=config.online_ddqn_gradient_clip,
        deterministic=config.deterministic_torch,
    )
    agent.set_normalization(feature_mean, feature_std)
    rng = np.random.RandomState(int(training_seed) + 31000)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = math.inf
    best_epoch = -1
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()

    def loss_vector(
        logits: torch.Tensor,
        targets: torch.Tensor,
        masks: torch.Tensor,
    ) -> torch.Tensor:
        masked_logits = logits.masked_fill(~masks, -1.0e9)
        log_probabilities = torch.log_softmax(masked_logits, dim=1)
        return -(targets * log_probabilities).sum(dim=1)

    for epoch in range(config.offline_epochs):
        permutation = rng.permutation(len(training_rows))
        epoch_losses: list[float] = []
        agent.online.train()
        for start in range(0, len(permutation), config.offline_batch_size):
            indices = permutation[start : start + config.offline_batch_size]
            if len(indices) < 2:
                continue
            feature_tensor = torch.from_numpy(train_x[indices])
            target_tensor = torch.from_numpy(train_targets[indices])
            mask_tensor = torch.from_numpy(train_masks[indices])
            weight_tensor = torch.from_numpy(train_weights[indices])
            losses = loss_vector(agent.online(feature_tensor), target_tensor, mask_tensor)
            loss = torch.mean(losses * weight_tensor)
            agent.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.online.parameters(), agent.gradient_clip)
            agent.optimizer.step()
            agent.update_count += 1
            epoch_losses.append(float(loss.detach().cpu()))
        agent.online.eval()
        with torch.no_grad():
            logits = agent.online(torch.from_numpy(validation_x))
            masks_tensor = torch.from_numpy(validation_masks)
            validation_loss = float(
                torch.mean(
                    loss_vector(
                        logits,
                        torch.from_numpy(validation_targets),
                        masks_tensor,
                    )
                ).cpu()
            )
            predictions = (
                logits.masked_fill(~masks_tensor, -torch.inf)
                .argmax(dim=1)
                .cpu()
                .numpy()
            )
            agreement = float(np.mean(predictions == validation_actions))
        history.append(
            {
                "training_seed": int(training_seed),
                "epoch": int(epoch + 1),
                "training_loss": float(np.mean(epoch_losses)),
                "validation_cross_entropy": validation_loss,
                "validation_teacher_action_agreement": agreement,
            }
        )
        if validation_loss < best_loss - 1.0e-8:
            best_loss = validation_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(agent.online.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if (
            epoch + 1 >= config.offline_min_epochs
            and stale_epochs >= config.offline_early_stopping_patience
        ):
            break
    if best_state is None:
        raise RuntimeError("distillation did not produce a model state")
    agent.online.load_state_dict(best_state)
    agent.sync_target()
    metadata = {
        **agent.metadata(),
        "kind": "independent_fork_teacher_policy_distillation",
        "training_seed": int(training_seed),
        "training_rows": len(training_rows),
        "validation_rows": len(validation_rows),
        "training_unique_scenarios": len(
            {int(row["scenario_seed"]) for row in training_rows}
        ),
        "teacher_temperature": float(temperature),
        "best_epoch": int(best_epoch),
        "best_validation_cross_entropy": float(best_loss),
        "best_validation_teacher_action_agreement": float(
            history[best_epoch - 1]["validation_teacher_action_agreement"]
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "objective": "confidence_weighted_tie_aware_soft_teacher_policy",
    }
    return agent, metadata, history
