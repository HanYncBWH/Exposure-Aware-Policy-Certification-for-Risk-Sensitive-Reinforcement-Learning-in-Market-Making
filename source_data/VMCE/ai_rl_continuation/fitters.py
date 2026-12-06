"""Normalized, ranking-aware and conservative fitted-Q learners."""

from __future__ import annotations

import copy
import math
import time
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from abides_fkmm.action_contract import valid_action_mask

from .config import AIRLConfig
from .ddqn import DDQNAgent
from .research_metrics import (
    evaluate_action_quality,
    group_action_rows,
    margin_thresholds,
)


def valid_training_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in rows
        if bool(row.get("action_valid", True))
        and bool(
            valid_action_mask(row["observation"])[int(row["candidate_action"])]
        )
    ]


def _row_margin_weights(
    rows: Sequence[Mapping[str, Any]],
    *,
    cap: float,
) -> np.ndarray:
    margins: dict[tuple[Any, ...], float] = {}
    grouped = group_action_rows(rows)
    positive: list[float] = []
    for key, state_rows in grouped.items():
        values = np.sort(
            np.asarray(
                [
                    float(row["target_value"])
                    for row in state_rows
                    if bool(row.get("action_valid", True))
                ]
            )
        )[::-1]
        margin = float(values[0] - values[1]) if len(values) > 1 else 0.0
        margins[key] = margin
        if margin > 0.0:
            positive.append(margin)
    scale = float(np.median(positive)) if positive else 1.0
    scale = max(scale, 1.0e-6)
    output = []
    for row in rows:
        key = (
            row.get("split"),
            row.get("market_profile"),
            row.get("scenario_seed"),
            row.get("decision_index"),
            row.get("rollout_horizon"),
        )
        output.append(1.0 + min(float(cap), margins.get(key, 0.0) / scale))
    return np.asarray(output, dtype=np.float32)


def _dense_state_tensors(
    rows: Sequence[Mapping[str, Any]],
    agent: DDQNAgent,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    groups = group_action_rows(rows)
    observations: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for state_rows in groups.values():
        observation = state_rows[0]["observation"]
        observations.append(
            agent._normalize_features(  # noqa: SLF001 - shared frozen preprocessing
                np.asarray(
                    state_rows[0]["observation_transformed"], dtype=np.float32
                )
            )
        )
        target = np.zeros(agent.action_count, dtype=np.float32)
        mask = np.zeros(agent.action_count, dtype=bool)
        for row in state_rows:
            action = int(row["candidate_action"])
            if not bool(row.get("action_valid", True)):
                continue
            target[action] = (
                float(row["target_value"]) - agent.output_mean
            ) / agent.output_std
            mask[action] = True
        observations[-1] = observations[-1].astype(np.float32, copy=False)
        targets.append(target)
        masks.append(mask)
    return (
        torch.from_numpy(np.stack(observations)),
        torch.from_numpy(np.stack(targets)),
        torch.from_numpy(np.stack(masks)),
    )


def _ranking_loss(
    network: torch.nn.Module,
    observations: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    *,
    tolerance: float,
) -> torch.Tensor:
    predictions = network(observations)
    predicted_differences = predictions.unsqueeze(2) - predictions.unsqueeze(1)
    target_differences = targets.unsqueeze(2) - targets.unsqueeze(1)
    pair_mask = (
        masks.unsqueeze(2)
        & masks.unsqueeze(1)
        & (target_differences.abs() > float(tolerance))
    )
    if not bool(torch.any(pair_mask)):
        return predictions.sum() * 0.0
    signs = torch.sign(target_differences)
    losses = torch.nn.functional.softplus(
        -signs * predicted_differences
    )
    weights = torch.clamp(target_differences.abs(), min=0.25, max=4.0)
    return torch.sum(losses[pair_mask] * weights[pair_mask]) / torch.sum(
        weights[pair_mask]
    )


def train_ranked_fitted_q(
    config: AIRLConfig,
    training_rows: Sequence[Mapping[str, Any]],
    validation_rows: Sequence[Mapping[str, Any]],
    *,
    training_seed: int,
    kind: str,
    cql_alpha: float = 0.0,
) -> tuple[DDQNAgent, dict[str, Any], list[dict[str, Any]]]:
    """Fit standardized targets with Huber, ranking, margin and optional CQL."""

    train = valid_training_rows(training_rows)
    validation = valid_training_rows(validation_rows)
    if not train or not validation:
        raise ValueError("ranked fitted-Q requires non-empty train/validation rows")
    input_dim = len(train[0]["observation_transformed"])
    agent = DDQNAgent(
        input_dim,
        config.action_count,
        config.online_ddqn_hidden,
        seed=int(training_seed),
        learning_rate=config.online_ddqn_learning_rate,
        discount=config.discount,
        gradient_clip=config.online_ddqn_gradient_clip,
        deterministic=config.deterministic_torch,
    )
    feature_values = np.asarray(
        [row["observation_transformed"] for row in train], dtype=np.float32
    )
    target_values = np.asarray(
        [float(row["target_value"]) for row in train], dtype=np.float32
    )
    feature_mean = np.mean(feature_values, axis=0)
    feature_std = np.std(feature_values, axis=0)
    target_mean = float(np.mean(target_values))
    target_std = float(np.std(target_values))
    agent.set_normalization(
        feature_mean,
        feature_std,
        output_mean=target_mean,
        output_std=max(target_std, 1.0e-3),
    )
    observations = np.asarray(
        [
            agent._normalize_features(  # noqa: SLF001
                np.asarray(row["observation_transformed"], dtype=np.float32)
            )
            for row in train
        ],
        dtype=np.float32,
    )
    actions = np.asarray(
        [int(row["candidate_action"]) for row in train], dtype=np.int64
    )
    targets = (
        np.asarray([float(row["target_value"]) for row in train], dtype=np.float32)
        - agent.output_mean
    ) / agent.output_std
    counts = Counter(int(action) for action in actions)
    action_weights = np.asarray(
        [len(actions) / (len(counts) * counts[int(action)]) for action in actions],
        dtype=np.float32,
    )
    margin_weights = _row_margin_weights(
        train, cap=config.margin_weight_cap
    )
    row_weights = action_weights * margin_weights
    dense_observations, dense_targets, dense_masks = _dense_state_tensors(
        train, agent
    )
    validation_feature = np.asarray(
        [
            agent._normalize_features(  # noqa: SLF001
                np.asarray(row["observation_transformed"], dtype=np.float32)
            )
            for row in validation
        ],
        dtype=np.float32,
    )
    validation_actions = np.asarray(
        [int(row["candidate_action"]) for row in validation], dtype=np.int64
    )
    validation_targets_raw = np.asarray(
        [float(row["target_value"]) for row in validation], dtype=np.float32
    )
    rng = np.random.RandomState(int(training_seed) + 17000)
    history: list[dict[str, Any]] = []
    best_state = copy.deepcopy(agent.online.state_dict())
    best_validation_mae = math.inf
    best_epoch = -1
    epochs_without_improvement = 0
    started = time.perf_counter()
    for epoch in range(config.offline_epochs):
        permutation = rng.permutation(len(train))
        huber_losses: list[float] = []
        cql_losses: list[float] = []
        agent.online.train()
        for start in range(0, len(train), config.offline_batch_size):
            indices = permutation[start : start + config.offline_batch_size]
            if len(indices) < 2:
                continue
            obs_tensor = torch.from_numpy(observations[indices])
            action_tensor = torch.from_numpy(actions[indices])
            target_tensor = torch.from_numpy(targets[indices])
            weight_tensor = torch.from_numpy(row_weights[indices])
            all_values = agent.online(obs_tensor)
            prediction = all_values.gather(
                1, action_tensor.unsqueeze(1)
            ).squeeze(1)
            individual = torch.nn.functional.smooth_l1_loss(
                prediction, target_tensor, reduction="none"
            )
            huber = torch.sum(individual * weight_tensor) / torch.sum(
                weight_tensor
            )
            cql = huber.sum() * 0.0
            if float(cql_alpha) > 0.0:
                masks = torch.from_numpy(
                    np.stack(
                        [
                            valid_action_mask(train[int(index)]["observation"])
                            for index in indices
                        ]
                    )
                )
                masked_values = all_values.masked_fill(~masks, -torch.inf)
                cql = (
                    torch.logsumexp(masked_values, dim=1) - prediction
                ).mean()
            loss = huber + float(cql_alpha) * cql
            agent.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                agent.online.parameters(), agent.gradient_clip
            )
            agent.optimizer.step()
            agent.update_count += 1
            huber_losses.append(float(huber.detach().cpu()))
            cql_losses.append(float(cql.detach().cpu()))

        ranking = _ranking_loss(
            agent.online,
            dense_observations,
            dense_targets,
            dense_masks,
            tolerance=config.exact_optimality_tolerance / agent.output_std,
        )
        if float(config.ranking_loss_weight) > 0.0 and float(cql_alpha) == 0.0:
            agent.optimizer.zero_grad(set_to_none=True)
            (float(config.ranking_loss_weight) * ranking).backward()
            torch.nn.utils.clip_grad_norm_(
                agent.online.parameters(), agent.gradient_clip
            )
            agent.optimizer.step()
            agent.update_count += 1
        agent.sync_target()
        agent.online.eval()
        with torch.no_grad():
            predicted = (
                agent.online(torch.from_numpy(validation_feature))
                .gather(
                    1,
                    torch.from_numpy(validation_actions).unsqueeze(1),
                )
                .squeeze(1)
                .cpu()
                .numpy()
            )
        predicted_raw = predicted * agent.output_std + agent.output_mean
        validation_mae = float(
            np.mean(np.abs(predicted_raw - validation_targets_raw))
        )
        improved = validation_mae < best_validation_mae - 1.0e-8
        if improved:
            best_validation_mae = validation_mae
            best_epoch = int(epoch)
            best_state = copy.deepcopy(agent.online.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        history.append(
            {
                "training_seed": int(training_seed),
                "kind": str(kind),
                "epoch": int(epoch),
                "huber_loss": float(np.mean(huber_losses)),
                "ranking_loss": float(ranking.detach().cpu()),
                "cql_loss": float(np.mean(cql_losses)),
                "validation_target_mae": validation_mae,
                "best_validation_target_mae": best_validation_mae,
                "best_epoch": best_epoch,
            }
        )
        if (
            epoch + 1 >= int(config.offline_min_epochs)
            and epochs_without_improvement
            >= int(config.offline_early_stopping_patience)
        ):
            break
    agent.online.load_state_dict(best_state)
    agent.sync_target()
    thresholds = margin_thresholds(
        train, exact_tolerance=config.exact_optimality_tolerance
    )
    validation_summary, _states, _strata = evaluate_action_quality(
        agent,
        validation,
        exact_tolerance=config.exact_optimality_tolerance,
        epsilon_tolerance=config.epsilon_optimality_tolerance,
        thresholds=thresholds,
    )
    metadata = {
        **agent.metadata(),
        "kind": str(kind),
        "training_seed": int(training_seed),
        "training_rows": len(train),
        "validation_rows": len(validation),
        "action_coverage": len(set(actions.tolist())),
        "elapsed_seconds": time.perf_counter() - started,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_validation_target_mae": best_validation_mae,
        "objective": (
            "logged_action_huber_plus_cql"
            if float(cql_alpha) > 0.0
            else "standardized_margin_weighted_huber_plus_ranking"
        ),
        "cql_alpha": float(cql_alpha),
        "ranking_loss_weight": float(config.ranking_loss_weight),
        "margin_thresholds": thresholds,
        **{f"validation_{key}": value for key, value in validation_summary.items()},
    }
    return agent, metadata, history
