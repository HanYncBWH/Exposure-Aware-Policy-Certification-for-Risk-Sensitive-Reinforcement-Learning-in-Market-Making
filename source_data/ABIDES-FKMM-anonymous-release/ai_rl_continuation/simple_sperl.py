"""A compact SPERL-inspired fitted mean/variance critic.

This module intentionally implements a *simplified* AI utility model for the
systems paper.  It is not the full backward-policy-iteration algorithm from
Lesmana and Pun.  It preserves the essential experimental object needed here:
a time-indexed critic estimates conditional return mean and variance on the
executable action support, and a gamma-specific local selector chooses the
action maximizing ``mean - gamma * variance / 2``.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from .config import AIRLConfig
from .networks import MeanVarianceNetwork, module_sha256, set_global_seed, transform_observation


class SimpleSPERLCritic:
    def __init__(self, network: MeanVarianceNetwork, *, seed: int, signature: str) -> None:
        self.network = network
        self.seed = int(seed)
        self.signature = str(signature)

    def mean_variance(self, observation: Any) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(transform_observation(observation)).unsqueeze(0)
        self.network.eval()
        with torch.no_grad():
            mean, variance = self.network(x)
        return (
            mean.squeeze(0).cpu().numpy().astype(float),
            variance.squeeze(0).cpu().numpy().astype(float),
        )

    def scores(self, observation: Any, gamma: float) -> np.ndarray:
        mean, variance = self.mean_variance(observation)
        return mean - 0.5 * float(gamma) * variance

    def act(self, observation: Any, gamma: float) -> int:
        return int(np.argmax(self.scores(observation, gamma)))

    def metadata(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "signature": self.signature,
            "network_sha256": module_sha256(self.network),
            "implementation_scope": "simplified_sperl_inspired_fitted_mean_variance_critic",
        }


@dataclass
class SimpleSPERLPolicy:
    critic: SimpleSPERLCritic
    gamma: float

    def act(self, observation: Any) -> int:
        return self.critic.act(observation, self.gamma)


def _dense_state_batches(rows: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (int(row["scenario_seed"]), int(row["decision_index"]))
        grouped.setdefault(key, []).append(dict(row))
    batches: list[list[dict[str, Any]]] = []
    for key in sorted(grouped):
        state_rows = sorted(grouped[key], key=lambda row: int(row["candidate_action"]))
        if [int(row["candidate_action"]) for row in state_rows] != list(range(9)):
            raise ValueError(f"SimpleSPERL requires complete nine-action support at {key}")
        batches.append(state_rows)
    return batches


def _loss_for_state_batch(
    network: MeanVarianceNetwork,
    state_rows: Sequence[dict[str, Any]],
) -> torch.Tensor:
    observation = torch.from_numpy(
        np.asarray(state_rows[0]["observation_transformed"], dtype=np.float32)
    ).unsqueeze(0)
    target = torch.tensor(
        [float(row["target_value"]) for row in state_rows], dtype=torch.float32
    ).unsqueeze(0)
    mean, variance = network(observation)
    # Gaussian negative log likelihood estimates a state-dependent return
    # distribution from the cross-scenario fitted dataset.  A small second-
    # moment stabilizer prevents the variance head from collapsing to zero.
    nll = 0.5 * (torch.log(variance) + (target - mean).pow(2) / variance)
    second_target = target.pow(2)
    predicted_second = variance + mean.pow(2)
    second_loss = torch.nn.functional.smooth_l1_loss(predicted_second, second_target)
    return nll.mean() + 0.05 * second_loss


def _validation_loss(network: MeanVarianceNetwork, batches: Sequence[Sequence[dict[str, Any]]]) -> float:
    network.eval()
    values: list[float] = []
    with torch.no_grad():
        for state_rows in batches:
            values.append(float(_loss_for_state_batch(network, state_rows).cpu()))
    return float(np.mean(values)) if values else math.inf


def train_simple_sperl(
    config: AIRLConfig,
    training_rows: Sequence[dict[str, Any]],
    validation_rows: Sequence[dict[str, Any]],
    *,
    training_seed: int,
) -> tuple[SimpleSPERLCritic, dict[str, Any], list[dict[str, Any]]]:
    """Fit a backward time-indexed mean/variance critic on H=10 branches."""

    train_batches = _dense_state_batches(training_rows)
    validation_batches = _dense_state_batches(validation_rows)
    if not train_batches or not validation_batches:
        raise ValueError("SimpleSPERL requires non-empty training and validation states")
    input_dim = len(training_rows[0]["observation_transformed"])
    set_global_seed(training_seed, deterministic=config.deterministic_torch)
    network = MeanVarianceNetwork(input_dim, config.action_count, config.simple_sperl_hidden)
    optimizer = torch.optim.Adam(network.parameters(), lr=config.online_ddqn_learning_rate)
    rng = np.random.RandomState(int(training_seed) + 9000)
    decision_indices = sorted(
        {int(rows[0]["decision_index"]) for rows in train_batches}, reverse=True
    )
    history: list[dict[str, Any]] = []
    best_state = copy.deepcopy(network.state_dict())
    best_validation = math.inf
    best_epoch = -1
    started = time.perf_counter()

    # The outer loop is a fitted backward-policy-iteration analogue: later
    # decision strata are updated before earlier strata in every epoch.
    by_time: dict[int, list[list[dict[str, Any]]]] = {
        decision_index: [
            rows for rows in train_batches if int(rows[0]["decision_index"]) == decision_index
        ]
        for decision_index in decision_indices
    }
    for epoch in range(config.simple_sperl_epochs):
        network.train()
        epoch_losses: list[float] = []
        for decision_index in decision_indices:
            rows_at_time = by_time[decision_index]
            order = rng.permutation(len(rows_at_time))
            for index in order:
                loss = _loss_for_state_batch(network, rows_at_time[int(index)])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), config.online_ddqn_gradient_clip)
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu()))
        validation_loss = _validation_loss(network, validation_batches)
        if validation_loss < best_validation:
            best_validation = validation_loss
            best_epoch = int(epoch)
            best_state = copy.deepcopy(network.state_dict())
        history.append(
            {
                "training_seed": int(training_seed),
                "epoch": int(epoch),
                "training_loss": float(np.mean(epoch_losses)),
                "validation_loss": float(validation_loss),
                "best_validation_loss": float(best_validation),
                "best_epoch": int(best_epoch),
            }
        )
    network.load_state_dict(best_state)
    signature = f"simple-sperl-seed-{training_seed}-epoch-{best_epoch}"
    critic = SimpleSPERLCritic(network, seed=training_seed, signature=signature)
    metadata = {
        **critic.metadata(),
        "kind": "simple_sperl",
        "training_seed": int(training_seed),
        "training_states": len(train_batches),
        "validation_states": len(validation_batches),
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_validation),
        "elapsed_seconds": time.perf_counter() - started,
        "risk_parameters": list(config.simple_sperl_gammas),
        "claim_boundary": (
            "SPERL-inspired fitted mean/variance continuation critic; "
            "not the complete theoretical backward-policy-iteration implementation"
        ),
    }
    return critic, metadata, history
