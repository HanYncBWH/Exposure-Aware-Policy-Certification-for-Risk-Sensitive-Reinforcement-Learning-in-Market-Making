"""Ordinary and counterfactual Double-DQN implementations."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn

from abides_fkmm.action_contract import is_action_valid, valid_action_mask
from model.config import make_environment
from .config import AIRLConfig, make_profile_config
from .networks import MLPQNetwork, module_sha256, set_global_seed, transform_observation


@dataclass(frozen=True)
class Transition:
    observation: np.ndarray
    action: int
    reward: float
    next_observation: np.ndarray
    done: bool
    scenario_seed: int
    decision_index: int


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = int(capacity)
        self._data: list[Transition] = []
        self._cursor = 0
        self._rng = np.random.RandomState(int(seed))

    def add(self, transition: Transition) -> None:
        if len(self._data) < self.capacity:
            self._data.append(transition)
        else:
            self._data[self._cursor] = transition
        self._cursor = (self._cursor + 1) % self.capacity

    def sample(self, batch_size: int) -> list[Transition]:
        if len(self._data) < int(batch_size):
            raise ValueError("not enough replay transitions")
        indices = self._rng.choice(len(self._data), size=int(batch_size), replace=False)
        return [self._data[int(index)] for index in indices]

    def __len__(self) -> int:
        return len(self._data)


class DDQNAgent:
    def __init__(
        self,
        input_dim: int,
        action_count: int,
        hidden: Sequence[int],
        *,
        seed: int,
        learning_rate: float,
        discount: float,
        gradient_clip: float,
        deterministic: bool = True,
    ) -> None:
        set_global_seed(seed, deterministic=deterministic)
        self.seed = int(seed)
        self.action_count = int(action_count)
        self.discount = float(discount)
        self.gradient_clip = float(gradient_clip)
        self.online = MLPQNetwork(input_dim, action_count, hidden)
        self.target = copy.deepcopy(self.online)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=float(learning_rate))
        self.loss_fn = nn.SmoothL1Loss()
        self._rng = np.random.RandomState(int(seed) + 137)
        self.update_count = 0
        self.feature_mean = np.zeros(int(input_dim), dtype=np.float32)
        self.feature_std = np.ones(int(input_dim), dtype=np.float32)
        self.output_mean = 0.0
        self.output_std = 1.0

    def set_normalization(
        self,
        feature_mean: Sequence[float],
        feature_std: Sequence[float],
        *,
        output_mean: float = 0.0,
        output_std: float = 1.0,
    ) -> None:
        mean = np.asarray(feature_mean, dtype=np.float32).reshape(-1)
        std = np.asarray(feature_std, dtype=np.float32).reshape(-1)
        if mean.shape != self.feature_mean.shape or std.shape != self.feature_std.shape:
            raise ValueError("normalization shape does not match DDQN input")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
            raise ValueError("normalization contains non-finite values")
        self.feature_mean = mean.copy()
        self.feature_std = np.maximum(std, 1.0e-6).astype(np.float32, copy=False)
        self.output_mean = float(output_mean)
        self.output_std = max(1.0e-6, float(output_std))

    def _normalize_features(self, transformed: np.ndarray) -> np.ndarray:
        values = np.asarray(transformed, dtype=np.float32)
        return ((values - self.feature_mean) / self.feature_std).astype(
            np.float32, copy=False
        )

    def q_values(self, observation: Any, *, target: bool = False) -> np.ndarray:
        array = self._normalize_features(transform_observation(observation))
        tensor = torch.from_numpy(array).unsqueeze(0)
        network = self.target if target else self.online
        network.eval()
        with torch.no_grad():
            values = network(tensor).squeeze(0).cpu().numpy()
        return (values.astype(float) * self.output_std) + self.output_mean

    def act(self, observation: Any, epsilon: float = 0.0) -> int:
        mask = valid_action_mask(observation, action_count=self.action_count)
        valid = np.flatnonzero(mask)
        if self._rng.rand() < float(epsilon):
            return int(valid[int(self._rng.randint(len(valid)))])
        values = self.q_values(observation)
        return int(np.argmax(np.where(mask, values, -np.inf)))

    def train_batch(self, batch: Sequence[Transition]) -> float:
        raw_observations = np.stack(
            [transition.observation for transition in batch]
        ).astype(np.float32)
        raw_next_observations = np.stack(
            [transition.next_observation for transition in batch]
        ).astype(np.float32)
        for transition in batch:
            if not is_action_valid(
                transition.observation,
                transition.action,
                action_count=self.action_count,
            ):
                raise ValueError("replay batch contains an invalid masked action")
        observations = torch.from_numpy(self._normalize_features(raw_observations))
        actions = torch.tensor([transition.action for transition in batch], dtype=torch.int64)
        rewards = torch.tensor([transition.reward for transition in batch], dtype=torch.float32)
        next_observations = torch.from_numpy(
            self._normalize_features(raw_next_observations)
        )
        dones = torch.tensor([transition.done for transition in batch], dtype=torch.float32)

        self.online.train()
        predicted = self.online(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_online = self.online(next_observations)
            next_masks = torch.from_numpy(
                np.stack(
                    [
                        valid_action_mask(
                            transition.next_observation,
                            action_count=self.action_count,
                        )
                        for transition in batch
                    ]
                )
            )
            next_online = next_online.masked_fill(~next_masks, -torch.inf)
            next_actions = next_online.argmax(dim=1, keepdim=True)
            next_values = self.target(next_observations).gather(1, next_actions).squeeze(1)
            raw_next_values = next_values * self.output_std + self.output_mean
            raw_targets = rewards + (1.0 - dones) * self.discount * raw_next_values
            targets = (raw_targets - self.output_mean) / self.output_std
        loss = self.loss_fn(predicted, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.gradient_clip)
        self.optimizer.step()
        self.update_count += 1
        return float(loss.detach().cpu())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def metadata(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "online_sha256": module_sha256(self.online),
            "target_sha256": module_sha256(self.target),
            "update_count": int(self.update_count),
            "feature_mean": self.feature_mean.astype(float).tolist(),
            "feature_std": self.feature_std.astype(float).tolist(),
            "output_mean": float(self.output_mean),
            "output_std": float(self.output_std),
        }


class DDQNPolicy:
    def __init__(self, agent: DDQNAgent, signature: str) -> None:
        self.agent = agent
        self.signature = str(signature)

    def act(self, observation: Any) -> int:
        return self.agent.act(observation, epsilon=0.0)


def _epsilon(config: AIRLConfig, step: int) -> float:
    fraction = min(1.0, max(0.0, step / max(1, config.online_ddqn_epsilon_decay_steps)))
    return float(
        config.online_ddqn_epsilon_start
        + fraction * (config.online_ddqn_epsilon_end - config.online_ddqn_epsilon_start)
    )


def train_online_ddqn(
    config: AIRLConfig,
    scenario_seeds: Sequence[int],
    *,
    training_seed: int,
    profile_name: str | None = None,
) -> tuple[DDQNAgent, dict[str, Any], list[dict[str, Any]]]:
    """Train a genuine sequential Double DQN on ABIDES-FKMM episodes."""

    profile = profile_name or config.training_market_profile
    environment_config = make_profile_config(
        profile, checkpoint_interval=config.checkpoint_interval, horizon=config.horizon
    )
    probe = make_environment(environment_config)
    initial_observation = probe.reset(seed=int(scenario_seeds[0]))
    input_dim = int(np.asarray(initial_observation).size)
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
    replay = ReplayBuffer(config.online_ddqn_replay_capacity, int(training_seed) + 1000)
    losses: list[float] = []
    episode_rows: list[dict[str, Any]] = []
    global_step = 0
    started = time.perf_counter()
    for episode_index, scenario_seed in enumerate(scenario_seeds):
        environment = make_environment(environment_config)
        observation = environment.reset(seed=int(scenario_seed))
        episode_reward = 0.0
        action_counts = np.zeros(config.action_count, dtype=int)
        for decision_index in range(config.horizon):
            epsilon = _epsilon(config, global_step)
            action = agent.act(observation, epsilon=epsilon)
            next_observation, reward, done, info = environment.step(action)
            if decision_index == config.horizon - 1 and not done:
                terminal_reward, terminal_info = environment.finalize_episode()
                reward = float(reward) + float(terminal_reward)
                info = terminal_info
                done = True
            transition = Transition(
                observation=transform_observation(observation),
                action=int(action),
                reward=float(reward) * config.reward_scale,
                next_observation=transform_observation(next_observation),
                done=bool(done),
                scenario_seed=int(scenario_seed),
                decision_index=int(decision_index),
            )
            replay.add(transition)
            action_counts[action] += 1
            episode_reward += float(reward)
            if len(replay) >= max(config.online_ddqn_warmup_steps, config.online_ddqn_batch_size):
                loss = agent.train_batch(replay.sample(config.online_ddqn_batch_size))
                losses.append(loss)
                if global_step % config.online_ddqn_target_update_steps == 0:
                    agent.sync_target()
            observation = next_observation
            global_step += 1
            if done:
                break
        episode_rows.append(
            {
                "training_seed": int(training_seed),
                "episode_index": int(episode_index),
                "scenario_seed": int(scenario_seed),
                "raw_episode_reward": float(episode_reward),
                "terminal_pnl": float(info.get("terminal_pnl") or episode_reward),
                "terminal_liquidation_cost": float(info.get("terminal_liquidation_cost", 0.0)),
                "epsilon_final": _epsilon(config, global_step),
                "action_coverage": int(np.count_nonzero(action_counts)),
                "replay_size": len(replay),
            }
        )
    agent.sync_target()
    metadata = {
        **agent.metadata(),
        "kind": "ordinary_online_ddqn",
        "profile": profile,
        "training_scenario_count": len(scenario_seeds),
        "elapsed_seconds": time.perf_counter() - started,
        "mean_loss": float(np.mean(losses)) if losses else math.nan,
        "last_loss": float(losses[-1]) if losses else math.nan,
        "replay_size": len(replay),
        "global_steps": global_step,
    }
    return agent, metadata, episode_rows


def _rows_to_transitions(rows: Iterable[dict[str, Any]], reward_scale: float) -> list[Transition]:
    transitions: list[Transition] = []
    for row in rows:
        transitions.append(
            Transition(
                observation=np.asarray(row["observation_transformed"], dtype=np.float32),
                action=int(row["candidate_action"]),
                reward=float(row["first_reward"]) * float(reward_scale),
                next_observation=np.asarray(row["next_observation_transformed"], dtype=np.float32),
                done=bool(row["done"]),
                scenario_seed=int(row["scenario_seed"]),
                decision_index=int(row["decision_index"]),
            )
        )
    return transitions


def train_offline_ddqn(
    config: AIRLConfig,
    rows: Sequence[dict[str, Any]],
    *,
    training_seed: int,
    kind: str,
) -> tuple[DDQNAgent, dict[str, Any], list[dict[str, Any]]]:
    """Fitted Double-DQN over either logged-only or dense branch transitions."""

    if not rows:
        raise ValueError("offline DDQN requires non-empty rows")
    transitions = _rows_to_transitions(rows, config.reward_scale)
    input_dim = int(transitions[0].observation.size)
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
    rng = np.random.RandomState(int(training_seed) + 4000)
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for epoch in range(config.offline_epochs):
        permutation = rng.permutation(len(transitions))
        epoch_losses: list[float] = []
        for start in range(0, len(permutation), config.offline_batch_size):
            batch_indices = permutation[start : start + config.offline_batch_size]
            if len(batch_indices) < 2:
                continue
            batch = [transitions[int(index)] for index in batch_indices]
            epoch_losses.append(agent.train_batch(batch))
        if (epoch + 1) % 5 == 0:
            agent.sync_target()
        history.append(
            {
                "training_seed": int(training_seed),
                "kind": str(kind),
                "epoch": int(epoch),
                "mean_loss": float(np.mean(epoch_losses)) if epoch_losses else math.nan,
                "q_mean": float(
                    np.mean(
                        [
                            np.mean(agent.q_values(row["observation"]))
                            for row in rows[: min(32, len(rows))]
                        ]
                    )
                ),
            }
        )
    agent.sync_target()
    action_coverage = len({transition.action for transition in transitions})
    metadata = {
        **agent.metadata(),
        "kind": str(kind),
        "training_seed": int(training_seed),
        "training_rows": len(transitions),
        "action_coverage": int(action_coverage),
        "elapsed_seconds": time.perf_counter() - started,
        "final_loss": history[-1]["mean_loss"],
    }
    return agent, metadata, history


def train_dense_target_q(
    config: AIRLConfig,
    rows: Sequence[dict[str, Any]],
    *,
    training_seed: int,
    kind: str,
) -> tuple[DDQNAgent, dict[str, Any], list[dict[str, Any]]]:
    """Fit Q(s,a) directly to verified multi-step counterfactual targets.

    This is the branch-augmented learner used in the systems experiment.  Unlike
    :func:`train_offline_ddqn`, which reconstructs a one-step DDQN target during
    optimization, this routine consumes the already verified target tensor
    produced by full replay/checkpoint-tail rollouts.  It therefore implements
    the dense objective stated in the paper, ``mean_a (Q(s,a)-y(s,a))^2``.
    """

    if not rows:
        raise ValueError("dense target training requires non-empty rows")
    input_dim = len(rows[0]["observation_transformed"])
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
    rng = np.random.RandomState(int(training_seed) + 7000)
    observations = np.asarray(
        [row["observation_transformed"] for row in rows], dtype=np.float32
    )
    actions = np.asarray([int(row["candidate_action"]) for row in rows], dtype=np.int64)
    targets = np.asarray([float(row["target_value"]) for row in rows], dtype=np.float32)
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for epoch in range(config.offline_epochs):
        permutation = rng.permutation(len(rows))
        losses: list[float] = []
        agent.online.train()
        for start in range(0, len(rows), config.offline_batch_size):
            indices = permutation[start : start + config.offline_batch_size]
            if len(indices) < 2:
                continue
            obs_tensor = torch.from_numpy(observations[indices])
            action_tensor = torch.from_numpy(actions[indices])
            target_tensor = torch.from_numpy(targets[indices])
            prediction = agent.online(obs_tensor).gather(1, action_tensor.unsqueeze(1)).squeeze(1)
            loss = torch.nn.functional.smooth_l1_loss(prediction, target_tensor)
            agent.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.online.parameters(), agent.gradient_clip)
            agent.optimizer.step()
            agent.update_count += 1
            losses.append(float(loss.detach().cpu()))
        agent.sync_target()
        with torch.no_grad():
            sample = torch.from_numpy(observations[: min(256, len(rows))])
            sample_actions = torch.from_numpy(actions[: min(256, len(rows))])
            predicted = agent.online(sample).gather(1, sample_actions.unsqueeze(1)).squeeze(1)
            sample_targets = torch.from_numpy(targets[: min(256, len(rows))])
            mae = float(torch.mean(torch.abs(predicted - sample_targets)).cpu())
        history.append(
            {
                "training_seed": int(training_seed),
                "kind": str(kind),
                "epoch": int(epoch),
                "mean_loss": float(np.mean(losses)) if losses else math.nan,
                "sample_target_mae": mae,
            }
        )
    metadata = {
        **agent.metadata(),
        "kind": str(kind),
        "training_seed": int(training_seed),
        "training_rows": len(rows),
        "action_coverage": len(set(actions.tolist())),
        "rollout_horizons": sorted({int(row["rollout_horizon"]) for row in rows}),
        "elapsed_seconds": time.perf_counter() - started,
        "final_loss": history[-1]["mean_loss"],
        "final_sample_target_mae": history[-1]["sample_target_mae"],
        "objective": "verified_dense_counterfactual_target_regression",
    }
    return agent, metadata, history


def save_ddqn_agent(path: str | Any, agent: DDQNAgent, metadata: dict[str, Any] | None = None) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "online_state_dict": agent.online.state_dict(),
            "target_state_dict": agent.target.state_dict(),
            "seed": agent.seed,
            "action_count": agent.action_count,
            "discount": agent.discount,
            "gradient_clip": agent.gradient_clip,
            "metadata": metadata or agent.metadata(),
        },
        target,
    )


def load_ddqn_agent(
    path: str | Path,
    *,
    learning_rate: float = 1.0e-3,
    deterministic: bool = True,
) -> tuple[DDQNAgent, dict[str, Any]]:
    """Restore an inference-compatible DDQN agent from a frozen payload.

    Historical experiment payloads did not store the hidden-width tuple
    explicitly.  It is reconstructed from the linear weight tensors so the
    loader remains compatible with every network already in the evidence
    package.  Optimizer state is intentionally not restored: frozen policy
    evaluation must not resume training implicitly.
    """

    source = Path(path)
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except TypeError:  # pragma: no cover - compatibility with older torch
        payload = torch.load(source, map_location="cpu")
    online_state = payload["online_state_dict"]
    target_state = payload["target_state_dict"]
    linear_weights = [
        value
        for key, value in sorted(
            online_state.items(),
            key=lambda item: int(item[0].split(".")[1]),
        )
        if key.endswith(".weight")
    ]
    if not linear_weights:
        raise ValueError(f"DDQN payload has no linear weights: {source}")
    input_dim = int(linear_weights[0].shape[1])
    hidden = tuple(int(weight.shape[0]) for weight in linear_weights[:-1])
    action_count = int(linear_weights[-1].shape[0])
    if action_count != int(payload["action_count"]):
        raise ValueError("DDQN payload action count disagrees with state dict")
    agent = DDQNAgent(
        input_dim,
        action_count,
        hidden,
        seed=int(payload["seed"]),
        learning_rate=float(learning_rate),
        discount=float(payload["discount"]),
        gradient_clip=float(payload["gradient_clip"]),
        deterministic=bool(deterministic),
    )
    agent.online.load_state_dict(online_state)
    agent.target.load_state_dict(target_state)
    metadata = dict(payload.get("metadata") or {})
    agent.set_normalization(
        metadata.get("feature_mean", np.zeros(input_dim, dtype=float)),
        metadata.get("feature_std", np.ones(input_dim, dtype=float)),
        output_mean=float(metadata.get("output_mean", 0.0)),
        output_std=float(metadata.get("output_std", 1.0)),
    )
    agent.update_count = int(metadata.get("update_count", 0))
    if metadata.get("online_sha256") not in (None, module_sha256(agent.online)):
        raise ValueError(f"DDQN online hash mismatch after load: {source}")
    if metadata.get("target_sha256") not in (None, module_sha256(agent.target)):
        raise ValueError(f"DDQN target hash mismatch after load: {source}")
    return agent, metadata


def evaluate_q_target_fit(agent: DDQNAgent, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"row_count": 0, "target_mae": math.nan, "target_rmse": math.nan, "selected_action_agreement_rate": math.nan}
    predictions: list[float] = []
    targets: list[float] = []
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        values = agent.q_values(row["observation"])
        predictions.append(float(values[int(row["candidate_action"])]))
        targets.append(float(row["target_value"]))
        key = (row.get("split"), row.get("market_profile"), int(row["scenario_seed"]), int(row["decision_index"]), int(row["rollout_horizon"]))
        grouped.setdefault(key, []).append(row)
    errors = np.asarray(predictions) - np.asarray(targets)
    agreements = 0
    margins: list[float] = []
    for state_rows in grouped.values():
        ordered = sorted(state_rows, key=lambda row: int(row["candidate_action"]))
        predicted_values = agent.q_values(ordered[0]["observation"])
        target_values = np.asarray([float(row["target_value"]) for row in ordered])
        agreements += int(np.argmax(predicted_values) == np.argmax(target_values))
        top = np.sort(predicted_values)[::-1]
        margins.append(float(top[0] - top[1]) if len(top) > 1 else math.inf)
    return {
        "row_count": len(rows),
        "state_count": len(grouped),
        "target_mae": float(np.mean(np.abs(errors))),
        "target_rmse": float(np.sqrt(np.mean(errors**2))),
        "selected_action_agreement_count": agreements,
        "selected_action_agreement_rate": float(agreements / max(1, len(grouped))),
        "mean_predicted_top_two_margin": float(np.mean(margins)),
    }
