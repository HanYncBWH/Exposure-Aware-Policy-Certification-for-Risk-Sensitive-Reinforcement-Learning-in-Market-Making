"""SPERL-inspired conditional return-moment critic with identifiable variance.

The conditional distribution is explicitly defined by a future-RNG fork
kernel: a branch state is held fixed, then all future simulator RandomState
streams are deterministically reseeded for multiple continuation replicas.
The variance target is the sample variance of those returns, not a residual
variance inferred from one target per state/action.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from abides_fkmm import canonical_hash, contract_sha256, is_action_valid
from abides_fkmm.action_contract import valid_action_mask
from model.continuation_service import (
    ContinuationQueryService,
    compare_transition_results,
)

from .branching import (
    BranchState,
    compare_candidate_rollouts,
    evaluate_candidate_rollout,
)
from .config import AIRLConfig, make_profile_config
from .networks import (
    MeanVarianceNetwork,
    module_sha256,
    set_global_seed,
    transform_observation,
)


def _stable_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}|{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


def reseed_future_randomness(environment: Any, fork_seed: int) -> list[str]:
    """Reseed mutable future RNG streams while preserving the branch state."""

    candidates: list[tuple[str, Any]] = []

    def add(label: str, value: Any) -> None:
        if isinstance(value, np.random.RandomState):
            candidates.append((label, value))

    add("environment.np_random", getattr(environment, "np_random", None))
    kernel = getattr(environment, "kernel", None)
    add("kernel.random_state", getattr(kernel, "random_state", None))
    latency = getattr(kernel, "latency_model", None)
    add("kernel.latency_model.random_state", getattr(latency, "random_state", None))
    agents = list(getattr(kernel, "agents", ()) or ())
    for index, agent in enumerate(agents):
        agent_id = int(getattr(agent, "id", index))
        add(f"agent.{agent_id}.random_state", getattr(agent, "random_state", None))
        for generator_name in (
            "wakeup_interval_generator",
            "order_size_generator",
        ):
            generator = getattr(agent, generator_name, None)
            add(
                f"agent.{agent_id}.{generator_name}.random_generator",
                getattr(generator, "random_generator", None),
            )
    oracle = getattr(kernel, "oracle", None)
    oracle_states = getattr(oracle, "r", None)
    if isinstance(oracle_states, Mapping):
        for symbol, state in sorted(oracle_states.items(), key=lambda item: str(item[0])):
            if isinstance(state, Mapping):
                add(
                    f"oracle.{symbol}.random_state",
                    state.get("random_state"),
                )
    unique: dict[int, tuple[str, Any]] = {}
    for label, random_state in sorted(candidates, key=lambda item: item[0]):
        unique.setdefault(id(random_state), (label, random_state))
    labels: list[str] = []
    for label, random_state in unique.values():
        random_state.seed(_stable_seed(int(fork_seed), label))
        labels.append(label)
    if not labels:
        raise RuntimeError("future-RNG fork found no mutable RandomState streams")
    return labels


def _moment_dataset_hash(rows: Sequence[Mapping[str, Any]]) -> str:
    normalized = [
        {
            key: row[key]
            for key in (
                "split",
                "market_profile",
                "scenario_seed",
                "decision_index",
                "candidate_action",
                "replication_count",
                "return_samples",
                "empirical_return_mean",
                "empirical_return_variance",
                "fork_seeds",
                "fork_protocol_hash",
            )
        }
        for row in sorted(
            rows,
            key=lambda value: (
                str(value["split"]),
                int(value["scenario_seed"]),
                int(value["decision_index"]),
                int(value["candidate_action"]),
            ),
        )
    ]
    return hashlib.sha256(
        json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
    ).hexdigest()


def generate_conditional_moment_dataset(
    config: AIRLConfig,
    branch_states: Sequence[BranchState],
    behavior_episode_rows: Sequence[Mapping[str, Any]],
    *,
    rollout_policy: Any,
    bootstrap_agent: Any,
    output_directory: Path,
    max_workers: int = 1,
) -> dict[str, Any]:
    """Generate full/tail paired return samples for a frozen fork protocol."""

    output_directory.mkdir(parents=True, exist_ok=True)
    scenario_keys = sorted(
        {
            (state.split, state.market_profile, int(state.scenario_seed))
            for state in branch_states
        }
    )
    workers = min(max(1, int(max_workers)), max(1, len(scenario_keys)))
    if workers > 1:
        tasks = []
        for split, profile, scenario_seed in scenario_keys:
            selected_states = tuple(
                state
                for state in branch_states
                if state.split == split
                and state.market_profile == profile
                and int(state.scenario_seed) == scenario_seed
            )
            selected_episodes = tuple(
                dict(row)
                for row in behavior_episode_rows
                if str(row["split"]) == split
                and str(row["market_profile"]) == profile
                and int(row["scenario_seed"]) == scenario_seed
            )
            tasks.append(
                (
                    config,
                    selected_states,
                    selected_episodes,
                    rollout_policy,
                    bootstrap_agent,
                    output_directory
                    / f"worker_{split}_{profile}_{scenario_seed}",
                )
            )
        with ProcessPoolExecutor(max_workers=workers) as executor:
            parts = list(executor.map(_conditional_moment_worker, tasks))
        full_rows = [
            row for part in parts for row in part["full_rows"]
        ]
        tail_rows = [
            row for part in parts for row in part["tail_rows"]
        ]
        equivalence_rows = [
            row for part in parts for row in part["equivalence_rows"]
        ]
        first = parts[0]["summary"]
        full_hash = _moment_dataset_hash(full_rows)
        tail_hash = _moment_dataset_hash(tail_rows)
        if full_hash != tail_hash:
            raise RuntimeError("parallel full/tail conditional moments differ")
        return {
            "full_rows": full_rows,
            "tail_rows": tail_rows,
            "equivalence_rows": equivalence_rows,
            "summary": {
                **first,
                "row_count": len(full_rows),
                "return_sample_count": sum(
                    int(row["replication_count"]) for row in full_rows
                ),
                "full_dataset_sha256": full_hash,
                "tail_dataset_sha256": tail_hash,
                "dataset_hash_equal": True,
                "maximum_transition_epsilon": max(
                    float(part["summary"]["maximum_transition_epsilon"])
                    for part in parts
                ),
                "maximum_rollout_epsilon": max(
                    float(part["summary"]["maximum_rollout_epsilon"])
                    for part in parts
                ),
                "maximum_target_epsilon": max(
                    float(part["summary"]["maximum_target_epsilon"])
                    for part in parts
                ),
                "rng_stream_labels": sorted(
                    {
                        label
                        for part in parts
                        for label in part["summary"]["rng_stream_labels"]
                    }
                ),
                "parallel_worker_count": workers,
                "scenario_partition_count": len(parts),
            },
        }
    episode_actions = {
        (
            str(row["split"]),
            str(row["market_profile"]),
            int(row["scenario_seed"]),
        ): tuple(int(action) for action in row["action_sequence"])
        for row in behavior_episode_rows
    }
    grouped: dict[tuple[str, str, int], list[BranchState]] = defaultdict(list)
    for branch in branch_states:
        grouped[(branch.split, branch.market_profile, branch.scenario_seed)].append(
            branch
        )
    full_rows: list[dict[str, Any]] = []
    tail_rows: list[dict[str, Any]] = []
    equivalence_rows: list[dict[str, Any]] = []
    maximum_transition_epsilon = 0.0
    maximum_rollout_epsilon = 0.0
    maximum_target_epsilon = 0.0
    fork_protocol = {
        "schema": "abides_fkmm_future_rng_fork_v1",
        "conditioning_surface": (
            "fixed full simulator branch state; only mutable future RandomState "
            "streams are deterministically reseeded"
        ),
        "replications": int(config.sperl_continuation_replications),
        "rollout_horizon": int(config.sperl_rollout_horizon),
        "seed_derivation": "sha256(branch identity, replica index, RNG label)",
        "action_contract_sha256": contract_sha256(),
    }
    fork_protocol_hash = canonical_hash(fork_protocol)
    rng_label_union: set[str] = set()
    for scenario_key in sorted(grouped):
        split, profile, scenario_seed = scenario_key
        service_path = (
            output_directory
            / f"moment_service_{split}_{profile}_{scenario_seed}.sqlite"
        )
        service = ContinuationQueryService(
            make_profile_config(
                profile,
                checkpoint_interval=config.checkpoint_interval,
                horizon=config.horizon,
            ),
            service_path,
            reuse_checkpoint_ladders=True,
            measure_checkpoint_memory=False,
        )
        service.build_checkpoint_ladder(
            scenario_seed,
            episode_actions[scenario_key],
            config.checkpoint_interval,
        )
        try:
            for branch in sorted(
                grouped[scenario_key], key=lambda value: value.decision_index
            ):
                full_prefix = service.replay_prefix(
                    scenario_seed, branch.prefix
                )
                (
                    tail_prefix,
                    _replayed,
                    _stage,
                    _fallback,
                    _gate,
                ) = service.restore_prefix_environment(
                    scenario_seed, branch.prefix
                )
                for action in config.branch_candidate_actions:
                    if not is_action_valid(branch.observation, int(action)):
                        continue
                    full_samples: list[float] = []
                    tail_samples: list[float] = []
                    fork_seeds: list[int] = []
                    for replica in range(config.sperl_continuation_replications):
                        fork_seed = _stable_seed(
                            2026072700 + int(replica),
                            (
                                f"{split}|{profile}|{scenario_seed}|"
                                f"{branch.decision_index}|{action}"
                            ),
                        )
                        fork_seeds.append(fork_seed)
                        full_fork = copy.deepcopy(full_prefix)
                        tail_fork = copy.deepcopy(tail_prefix)
                        full_labels = reseed_future_randomness(
                            full_fork, fork_seed
                        )
                        tail_labels = reseed_future_randomness(
                            tail_fork, fork_seed
                        )
                        if full_labels != tail_labels:
                            raise RuntimeError(
                                "full/tail future-RNG fork surfaces differ"
                            )
                        rng_label_union.update(full_labels)
                        full_result = evaluate_candidate_rollout(
                            full_fork,
                            branch,
                            int(action),
                            config.sperl_rollout_horizon,
                            rollout_policy,
                            bootstrap_agent,
                            config,
                            clone_prefix=False,
                        )
                        tail_result = evaluate_candidate_rollout(
                            tail_fork,
                            branch,
                            int(action),
                            config.sperl_rollout_horizon,
                            rollout_policy,
                            bootstrap_agent,
                            config,
                            clone_prefix=False,
                        )
                        comparison = compare_candidate_rollouts(
                            tail_result, full_result
                        )
                        maximum_transition_epsilon = max(
                            maximum_transition_epsilon,
                            float(comparison["epsilon_transition"]),
                        )
                        maximum_rollout_epsilon = max(
                            maximum_rollout_epsilon,
                            float(comparison["epsilon_rollout"]),
                        )
                        maximum_target_epsilon = max(
                            maximum_target_epsilon,
                            float(comparison["epsilon_target"]),
                        )
                        if not bool(comparison["rollout_equivalence_pass"]):
                            raise RuntimeError(
                                "future-RNG fork broke full/tail equivalence"
                            )
                        full_samples.append(float(full_result.target_value))
                        tail_samples.append(float(tail_result.target_value))
                    base = {
                        "split": split,
                        "market_profile": profile,
                        "scenario_seed": int(scenario_seed),
                        "decision_index": int(branch.decision_index),
                        "prefix_hash": canonical_hash(list(branch.prefix)),
                        "candidate_action": int(action),
                        "action_valid": True,
                        "rollout_horizon": int(config.sperl_rollout_horizon),
                        "observation": list(branch.observation),
                        "observation_transformed": transform_observation(
                            branch.observation
                        )
                        .astype(float)
                        .tolist(),
                        "replication_count": len(full_samples),
                        "fork_seeds": fork_seeds,
                        "fork_protocol_hash": fork_protocol_hash,
                    }

                    def moment_row(samples: Sequence[float]) -> dict[str, Any]:
                        values = np.asarray(samples, dtype=float)
                        return {
                            **base,
                            "return_samples": values.astype(float).tolist(),
                            "empirical_return_mean": float(np.mean(values)),
                            "empirical_return_variance": float(
                                np.var(values, ddof=1)
                            ),
                            "empirical_return_std": float(
                                np.std(values, ddof=1)
                            ),
                            "mean_standard_error": float(
                                np.std(values, ddof=1)
                                / math.sqrt(len(values))
                            ),
                        }

                    full_rows.append(moment_row(full_samples))
                    tail_rows.append(moment_row(tail_samples))
                    equivalence_rows.append(
                        {
                            "split": split,
                            "market_profile": profile,
                            "scenario_seed": int(scenario_seed),
                            "decision_index": int(branch.decision_index),
                            "candidate_action": int(action),
                            "replication_count": len(full_samples),
                            "sample_vector_equal": full_samples == tail_samples,
                            "maximum_sample_epsilon": float(
                                np.max(
                                    np.abs(
                                        np.asarray(full_samples)
                                        - np.asarray(tail_samples)
                                    )
                                )
                            ),
                        }
                    )
        finally:
            service.close()
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(str(service_path) + suffix)
                if candidate.exists():
                    candidate.unlink()
    full_hash = _moment_dataset_hash(full_rows)
    tail_hash = _moment_dataset_hash(tail_rows)
    if full_hash != tail_hash:
        raise RuntimeError("full/tail conditional moment datasets differ")
    return {
        "full_rows": full_rows,
        "tail_rows": tail_rows,
        "equivalence_rows": equivalence_rows,
        "summary": {
            "schema": "abides_fkmm_conditional_moment_dataset_v1",
            "row_count": len(full_rows),
            "return_sample_count": sum(
                int(row["replication_count"]) for row in full_rows
            ),
            "replications_per_state_action": int(
                config.sperl_continuation_replications
            ),
            "full_dataset_sha256": full_hash,
            "tail_dataset_sha256": tail_hash,
            "dataset_hash_equal": full_hash == tail_hash,
            "maximum_transition_epsilon": maximum_transition_epsilon,
            "maximum_rollout_epsilon": maximum_rollout_epsilon,
            "maximum_target_epsilon": maximum_target_epsilon,
            "fork_protocol": fork_protocol,
            "fork_protocol_hash": fork_protocol_hash,
            "rng_stream_labels": sorted(rng_label_union),
            "variance_target_definition": (
                "unbiased sample variance (ddof=1) of future-RNG-fork "
                "continuation return samples conditional on the frozen branch "
                "state and candidate action"
            ),
        },
    }


def _conditional_moment_worker(
    payload: tuple[
        AIRLConfig,
        Sequence[BranchState],
        Sequence[Mapping[str, Any]],
        Any,
        Any,
        Path,
    ],
) -> dict[str, Any]:
    config, states, episodes, rollout_policy, bootstrap_agent, directory = payload
    return generate_conditional_moment_dataset(
        config,
        states,
        episodes,
        rollout_policy=rollout_policy,
        bootstrap_agent=bootstrap_agent,
        output_directory=directory,
        max_workers=1,
    )


@dataclass
class ConditionalSPERLCritic:
    network: MeanVarianceNetwork
    feature_mean: np.ndarray
    feature_std: np.ndarray
    return_mean: float
    return_std: float
    seed: int
    signature: str

    def mean_variance(self, observation: Any) -> tuple[np.ndarray, np.ndarray]:
        transformed = transform_observation(observation)
        normalized = (
            transformed - self.feature_mean
        ) / self.feature_std
        self.network.eval()
        with torch.no_grad():
            mean, variance = self.network(
                torch.from_numpy(normalized.astype(np.float32)).unsqueeze(0)
            )
        mean_raw = (
            mean.squeeze(0).cpu().numpy().astype(float) * self.return_std
            + self.return_mean
        )
        variance_raw = (
            variance.squeeze(0).cpu().numpy().astype(float)
            * (self.return_std**2)
        )
        return mean_raw, variance_raw

    def scores(self, observation: Any, gamma: float) -> np.ndarray:
        mean, variance = self.mean_variance(observation)
        return mean - 0.5 * float(gamma) * variance

    def act(self, observation: Any, gamma: float) -> int:
        scores = self.scores(observation, gamma)
        mask = valid_action_mask(observation)
        return int(np.argmax(np.where(mask, scores, -np.inf)))

    def metadata(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "signature": str(self.signature),
            "network_sha256": module_sha256(self.network),
            "feature_mean": self.feature_mean.astype(float).tolist(),
            "feature_std": self.feature_std.astype(float).tolist(),
            "return_mean": float(self.return_mean),
            "return_std": float(self.return_std),
            "implementation_scope": (
                "sperl_inspired_conditional_first_second_moment_critic"
            ),
            "policy_improvement_mapping": (
                "argmax_a mean_return(o,a)-gamma*variance_return(o,a)/2 "
                "over the state-dependent valid action set"
            ),
        }


@dataclass
class ConditionalSPERLPolicy:
    critic: ConditionalSPERLCritic
    gamma: float

    def act(self, observation: Any) -> int:
        return self.critic.act(observation, self.gamma)


def critic_sha256(critic: ConditionalSPERLCritic) -> str:
    return canonical_hash(critic.metadata())


def _rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return math.nan
    rank_x = np.argsort(np.argsort(x)).astype(float)
    rank_y = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rank_x, rank_y)[0, 1])


def evaluate_conditional_moments(
    critic: ConditionalSPERLCritic,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    empirical_means: list[float] = []
    empirical_variances: list[float] = []
    predicted_means: list[float] = []
    predicted_variances: list[float] = []
    covered = 0
    sample_count = 0
    standardized_squared: list[float] = []
    for row in rows:
        action = int(row["candidate_action"])
        mean, variance = critic.mean_variance(row["observation"])
        predicted_mean = float(mean[action])
        predicted_variance = max(1.0e-9, float(variance[action]))
        empirical_mean = float(row["empirical_return_mean"])
        empirical_variance = float(row["empirical_return_variance"])
        empirical_means.append(empirical_mean)
        empirical_variances.append(empirical_variance)
        predicted_means.append(predicted_mean)
        predicted_variances.append(predicted_variance)
        radius = 1.96 * math.sqrt(predicted_variance)
        for sample in row["return_samples"]:
            residual = float(sample) - predicted_mean
            covered += int(abs(residual) <= radius)
            sample_count += 1
            standardized_squared.append((residual**2) / predicted_variance)
    empirical_mean_array = np.asarray(empirical_means)
    empirical_variance_array = np.asarray(empirical_variances)
    predicted_mean_array = np.asarray(predicted_means)
    predicted_variance_array = np.asarray(predicted_variances)
    constant_variance = float(np.mean(empirical_variance_array))
    learned_mae = float(
        np.mean(np.abs(predicted_variance_array - empirical_variance_array))
    )
    constant_mae = float(
        np.mean(np.abs(constant_variance - empirical_variance_array))
    )
    pearson = (
        float(np.corrcoef(predicted_variance_array, empirical_variance_array)[0, 1])
        if float(np.std(predicted_variance_array)) > 0.0
        and float(np.std(empirical_variance_array)) > 0.0
        else math.nan
    )
    return {
        "row_count": len(rows),
        "return_sample_count": sample_count,
        "conditional_mean_mae": float(
            np.mean(np.abs(predicted_mean_array - empirical_mean_array))
        ),
        "conditional_mean_rmse": float(
            np.sqrt(np.mean((predicted_mean_array - empirical_mean_array) ** 2))
        ),
        "conditional_variance_mae": learned_mae,
        "conditional_variance_rmse": float(
            np.sqrt(
                np.mean(
                    (predicted_variance_array - empirical_variance_array) ** 2
                )
            )
        ),
        "constant_variance_baseline_mae": constant_mae,
        "variance_mae_improvement_over_constant": constant_mae - learned_mae,
        "variance_pearson_correlation": pearson,
        "variance_spearman_correlation": _rank_correlation(
            predicted_variance_array, empirical_variance_array
        ),
        "normal_95_interval_empirical_coverage": float(
            covered / max(1, sample_count)
        ),
        "mean_standardized_squared_residual": float(
            np.mean(standardized_squared)
        ),
        "variance_target_nonconstant": bool(
            float(np.std(empirical_variance_array)) > 0.0
        ),
        "conditional_variance_evidence_pass": bool(
            np.isfinite(pearson)
            and pearson > 0.0
            and learned_mae < constant_mae
        ),
    }


def train_conditional_sperl(
    config: AIRLConfig,
    training_rows: Sequence[Mapping[str, Any]],
    validation_rows: Sequence[Mapping[str, Any]],
    *,
    training_seed: int,
    kind: str,
) -> tuple[
    ConditionalSPERLCritic,
    dict[str, Any],
    list[dict[str, Any]],
]:
    if not training_rows or not validation_rows:
        raise ValueError("conditional SPERL requires train and validation rows")
    set_global_seed(training_seed, deterministic=config.deterministic_torch)
    feature_values = np.asarray(
        [row["observation_transformed"] for row in training_rows],
        dtype=np.float32,
    )
    feature_mean = np.mean(feature_values, axis=0)
    feature_std = np.maximum(np.std(feature_values, axis=0), 1.0e-6)
    all_samples = np.asarray(
        [
            float(sample)
            for row in training_rows
            for sample in row["return_samples"]
        ],
        dtype=np.float32,
    )
    return_mean = float(np.mean(all_samples))
    return_std = max(1.0e-3, float(np.std(all_samples)))
    network = MeanVarianceNetwork(
        feature_values.shape[1],
        config.action_count,
        config.simple_sperl_hidden,
    )
    optimizer = torch.optim.Adam(
        network.parameters(), lr=config.online_ddqn_learning_rate
    )

    def arrays(
        rows: Sequence[Mapping[str, Any]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        observations = torch.from_numpy(
            np.asarray(
                [
                    (
                        np.asarray(row["observation_transformed"], dtype=np.float32)
                        - feature_mean
                    )
                    / feature_std
                    for row in rows
                ],
                dtype=np.float32,
            )
        )
        actions = torch.tensor(
            [int(row["candidate_action"]) for row in rows], dtype=torch.int64
        )
        means = torch.tensor(
            [
                (float(row["empirical_return_mean"]) - return_mean) / return_std
                for row in rows
            ],
            dtype=torch.float32,
        )
        variances = torch.tensor(
            [
                max(
                    1.0e-8,
                    float(row["empirical_return_variance"])
                    / (return_std**2),
                )
                for row in rows
            ],
            dtype=torch.float32,
        )
        return observations, actions, means, variances

    train_observations, train_actions, train_means, train_variances = arrays(
        training_rows
    )
    val_observations, val_actions, val_means, val_variances = arrays(
        validation_rows
    )
    rng = np.random.RandomState(int(training_seed) + 23000)
    best_state = copy.deepcopy(network.state_dict())
    best_validation = math.inf
    best_epoch = -1
    without_improvement = 0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for epoch in range(config.simple_sperl_epochs):
        permutation = rng.permutation(len(training_rows))
        epoch_mean_losses: list[float] = []
        epoch_variance_losses: list[float] = []
        network.train()
        for start in range(0, len(permutation), config.simple_sperl_batch_size):
            indices_np = permutation[
                start : start + config.simple_sperl_batch_size
            ]
            if len(indices_np) < 2:
                continue
            indices = torch.from_numpy(indices_np.astype(np.int64))
            mean_all, variance_all = network(train_observations[indices])
            actions = train_actions[indices]
            mean = mean_all.gather(1, actions.unsqueeze(1)).squeeze(1)
            variance = variance_all.gather(
                1, actions.unsqueeze(1)
            ).squeeze(1)
            mean_loss = torch.nn.functional.smooth_l1_loss(
                mean, train_means[indices]
            )
            variance_loss = torch.nn.functional.smooth_l1_loss(
                torch.log(variance),
                torch.log(train_variances[indices]),
            )
            loss = (
                mean_loss
                + float(config.sperl_variance_loss_weight) * variance_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                network.parameters(), config.online_ddqn_gradient_clip
            )
            optimizer.step()
            epoch_mean_losses.append(float(mean_loss.detach().cpu()))
            epoch_variance_losses.append(
                float(variance_loss.detach().cpu())
            )
        network.eval()
        with torch.no_grad():
            val_mean_all, val_variance_all = network(val_observations)
            val_mean = val_mean_all.gather(
                1, val_actions.unsqueeze(1)
            ).squeeze(1)
            val_variance = val_variance_all.gather(
                1, val_actions.unsqueeze(1)
            ).squeeze(1)
            validation_mean_loss = torch.nn.functional.smooth_l1_loss(
                val_mean, val_means
            )
            validation_variance_loss = torch.nn.functional.smooth_l1_loss(
                torch.log(val_variance), torch.log(val_variances)
            )
            validation_loss = float(
                (
                    validation_mean_loss
                    + float(config.sperl_variance_loss_weight)
                    * validation_variance_loss
                ).cpu()
            )
        if validation_loss < best_validation - 1.0e-8:
            best_validation = validation_loss
            best_epoch = int(epoch)
            best_state = copy.deepcopy(network.state_dict())
            without_improvement = 0
        else:
            without_improvement += 1
        history.append(
            {
                "training_seed": int(training_seed),
                "kind": str(kind),
                "epoch": int(epoch),
                "training_mean_loss": float(np.mean(epoch_mean_losses)),
                "training_variance_loss": float(
                    np.mean(epoch_variance_losses)
                ),
                "validation_mean_loss": float(validation_mean_loss.cpu()),
                "validation_variance_loss": float(
                    validation_variance_loss.cpu()
                ),
                "validation_combined_loss": validation_loss,
                "best_validation_combined_loss": best_validation,
                "best_epoch": best_epoch,
            }
        )
        if (
            epoch + 1 >= config.offline_min_epochs
            and without_improvement >= config.offline_early_stopping_patience
        ):
            break
    network.load_state_dict(best_state)
    signature = f"conditional-sperl-{kind}-seed-{training_seed}-epoch-{best_epoch}"
    critic = ConditionalSPERLCritic(
        network=network,
        feature_mean=feature_mean.astype(np.float32),
        feature_std=feature_std.astype(np.float32),
        return_mean=return_mean,
        return_std=return_std,
        seed=int(training_seed),
        signature=signature,
    )
    validation_evidence = evaluate_conditional_moments(
        critic, validation_rows
    )
    metadata = {
        **critic.metadata(),
        "kind": str(kind),
        "training_seed": int(training_seed),
        "training_rows": len(training_rows),
        "validation_rows": len(validation_rows),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_validation_combined_loss": best_validation,
        "elapsed_seconds": time.perf_counter() - started,
        "variance_target_definition": (
            "empirical unbiased variance across explicit future-RNG-fork "
            "continuation return samples"
        ),
        "time_inconsistency_scope": (
            "local mean-variance policy improvement is re-evaluated at every "
            "decision; this is SPERL-inspired and is not a proof of the full "
            "subgame-perfect backward recursion"
        ),
        "claim_boundary": (
            "SPERL-inspired conditional moment critic with empirical future-"
            "fork variance targets; not the complete theoretical SPERL theorem"
        ),
        **{f"validation_{key}": value for key, value in validation_evidence.items()},
    }
    return critic, metadata, history
