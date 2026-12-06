from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np

from model.bootstrap import bootstrap

bootstrap()

from ai_rl_continuation.conditional_sperl import reseed_future_randomness
from ai_rl_continuation.config import AIRLConfig, make_profile_config
from ai_rl_continuation.ddqn import (
    DDQNAgent,
    load_ddqn_agent,
    save_ddqn_agent,
)
from ai_rl_continuation.distillation import train_distilled_policy
from ai_rl_continuation.networks import module_sha256
from ai_rl_continuation.nonclairvoyant import select_action_with_rollouts
from model.config import make_environment
from model.continuation_service import capture_global_counters, restore_global_counters


class FixedRolloutPolicy:
    def act(self, observation) -> int:
        return 0


class ZeroBootstrapAgent:
    def q_values(self, observation, *, target: bool = False) -> np.ndarray:
        return np.zeros(9, dtype=float)


def _small_config() -> AIRLConfig:
    return replace(
        AIRLConfig(),
        horizon=2,
        rollout_selector_horizon=1,
        checkpoint_interval=2,
    )


def test_frozen_ddqn_round_trip_loader(tmp_path: Path) -> None:
    agent = DDQNAgent(
        11,
        9,
        (16, 8),
        seed=7,
        learning_rate=1.0e-3,
        discount=0.99,
        gradient_clip=10.0,
    )
    agent.set_normalization(
        np.linspace(-1.0, 1.0, 11),
        np.linspace(0.5, 1.5, 11),
        output_mean=3.0,
        output_std=2.0,
    )
    path = tmp_path / "agent.pt"
    metadata = agent.metadata()
    save_ddqn_agent(path, agent, metadata)
    restored, restored_metadata = load_ddqn_agent(path)
    observation = np.linspace(-0.5, 0.5, 11)
    np.testing.assert_array_equal(
        restored.q_values(observation), agent.q_values(observation)
    )
    assert module_sha256(restored.online) == metadata["online_sha256"]
    assert restored_metadata["feature_mean"] == metadata["feature_mean"]


def test_independent_forks_do_not_advance_live_environment() -> None:
    config = _small_config()
    environment = make_environment(
        make_profile_config("sparse_baseline", horizon=config.horizon)
    )
    observation = environment.reset(seed=208)
    reference = copy.deepcopy(environment)
    decision = select_action_with_rollouts(
        config,
        environment,
        observation,
        (),
        profile_name="sparse_baseline",
        scenario_seed=208,
        decision_index=0,
        rollout_policy=FixedRolloutPolicy(),
        bootstrap_agent=ZeroBootstrapAgent(),
        planning_mode="independent_forks",
        planning_replications=2,
        planner_seed=1234,
    )
    assert decision["planning_execution_rng_isolated"]
    assert len(decision["fork_seeds"]) == 2
    assert decision["future_rng_labels"]

    counters = capture_global_counters()
    environment._benchmark_global_counters = counters
    reference._benchmark_global_counters = counters
    restore_global_counters(counters)
    live_output = environment.step(0)
    restore_global_counters(counters)
    reference_output = reference.step(0)
    np.testing.assert_array_equal(live_output[0], reference_output[0])
    assert live_output[1] == reference_output[1]
    assert live_output[2] == reference_output[2]
    for key in (
        "cash",
        "exchange_inventory",
        "executed_action_id",
        "maker_fill_event_count",
        "taker_fill_event_count",
    ):
        assert live_output[3].get(key) == reference_output[3].get(key)


def test_planning_targets_ignore_execution_rng_stream() -> None:
    config = _small_config()
    environment = make_environment(
        make_profile_config("sparse_baseline", horizon=config.horizon)
    )
    observation = environment.reset(seed=210)
    changed_execution_stream = copy.deepcopy(environment)
    reseed_future_randomness(changed_execution_stream, 999999)
    arguments = {
        "profile_name": "sparse_baseline",
        "scenario_seed": 210,
        "decision_index": 0,
        "rollout_policy": FixedRolloutPolicy(),
        "bootstrap_agent": ZeroBootstrapAgent(),
        "planning_mode": "independent_forks",
        "planning_replications": 2,
        "planner_seed": 5678,
    }
    first = select_action_with_rollouts(
        config, environment, observation, (), **arguments
    )
    second = select_action_with_rollouts(
        config, changed_execution_stream, observation, (), **arguments
    )
    assert first["selected_action"] == second["selected_action"]
    assert first["target_means"] == second["target_means"]
    assert first["fork_seeds"] == second["fork_seeds"]


def test_tie_aware_distillation_learns_teacher_preference() -> None:
    config = replace(
        _small_config(),
        online_ddqn_hidden=(16,),
        online_ddqn_learning_rate=1.0e-2,
        offline_epochs=30,
        offline_min_epochs=5,
        offline_early_stopping_patience=5,
        offline_batch_size=8,
    )

    def row(index: int) -> dict:
        observation = np.zeros(11, dtype=float)
        observation[1] = index / 20.0
        return {
            "scenario_seed": 1000 + index // 2,
            "observation": observation.tolist(),
            "observation_transformed": observation.tolist(),
            "teacher_target_means": [1.0, None, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "teacher_action": 0,
            "teacher_top_two_margin": 1.0,
        }

    training_rows = [row(index) for index in range(20)]
    validation_rows = [row(index + 100) for index in range(10)]
    agent, metadata, history = train_distilled_policy(
        config,
        training_rows,
        validation_rows,
        training_seed=0,
        temperature=0.25,
    )
    assert history
    assert metadata["best_validation_teacher_action_agreement"] == 1.0
    assert all(agent.act(item["observation"]) == 0 for item in validation_rows)
