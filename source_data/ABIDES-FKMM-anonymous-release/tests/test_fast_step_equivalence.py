from __future__ import annotations

import numpy as np

from abides_fkmm import canonical_hash
from abides_gym.envs.core_environment import AbidesGymCoreEnv
from model.config import BenchmarkConfig, make_environment


def _trajectory(*, optimized: bool):
    config = BenchmarkConfig(mkt_close="09:55:00")
    environment = make_environment(config)
    observation = environment.reset(seed=208)
    rows = []
    for action in (1, 4, 8, 1, 0, 6, 2, 7):
        if optimized:
            next_observation, reward, done, info = environment.step(action)
        else:
            environment.gym_agent.copy_raw_state_on_wakeup = True
            next_observation, reward, done, info = AbidesGymCoreEnv.step(
                environment, action
            )
            environment.step_index += 1
            environment._pending_policy_decision = {}
        rows.append(
            {
                "observation": np.asarray(next_observation).astype(float).tolist(),
                "reward": float(reward),
                "done": bool(done),
                "info_hash": canonical_hash(info),
                "requested_action": int(info["requested_action_id"]),
                "executed_action": int(info["executed_action_id"]),
                "action_valid": bool(info["action_valid"]),
                "event_hash": canonical_hash(info.get("exchange_events", [])),
            }
        )
        observation = next_observation
        if done:
            break
    return np.asarray(observation), rows


def test_fused_zero_copy_step_is_semantically_identical_to_legacy_copies():
    optimized_observation, optimized_rows = _trajectory(optimized=True)
    legacy_observation, legacy_rows = _trajectory(optimized=False)

    assert np.array_equal(optimized_observation, legacy_observation)
    assert optimized_rows == legacy_rows
