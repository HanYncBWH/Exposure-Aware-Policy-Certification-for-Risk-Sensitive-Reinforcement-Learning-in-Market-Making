#!/usr/bin/env python3
"""Deterministic cProfile workload for simulator and continuation hot spots."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap

bootstrap()

from ai_rl_continuation.branching import (
    BranchState,
    evaluate_candidate_rollout,
)
from ai_rl_continuation.config import AIRLConfig, make_profile_config
from ai_rl_continuation.ddqn import DDQNPolicy, train_online_ddqn
from model.config import make_environment
from model.continuation_service import ContinuationQueryService


def episode_workload() -> None:
    config = AIRLConfig()
    environment = make_environment(
        make_profile_config(
            config.training_market_profile,
            checkpoint_interval=config.checkpoint_interval,
            horizon=config.horizon,
        )
    )
    environment.reset(seed=208)
    for decision in range(config.horizon):
        _observation, _reward, done, _info = environment.step(
            (decision * 7 + 2) % config.action_count
        )
        if done:
            break


def candidate_workload() -> None:
    config = replace(
        AIRLConfig(),
        online_ddqn_batch_size=2,
        online_ddqn_warmup_steps=2,
        online_ddqn_hidden=(16,),
    )
    agent, _metadata, episodes = train_online_ddqn(
        config, [208], training_seed=0
    )
    policy = DDQNPolicy(agent, "profile")
    prefix = tuple(int(value) for value in episodes[0].get("action_sequence", []))
    if not prefix:
        environment = make_environment(
            make_profile_config(
                config.training_market_profile, horizon=config.horizon
            )
        )
        observation = environment.reset(seed=208)
        actions = []
        observations = []
        for decision in range(config.horizon):
            observations.append(observation)
            action = agent.act(observation, epsilon=0.0)
            actions.append(action)
            observation, _reward, _done, _info = environment.step(action)
        prefix = tuple(actions)
    service = ContinuationQueryService(
        make_profile_config(config.training_market_profile, horizon=config.horizon),
        ROOT / "experiment_trading_analysis" / "profile.sqlite",
    )
    try:
        service.build_checkpoint_ladder(208, prefix, config.checkpoint_interval)
        branch_prefix = prefix[:20]
        environment = service.replay_prefix(208, branch_prefix)
        observation = environment.raw_state_to_state(
            environment.gym_agent.get_raw_state()
        )
        branch = BranchState(
            split="profile",
            market_profile=config.training_market_profile,
            scenario_seed=208,
            decision_index=20,
            prefix=branch_prefix,
            observation=tuple(float(value) for value in observation),
            behavior_action=prefix[20],
            distance_to_checkpoint=0,
            distance_stratum="0",
        )
        for action in range(config.action_count):
            evaluate_candidate_rollout(
                environment,
                branch,
                action,
                5,
                policy,
                agent,
                config,
            )
    finally:
        service.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("episode", "candidate"))
    args = parser.parse_args()
    if args.mode == "episode":
        episode_workload()
    else:
        candidate_workload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
