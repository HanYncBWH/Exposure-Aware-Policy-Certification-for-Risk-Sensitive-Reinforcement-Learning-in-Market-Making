#!/usr/bin/env python3
"""Verify scenario-parallel conditional moments equal sequential generation."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap

bootstrap()

from ai_rl_continuation.branching import collect_branch_states
from ai_rl_continuation.conditional_sperl import (
    generate_conditional_moment_dataset,
)
from ai_rl_continuation.config import AIRLConfig
from ai_rl_continuation.ddqn import DDQNPolicy, train_online_ddqn


def main() -> int:
    config = replace(
        AIRLConfig(),
        online_ddqn_hidden=(16,),
        online_ddqn_batch_size=2,
        online_ddqn_warmup_steps=2,
        sperl_continuation_replications=2,
        sperl_rollout_horizon=1,
    )
    agent, _metadata, _episodes = train_online_ddqn(
        config, [208], training_seed=0
    )
    policy = DDQNPolicy(agent, "parallel-conditional-smoke")
    states = []
    episodes = []
    for scenario_seed in (208, 210):
        selected_states, selected_episodes = collect_branch_states(
            config,
            [scenario_seed],
            policy,
            split="train",
            profile_name=config.training_market_profile,
        )
        states.append(selected_states[0])
        episodes.extend(selected_episodes)
    sequential = generate_conditional_moment_dataset(
        config,
        states,
        episodes,
        rollout_policy=policy,
        bootstrap_agent=agent,
        output_directory=ROOT
        / "experiment_trading_analysis"
        / "smoke_conditional_sequential",
        max_workers=1,
    )
    parallel = generate_conditional_moment_dataset(
        config,
        states,
        episodes,
        rollout_policy=policy,
        bootstrap_agent=agent,
        output_directory=ROOT
        / "experiment_trading_analysis"
        / "smoke_conditional_parallel",
        max_workers=2,
    )
    for key in (
        "full_dataset_sha256",
        "tail_dataset_sha256",
        "maximum_transition_epsilon",
        "maximum_rollout_epsilon",
        "maximum_target_epsilon",
    ):
        if sequential["summary"][key] != parallel["summary"][key]:
            raise RuntimeError(f"parallel conditional mismatch: {key}")
    print(
        {
            "row_count": parallel["summary"]["row_count"],
            "semantic_sha256": parallel["summary"]["full_dataset_sha256"],
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
