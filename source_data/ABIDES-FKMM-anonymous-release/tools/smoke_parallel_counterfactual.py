#!/usr/bin/env python3
"""Verify scenario-parallel 9-action targets equal sequential generation."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap

bootstrap()

from ai_rl_continuation.branching import (
    collect_branch_states,
    generate_counterfactual_dataset,
)
from ai_rl_continuation.config import AIRLConfig
from ai_rl_continuation.ddqn import DDQNPolicy, train_online_ddqn


def main() -> int:
    config = replace(
        AIRLConfig(),
        rollout_horizons=(1,),
        online_ddqn_hidden=(16,),
        online_ddqn_batch_size=2,
        online_ddqn_warmup_steps=2,
    )
    agent, _metadata, _episodes = train_online_ddqn(
        config, [208], training_seed=0
    )
    policy = DDQNPolicy(agent, "parallel-counterfactual-smoke")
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
        states.extend(selected_states)
        episodes.extend(selected_episodes)
    sequential = generate_counterfactual_dataset(
        config,
        states,
        episodes,
        policy,
        agent,
        output_directory=ROOT
        / "experiment_trading_analysis"
        / "smoke_counterfactual_sequential",
        max_workers=1,
    )
    parallel = generate_counterfactual_dataset(
        config,
        states,
        episodes,
        policy,
        agent,
        output_directory=ROOT
        / "experiment_trading_analysis"
        / "smoke_counterfactual_parallel",
        max_workers=2,
    )
    for key in (
        "full_dataset_sha256",
        "checkpoint_dataset_sha256",
        "maximum_transition_epsilon",
        "maximum_rollout_epsilon",
        "maximum_target_epsilon",
        "optimal_action_set_equality_rate",
    ):
        if sequential["summary"][key] != parallel["summary"][key]:
            raise RuntimeError(f"parallel counterfactual mismatch: {key}")
    if (
        sequential["full_semantic_bytes"]
        != parallel["full_semantic_bytes"]
    ):
        raise RuntimeError("parallel counterfactual semantic bytes changed")
    print(
        {
            "row_count": len(parallel["full_rows"]),
            "semantic_sha256": parallel["summary"]["full_dataset_sha256"],
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
