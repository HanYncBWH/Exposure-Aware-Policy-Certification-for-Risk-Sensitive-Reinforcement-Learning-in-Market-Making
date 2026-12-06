#!/usr/bin/env python3
"""Verify process-parallel iterative replicas equal sequential replicas."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap

bootstrap()

from abides_fkmm import canonical_hash
from ai_rl_continuation.branching import collect_branch_states
from ai_rl_continuation.config import AIRLConfig
from ai_rl_continuation.ddqn import DDQNPolicy, train_online_ddqn
from ai_rl_continuation.iterative import run_iterative_replicas


def main() -> int:
    config = replace(
        AIRLConfig(),
        rl_training_seeds=(0, 1),
        training_scenario_count=1,
        validation_scenario_count=1,
        online_ddqn_hidden=(16,),
        online_ddqn_batch_size=2,
        online_ddqn_warmup_steps=2,
        offline_epochs=2,
        offline_min_epochs=1,
        offline_early_stopping_patience=1,
        offline_batch_size=32,
        iterative_target_refreshes=1,
        iterative_rollout_horizon=1,
    )
    agents = {
        seed: train_online_ddqn(config, [208], training_seed=seed)[0]
        for seed in config.rl_training_seeds
    }
    behavior = DDQNPolicy(agents[0], "parallel-iterative-smoke")
    states = []
    episodes = []
    for split, seeds in (("train", [208]), ("validation", [210])):
        split_states, split_episodes = collect_branch_states(
            config,
            seeds,
            behavior,
            split=split,
            profile_name=config.training_market_profile,
        )
        states.extend(split_states)
        episodes.extend(split_episodes)
    sequential = run_iterative_replicas(
        config,
        states,
        episodes,
        agents,
        output_directory=ROOT
        / "experiment_trading_analysis"
        / "smoke_iterative_sequential",
        max_workers=1,
    )
    parallel = run_iterative_replicas(
        config,
        states,
        episodes,
        agents,
        output_directory=ROOT
        / "experiment_trading_analysis"
        / "smoke_iterative_parallel",
        max_workers=2,
    )
    fields = (
        "full_target_hash",
        "tail_target_hash",
        "full_model_hash",
        "tail_model_hash",
        "dataset_byte_identical",
        "maximum_target_epsilon",
        "validation_best_set_membership_rate",
    )
    semantic = lambda result: {
        seed: {
            key: result[seed]["iteration_rows"][0][key] for key in fields
        }
        for seed in config.rl_training_seeds
    }
    if canonical_hash(semantic(sequential)) != canonical_hash(semantic(parallel)):
        raise RuntimeError("parallel iterative replicas changed semantic output")
    print(
        {
            "replica_count": len(parallel),
            "semantic_sha256": canonical_hash(semantic(parallel)),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
