#!/usr/bin/env python3
"""Fast single-branch smoke test for the empirical conditional-moment path."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap

bootstrap()

from ai_rl_continuation.branching import collect_branch_states
from ai_rl_continuation.conditional_sperl import generate_conditional_moment_dataset
from ai_rl_continuation.config import AIRLConfig
from ai_rl_continuation.ddqn import DDQNPolicy, train_online_ddqn


def main() -> int:
    output = ROOT / "experiment_trading_analysis" / "smoke_conditional"
    config = replace(
        AIRLConfig(),
        training_scenario_count=1,
        rl_training_seeds=(0,),
        online_ddqn_hidden=(16,),
        online_ddqn_batch_size=2,
        online_ddqn_warmup_steps=2,
        online_ddqn_target_update_steps=2,
        sperl_continuation_replications=3,
        sperl_rollout_horizon=1,
    )
    agent, _metadata, _episodes = train_online_ddqn(
        config, [208], training_seed=0
    )
    policy = DDQNPolicy(agent, "conditional-smoke")
    states, behavior = collect_branch_states(
        config,
        [208],
        policy,
        split="train",
        profile_name=config.training_market_profile,
    )
    result = generate_conditional_moment_dataset(
        config,
        states[:1],
        behavior,
        rollout_policy=policy,
        bootstrap_agent=agent,
        output_directory=output,
    )
    payload = {
        "summary": result["summary"],
        "maximum_empirical_variance": max(
            float(row["empirical_return_variance"])
            for row in result["full_rows"]
        ),
        "minimum_empirical_variance": min(
            float(row["empirical_return_variance"])
            for row in result["full_rows"]
        ),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
