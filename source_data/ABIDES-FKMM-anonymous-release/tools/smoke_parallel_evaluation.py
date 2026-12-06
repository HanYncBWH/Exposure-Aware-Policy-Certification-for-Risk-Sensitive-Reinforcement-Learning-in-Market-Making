#!/usr/bin/env python3
"""Verify process-parallel policy evaluation is bit-identical to sequential."""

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
from ai_rl_continuation.config import AIRLConfig
from ai_rl_continuation.ddqn import DDQNPolicy, train_online_ddqn
from ai_rl_continuation.evaluation import (
    NamedPolicy,
    evaluate_online_rollout_selector,
    evaluate_policy_grid,
)


def main() -> int:
    config = replace(
        AIRLConfig(),
        online_ddqn_hidden=(16,),
        online_ddqn_batch_size=2,
        online_ddqn_warmup_steps=2,
    )
    agent, _metadata, _episodes = train_online_ddqn(
        config, [208], training_seed=0
    )
    policies = (
        NamedPolicy("parallel-smoke-a", agent, 0),
        NamedPolicy("parallel-smoke-b", agent, 0),
    )
    pairs = ((config.test_id_market_profile, 210),)
    sequential = evaluate_policy_grid(
        config, policies, pairs, max_workers=1
    )
    parallel = evaluate_policy_grid(
        config, policies, pairs, max_workers=2
    )
    def semantic(value):
        runs, steps = value
        return (
            [
                {key: item for key, item in row.items() if key != "elapsed_seconds"}
                for row in runs
            ],
            steps,
        )

    if canonical_hash(semantic(sequential)) != canonical_hash(semantic(parallel)):
        raise RuntimeError("parallel policy evaluation changed semantic output")
    print(
        {
            "run_count": len(parallel[0]),
            "step_count": len(parallel[1]),
            "semantic_sha256": canonical_hash(semantic(parallel)),
        }
    )
    selector_config = replace(
        config,
        horizon=2,
        checkpoint_interval=1,
        rollout_selector_horizon=1,
    )
    selector_policy = DDQNPolicy(agent, "parallel-selector-smoke")
    selector_pairs = (
        (selector_config.test_id_market_profile, 210),
        (selector_config.test_id_market_profile, 212),
    )
    selector_sequential = evaluate_online_rollout_selector(
        selector_config,
        selector_pairs,
        rollout_policy=selector_policy,
        bootstrap_agent=agent,
        output_directory=ROOT
        / "experiment_trading_analysis"
        / "smoke_selector_sequential",
        max_workers=1,
    )
    selector_parallel = evaluate_online_rollout_selector(
        selector_config,
        selector_pairs,
        rollout_policy=selector_policy,
        bootstrap_agent=agent,
        output_directory=ROOT
        / "experiment_trading_analysis"
        / "smoke_selector_parallel",
        max_workers=2,
    )

    def selector_semantic(value):
        runs, queries = value

        def strip(row):
            return {
                key: item
                for key, item in row.items()
                if "latency_ms" not in key
                and "total_ms" not in key
                and "speedup" not in key
                and key != "elapsed_seconds"
            }

        return [strip(row) for row in runs], [strip(row) for row in queries]

    if canonical_hash(selector_semantic(selector_sequential)) != canonical_hash(
        selector_semantic(selector_parallel)
    ):
        raise RuntimeError("parallel online selector changed semantic output")
    print(
        {
            "selector_run_count": len(selector_parallel[0]),
            "selector_query_count": len(selector_parallel[1]),
            "selector_semantic_sha256": canonical_hash(
                selector_semantic(selector_parallel)
            ),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
