from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from model.bootstrap import bootstrap
bootstrap()

from ai_rl_continuation.config import AIRLConfig
from ai_rl_continuation.ddqn import DDQNPolicy, train_online_ddqn
from ai_rl_continuation.branching import collect_branch_states, generate_counterfactual_dataset


def test_counterfactual_dataset_is_byte_identical(tmp_path: Path) -> None:
    config = replace(
        AIRLConfig(),
        rollout_horizons=(1,),
        online_ddqn_warmup_steps=16,
        online_ddqn_batch_size=8,
    )
    agent, _metadata, _episodes = train_online_ddqn(
        config, [208, 210], training_seed=0
    )
    policy = DDQNPolicy(agent, "test-policy")
    states, behavior = collect_branch_states(
        config, [212], policy, split="test", profile_name="heterogeneous"
    )
    result = generate_counterfactual_dataset(
        config,
        states,
        behavior,
        policy,
        agent,
        output_directory=tmp_path,
    )
    summary = result["summary"]
    assert summary["dataset_byte_identical"]
    assert summary["transition_equivalence_pass"]
    assert summary["maximum_transition_epsilon"] == 0.0
    assert summary["maximum_target_epsilon"] == 0.0
    assert summary["action_selection_agreement_rate"] == 1.0
