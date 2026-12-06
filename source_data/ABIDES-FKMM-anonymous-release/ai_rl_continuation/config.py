"""Frozen configuration for the continuation-assisted AI/RL evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from model.config import BenchmarkConfig


MARKET_PROFILES: dict[str, dict[str, Any]] = {
    "sparse_baseline": {
        "declared_agents": 3,
        "extra": {
            "num_noise_agents": 0,
            "num_value_agents": 1,
            "num_momentum_agents": 0,
            "execution_agents": False,
            "mm_pov": 0.01,
            "mm_min_order_size": 1,
            "mm_num_ticks": 5,
        },
    },
    "heterogeneous": {
        "declared_agents": 23,
        "extra": {
            "num_noise_agents": 10,
            "num_value_agents": 8,
            "num_momentum_agents": 3,
            "execution_agents": False,
            "mm_pov": 0.01,
            "mm_min_order_size": 1,
            "mm_num_ticks": 5,
            "fund_vol": 0.001,
            "val_lambda_a": 7.0e-11,
        },
    },
    "high_intensity_thin_liquidity": {
        "declared_agents": 39,
        "extra": {
            "num_noise_agents": 20,
            "num_value_agents": 12,
            "num_momentum_agents": 5,
            "execution_agents": False,
            "mm_pov": 0.003,
            "mm_min_order_size": 1,
            "mm_num_ticks": 3,
            "fund_vol": 0.002,
            "val_lambda_a": 2.1e-10,
        },
    },
}


@dataclass(frozen=True)
class AIRLConfig:
    schema_version: int = 2
    experiment_name: str = "abides_fkmm_continuation_ai_rl_trading_analysis_v2"
    horizon: int = 30
    action_count: int = 9
    checkpoint_interval: int = 20
    checkpoint_interval_ablation: tuple[int, ...] = (10, 20, 40)
    branch_decision_indices: tuple[int, ...] = (4, 9, 15, 20)
    rollout_horizons: tuple[int, ...] = (1, 5, 10)
    discount: float = 0.99
    reward_scale: float = 0.01
    inventory_penalty: float = 0.02
    cvar_alpha: float = 0.10
    training_market_profile: str = "heterogeneous"
    validation_market_profile: str = "heterogeneous"
    test_id_market_profile: str = "heterogeneous"
    test_ood_market_profile: str = "high_intensity_thin_liquidity"
    robustness_market_profile: str = "sparse_baseline"
    training_scenario_count: int = 50
    validation_scenario_count: int = 10
    final_test_id_count: int = 15
    final_test_ood_count: int = 15
    sparse_robustness_count: int = 10
    rl_training_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    simple_sperl_gammas: tuple[float, ...] = (0.0, 1.0, 2.0)
    online_ddqn_hidden: tuple[int, ...] = (128, 128)
    online_ddqn_learning_rate: float = 1.0e-3
    online_ddqn_batch_size: int = 64
    online_ddqn_replay_capacity: int = 20_000
    online_ddqn_warmup_steps: int = 128
    online_ddqn_target_update_steps: int = 100
    online_ddqn_gradient_clip: float = 10.0
    online_ddqn_epsilon_start: float = 1.0
    online_ddqn_epsilon_end: float = 0.05
    online_ddqn_epsilon_decay_steps: int = 1_200
    offline_epochs: int = 120
    offline_batch_size: int = 128
    offline_min_epochs: int = 30
    offline_early_stopping_patience: int = 15
    ranking_loss_weight: float = 0.20
    margin_weight_cap: float = 3.0
    iterative_target_refreshes: int = 3
    iterative_rollout_horizon: int = 5
    exact_optimality_tolerance: float = 1.0e-12
    epsilon_optimality_tolerance: float = 1.0e-2
    sample_efficiency_fractions: tuple[float, ...] = (0.25, 0.50, 1.00)
    sample_efficiency_subset_draws: int = 5
    conservative_cql_alpha: float = 1.0
    simple_sperl_epochs: int = 160
    simple_sperl_batch_size: int = 128
    simple_sperl_hidden: tuple[int, ...] = (128, 128)
    sperl_continuation_replications: int = 5
    sperl_rollout_horizon: int = 5
    sperl_training_scenario_count: int = 10
    sperl_validation_scenario_count: int = 5
    sperl_variance_loss_weight: float = 1.0
    bootstrap_resamples: int = 5_000
    noninferiority_margin: float = 0.0
    rollout_selector_scenario_count: int = 40
    rollout_selector_horizon: int = 5
    end_to_end_timing_repetitions: int = 5
    end_to_end_timing_scenario_count: int = 10
    parallel_worker_count: int = 3
    branch_candidate_actions: tuple[int, ...] = tuple(range(9))
    seed_scan_start: int = 208
    seed_scan_stop: int = 800
    seed_scan_step: int = 2
    deterministic_torch: bool = True

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key, value in list(payload.items()):
            if isinstance(value, tuple):
                payload[key] = list(value)
        return payload


def make_profile_config(
    profile_name: str,
    *,
    checkpoint_interval: int = 20,
    horizon: int = 30,
) -> BenchmarkConfig:
    if profile_name not in MARKET_PROFILES:
        raise KeyError(f"unknown market profile: {profile_name}")
    profile = MARKET_PROFILES[profile_name]
    # The explicit evaluation horizon is enforced by the runner; the common
    # market close remains sufficiently late for every 30-decision trajectory.
    return replace(
        BenchmarkConfig(),
        mkt_close="09:55:00",
        checkpoint_interval=int(checkpoint_interval),
        utility_horizon=int(horizon),
        overhead_horizon=int(horizon),
        background_config_extra_kvargs=dict(profile["extra"]),
    )
