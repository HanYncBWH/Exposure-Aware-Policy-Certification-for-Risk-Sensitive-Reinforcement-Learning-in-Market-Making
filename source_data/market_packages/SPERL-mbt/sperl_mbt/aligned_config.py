from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path


ALL_METHODS = (
    "fixed",
    "heuristic",
    "avellaneda_stoikov",
    "matched_ac",
    "sperl_f_only",
    "full_sperl",
)
LEARNED_METHODS = ("matched_ac", "sperl_f_only", "full_sperl")


@dataclass(frozen=True)
class ExecutionConfig:
    initial_price: float
    order_size: float
    inventory_threshold: float
    hard_inventory_limit: float
    terminal_forced_flatten: bool
    fill_exponent: float
    base_market_half_spread: float
    transaction_fee_rate: float
    maker_rebate_rate: float
    reward_scale: float
    monetary_unit_scale: float
    inventory_scale: float
    inventory_carry_penalty: float = 0.0


@dataclass(frozen=True)
class AlignedTrainingConfig:
    actor_learning_rate: float
    ridge_lambda: float
    exploration_depth_std: float
    replay_max_transitions: int
    max_stage_actor_gradient_norm: float
    initial_policy_noise_scale: float = 0.00025
    initial_inventory_skew_scale: float = 0.32
    actor_horizon_reference: float = 30.0
    actor_horizon_exponent: float = 0.0
    actor_gradient_momentum: float = 0.0
    time_dependent_critic: bool = True
    inventory_odd_feature_projection: bool = False


@dataclass(frozen=True)
class AlignedSelectorConfig:
    executable_residual_limit: float
    objective_tolerance: float
    risk_tiebreak: bool = False
    risk_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class RegimeConfig:
    name: str
    base_arrival_probability: float
    arrival_wave_amplitude: float
    arrival_imbalance_amplitude: float
    imbalance_switch_fraction: float
    base_fill_intensity: float
    drought_fill_multiplier: float
    drought_start_fraction: float
    drought_end_fraction: float
    base_volatility: float
    burst_volatility: float
    burst_center_fraction: float
    burst_width_fraction: float
    jump_probability_at_peak: float
    jump_scale: float
    adverse_selection_strength: float
    terminal_spread_multiplier: float
    flow_cycle_steps: float = 0.0
    risk_cycle_steps: float = 0.0
    latent_drift_amplitude: float = 0.0
    latent_drift_horizon_exponent: float = 0.0


@dataclass(frozen=True)
class AlignedExperimentConfig:
    schema: str
    regime: RegimeConfig
    horizons: tuple[int, ...]
    gamma_values: tuple[float, ...]
    methods: tuple[str, ...]
    learned_methods: tuple[str, ...]
    policy_seeds: tuple[int, ...]
    train_scenario_seeds: tuple[int, ...]
    validation_scenario_seeds: tuple[int, ...]
    test_scenario_seeds: tuple[int, ...]
    iterations: int
    execution: ExecutionConfig
    training: AlignedTrainingConfig
    selector: AlignedSelectorConfig
    horizon_training_overrides: dict[int, dict]
    horizon_selector_overrides: dict[int, dict]
    horizon_regime_overrides: dict[int, dict]

    @property
    def training_unit_count(self) -> int:
        return len(self.horizons) * len(self.gamma_values) * len(self.learned_methods) * len(self.policy_seeds)

    def with_scope(self, scope: str) -> "AlignedExperimentConfig":
        if scope == "full":
            return self
        if scope != "smoke":
            raise ValueError(f"Unsupported scope: {scope}")
        return replace(
            self,
            horizons=(30,),
            gamma_values=(0.0,),
            policy_seeds=(self.policy_seeds[0],),
            train_scenario_seeds=self.train_scenario_seeds[:4],
            validation_scenario_seeds=self.validation_scenario_seeds[:3],
            test_scenario_seeds=self.test_scenario_seeds[:3],
            iterations=2,
            training=replace(self.training, replay_max_transitions=min(2000, self.training.replay_max_transitions)),
        )

    def for_horizon(self, horizon: int) -> "AlignedExperimentConfig":
        horizon = int(horizon)
        return replace(
            self,
            training=replace(
                self.training,
                **self.horizon_training_overrides.get(horizon, {}),
            ),
            selector=replace(
                self.selector,
                **self.horizon_selector_overrides.get(horizon, {}),
            ),
            regime=replace(
                self.regime,
                **self.horizon_regime_overrides.get(horizon, {}),
            ),
        )


def available_regimes(path: Path) -> tuple[str, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return tuple(payload["regimes"].keys())


def load_aligned_config(path: Path, regime_name: str) -> AlignedExperimentConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["schema"] != "sperl_mbt_abides_aligned_v2":
        raise ValueError("Unsupported aligned experiment schema")
    if regime_name not in payload["regimes"]:
        raise ValueError(f"Unknown regime {regime_name!r}")
    regime = RegimeConfig(name=regime_name, **payload["regimes"][regime_name])
    config = AlignedExperimentConfig(
        schema=payload["schema"],
        regime=regime,
        horizons=tuple(int(x) for x in payload["horizons"]),
        gamma_values=tuple(float(x) for x in payload["gamma_values"]),
        methods=tuple(payload["methods"]),
        learned_methods=tuple(payload["learned_methods"]),
        policy_seeds=tuple(int(x) for x in payload["policy_seeds"]),
        train_scenario_seeds=tuple(int(x) for x in payload["train_scenario_seeds"]),
        validation_scenario_seeds=tuple(int(x) for x in payload["validation_scenario_seeds"]),
        test_scenario_seeds=tuple(int(x) for x in payload["test_scenario_seeds"]),
        iterations=int(payload["iterations"]),
        execution=ExecutionConfig(**payload["execution"]),
        training=AlignedTrainingConfig(**payload["training"]),
        selector=AlignedSelectorConfig(**payload["selector"]),
        horizon_training_overrides={
            int(key): dict(value)
            for key, value in payload.get("horizon_training_overrides", {}).items()
        },
        horizon_selector_overrides={
            int(key): dict(value)
            for key, value in payload.get("horizon_selector_overrides", {}).items()
        },
        horizon_regime_overrides={
            int(key): dict(value)
            for key, value in payload.get("horizon_regime_overrides", {}).items()
        },
    )
    validate_aligned_config(config)
    return config


def validate_aligned_config(config: AlignedExperimentConfig) -> None:
    if config.methods != ALL_METHODS or config.learned_methods != LEARNED_METHODS:
        raise ValueError("The aligned experiment requires the canonical six-method contract")
    seed_sets = [set(config.train_scenario_seeds), set(config.validation_scenario_seeds), set(config.test_scenario_seeds)]
    if seed_sets[0] & seed_sets[1] or seed_sets[0] & seed_sets[2] or seed_sets[1] & seed_sets[2]:
        raise ValueError("Train, Validation, and Test seeds must be disjoint")
    if not set(config.horizon_training_overrides).issubset(config.horizons):
        raise ValueError("Training overrides must reference configured horizons")
    if not set(config.horizon_selector_overrides).issubset(config.horizons):
        raise ValueError("Selector overrides must reference configured horizons")
    if not set(config.horizon_regime_overrides).issubset(config.horizons):
        raise ValueError("Regime overrides must reference configured horizons")
    for horizon in config.horizons:
        scoped = config.for_horizon(horizon)
        if scoped.training.actor_learning_rate <= 0.0 or scoped.training.ridge_lambda <= 0.0:
            raise ValueError("Horizon training scales must be positive")
        if scoped.selector.objective_tolerance < 0.0:
            raise ValueError("Horizon selector tolerance must be nonnegative")
        weights = tuple(float(value) for value in scoped.selector.risk_weights)
        if len(weights) != 3 or min(weights) < 0.0 or max(weights) <= 0.0:
            raise ValueError("Selector risk weights must contain three nonnegative values")
    e = config.execution
    if e.order_size != 2.0 or e.inventory_threshold != 5.0 or e.hard_inventory_limit != 34.0:
        raise ValueError("ABIDES-aligned execution requires order size 2, threshold 5, and hard limit 34")
    if (
        not e.terminal_forced_flatten
        or e.reward_scale <= 0
        or e.fill_exponent <= 0
        or e.inventory_carry_penalty < 0
    ):
        raise ValueError("Invalid execution/risk scaling contract")
    t = config.training
    if (
        t.actor_learning_rate <= 0.0
        or t.ridge_lambda <= 0.0
        or t.exploration_depth_std < 0.0
        or t.replay_max_transitions <= 0
        or t.max_stage_actor_gradient_norm <= 0.0
        or t.initial_policy_noise_scale <= 0.0
        or t.initial_inventory_skew_scale < 0.0
        or t.actor_horizon_reference <= 0.0
        or t.actor_horizon_exponent < 0.0
        or not 0.0 <= t.actor_gradient_momentum < 1.0
    ):
        raise ValueError("Invalid actor optimizer configuration")
    r = config.regime
    if not 0 < r.base_arrival_probability < 1 or not 0 < r.base_fill_intensity <= 1:
        raise ValueError("Arrival and fill probabilities must be valid")
    if not 0 <= r.drought_start_fraction < r.drought_end_fraction <= 1:
        raise ValueError("Invalid drought interval")
    if (
        r.flow_cycle_steps < 0
        or r.risk_cycle_steps < 0
        or r.latent_drift_amplitude < 0
        or r.latent_drift_horizon_exponent < 0
    ):
        raise ValueError("Regime-cycle lengths must be nonnegative")
