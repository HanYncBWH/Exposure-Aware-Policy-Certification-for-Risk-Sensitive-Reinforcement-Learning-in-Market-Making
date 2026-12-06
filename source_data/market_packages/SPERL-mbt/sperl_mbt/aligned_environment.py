from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, Sequence

import numpy as np

from mbt_gym.gym.ModelDynamics import LimitOrderModelDynamics
from mbt_gym.gym.TradingEnvironment import TradingEnvironment
from mbt_gym.rewards.RewardFunctions import PnL
from mbt_gym.stochastic_processes.arrival_models import PoissonArrivalModel
from mbt_gym.stochastic_processes.fill_probability_models import ExponentialFillFunction
from mbt_gym.stochastic_processes.midprice_models import BrownianMotionMidpriceModel

from .aligned_config import AlignedExperimentConfig, ExecutionConfig, RegimeConfig


CASH_INDEX = 0
INVENTORY_INDEX = 1
TIME_INDEX = 2
PRICE_INDEX = 3


class AlignedPolicy(Protocol):
    def act(self, states: np.ndarray, step: int) -> np.ndarray:
        ...


@dataclass(frozen=True)
class RegimeTapes:
    arrival_uniform: np.ndarray
    fill_uniform: np.ndarray
    price_normal: np.ndarray
    jump_uniform: np.ndarray
    jump_normal: np.ndarray
    arrival_probability: np.ndarray
    fill_intensity: np.ndarray
    volatility: np.ndarray
    jump_probability: np.ndarray
    adverse_strength: np.ndarray
    half_spread: np.ndarray
    latent_drift: np.ndarray


def _random_tape(seeds: tuple[int, ...], horizon: int, width: int, stream: int, normal: bool) -> np.ndarray:
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(np.random.SeedSequence([2026, int(seed), int(stream)]))
        shape = (int(horizon), int(width))
        rows.append(rng.normal(size=shape) if normal else rng.uniform(size=shape))
    return np.stack(rows, axis=0).astype(np.float64, copy=False)


@lru_cache(maxsize=64)
def regime_profile(horizon: int, execution: ExecutionConfig, regime: RegimeConfig) -> dict[str, np.ndarray]:
    step_indices = np.arange(int(horizon), dtype=np.int64)
    absolute_steps = step_indices.astype(np.float64) + 0.5
    horizon_phase = absolute_steps / float(horizon)
    if regime.risk_cycle_steps > 0.0:
        rounded_cycle = int(round(regime.risk_cycle_steps))
        if np.isclose(regime.risk_cycle_steps, rounded_cycle):
            x = (np.mod(step_indices, rounded_cycle).astype(np.float64) + 0.5) / rounded_cycle
        else:
            x = np.mod(absolute_steps, regime.risk_cycle_steps) / regime.risk_cycle_steps
        profile_length = regime.risk_cycle_steps
    else:
        x = horizon_phase
        profile_length = float(horizon)
    width = max(regime.burst_width_fraction, 1.0 / profile_length)
    burst = np.exp(-0.5 * ((x - regime.burst_center_fraction) / width) ** 2)
    drought = ((x >= regime.drought_start_fraction) & (x <= regime.drought_end_fraction)).astype(np.float64)
    edge = np.minimum(
        np.clip((x - regime.drought_start_fraction) / max(0.04, 2.0 / profile_length), 0.0, 1.0),
        np.clip((regime.drought_end_fraction - x) / max(0.04, 2.0 / profile_length), 0.0, 1.0),
    )
    drought = drought * (0.25 + 0.75 * edge)
    if regime.flow_cycle_steps > 0.0:
        cycle_phase = np.mod(
            (np.arange(int(horizon), dtype=np.float64) + 0.5)
            / regime.flow_cycle_steps,
            1.0,
        )
        direction = np.where(cycle_phase < 0.5, 1.0, -1.0)
    else:
        direction = np.where(horizon_phase < regime.imbalance_switch_fraction, 1.0, -0.65)
    imbalance = regime.arrival_imbalance_amplitude * direction
    wave = regime.arrival_wave_amplitude * np.sin(4.0 * np.pi * x + 0.35)
    base = regime.base_arrival_probability + wave
    bid_arrival = np.clip(base + imbalance, 0.01, 0.92)
    ask_arrival = np.clip(base - imbalance, 0.01, 0.92)
    arrival = np.column_stack((bid_arrival, ask_arrival))
    liquidity = regime.base_fill_intensity * (1.0 - drought * (1.0 - regime.drought_fill_multiplier))
    side_liquidity = np.column_stack(
        (
            liquidity * (1.0 + 0.12 * direction),
            liquidity * (1.0 - 0.12 * direction),
        )
    )
    volatility = regime.base_volatility + (regime.burst_volatility - regime.base_volatility) * burst
    jump_probability = np.clip(regime.jump_probability_at_peak * burst, 0.0, 0.35)
    stress = np.clip(0.35 * burst + 0.45 * drought + 0.20 * np.abs(imbalance) / max(regime.arrival_imbalance_amplitude, 1e-12), 0.0, 1.0)
    adverse = regime.adverse_selection_strength * (0.18 + 0.82 * stress)
    half_spread = execution.base_market_half_spread * (1.0 + (regime.terminal_spread_multiplier - 1.0) * np.maximum(drought, burst))
    return {
        "arrival": arrival,
        "fill_intensity": np.clip(side_liquidity, 0.01, 1.0),
        "volatility": volatility,
        "jump_probability": jump_probability,
        "adverse_strength": adverse,
        "half_spread": half_spread,
        "imbalance": (bid_arrival - ask_arrival) / np.maximum(bid_arrival + ask_arrival, 1e-12),
        "liquidity": liquidity,
        "stress": stress,
    }


@lru_cache(maxsize=128)
def _cached_tapes(
    seeds: tuple[int, ...], horizon: int, execution: ExecutionConfig, regime: RegimeConfig
) -> RegimeTapes:
    n = len(seeds)
    profile = regime_profile(horizon, execution, regime)
    latent_draw = 2.0 * _random_tape(seeds, 1, 1, 53, False)[:, 0, 0] - 1.0
    latent_drift_scale = regime.latent_drift_amplitude * (
        30.0 / float(horizon)
    ) ** regime.latent_drift_horizon_exponent
    latent_drift = np.broadcast_to(
        latent_drift_scale * latent_draw[:, None],
        (n, horizon),
    ).copy()
    return RegimeTapes(
        arrival_uniform=_random_tape(seeds, horizon, 2, 11, False),
        fill_uniform=_random_tape(seeds, horizon, 2, 23, False),
        price_normal=_random_tape(seeds, horizon, 1, 37, True),
        jump_uniform=_random_tape(seeds, horizon, 1, 41, False),
        jump_normal=_random_tape(seeds, horizon, 1, 43, True),
        arrival_probability=np.broadcast_to(profile["arrival"], (n, horizon, 2)).copy(),
        fill_intensity=np.broadcast_to(profile["fill_intensity"], (n, horizon, 2)).copy(),
        volatility=np.broadcast_to(profile["volatility"], (n, horizon)).copy(),
        jump_probability=np.broadcast_to(profile["jump_probability"], (n, horizon)).copy(),
        adverse_strength=np.broadcast_to(profile["adverse_strength"], (n, horizon)).copy(),
        half_spread=np.broadcast_to(profile["half_spread"], (n, horizon)).copy(),
        latent_drift=latent_drift,
    )


class ProfileArrival(PoissonArrivalModel):
    def __init__(self, uniform: np.ndarray, probability: np.ndarray):
        self.uniform = uniform
        self.probability = probability
        self.cursor = 0
        super().__init__(intensity=np.array([0.5, 0.5]), step_size=1.0, num_trajectories=len(uniform), seed=0)

    def reset(self):
        super().reset()
        self.cursor = 0

    def get_arrivals(self) -> np.ndarray:
        out = self.uniform[:, self.cursor, :] < self.probability[:, self.cursor, :]
        self.cursor += 1
        return out


class ProfileFill(ExponentialFillFunction):
    def __init__(self, uniform: np.ndarray, intensity: np.ndarray, fill_exponent: float):
        self.uniform = uniform
        self.intensity_profile = intensity
        self.cursor = 0
        self.last_probability = np.zeros((len(uniform), 2), dtype=np.float64)
        super().__init__(fill_exponent=fill_exponent, step_size=1.0, num_trajectories=len(uniform), seed=0)

    def reset(self):
        super().reset()
        self.cursor = 0

    def get_fills(self, depths: np.ndarray) -> np.ndarray:
        probability = self.intensity_profile[:, self.cursor, :] * np.exp(-self.fill_exponent * depths)
        self.last_probability = np.clip(probability, 0.0, 1.0)
        out = self.uniform[:, self.cursor, :] < self.last_probability
        self.cursor += 1
        return out


class ProfileMidprice(BrownianMotionMidpriceModel):
    def __init__(self, tapes: RegimeTapes, execution: ExecutionConfig, regime: RegimeConfig, horizon: int):
        self.tapes = tapes
        self.execution = execution
        self.regime = regime
        self.cursor = 0
        super().__init__(
            drift=0.0,
            volatility=max(regime.base_volatility, regime.burst_volatility),
            initial_price=execution.initial_price,
            terminal_time=float(horizon),
            step_size=1.0,
            num_trajectories=tapes.price_normal.shape[0],
            seed=0,
        )

    def reset(self):
        super().reset()
        self.cursor = 0

    def update(self, arrivals, fills, actions, state=None):
        index = self.cursor
        maker_inventory_delta = (
            self.execution.order_size * np.sum(arrivals * fills * np.array([1.0, -1.0]), axis=1)
        )
        diffusion = self.tapes.volatility[:, index] * self.tapes.price_normal[:, index, 0]
        jumps = (
            (self.tapes.jump_uniform[:, index, 0] < self.tapes.jump_probability[:, index])
            * self.regime.jump_scale
            * self.tapes.jump_normal[:, index, 0]
        )
        toxic_move = -self.tapes.adverse_strength[:, index] * maker_inventory_delta
        self.current_state[:, 0] += (
            diffusion + self.tapes.latent_drift[:, index] + jumps + toxic_move
        )
        self.cursor += 1
        return self.current_state


class AlignedLimitOrderDynamics(LimitOrderModelDynamics):
    def __init__(self, *, midprice_model, arrival_model, fill_probability_model, tapes, execution):
        self.tapes = tapes
        self.execution = execution
        self.step_index = 0
        self.last_arrivals = np.zeros((len(tapes.arrival_uniform), 2), dtype=bool)
        self.last_fills = np.zeros_like(self.last_arrivals)
        self.last_market_quantity = np.zeros(len(tapes.arrival_uniform), dtype=np.float64)
        self.last_market_half_spread = np.zeros(len(tapes.arrival_uniform), dtype=np.float64)
        super().__init__(
            midprice_model=midprice_model,
            arrival_model=arrival_model,
            fill_probability_model=fill_probability_model,
            num_trajectories=len(tapes.arrival_uniform),
            seed=0,
        )

    def get_arrivals_and_fills(self, action: np.ndarray):
        arrivals, fills = super().get_arrivals_and_fills(action)
        inventory = self.state[:, INVENTORY_INDEX]
        forced = np.abs(inventory) >= self.execution.inventory_threshold
        fills[forced, :] = False
        arrivals[forced, :] = False
        projected_bid = inventory + self.execution.order_size
        projected_ask = inventory - self.execution.order_size
        fills[:, 0] &= projected_bid <= self.execution.hard_inventory_limit
        fills[:, 1] &= projected_ask >= -self.execution.hard_inventory_limit
        self.last_arrivals = arrivals.copy()
        self.last_fills = fills.copy()
        self.last_market_quantity = np.where(
            forced,
            -np.sign(inventory) * np.minimum(self.execution.order_size, np.abs(inventory)),
            0.0,
        )
        self.last_market_half_spread = self.tapes.half_spread[:, self.step_index]
        return arrivals, fills

    def update_state(self, arrivals: np.ndarray, fills: np.ndarray, action: np.ndarray):
        price = self.midprice[:, 0]
        maker_delta = self.execution.order_size * np.sum(
            arrivals * fills * np.array([1.0, -1.0]), axis=1
        )
        maker_cash = self.execution.order_size * np.sum(
            self.fill_multiplier * arrivals * fills * (self.midprice + action[:, :2] * self.fill_multiplier),
            axis=1,
        )
        market_quantity = self.last_market_quantity
        market_cash = -market_quantity * (price + np.sign(market_quantity) * self.last_market_half_spread)
        self.state[:, INVENTORY_INDEX] += maker_delta + market_quantity
        self.state[:, CASH_INDEX] += maker_cash + market_cash
        self.step_index += 1


def build_aligned_environment(
    horizon: int, seeds: Sequence[int], config: AlignedExperimentConfig
) -> tuple[TradingEnvironment, RegimeTapes]:
    seed_tuple = tuple(int(x) for x in seeds)
    tapes = _cached_tapes(seed_tuple, int(horizon), config.execution, config.regime)
    arrival = ProfileArrival(tapes.arrival_uniform, tapes.arrival_probability)
    fill = ProfileFill(tapes.fill_uniform, tapes.fill_intensity, config.execution.fill_exponent)
    midprice = ProfileMidprice(tapes, config.execution, config.regime, int(horizon))
    dynamics = AlignedLimitOrderDynamics(
        midprice_model=midprice,
        arrival_model=arrival,
        fill_probability_model=fill,
        tapes=tapes,
        execution=config.execution,
    )
    env = TradingEnvironment(
        terminal_time=float(horizon),
        n_steps=int(horizon),
        reward_function=PnL(),
        model_dynamics=dynamics,
        initial_inventory=0,
        max_inventory=int(config.execution.hard_inventory_limit),
        num_trajectories=len(seed_tuple),
        normalise_action_space=False,
        normalise_observation_space=False,
        normalise_rewards=False,
    )
    return env, tapes


@dataclass
class AlignedRolloutBatch:
    horizon: int
    seeds: tuple[int, ...]
    states: np.ndarray
    steps: np.ndarray
    raw_actions: np.ndarray
    effective_actions: np.ndarray
    market_actions: np.ndarray
    maker_arrivals: np.ndarray
    maker_fills: np.ndarray
    fill_probability: np.ndarray
    step_rewards: np.ndarray
    objective_statistic: np.ndarray
    terminal_outcome: np.ndarray
    gross_pnl: np.ndarray
    inventory_variance: np.ndarray
    mean_absolute_inventory: np.ndarray
    terminal_liquidation_cost: np.ndarray
    quote_skew: np.ndarray
    maker_fill_rate: np.ndarray
    spread_capture: np.ndarray
    maker_rebate: np.ndarray
    taker_fee: np.ndarray
    adverse_selection_cost: np.ndarray
    threshold_liquidation_count: np.ndarray
    action_support_violation_count: int
    lifecycle_violation_count: int

    def flat_transitions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.seeds)
        return (
            self.states[:, :-1, :].reshape(n * self.horizon, self.states.shape[-1]),
            self.effective_actions.reshape(n * self.horizon, 2),
            np.tile(np.arange(self.horizon, dtype=np.int64), n),
            np.repeat(self.objective_statistic, self.horizon),
        )

    def flat_td_transitions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.seeds)
        return (
            self.states[:, :-1, :].reshape(n * self.horizon, self.states.shape[-1]),
            self.effective_actions.reshape(n * self.horizon, 2),
            self.states[:, 1:, :].reshape(n * self.horizon, self.states.shape[-1]),
            np.tile(np.arange(self.horizon, dtype=np.int64), n),
            self.step_rewards.reshape(n * self.horizon),
        )

    def summary(self, gamma: float) -> dict[str, float]:
        x = self.objective_statistic
        return {
            "mean_variance_objective": float(np.mean(x) - 0.5 * gamma * np.var(x)),
            "cost_aware_pnl": float(np.mean(self.terminal_outcome)),
            "inventory_variance": float(np.mean(self.inventory_variance)),
            "mean_absolute_inventory": float(np.mean(self.mean_absolute_inventory)),
            "terminal_liquidation_cost": float(np.mean(self.terminal_liquidation_cost)),
            "quote_skew": float(np.mean(self.quote_skew)),
            "maker_fill_rate": float(np.mean(self.maker_fill_rate)),
            "spread_capture": float(np.mean(self.spread_capture)),
            "maker_rebate": float(np.mean(self.maker_rebate)),
            "taker_fee": float(np.mean(self.taker_fee)),
            "adverse_selection_cost": float(np.mean(self.adverse_selection_cost)),
            "threshold_liquidation_count": float(np.mean(self.threshold_liquidation_count)),
        }


def rollout_aligned_policy(
    policy: AlignedPolicy,
    *,
    horizon: int,
    seeds: Sequence[int],
    config: AlignedExperimentConfig,
    exploration_rng: np.random.Generator | None = None,
    exploration_std: float = 0.0,
) -> AlignedRolloutBatch:
    seed_tuple = tuple(int(x) for x in seeds)
    env, tapes = build_aligned_environment(horizon, seed_tuple, config)
    dynamics: AlignedLimitOrderDynamics = env.model_dynamics
    n = len(seed_tuple)
    state_dim = int(env.observation_space.shape[0])
    states = np.zeros((n, horizon + 1, state_dim), dtype=np.float64)
    raw_actions = np.zeros((n, horizon, 2), dtype=np.float64)
    effective_actions = np.zeros_like(raw_actions)
    market_actions = np.zeros((n, horizon), dtype=np.float64)
    maker_arrival_path = np.zeros((n, horizon, 2), dtype=bool)
    maker_fill_path = np.zeros((n, horizon, 2), dtype=bool)
    fill_probability_path = np.zeros((n, horizon, 2), dtype=np.float64)
    step_rewards = np.zeros((n, horizon), dtype=np.float64)
    inventory_paths = np.zeros((n, horizon + 1), dtype=np.float64)
    maker_notional = np.zeros(n)
    maker_fills = np.zeros(n)
    arrivals_total = np.zeros(n)
    spread_capture = np.zeros(n)
    adverse_selection = np.zeros(n)
    threshold_count = np.zeros(n)
    support_violations = 0
    lifecycle_violations = 0
    state = np.asarray(env.reset(), dtype=np.float64)
    dynamics.step_index = 0
    states[:, 0, :] = state
    inventory_paths[:, 0] = state[:, INVENTORY_INDEX]
    max_depth = float(dynamics.max_depth)

    for step in range(horizon):
        raw = np.asarray(policy.act(state, step), dtype=np.float64).reshape(n, 2)
        if exploration_rng is not None and exploration_std > 0:
            raw += exploration_rng.normal(0.0, exploration_std, size=raw.shape)
        support_violations += int(np.count_nonzero(~np.isfinite(raw)))
        raw = np.nan_to_num(raw, nan=max_depth, posinf=max_depth, neginf=0.0)
        effective = np.clip(raw, 0.0, max_depth)
        forced = np.abs(state[:, INVENTORY_INDEX]) >= config.execution.inventory_threshold
        effective[forced, :] = max_depth
        mid_before = state[:, PRICE_INDEX].copy()
        wealth_before = (
            state[:, CASH_INDEX]
            + state[:, INVENTORY_INDEX] * state[:, PRICE_INDEX]
        )
        next_state, _reward, _done, _info = env.step(effective)
        next_state = np.asarray(next_state, dtype=np.float64)
        executed = dynamics.last_arrivals & dynamics.last_fills
        maker_arrival_path[:, step, :] = dynamics.last_arrivals
        maker_fill_path[:, step, :] = dynamics.last_fills
        fill_probability_path[:, step, :] = dynamics.fill_probability_model.last_probability
        maker_delta = config.execution.order_size * np.sum(
            executed * np.array([1.0, -1.0]), axis=1
        )
        execution_prices = mid_before[:, None] + np.array([-1.0, 1.0]) * effective
        step_maker_notional = config.execution.order_size * np.sum(
            np.abs(execution_prices) * executed, axis=1
        )
        maker_notional += step_maker_notional
        maker_fills += np.sum(executed, axis=1)
        arrivals_total += np.sum(dynamics.last_arrivals, axis=1)
        spread_capture += config.execution.order_size * np.sum(effective * executed, axis=1)
        adverse_selection += -maker_delta * (next_state[:, PRICE_INDEX] - mid_before)
        market_actions[:, step] = dynamics.last_market_quantity
        threshold_count += (dynamics.last_market_quantity != 0.0)
        lifecycle_violations += int(np.count_nonzero(forced[:, None] & executed))
        raw_actions[:, step, :] = raw
        effective_actions[:, step, :] = effective
        states[:, step + 1, :] = next_state
        inventory_paths[:, step + 1] = next_state[:, INVENTORY_INDEX]
        wealth_after = (
            next_state[:, CASH_INDEX]
            + next_state[:, INVENTORY_INDEX] * next_state[:, PRICE_INDEX]
        )
        step_value = (
            wealth_after
            - wealth_before
            + config.execution.maker_rebate_rate * step_maker_notional
        ) * config.execution.monetary_unit_scale
        step_value -= (
            config.execution.inventory_carry_penalty
            * next_state[:, INVENTORY_INDEX] ** 2
            / (horizon + 1.0)
        )
        if step == horizon - 1:
            final_half_spread = tapes.half_spread[:, -1]
            final_taker_fee = (
                config.execution.transaction_fee_rate
                * np.abs(next_state[:, INVENTORY_INDEX])
                * next_state[:, PRICE_INDEX]
            )
            step_value -= (
                np.abs(next_state[:, INVENTORY_INDEX]) * final_half_spread
                + final_taker_fee
            ) * config.execution.monetary_unit_scale
        step_rewards[:, step] = step_value * config.execution.reward_scale
        state = next_state

    final_cash = states[:, -1, CASH_INDEX]
    final_inventory = states[:, -1, INVENTORY_INDEX]
    final_mid = states[:, -1, PRICE_INDEX]
    gross_pnl_dollars = final_cash + final_inventory * final_mid
    maker_rebate_dollars = config.execution.maker_rebate_rate * maker_notional
    final_half_spread = tapes.half_spread[:, -1]
    taker_fee_dollars = config.execution.transaction_fee_rate * np.abs(final_inventory) * final_mid
    liquidation_dollars = np.abs(final_inventory) * final_half_spread + taker_fee_dollars
    terminal_dollars = gross_pnl_dollars + maker_rebate_dollars - liquidation_dollars
    scale = config.execution.monetary_unit_scale
    terminal_outcome = terminal_dollars * scale
    inventory_carry_cost = (
        config.execution.inventory_carry_penalty
        * np.mean(inventory_paths * inventory_paths, axis=1)
    )
    objective_statistic = (
        terminal_outcome - inventory_carry_cost
    ) * config.execution.reward_scale
    fill_rate = np.divide(maker_fills, arrivals_total, out=np.zeros_like(maker_fills), where=arrivals_total > 0)
    return AlignedRolloutBatch(
        horizon=horizon,
        seeds=seed_tuple,
        states=states,
        steps=np.broadcast_to(np.arange(horizon), (n, horizon)).copy(),
        raw_actions=raw_actions,
        effective_actions=effective_actions,
        market_actions=market_actions,
        maker_arrivals=maker_arrival_path,
        maker_fills=maker_fill_path,
        fill_probability=fill_probability_path,
        step_rewards=step_rewards,
        objective_statistic=objective_statistic,
        terminal_outcome=terminal_outcome,
        gross_pnl=gross_pnl_dollars * scale,
        inventory_variance=np.var(inventory_paths, axis=1),
        mean_absolute_inventory=np.mean(np.abs(inventory_paths), axis=1),
        terminal_liquidation_cost=liquidation_dollars * scale,
        quote_skew=np.mean(effective_actions[:, :, 1] - effective_actions[:, :, 0], axis=1),
        maker_fill_rate=fill_rate,
        spread_capture=spread_capture * scale,
        maker_rebate=maker_rebate_dollars * scale,
        taker_fee=taker_fee_dollars * scale,
        adverse_selection_cost=adverse_selection * scale,
        threshold_liquidation_count=threshold_count,
        action_support_violation_count=support_violations,
        lifecycle_violation_count=lifecycle_violations,
    )
