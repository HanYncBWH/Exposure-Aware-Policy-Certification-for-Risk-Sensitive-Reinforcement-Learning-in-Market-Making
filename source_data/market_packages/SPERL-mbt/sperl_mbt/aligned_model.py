from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .aligned_config import AlignedExperimentConfig
from .aligned_environment import INVENTORY_INDEX, PRICE_INDEX, regime_profile


POLICY_FEATURE_COUNT = 15
CRITIC_FEATURE_COUNT = 30


def project_inventory_odd_features(theta: np.ndarray) -> np.ndarray:
    values = np.asarray(theta, dtype=np.float64).copy()
    for feature in (1, 3, 8):
        skew = np.maximum(0.0, 0.5 * (values[:, feature, 0] - values[:, feature, 1]))
        values[:, feature, 0] = skew
        values[:, feature, 1] = -skew
    return values


def maximum_depth(config: AlignedExperimentConfig) -> float:
    return float(-np.log(0.01) / config.execution.fill_exponent)


def _profile_values(steps: np.ndarray, horizon: int, config: AlignedExperimentConfig):
    profile = regime_profile(horizon, config.execution, config.regime)
    indices = np.clip(np.asarray(steps, dtype=np.int64), 0, horizon - 1)
    return profile, indices


def aligned_state_features(
    states: np.ndarray, steps: np.ndarray, horizon: int, config: AlignedExperimentConfig
) -> np.ndarray:
    values = np.asarray(states, dtype=np.float64)
    profile, indices = _profile_values(steps, horizon, config)
    inventory = np.clip(values[:, INVENTORY_INDEX] / config.execution.inventory_scale, -3.0, 3.0)
    remaining = 1.0 - (indices.astype(np.float64) + 0.5) / float(horizon)
    price_scale = max(config.regime.burst_volatility * np.sqrt(float(horizon)), 1.0e-6)
    price = np.clip((values[:, PRICE_INDEX] - config.execution.initial_price) / price_scale, -5.0, 5.0)
    imbalance = profile["imbalance"][indices]
    volatility = profile["volatility"][indices] / max(config.regime.burst_volatility, 1.0e-9)
    liquidity = profile["liquidity"][indices]
    toxicity = profile["adverse_strength"][indices] / max(config.regime.adverse_selection_strength, 1.0e-9)
    phase = (indices.astype(np.float64) + 0.5) / float(horizon)
    return np.column_stack(
        (
            np.ones(len(values)),
            inventory,
            inventory * inventory,
            inventory * inventory * inventory,
            remaining,
            remaining * remaining,
            price,
            price * price,
            inventory * remaining,
            np.sin(2.0 * np.pi * phase),
            np.cos(2.0 * np.pi * phase),
            imbalance,
            volatility,
            liquidity,
            toxicity,
        )
    )


class FixedAlignedPolicy:
    def __init__(self, config: AlignedExperimentConfig):
        self.depth = 1.0 / config.execution.fill_exponent

    def act(self, states: np.ndarray, step: int) -> np.ndarray:
        return np.full((len(states), 2), self.depth, dtype=np.float64)


class HeuristicAlignedPolicy:
    def __init__(self, config: AlignedExperimentConfig):
        self.config = config
        self.base = 1.0 / config.execution.fill_exponent
        self.strength = 0.55 * self.base

    def act(self, states: np.ndarray, step: int) -> np.ndarray:
        inventory = np.clip(states[:, INVENTORY_INDEX] / self.config.execution.inventory_scale, -2.0, 2.0)
        return np.column_stack((self.base + self.strength * inventory, self.base - self.strength * inventory))


class AvellanedaStoikovAlignedPolicy:
    def __init__(self, horizon: int, gamma: float, config: AlignedExperimentConfig):
        self.horizon = horizon
        self.gamma = 0.035 * gamma
        self.config = config

    def act(self, states: np.ndarray, step: int) -> np.ndarray:
        inventory = states[:, INVENTORY_INDEX]
        remaining = max(0.0, 1.0 - step / float(self.horizon))
        volatility = regime_profile(self.horizon, self.config.execution, self.config.regime)["volatility"][step]
        k = self.config.execution.fill_exponent
        if self.gamma <= 1e-15:
            half = np.full(len(states), 1.0 / k)
        else:
            spread = self.gamma * volatility**2 * self.horizon * remaining + 2.0 / self.gamma * np.log1p(self.gamma / k)
            half = np.full(len(states), 0.5 * spread)
        skew = inventory * self.gamma * volatility**2 * self.horizon * remaining
        return np.column_stack((half + skew, half - skew))


class TimeDependentQuotePolicy:
    def __init__(self, theta: np.ndarray, horizon: int, config: AlignedExperimentConfig):
        values = np.asarray(theta, dtype=np.float64)
        expected = (int(horizon), POLICY_FEATURE_COUNT, 2)
        if values.shape != expected:
            raise ValueError(f"theta must have shape {expected}, got {values.shape}")
        self.theta = values.copy()
        self.horizon = int(horizon)
        self.config = config

    @classmethod
    def initialize(cls, policy_seed: int, horizon: int, config: AlignedExperimentConfig):
        rng = np.random.default_rng(np.random.SeedSequence([5101, int(policy_seed), int(horizon)]))
        theta = rng.normal(
            0.0,
            config.training.initial_policy_noise_scale,
            size=(horizon, POLICY_FEATURE_COUNT, 2),
        )
        adverse = regime_profile(horizon, config.execution, config.regime)["adverse_strength"]
        risk_neutral_depth = 1.0 / config.execution.fill_exponent + config.execution.order_size * adverse
        risk_neutral_depth = np.minimum(risk_neutral_depth, 0.82 * maximum_depth(config))
        theta[:, 0, :] += risk_neutral_depth[:, None]
        theta[:, 1, 0] += (
            config.training.initial_inventory_skew_scale
            / config.execution.fill_exponent
        )
        theta[:, 1, 1] -= (
            config.training.initial_inventory_skew_scale
            / config.execution.fill_exponent
        )
        if config.training.inventory_odd_feature_projection:
            theta = project_inventory_odd_features(theta)
        return cls(theta, horizon, config)

    def features(self, states: np.ndarray, steps: np.ndarray) -> np.ndarray:
        return aligned_state_features(states, steps, self.horizon, self.config)

    def raw_action_steps(self, states: np.ndarray, steps: np.ndarray) -> np.ndarray:
        indices = np.asarray(steps, dtype=np.int64)
        features = self.features(states, indices)
        return np.einsum("nf,nfd->nd", features, self.theta[indices])

    def raw_action(self, states: np.ndarray, step: int) -> np.ndarray:
        steps = np.full(len(states), int(step), dtype=np.int64)
        return self.raw_action_steps(states, steps)

    def act_steps(self, states: np.ndarray, steps: np.ndarray) -> np.ndarray:
        return np.clip(self.raw_action_steps(states, steps), 0.0, maximum_depth(self.config))

    def act(self, states: np.ndarray, step: int) -> np.ndarray:
        return np.clip(self.raw_action(states, step), 0.0, maximum_depth(self.config))

    def signature(self) -> str:
        digest = hashlib.sha256(np.ascontiguousarray(self.theta, dtype="<f8").tobytes())
        digest.update(str(self.horizon).encode("ascii"))
        digest.update(self.config.regime.name.encode("ascii"))
        return digest.hexdigest()


def actions_for_steps(policy, states: np.ndarray, steps: np.ndarray) -> np.ndarray:
    if hasattr(policy, "act_steps"):
        return policy.act_steps(states, steps)
    output = np.empty((len(states), 2), dtype=np.float64)
    for step in np.unique(steps):
        mask = np.asarray(steps) == step
        output[mask] = policy.act(states[mask], int(step))
    return output


def aligned_critic_features(
    states: np.ndarray,
    actions: np.ndarray,
    steps: np.ndarray,
    horizon: int,
    config: AlignedExperimentConfig,
) -> np.ndarray:
    sf = aligned_state_features(states, steps, horizon, config)
    scaled = np.asarray(actions, dtype=np.float64) / maximum_depth(config)
    a0, a1 = scaled[:, 0], scaled[:, 1]
    inv, remaining, imbalance, liquidity, toxicity = sf[:, 1], sf[:, 4], sf[:, 11], sf[:, 13], sf[:, 14]
    return np.column_stack(
        (
            sf,
            a0,
            a1,
            a0 * a0,
            a1 * a1,
            a0 * a1,
            inv * a0,
            inv * a1,
            imbalance * a0,
            imbalance * a1,
            toxicity * a0,
            toxicity * a1,
            liquidity * a0,
            liquidity * a1,
            remaining * a0,
            remaining * a1,
        )
    )


def _ridge_fit(matrix: np.ndarray, target: np.ndarray, ridge_lambda: float) -> np.ndarray:
    x = np.asarray(matrix, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    penalty = ridge_lambda * np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    try:
        return np.linalg.solve(x.T @ x + penalty, x.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(x.T @ x + penalty, x.T @ y, rcond=None)[0]


def _stagewise_ridge_fit(
    matrix: np.ndarray,
    target: np.ndarray,
    steps: np.ndarray,
    horizon: int,
    ridge_lambda: float,
) -> np.ndarray:
    x = np.asarray(matrix, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    indices = np.asarray(steps, dtype=np.int64)
    feature_count = x.shape[1]
    gram = np.zeros((horizon, feature_count, feature_count), dtype=np.float64)
    rhs = np.zeros((horizon, feature_count), dtype=np.float64)
    for step in range(horizon):
        mask = indices == step
        stage = x[mask]
        gram[step] = stage.T @ stage
        rhs[step] = stage.T @ y[mask]
    penalty = ridge_lambda * np.eye(feature_count, dtype=np.float64)
    penalty[0, 0] = 0.0
    try:
        return np.linalg.solve(gram + penalty[None, :, :], rhs[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        return np.stack(
            [_ridge_fit(x[indices == step], y[indices == step], ridge_lambda) for step in range(horizon)]
        )


@dataclass
class AlignedCriticBundle:
    f_coefficients: np.ndarray
    g_coefficients: np.ndarray
    horizon: int
    config: AlignedExperimentConfig

    def _predict(self, coefficients, states, actions, steps):
        features = aligned_critic_features(states, actions, steps, self.horizon, self.config)
        values = np.asarray(coefficients, dtype=np.float64)
        if values.ndim == 1:
            return features @ values
        return np.einsum("nf,nf->n", features, values[np.asarray(steps, dtype=np.int64)])

    def predict_f(self, states, actions, steps):
        return self._predict(self.f_coefficients, states, actions, steps)

    def predict_g(self, states, actions, steps):
        return self._predict(self.g_coefficients, states, actions, steps)

    def q_value(self, mode, gamma, states, actions, steps):
        g = self.predict_g(states, actions, steps)
        if mode == "matched_ac":
            return g
        f = self.predict_f(states, actions, steps)
        if mode == "sperl_f_only":
            return f
        if mode == "full_sperl":
            return f + 0.5 * gamma * g * g
        raise ValueError(mode)

    def _action_gradient(self, coefficients, states, actions, steps):
        sf = aligned_state_features(states, steps, self.horizon, self.config)
        scaled = actions / maximum_depth(self.config)
        n = POLICY_FEATURE_COUNT
        a0, a1 = scaled[:, 0], scaled[:, 1]
        inv, remaining, imbalance, liquidity, toxicity = sf[:, 1], sf[:, 4], sf[:, 11], sf[:, 13], sf[:, 14]
        values = np.asarray(coefficients, dtype=np.float64)
        selected = values if values.ndim == 1 else values[np.asarray(steps, dtype=np.int64)]
        coefficient = lambda index: selected[index] if selected.ndim == 1 else selected[:, index]
        out = np.empty_like(actions)
        out[:, 0] = (
            coefficient(n) + 2 * coefficient(n + 2) * a0 + coefficient(n + 4) * a1
            + coefficient(n + 5) * inv + coefficient(n + 7) * imbalance
            + coefficient(n + 9) * toxicity + coefficient(n + 11) * liquidity
            + coefficient(n + 13) * remaining
        ) / maximum_depth(self.config)
        out[:, 1] = (
            coefficient(n + 1) + 2 * coefficient(n + 3) * a1 + coefficient(n + 4) * a0
            + coefficient(n + 6) * inv + coefficient(n + 8) * imbalance
            + coefficient(n + 10) * toxicity + coefficient(n + 12) * liquidity
            + coefficient(n + 14) * remaining
        ) / maximum_depth(self.config)
        return out

    def policy_action_gradient(self, mode, gamma, states, actions, steps):
        grad_g = self._action_gradient(self.g_coefficients, states, actions, steps)
        if mode == "matched_ac":
            return grad_g
        grad_f = self._action_gradient(self.f_coefficients, states, actions, steps)
        if mode == "sperl_f_only":
            return grad_f
        g = self.predict_g(states, actions, steps)
        return grad_f + gamma * g[:, None] * grad_g

    @property
    def coefficient_maximum(self):
        return float(max(np.max(np.abs(self.f_coefficients)), np.max(np.abs(self.g_coefficients))))


def fit_aligned_critics(states, actions, steps, outcomes, *, horizon, gamma, config):
    matrix = aligned_critic_features(states, actions, steps, horizon, config)
    x = np.asarray(outcomes, dtype=np.float64)
    f = x - 0.5 * gamma * x * x
    fitter = _stagewise_ridge_fit if config.training.time_dependent_critic else _ridge_fit
    fit_arguments = (
        (steps, horizon, config.training.ridge_lambda)
        if config.training.time_dependent_critic
        else (config.training.ridge_lambda,)
    )
    return AlignedCriticBundle(
        f_coefficients=fitter(matrix, f, *fit_arguments),
        g_coefficients=fitter(matrix, x, *fit_arguments),
        horizon=horizon,
        config=config,
    )


def fit_aligned_critic_stage(
    states,
    actions,
    target_f,
    target_g,
    *,
    step,
    horizon,
    config,
):
    steps = np.full(len(states), int(step), dtype=np.int64)
    matrix = aligned_critic_features(states, actions, steps, horizon, config)
    return (
        _ridge_fit(matrix, np.asarray(target_f, dtype=np.float64), config.training.ridge_lambda),
        _ridge_fit(matrix, np.asarray(target_g, dtype=np.float64), config.training.ridge_lambda),
    )


def aligned_policy_residuals(policy, critic, *, mode, gamma, states, steps, local):
    current = actions_for_steps(policy, states, steps)
    scale = maximum_depth(critic.config) * (0.04 if local else 0.18)
    deltas = np.array(
        [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]],
        dtype=np.float64,
    )
    candidates = np.clip(current[:, None, :] + scale * deltas[None, :, :], 0, maximum_depth(critic.config))
    repeated_states = np.repeat(states, len(deltas), axis=0)
    repeated_steps = np.repeat(steps, len(deltas))
    q = critic.q_value(mode, gamma, repeated_states, candidates.reshape(-1, 2), repeated_steps).reshape(len(states), -1)
    return np.maximum(0.0, np.max(q, axis=1) - critic.q_value(mode, gamma, states, current, steps))


def aligned_baseline_policy(method, *, horizon, gamma, config):
    if method == "fixed":
        return FixedAlignedPolicy(config)
    if method == "heuristic":
        return HeuristicAlignedPolicy(config)
    if method == "avellaneda_stoikov":
        return AvellanedaStoikovAlignedPolicy(horizon, gamma, config)
    raise ValueError(method)
