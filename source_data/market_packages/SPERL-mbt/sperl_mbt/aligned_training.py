from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .aligned_config import AlignedExperimentConfig
from .aligned_environment import rollout_aligned_policy
from .aligned_model import (
    AlignedCriticBundle,
    CRITIC_FEATURE_COUNT,
    TimeDependentQuotePolicy,
    aligned_policy_residuals,
    fit_aligned_critic_stage,
    maximum_depth,
    project_inventory_odd_features,
)


@dataclass
class AlignedCheckpoint:
    iteration: int
    theta: np.ndarray
    critic: AlignedCriticBundle
    policy_signature: str
    actor_update_norm: float
    projection_loss: float
    critic_coefficient_maximum: float
    td_residual_p50: float
    td_residual_p95: float
    td_residual_max: float
    executable_residual_p95: float
    local_residual_p95: float
    nan_inf_count: int
    action_support_violation_count: int
    lifecycle_violation_count: int

    def policy(self, horizon: int, config: AlignedExperimentConfig):
        return TimeDependentQuotePolicy(self.theta, horizon, config)


def _actor_training_objective(batch, method: str, gamma: float) -> float:
    values = np.asarray(batch.objective_statistic, dtype=np.float64)
    if method == "matched_ac":
        return float(np.mean(values))
    if method == "sperl_f_only":
        return float(np.mean(values - 0.5 * gamma * values * values))
    if method == "full_sperl":
        return float(np.mean(values) - 0.5 * gamma * np.var(values))
    raise ValueError(method)


def _interpolate_theta(initial_theta: np.ndarray, horizon: int) -> np.ndarray:
    source = np.asarray(initial_theta, dtype=np.float64)
    if source.ndim != 3 or source.shape[2] != 2:
        raise ValueError("Initial theta must have shape (horizon, features, 2)")
    if source.shape[0] == int(horizon):
        return source.copy()
    source_time = (np.arange(source.shape[0], dtype=np.float64) + 0.5) / source.shape[0]
    target_time = (np.arange(int(horizon), dtype=np.float64) + 0.5) / float(horizon)
    target = np.empty((int(horizon), source.shape[1], 2), dtype=np.float64)
    for feature in range(source.shape[1]):
        for side in range(2):
            target[:, feature, side] = np.interp(
                target_time,
                source_time,
                source[:, feature, side],
                left=source[0, feature, side],
                right=source[-1, feature, side],
            )
    return target


def train_aligned_unit(*, method, gamma, horizon, policy_seed, config, initial_theta=None):
    config = config.for_horizon(horizon)
    if method not in config.learned_methods:
        raise ValueError(method)
    if initial_theta is None:
        policy = TimeDependentQuotePolicy.initialize(policy_seed, horizon, config)
    else:
        policy = TimeDependentQuotePolicy(
            _interpolate_theta(initial_theta, horizon), horizon, config
        )
    replay_states = np.empty((0, 4), dtype=np.float64)
    replay_actions = np.empty((0, 2), dtype=np.float64)
    replay_next_states = np.empty((0, 4), dtype=np.float64)
    replay_steps = np.empty((0,), dtype=np.int64)
    replay_rewards = np.empty((0,), dtype=np.float64)
    checkpoints = []
    rows = []
    max_depth = maximum_depth(config)
    horizon_ratio = config.training.actor_horizon_reference / float(horizon)
    effective_actor_learning_rate = (
        config.training.actor_learning_rate
        * horizon_ratio ** config.training.actor_horizon_exponent
    )
    actor_gradient_momentum = np.zeros_like(policy.theta)

    for iteration in range(config.iterations):
        exploration_rng = np.random.default_rng(
            np.random.SeedSequence([909, policy_seed, horizon, iteration])
        )
        rollout = rollout_aligned_policy(
            policy,
            horizon=horizon,
            seeds=config.train_scenario_seeds,
            config=config,
            exploration_rng=exploration_rng,
            exploration_std=config.training.exploration_depth_std,
        )
        states, actions, next_states, steps, rewards = rollout.flat_td_transitions()
        replay_states = np.concatenate((replay_states, states))
        replay_actions = np.concatenate((replay_actions, actions))
        replay_next_states = np.concatenate((replay_next_states, next_states))
        replay_steps = np.concatenate((replay_steps, steps))
        replay_rewards = np.concatenate((replay_rewards, rewards))
        if len(replay_rewards) > config.training.replay_max_transitions:
            keep = config.training.replay_max_transitions
            replay_states = replay_states[-keep:]
            replay_actions = replay_actions[-keep:]
            replay_next_states = replay_next_states[-keep:]
            replay_steps = replay_steps[-keep:]
            replay_rewards = replay_rewards[-keep:]

        f_coefficients = np.zeros(
            (horizon, CRITIC_FEATURE_COUNT), dtype=np.float64
        )
        g_coefficients = np.zeros_like(f_coefficients)
        target_f = np.zeros(len(replay_rewards), dtype=np.float64)
        target_g = np.zeros(len(replay_rewards), dtype=np.float64)
        old_theta = policy.theta.copy()

        for step in range(horizon - 1, -1, -1):
            mask = replay_steps == step
            stage_states = replay_states[mask]
            stage_actions = replay_actions[mask]
            stage_rewards = replay_rewards[mask]
            if step == horizon - 1:
                continuation_f = np.zeros(len(stage_rewards), dtype=np.float64)
                continuation_g = np.zeros(len(stage_rewards), dtype=np.float64)
            else:
                continuation_steps = np.full(
                    len(stage_rewards), step + 1, dtype=np.int64
                )
                continuation_actions = policy.act_steps(
                    replay_next_states[mask], continuation_steps
                )
                continuation_critic = AlignedCriticBundle(
                    f_coefficients, g_coefficients, horizon, config
                )
                continuation_f = continuation_critic.predict_f(
                    replay_next_states[mask],
                    continuation_actions,
                    continuation_steps,
                )
                continuation_g = continuation_critic.predict_g(
                    replay_next_states[mask],
                    continuation_actions,
                    continuation_steps,
                )
            stage_target_g = stage_rewards + continuation_g
            stage_target_f = (
                stage_rewards
                - 0.5 * gamma * stage_rewards * stage_rewards
                + continuation_f
                - gamma * stage_rewards * continuation_g
            )
            target_g[mask] = stage_target_g
            target_f[mask] = stage_target_f
            stage_f, stage_g = fit_aligned_critic_stage(
                stage_states,
                stage_actions,
                stage_target_f,
                stage_target_g,
                step=step,
                horizon=horizon,
                config=config,
            )
            f_coefficients[step] = stage_f
            g_coefficients[step] = stage_g
            critic = AlignedCriticBundle(
                f_coefficients, g_coefficients, horizon, config
            )
            stage_steps = np.full(len(stage_states), step, dtype=np.int64)
            policy_actions = policy.act_steps(stage_states, stage_steps)
            action_gradient = critic.policy_action_gradient(
                method,
                gamma,
                stage_states,
                policy_actions,
                stage_steps,
            )
            raw_actions = policy.raw_action_steps(stage_states, stage_steps)
            action_gradient *= (
                (raw_actions > 0.0) & (raw_actions < max_depth)
            ).astype(np.float64)
            features = policy.features(stage_states, stage_steps)
            theta_gradient = np.mean(
                features[:, :, None] * action_gradient[:, None, :], axis=0
            )
            momentum_beta = config.training.actor_gradient_momentum
            actor_gradient_momentum[step] = (
                momentum_beta * actor_gradient_momentum[step]
                + (1.0 - momentum_beta) * theta_gradient
            )
            theta_gradient = actor_gradient_momentum[step] / (
                1.0 - momentum_beta ** (iteration + 1)
            )
            gradient_norm = float(np.linalg.norm(theta_gradient))
            if gradient_norm > config.training.max_stage_actor_gradient_norm:
                theta_gradient *= (
                    config.training.max_stage_actor_gradient_norm
                    / gradient_norm
                )
            policy.theta[step] += effective_actor_learning_rate * theta_gradient

        if config.training.inventory_odd_feature_projection:
            policy.theta = project_inventory_odd_features(policy.theta)
        critic = AlignedCriticBundle(
            f_coefficients, g_coefficients, horizon, config
        )
        actor_update_norm = float(np.linalg.norm(policy.theta - old_theta))
        updated_raw = policy.raw_action_steps(replay_states, replay_steps)
        projection_loss = float(
            np.mean((updated_raw - np.clip(updated_raw, 0.0, max_depth)) ** 2)
        )
        predicted_f = critic.predict_f(replay_states, replay_actions, replay_steps)
        predicted_g = critic.predict_g(replay_states, replay_actions, replay_steps)
        if method == "matched_ac":
            fit_residual = np.abs(predicted_g - target_g)
        elif method == "sperl_f_only":
            fit_residual = np.abs(predicted_f - target_f)
        else:
            fit_residual = (
                np.abs(predicted_f - target_f)
                + 0.5 * gamma * np.abs(predicted_g - target_g)
            )
        stride = max(1, len(replay_states) // 2048)
        residual_states = replay_states[::stride][:2048]
        residual_steps = replay_steps[::stride][:2048]
        executable = aligned_policy_residuals(
            policy,
            critic,
            mode=method,
            gamma=gamma,
            states=residual_states,
            steps=residual_steps,
            local=False,
        )
        local = aligned_policy_residuals(
            policy,
            critic,
            mode=method,
            gamma=gamma,
            states=residual_states,
            steps=residual_steps,
            local=True,
        )
        numeric = np.concatenate(
            (
                policy.theta.ravel(),
                critic.f_coefficients.ravel(),
                critic.g_coefficients.ravel(),
            )
        )
        checkpoint = AlignedCheckpoint(
            iteration=iteration,
            theta=policy.theta.copy(),
            critic=critic,
            policy_signature=policy.signature(),
            actor_update_norm=actor_update_norm,
            projection_loss=projection_loss,
            critic_coefficient_maximum=critic.coefficient_maximum,
            td_residual_p50=float(np.quantile(fit_residual, 0.50)),
            td_residual_p95=float(np.quantile(fit_residual, 0.95)),
            td_residual_max=float(np.max(fit_residual)),
            executable_residual_p95=float(np.quantile(executable, 0.95)),
            local_residual_p95=float(np.quantile(local, 0.95)),
            nan_inf_count=int(np.count_nonzero(~np.isfinite(numeric))),
            action_support_violation_count=rollout.action_support_violation_count,
            lifecycle_violation_count=rollout.lifecycle_violation_count,
        )
        checkpoints.append(checkpoint)
        rows.append(
            {
                "regime": config.regime.name,
                "horizon": horizon,
                "gamma": gamma,
                "method": method,
                "policy_seed": policy_seed,
                "iteration": iteration,
                "replay_transition_count": len(replay_rewards),
                "policy_signature": checkpoint.policy_signature,
                "actor_update_norm": actor_update_norm,
                "effective_actor_learning_rate": effective_actor_learning_rate,
                "actor_training_objective": float(
                    _actor_training_objective(rollout, method, gamma)
                ),
                "projection_loss": projection_loss,
                "critic_coefficient_maximum": critic.coefficient_maximum,
                "td_residual_p50": checkpoint.td_residual_p50,
                "td_residual_p95": checkpoint.td_residual_p95,
                "td_residual_max": checkpoint.td_residual_max,
                "executable_residual_p95": checkpoint.executable_residual_p95,
                "local_residual_p95": checkpoint.local_residual_p95,
                "nan_inf_count": checkpoint.nan_inf_count,
                "action_support_violation_count": checkpoint.action_support_violation_count,
                "lifecycle_violation_count": checkpoint.lifecycle_violation_count,
            }
        )
    return checkpoints, rows
