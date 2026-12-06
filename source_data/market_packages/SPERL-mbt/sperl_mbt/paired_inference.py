from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


ESTIMATORS = {
    "arithmetic_mean",
    "within_policy_mean_variance",
    "pooled_mean_variance",
}


def metric_estimate(values: np.ndarray, gamma: float, estimator: str) -> float:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Metric matrix must be finite and two-dimensional")
    if estimator == "arithmetic_mean":
        return float(matrix.mean())
    if estimator == "within_policy_mean_variance":
        return float(np.mean(matrix.mean(axis=1) - 0.5 * gamma * matrix.var(axis=1)))
    if estimator == "pooled_mean_variance":
        return float(matrix.mean() - 0.5 * gamma * matrix.var())
    raise ValueError(f"Unknown estimator: {estimator}")


def scenario_contributions(
    values: np.ndarray, gamma: float, estimator: str
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if estimator == "arithmetic_mean":
        return matrix.mean(axis=0)
    if estimator == "within_policy_mean_variance":
        means = matrix.mean(axis=1, keepdims=True)
        contributions = (
            matrix
            - 0.5 * gamma * matrix * matrix
            + gamma * means * matrix
            - 0.5 * gamma * means * means
        )
        return contributions.mean(axis=0)
    if estimator == "pooled_mean_variance":
        mean = float(matrix.mean())
        contributions = (
            matrix
            - 0.5 * gamma * matrix * matrix
            + gamma * mean * matrix
            - 0.5 * gamma * mean * mean
        )
        return contributions.mean(axis=0)
    raise ValueError(f"Unknown estimator: {estimator}")


def paired_sign_flip_contributions(
    lhs: np.ndarray, rhs: np.ndarray, gamma: float, estimator: str
) -> np.ndarray:
    left = np.asarray(lhs, dtype=np.float64)
    right = np.asarray(rhs, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("Paired matrices must have identical shapes")
    difference = left - right
    if estimator == "arithmetic_mean":
        return difference.mean(axis=0)
    square_difference = left * left - right * right
    if estimator == "within_policy_mean_variance":
        midpoint = 0.5 * (left.mean(axis=1) + right.mean(axis=1))
        return (
            difference
            - 0.5 * gamma * square_difference
            + gamma * midpoint[:, None] * difference
        ).mean(axis=0)
    if estimator == "pooled_mean_variance":
        midpoint = 0.5 * (float(left.mean()) + float(right.mean()))
        return (
            difference
            - 0.5 * gamma * square_difference
            + gamma * midpoint * difference
        ).mean(axis=0)
    raise ValueError(f"Unknown estimator: {estimator}")


def exact_sign_flip_p(values: np.ndarray) -> float:
    scores = np.asarray(values, dtype=np.float64)
    n = int(scores.size)
    if not 1 <= n <= 20 or not np.isfinite(scores).all():
        raise ValueError("Exact sign-flip inference requires 1-20 finite clusters")
    threshold = abs(float(scores.sum()))
    tolerance = np.finfo(float).eps * max(1.0, float(np.abs(scores).sum())) * 64.0
    if threshold <= tolerance:
        return 1.0
    assignments = np.arange(1 << n, dtype=np.uint64)[:, None]
    bits = np.arange(n, dtype=np.uint64)
    signs = (((assignments >> bits) & 1).astype(np.int8) * 2 - 1)
    return float(np.mean(np.abs(signs @ scores) >= threshold - tolerance))


def paired_summary(
    lhs: np.ndarray,
    rhs: np.ndarray,
    *,
    gamma: float,
    estimator: str,
    direction: str,
    zero_tolerance: float = 1.0e-12,
) -> dict[str, float | int]:
    if estimator not in ESTIMATORS:
        raise ValueError(f"Unknown estimator: {estimator}")
    if direction not in {"maximize", "minimize"}:
        raise ValueError("direction must be maximize or minimize")
    left = np.asarray(lhs, dtype=np.float64)
    right = np.asarray(rhs, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("Paired matrices must be equally shaped policy-by-scenario matrices")
    point = metric_estimate(left, gamma, estimator) - metric_estimate(
        right, gamma, estimator
    )
    influence = scenario_contributions(left, gamma, estimator) - scenario_contributions(
        right, gamma, estimator
    )
    sign_flip = paired_sign_flip_contributions(left, right, gamma, estimator)
    if not np.isclose(influence.mean(), point, rtol=1.0e-10, atol=1.0e-12):
        raise ValueError("Scenario influence does not reproduce the paired point estimate")
    if not np.isclose(sign_flip.mean(), point, rtol=1.0e-10, atol=1.0e-12):
        raise ValueError("Sign-flip scores do not reproduce the paired point estimate")
    n = int(influence.size)
    if n < 2:
        raise ValueError("At least two scenario clusters are required")
    mean = float(influence.mean())
    sd = float(influence.std(ddof=1))
    half = 0.0 if sd == 0.0 else float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    sign = 1.0 if direction == "maximize" else -1.0
    benefit = sign * influence
    benefit_mean = float(benefit.mean())
    benefit_sd = float(benefit.std(ddof=1))
    if benefit_sd == 0.0:
        dz = 0.0 if abs(benefit_mean) <= zero_tolerance else math.copysign(
            math.inf, benefit_mean
        )
    else:
        dz = benefit_mean / benefit_sd
    wins = int(np.count_nonzero(benefit > zero_tolerance))
    losses = int(np.count_nonzero(benefit < -zero_tolerance))
    ties = n - wins - losses
    return {
        "pair_count": n,
        "paired_mean_difference": point,
        "ci95_lower": mean - half,
        "ci95_upper": mean + half,
        "p_value": exact_sign_flip_p(sign_flip),
        "cohens_dz": float(dz),
        "win_rate": float((wins + 0.5 * ties) / n),
    }


def paired_matrices(
    frame: pd.DataFrame,
    *,
    lhs_method: str,
    rhs_method: str,
    value_column: str,
) -> tuple[np.ndarray, np.ndarray]:
    keys = ["policy_seed", "scenario_seed"]
    left = frame[frame["method"] == lhs_method].pivot(
        index="policy_seed", columns="scenario_seed", values=value_column
    ).sort_index().sort_index(axis=1)
    right = frame[frame["method"] == rhs_method].pivot(
        index="policy_seed", columns="scenario_seed", values=value_column
    ).sort_index().sort_index(axis=1)
    if not left.index.equals(right.index) or not left.columns.equals(right.columns):
        raise ValueError("Methods do not share a complete policy/scenario paired grid")
    if left.isna().any().any() or right.isna().any().any():
        raise ValueError("Paired policy/scenario grid contains missing cells")
    return left.to_numpy(float), right.to_numpy(float)
