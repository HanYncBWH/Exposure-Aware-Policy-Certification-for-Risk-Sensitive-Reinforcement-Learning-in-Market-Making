from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paired_inference import paired_matrices, paired_summary


GAMMAS = (0, 1, 2)
METHOD_ORDER = (
    "fixed",
    "heuristic",
    "avellaneda_stoikov",
    "matched_ac",
    "sperl_f_only",
    "full_sperl",
)
LEARNED_METHODS = ("matched_ac", "sperl_f_only", "full_sperl")
METHOD_LABELS = {
    "fixed": "Fixed",
    "heuristic": "Heuristic",
    "avellaneda_stoikov": "A-S",
    "matched_ac": "Matched AC",
    "sperl_f_only": "SPERL F-only",
    "full_sperl": "Full SPERL",
}
METHOD_COLORS = {
    "fixed": "#4C78A8",
    "heuristic": "#F58518",
    "avellaneda_stoikov": "#54A24B",
    "matched_ac": "#B279A2",
    "sperl_f_only": "#72B7B2",
    "full_sperl": "#E45756",
}

FIGURE_ORDER = (
    ("six_method_result_panel.png", "method_comparison", "objective,pnl,inventory,liquidation,action"),
    ("objective_mean_scenario_distribution.png", "scenario_distribution", "objective_mean"),
    ("action_1_distribution.png", "run_distribution", "action_1_share"),
    ("objective_mean_by_gamma.png", "gamma_profile", "objective_mean"),
    ("aggregate_objective_by_gamma.png", "gamma_profile", "aggregate_mean_variance_objective"),
    ("pnl_mean_by_gamma.png", "gamma_profile", "pnl_mean"),
    ("inventory_variance_by_gamma.png", "gamma_profile", "inventory_variance"),
    ("mean_abs_inventory_by_gamma.png", "gamma_profile", "mean_abs_inventory"),
    ("terminal_liquidation_cost_by_gamma.png", "gamma_profile", "terminal_liquidation_cost"),
    ("action_1_share_by_gamma.png", "gamma_profile", "action_1_share"),
    ("executable_residual_p95_by_gamma.png", "gamma_profile", "executable_rg_p95"),
    ("local_residual_p95_by_gamma.png", "gamma_profile", "local_rg_p95"),
    ("pnl_mean_scenario_distribution.png", "run_distribution", "terminal_pnl"),
    ("inventory_variance_scenario_distribution.png", "run_distribution", "inventory_variance"),
    ("mean_abs_inventory_scenario_distribution.png", "run_distribution", "mean_abs_inventory"),
    ("terminal_liquidation_cost_scenario_distribution.png", "run_distribution", "terminal_liquidation_cost"),
    ("six_method_result_objective_mean.png", "method_gamma_result", "objective_mean"),
    ("six_method_result_pnl_mean.png", "method_gamma_result", "pnl_mean"),
    ("six_method_result_inventory_variance.png", "method_gamma_result", "inventory_variance"),
    ("six_method_result_mean_abs_inventory.png", "method_gamma_result", "mean_abs_inventory"),
    ("six_method_result_terminal_liquidation_cost.png", "method_gamma_result", "terminal_liquidation_cost"),
    ("residual_action_summary.png", "mechanism_summary", "executable_residual,action_1_share"),
    ("liquidity_fill_distribution.png", "market_mechanism", "maker_fill_count,taker_fill_count"),
    ("terminal_liquidation_components.png", "accounting_components", "execution_shortfall,residual_proxy"),
    ("conditional_g_calibration.png", "critic_calibration", "conditional_mean"),
    ("selector_iteration_distribution.png", "selector_checkpoint", "selected_iteration"),
    ("paired_tic_contrasts.png", "paired_inference", "full_sperl_minus_f_only"),
    ("selector_equivalence_intervals.png", "paired_equivalence", "selected_minus_final"),
    ("seed_variability_error_bars.png", "seed_variability", "policy_seed,scenario_seed"),
    ("boxplot_mean_variance_objective_method_gamma.png", "method_gamma_boxplot", "mean_variance_objective"),
    ("boxplot_cost_aware_pnl_method_gamma.png", "method_gamma_boxplot", "terminal_pnl"),
    ("boxplot_inventory_variance_method_gamma.png", "method_gamma_boxplot", "inventory_variance"),
    ("boxplot_mean_absolute_inventory_method_gamma.png", "method_gamma_boxplot", "mean_abs_inventory"),
    ("boxplot_terminal_liquidation_cost_method_gamma.png", "method_gamma_boxplot", "terminal_liquidation_cost"),
    ("boxplot_executable_residual_p95_method_gamma.png", "method_gamma_boxplot", "executable_residual_p95"),
    ("boxplot_local_residual_p95_method_gamma.png", "method_gamma_boxplot", "local_residual_p95"),
)
SUPPLEMENTAL_FILENAMES = tuple(row[0] for row in FIGURE_ORDER[:29])


def _style(axis: plt.Axes) -> None:
    axis.grid(axis="y", color="#D9DEE7", alpha=0.75, linewidth=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(axis="both", labelsize=9)


def _save(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _summary(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for (method, gamma), cell in frame.groupby(["method", "gamma"], sort=True):
        x = cell["objective_statistic"].to_numpy(float)
        rows.append(
            {
                "method": method,
                "gamma": int(gamma),
                "objective_mean": float(x.mean()),
                "aggregate_mean_variance_objective": float(
                    x.mean() - 0.5 * float(gamma) * x.var()
                ),
                "pnl_mean": float(cell["terminal_outcome"].mean()),
                "inventory_variance": float(cell["inventory_variance"].mean()),
                "mean_abs_inventory": float(cell["mean_absolute_inventory"].mean()),
                "terminal_liquidation_cost": float(
                    cell["terminal_liquidation_cost"].mean()
                ),
                "action_1_share": float(
                    cell["threshold_liquidation_count"].mean() / horizon
                ),
                "executable_rg_p95": float(cell["executable_residual_p95"].mean()),
                "local_rg_p95": float(cell["local_residual_p95"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _ordered(summary: pd.DataFrame, method: str) -> pd.DataFrame:
    return summary[summary["method"] == method].sort_values("gamma")


def _objective_scenario_values(
    frame: pd.DataFrame, method: str, gamma: int
) -> np.ndarray:
    cell = frame[(frame["method"] == method) & (frame["gamma"] == gamma)].copy()
    scenarios = sorted(cell["scenario_seed"].astype(int).unique())
    policies = sorted(cell["policy_seed"].astype(int).unique())
    matrix = np.asarray(
        [
            [
                float(
                    cell[
                        (cell["policy_seed"] == policy)
                        & (cell["scenario_seed"] == scenario)
                    ]["objective_statistic"].iloc[0]
                )
                for scenario in scenarios
            ]
            for policy in policies
        ],
        dtype=float,
    )
    policy_means = matrix.mean(axis=1, keepdims=True)
    contributions = matrix - 0.5 * gamma * np.square(matrix - policy_means)
    return contributions.mean(axis=0)


def _box(values_by_gamma: dict[int, list[np.ndarray]], ylabel: str, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), sharey=False)
    for gamma, axis in zip(GAMMAS, axes):
        values = values_by_gamma[gamma]
        boxes = axis.boxplot(
            values,
            positions=np.arange(1, len(METHOD_ORDER) + 1),
            widths=0.55,
            patch_artist=True,
            showfliers=False,
        )
        for patch, method in zip(boxes["boxes"], METHOD_ORDER):
            patch.set_facecolor(METHOD_COLORS[method])
            patch.set_alpha(0.34)
            patch.set_edgecolor(METHOD_COLORS[method])
        for median in boxes["medians"]:
            median.set_color("#1D2633")
            median.set_linewidth(1.3)
        for position, method, points in zip(
            range(1, len(METHOD_ORDER) + 1), METHOD_ORDER, values
        ):
            jitter = np.linspace(-0.15, 0.15, len(points))
            axis.scatter(
                position + jitter,
                points,
                s=11,
                alpha=0.38,
                color=METHOD_COLORS[method],
                edgecolors="none",
            )
        axis.set_title(f"γ={gamma}")
        axis.set_xticks(range(1, len(METHOD_ORDER) + 1))
        axis.set_xticklabels(
            [METHOD_LABELS[x] for x in METHOD_ORDER], rotation=27, ha="right"
        )
        _style(axis)
    axes[0].set_ylabel(ylabel)
    _save(figure, path)


def _line(summary: pd.DataFrame, metric: str, ylabel: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.4, 4.5))
    for method in METHOD_ORDER:
        rows = _ordered(summary, method)
        axis.plot(
            rows["gamma"],
            rows[metric],
            marker="o",
            linewidth=2.2,
            markersize=5,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )
    axis.set_xticks(GAMMAS, [f"γ={gamma}" for gamma in GAMMAS])
    axis.set_xlabel("Gamma")
    axis.set_ylabel(ylabel)
    axis.set_title(f"{ylabel} by gamma")
    axis.legend(ncol=3, frameon=False, fontsize=8.5)
    _style(axis)
    _save(figure, path)


def _bars(summary: pd.DataFrame, metric: str, ylabel: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9.4, 4.8))
    positions = np.arange(len(METHOD_ORDER), dtype=float)
    width = 0.24
    for gamma in GAMMAS:
        rows = summary[summary["gamma"] == gamma].set_index("method")
        values = [float(rows.loc[method, metric]) for method in METHOD_ORDER]
        axis.bar(
            positions + (gamma - 1) * width,
            values,
            width=width,
            color=[METHOD_COLORS[x] for x in METHOD_ORDER],
            alpha=0.52 + 0.16 * gamma,
            edgecolor="#1D2633",
            linewidth=0.35,
            label=f"γ={gamma}",
        )
    axis.axhline(0.0, color="#1D2633", linewidth=0.7, alpha=0.7)
    axis.set_xticks(
        positions, [METHOD_LABELS[x] for x in METHOD_ORDER], rotation=24, ha="right"
    )
    axis.set_ylabel(ylabel)
    axis.set_title(ylabel)
    axis.legend(ncol=3, frameon=False)
    _style(axis)
    _save(figure, path)


def _panel(summary: pd.DataFrame, path: Path) -> None:
    metrics = (
        ("objective_mean", "Objective"),
        ("pnl_mean", "PnL"),
        ("inventory_variance", "Inventory variance"),
        ("mean_abs_inventory", "Mean absolute inventory"),
        ("terminal_liquidation_cost", "Liquidation cost"),
        ("action_1_share", "Action 1 share"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(14.2, 7.8))
    for axis, (metric, title) in zip(axes.flat, metrics):
        for method in METHOD_ORDER:
            rows = _ordered(summary, method)
            axis.plot(
                rows["gamma"],
                rows[metric],
                marker="o",
                linewidth=2.0,
                color=METHOD_COLORS[method],
                label=METHOD_LABELS[method],
            )
        axis.set_xticks(GAMMAS, [f"γ={x}" for x in GAMMAS])
        axis.set_title(title)
        _style(axis)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=6, frameon=False)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _residual_action(summary: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    for method in METHOD_ORDER:
        rows = _ordered(summary, method)
        axes[0].plot(
            rows["gamma"], rows["executable_rg_p95"], marker="o",
            color=METHOD_COLORS[method], label=METHOD_LABELS[method],
        )
        axes[1].plot(
            rows["gamma"], rows["action_1_share"], marker="o",
            color=METHOD_COLORS[method], label=METHOD_LABELS[method],
        )
    axes[0].set_title("Executable residual p95")
    axes[1].set_title("Action 1 share")
    for axis in axes:
        axis.set_xticks(GAMMAS, [f"γ={x}" for x in GAMMAS])
        _style(axis)
    axes[1].legend(ncol=2, frameon=False, fontsize=8.5)
    _save(figure, path)


def _replay_mechanisms(
    result_root: Path,
    horizon: int,
    selector_mode: str,
    config_path: Path,
    cache_root: Path | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .aligned_config import load_aligned_config
    from .aligned_environment import INVENTORY_INDEX, rollout_aligned_policy
    from .aligned_io import AlignedResultWriter
    from .aligned_model import aligned_baseline_policy

    config = load_aligned_config(config_path, "cyclic_inventory_risk").for_horizon(
        horizon
    )
    writer = AlignedResultWriter(result_root, cache_root=cache_root)
    validation_summary = pd.read_csv(result_root / "validation_summary.csv")
    validation_summary = validation_summary[
        validation_summary["horizon"].astype(int) == int(horizon)
    ]
    selected_iterations = {
        (float(row.gamma), str(row.method), int(row.policy_seed)): int(
            row.selected_iteration
        )
        for row in validation_summary.itertuples(index=False)
    }
    rows: list[dict[str, float | int | str]] = []
    calibration: list[dict[str, float | int]] = []
    for gamma in GAMMAS:
        for method in METHOD_ORDER:
            if method in METHOD_ORDER[:3]:
                policies = [
                    (-1, aligned_baseline_policy(method, horizon=horizon, gamma=gamma, config=config), None)
                ]
            else:
                policies = []
                for policy_seed in config.policy_seeds:
                    checkpoints = writer.load_checkpoints(
                        horizon, gamma, method, policy_seed, config
                    )
                    if selector_mode == "selector_on":
                        selected_iteration = selected_iterations[
                            (float(gamma), method, int(policy_seed))
                        ]
                        checkpoint = next(
                            item
                            for item in checkpoints
                            if item.iteration == selected_iteration
                        )
                    else:
                        checkpoint = checkpoints[-1]
                    policies.append(
                        (policy_seed, checkpoint.policy(horizon, config), checkpoint)
                    )
            for policy_seed, policy, checkpoint in policies:
                batch = rollout_aligned_policy(
                    policy,
                    horizon=horizon,
                    seeds=config.test_scenario_seeds,
                    config=config,
                )
                maker_counts = np.sum(
                    batch.maker_arrivals & batch.maker_fills, axis=(1, 2)
                )
                taker_counts = np.count_nonzero(batch.market_actions, axis=1)
                taker_counts += (
                    np.abs(batch.states[:, -1, INVENTORY_INDEX]) > 0.0
                ).astype(int)
                for index, scenario_seed in enumerate(batch.seeds):
                    rows.append(
                        {
                            "gamma": gamma,
                            "method": method,
                            "policy_seed": policy_seed,
                            "scenario_seed": scenario_seed,
                            "maker_fill_count": int(maker_counts[index]),
                            "taker_fill_count": int(taker_counts[index]),
                            "execution_shortfall": float(
                                batch.terminal_liquidation_cost[index]
                                - batch.taker_fee[index]
                            ),
                            "taker_fee": float(batch.taker_fee[index]),
                        }
                    )
                if method == "full_sperl" and gamma > 0 and checkpoint is not None:
                    states = batch.states[:, 0, :]
                    actions = batch.effective_actions[:, 0, :]
                    steps = np.zeros(len(batch.seeds), dtype=np.int64)
                    predicted = checkpoint.critic.predict_g(states, actions, steps)
                    calibration.append(
                        {
                            "gamma": gamma,
                            "policy_seed": policy_seed,
                            "observed_mean": float(batch.objective_statistic.mean()),
                            "predicted_mean": float(predicted.mean()),
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(calibration)


def _fill(mechanism: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), sharey=False)
    positions = np.arange(len(METHOD_ORDER))
    for gamma, axis in zip(GAMMAS, axes):
        cell = mechanism[mechanism["gamma"] == gamma]
        maker = np.asarray(
            [cell[cell["method"] == m]["maker_fill_count"].mean() for m in METHOD_ORDER]
        )
        taker = np.asarray(
            [cell[cell["method"] == m]["taker_fill_count"].mean() for m in METHOD_ORDER]
        )
        axis.bar(positions, maker, color=[METHOD_COLORS[x] for x in METHOD_ORDER], alpha=0.60, label="Maker fills")
        axis.bar(positions, taker, bottom=maker, color="#1D2633", alpha=0.62, label="Taker fills")
        axis.set_xticks(positions, [METHOD_LABELS[x] for x in METHOD_ORDER], rotation=27, ha="right")
        axis.set_title(f"γ={gamma}")
        _style(axis)
    axes[0].set_ylabel("Mean fill count")
    axes[-1].legend(frameon=False)
    _save(figure, path)


def _liquidation(mechanism: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), sharey=False)
    positions = np.arange(len(METHOD_ORDER))
    for gamma, axis in zip(GAMMAS, axes):
        cell = mechanism[mechanism["gamma"] == gamma]
        execution = np.asarray(
            [cell[cell["method"] == m]["execution_shortfall"].mean() for m in METHOD_ORDER]
        )
        fee = np.asarray(
            [cell[cell["method"] == m]["taker_fee"].mean() for m in METHOD_ORDER]
        )
        axis.bar(positions, execution, color=[METHOD_COLORS[x] for x in METHOD_ORDER], alpha=0.60, label="Half-spread shortfall")
        axis.bar(positions, fee, bottom=execution, color="#6F7B8B", alpha=0.65, label="Taker fee")
        axis.set_xticks(positions, [METHOD_LABELS[x] for x in METHOD_ORDER], rotation=27, ha="right")
        axis.set_title(f"γ={gamma}")
        _style(axis)
    axes[0].set_ylabel("Mean liquidation cost")
    axes[-1].legend(frameon=False)
    _save(figure, path)


def _calibration(calibration: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.2, 5.5))
    colors = {1: "#E45756", 2: "#B279A2"}
    for gamma in (1, 2):
        rows = calibration[calibration["gamma"] == gamma]
        axis.scatter(rows["observed_mean"], rows["predicted_mean"], s=48, alpha=0.75, color=colors[gamma], label=f"γ={gamma}")
    lower = float(min(calibration["observed_mean"].min(), calibration["predicted_mean"].min()))
    upper = float(max(calibration["observed_mean"].max(), calibration["predicted_mean"].max()))
    axis.plot([lower, upper], [lower, upper], color="#1D2633", linewidth=1.2)
    axis.set_xlabel("Observed conditional mean")
    axis.set_ylabel("Predicted conditional mean")
    axis.set_title("Conditional g-critic calibration")
    axis.legend(frameon=False)
    _style(axis)
    _save(figure, path)


def _selector_iterations(frame: pd.DataFrame, path: Path) -> None:
    learned = frame[frame["method"].isin(LEARNED_METHODS)].copy()
    iterations = sorted(learned["selected_iteration"].astype(int).unique())
    positions = np.arange(len(iterations), dtype=float)
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    width = 0.24
    for index, method in enumerate(LEARNED_METHODS):
        rows = learned[learned["method"] == method].drop_duplicates(
            ["gamma", "policy_seed"]
        )
        counts = [int((rows["selected_iteration"] == value).sum()) for value in iterations]
        axis.bar(positions + (index - 1) * width, counts, width=width, color=METHOD_COLORS[method], label=METHOD_LABELS[method])
    axis.set_xticks(positions, [str(x) for x in iterations])
    axis.set_xlabel("Checkpoint iteration")
    axis.set_ylabel("Selected policy units")
    axis.set_title("Selected checkpoint distribution")
    axis.legend(frameon=False)
    _style(axis)
    _save(figure, path)


def _policy_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (gamma, method, seed), cell in frame[frame["method"].isin(LEARNED_METHODS)].groupby(["gamma", "method", "policy_seed"]):
        x = cell["objective_statistic"].to_numpy(float)
        rows.append(
            {
                "gamma": int(gamma), "method": method, "policy_seed": int(seed),
                "objective_mean": float(x.mean()),
                "aggregate_mean_variance_objective": float(x.mean() - 0.5 * gamma * x.var()),
                "pnl_mean": float(cell["terminal_outcome"].mean()),
                "inventory_variance": float(cell["inventory_variance"].mean()),
                "mean_abs_inventory": float(cell["mean_absolute_inventory"].mean()),
                "terminal_liquidation_cost": float(cell["terminal_liquidation_cost"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _mean_ci(values: np.ndarray, critical: float) -> tuple[float, float, float]:
    mean = float(np.mean(values))
    if len(values) <= 1:
        return mean, mean, mean
    sem = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    return mean, mean - critical * sem, mean + critical * sem


def _tic(frame: pd.DataFrame, path: Path) -> None:
    metrics = (
        ("objective_statistic", "arithmetic_mean", "Objective", "maximize"),
        ("objective_statistic", "within_policy_mean_variance", "Aggregate objective", "maximize"),
        ("terminal_outcome", "arithmetic_mean", "PnL", "maximize"),
        ("inventory_variance", "arithmetic_mean", "Inventory variance benefit", "minimize"),
        ("mean_absolute_inventory", "arithmetic_mean", "Mean inventory benefit", "minimize"),
        ("terminal_liquidation_cost", "arithmetic_mean", "Liquidation benefit", "minimize"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(14.2, 7.6))
    for axis, (column, estimator, title, direction) in zip(axes.flat, metrics):
        means, lows, highs = [], [], []
        for gamma in (1, 2):
            cell = frame[frame["gamma"] == gamma]
            full, other = paired_matrices(
                cell,
                lhs_method="full_sperl",
                rhs_method="sperl_f_only",
                value_column=column,
            )
            summary = paired_summary(
                full,
                other,
                gamma=float(gamma),
                estimator=estimator,
                direction=direction,
            )
            mean = float(summary["paired_mean_difference"])
            low = float(summary["ci95_lower"])
            high = float(summary["ci95_upper"])
            if direction == "minimize":
                mean, low, high = -mean, -high, -low
            means.append(mean); lows.append(low); highs.append(high)
        values = np.asarray(means)
        axis.errorbar((1, 2), values, yerr=np.vstack((values - lows, np.asarray(highs) - values)), marker="o", linewidth=2.0, capsize=5, color=METHOD_COLORS["full_sperl"])
        axis.axhline(0.0, color="#1D2633", linewidth=0.8)
        axis.set_xticks((1, 2), ("γ=1", "γ=2"))
        axis.set_title(title)
        _style(axis)
    _save(figure, path)


def _selector_equivalence(all_runs: pd.DataFrame, horizon: int, margin: float, path: Path) -> None:
    values: dict[tuple[str, int], tuple[float, float, float]] = {}
    for method in LEARNED_METHODS:
        for gamma in GAMMAS:
            differences = []
            for seed in sorted(all_runs[all_runs["method"] == method]["policy_seed"].unique()):
                cells = []
                for mode in ("selector_on", "selector_off"):
                    cell = all_runs[(all_runs["horizon"] == horizon) & (all_runs["method"] == method) & (all_runs["gamma"] == gamma) & (all_runs["policy_seed"] == seed) & (all_runs["selector_mode"] == mode)]
                    x = cell["objective_statistic"].to_numpy(float)
                    cells.append(float(x.mean() - 0.5 * gamma * x.var()))
                differences.append(cells[0] - cells[1])
            values[(method, gamma)] = _mean_ci(np.asarray(differences), 1.645)
    figure, axis = plt.subplots(figsize=(9.2, 4.9))
    base = np.arange(len(LEARNED_METHODS), dtype=float)
    offsets = {0: -0.22, 1: 0.0, 2: 0.22}
    for gamma in GAMMAS:
        means = np.asarray([values[(m, gamma)][0] for m in LEARNED_METHODS])
        lows = np.asarray([values[(m, gamma)][1] for m in LEARNED_METHODS])
        highs = np.asarray([values[(m, gamma)][2] for m in LEARNED_METHODS])
        axis.errorbar(base + offsets[gamma], means, yerr=np.vstack((means - lows, highs - means)), marker="o", linewidth=1.7, capsize=4, label=f"γ={gamma}")
    axis.axhspan(-margin, margin, color="#72B7B2", alpha=0.14)
    axis.axhline(0.0, color="#1D2633", linewidth=0.8)
    axis.set_xticks(base, [METHOD_LABELS[x] for x in LEARNED_METHODS])
    axis.set_ylabel("Selected minus final objective")
    axis.set_title("Selector equivalence intervals")
    axis.legend(frameon=False, ncol=3)
    _style(axis)
    _save(figure, path)


def _seed_variability(frame: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=False)
    for axis, dimension, title in (
        (axes[0], "policy_seed", "Policy-seed error bars"),
        (axes[1], "scenario_seed", "Scenario-seed error bars"),
    ):
        base = np.arange(2, dtype=float)
        for gamma, offset in ((1, -0.12), (2, 0.12)):
            means, lows, highs = [], [], []
            for method in ("sperl_f_only", "full_sperl"):
                cell = frame[(frame["method"] == method) & (frame["gamma"] == gamma)]
                marginals = []
                for _, group in cell.groupby(dimension):
                    x = group["objective_statistic"].to_numpy(float)
                    marginals.append(float(x.mean() - 0.5 * gamma * x.var()))
                mean, low, high = _mean_ci(np.asarray(marginals), 1.96)
                means.append(mean); lows.append(low); highs.append(high)
            values = np.asarray(means)
            axis.errorbar(base + offset, values, yerr=np.vstack((values - lows, np.asarray(highs) - values)), marker="o", linewidth=1.8, capsize=5, label=f"γ={gamma}")
        axis.set_xticks(base, ("SPERL F-only", "Full SPERL"))
        axis.set_title(title)
        axis.set_ylabel("Objective")
        axis.legend(frameon=False)
        _style(axis)
    _save(figure, path)


def render_supplemental_suite(
    *,
    frame: pd.DataFrame,
    all_runs: pd.DataFrame,
    result_root: Path,
    horizon: int,
    selector_mode: str,
    output_root: Path,
    config_path: Path,
    selector_margin: float,
    cache_root: Path | None = None,
) -> list[dict[str, object]]:
    output_root.mkdir(parents=True, exist_ok=True)
    summary = _summary(frame, horizon)
    mechanism, calibration = _replay_mechanisms(
        result_root, horizon, selector_mode, config_path, cache_root
    )
    paths: list[Path] = []

    def target(name: str) -> Path:
        path = output_root / name
        paths.append(path)
        return path

    _panel(summary, target("six_method_result_panel.png"))
    objective_values = {
        gamma: [_objective_scenario_values(frame, method, gamma) for method in METHOD_ORDER]
        for gamma in GAMMAS
    }
    _box(objective_values, "Objective", target("objective_mean_scenario_distribution.png"))
    action_values = {
        gamma: [
            (
                frame[(frame["method"] == method) & (frame["gamma"] == gamma)]["threshold_liquidation_count"].to_numpy(float)
                / horizon
            )
            for method in METHOD_ORDER
        ]
        for gamma in GAMMAS
    }
    _box(action_values, "Action 1 share", target("action_1_distribution.png"))
    line_metrics = (
        ("objective_mean", "Objective", "objective_mean_by_gamma.png"),
        ("aggregate_mean_variance_objective", "Aggregate objective", "aggregate_objective_by_gamma.png"),
        ("pnl_mean", "PnL", "pnl_mean_by_gamma.png"),
        ("inventory_variance", "Inventory variance", "inventory_variance_by_gamma.png"),
        ("mean_abs_inventory", "Mean absolute inventory", "mean_abs_inventory_by_gamma.png"),
        ("terminal_liquidation_cost", "Liquidation cost", "terminal_liquidation_cost_by_gamma.png"),
        ("action_1_share", "Action 1 share", "action_1_share_by_gamma.png"),
        ("executable_rg_p95", "Executable residual p95", "executable_residual_p95_by_gamma.png"),
        ("local_rg_p95", "Local residual p95", "local_residual_p95_by_gamma.png"),
    )
    for metric, label, filename in line_metrics:
        _line(summary, metric, label, target(filename))
    run_metrics = (
        ("terminal_outcome", "PnL", "pnl_mean_scenario_distribution.png"),
        ("inventory_variance", "Inventory variance", "inventory_variance_scenario_distribution.png"),
        ("mean_absolute_inventory", "Mean absolute inventory", "mean_abs_inventory_scenario_distribution.png"),
        ("terminal_liquidation_cost", "Liquidation cost", "terminal_liquidation_cost_scenario_distribution.png"),
    )
    for metric, label, filename in run_metrics:
        values = {
            gamma: [frame[(frame["method"] == method) & (frame["gamma"] == gamma)][metric].to_numpy(float) for method in METHOD_ORDER]
            for gamma in GAMMAS
        }
        _box(values, label, target(filename))
    for metric, label, filename in (
        ("objective_mean", "Objective", "six_method_result_objective_mean.png"),
        ("pnl_mean", "PnL", "six_method_result_pnl_mean.png"),
        ("inventory_variance", "Inventory variance", "six_method_result_inventory_variance.png"),
        ("mean_abs_inventory", "Mean absolute inventory", "six_method_result_mean_abs_inventory.png"),
        ("terminal_liquidation_cost", "Liquidation cost", "six_method_result_terminal_liquidation_cost.png"),
    ):
        _bars(summary, metric, label, target(filename))
    _residual_action(summary, target("residual_action_summary.png"))
    _fill(mechanism, target("liquidity_fill_distribution.png"))
    _liquidation(mechanism, target("terminal_liquidation_components.png"))
    _calibration(calibration, target("conditional_g_calibration.png"))
    _selector_iterations(frame, target("selector_iteration_distribution.png"))
    _tic(frame, target("paired_tic_contrasts.png"))
    _selector_equivalence(all_runs, horizon, selector_margin, target("selector_equivalence_intervals.png"))
    _seed_variability(frame, target("seed_variability_error_bars.png"))
    return [
        {"filename": path.name, "path": str(path.resolve())}
        for path in paths
    ]
