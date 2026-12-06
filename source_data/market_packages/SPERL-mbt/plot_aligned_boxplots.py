from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from sperl_mbt.abides_plot_suite import (
    FIGURE_ORDER,
    render_supplemental_suite,
)


REGIMES = (
    "inventory_pressure",
    "volatility_burst",
    "liquidity_drought",
    "toxic_flow",
    "combined_stress",
)
PACKAGE_ROOT = Path(__file__).resolve().parent
VENDOR_ROOT = PACKAGE_ROOT / "mbt_gym-main"
if str(VENDOR_ROOT) not in sys.path:
    sys.path.insert(0, str(VENDOR_ROOT))
HORIZONS = (30, 60, 120)
GAMMAS = (0, 1, 2)
METHOD_ORDER = (
    "fixed",
    "heuristic",
    "avellaneda_stoikov",
    "matched_ac",
    "sperl_f_only",
    "full_sperl",
)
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
GAMMA_ALPHA = {0: 0.34, 1: 0.52, 2: 0.72}
GAMMA_HATCH = {0: "", 1: "//", 2: "xx"}
GAMMA_OFFSETS = {0: -0.25, 1: 0.0, 2: 0.25}
METRICS = (
    ("mean_variance_objective", "Mean-variance objective", "mean_variance_objective"),
    ("cost_aware_pnl", "Cost-aware PnL", "terminal_outcome"),
    ("inventory_variance", "Inventory variance", "inventory_variance"),
    (
        "mean_absolute_inventory",
        "Mean absolute inventory",
        "mean_absolute_inventory",
    ),
    (
        "terminal_liquidation_cost",
        "Terminal liquidation cost",
        "terminal_liquidation_cost",
    ),
    (
        "executable_residual_p95",
        "Executable residual p95",
        "executable_residual_p95",
    ),
    ("local_residual_p95", "Local residual p95", "local_residual_p95"),
)
BASELINE_METHODS = ("fixed", "heuristic", "avellaneda_stoikov")


def objective_contribution(frame: pd.DataFrame) -> pd.Series:
    values = pd.to_numeric(frame["objective_statistic"], errors="raise")
    means = frame.assign(_x=values).groupby(["method", "gamma"])["_x"].transform("mean")
    gamma = pd.to_numeric(frame["gamma"], errors="raise")
    return values - 0.5 * gamma * (values - means) ** 2


def style(axis: plt.Axes) -> None:
    axis.grid(axis="y", color="#D9DEE7", alpha=0.75, linewidth=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(axis="both", labelsize=9)


def render_metric(
    frame: pd.DataFrame,
    *,
    regime: str,
    horizon: int,
    metric: str,
    title: str,
    source_column: str,
    output: Path,
) -> dict[str, object]:
    values_frame = frame.copy()
    if metric == "mean_variance_objective":
        values_frame["_plot_value"] = objective_contribution(values_frame)
    else:
        values_frame["_plot_value"] = pd.to_numeric(
            values_frame[source_column], errors="raise"
        )

    figure, axis = plt.subplots(figsize=(11.2, 5.3))
    centers = np.arange(len(METHOD_ORDER), dtype=float)
    counts: dict[str, int] = {}
    for method_index, method in enumerate(METHOD_ORDER):
        color = METHOD_COLORS[method]
        for gamma in GAMMAS:
            cell = values_frame[
                (values_frame["method"] == method)
                & (values_frame["gamma"].astype(int) == gamma)
            ].sort_values(["policy_seed", "scenario_seed"])
            values = cell["_plot_value"].to_numpy(dtype=float)
            if not len(values) or not np.isfinite(values).all():
                raise ValueError(
                    f"Invalid plot cell: {regime}/h{horizon}/{metric}/{method}/gamma={gamma}"
                )
            counts[f"{method}|gamma={gamma}"] = len(values)
            position = centers[method_index] + GAMMA_OFFSETS[gamma]
            box = axis.boxplot(
                [values],
                positions=[position],
                widths=0.20,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#1D2633", "linewidth": 1.35},
                whiskerprops={"color": color, "linewidth": 1.0},
                capprops={"color": color, "linewidth": 1.0},
            )
            patch = box["boxes"][0]
            patch.set_facecolor(color)
            patch.set_edgecolor(color)
            patch.set_alpha(GAMMA_ALPHA[gamma])
            patch.set_hatch(GAMMA_HATCH[gamma])
            rng = np.random.default_rng(
                20260802 + 1000 * HORIZONS.index(horizon) + 10 * method_index + gamma
            )
            jitter = rng.uniform(-0.072, 0.072, len(values))
            axis.scatter(
                position + jitter,
                values,
                s=13,
                alpha=0.48,
                color=color,
                edgecolors="#FFFFFF",
                linewidths=0.22,
                zorder=3,
            )

    axis.set_xticks(centers)
    axis.set_xticklabels(
        [METHOD_LABELS[method] for method in METHOD_ORDER], rotation=24, ha="right"
    )
    axis.set_xlim(-0.55, len(METHOD_ORDER) - 0.45)
    axis.set_title(f"{title} | {regime.replace('_', ' ').title()} | h={horizon}")
    axis.set_ylabel(title)
    axis.legend(
        handles=[
            Patch(
                facecolor="#7D8795",
                edgecolor="#5D6672",
                alpha=GAMMA_ALPHA[gamma],
                hatch=GAMMA_HATCH[gamma],
                label=f"γ={gamma}",
            )
            for gamma in GAMMAS
        ],
        loc="best",
        frameon=False,
        ncol=3,
    )
    style(axis)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return {
        "metric": metric,
        "path": str(output.resolve()),
        "observation_count": int(sum(counts.values())),
        "cell_observation_counts": counts,
    }


def selector_plot_frame(
    runs: pd.DataFrame, *, horizon: int, selector_mode: str
) -> pd.DataFrame:
    frame = runs[
        (runs["horizon"] == horizon)
        & (runs["selector_mode"] == selector_mode)
    ].copy()
    if selector_mode == "selector_off":
        baselines = runs[
            (runs["horizon"] == horizon)
            & (runs["selector_mode"] == "selector_on")
            & (runs["method"].isin(BASELINE_METHODS))
        ].copy()
        baselines["selector_mode"] = "selector_off"
        frame = pd.concat([baselines, frame], ignore_index=True)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=PACKAGE_ROOT / "config" / "cyclic_inventory_risk.json",
    )
    args = parser.parse_args()
    root = args.results_root.resolve()
    render_count = 0
    if (root / "test_metrics.csv").is_file() and (root / "test_runs.csv").is_file():
        regime_values = pd.read_csv(root / "test_metrics.csv", usecols=["regime"])[
            "regime"
        ].dropna().unique()
        if len(regime_values) != 1:
            raise ValueError("A single result root must contain exactly one regime")
        regime_roots = ((str(regime_values[0]), root),)
    else:
        regime_roots = tuple(
            (regime, root / regime)
            for regime in REGIMES
            if (root / regime / "test_metrics.csv").is_file()
            and (root / regime / "test_runs.csv").is_file()
        )
    if not regime_roots:
        raise FileNotFoundError(f"No aligned Test results found under {root}")
    for regime, regime_root in regime_roots:
        runs = pd.read_csv(regime_root / "test_runs.csv")
        for horizon in HORIZONS:
            for selector_mode in ("selector_on", "selector_off"):
                frame = selector_plot_frame(
                    runs, horizon=horizon, selector_mode=selector_mode
                )
                plot_root = regime_root / f"h{horizon}" / f"test_{selector_mode}" / "plot"
                plots = []
                for metric, title, source_column in METRICS:
                    plots.append(
                        render_metric(
                            frame,
                            regime=regime,
                            horizon=horizon,
                            metric=metric,
                            title=title,
                            source_column=source_column,
                            output=plot_root / f"boxplot_{metric}_method_gamma.png",
                        )
                    )
                plots.extend(
                    render_supplemental_suite(
                        frame=frame,
                        all_runs=runs,
                        result_root=regime_root,
                        horizon=horizon,
                        selector_mode=selector_mode,
                        output_root=plot_root,
                        config_path=args.config.resolve(),
                        selector_margin=0.005,
                        cache_root=(
                            args.cache_root.resolve()
                            if args.cache_root is not None
                            else None
                        ),
                    )
                )
                by_name = {Path(str(row["path"])).name: row for row in plots}
                missing = [name for name, _family, _scope in FIGURE_ORDER if name not in by_name]
                if missing:
                    raise ValueError(
                        "ABIDES-matched plot suite is incomplete: " + ", ".join(missing)
                    )
                plots = [by_name[name] for name, _family, _scope in FIGURE_ORDER]
                pd.DataFrame(
                    [
                        {
                            "order": index,
                            "filename": name,
                            "figure_family": family,
                            "metric_scope": scope,
                        }
                        for index, (name, family, scope) in enumerate(
                            FIGURE_ORDER, start=1
                        )
                    ]
                ).to_csv(plot_root / "figure_order.csv", index=False, lineterminator="\n")
                render_count += len(plots)
    print(
        json.dumps(
            {
                "plot_count": render_count,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
