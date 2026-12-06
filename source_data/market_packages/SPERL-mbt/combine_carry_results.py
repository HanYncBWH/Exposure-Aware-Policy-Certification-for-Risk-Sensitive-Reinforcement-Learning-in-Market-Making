from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


FILES = (
    "test_metrics.csv",
    "paired_statistics.csv",
    "paired_objective_multiplicity.csv",
    "selector_effects.csv",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(__file__).resolve().parent
        / "results_cyclic_inventory_risk_g_only",
    )
    args = parser.parse_args()
    root = args.results_root.resolve()
    for filename in FILES:
        frames = []
        for condition, penalty in (("carry_off", 0.0), ("carry_on", 1.0)):
            frame = pd.read_csv(root / condition / filename)
            frame.insert(0, "inventory_carry_penalty", penalty)
            frames.append(frame)
        name = "carry_penalty_" + filename
        pd.concat(frames, ignore_index=True).to_csv(
            root / name, index=False, lineterminator="\n"
        )


if __name__ == "__main__":
    main()
