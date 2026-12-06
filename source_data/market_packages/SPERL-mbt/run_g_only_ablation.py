from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"


ROOT = Path(__file__).resolve().parent
VENDOR_ROOT = ROOT / "mbt_gym-main"
for path in (ROOT, VENDOR_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from sperl_mbt.aligned_config import load_aligned_config
from sperl_mbt.aligned_experiment import run_aligned_experiment


CONFIGS = {
    "carry_on": ROOT / "config" / "cyclic_inventory_risk_g_only_carry_on.json",
    "carry_off": ROOT / "config" / "cyclic_inventory_risk_g_only_carry_off.json",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--carry",
        choices=("on", "off", "both"),
        default="both",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "results_cyclic_inventory_risk_g_only",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path(tempfile.gettempdir()) / "sperl_mbt_g_only_run_cache",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
    )
    parser.add_argument(
        "--scope",
        choices=("full", "smoke"),
        default="full",
    )
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    conditions = ("carry_on", "carry_off") if args.carry == "both" else (f"carry_{args.carry}",)
    manifests = {}
    for condition in conditions:
        config_path = CONFIGS[condition].resolve()
        config = load_aligned_config(
            config_path, "cyclic_inventory_risk"
        ).with_scope(args.scope)
        output = args.output_root.resolve() / condition
        manifests[condition] = run_aligned_experiment(
            config,
            output,
            config_path,
            cache_root=args.cache_root.resolve() / condition,
            workers=args.workers,
            validation_only=args.validation_only,
        )
    print(
        json.dumps(
            {
                "conditions": list(conditions),
                "output_root": str(args.output_root.resolve()),
                "training_units": {
                    name: manifest["training_unit_count"]
                    for name, manifest in manifests.items()
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
