#!/usr/bin/env python3
"""Isolated policy-utility, sanity, and layer-ablation worker."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap
bootstrap()

from model.config import BenchmarkConfig
from experiment_benchmark.run_all import (
    RESULTS,
    run_layer_ablation_audit,
    run_sanity_checks,
    run_utility_demo,
)


def _load_config(path: Path) -> BenchmarkConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("scenario_seeds", "continuation_prefixes", "candidate_actions"):
        if key in payload:
            payload[key] = tuple(payload[key])
    return BenchmarkConfig(**payload)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--continuation-stats", type=Path, required=True)
    parser.add_argument("--marker", type=Path, required=True)
    args = parser.parse_args()

    config = _load_config(args.config)
    continuation_stats = json.loads(
        args.continuation_stats.read_text(encoding="utf-8")
    )
    runs, closure = run_utility_demo(config)
    sanity, distribution = run_sanity_checks(config, runs)
    ablation = run_layer_ablation_audit(config, runs, continuation_stats)
    args.marker.parent.mkdir(parents=True, exist_ok=True)
    args.marker.write_text(
        json.dumps(
            {
                "schema": "abides_fkmm_utility_worker_v1",
                "run_count": len(runs),
                "closure_rows": len(closure),
                "sanity_rows": len(sanity),
                "distribution_rows": len(distribution),
                "ablation_rows": len(ablation),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
