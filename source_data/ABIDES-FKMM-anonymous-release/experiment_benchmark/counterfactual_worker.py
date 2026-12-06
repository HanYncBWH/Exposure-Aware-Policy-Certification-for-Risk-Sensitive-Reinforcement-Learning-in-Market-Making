#!/usr/bin/env python3
"""Isolated worker for matched market-making counterfactual sanity queries.

ABIDES environments contain cyclic live-runtime objects.  Running one scenario
per process keeps benchmark memory bounded and prevents prior simulations from
influencing wall-clock stability.  The market seeds, prefix action sequence,
and candidate actions remain explicit in the output.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.bootstrap import bootstrap
bootstrap()

from model.config import BenchmarkConfig, deterministic_action_sequence
from model.continuation_service import ContinuationQueryService


def _load_config(path: Path | None) -> BenchmarkConfig:
    if path is None:
        return BenchmarkConfig()
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("scenario_seeds", "continuation_prefixes", "candidate_actions"):
        if key in payload:
            payload[key] = tuple(payload[key])
    return BenchmarkConfig(**payload)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix-length", type=int, required=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()

    config = _load_config(args.config)
    actions = deterministic_action_sequence(max(config.continuation_prefixes))
    cache_path = args.output.with_suffix(".sqlite")
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(cache_path) + suffix)
        if candidate.exists():
            candidate.unlink()
    service = ContinuationQueryService(config, cache_path)
    distance_actions = (0, 2, 3, 8)
    distance_level = {0: 1, 2: 2, 3: 3, 8: 5}
    rows: list[dict[str, Any]] = []
    inventory_pairs: list[dict[str, Any]] = []
    try:
        prefix_length = int(args.prefix_length)
        if prefix_length not in config.continuation_prefixes:
            raise ValueError(
                f"prefix length {prefix_length} is not in configured prefixes"
            )
        prefix = tuple(actions[:prefix_length])
        prefix_environment = service.replay_prefix(args.seed, prefix)
        prefix_info = prefix_environment.raw_state_to_info(
            prefix_environment.gym_agent.get_raw_state()
        )
        inventory_before = float(prefix_info.get("exchange_inventory", 0.0))
        references = {}
        for action in set(distance_actions + (4, 5)):
            result = service.candidate_from_prefix_environment(
                prefix_environment, args.seed, prefix, action
            )
            references[action] = result
            rows.append(
                {
                    "scenario_seed": args.seed,
                    "prefix_length": prefix_length,
                    "candidate_action": int(action),
                    "quote_distance_level": distance_level.get(action),
                    "fill_quantity": sum(
                        float(row.get("fill_qty_abs", 0.0) or 0.0)
                        for row in result.fills
                    ),
                    "has_fill": int(bool(result.fills)),
                    "next_abs_inventory": abs(result.inventory),
                    "next_inventory": result.inventory,
                    "event_hash": result.event_hash,
                }
            )
        if inventory_before > 0:
            reducing, increasing = 4, 5
        elif inventory_before < 0:
            reducing, increasing = 5, 4
        else:
            reducing = increasing = None
        if reducing is not None:
            inventory_pairs.append(
                {
                    "scenario_seed": args.seed,
                    "prefix_length": prefix_length,
                    "inventory_before": inventory_before,
                    "reducing_action": reducing,
                    "increasing_action": increasing,
                    "reducing_next_abs_inventory": abs(
                        references[reducing].inventory
                    ),
                    "increasing_next_abs_inventory": abs(
                        references[increasing].inventory
                    ),
                    "reducing_is_better_or_equal": abs(
                        references[reducing].inventory
                    )
                    <= abs(references[increasing].inventory),
                }
            )
        del prefix_environment
        gc.collect()
    finally:
        service.close()
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(cache_path) + suffix)
            if candidate.exists():
                candidate.unlink()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "schema": "abides_fkmm_counterfactual_sanity_v1",
                "scenario_seed": args.seed,
                "prefix_length": args.prefix_length,
                "counterfactual_rows": rows,
                "inventory_pairs": inventory_pairs,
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
