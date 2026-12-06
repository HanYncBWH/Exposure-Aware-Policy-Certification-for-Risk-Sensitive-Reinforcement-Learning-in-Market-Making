#!/usr/bin/env python3
"""Restore one pure-data replay snapshot in a fresh interpreter."""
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
from model.continuation_service import ContinuationQueryService
from model.portable_snapshot import PortableReplaySnapshot, restore_portable_replay_snapshot


def _normalise_config(raw):
    payload = dict(raw)
    for key in ("scenario_seeds", "continuation_prefixes", "candidate_actions"):
        if key in payload:
            payload[key] = tuple(payload[key])
    return BenchmarkConfig(**payload)


def _public_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--action", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    snapshot = PortableReplaySnapshot.from_json_bytes(args.snapshot.read_bytes())
    environment = restore_portable_replay_snapshot(snapshot)
    config = _normalise_config(snapshot.environment_config)
    cache_path = args.output.with_suffix(".sqlite")
    service = ContinuationQueryService(config, cache_path)
    try:
        result = service.candidate_from_prefix_environment(
            environment,
            snapshot.scenario_seed,
            snapshot.action_prefix,
            int(args.action),
        )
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
                "schema": "abides_fkmm_cross_process_restore_v1",
                "snapshot_path": _public_path(args.snapshot),
                "scenario_seed": snapshot.scenario_seed,
                "prefix_length": snapshot.stage_t,
                "candidate_action": int(args.action),
                "state_digest": snapshot.state_digest,
                "result": result.cache_value(),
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
