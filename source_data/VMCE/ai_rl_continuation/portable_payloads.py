"""Retain inspectable portable replay descriptor payloads in the artifact."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from model.config import BenchmarkConfig, deterministic_action_sequence, make_environment
from model.continuation_service import ContinuationQueryService, compare_transition_results
from model.portable_snapshot import capture_portable_replay_snapshot


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_portable_payloads(
    root: Path,
    output_directory: Path,
    *,
    seeds: Sequence[int] = (208, 214, 220),
    prefixes: Sequence[int] = (30, 60, 90),
    candidate_action: int = 4,
) -> list[dict[str, Any]]:
    output_directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    config = BenchmarkConfig(mkt_close="09:55:00")
    actions = deterministic_action_sequence(max(prefixes))
    worker = root / "experiment_benchmark" / "portable_restore_worker.py"
    for seed in seeds:
        for prefix_length in prefixes:
            prefix = tuple(actions[: int(prefix_length)])
            environment = make_environment(config)
            environment.reset(seed=int(seed))
            for action in prefix:
                environment.step(int(action))
            start = time.perf_counter_ns()
            snapshot = capture_portable_replay_snapshot(
                environment,
                config,
                int(seed),
                prefix,
                metadata={"experiment": "ai_rl_final_artifact", "candidate_action": int(candidate_action)},
            )
            capture_ms = (time.perf_counter_ns() - start) / 1_000_000.0
            start = time.perf_counter_ns()
            payload = snapshot.to_json_bytes()
            serialize_ms = (time.perf_counter_ns() - start) / 1_000_000.0
            snapshot_path = output_directory / f"snapshot_seed_{seed}_prefix_{prefix_length}.json"
            snapshot_path.write_bytes(payload)
            worker_output = output_directory / f"restore_seed_{seed}_prefix_{prefix_length}.json"
            started = time.perf_counter_ns()
            subprocess.run(
                [
                    sys.executable,
                    str(worker),
                    "--snapshot",
                    str(snapshot_path),
                    "--action",
                    str(candidate_action),
                    "--output",
                    str(worker_output),
                ],
                cwd=root,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            cross_process_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            restored_payload = json.loads(worker_output.read_text(encoding="utf-8"))
            restored_result = restored_payload["result"]
            service = ContinuationQueryService(config, output_directory / "reference.sqlite")
            try:
                reference, _ = service.full_replay(int(seed), prefix, int(candidate_action))
                from model.continuation_service import TransitionResult

                restored = TransitionResult.from_cache_value(restored_result)
                comparison = compare_transition_results(restored, reference)
            finally:
                service.close()
                for suffix in ("", "-wal", "-shm"):
                    candidate = output_directory / f"reference.sqlite{suffix}"
                    if candidate.exists():
                        candidate.unlink()
            rows.append(
                {
                    "scenario_seed": int(seed),
                    "prefix_length": int(prefix_length),
                    "candidate_action": int(candidate_action),
                    "capture_latency_ms": float(capture_ms),
                    "serialization_latency_ms": float(serialize_ms),
                    "payload_bytes": len(payload),
                    "payload_sha256": _sha256(snapshot_path),
                    "cross_process_restore_latency_ms": float(cross_process_ms),
                    "equivalence_pass": bool(comparison["equivalence_pass"]),
                    "maximum_transition_epsilon": float(comparison["epsilon_transition"]),
                    "snapshot_file": snapshot_path.relative_to(root).as_posix(),
                    "restore_result_file": worker_output.relative_to(root).as_posix(),
                }
            )
    return rows
