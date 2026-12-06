from __future__ import annotations

import json
from pathlib import Path

from model.config import BenchmarkConfig, deterministic_action_sequence
from model.continuation_service import ContinuationQueryService, compare_transition_results
from model.portable_snapshot import (
    PortableReplaySnapshot,
    capture_portable_replay_snapshot,
    restore_portable_replay_snapshot,
)


def _config() -> BenchmarkConfig:
    return BenchmarkConfig(
        background_config_extra_kvargs={
            "num_noise_agents": 0,
            "num_value_agents": 1,
            "num_momentum_agents": 0,
            "execution_agents": False,
            "mm_pov": 0.01,
            "mm_min_order_size": 1,
            "mm_num_ticks": 5,
        }
    )


def test_portable_replay_snapshot_round_trip(tmp_path: Path) -> None:
    config = _config()
    prefix = deterministic_action_sequence(10)
    service = ContinuationQueryService(config, tmp_path / "cache.sqlite")
    try:
        environment = service.replay_prefix(208, prefix)
        reference = service.candidate_from_prefix_environment(environment, 208, prefix, 4)
        snapshot = capture_portable_replay_snapshot(environment, config, 208, prefix)
        encoded = snapshot.to_json_bytes()
        assert b"replay_restore" in encoded
        decoded = PortableReplaySnapshot.from_json_bytes(encoded)
        restored = restore_portable_replay_snapshot(decoded)
        candidate = service.candidate_from_prefix_environment(restored, 208, prefix, 4)
        assert compare_transition_results(candidate, reference)["equivalence_pass"]
    finally:
        service.close()


def test_portable_replay_snapshot_rejects_tampered_prefix(tmp_path: Path) -> None:
    config = _config()
    prefix = deterministic_action_sequence(5)
    service = ContinuationQueryService(config, tmp_path / "cache.sqlite")
    try:
        environment = service.replay_prefix(208, prefix)
        snapshot = capture_portable_replay_snapshot(environment, config, 208, prefix)
        payload = json.loads(snapshot.to_json_bytes().decode("utf-8"))
        payload["action_prefix"][0] = 8
        tampered = (json.dumps(payload) + "\n").encode("utf-8")
        try:
            PortableReplaySnapshot.from_json_bytes(tampered)
        except ValueError as exc:
            assert "action-prefix hash mismatch" in str(exc)
        else:
            raise AssertionError("tampered portable snapshot was accepted")
    finally:
        service.close()
