"""Portable pure-data replay snapshots for ABIDES-FKMM benchmarks.

The snapshot deliberately stores no live Python objects.  It captures the
frozen environment configuration, scenario seed, executable action prefix,
and a state-surface digest.  Restore reconstructs a fresh runtime by replaying
the prefix, then verifies the digest before the restored runtime may be used.

This is the portable ``replay_restore`` contract.  It is not presented as a
constant-time full-runtime serializer; the benchmark reports that distinction
explicitly against the live-object deep-copy reference checkpoint.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from abides_fkmm import canonical_hash, stable_config_hash
from .config import BenchmarkConfig, make_environment
from .continuation_service import _state_digest

PORTABLE_REPLAY_SNAPSHOT_SCHEMA_VERSION = 1


def _normalise_config_payload(payload: dict[str, Any]) -> dict[str, Any]:
    value = dict(payload)
    for key in ("scenario_seeds", "continuation_prefixes", "candidate_actions"):
        if key in value:
            value[key] = tuple(int(x) for x in value[key])
    return value


@dataclass(frozen=True)
class PortableReplaySnapshot:
    snapshot_schema_version: int
    snapshot_mode: str
    environment_config: dict[str, Any]
    environment_config_hash: str
    scenario_seed: int
    stage_t: int
    action_prefix: tuple[int, ...]
    action_prefix_hash: str
    state_digest: str
    observation_surface: dict[str, float]
    metadata: dict[str, Any]

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["action_prefix"] = list(self.action_prefix)
        return payload

    def to_json_bytes(self) -> bytes:
        self.validate()
        return (
            json.dumps(
                self.to_payload(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

    @classmethod
    def from_json_bytes(cls, data: bytes) -> "PortableReplaySnapshot":
        raw = json.loads(data.decode("utf-8"))
        raw["action_prefix"] = tuple(int(x) for x in raw["action_prefix"])
        snapshot = cls(**raw)
        snapshot.validate()
        return snapshot

    def validate(self) -> None:
        if int(self.snapshot_schema_version) != PORTABLE_REPLAY_SNAPSHOT_SCHEMA_VERSION:
            raise ValueError("unsupported portable replay snapshot schema")
        if self.snapshot_mode != "replay_restore":
            raise ValueError("portable snapshot mode must be replay_restore")
        if int(self.stage_t) != len(self.action_prefix):
            raise ValueError("stage_t must equal action-prefix length")
        if int(self.stage_t) < 0:
            raise ValueError("stage_t must be nonnegative")
        expected_prefix_hash = canonical_hash(list(self.action_prefix))
        if self.action_prefix_hash != expected_prefix_hash:
            raise ValueError("action-prefix hash mismatch")
        expected_config_hash = stable_config_hash(
            BenchmarkConfig(**_normalise_config_payload(self.environment_config)).environment_kwargs()
        )
        if self.environment_config_hash != expected_config_hash:
            raise ValueError("environment-config hash mismatch")
        if not self.state_digest:
            raise ValueError("state digest is required")
        # JSON serialization is the pure-data gate.
        json.dumps(self.to_payload(), ensure_ascii=False, allow_nan=False)


def _observation_surface(environment: Any) -> dict[str, float]:
    info = environment.raw_state_to_info(environment.gym_agent.get_raw_state())
    return {
        "inventory": float(info.get("exchange_inventory", 0.0)),
        "cash": float(info.get("cash", 0.0)),
        "best_bid": float(info.get("best_bid", 0.0)),
        "best_ask": float(info.get("best_ask", 0.0)),
        "midprice": float(info.get("midprice", 0.0)),
        "kernel_time_ns": float(getattr(environment.kernel, "current_time", 0)),
        "step_index": float(getattr(environment, "step_index", 0)),
    }


def capture_portable_replay_snapshot(
    environment: Any,
    config: BenchmarkConfig,
    scenario_seed: int,
    action_prefix: tuple[int, ...],
    *,
    metadata: dict[str, Any] | None = None,
) -> PortableReplaySnapshot:
    payload = asdict(config)
    snapshot = PortableReplaySnapshot(
        snapshot_schema_version=PORTABLE_REPLAY_SNAPSHOT_SCHEMA_VERSION,
        snapshot_mode="replay_restore",
        environment_config=payload,
        environment_config_hash=stable_config_hash(config.environment_kwargs()),
        scenario_seed=int(scenario_seed),
        stage_t=len(action_prefix),
        action_prefix=tuple(int(x) for x in action_prefix),
        action_prefix_hash=canonical_hash(list(action_prefix)),
        state_digest=_state_digest(environment),
        observation_surface=_observation_surface(environment),
        metadata=dict(metadata or {}),
    )
    snapshot.validate()
    return snapshot


def restore_portable_replay_snapshot(snapshot: PortableReplaySnapshot):
    snapshot.validate()
    config = BenchmarkConfig(**_normalise_config_payload(snapshot.environment_config))
    environment = make_environment(config)
    environment.reset(seed=int(snapshot.scenario_seed))
    for action in snapshot.action_prefix:
        environment.step(int(action))
    restored_digest = _state_digest(environment)
    if restored_digest != snapshot.state_digest:
        raise RuntimeError(
            "portable replay restore failed state-digest equivalence: "
            f"expected={snapshot.state_digest}, actual={restored_digest}"
        )
    return environment
