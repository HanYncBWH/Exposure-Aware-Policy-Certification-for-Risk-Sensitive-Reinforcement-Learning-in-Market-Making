"""Exact reference continuation-query service for benchmark evaluation.

The current public FKMM package contains versioned pure-data snapshot schemas
and a persistent transition cache.  This module supplies a benchmark reference
implementation that captures a live Python runtime by exact deep copy.  The
benchmark always compares accelerated results with an independently executed
full replay and reports the equivalence gate.  It does not claim that live
object deep copies are the archival snapshot format used by the paper.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
import tracemalloc
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .bootstrap import bootstrap, enable_exact_deepcopy
from .config import BenchmarkConfig, make_environment
from .runtime_state import ABIDESGlobalCounters, capture_global_counters, restore_global_counters

bootstrap()
enable_exact_deepcopy()

from abides_fkmm import (
    PersistentTransitionCache,
    canonical_hash,
    contract_sha256,
    stable_config_hash,
)


# A bounded process-local cache is safe because CheckpointRecord environments
# are immutable templates: every continuation restores by deep-copy.  The
# 64-entry LRU retains the 50 train + 10 validation ladders while evicting
# earlier ID/OOD entries from the initial all-split generation.
_CHECKPOINT_LADDER_CACHE: OrderedDict[str, dict[int, "CheckpointRecord"]] = (
    OrderedDict()
)
_CHECKPOINT_LADDER_CACHE_LIMIT = 64


def clear_checkpoint_ladder_cache() -> None:
    """Clear only the process-local immutable ladder acceleration cache."""

    _CHECKPOINT_LADDER_CACHE.clear()


@dataclass(frozen=True)
class TransitionResult:
    scenario_seed: int
    prefix: tuple[int, ...]
    candidate_action: int
    observation: tuple[float, ...]
    effective_action: int
    submitted_orders: tuple[dict[str, Any], ...]
    fills: tuple[dict[str, Any], ...]
    inventory: float
    cash: float
    reward: float
    event_hash: str
    terminal: bool
    best_bid: float
    best_ask: float
    midprice: float
    kernel_time_ns: int

    def cache_value(self) -> dict[str, Any]:
        return {
            "scenario_seed": self.scenario_seed,
            "prefix": self.prefix,
            "candidate_action": self.candidate_action,
            "observation": self.observation,
            "effective_action": self.effective_action,
            "submitted_orders": self.submitted_orders,
            "fills": self.fills,
            "inventory": self.inventory,
            "cash": self.cash,
            "reward": self.reward,
            "event_hash": self.event_hash,
            "terminal": self.terminal,
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "midprice": self.midprice,
            "kernel_time_ns": self.kernel_time_ns,
        }

    @classmethod
    def from_cache_value(cls, value: dict[str, Any]) -> "TransitionResult":
        payload = dict(value)
        payload["prefix"] = tuple(int(x) for x in payload["prefix"])
        payload["observation"] = tuple(float(x) for x in payload["observation"])
        payload["submitted_orders"] = tuple(dict(x) for x in payload["submitted_orders"])
        payload["fills"] = tuple(dict(x) for x in payload["fills"])
        return cls(**payload)


@dataclass
class CheckpointRecord:
    stage: int
    prefix: tuple[int, ...]
    environment: Any
    capture_digest: str
    counters: ABIDESGlobalCounters
    memory_bytes_estimate: int


def _normalise_event(event: dict[str, Any]) -> dict[str, Any]:
    return {
        "event_type": event.get("event_type"),
        "event_source": event.get("event_source"),
        "exchange_time": event.get("exchange_time"),
        "native_event_sequence": event.get(
            "native_event_sequence", event.get("exchange_event_sequence")
        ),
        "order_id": event.get("order_id"),
        "native_order_id": event.get("native_order_id", event.get("order_id")),
        "side": event.get("side"),
        "liquidity_role": event.get("liquidity_role"),
        "fill_qty_abs": event.get("fill_qty_abs", event.get("fill_quantity", 0)),
        "signed_fill_qty": event.get(
            "signed_fill_qty", event.get("signed_fill_quantity", 0)
        ),
        "fill_price": event.get("fill_price"),
        "limit_price": event.get("limit_price"),
        "cancelled_qty": event.get(
            "cancelled_qty", event.get("cancelled_quantity", 0)
        ),
        "pre_orderbook_hash": event.get("pre_orderbook_hash"),
        "post_orderbook_hash": event.get("post_orderbook_hash"),
    }


def _event_hash(events: Iterable[dict[str, Any]]) -> str:
    return canonical_hash([_normalise_event(dict(row)) for row in events])


def _state_digest(environment: Any) -> str:
    info = environment.raw_state_to_info(environment.gym_agent.get_raw_state())
    queue = getattr(environment.kernel, "messages", None)
    queue_length = len(queue) if queue is not None and hasattr(queue, "__len__") else None
    payload = {
        "step_index": int(environment.step_index),
        "kernel_time": int(getattr(environment.kernel, "current_time", 0)),
        "queue_length": queue_length,
        "inventory": float(info.get("exchange_inventory", 0.0)),
        "cash": float(info.get("cash", 0.0)),
        "best_bid": float(info.get("best_bid", 0.0)),
        "best_ask": float(info.get("best_ask", 0.0)),
        "midprice": float(info.get("midprice", 0.0)),
        "orders": sorted(
            [
                {
                    "order_id": int(getattr(order, "order_id", -1)),
                    "quantity": int(getattr(order, "quantity", 0)),
                    "limit_price": getattr(order, "limit_price", None),
                    "side": str(getattr(order, "side", "")),
                }
                for order in getattr(environment.gym_agent, "orders", {}).values()
            ],
            key=lambda row: row["order_id"],
        ),
    }
    return canonical_hash(payload)


def _deep_size(value: Any) -> int:
    seen: set[int] = set()

    def visit(obj: Any) -> int:
        identifier = id(obj)
        if identifier in seen:
            return 0
        seen.add(identifier)
        if isinstance(obj, (str, bytes, bytearray, int, float, bool, type(None))):
            return sys.getsizeof(obj)
        if isinstance(obj, np.ndarray):
            return int(sys.getsizeof(obj) + obj.nbytes)
        if isinstance(obj, dict):
            items = list(obj.items())
            return sys.getsizeof(obj) + sum(visit(k) + visit(v) for k, v in items)
        if isinstance(obj, (list, tuple, set, frozenset)):
            return sys.getsizeof(obj) + sum(visit(item) for item in list(obj))
        if isinstance(obj, type(sys)):
            return 0
        if hasattr(obj, "__dict__"):
            try:
                namespace = dict(vars(obj))
            except Exception:
                return sys.getsizeof(obj)
            return sys.getsizeof(obj) + visit(namespace)
        return sys.getsizeof(obj)

    return int(visit(value))


def _clone_environment(environment: Any) -> Any:
    return copy.deepcopy(environment)


def _extract_result(
    environment: Any,
    scenario_seed: int,
    prefix: tuple[int, ...],
    candidate_action: int,
    step_output: tuple[Any, float, bool, dict[str, Any]],
) -> TransitionResult:
    observation, reward, done, info = step_output
    events = [dict(row) for row in info.get("exchange_events", ())]
    fills = tuple(
        _normalise_event(row) for row in events if row.get("event_type") == "fill"
    )
    action_mapping = dict(info.get("action_mapping", {}))
    return TransitionResult(
        scenario_seed=int(scenario_seed),
        prefix=tuple(prefix),
        candidate_action=int(candidate_action),
        observation=tuple(np.asarray(observation, dtype=float).reshape(-1).tolist()),
        effective_action=int(action_mapping.get("executable_action_id", candidate_action)),
        submitted_orders=tuple(dict(row) for row in info.get("executable_orders", ())),
        fills=fills,
        inventory=float(info.get("exchange_inventory", 0.0)),
        cash=float(info.get("cash", 0.0)),
        reward=float(reward),
        event_hash=_event_hash(events),
        terminal=bool(done),
        best_bid=float(info.get("best_bid", 0.0)),
        best_ask=float(info.get("best_ask", 0.0)),
        midprice=float(info.get("midprice", 0.0)),
        kernel_time_ns=int(getattr(environment.kernel, "current_time", 0)),
    )


def compare_transition_results(
    accelerated: TransitionResult,
    reference: TransitionResult,
    tolerance: float = 1.0e-9,
) -> dict[str, Any]:
    numeric_pairs = [
        (accelerated.inventory, reference.inventory),
        (accelerated.cash, reference.cash),
        (accelerated.reward, reference.reward),
        (accelerated.best_bid, reference.best_bid),
        (accelerated.best_ask, reference.best_ask),
        (accelerated.midprice, reference.midprice),
    ]
    numeric_pairs.extend(zip(accelerated.observation, reference.observation))
    epsilon = max((abs(float(a) - float(b)) for a, b in numeric_pairs), default=0.0)
    exact = {
        "effective_action": accelerated.effective_action == reference.effective_action,
        "submitted_orders": accelerated.submitted_orders == reference.submitted_orders,
        "fills": accelerated.fills == reference.fills,
        "event_hash": accelerated.event_hash == reference.event_hash,
        "terminal": accelerated.terminal == reference.terminal,
        "kernel_time": accelerated.kernel_time_ns == reference.kernel_time_ns,
    }
    passed = bool(epsilon <= tolerance and all(exact.values()))
    return {
        "epsilon_transition": float(epsilon),
        "equivalence_pass": passed,
        **{f"exact_{key}": value for key, value in exact.items()},
    }


class ContinuationQueryService:
    def __init__(
        self,
        config: BenchmarkConfig | None = None,
        persistent_cache_path: str | os.PathLike[str] | None = None,
        *,
        reuse_checkpoint_ladders: bool = False,
        measure_checkpoint_memory: bool = True,
    ) -> None:
        self.config = config or BenchmarkConfig()
        self.memory_cache: dict[tuple[Any, ...], TransitionResult] = {}
        cache_path = Path(persistent_cache_path or "transition_cache.sqlite").resolve()
        namespace = stable_config_hash(self.config.environment_kwargs())
        self.persistent_cache = PersistentTransitionCache(cache_path, namespace)
        self.checkpoints: dict[int, dict[int, CheckpointRecord]] = {}
        self.restore_attempts = 0
        self.restore_successes = 0
        self.earlier_checkpoint_fallbacks = 0
        self.full_replay_fallbacks = 0
        self.reuse_checkpoint_ladders = bool(reuse_checkpoint_ladders)
        self.measure_checkpoint_memory = bool(measure_checkpoint_memory)
        self.last_checkpoint_ladder_cache_hit = False

    @staticmethod
    def key(scenario_seed: int, prefix: tuple[int, ...], action: int) -> tuple[Any, ...]:
        return int(scenario_seed), tuple(int(x) for x in prefix), int(action)

    def build_checkpoint_ladder(
        self,
        scenario_seed: int,
        full_action_sequence: tuple[int, ...],
        checkpoint_interval: int | None = None,
    ) -> dict[int, CheckpointRecord]:
        interval = int(checkpoint_interval or self.config.checkpoint_interval)
        cache_key = canonical_hash(
            {
                "config": self.config.environment_kwargs(),
                "scenario_seed": int(scenario_seed),
                "full_action_sequence": list(map(int, full_action_sequence)),
                "checkpoint_interval": interval,
                "action_contract_sha256": contract_sha256(),
            }
        )
        if self.reuse_checkpoint_ladders and cache_key in _CHECKPOINT_LADDER_CACHE:
            ladder = _CHECKPOINT_LADDER_CACHE.pop(cache_key)
            _CHECKPOINT_LADDER_CACHE[cache_key] = ladder
            self.checkpoints[int(scenario_seed)] = ladder
            self.last_checkpoint_ladder_cache_hit = True
            return ladder
        self.last_checkpoint_ladder_cache_hit = False
        environment = make_environment(self.config)
        environment.reset(seed=int(scenario_seed))
        ladder: dict[int, CheckpointRecord] = {
            0: CheckpointRecord(
                stage=0,
                prefix=(),
                environment=_clone_environment(environment),
                capture_digest=_state_digest(environment),
                counters=capture_global_counters(),
                memory_bytes_estimate=0,
            )
        }
        if self.measure_checkpoint_memory:
            ladder[0].memory_bytes_estimate = _deep_size(ladder[0].environment)
        for stage, action in enumerate(full_action_sequence, start=1):
            environment.step(int(action))
            if stage % interval == 0:
                clone = _clone_environment(environment)
                ladder[stage] = CheckpointRecord(
                    stage=stage,
                    prefix=tuple(full_action_sequence[:stage]),
                    environment=clone,
                    capture_digest=_state_digest(clone),
                    counters=capture_global_counters(),
                    memory_bytes_estimate=(
                        _deep_size(clone) if self.measure_checkpoint_memory else 0
                    ),
                )
        self.checkpoints[int(scenario_seed)] = ladder
        if self.reuse_checkpoint_ladders:
            _CHECKPOINT_LADDER_CACHE[cache_key] = ladder
            while len(_CHECKPOINT_LADDER_CACHE) > _CHECKPOINT_LADDER_CACHE_LIMIT:
                _CHECKPOINT_LADDER_CACHE.popitem(last=False)
        return ladder

    def replay_prefix(self, scenario_seed: int, prefix: tuple[int, ...]) -> Any:
        """Build a fresh environment by replaying the complete prefix from seed."""
        environment = make_environment(self.config)
        environment.reset(seed=int(scenario_seed))
        for action in prefix:
            environment.step(int(action))
        environment._benchmark_global_counters = capture_global_counters()
        return environment

    def candidate_from_prefix_environment(
        self,
        prefix_environment: Any,
        scenario_seed: int,
        prefix: tuple[int, ...],
        candidate_action: int,
    ) -> TransitionResult:
        """Evaluate one candidate from an independently full-replayed prefix."""
        environment = _clone_environment(prefix_environment)
        counters = getattr(
            prefix_environment, "_benchmark_global_counters", capture_global_counters()
        )
        restore_global_counters(counters)
        output = environment.step(int(candidate_action))
        return _extract_result(environment, scenario_seed, prefix, candidate_action, output)

    def full_replay(
        self, scenario_seed: int, prefix: tuple[int, ...], candidate_action: int
    ) -> tuple[TransitionResult, int]:
        environment = self.replay_prefix(scenario_seed, prefix)
        output = environment.step(int(candidate_action))
        return _extract_result(environment, scenario_seed, prefix, candidate_action, output), len(prefix)

    def restore_prefix_environment(
        self,
        scenario_seed: int,
        prefix: tuple[int, ...],
        *,
        verify_equivalence_gate: bool = True,
    ) -> tuple[Any, int, int, bool, bool]:
        """Restore one prefix once so several candidate actions can share it.

        The public continuation benchmark historically restored a checkpoint for
        every candidate action.  AI planning and dense counterfactual target
        construction instead evaluate all actions from one common branch state.
        This method exposes that scientifically relevant batch primitive while
        preserving the same state-digest gate and full-replay fallback.

        Returns ``(environment, replayed_steps, checkpoint_stage,
        fallback_used, gate_passed)``.  The returned environment carries the
        process-global ABIDES counters at the branch point so independent clones
        can reproduce identical order and message identifiers.

        ``verify_equivalence_gate=False`` exists only for controlled fault
        injection.  Production callers must leave the gate enabled.
        """

        ladder = self.checkpoints.get(int(scenario_seed))
        if ladder is None:
            ladder = self.build_checkpoint_ladder(int(scenario_seed), prefix)
        eligible = sorted((stage for stage in ladder if stage <= len(prefix)), reverse=True)
        self.restore_attempts += 1
        for position, stage in enumerate(eligible):
            checkpoint = ladder[stage]
            restored = _clone_environment(checkpoint.environment)
            restore_global_counters(checkpoint.counters)
            gate_passed = _state_digest(restored) == checkpoint.capture_digest
            if verify_equivalence_gate and not gate_passed:
                if position == 0:
                    self.earlier_checkpoint_fallbacks += 1
                continue
            if gate_passed:
                self.restore_successes += 1
            for action in prefix[stage:]:
                restored.step(int(action))
            restored._benchmark_global_counters = capture_global_counters()
            return restored, len(prefix) - stage, stage, position > 0, gate_passed
        self.full_replay_fallbacks += 1
        restored = self.replay_prefix(scenario_seed, prefix)
        return restored, len(prefix), 0, True, True

    def checkpoint_tail(
        self, scenario_seed: int, prefix: tuple[int, ...], candidate_action: int
    ) -> tuple[TransitionResult, int, int, bool]:
        restored, replayed, stage, fallback, _gate = self.restore_prefix_environment(
            scenario_seed, prefix
        )
        counters = getattr(restored, "_benchmark_global_counters", capture_global_counters())
        restore_global_counters(counters)
        output = restored.step(int(candidate_action))
        result = _extract_result(restored, scenario_seed, prefix, candidate_action, output)
        return result, replayed, stage, fallback

    def memory_get(self, key: tuple[Any, ...]) -> TransitionResult | None:
        return self.memory_cache.get(key)

    def memory_put(self, key: tuple[Any, ...], value: TransitionResult) -> None:
        self.memory_cache[key] = value

    def persistent_get(self, key: tuple[Any, ...]) -> TransitionResult | None:
        value = self.persistent_cache.get(key)
        return None if value is None else TransitionResult.from_cache_value(value)

    def persistent_put(self, key: tuple[Any, ...], value: TransitionResult) -> None:
        self.persistent_cache.put(key, value.cache_value())

    def stats(self) -> dict[str, Any]:
        checkpoint_bytes = sum(
            record.memory_bytes_estimate
            for ladder in self.checkpoints.values()
            for record in ladder.values()
        )
        stats = {
            "restore_attempts": int(self.restore_attempts),
            "restore_successes": int(self.restore_successes),
            "restore_success_rate": (
                float(self.restore_successes / self.restore_attempts)
                if self.restore_attempts
                else math.nan
            ),
            "earlier_checkpoint_fallbacks": int(self.earlier_checkpoint_fallbacks),
            "full_replay_fallbacks": int(self.full_replay_fallbacks),
            "memory_cache_entries": len(self.memory_cache),
            "checkpoint_memory_bytes_estimate": int(checkpoint_bytes),
            "checkpoint_ladder_cache_enabled": self.reuse_checkpoint_ladders,
            "last_checkpoint_ladder_cache_hit": self.last_checkpoint_ladder_cache_hit,
            "process_checkpoint_ladder_cache_entries": len(
                _CHECKPOINT_LADDER_CACHE
            ),
            "checkpoint_memory_measurement_enabled": self.measure_checkpoint_memory,
        }
        stats.update(self.persistent_cache.stats())
        try:
            stats["persistent_cache_file_bytes"] = int(self.persistent_cache.path.stat().st_size)
        except OSError:
            stats["persistent_cache_file_bytes"] = 0
        return stats

    def close(self) -> None:
        self.persistent_cache.close()
