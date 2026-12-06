"""Minimal Raw-ABIDES market-making adapter used as an empirical baseline.

This adapter directly drives the same ABIDES kernel and FKMM executable action
mapping but does not use TraceRunner, the canonical event/step/run ledger,
continuation caches, or artifact validators.  It represents the amount of
custom glue a study must provide when using raw ABIDES through a task-specific
Gym interruption interface.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .bootstrap import bootstrap
from .config import BenchmarkConfig, make_environment

bootstrap()

from abides_fkmm import canonical_hash


@dataclass(frozen=True)
class RawRun:
    scenario_seed: int
    actions: tuple[int, ...]
    rows: tuple[dict[str, Any], ...]
    elapsed_seconds: float
    terminal_row: dict[str, Any]


def _normalise_event(event: dict[str, Any]) -> dict[str, Any]:
    native_order_id = event.get("native_order_id", event.get("order_id"))
    exchange_time = event.get("exchange_time")
    fill_price = event.get("fill_price")
    limit_price = event.get("limit_price")
    return {
        "event_type": event.get("event_type"),
        "event_source": event.get("event_source"),
        "exchange_time": None if exchange_time is None else int(exchange_time),
        "order_id": None if native_order_id is None else int(native_order_id),
        "native_order_id": None if native_order_id is None else int(native_order_id),
        "side": event.get("side"),
        "liquidity_role": event.get("liquidity_role"),
        "fill_qty_abs": float(event.get("fill_qty_abs", event.get("fill_quantity", 0)) or 0),
        "signed_fill_qty": float(
            event.get("signed_fill_qty", event.get("signed_fill_quantity", 0)) or 0
        ),
        "fill_price": None if fill_price is None else float(fill_price),
        "limit_price": None if limit_price is None else float(limit_price),
        "cancelled_qty": float(
            event.get("cancelled_qty", event.get("cancelled_quantity", 0)) or 0
        ),
        "pre_orderbook_hash": event.get("pre_orderbook_hash"),
        "post_orderbook_hash": event.get("post_orderbook_hash"),
    }


def _event_digest(events: list[dict[str, Any]]) -> str:
    return canonical_hash([_normalise_event(dict(event)) for event in events])


class RawABIDESMMAdapter:
    """Direct executor with only the fields required for baseline comparison."""

    def __init__(self, config: BenchmarkConfig | None = None) -> None:
        self.config = config or BenchmarkConfig()

    def run(self, scenario_seed: int, actions: Iterable[int]) -> RawRun:
        action_tuple = tuple(int(value) for value in actions)
        environment = make_environment(self.config)
        started = time.perf_counter()
        observation = environment.reset(seed=int(scenario_seed))
        rows: list[dict[str, Any]] = []
        done = False
        for decision_index, action in enumerate(action_tuple):
            if done:
                break
            observation, reward, done, info = environment.step(int(action))
            events = [dict(row) for row in info.get("exchange_events", ())]
            fills = [row for row in events if row.get("event_type") == "fill"]
            kernel_time = int(getattr(environment.kernel, "current_time", 0))
            rows.append(
                {
                    "decision_index": int(decision_index),
                    "action": int(action),
                    "effective_action": int(
                        info.get("action_mapping", {}).get(
                            "executable_action_id", action
                        )
                    ),
                    "observation": np.asarray(observation, dtype=float)
                    .reshape(-1)
                    .tolist(),
                    "reward": float(reward),
                    "done": bool(done),
                    "best_bid": float(info.get("best_bid", 0.0)),
                    "best_ask": float(info.get("best_ask", 0.0)),
                    "quoted_bid": info.get("quoted_bid"),
                    "quoted_ask": info.get("quoted_ask"),
                    "bid_depth_top": float(info.get("bid_depth_top", 0.0)),
                    "ask_depth_top": float(info.get("ask_depth_top", 0.0)),
                    "bid_depth_3": float(info.get("bid_depth_3", 0.0)),
                    "ask_depth_3": float(info.get("ask_depth_3", 0.0)),
                    "midprice": float(info.get("midprice", 0.0)),
                    "cash": float(info.get("cash", 0.0)),
                    "inventory": float(info.get("exchange_inventory", 0.0)),
                    "submitted_orders": list(info.get("executable_orders", ())),
                    "fill_count": len(fills),
                    "fills": fills,
                    "event_digest": _event_digest(events),
                    "kernel_time_ns": kernel_time,
                    "maker_fill_count": int(info.get("maker_fill_event_count", 0)),
                    "taker_fill_count": int(info.get("taker_fill_event_count", 0)),
                }
            )
        terminal_reward, terminal_info = environment.finalize_episode()
        terminal_row = {
            "terminal_reward": float(terminal_reward),
            "terminal_pnl": float(terminal_info.get("terminal_pnl", 0.0)),
            "terminal_cash": float(terminal_info.get("fair_cash", 0.0)),
            "terminal_inventory": float(terminal_info.get("inventory", 0.0)),
            "terminal_mid": float(terminal_info.get("midprice", 0.0)),
            "kernel_time_ns": int(getattr(environment.kernel, "current_time", 0)),
        }
        return RawRun(
            scenario_seed=int(scenario_seed),
            actions=action_tuple,
            rows=tuple(rows),
            elapsed_seconds=float(time.perf_counter() - started),
            terminal_row=terminal_row,
        )
