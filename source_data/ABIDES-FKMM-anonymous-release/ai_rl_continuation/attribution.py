"""Exact decision-interval economic attribution for ABIDES-FKMM traces.

The contract deliberately uses the decision-start and decision-end midpoints.
It therefore measures a one-decision realized spread/markout, not a universal
market-standard fixed-clock markout.  Terminal liquidation fills are excluded
from regular execution attribution and enter exactly once through ``L_T``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence


ATTRIBUTION_SCHEMA_VERSION = 1
DEFAULT_CLOSURE_TOLERANCE = 1.0e-6


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def fill_event_attribution(
    event: Mapping[str, Any],
    *,
    decision_start_mid: float,
    decision_end_mid: float,
) -> dict[str, Any]:
    """Attribute one non-terminal fill using signed inventory convention."""

    if str(event.get("event_type", "")) != "fill":
        raise ValueError("fill_event_attribution accepts regular fill events only")
    signed_quantity = _finite(event.get("signed_fill_qty", 0.0), "signed_fill_qty")
    fill_quantity = abs(_finite(event.get("fill_qty_abs", 0.0), "fill_qty_abs"))
    fill_price = _finite(event.get("fill_price"), "fill_price")
    start_mid = _finite(decision_start_mid, "decision_start_mid")
    end_mid = _finite(decision_end_mid, "decision_end_mid")
    if fill_quantity <= 0.0 or fill_price <= 0.0:
        raise ValueError("fill quantity and price must be positive")
    if not math.isclose(
        abs(signed_quantity), fill_quantity, rel_tol=0.0, abs_tol=1.0e-9
    ):
        raise ValueError("signed and absolute fill quantities do not match")

    native_mid_available = bool(event.get("native_mid_reference_available", False))
    native_mid = (
        _finite(event.get("mid_reference"), "native mid_reference")
        if native_mid_available
        else None
    )
    start_spread = signed_quantity * (start_mid - fill_price)
    post_fill_markout = signed_quantity * (end_mid - start_mid)
    realized_spread = signed_quantity * (end_mid - fill_price)
    return {
        "run_id": event.get("run_id"),
        "method": event.get("method"),
        "gamma": event.get("gamma"),
        "training_seed": event.get("policy_seed"),
        "scenario_seed": event.get("scenario_seed"),
        "evaluation_split": event.get("evaluation_split"),
        "event_id": event.get("event_id"),
        "decision_index": int(event.get("t_before", 0)),
        "event_sequence": event.get("event_sequence"),
        "exchange_time": event.get("exchange_time"),
        "side": event.get("side"),
        "liquidity_role": event.get("liquidity_role"),
        "signed_fill_quantity": signed_quantity,
        "fill_quantity_abs": fill_quantity,
        "fill_price": fill_price,
        "decision_start_mid": start_mid,
        "decision_end_mid": end_mid,
        "decision_start_spread_capture_pnl": start_spread,
        "post_fill_price_move_pnl": post_fill_markout,
        "adverse_selection_cost": -post_fill_markout,
        "one_decision_realized_spread_pnl": realized_spread,
        "native_fill_time_mid_available": native_mid_available,
        "native_fill_time_mid": native_mid,
        "fill_time_effective_spread_pnl": (
            None
            if native_mid is None
            else signed_quantity * (native_mid - fill_price)
        ),
        "transaction_fee": _finite(
            event.get("transaction_fee_cost", 0.0), "transaction_fee_cost"
        ),
        "maker_rebate": _finite(event.get("maker_rebate", 0.0), "maker_rebate"),
        "order_id": event.get("order_id"),
        "native_order_id": event.get("native_order_id"),
        "action_mapping_fk": event.get("action_mapping_fk"),
        "formal_run_accounting_hash": event.get("formal_run_accounting_hash"),
    }


def attribute_interval(
    step: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
    *,
    closure_tolerance: float = DEFAULT_CLOSURE_TOLERANCE,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return an exact interval identity and its regular-fill contributions."""

    tolerance = _finite(closure_tolerance, "closure_tolerance")
    if tolerance <= 0.0:
        raise ValueError("closure_tolerance must be positive")
    start_mid = _finite(step.get("mid_before"), "mid_before")
    end_mid = _finite(step.get("mid_after"), "mid_after")
    inventory_before = _finite(step.get("inventory_before"), "inventory_before")
    regular_events = [
        event for event in events if str(event.get("event_type", "")) == "fill"
    ]
    terminal_events = [
        event
        for event in events
        if str(event.get("event_type", "")) == "terminal_liquidation"
    ]
    fill_rows = [
        fill_event_attribution(
            event,
            decision_start_mid=start_mid,
            decision_end_mid=end_mid,
        )
        for event in regular_events
    ]

    spread_capture = sum(
        float(row["decision_start_spread_capture_pnl"]) for row in fill_rows
    )
    post_fill_move = sum(float(row["post_fill_price_move_pnl"]) for row in fill_rows)
    inventory_mtm = inventory_before * (end_mid - start_mid)
    realized_spread = spread_capture + post_fill_move
    fee = sum(float(row["transaction_fee"]) for row in fill_rows)
    rebate = sum(float(row["maker_rebate"]) for row in fill_rows)
    terminal_cost = _finite(
        step.get(
            "terminal_liquidation_reward_charge_delta",
            step.get("terminal_liquidation_delta", 0.0),
        ),
        "terminal_liquidation_cost",
    )
    terminal_event_cost = sum(
        _finite(event.get("execution_shortfall_cost", 0.0), "terminal shortfall")
        + _finite(event.get("transaction_fee_cost", 0.0), "terminal fee")
        - _finite(event.get("maker_rebate", 0.0), "terminal rebate")
        for event in terminal_events
    )
    terminal_event_epsilon = abs(terminal_cost - terminal_event_cost)

    attributed_raw = spread_capture + post_fill_move + inventory_mtm
    observed_raw = _finite(step.get("raw_step_reward"), "raw_step_reward")
    raw_epsilon = abs(observed_raw - attributed_raw)
    attributed_fair = attributed_raw + rebate - fee - terminal_cost
    observed_fair = _finite(step.get("step_reward"), "step_reward")
    fair_epsilon = abs(observed_fair - attributed_fair)
    if raw_epsilon > tolerance:
        raise ValueError(
            "Raw MTM attribution does not close: "
            f"epsilon={raw_epsilon}, tolerance={tolerance}"
        )
    if fair_epsilon > tolerance:
        raise ValueError(
            "Fair reward attribution does not close: "
            f"epsilon={fair_epsilon}, tolerance={tolerance}"
        )
    if terminal_event_epsilon > tolerance:
        raise ValueError(
            "Terminal attribution does not close: "
            f"epsilon={terminal_event_epsilon}, tolerance={tolerance}"
        )

    maker_rows = [row for row in fill_rows if row["liquidity_role"] == "maker"]
    taker_rows = [row for row in fill_rows if row["liquidity_role"] == "taker"]
    row = {
        "schema_version": ATTRIBUTION_SCHEMA_VERSION,
        "run_id": step.get("run_id"),
        "method": step.get("method"),
        "gamma": step.get("gamma"),
        "training_seed": step.get("training_seed", step.get("seed")),
        "market_profile": step.get("market_profile"),
        "evaluation_split": step.get("evaluation_split"),
        "scenario_seed": step.get(
            "scenario_seed", step.get("abides_scenario_seed")
        ),
        "decision_index": int(step.get("t", 0)),
        "requested_action": step.get("requested_action"),
        "executed_action": step.get("action"),
        "decision_start_mid": start_mid,
        "decision_end_mid": end_mid,
        "inventory_before": inventory_before,
        "inventory_after_exchange": _finite(
            step.get("exchange_inventory_after", step.get("inventory_after")),
            "inventory_after_exchange",
        ),
        "decision_start_spread_capture_pnl": spread_capture,
        "post_fill_price_move_pnl": post_fill_move,
        "adverse_selection_cost": -post_fill_move,
        "existing_inventory_mtm_pnl": inventory_mtm,
        "one_decision_realized_spread_pnl": realized_spread,
        "maker_rebate": rebate,
        "transaction_fee": fee,
        "net_fee_cost": fee - rebate,
        "terminal_liquidation_cost": terminal_cost,
        "attributed_raw_mtm_delta": attributed_raw,
        "observed_raw_mtm_delta": observed_raw,
        "raw_accounting_closure_epsilon": raw_epsilon,
        "attributed_fair_reward": attributed_fair,
        "observed_fair_reward": observed_fair,
        "fair_accounting_closure_epsilon": fair_epsilon,
        "terminal_event_closure_epsilon": terminal_event_epsilon,
        "closure_tolerance": tolerance,
        "closure_pass": True,
        "fill_count": len(fill_rows),
        "maker_fill_count": len(maker_rows),
        "taker_fill_count": len(taker_rows),
        "maker_fill_quantity_abs": sum(
            float(item["fill_quantity_abs"]) for item in maker_rows
        ),
        "taker_fill_quantity_abs": sum(
            float(item["fill_quantity_abs"]) for item in taker_rows
        ),
        "native_fill_time_mid_available_count": sum(
            bool(item["native_fill_time_mid_available"]) for item in fill_rows
        ),
        "formal_run_accounting_hash": step.get("formal_run_accounting_hash"),
    }
    for fill_row in fill_rows:
        fill_row.update(
            {
                "market_profile": step.get("market_profile"),
                "evaluation_split": step.get("evaluation_split"),
                "requested_action": step.get("requested_action"),
                "executed_action": step.get("action"),
            }
        )
    return row, fill_rows


def attribute_recorded_run(
    *,
    step_rows: Sequence[Mapping[str, Any]],
    event_rows: Sequence[Mapping[str, Any]],
    run_metadata: Mapping[str, Any],
    closure_tolerance: float = DEFAULT_CLOSURE_TOLERANCE,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Attribute a complete frozen-policy episode."""

    events_by_step: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for event in event_rows:
        events_by_step[int(event.get("t_before", 0))].append(event)
    interval_rows: list[dict[str, Any]] = []
    fill_rows: list[dict[str, Any]] = []
    for step in step_rows:
        enriched = {**step, **run_metadata}
        row, fills = attribute_interval(
            enriched,
            events_by_step[int(step.get("t", 0))],
            closure_tolerance=closure_tolerance,
        )
        for fill in fills:
            fill.update(
                {
                    "method": run_metadata.get("method", fill.get("method")),
                    "gamma": run_metadata.get("gamma", fill.get("gamma")),
                    "training_seed": run_metadata.get(
                        "training_seed", fill.get("training_seed")
                    ),
                    "scenario_seed": run_metadata.get(
                        "scenario_seed", fill.get("scenario_seed")
                    ),
                }
            )
        interval_rows.append(row)
        fill_rows.extend(fills)

    sums = {
        "decision_start_spread_capture_pnl": sum(
            float(row["decision_start_spread_capture_pnl"])
            for row in interval_rows
        ),
        "post_fill_price_move_pnl": sum(
            float(row["post_fill_price_move_pnl"]) for row in interval_rows
        ),
        "existing_inventory_mtm_pnl": sum(
            float(row["existing_inventory_mtm_pnl"]) for row in interval_rows
        ),
        "maker_rebate": sum(float(row["maker_rebate"]) for row in interval_rows),
        "transaction_fee": sum(
            float(row["transaction_fee"]) for row in interval_rows
        ),
        "terminal_liquidation_cost": sum(
            float(row["terminal_liquidation_cost"]) for row in interval_rows
        ),
    }
    attributed_pnl = (
        sums["decision_start_spread_capture_pnl"]
        + sums["post_fill_price_move_pnl"]
        + sums["existing_inventory_mtm_pnl"]
        + sums["maker_rebate"]
        - sums["transaction_fee"]
        - sums["terminal_liquidation_cost"]
    )
    observed_pnl = sum(float(row["observed_fair_reward"]) for row in interval_rows)
    episode_epsilon = abs(observed_pnl - attributed_pnl)
    if episode_epsilon > closure_tolerance:
        raise ValueError(
            "Episode attribution does not close: "
            f"epsilon={episode_epsilon}, tolerance={closure_tolerance}"
        )
    inventories = [
        float(row["inventory_after_exchange"]) for row in interval_rows
    ]
    inventory_penalty_rate = _finite(
        run_metadata.get("inventory_penalty_rate", 0.0), "inventory_penalty_rate"
    )
    inventory_penalty = inventory_penalty_rate * sum(value * value for value in inventories)
    episode_row = {
        "schema_version": ATTRIBUTION_SCHEMA_VERSION,
        **dict(run_metadata),
        **sums,
        "adverse_selection_cost": -sums["post_fill_price_move_pnl"],
        "one_decision_realized_spread_pnl": (
            sums["decision_start_spread_capture_pnl"]
            + sums["post_fill_price_move_pnl"]
        ),
        "net_fee_cost": sums["transaction_fee"] - sums["maker_rebate"],
        "attributed_terminal_pnl": attributed_pnl,
        "observed_terminal_pnl": observed_pnl,
        "episode_accounting_closure_epsilon": episode_epsilon,
        "maximum_interval_closure_epsilon": max(
            max(
                float(row["raw_accounting_closure_epsilon"]),
                float(row["fair_accounting_closure_epsilon"]),
                float(row["terminal_event_closure_epsilon"]),
            )
            for row in interval_rows
        ),
        "closure_tolerance": closure_tolerance,
        "closure_pass": True,
        "inventory_penalty": inventory_penalty,
        "canonical_objective": observed_pnl - inventory_penalty,
        "mean_abs_inventory": sum(abs(value) for value in inventories)
        / len(inventories),
        "inventory_variance": (
            sum(
                (value - sum(inventories) / len(inventories)) ** 2
                for value in inventories
            )
            / len(inventories)
        ),
        "fill_count": len(fill_rows),
        "maker_fill_count": sum(
            row["liquidity_role"] == "maker" for row in fill_rows
        ),
        "taker_fill_count": sum(
            row["liquidity_role"] == "taker" for row in fill_rows
        ),
        "native_fill_time_mid_available_count": sum(
            bool(row["native_fill_time_mid_available"]) for row in fill_rows
        ),
    }
    return episode_row, interval_rows, fill_rows
