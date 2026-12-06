from __future__ import annotations

import math

from ai_rl_continuation.attribution import (
    attribute_interval,
    attribute_recorded_run,
    fill_event_attribution,
)


def _fill(
    *,
    signed_quantity: float,
    price: float,
    role: str,
    fee: float = 0.0,
    rebate: float = 0.0,
) -> dict[str, object]:
    return {
        "run_id": "r",
        "event_id": f"f-{signed_quantity}-{price}",
        "event_type": "fill",
        "t_before": 0,
        "signed_fill_qty": signed_quantity,
        "fill_qty_abs": abs(signed_quantity),
        "fill_price": price,
        "liquidity_role": role,
        "transaction_fee_cost": fee,
        "maker_rebate": rebate,
        "native_mid_reference_available": False,
        "mid_reference": 100.0,
    }


def test_fill_decomposition_uses_signed_inventory_and_explicit_mid_availability() -> None:
    buy = fill_event_attribution(
        _fill(signed_quantity=2.0, price=99.0, role="maker"),
        decision_start_mid=100.0,
        decision_end_mid=101.0,
    )
    assert buy["decision_start_spread_capture_pnl"] == 2.0
    assert buy["post_fill_price_move_pnl"] == 2.0
    assert buy["one_decision_realized_spread_pnl"] == 4.0
    assert buy["fill_time_effective_spread_pnl"] is None


def test_interval_and_episode_accounting_close_with_multiple_fills_and_terminal() -> None:
    events = [
        _fill(
            signed_quantity=2.0,
            price=99.0,
            role="maker",
            rebate=0.03168,
        ),
        _fill(
            signed_quantity=-1.0,
            price=102.0,
            role="taker",
            fee=0.000102,
        ),
        {
            "run_id": "r",
            "event_id": "terminal",
            "event_type": "terminal_liquidation",
            "t_before": 0,
            "signed_fill_qty": -4.0,
            "fill_qty_abs": 4.0,
            "fill_price": 100.0,
            "liquidity_role": "taker",
            "transaction_fee_cost": 0.0004,
            "maker_rebate": 0.0,
            "execution_shortfall_cost": 4.0,
        },
    ]
    # q0=3, dm=1: IMTM=3; fill terms are 4 and 1, so raw=8.
    fair_reward = 8.0 + 0.03168 - 0.000102 - 4.0004
    step = {
        "run_id": "r",
        "method": "test",
        "gamma": 0.0,
        "seed": 0,
        "abides_scenario_seed": 7,
        "t": 0,
        "action": 0,
        "mid_before": 100.0,
        "mid_after": 101.0,
        "inventory_before": 3.0,
        "inventory_after": 0.0,
        "exchange_inventory_after": 4.0,
        "raw_step_reward": 8.0,
        "step_reward": fair_reward,
        "terminal_liquidation_reward_charge_delta": 4.0004,
    }
    interval, fills = attribute_interval(step, events)
    assert len(fills) == 2
    assert math.isclose(interval["existing_inventory_mtm_pnl"], 3.0)
    assert math.isclose(interval["attributed_raw_mtm_delta"], 8.0)
    assert interval["closure_pass"]

    episode, intervals, episode_fills = attribute_recorded_run(
        step_rows=[step],
        event_rows=events,
        run_metadata={
            "market_profile": "synthetic",
            "evaluation_split": "unit",
            "training_seed": 0,
            "scenario_seed": 7,
            "inventory_penalty_rate": 0.02,
        },
    )
    assert len(intervals) == 1
    assert len(episode_fills) == 2
    assert math.isclose(episode["observed_terminal_pnl"], fair_reward)
    assert episode["episode_accounting_closure_epsilon"] <= 1.0e-6
    assert math.isclose(episode["inventory_penalty"], 0.32)
