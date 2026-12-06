from __future__ import annotations

import csv
import importlib
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .action_contract import (
    FLAT_LIQUIDATE_FALLBACK_ACTION_ID,
    INVENTORY_ZERO_TOLERANCE,
    LIQUIDATE_ACTION_ID,
)
from .accounting import (
    FillAccounting,
    TerminalAccounting,
    calculate_fill_accounting,
    calculate_terminal_accounting,
)
from .trace_records import (
    canonical_action_id,
    canonical_action_mapping_hash,
    canonical_tensor_action_hash,
    exact_integer,
)

try:
    from abides_gym.envs.markets_environment import AbidesGymMarketsEnv as _ABIDES_GYM_MARKETS_ENV_BASE
except Exception:  # pragma: no cover - available after ABIDES import path is installed
    _ABIDES_GYM_MARKETS_ENV_BASE = object


ACTION_TO_LEVELS: dict[int, tuple[float, float]] = {
    0: (1.0, 1.0),
    1: (-1.0, -1.0),  # inventory-reducing immediate execution sentinel
    2: (2.0, 2.0),
    3: (3.0, 3.0),
    4: (0.0, 2.0),
    5: (2.0, 0.0),
    6: (1.0, 4.0),
    7: (4.0, 1.0),
    8: (5.0, 5.0),
}


def parse_action_to_levels_override(value: Any) -> dict[int, tuple[float, float]]:
    """Return an executable MM action geometry, optionally overridden by JSON.

    The override is a first-class environment parameter so independent
    executions can use the same quote geometry in the ABIDES transition path.
    """

    base = {int(k): (float(v[0]), float(v[1])) for k, v in ACTION_TO_LEVELS.items()}
    if value is None or value == "":
        return base

    raw = value
    if isinstance(value, str):
        text = str(value).strip()
        if not text:
            return base
        maybe_path = Path(text)
        if maybe_path.exists():
            text = maybe_path.read_text(encoding="utf-8")
        raw = json.loads(text)

    if isinstance(raw, list):
        data: dict[Any, Any] = {int(i): row for i, row in enumerate(raw)}
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        raise TypeError("action_to_levels_override must be a JSON mapping/list or a path to one")

    out = dict(base)
    for key, pair in data.items():
        action_id = canonical_action_id(key, "action_to_levels_override action ID")
        if action_id not in base:
            raise ValueError(f"Unknown market-making action id in action_to_levels_override: {action_id}")
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"action_to_levels_override[{action_id}] must be a 2-element pair")
        ask_level = float(pair[0])
        bid_level = float(pair[1])
        if not math.isfinite(ask_level) or not math.isfinite(bid_level):
            raise ValueError(f"action_to_levels_override[{action_id}] contains non-finite levels")
        if action_id == 1:
            # Action 1 is an inventory-reducing sentinel; keep its stored
            # pair as metadata only.  Execution still intercepts it before
            # quote construction.
            out[action_id] = (ask_level, bid_level)
        elif ask_level < 0.0 or bid_level < 0.0:
            raise ValueError(f"quote action {action_id} cannot use negative quote levels")
        else:
            out[action_id] = (ask_level, bid_level)
    return out


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    return out if math.isfinite(out) else float(default)


def _normalise_book_side(side: Any) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for item in list(side or []):
        try:
            price = float(item[0])
            size = float(item[1])
        except Exception:
            continue
        if math.isfinite(price) and math.isfinite(size):
            out.append((price, size))
    return out


def _mid_from_sides(bids: Any, asks: Any, last_transaction: Any) -> float:
    bid_side = _normalise_book_side(bids)
    ask_side = _normalise_book_side(asks)
    if bid_side and ask_side:
        return 0.5 * (float(bid_side[0][0]) + float(ask_side[0][0]))
    if bid_side:
        return float(bid_side[0][0])
    if ask_side:
        return float(ask_side[0][0])
    return _safe_float(last_transaction, 0.0)


def _latest_market_data_components(parsed_mkt_data: Any, fallback_mid: float = 0.0) -> tuple[Any, Any, Any]:
    latest = parsed_mkt_data
    if isinstance(parsed_mkt_data, (list, tuple)):
        latest = parsed_mkt_data[-1] if len(parsed_mkt_data) else {}
    if not isinstance(latest, dict):
        return [], [], fallback_mid

    bids = latest.get("bids", [])
    asks = latest.get("asks", [])
    last_tx = latest.get("last_transaction", fallback_mid)

    if not _normalise_book_side(bids) and isinstance(bids, (list, tuple)) and len(bids):
        bids = bids[-1]
    if not _normalise_book_side(asks) and isinstance(asks, (list, tuple)) and len(asks):
        asks = asks[-1]
    if isinstance(last_tx, (list, tuple)) and len(last_tx):
        last_tx = last_tx[-1]
    return bids, asks, last_tx


def _imbalance(bids: Any, asks: Any, depth: int = 3) -> float:
    bid_side = _normalise_book_side(bids)[: max(1, int(depth))]
    ask_side = _normalise_book_side(asks)[: max(1, int(depth))]
    bid_vol = sum(float(v) for _, v in bid_side)
    ask_vol = sum(float(v) for _, v in ask_side)
    denom = bid_vol + ask_vol
    if denom <= 0.0:
        return 0.5
    return float(bid_vol / denom)


class SubGymMarketsMarketMakingEnv_v0(_ABIDES_GYM_MARKETS_ENV_BASE):
    """
    ABIDES-Gym two-sided market-making environment.

    Quote actions post one bid and one ask.  Action 1 is LIQUIDATE and is valid
    only for non-zero inventory.  Learned policies mask it while flat; the
    environment defensively maps an out-of-contract flat LIQUIDATE request to
    action 0 and records the override, so action 1 can never silently withdraw.
    """

    raw_state_pre_process = None
    raw_state_to_state_pre_process = None

    def __init__(
        self,
        background_config: str = "rmsc04",
        mkt_close: str = "16:00:00",
        timestep_duration: str = "60s",
        starting_cash: int = 1_000_000,
        order_fixed_size: int = 10,
        state_history_length: int = 4,
        market_data_buffer_length: int = 5,
        first_interval: str = "00:05:00",
        inventory_limit: int = 100,
        tick_size: int = 1,
        transaction_fee: float = 1.0e-6,
        maker_rebate: float = 1.6e-5,
        debug_mode: bool = False,
        background_config_extra_kvargs: dict[str, Any] | None = None,
        audit_order_flow: bool = False,
        audit_order_flow_log_path: str | None = None,
        audit_order_flow_max_records: int = 10000,
        audit_observation_space: bool = True,
        audit_run_metadata: dict[str, Any] | None = None,
        action_to_levels_override: Any = None,
        partial_fill_intensity: float = 1.0,
        order_size_scale: float | None = None,
        quote_participation_scale: float = 1.0,
        cancel_all_every_n_steps: int = 1,
        terminal_liquidation: bool = True,
    ) -> None:
        gym = importlib.import_module("gym")
        markets_agent_utils = importlib.import_module("abides_markets.agents.utils")
        abides_core = importlib.import_module("abides_core")
        core_utils = importlib.import_module("abides_core.utils")
        generators = importlib.import_module("abides_core.generators")

        self.raw_state_pre_process = markets_agent_utils.ignore_buffers_decorator
        self.raw_state_to_state_pre_process = markets_agent_utils.ignore_mkt_data_buffer_decorator

        self.background_config_name = str(background_config)
        self.background_config = importlib.import_module(f"abides_markets.configs.{background_config}", package=None)
        self.mkt_close = core_utils.str_to_ns(mkt_close)
        self.timestep_duration = core_utils.str_to_ns(timestep_duration)
        self.starting_cash = int(starting_cash)
        self.order_fixed_size = int(order_fixed_size)
        self.state_history_length = int(state_history_length)
        self.market_data_buffer_length = int(market_data_buffer_length)
        self.first_interval = core_utils.str_to_ns(first_interval)
        self.inventory_limit = int(max(1, inventory_limit))
        self.tick_size = int(max(1, tick_size))
        self.transaction_fee = float(transaction_fee)
        self.maker_rebate = float(maker_rebate)
        if not math.isfinite(self.transaction_fee) or not 0.0 <= self.transaction_fee < 1.0:
            raise ValueError("transaction_fee must be finite and in [0, 1)")
        if not math.isfinite(self.maker_rebate) or not 0.0 <= self.maker_rebate < 1.0:
            raise ValueError("maker_rebate must be finite and in [0, 1)")
        self.debug_mode = bool(debug_mode)
        self.audit_order_flow = bool(audit_order_flow)
        self.audit_order_flow_log_path = None if audit_order_flow_log_path is None else str(audit_order_flow_log_path)
        self.audit_order_flow_max_records = int(max(0, audit_order_flow_max_records))
        self.audit_observation_space = bool(audit_observation_space)
        self.audit_run_metadata = dict(audit_run_metadata or {})
        self.action_to_levels = parse_action_to_levels_override(action_to_levels_override)
        selected_order_size_scale = (
            partial_fill_intensity if order_size_scale is None else order_size_scale
        )
        self.order_size_scale = float(selected_order_size_scale)
        if not math.isfinite(self.order_size_scale) or self.order_size_scale < 0.0:
            raise ValueError("order_size_scale must be finite and non-negative")
        # Compatibility input only.  The quantity scale does not control the
        # exchange's partial-fill mechanism.
        self.partial_fill_intensity = self.order_size_scale
        self.quote_participation_scale = float(quote_participation_scale)
        if (
            not math.isfinite(self.quote_participation_scale)
            or self.quote_participation_scale < 0.0
        ):
            raise ValueError(
                "quote_participation_scale must be finite and non-negative"
            )
        self.cancel_all_every_n_steps = int(max(1, cancel_all_every_n_steps))
        self.terminal_liquidation = bool(terminal_liquidation)
        self.last_effective_order_size = int(
            max(0, round(float(self.order_fixed_size) * self.order_size_scale))
        )
        self._order_flow_audit_records: list[dict[str, Any]] = []
        self._order_flow_audit_count = 0
        self._invalid_limit_price_count = 0
        self._observation_audit_count = 0
        self._observation_space_violation_count = 0
        self._observation_nominal_violation_count = 0
        self._last_order_flow_audit: dict[str, Any] = {}
        self._last_observation_space_violation: dict[str, Any] = {}
        self.ask_level = 1.0
        self.bid_level = 1.0
        self.best_bid = 1
        self.best_ask = 2
        self.near_touch = 1
        self.far_touch = 2
        self.entry_price = 1
        self.last_mid = 1.0
        self.previous_marked_to_market = float(self.starting_cash)
        self.step_index = 0
        self.cumulative_executed_quantity = 0.0
        self.cumulative_fee = 0.0
        self.cumulative_maker_rebate = 0.0
        self.cumulative_net_transaction_cost = 0.0
        self.cumulative_maker_fill_event_count = 0
        self.cumulative_taker_fill_event_count = 0
        self.cumulative_maker_fill_qty_abs = 0.0
        self.cumulative_taker_fill_qty_abs = 0.0
        self.cumulative_maker_fill_notional_abs = 0.0
        self.cumulative_taker_fill_notional_abs = 0.0
        self.last_step_gross_fee = 0.0
        self.last_step_maker_rebate = 0.0
        self.last_step_net_transaction_cost = 0.0
        self.last_step_execution_shortfall_cost = 0.0
        self.last_step_fill_qty = 0.0
        self.last_step_buy_fill_qty = 0.0
        self.last_step_sell_fill_qty = 0.0
        self.last_step_signed_fill_qty = 0.0
        self.last_step_exchange_cashflow = 0.0
        self.last_step_reward = 0.0
        self.last_step_raw_reward = 0.0
        self.last_action = -1
        self.last_requested_action = -1
        self.last_action_valid = True
        self.last_action_semantic = "not_started"
        self.last_active_quoting = False
        self.last_liquidation_executed = False
        self.last_quoted_ask: float | None = None
        self.last_quoted_bid: float | None = None
        self.last_fill_accounting = calculate_fill_accounting(
            [],
            [],
            transaction_fee_rate=self.transaction_fee,
            maker_rebate_rate=self.maker_rebate,
            mid_reference=1.0,
        )
        self.last_terminal_accounting: TerminalAccounting | None = None
        self.terminal_liquidation_event: dict[str, Any] | None = None
        self.terminal_order_expiry_events: list[dict[str, Any]] = []
        self.terminal_liquidation_cost = 0.0
        self.terminal_pnl: float | None = None
        self._terminal_accounting_applied = False
        self.previous_inventory = 0.0
        self.previous_exchange_cash = float(self.starting_cash)
        self.previous_mid = 1.0
        self.current_fair_marked_to_market = float(self.starting_cash)
        self.observation_index = 0
        self.actual_simulator_seed: int | None = None
        self._pending_policy_decision: dict[str, Any] = {}
        self.last_action_mapping: dict[str, Any] = {}
        self.last_executable_orders: list[dict[str, Any]] = []

        self.background_config_extra_kvargs = dict(
            background_config_extra_kvargs or {}
        )
        self.background_config_extra_kvargs.pop("seed", None)
        background_config_args = {"end_time": self.mkt_close}
        background_config_args.update(self.background_config_extra_kvargs)
        _ABIDES_GYM_MARKETS_ENV_BASE.__init__(
            self,
            background_config_pair=(self.background_config.build_config, background_config_args),
            wakeup_interval_generator=generators.ConstantTimeGenerator(step_duration=self.timestep_duration),
            starting_cash=self.starting_cash,
            state_buffer_length=self.state_history_length,
            market_data_buffer_length=self.market_data_buffer_length,
            first_interval=self.first_interval,
        )
        # FKMM's raw-state consumers are read-only.  Returning the agent buffer
        # by reference for the duration of the synchronous Gym step therefore
        # avoids a second full history copy without exposing it across steps.
        self.extra_gym_agent_kvargs["copy_raw_state_on_wakeup"] = False
        # The parent supplies logging defaults through
        # ``extra_background_config_kvargs`` at reset time.  Merge the caller's
        # settings after parent initialization so the values reported in the
        # scenario hash are exactly the values that reset passes to build_config.
        parent_background_defaults = dict(
            getattr(self, "extra_background_config_kvargs", {}) or {}
        )
        effective_background_settings = {
            **parent_background_defaults,
            **self.background_config_extra_kvargs,
        }
        self.background_config_extra_kvargs = deepcopy(
            effective_background_settings
        )
        self.extra_background_config_kvargs = deepcopy(
            effective_background_settings
        )
        self.background_config_pair[1].update(effective_background_settings)

        self.num_actions = 9
        self.action_space = gym.spaces.Discrete(self.num_actions)
        self.num_state_features = 8 + self.state_history_length - 1
        self._state_feature_names = tuple(
            [
                "inventory_ratio",
                "spread_ticks",
                "realized_vol_ticks",
                "queue_imbalance",
                "last_mid_return_ticks",
                "ask_depth_norm",
                "bid_depth_norm",
                "time_norm",
            ]
            + [f"mid_return_lag_{i + 1}" for i in range(self.state_history_length - 1)]
        )
        high = np.asarray(
            [
                np.finfo(np.float32).max,
                np.finfo(np.float32).max,
                np.finfo(np.float32).max,
                1.0,
                np.finfo(np.float32).max,
                1.0,
                1.0,
                1.0,
            ]
            + (self.state_history_length - 1) * [np.finfo(np.float32).max],
            dtype=np.float32,
        ).reshape(self.num_state_features, 1)
        low = np.asarray(
            [
                np.finfo(np.float32).min,
                0.0,
                0.0,
                0.0,
                np.finfo(np.float32).min,
                0.0,
                0.0,
                0.0,
            ]
            + (self.state_history_length - 1) * [np.finfo(np.float32).min],
            dtype=np.float32,
        ).reshape(self.num_state_features, 1)
        self.observation_space = gym.spaces.Box(low, high, shape=(self.num_state_features, 1), dtype=np.float32)
        self._nominal_observation_low = np.asarray(
            [-2.0, 0.0, 0.0, 0.0, -np.inf, 0.0, 0.0, 0.0]
            + (self.state_history_length - 1) * [-np.inf],
            dtype=float,
        )
        self._nominal_observation_high = np.asarray(
            [2.0, np.inf, np.inf, 1.0, np.inf, 1.0, 1.0, 1.0]
            + (self.state_history_length - 1) * [np.inf],
            dtype=float,
        )

    def reset(self, seed: int | None = None, **kwargs):
        del kwargs
        self.actual_simulator_seed = None if seed is None else int(seed)
        self.previous_marked_to_market = float(self.starting_cash)
        self.current_marked_to_market = float(self.starting_cash)
        self.current_fair_marked_to_market = float(self.starting_cash)
        self.step_index = 0
        self.observation_index = 0
        self.cumulative_executed_quantity = 0.0
        self.cumulative_fee = 0.0
        self.cumulative_maker_rebate = 0.0
        self.cumulative_net_transaction_cost = 0.0
        self.cumulative_maker_fill_event_count = 0
        self.cumulative_taker_fill_event_count = 0
        self.cumulative_maker_fill_qty_abs = 0.0
        self.cumulative_taker_fill_qty_abs = 0.0
        self.cumulative_maker_fill_notional_abs = 0.0
        self.cumulative_taker_fill_notional_abs = 0.0
        self.last_step_gross_fee = 0.0
        self.last_step_maker_rebate = 0.0
        self.last_step_net_transaction_cost = 0.0
        self.last_step_execution_shortfall_cost = 0.0
        self.last_step_fill_qty = 0.0
        self.last_step_buy_fill_qty = 0.0
        self.last_step_sell_fill_qty = 0.0
        self.last_step_signed_fill_qty = 0.0
        self.last_step_exchange_cashflow = 0.0
        self.last_step_reward = 0.0
        self.last_step_raw_reward = 0.0
        self.last_action = -1
        self.last_requested_action = -1
        self.last_action_valid = True
        self.last_action_semantic = "not_started"
        self.last_active_quoting = False
        self.last_liquidation_executed = False
        self.last_quoted_ask = None
        self.last_quoted_bid = None
        self.last_fill_accounting = calculate_fill_accounting(
            [],
            [],
            transaction_fee_rate=self.transaction_fee,
            maker_rebate_rate=self.maker_rebate,
            mid_reference=1.0,
        )
        self.last_terminal_accounting = None
        self.terminal_liquidation_event = None
        self.terminal_order_expiry_events = []
        self.terminal_liquidation_cost = 0.0
        self.terminal_pnl = None
        self._terminal_accounting_applied = False
        self.previous_inventory = 0.0
        self.previous_exchange_cash = float(self.starting_cash)
        self.previous_mid = 1.0
        self._pending_policy_decision = {}
        self.last_action_mapping = {}
        self.last_executable_orders = []
        self._order_flow_audit_records.clear()
        self._order_flow_audit_count = 0
        self._invalid_limit_price_count = 0
        self._observation_audit_count = 0
        self._observation_space_violation_count = 0
        self._observation_nominal_violation_count = 0
        self._last_order_flow_audit = {}
        self._last_observation_space_violation = {}
        state = super().reset(seed=seed)
        self.actual_simulator_seed = int(getattr(self, "simulator_seed", seed))
        try:
            self.previous_inventory = float(self.gym_agent.get_holdings("ABM"))
            self.previous_exchange_cash = float(self.gym_agent.get_holdings("CASH"))
        except Exception:
            self.previous_inventory = 0.0
            self.previous_exchange_cash = float(self.starting_cash)
        self.previous_mid = float(self.last_mid)
        self.previous_marked_to_market = float(
            self.previous_exchange_cash + self.previous_inventory * self.previous_mid
        )
        self.current_marked_to_market = self.previous_marked_to_market
        self.current_fair_marked_to_market = self.previous_marked_to_market
        return state

    def _audit_metadata_fields(self) -> dict[str, Any]:
        meta = dict(self.audit_run_metadata or {})
        return {
            "method": str(meta.get("method", "")),
            "gamma": meta.get("gamma", ""),
            "seed": meta.get("seed", ""),
            "scenario_seed": meta.get("scenario_seed", ""),
            "env_id": str(meta.get("env_id", "markets-mm-v0")),
        }

    def _write_order_flow_audit_record(self, record: dict[str, Any]) -> None:
        if not self.audit_order_flow_log_path:
            return
        path = Path(self.audit_order_flow_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists()
        fieldnames = [
            "method",
            "gamma",
            "seed",
            "scenario_seed",
            "env_id",
            "step_index",
            "action",
            "ask_level",
            "bid_level",
            "ask_quote",
            "bid_quote",
            "best_ask",
            "best_bid",
            "tick_size",
            "effective_order_size",
            "partial_fill_intensity",
            "quote_participation_scale",
            "cancel_all_every_n_steps",
            "invalid_limit_price",
        ]
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(record)

    def _audit_order_before_submit(
        self,
        *,
        action: int,
        ask_level: float,
        bid_level: float,
        ask_quote: int,
        bid_quote: int,
    ) -> None:
        invalid = bool(int(ask_quote) <= 0 or int(bid_quote) <= 0)
        record = {
            **self._audit_metadata_fields(),
            "step_index": int(self.step_index),
            "action": int(action),
            "ask_level": float(ask_level),
            "bid_level": float(bid_level),
            "ask_quote": int(ask_quote),
            "bid_quote": int(bid_quote),
            "best_ask": int(self.best_ask),
            "best_bid": int(self.best_bid),
            "tick_size": int(self.tick_size),
            "effective_order_size": int(self.last_effective_order_size),
            "partial_fill_intensity": float(self.partial_fill_intensity),
            "quote_participation_scale": float(self.quote_participation_scale),
            "cancel_all_every_n_steps": int(self.cancel_all_every_n_steps),
            "invalid_limit_price": bool(invalid),
        }
        self._order_flow_audit_count += 1
        self._last_order_flow_audit = dict(record)
        if invalid:
            self._invalid_limit_price_count += 1
        if self.audit_order_flow and (
            self.audit_order_flow_max_records <= 0
            or len(self._order_flow_audit_records) < self.audit_order_flow_max_records
        ):
            self._order_flow_audit_records.append(dict(record))
        if self.audit_order_flow and self.audit_order_flow_log_path:
            self._write_order_flow_audit_record(record)
        if invalid:
            raise ValueError(
                "ABIDES markets-mm-v0 generated a non-positive limit quote before submit: "
                f"method={record['method']} gamma={record['gamma']} seed={record['seed']} "
                f"scenario_seed={record['scenario_seed']} action={int(action)} "
                f"ask_quote={int(ask_quote)} bid_quote={int(bid_quote)} "
                f"ask_level={float(ask_level)} bid_level={float(bid_level)} "
                f"best_ask={int(self.best_ask)} best_bid={int(self.best_bid)} tick_size={int(self.tick_size)}"
            )

    def _audit_observation_bounds(self, computed_state: np.ndarray) -> None:
        if not self.audit_observation_space:
            return
        arr = np.asarray(computed_state, dtype=np.float32).reshape(-1)
        self._observation_audit_count += 1
        low = np.asarray(self.observation_space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(self.observation_space.high, dtype=np.float32).reshape(-1)
        names = list(self._state_feature_names)
        space_bad: list[dict[str, Any]] = []
        nominal_bad: list[dict[str, Any]] = []
        for i, value in enumerate(arr):
            v = float(value)
            name = names[i] if i < len(names) else f"feature_{i}"
            if not math.isfinite(v) or v < float(low[i]) or v > float(high[i]):
                space_bad.append(
                    {
                        "index": int(i),
                        "name": name,
                        "value": v,
                        "low": float(low[i]),
                        "high": float(high[i]),
                    }
                )
            nominal_lo = float(self._nominal_observation_low[i])
            nominal_hi = float(self._nominal_observation_high[i])
            if math.isfinite(nominal_lo) and v < nominal_lo:
                nominal_bad.append({"index": int(i), "name": name, "value": v, "low": nominal_lo, "high": nominal_hi})
            elif math.isfinite(nominal_hi) and v > nominal_hi:
                nominal_bad.append({"index": int(i), "name": name, "value": v, "low": nominal_lo, "high": nominal_hi})
        if nominal_bad:
            self._observation_nominal_violation_count += 1
        if space_bad:
            self._observation_space_violation_count += 1
            self._last_observation_space_violation = {
                **self._audit_metadata_fields(),
                "step_index": int(self.step_index),
                "violations": space_bad,
            }
            raise ValueError(
                "ABIDES markets-mm-v0 observation exceeded declared observation_space: "
                + "; ".join(
                    f"{v['name']}={v['value']} not in [{v['low']}, {v['high']}]" for v in space_bad
                )
            )

    def _quote_prices(self, ask_level: float, bid_level: float) -> tuple[int, int]:
        ask_level_eff = float(ask_level) * float(self.quote_participation_scale)
        bid_level_eff = float(bid_level) * float(self.quote_participation_scale)
        ask_quote = int(max(1, round(float(self.best_ask) + ask_level_eff * float(self.tick_size))))
        bid_quote = int(max(1, round(float(self.best_bid) - bid_level_eff * float(self.tick_size))))
        if bid_quote >= ask_quote:
            mid = 0.5 * (float(self.best_bid) + float(self.best_ask))
            bid_quote = int(max(1, math.floor(mid - self.tick_size)))
            ask_quote = int(max(bid_quote + self.tick_size, math.ceil(mid + self.tick_size)))
        return ask_quote, bid_quote

    def set_policy_decision_context(self, context: Any) -> None:
        """Attach model-side decision data to the next environment step.

        The environment remains model agnostic.  Callers may provide a mapping
        or an object exposing ``to_environment_context``.  Missing tensor and
        selector fields stay unavailable instead of being fabricated.
        """

        if hasattr(context, "to_environment_context"):
            context = context.to_environment_context()
        if not isinstance(context, dict):
            raise TypeError("policy decision context must be a mapping")
        self._pending_policy_decision = dict(context)

    def trace_scenario_settings(self) -> dict[str, Any]:
        """Return the actual market construction inputs used by reset."""

        return {
            "symbol": "ABM",
            "background_config": self.background_config_name,
            "background_config_extra_kvargs": deepcopy(
                self.background_config_extra_kvargs
            ),
            "market_close_ns": int(self.mkt_close),
            "timestep_duration_ns": int(self.timestep_duration),
            "first_interval_ns": int(self.first_interval),
            "starting_cash": int(self.starting_cash),
            "state_history_length": int(self.state_history_length),
            "market_data_buffer_length": int(self.market_data_buffer_length),
        }

    def trace_runtime_settings(self) -> dict[str, Any]:
        """Return executable action and accounting settings for trace hashes."""

        return {
            "action_to_levels": {
                str(action_id): [float(levels[0]), float(levels[1])]
                for action_id, levels in sorted(self.action_to_levels.items())
            },
            "order_fixed_size": int(self.order_fixed_size),
            "order_size_scale": float(self.order_size_scale),
            "inventory_limit": int(self.inventory_limit),
            "tick_size": int(self.tick_size),
            "quote_participation_scale": float(self.quote_participation_scale),
            "cancel_all_every_n_steps": int(self.cancel_all_every_n_steps),
            "terminal_liquidation": bool(self.terminal_liquidation),
            "transaction_fee": float(self.transaction_fee),
            "maker_rebate": float(self.maker_rebate),
        }

    def _open_order_exposure(self) -> tuple[int, int]:
        buy_quantity = 0
        sell_quantity = 0
        for order in getattr(getattr(self, "gym_agent", None), "orders", {}).values():
            quantity = max(0, int(getattr(order, "quantity", 0)))
            side = getattr(order, "side", None)
            if side is not None and side.is_bid():
                buy_quantity += quantity
            elif side is not None and side.is_ask():
                sell_quantity += quantity
        return buy_quantity, sell_quantity

    def _action_provenance(self, action: int) -> dict[str, Any]:
        context = dict(self._pending_policy_decision)
        executable_action = canonical_action_id(action, "executable action")
        projected_action = canonical_action_id(
            context.get("projected_action_id", executable_action),
            "projected_action_id",
        )
        discretized_action = canonical_action_id(
            context.get("discretized_action_id", projected_action),
            "discretized_action_id",
        )
        requested_action = canonical_action_id(
            context.get("requested_action_id", discretized_action),
            "requested_action_id",
        )
        mapping_override = bool(
            context.get("mapping_override", projected_action != executable_action)
        )
        mapping_reason = str(context.get("mapping_reason", ""))
        supplied_tensor_action_fk = context.get("tensor_action_fk")
        has_actor_input = context.get("actor_input_tensor") is not None
        has_raw_output = context.get("raw_tensor_output") is not None
        if has_actor_input != has_raw_output:
            raise ValueError(
                "Tensor action provenance requires both actor input and raw output"
            )
        payload = {
            "run_id": str(context.get("run_id", self.audit_run_metadata.get("run_id", ""))),
            "decision_index": exact_integer(
                self.step_index, "environment decision_index", minimum=0
            ),
            "requested_action_id": requested_action,
            "discretized_action_id": discretized_action,
            "projected_action_id": projected_action,
            "executable_action_id": executable_action,
            "environment_canonical_action_id": executable_action,
            "projection_override": bool(context.get("projection_override", False)),
            "projection_reason": str(context.get("projection_reason", "")),
            "mapping_override": mapping_override,
            "mapping_reason": mapping_reason,
            "policy_signature": str(context.get("policy_signature", "")),
            "tensor_action_fk": "",
        }
        if has_actor_input:
            tensor_payload = {
                "run_id": payload["run_id"],
                "decision_index": payload["decision_index"],
                "actor_input_tensor": context.get("actor_input_tensor"),
                "raw_tensor_output": context.get("raw_tensor_output"),
                "policy_signature": payload["policy_signature"],
            }
            expected_tensor_action_fk = canonical_tensor_action_hash(tensor_payload)
            supplied = (
                ""
                if supplied_tensor_action_fk in {None, ""}
                else str(supplied_tensor_action_fk)
            )
            if supplied and supplied != expected_tensor_action_fk:
                raise ValueError(
                    "Supplied tensor_action_fk does not match canonical tensor provenance"
                )
            payload["tensor_action_fk"] = expected_tensor_action_fk
        elif supplied_tensor_action_fk not in {None, ""}:
            raise ValueError("tensor_action_fk was supplied without genuine actor tensors")
        payload["action_mapping_fk"] = canonical_action_mapping_hash(payload)
        return payload

    def _map_action_space_to_ABIDES_SIMULATOR_SPACE(self, action: int) -> List[Dict[str, Any]]:
        requested_action = canonical_action_id(action, "environment action")
        try:
            holdings = int(self.gym_agent.get_holdings("ABM"))
        except Exception:
            holdings = 0
        flat_liquidate_override = bool(
            requested_action == LIQUIDATE_ACTION_ID
            and abs(float(holdings)) <= INVENTORY_ZERO_TOLERANCE
        )
        executable_action = (
            FLAT_LIQUIDATE_FALLBACK_ACTION_ID
            if flat_liquidate_override
            else requested_action
        )
        if flat_liquidate_override:
            original_context = dict(self._pending_policy_decision)
            existing_reason = str(original_context.get("mapping_reason", "")).strip()
            override_reason = "liquidate_invalid_at_flat_inventory"
            original_context.update(
                {
                    "requested_action_id": int(
                        original_context.get("requested_action_id", requested_action)
                    ),
                    "discretized_action_id": int(
                        original_context.get("discretized_action_id", requested_action)
                    ),
                    "projected_action_id": int(
                        original_context.get("projected_action_id", requested_action)
                    ),
                    "mapping_override": True,
                    "mapping_reason": ";".join(
                        part for part in (existing_reason, override_reason) if part
                    ),
                }
            )
            self._pending_policy_decision = original_context
            provenance = self._action_provenance(executable_action)
        else:
            provenance = self._action_provenance(executable_action)
        a = executable_action
        self.last_requested_action = int(requested_action)
        self.last_action_valid = not flat_liquidate_override
        self.last_action_semantic = (
            "invalid_liquidate_flat_fallback"
            if flat_liquidate_override
            else ("liquidation" if a == LIQUIDATE_ACTION_ID else "active_bilateral_quote")
        )
        self.last_active_quoting = bool(a != LIQUIDATE_ACTION_ID)
        self.last_liquidation_executed = bool(a == LIQUIDATE_ACTION_ID)
        actions: list[dict[str, Any]] = []
        cancels_existing_quotes = bool(
            a == 1
            or int(self.step_index) % int(self.cancel_all_every_n_steps) == 0
        )
        if a == 1:
            actions.append({"type": "CCL_ALL", "provenance": provenance})
            if holdings > 0:
                actions.append(
                    {
                        "type": "MKT",
                        "direction": "SELL",
                        "size": int(abs(holdings)),
                        "provenance": provenance,
                    }
                )
            elif holdings < 0:
                actions.append(
                    {
                        "type": "MKT",
                        "direction": "BUY",
                        "size": int(abs(holdings)),
                        "provenance": provenance,
                    }
                )
            self.last_quoted_ask = None
            self.last_quoted_bid = None
            self.last_effective_order_size = 0
            self.last_action = a
            self.last_action_mapping = dict(provenance)
            self.last_executable_orders = [
                {key: value for key, value in row.items() if key != "provenance"}
                for row in actions
            ]
            return actions

        ask_level, bid_level = self.action_to_levels.get(a, (1.0, 1.0))
        self.ask_level = float(ask_level)
        self.bid_level = float(bid_level)
        ask_quote, bid_quote = self._quote_prices(float(ask_level), float(bid_level))
        self._audit_order_before_submit(
            action=a,
            ask_level=float(ask_level),
            bid_level=float(bid_level),
            ask_quote=int(ask_quote),
            bid_quote=int(bid_quote),
        )
        self.last_quoted_ask = float(ask_quote)
        self.last_quoted_bid = float(bid_quote)
        effective_size = int(
            max(0, round(float(self.order_fixed_size) * float(self.order_size_scale)))
        )
        self.last_effective_order_size = int(effective_size)
        try:
            holdings = int(self.gym_agent.get_holdings("ABM"))
        except Exception:
            holdings = 0
        open_buy, open_sell = (
            (0, 0) if cancels_existing_quotes else self._open_order_exposure()
        )
        buy_capacity = max(0, int(self.inventory_limit) - holdings - open_buy)
        sell_capacity = max(0, int(self.inventory_limit) + holdings - open_sell)
        buy_size = min(effective_size, buy_capacity)
        sell_size = min(effective_size, sell_capacity)
        clip_reasons: list[str] = []
        if buy_size != effective_size:
            clip_reasons.append("buy_inventory_capacity")
        if sell_size != effective_size:
            clip_reasons.append("sell_inventory_capacity")
        if effective_size == 0:
            clip_reasons.append("zero_order_size")
        if clip_reasons:
            provenance = dict(provenance)
            provenance["mapping_override"] = True
            existing_reason = str(provenance.get("mapping_reason", "")).strip()
            provenance["mapping_reason"] = ";".join(
                [part for part in (existing_reason, *clip_reasons) if part]
            )
            provenance["action_mapping_fk"] = canonical_action_mapping_hash(provenance)
        if cancels_existing_quotes:
            actions.append({"type": "CCL_ALL", "provenance": provenance})
        if buy_size > 0:
            actions.append(
                {
                    "type": "LMT",
                    "direction": "BUY",
                    "size": buy_size,
                    "limit_price": bid_quote,
                    "provenance": provenance,
                }
            )
        if sell_size > 0:
            actions.append(
                {
                    "type": "LMT",
                    "direction": "SELL",
                    "size": sell_size,
                    "limit_price": ask_quote,
                    "provenance": provenance,
                }
            )
        self.last_action = a
        self.last_action_mapping = dict(provenance)
        self.last_executable_orders = [
            {key: value for key, value in row.items() if key != "provenance"}
            for row in actions
        ]
        return actions

    def step(self, action: int):
        # The vendored CoreGymEnvironment deep-copies the same raw-state
        # buffer independently for state, reward, done and info.  Every parser
        # below is read-only after raw_state_to_state was made non-mutating, so
        # those four O(size-of-kernel-history) copies are redundant.  Keeping
        # this fused step local to FKMM avoids changing other vendored Gym envs.
        assert self.action_space.contains(
            action
        ), f"Action {action} is not contained in Action Space"
        abides_action = self._map_action_space_to_ABIDES_SIMULATOR_SPACE(action)
        raw_result = self.kernel.runner((self.gym_agent, abides_action))
        raw_state = raw_result["result"]
        self.state = self.raw_state_to_state(raw_state)
        assert self.observation_space.contains(
            self.state
        ), f"INVALID STATE {self.state}"
        self.reward = self.raw_state_to_reward(raw_state)
        self.done = bool(
            raw_result["done"] or self.raw_state_to_done(raw_state)
        )
        if self.done:
            self.reward += self.raw_state_to_update_reward(raw_state)
        self.info = self.raw_state_to_info(raw_state)
        self.step_index += 1
        self._pending_policy_decision = {}
        return self.state, self.reward, self.done, self.info

    def finalize_episode(self) -> tuple[float, dict[str, Any]]:
        """Apply terminal accounting at an explicit evaluation horizon.

        This does not submit another exchange action.  It converts residual
        inventory to the terminal accounting record exactly once.
        """

        raw_state = deepcopy(self.gym_agent.get_raw_state())
        reward_update = self.raw_state_to_update_reward(raw_state)
        info = self.raw_state_to_info(raw_state)
        return float(reward_update), info

    def _latest_mid(self, raw_state: dict[str, Any]) -> float:
        bids, asks, last_transaction = _latest_market_data_components(
            raw_state.get("parsed_mkt_data", {}),
            fallback_mid=self.last_mid,
        )
        return _mid_from_sides(bids, asks, last_transaction)

    def raw_state_to_state(self, raw_state: Dict[str, Any]) -> np.ndarray:
        # Build a shallow view with the latest market/volume record.  The old
        # implementation rewrote the caller-owned raw-state dictionaries,
        # forcing CoreGymEnvironment to protect every consumer with a full
        # deepcopy.  Nested simulator objects remain read-only here.
        raw_state_copy = []
        for raw_record in raw_state:
            record = dict(raw_record)
            market_records = raw_record["parsed_mkt_data"]
            record["parsed_mkt_data"] = market_records[-1]
            volume_records = raw_record["parsed_volume_data"]
            if volume_records:
                record["parsed_volume_data"] = volume_records[-1]
            raw_state_copy.append(record)
        markets_agent_utils = importlib.import_module("abides_markets.agents.utils")
        raw_state2 = markets_agent_utils.list_dict_flip(raw_state_copy)
        flipped = dict((k, markets_agent_utils.list_dict_flip(v)) for (k, v) in raw_state2.items())

        bids = flipped["parsed_mkt_data"]["bids"]
        asks = flipped["parsed_mkt_data"]["asks"]
        last_transactions = flipped["parsed_mkt_data"]["last_transaction"]
        holdings = _safe_float(flipped["internal_data"]["holdings"][-1], 0.0)
        cash = _safe_float(flipped["internal_data"]["cash"][-1], float(self.starting_cash))
        mid_prices = [_mid_from_sides(b, a, lt) for b, a, lt in zip(bids, asks, last_transactions)]
        mid = float(mid_prices[-1])
        self.last_mid = mid
        self.entry_price = self.entry_price if self.step_index > 0 else int(round(mid))
        best_bids = [float(_normalise_book_side(b)[0][0]) if _normalise_book_side(b) else m for b, m in zip(bids, mid_prices)]
        best_asks = [float(_normalise_book_side(a)[0][0]) if _normalise_book_side(a) else m for a, m in zip(asks, mid_prices)]
        self.best_bid = int(round(best_bids[-1]))
        self.best_ask = int(round(best_asks[-1]))
        self.near_touch = self.best_bid
        self.far_touch = self.best_ask
        spreads = np.maximum(0.0, np.asarray(best_asks, dtype=float) - np.asarray(best_bids, dtype=float))
        returns = np.diff(np.asarray(mid_prices, dtype=float))
        padded_returns = np.zeros(self.state_history_length - 1, dtype=float)
        padded_returns[-len(returns) :] = returns if len(returns) > 0 else padded_returns
        current_time = _safe_float(flipped["internal_data"]["current_time"][-1], 0.0)
        mkt_open = _safe_float(flipped["internal_data"]["mkt_open"][-1], 0.0)
        mkt_close = _safe_float(flipped["internal_data"]["mkt_close"][-1], 1.0)
        t_norm = min(1.0, max(0.0, (current_time - mkt_open) / max(1.0, mkt_close - mkt_open)))
        computed_state = np.asarray(
            [
                holdings / float(self.inventory_limit),
                spreads[-1] / float(self.tick_size),
                float(np.std(returns[-max(1, min(len(returns), self.state_history_length - 1)) :])) if len(returns) else 0.0,
                _imbalance(bids[-1], asks[-1], depth=3),
                padded_returns[-1],
                min(1.0, _safe_float(_normalise_book_side(asks[-1])[0][1] if _normalise_book_side(asks[-1]) else 0.0) / 100_000.0),
                min(1.0, _safe_float(_normalise_book_side(bids[-1])[0][1] if _normalise_book_side(bids[-1]) else 0.0) / 100_000.0),
                t_norm,
            ]
            + padded_returns.tolist(),
            dtype=np.float32,
        )
        self.current_marked_to_market = float(cash + holdings * mid)
        self.observation_index += 1
        self._audit_observation_bounds(computed_state)
        return computed_state.reshape(self.num_state_features, 1)

    def raw_state_to_reward(self, raw_state: Dict[str, Any]) -> float:
        raw = raw_state[-1]
        internal = raw["internal_data"]
        holdings = _safe_float(internal["holdings"], 0.0)
        cash = _safe_float(internal["cash"], float(self.starting_cash))
        bids, asks, last_tx = _latest_market_data_components(
            raw.get("parsed_mkt_data", {}),
            fallback_mid=self.last_mid,
        )
        mid = _mid_from_sides(bids, asks, last_tx)
        mtm = float(cash + holdings * mid)
        raw_reward = float(mtm - self.previous_marked_to_market)
        inter_orders = list(internal.get("inter_wakeup_executed_orders", []) or [])
        roles = list(internal.get("inter_wakeup_execution_liquidity_roles", []) or [])
        accounting = calculate_fill_accounting(
            inter_orders,
            roles,
            transaction_fee_rate=self.transaction_fee,
            maker_rebate_rate=self.maker_rebate,
            mid_reference=self.previous_mid,
        )
        inventory_delta = holdings - self.previous_inventory
        cash_delta = cash - self.previous_exchange_cash
        if not math.isclose(
            inventory_delta, accounting.signed_fill_quantity, rel_tol=0.0, abs_tol=1.0e-9
        ):
            raise RuntimeError(
                "Inventory changed without an aligned exchange fill: "
                f"observed={inventory_delta}, fills={accounting.signed_fill_quantity}"
            )
        if not math.isclose(
            cash_delta, accounting.exchange_cashflow_delta, rel_tol=0.0, abs_tol=1.0e-6
        ):
            raise RuntimeError(
                "Exchange cashflow is not aligned with fill price and quantity: "
                f"observed={cash_delta}, fills={accounting.exchange_cashflow_delta}"
            )

        self.cumulative_maker_fill_event_count += accounting.maker_fill_event_count
        self.cumulative_taker_fill_event_count += accounting.taker_fill_event_count
        self.cumulative_maker_fill_qty_abs += accounting.maker_fill_quantity_abs
        self.cumulative_taker_fill_qty_abs += accounting.taker_fill_quantity_abs
        self.cumulative_maker_fill_notional_abs += accounting.maker_fill_notional_abs
        self.cumulative_taker_fill_notional_abs += accounting.taker_fill_notional_abs
        self.cumulative_fee += accounting.transaction_fee
        self.cumulative_maker_rebate += accounting.maker_rebate
        self.cumulative_net_transaction_cost += accounting.net_transaction_cost
        self.last_step_gross_fee = accounting.transaction_fee
        self.last_step_maker_rebate = accounting.maker_rebate
        self.last_step_net_transaction_cost = accounting.net_transaction_cost
        self.last_step_execution_shortfall_cost = accounting.execution_shortfall_cost
        reward = raw_reward - accounting.net_transaction_cost
        self.previous_marked_to_market = mtm
        self.previous_inventory = holdings
        self.previous_exchange_cash = cash
        self.previous_mid = mid
        self.last_step_fill_qty = accounting.fill_quantity_abs
        self.last_step_buy_fill_qty = accounting.buy_fill_quantity_abs
        self.last_step_sell_fill_qty = accounting.sell_fill_quantity_abs
        self.last_step_signed_fill_qty = accounting.signed_fill_quantity
        self.last_step_exchange_cashflow = accounting.exchange_cashflow_delta
        self.cumulative_executed_quantity += self.last_step_fill_qty
        self.last_fill_accounting = accounting
        self.last_step_raw_reward = raw_reward
        self.last_step_reward = reward
        self.current_marked_to_market = mtm
        self.current_fair_marked_to_market = mtm - self.cumulative_net_transaction_cost
        return reward

    def raw_state_to_done(self, raw_state: Dict[str, Any]) -> bool:
        raw = raw_state[-1]
        current_time = _safe_float(raw["internal_data"]["current_time"], 0.0)
        mkt_close = _safe_float(raw["internal_data"]["mkt_close"], float("inf"))
        return bool(current_time >= mkt_close)

    def raw_state_to_update_reward(self, raw_state: Dict[str, Any]) -> float:
        if self._terminal_accounting_applied:
            return 0.0
        self._terminal_accounting_applied = True
        close_terminal_orders = getattr(
            self.gym_agent, "close_resting_orders_at_terminal", None
        )
        if not callable(close_terminal_orders):
            raise RuntimeError(
                "ABIDES market-making agent cannot close terminal resting orders"
            )
        self.terminal_order_expiry_events = [
            dict(event) for event in close_terminal_orders()
        ]
        raw = raw_state[-1]
        internal = raw["internal_data"]
        inventory = _safe_float(internal["holdings"], 0.0)
        exchange_cash = _safe_float(internal["cash"], float(self.starting_cash))
        bids, asks, last_tx = _latest_market_data_components(
            raw.get("parsed_mkt_data", {}), fallback_mid=self.last_mid
        )
        bid_side = _normalise_book_side(bids)
        ask_side = _normalise_book_side(asks)
        mid = _mid_from_sides(bids, asks, last_tx)
        best_bid = bid_side[0][0] if bid_side else mid
        best_ask = ask_side[0][0] if ask_side else mid
        pre_terminal_net_cost = float(self.cumulative_net_transaction_cost)

        if self.terminal_liquidation:
            terminal = calculate_terminal_accounting(
                inventory=inventory,
                exchange_cash=exchange_cash,
                best_bid=best_bid,
                best_ask=best_ask,
                mid_reference=mid,
                transaction_fee_rate=self.transaction_fee,
            )
        else:
            terminal = TerminalAccounting(
                inventory_before=inventory,
                inventory_after=inventory,
                side="NONE",
                signed_fill_quantity=0.0,
                fill_quantity_abs=0.0,
                fill_price=mid,
                mid_reference=mid,
                exchange_cash_before=exchange_cash,
                exchange_cash_delta=0.0,
                transaction_fee=0.0,
                execution_shortfall_cost=0.0,
                liquidation_cost=0.0,
                fair_cash_after=exchange_cash,
            )

        self.last_terminal_accounting = terminal
        self.terminal_liquidation_cost = terminal.liquidation_cost
        self.cumulative_fee += terminal.transaction_fee
        self.cumulative_net_transaction_cost += terminal.transaction_fee
        self.last_step_gross_fee += terminal.transaction_fee
        self.last_step_net_transaction_cost += terminal.transaction_fee
        self.last_step_execution_shortfall_cost += terminal.execution_shortfall_cost
        if terminal.required:
            mapping = dict(self.last_action_mapping)
            self.terminal_liquidation_event = {
                "event_sequence": None,
                "exchange_event_sequence": None,
                "event_type": "terminal_liquidation",
                "event_source": "terminal_accounting",
                "exchange_time": int(_safe_float(internal.get("current_time"), 0.0)),
                "order_id": None,
                "order_type": "terminal",
                "symbol": str(getattr(self.gym_agent, "symbol", "ABM")),
                "agent_id": int(getattr(self.gym_agent, "id", -1)),
                "time_placed": int(_safe_float(internal.get("current_time"), 0.0)),
                "limit_price": None,
                "is_hidden": None,
                "side": terminal.side,
                "order_liquidity_intent": "aggressive",
                "liquidity_role": "taker",
                "requested_quantity": terminal.fill_quantity_abs,
                "remaining_quantity_before": terminal.fill_quantity_abs,
                "remaining_quantity_after": 0.0,
                "signed_fill_quantity": terminal.signed_fill_quantity,
                "fill_quantity": terminal.fill_quantity_abs,
                "fill_price": terminal.fill_price,
                "cancelled_quantity": 0.0,
                "unfilled_quantity": 0.0,
                "expired_quantity": 0.0,
                "counterparty_order_id": None,
                "counterparty_agent_id": None,
                "pre_orderbook_hash": None,
                "post_orderbook_hash": None,
                "cash_delta": terminal.exchange_cash_delta,
                "transaction_fee": terminal.transaction_fee,
                "maker_rebate": 0.0,
                "net_transaction_cost": terminal.transaction_fee,
                "execution_shortfall_cost": terminal.execution_shortfall_cost,
                "mid_reference": terminal.mid_reference,
                "decision_index": mapping.get("decision_index"),
                "requested_action_id": mapping.get("requested_action_id"),
                "projected_action_id": mapping.get("projected_action_id"),
                "executable_action_id": mapping.get("executable_action_id"),
                "action_mapping_fk": mapping.get("action_mapping_fk", ""),
                "tensor_action_fk": mapping.get("tensor_action_fk", ""),
                "policy_signature": mapping.get("policy_signature", ""),
            }
        else:
            self.terminal_liquidation_event = None

        if self.terminal_liquidation:
            fair_terminal_value = terminal.fair_cash_after - pre_terminal_net_cost
        else:
            fair_terminal_value = (
                exchange_cash + inventory * mid - pre_terminal_net_cost
            )
        pre_terminal_fair_value = (
            exchange_cash + inventory * mid - pre_terminal_net_cost
        )
        reward_update = fair_terminal_value - pre_terminal_fair_value
        self.current_fair_marked_to_market = fair_terminal_value
        self.terminal_pnl = fair_terminal_value - float(self.starting_cash)
        self.last_step_reward += reward_update
        return float(reward_update)

    def raw_state_to_info(self, raw_state: Dict[str, Any]) -> Dict[str, Any]:
        raw = raw_state[-1]
        internal = raw["internal_data"]
        holdings = _safe_float(internal["holdings"], 0.0)
        cash = _safe_float(internal["cash"], float(self.starting_cash))
        bids, asks, _last_tx = _latest_market_data_components(
            raw.get("parsed_mkt_data", {}),
            fallback_mid=self.last_mid,
        )
        bid_side = _normalise_book_side(bids)
        ask_side = _normalise_book_side(asks)
        bid_depth_top = _safe_float(bid_side[0][1], 0.0) if bid_side else 0.0
        ask_depth_top = _safe_float(ask_side[0][1], 0.0) if ask_side else 0.0
        bid_depth_3 = float(sum(max(0.0, _safe_float(v, 0.0)) for _p, v in bid_side[:3]))
        ask_depth_3 = float(sum(max(0.0, _safe_float(v, 0.0)) for _p, v in ask_side[:3]))
        top_depth_denom = bid_depth_top + ask_depth_top
        depth3_denom = bid_depth_3 + ask_depth_3
        queue_depth_proxy = float(
            max(0.0, self.last_effective_order_size - self.last_step_fill_qty)
        )
        terminal = self.last_terminal_accounting
        accounted_inventory = (
            float(terminal.inventory_after)
            if terminal is not None and self._terminal_accounting_applied
            else float(holdings)
        )
        fair_cash = (
            float(self.current_fair_marked_to_market)
            if terminal is not None
            and self._terminal_accounting_applied
            and self.terminal_liquidation
            else float(cash - self.cumulative_net_transaction_cost)
        )
        events = [dict(row) for row in internal.get("inter_wakeup_order_events", ())]
        events.extend(dict(row) for row in self.terminal_order_expiry_events)
        if self.terminal_liquidation_event is not None:
            events.append(dict(self.terminal_liquidation_event))
        roles = [
            str(row.get("liquidity_role"))
            for row in events
            if row.get("event_type") == "fill"
            and row.get("liquidity_role") in {"maker", "taker"}
        ]
        step_role = None
        if roles:
            step_role = roles[0] if len(set(roles)) == 1 else "mixed"
        order_size_denominator = float(max(1, self.last_effective_order_size))
        return {
            "inventory": accounted_inventory,
            "exchange_inventory": float(holdings),
            "inventory_before": float(
                holdings - self.last_step_signed_fill_qty
            ),
            "inventory_after_exchange": float(holdings),
            "executed_quantity": float(self.cumulative_executed_quantity),
            "remaining_quantity": float(abs(accounted_inventory)),
            "slippage_reward": float(-self.last_step_execution_shortfall_cost),
            "cash": float(cash),
            "exchange_cash": float(cash),
            "fair_cash": fair_cash,
            "raw_mark_to_market_value": float(cash + holdings * self.last_mid),
            "fair_mark_to_market_value": float(self.current_fair_marked_to_market),
            "best_bid": float(self.best_bid),
            "best_ask": float(self.best_ask),
            "quoted_ask": self.last_quoted_ask,
            "quoted_bid": self.last_quoted_bid,
            "midprice": float(self.last_mid),
            "spread": float(max(0.0, self.best_ask - self.best_bid)),
            "ask_queue_progress": float(
                min(1.0, self.last_step_sell_fill_qty / order_size_denominator)
            ),
            "bid_queue_progress": float(
                min(1.0, self.last_step_buy_fill_qty / order_size_denominator)
            ),
            "bid_depth_top": float(bid_depth_top),
            "ask_depth_top": float(ask_depth_top),
            "bid_depth_3": float(bid_depth_3),
            "ask_depth_3": float(ask_depth_3),
            "mean_depth_top": float(0.5 * (bid_depth_top + ask_depth_top)),
            "mean_depth_3": float(0.5 * (bid_depth_3 + ask_depth_3)),
            "depth_imbalance_top": (
                float(bid_depth_top / top_depth_denom) if top_depth_denom > 0.0 else 0.5
            ),
            "depth_imbalance_3": (
                float(bid_depth_3 / depth3_denom) if depth3_denom > 0.0 else 0.5
            ),
            "queue_depth_proxy": float(queue_depth_proxy),
            "transaction_fee_paid": float(self.cumulative_fee),
            "maker_rebate_received": float(self.cumulative_maker_rebate),
            "net_transaction_cost_paid": float(self.cumulative_net_transaction_cost),
            "transaction_fee_rate": float(self.transaction_fee),
            "maker_rebate_rate": float(self.maker_rebate),
            "maker_fill_event_count": int(self.cumulative_maker_fill_event_count),
            "taker_fill_event_count": int(self.cumulative_taker_fill_event_count),
            "maker_fill_qty_abs": float(self.cumulative_maker_fill_qty_abs),
            "taker_fill_qty_abs": float(self.cumulative_taker_fill_qty_abs),
            "maker_fill_notional_abs": float(self.cumulative_maker_fill_notional_abs),
            "taker_fill_notional_abs": float(self.cumulative_taker_fill_notional_abs),
            "last_step_gross_fee": float(self.last_step_gross_fee),
            "last_step_maker_rebate": float(self.last_step_maker_rebate),
            "last_step_net_transaction_cost": float(self.last_step_net_transaction_cost),
            "last_step_execution_shortfall_cost": float(
                self.last_step_execution_shortfall_cost
            ),
            "last_step_fill_qty_abs": float(self.last_step_fill_qty),
            "last_step_signed_fill_qty": float(self.last_step_signed_fill_qty),
            "last_step_buy_fill_qty_abs": float(self.last_step_buy_fill_qty),
            "last_step_sell_fill_qty_abs": float(self.last_step_sell_fill_qty),
            "last_step_exchange_cashflow": float(self.last_step_exchange_cashflow),
            "last_step_raw_reward": float(self.last_step_raw_reward),
            "last_step_reward": float(self.last_step_reward),
            "liquidity_role": step_role,
            "terminal_liquidity_role": (
                "taker" if self.terminal_liquidation_event is not None else None
            ),
            "effective_order_size": float(self.last_effective_order_size),
            "order_size_scale": float(self.order_size_scale),
            "partial_fill_intensity": float(self.partial_fill_intensity),
            "quote_participation_scale": float(self.quote_participation_scale),
            "cancel_all_every_n_steps": float(self.cancel_all_every_n_steps),
            "order_flow_audit_count": float(self._order_flow_audit_count),
            "invalid_limit_price_count": float(self._invalid_limit_price_count),
            "observation_audit_count": float(self._observation_audit_count),
            "observation_space_violation_count": float(self._observation_space_violation_count),
            "observation_nominal_violation_count": float(self._observation_nominal_violation_count),
            "last_order_action": self._last_order_flow_audit.get("action"),
            "last_order_ask_quote": self._last_order_flow_audit.get("ask_quote"),
            "last_order_bid_quote": self._last_order_flow_audit.get("bid_quote"),
            "decision_index": int(self.step_index),
            "requested_action_id": int(self.last_requested_action),
            "executed_action_id": int(self.last_action),
            "action_valid": bool(self.last_action_valid),
            "action_semantic": str(self.last_action_semantic),
            "active_quoting": bool(self.last_active_quoting),
            "liquidation_executed": bool(self.last_liquidation_executed),
            "withdrawal_executed": False,
            "action_mapping": dict(self.last_action_mapping),
            "executable_orders": list(self.last_executable_orders),
            "exchange_events": events,
            "terminal_expired_order_count": len(self.terminal_order_expiry_events),
            "terminal_open_order_count": len(getattr(self.gym_agent, "orders", {})),
            "scenario_seed": self.actual_simulator_seed,
            "actual_simulator_seed": self.actual_simulator_seed,
            "terminal_liquidation_cost": float(self.terminal_liquidation_cost),
            "terminal_liquidation": (
                None if terminal is None else terminal.to_dict()
            ),
            "terminal_pnl": self.terminal_pnl,
        }


def register_abides_market_making_envs(gym_module: Any | None = None) -> None:
    gym = gym_module if gym_module is not None else importlib.import_module("gym")

    def _registered(env_id: str) -> bool:
        registry = getattr(getattr(gym, "envs", None), "registry", None)
        if registry is None:
            return False
        try:
            return env_id in registry
        except Exception:
            pass
        try:
            return env_id in getattr(registry, "env_specs", {})
        except Exception:
            return False

    if not _registered("markets-mm-v0"):
        gym.register(id="markets-mm-v0", entry_point=SubGymMarketsMarketMakingEnv_v0)
