from collections import deque
from copy import deepcopy
from typing import Any, Deque, Dict, List, Mapping, Optional, Tuple

import numpy as np

from abides_core import Message, NanosecondTime
from abides_core.generators import ConstantTimeGenerator, InterArrivalTimeGenerator
from abides_core.utils import str_to_ns
from abides_markets.agents.trading_agent import TradingAgent
from abides_markets.messages.marketdata import (
    MarketDataMsg,
    L2SubReqMsg,
    TransactedVolDataMsg,
)
from abides_markets.messages.marketdata import (
    L2DataMsg,
    L2SubReqMsg,
    TransactedVolSubReqMsg,
)
from abides_markets.event_records import OrderLifecycleEvent
from abides_markets.orders import LimitOrder, MarketOrder, Order, Side


class CoreBackgroundAgent(TradingAgent):
    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        subscribe_freq: int = int(1e8),
        lookback_period: Optional[int] = None,  # for volume subscription
        subscribe: bool = True,
        subscribe_num_levels: Optional[int] = None,
        wakeup_interval_generator: InterArrivalTimeGenerator = ConstantTimeGenerator(
            step_duration=str_to_ns("1min")
        ),
        order_size_generator=None,  # TODO: not sure about this one
        state_buffer_length: int = 2,
        market_data_buffer_length: int = 5,
        first_interval: Optional[NanosecondTime] = None,
        log_orders: bool = False,
        name: Optional[str] = None,
        type: Optional[str] = None,
        random_state: Optional[np.random.RandomState] = None,
    ) -> None:
        super().__init__(
            id,
            starting_cash=starting_cash,
            log_orders=log_orders,
            name=name,
            type=type,
            random_state=random_state,
        )
        self.symbol: str = symbol
        # Frequency of agent data subscription up in ns-1
        self.subscribe_freq: int = subscribe_freq
        self.subscribe: bool = subscribe
        self.subscribe_num_levels: int = subscribe_num_levels
        self.first_interval: Optional[NanosecondTime] = first_interval
        self.wakeup_interval_generator: InterArrivalTimeGenerator = (
            wakeup_interval_generator
        )
        self.order_size_generator = (
            order_size_generator  # TODO: no diea here for typing
        )

        if hasattr(self.wakeup_interval_generator, "random_generator"):
            self.wakeup_interval_generator.random_generator = self.random_state

        self.state_buffer_length: int = state_buffer_length
        self.market_data_buffer_length: int = market_data_buffer_length
        self.first_interval: Optional[NanosecondTime] = first_interval
        if self.order_size_generator != None:  # TODO: check this one
            self.order_size_generator.random_generator = self.random_state

        self.lookback_period: NanosecondTime = self.wakeup_interval_generator.mean()

        # internal variables
        self.has_subscribed: bool = False
        self.episode_executed_orders: List[
            Order
        ] = []  # list of executed orders during full episode

        # list of executed orders between steps - is reset at every step
        self.inter_wakeup_executed_orders: List[
            Order
        ] = []  # list of executed orders between steps - is reset at every step
        self.episode_execution_liquidity_roles: List[str] = []
        self.inter_wakeup_execution_liquidity_roles: List[str] = []
        self.parsed_episode_executed_orders: List[Tuple[int, int]] = []  # (price, qty)
        self.parsed_inter_wakeup_executed_orders: List[
            Tuple[int, int]
        ] = []  # (price, qty)
        self.parsed_mkt_data: Dict[str, Any] = {}
        self.parsed_mkt_data_buffer: Deque[Dict[str, Any]] = deque(
            maxlen=self.market_data_buffer_length
        )
        self.parsed_volume_data = {}
        self.parsed_volume_data_buffer: Deque[Dict[str, Any]] = deque(
            maxlen=self.market_data_buffer_length
        )
        self.raw_state: Deque[Dict[str, Any]] = deque(maxlen=self.state_buffer_length)
        # dictionary to track order status:
        # - keys = order_id
        # - value = dictionary {'active'|'cancelled'|'executed', Order, 'active_qty','executed_qty', 'cancelled_qty }
        self.order_status: Dict[int, Dict[str, Any]] = {}
        self.episode_order_events: List[OrderLifecycleEvent] = []
        self.inter_wakeup_order_events: List[OrderLifecycleEvent] = []
        self.order_event_sequence: int = 0
        self.pending_cancel_provenance: Dict[int, Any] = {}

    def kernel_starting(self, start_time: NanosecondTime) -> None:
        super().kernel_starting(start_time)

    def wakeup(self, current_time: NanosecondTime) -> bool:
        # TODO: parent class (TradingAgent) returns bool of "ready to trade"
        """Agent interarrival wake up times are determined by wakeup_interval_generator"""
        super().wakeup(current_time)
        if not self.has_subscribed:
            super().request_data_subscription(
                L2SubReqMsg(
                    symbol=self.symbol,
                    freq=self.subscribe_freq,
                    depth=self.subscribe_num_levels,
                )
            )
            super().request_data_subscription(
                TransactedVolSubReqMsg(
                    symbol=self.symbol,
                    freq=self.subscribe_freq,
                    lookback=self.lookback_period,
                )
            )

            self.has_subscribed = True
        # compute the following wake up
        if (self.mkt_open != None) and (
            current_time >= self.mkt_open
        ):  # compute the state (returned to the Gym Env)
            raw_state = self.act_on_wakeup()
            # TODO: wakeup function should return bool
            return raw_state

    ##return non None value so the kernel catches it and stops
    # return raw_state

    def act_on_wakeup(self):
        # Needs type signature
        raise NotImplementedError

    def receive_message(
        self, current_time: NanosecondTime, sender_id: int, message: Message
    ) -> None:
        """Processes message from exchange. Main function is to update orders in orderbook relative to mid-price.
        :param simulation current time
        :param message received by self from ExchangeAgent
        :type current_time: pd.Timestamp
        :type message: str
        :return:
        """
        # TODO: will prob need to see for transacted volume if we enrich the state
        super().receive_message(current_time, sender_id, message)
        if self.subscribe:
            if isinstance(message, MarketDataMsg):
                if isinstance(message, L2DataMsg):
                    self.parsed_mkt_data = self.get_parsed_mkt_data(message)
                    self.parsed_mkt_data_buffer.append(self.parsed_mkt_data)
                elif isinstance(message, TransactedVolDataMsg):
                    self.parsed_volume_data = self.get_parsed_volume_data(message)
                    self.parsed_volume_data_buffer.append(self.parsed_volume_data)

    def get_wake_frequency(self) -> NanosecondTime:
        # first wakeup interval from open
        time_first_wakeup = (
            self.first_interval
            if self.first_interval != None
            else self.wakeup_interval_generator.next()
        )
        return time_first_wakeup

    def apply_actions(self, actions: List[Dict[str, Any]]) -> None:
        # take action from kernel in general representation
        # convert in ABIDES-SIMULATOR API
        # print(actions)
        # TODO Add cancel in actions
        # print(actions)
        for action in actions:
            provenance = deepcopy(action.get("provenance", action.get("tag")))
            if action["type"] == "MKT":
                side = Side.BID if action["direction"] == "BUY" else Side.ASK
                # print(action['direction'])
                # print(side)
                previous_order_ids = set(self.orders)
                self.place_market_order(
                    self.symbol, action["size"], side, tag=provenance
                )
                self._record_new_submissions(previous_order_ids)
            elif action["type"] == "LMT":
                side = Side.BID if action["direction"] == "BUY" else Side.ASK
                previous_order_ids = set(self.orders)
                self.place_limit_order(
                    self.symbol,
                    action["size"],
                    side,
                    action["limit_price"],
                    tag=provenance,
                )
                self._record_new_submissions(previous_order_ids)

            # TODO: test the cancel based on the id
            elif action["type"] == "CCL_ALL":
                # order = self.order_status[action['order_id']]
                for order_id in list(self.orders):
                    self.pending_cancel_provenance[int(order_id)] = deepcopy(provenance)
                self.cancel_all_orders()

            else:
                raise ValueError(f"Action Type {action['type']} is not supported")

    def update_raw_state(self) -> None:
        # mkt data
        parsed_mkt_data_buffer = deepcopy(self.parsed_mkt_data_buffer)
        # internal data
        internal_data = self.get_internal_data()
        # volume data
        parsed_volume_data_buffer = deepcopy(self.parsed_volume_data_buffer)

        new = {
            "parsed_mkt_data": parsed_mkt_data_buffer,
            "internal_data": internal_data,
            "parsed_volume_data": parsed_volume_data_buffer,
        }
        self.raw_state.append(new)

    def get_raw_state(self) -> Dict:
        # TODO: Incompatible return value type (got "deque[Any]", expected "Dict[Any, Any]")
        return self.raw_state

    def get_parsed_mkt_data(self, message: L2DataMsg) -> Dict[str, Any]:
        # TODO: probaly will need to include what type of subscription in parameters here
        bids = message.bids
        asks = message.asks
        last_transaction = message.last_transaction
        exchange_ts = message.exchange_ts
        mkt_data = {
            "bids": bids,
            "asks": asks,
            "last_transaction": last_transaction,
            "exchange_ts": exchange_ts,
        }
        return mkt_data

    def get_parsed_volume_data(self, message: TransactedVolDataMsg) -> Dict[str, Any]:
        last_transaction = message.last_transaction
        exchange_ts = message.exchange_ts
        bid_volume = message.bid_volume
        ask_volume = message.ask_volume
        total_volume = bid_volume + ask_volume

        volume_data = {
            "last_transaction": last_transaction,
            "exchange_ts": exchange_ts,
            "bid_volume": bid_volume,
            "ask_volume": ask_volume,
            "total_volume": total_volume,
        }
        return volume_data

    def get_internal_data(self) -> Dict[str, Any]:
        holdings = self.get_holdings(self.symbol)
        cash = self.get_holdings("CASH")
        inter_wakeup_executed_orders = self.inter_wakeup_executed_orders
        episode_executed_orders = self.episode_executed_orders
        parsed_episode_executed_orders = self.parsed_episode_executed_orders
        parsed_inter_wakeup_executed_orders = self.parsed_inter_wakeup_executed_orders
        episode_execution_liquidity_roles = self.episode_execution_liquidity_roles
        inter_wakeup_execution_liquidity_roles = self.inter_wakeup_execution_liquidity_roles
        inter_wakeup_order_events = tuple(
            event.to_dict() for event in self.inter_wakeup_order_events
        )
        episode_order_events = tuple(
            event.to_dict() for event in self.episode_order_events
        )
        current_time = self.current_time
        order_status = self.order_status
        mkt_open = self.mkt_open
        mkt_close = self.mkt_close
        internal_data = {
            "holdings": holdings,
            "cash": cash,
            "inter_wakeup_executed_orders": inter_wakeup_executed_orders,
            "episode_executed_orders": episode_executed_orders,
            "parsed_episode_executed_orders": parsed_episode_executed_orders,
            "parsed_inter_wakeup_executed_orders": parsed_inter_wakeup_executed_orders,
            "episode_execution_liquidity_roles": episode_execution_liquidity_roles,
            "inter_wakeup_execution_liquidity_roles": inter_wakeup_execution_liquidity_roles,
            "inter_wakeup_order_events": inter_wakeup_order_events,
            "episode_order_events": episode_order_events,
            "starting_cash": self.starting_cash,
            "current_time": current_time,
            "order_status": order_status,
            "mkt_open": mkt_open,
            "mkt_close": mkt_close,
        }
        return internal_data

    @staticmethod
    def _order_provenance(order: Order) -> Dict[str, Any]:
        tag = getattr(order, "tag", None)
        return dict(tag) if isinstance(tag, Mapping) else {}

    @staticmethod
    def _requested_quantity(order: Order) -> int:
        return int(getattr(order, "requested_quantity", order.quantity))

    @staticmethod
    def _validate_order_status(status: Mapping[str, Any]) -> None:
        requested = int(status.get("requested_qty", 0))
        quantity_fields = (
            "active_qty",
            "executed_qty",
            "cancelled_qty",
            "unfilled_qty",
            "expired_qty",
        )
        accounted = sum(
            int(status.get(name, 0))
            for name in quantity_fields
        )
        if min(
            int(status.get(name, 0))
            for name in quantity_fields
        ) < 0:
            raise RuntimeError("ABIDES order lifecycle contains a negative quantity")
        if requested != accounted:
            raise RuntimeError(
                "ABIDES order lifecycle does not conserve quantity: "
                f"requested={requested}, accounted={accounted}"
            )

    def _append_order_event(
        self,
        *,
        event_type: str,
        order: Order,
        remaining_before: int,
        remaining_after: int,
        fill_quantity: int = 0,
        cancelled_quantity: int = 0,
        unfilled_quantity: int = 0,
        expired_quantity: int = 0,
        liquidity_role: Optional[str] = None,
        event_source: Optional[str] = None,
    ) -> OrderLifecycleEvent:
        self.order_event_sequence += 1
        provenance = self._order_provenance(order)
        fill_qty = int(fill_quantity)
        signed_fill = fill_qty if order.side.is_bid() else -fill_qty
        role = None if liquidity_role is None else str(liquidity_role).lower()
        if role not in {None, "maker", "taker"}:
            raise RuntimeError(f"Unknown execution liquidity role: {role}")
        intent = "aggressive" if role == "taker" or isinstance(order, MarketOrder) else "passive"
        exchange_time = getattr(order, "exchange_event_time", None)
        exchange_sequence = getattr(order, "exchange_event_sequence", None)
        source = event_source or (
            "policy_submission" if event_type == "submit" else "exchange"
        )
        event = OrderLifecycleEvent(
            event_sequence=int(self.order_event_sequence),
            exchange_event_sequence=(
                None
                if exchange_sequence is None
                else int(exchange_sequence)
            ),
            exchange_time=None if exchange_time is None else int(exchange_time),
            event_type=str(event_type),
            event_source=str(source),
            order_id=int(order.order_id),
            order_type="market" if isinstance(order, MarketOrder) else "limit",
            symbol=str(order.symbol),
            agent_id=int(order.agent_id),
            time_placed=int(order.time_placed),
            limit_price=(
                None if getattr(order, "limit_price", None) is None else int(order.limit_price)
            ),
            is_hidden=(
                None if getattr(order, "is_hidden", None) is None else bool(order.is_hidden)
            ),
            side="BUY" if order.side.is_bid() else "SELL",
            order_liquidity_intent=intent,
            liquidity_role=role,
            requested_quantity=self._requested_quantity(order),
            remaining_quantity_before=int(remaining_before),
            remaining_quantity_after=int(remaining_after),
            signed_fill_quantity=int(signed_fill),
            fill_quantity=fill_qty,
            fill_price=(
                None if getattr(order, "fill_price", None) is None else int(order.fill_price)
            ),
            cancelled_quantity=int(cancelled_quantity),
            unfilled_quantity=int(unfilled_quantity),
            expired_quantity=int(expired_quantity),
            counterparty_order_id=(
                None
                if getattr(order, "counterparty_order_id", None) is None
                else int(order.counterparty_order_id)
            ),
            counterparty_agent_id=(
                None
                if getattr(order, "counterparty_agent_id", None) is None
                else int(order.counterparty_agent_id)
            ),
            pre_orderbook_hash=(
                None
                if getattr(order, "exchange_pre_orderbook_hash", None) is None
                else str(order.exchange_pre_orderbook_hash)
            ),
            post_orderbook_hash=(
                None
                if getattr(order, "exchange_post_orderbook_hash", None) is None
                else str(order.exchange_post_orderbook_hash)
            ),
            run_id=str(provenance.get("run_id", "")),
            decision_index=(
                None
                if provenance.get("decision_index") is None
                else int(provenance["decision_index"])
            ),
            requested_action_id=(
                None
                if provenance.get("requested_action_id") is None
                else int(provenance["requested_action_id"])
            ),
            projected_action_id=(
                None
                if provenance.get("projected_action_id") is None
                else int(provenance["projected_action_id"])
            ),
            executable_action_id=(
                None
                if provenance.get("executable_action_id") is None
                else int(provenance["executable_action_id"])
            ),
            action_mapping_fk=str(provenance.get("action_mapping_fk", "")),
            tensor_action_fk=str(provenance.get("tensor_action_fk", "")),
            policy_signature=str(provenance.get("policy_signature", "")),
        )
        self.inter_wakeup_order_events.append(event)
        self.episode_order_events.append(event)
        return event

    def _record_new_submissions(self, previous_order_ids: set[int]) -> None:
        new_order_ids = [
            order_id for order_id in self.orders if order_id not in previous_order_ids
        ]
        for order_id in new_order_ids:
            order = deepcopy(self.orders[order_id])
            requested_qty = self._requested_quantity(order)
            status = {
                "status": "submitted",
                "order": order,
                "requested_qty": requested_qty,
                "active_qty": requested_qty,
                "executed_qty": 0,
                "cancelled_qty": 0,
                "unfilled_qty": 0,
                "expired_qty": 0,
                "liquidity_roles": [],
                "order_liquidity_intent": (
                    "aggressive" if isinstance(order, MarketOrder) else "passive"
                ),
            }
            self.order_status[int(order_id)] = status
            self._validate_order_status(status)
            self._append_order_event(
                event_type="submit",
                order=order,
                remaining_before=0,
                remaining_after=requested_qty,
            )

    def order_executed(self, order: Order) -> None:
        order_id = order.order_id
        prior_status = self.order_status.get(order_id)
        liquidity_role = str(getattr(order, "execution_liquidity_role", "") or "").lower()
        if liquidity_role not in {"maker", "taker"}:
            raise RuntimeError("ABIDES execution message is missing a valid liquidity role")
        super().order_executed(order)
        executed_qty = order.quantity
        executed_price = order.fill_price
        assert executed_price is not None
        self.inter_wakeup_executed_orders.append(order)
        self.inter_wakeup_execution_liquidity_roles.append(liquidity_role)
        self.parsed_inter_wakeup_executed_orders.append((executed_qty, executed_price))
        self.episode_executed_orders.append(order)
        self.episode_execution_liquidity_roles.append(liquidity_role)
        self.parsed_episode_executed_orders.append((executed_qty, executed_price))

        requested_qty = self._requested_quantity(order)
        if prior_status is None:
            prior_status = {
                "requested_qty": requested_qty,
                "active_qty": requested_qty,
                "executed_qty": 0,
                "cancelled_qty": 0,
                "unfilled_qty": 0,
                "expired_qty": 0,
                "liquidity_roles": [],
            }
            self.order_status[order_id] = prior_status
        remaining_before = int(prior_status.get("active_qty", 0))
        if int(executed_qty) > remaining_before:
            raise RuntimeError("ABIDES fill quantity exceeds the tracked active quantity")
        prior_status["order"] = order
        prior_status["executed_qty"] = int(prior_status.get("executed_qty", 0)) + int(executed_qty)
        prior_status["active_qty"] = remaining_before - int(executed_qty)
        prior_status.setdefault("liquidity_roles", []).append(liquidity_role)
        prior_status["status"] = (
            "executed" if prior_status["active_qty"] == 0 else "partially_filled"
        )
        self._validate_order_status(prior_status)
        self._append_order_event(
            event_type="fill",
            order=order,
            remaining_before=remaining_before,
            remaining_after=int(prior_status["active_qty"]),
            fill_quantity=int(executed_qty),
            liquidity_role=liquidity_role,
        )

    def order_accepted(self, order: Order) -> None:
        super().order_accepted(order)
        requested_qty = self._requested_quantity(order)
        prior = self.order_status.get(order.order_id, {})
        executed_qty = int(prior.get("executed_qty", 0))
        cancelled_qty = int(prior.get("cancelled_qty", 0))
        unfilled_qty = int(prior.get("unfilled_qty", 0))
        expired_qty = int(prior.get("expired_qty", 0))
        active_qty = int(order.quantity)
        requested_qty = max(
            requested_qty,
            executed_qty + cancelled_qty + unfilled_qty + expired_qty + active_qty,
        )
        remaining_before = int(prior.get("active_qty", active_qty))
        status = {
            "status": "partially_filled" if executed_qty else "active",
            "order": order,
            "requested_qty": requested_qty,
            "active_qty": active_qty,
            "executed_qty": executed_qty,
            "cancelled_qty": cancelled_qty,
            "unfilled_qty": unfilled_qty,
            "expired_qty": expired_qty,
            "liquidity_roles": list(prior.get("liquidity_roles", [])),
            "order_liquidity_intent": "passive",
        }
        self.order_status[order.order_id] = status
        self._validate_order_status(status)
        self._append_order_event(
            event_type="accepted",
            order=order,
            remaining_before=remaining_before,
            remaining_after=active_qty,
        )

    def order_cancelled(self, order: Order) -> None:
        super().order_cancelled(order)
        order_id = order.order_id
        event_order = deepcopy(order)
        if int(order_id) in self.pending_cancel_provenance:
            event_order.tag = self.pending_cancel_provenance.pop(int(order_id))
        quantity = int(order.quantity)
        prior = self.order_status.get(order_id)
        if prior is None:
            requested_qty = self._requested_quantity(order)
            prior = {
                "requested_qty": requested_qty,
                "active_qty": requested_qty,
                "executed_qty": 0,
                "cancelled_qty": 0,
                "unfilled_qty": 0,
                "expired_qty": 0,
                "liquidity_roles": [],
            }
            self.order_status[order_id] = prior
        remaining_before = int(prior.get("active_qty", 0))
        cancel_qty = min(quantity, remaining_before)
        prior["order"] = order
        prior["active_qty"] = remaining_before - cancel_qty
        prior["cancelled_qty"] = int(prior.get("cancelled_qty", 0)) + cancel_qty
        prior["status"] = (
            "partially_filled_cancelled"
            if int(prior.get("executed_qty", 0)) > 0
            else "cancelled"
        )
        self._validate_order_status(prior)
        self._append_order_event(
            event_type="cancel",
            order=event_order,
            remaining_before=remaining_before,
            remaining_after=int(prior["active_qty"]),
            cancelled_quantity=cancel_qty,
        )

    def order_partial_cancelled(self, order: LimitOrder) -> None:
        super().order_partial_cancelled(order)
        event_order = deepcopy(order)
        if int(order.order_id) in self.pending_cancel_provenance:
            event_order.tag = self.pending_cancel_provenance.pop(int(order.order_id))
        prior = self.order_status.get(order.order_id)
        if prior is None:
            requested_qty = self._requested_quantity(order)
            prior = {
                "requested_qty": requested_qty,
                "active_qty": requested_qty,
                "executed_qty": 0,
                "cancelled_qty": 0,
                "unfilled_qty": 0,
                "expired_qty": 0,
                "liquidity_roles": [],
            }
            self.order_status[order.order_id] = prior
        remaining_before = int(prior.get("active_qty", 0))
        remaining_after = int(order.quantity)
        if remaining_after < 0 or remaining_after > remaining_before:
            raise RuntimeError("Invalid remaining quantity in partial cancellation")
        cancelled_qty = remaining_before - remaining_after
        prior["order"] = order
        prior["active_qty"] = remaining_after
        prior["cancelled_qty"] = int(prior.get("cancelled_qty", 0)) + cancelled_qty
        prior["status"] = "partially_filled" if int(prior.get("executed_qty", 0)) else "active"
        self._validate_order_status(prior)
        self._append_order_event(
            event_type="partial_cancel",
            order=event_order,
            remaining_before=remaining_before,
            remaining_after=remaining_after,
            cancelled_quantity=cancelled_qty,
        )

    def order_unfilled(
        self,
        order: Order,
        *,
        requested_quantity: int,
        filled_quantity: int,
        unfilled_quantity: int,
    ) -> None:
        super().order_unfilled(
            order,
            requested_quantity=requested_quantity,
            filled_quantity=filled_quantity,
            unfilled_quantity=unfilled_quantity,
        )
        prior = self.order_status.get(order.order_id)
        if prior is None:
            prior = {
                "requested_qty": int(requested_quantity),
                "active_qty": int(unfilled_quantity),
                "executed_qty": int(filled_quantity),
                "cancelled_qty": 0,
                "unfilled_qty": 0,
                "expired_qty": 0,
                "liquidity_roles": (["taker"] if filled_quantity else []),
            }
            self.order_status[order.order_id] = prior
        remaining_before = int(prior.get("active_qty", unfilled_quantity))
        prior["requested_qty"] = int(requested_quantity)
        prior["executed_qty"] = int(filled_quantity)
        prior["active_qty"] = 0
        prior["unfilled_qty"] = int(unfilled_quantity)
        prior["order"] = order
        prior["status"] = "partially_filled_unfilled" if filled_quantity else "unfilled"
        self._validate_order_status(prior)
        self._append_order_event(
            event_type="unfilled",
            order=order,
            remaining_before=remaining_before,
            remaining_after=0,
            unfilled_quantity=int(unfilled_quantity),
        )

    def close_resting_orders_at_terminal(self) -> tuple[Dict[str, Any], ...]:
        """Close local working quantities at the explicit evaluation boundary.

        The ABIDES kernel has already stopped at this point, so this is not an
        exchange cancellation.  Each still-active quantity is represented by a
        ``terminal_expire`` lifecycle event and conserved separately from fills,
        cancels, and market-order residuals.
        """

        terminal_events: List[Dict[str, Any]] = []
        candidate_ids = sorted(set(self.orders).union(self.order_status))
        for order_id in candidate_ids:
            status = self.order_status.get(int(order_id))
            live_order = self.orders.get(int(order_id))
            if status is None:
                if live_order is None:
                    continue
                requested_qty = self._requested_quantity(live_order)
                status = {
                    "status": "active",
                    "order": live_order,
                    "requested_qty": requested_qty,
                    "active_qty": int(live_order.quantity),
                    "executed_qty": requested_qty - int(live_order.quantity),
                    "cancelled_qty": 0,
                    "unfilled_qty": 0,
                    "expired_qty": 0,
                    "liquidity_roles": [],
                }
                self.order_status[int(order_id)] = status

            remaining = int(status.get("active_qty", 0))
            if remaining <= 0:
                self.orders.pop(int(order_id), None)
                self.pending_cancel_provenance.pop(int(order_id), None)
                self._validate_order_status(status)
                continue

            source_order = status.get("order") or live_order
            if source_order is None:
                raise RuntimeError("Active terminal order has no native order record")
            event_order = deepcopy(source_order)
            event_order.quantity = remaining
            event_order.fill_price = None
            event_order.execution_liquidity_role = None
            event_order.exchange_event_time = None
            event_order.exchange_event_sequence = None
            event_order.exchange_pre_orderbook_hash = None
            event_order.exchange_post_orderbook_hash = None
            event_order.counterparty_order_id = None
            event_order.counterparty_agent_id = None

            status["active_qty"] = 0
            status["expired_qty"] = int(status.get("expired_qty", 0)) + remaining
            status["status"] = (
                "partially_filled_terminal_expired"
                if int(status.get("executed_qty", 0)) > 0
                else "terminal_expired"
            )
            status["order"] = event_order
            self._validate_order_status(status)
            event = self._append_order_event(
                event_type="terminal_expire",
                event_source="terminal_boundary",
                order=event_order,
                remaining_before=remaining,
                remaining_after=0,
                expired_quantity=remaining,
            )
            terminal_events.append(event.to_dict())
            self.orders.pop(int(order_id), None)
            self.pending_cancel_provenance.pop(int(order_id), None)

        if self.orders:
            raise RuntimeError("Terminal order closure left local working orders open")
        return tuple(terminal_events)

    def new_inter_wakeup_reset(self) -> None:
        self.inter_wakeup_executed_orders = (
            []
        )  # list of executed orders between steps - is reset at every step
        self.parsed_inter_wakeup_executed_orders = []  # just tuple (price, qty)
        self.inter_wakeup_execution_liquidity_roles = []
        self.inter_wakeup_order_events = []

    def act(self, raw_state):
        # used by the background agent
        raise NotImplementedError

    def new_step_reset(self) -> None:
        self.inter_wakeup_executed_orders = (
            []
        )  # list of executed orders between steps - is reset at every step
        self.parsed_inter_wakeup_executed_orders = []  # just tuple (price, qty)
        self.inter_wakeup_execution_liquidity_roles = []
        self.inter_wakeup_order_events = []
