import unittest
from copy import deepcopy

from abides_markets.agents.background_v2.core_background_agent import (
    CoreBackgroundAgent,
)
from abides_markets.messages.orderbook import OrderExecutedMsg, OrderUnfilledMsg
from abides_markets.order_book import OrderBook
from abides_markets.orders import LimitOrder, MarketOrder, Side


class _ExchangeOwner:
    def __init__(self):
        self.mkt_open = 0
        self.current_time = 1
        self.book_logging = False
        self.book_log_depth = 10
        self.messages = []

    def send_message(self, agent_id, message):
        self.messages.append((agent_id, message))

    def logEvent(self, *args, **kwargs):
        del args, kwargs


def _agent():
    agent = object.__new__(CoreBackgroundAgent)
    agent.log_orders = False
    agent.holdings = {"CASH": 1_000_000}
    agent.orders = {}
    agent.order_status = {}
    agent.episode_executed_orders = []
    agent.inter_wakeup_executed_orders = []
    agent.episode_execution_liquidity_roles = []
    agent.inter_wakeup_execution_liquidity_roles = []
    agent.parsed_episode_executed_orders = []
    agent.parsed_inter_wakeup_executed_orders = []
    agent.episode_order_events = []
    agent.inter_wakeup_order_events = []
    agent.order_event_sequence = 0
    agent.pending_cancel_provenance = {}
    agent.logEvent = lambda *args, **kwargs: None
    return agent


class MarketOrderResidualTests(unittest.TestCase):
    def test_completely_unfilled_market_order_never_rests_or_remains_local(self):
        owner = _ExchangeOwner()
        book = OrderBook(owner, "ABM")
        order = MarketOrder(2, 1, "ABM", 7, Side.BID, order_id=70)

        book.handle_market_order(order)

        self.assertEqual(book.bids, [])
        self.assertEqual(book.asks, [])
        unfilled = [
            message
            for agent_id, message in owner.messages
            if agent_id == 2 and isinstance(message, OrderUnfilledMsg)
        ]
        self.assertEqual(len(unfilled), 1)
        message = unfilled[0]
        self.assertEqual(message.requested_quantity, 7)
        self.assertEqual(message.filled_quantity, 0)
        self.assertEqual(message.unfilled_quantity, 7)

        agent = _agent()
        agent.orders[order.order_id] = deepcopy(order)
        agent.order_unfilled(
            message.order,
            requested_quantity=message.requested_quantity,
            filled_quantity=message.filled_quantity,
            unfilled_quantity=message.unfilled_quantity,
        )
        self.assertNotIn(order.order_id, agent.orders)
        status = agent.order_status[order.order_id]
        self.assertEqual(status["active_qty"], 0)
        self.assertEqual(status["executed_qty"], 0)
        self.assertEqual(status["unfilled_qty"], 7)
        self.assertEqual(status["status"], "unfilled")
        self.assertEqual(
            status["requested_qty"],
            status["executed_qty"]
            + status["cancelled_qty"]
            + status["unfilled_qty"]
            + status["active_qty"],
        )

    def test_partially_filled_market_residual_closes_the_same_order(self):
        owner = _ExchangeOwner()
        book = OrderBook(owner, "ABM")
        resting = LimitOrder(1, 0, "ABM", 4, Side.ASK, 101, order_id=71)
        book.handle_limit_order(resting)
        owner.messages.clear()

        incoming = MarketOrder(2, 1, "ABM", 10, Side.BID, order_id=72)
        book.handle_market_order(incoming)

        taker_fills = [
            message.order
            for agent_id, message in owner.messages
            if agent_id == 2 and isinstance(message, OrderExecutedMsg)
        ]
        residuals = [
            message
            for agent_id, message in owner.messages
            if agent_id == 2 and isinstance(message, OrderUnfilledMsg)
        ]
        self.assertEqual(len(taker_fills), 1)
        self.assertEqual(taker_fills[0].quantity, 4)
        self.assertEqual(taker_fills[0].execution_liquidity_role, "taker")
        self.assertEqual(len(residuals), 1)
        self.assertEqual(residuals[0].requested_quantity, 10)
        self.assertEqual(residuals[0].filled_quantity, 4)
        self.assertEqual(residuals[0].unfilled_quantity, 6)
        self.assertEqual(book.bids, [])
        self.assertEqual(book.asks, [])

        agent = _agent()
        agent.orders[incoming.order_id] = deepcopy(incoming)
        agent.order_executed(taker_fills[0])
        residual = residuals[0]
        agent.order_unfilled(
            residual.order,
            requested_quantity=residual.requested_quantity,
            filled_quantity=residual.filled_quantity,
            unfilled_quantity=residual.unfilled_quantity,
        )

        self.assertNotIn(incoming.order_id, agent.orders)
        status = agent.order_status[incoming.order_id]
        self.assertEqual(status["requested_qty"], 10)
        self.assertEqual(status["executed_qty"], 4)
        self.assertEqual(status["unfilled_qty"], 6)
        self.assertEqual(status["active_qty"], 0)
        self.assertEqual(status["status"], "partially_filled_unfilled")
        self.assertEqual(
            [event.event_type for event in agent.episode_order_events],
            ["fill", "unfilled"],
        )


if __name__ == "__main__":
    unittest.main()
