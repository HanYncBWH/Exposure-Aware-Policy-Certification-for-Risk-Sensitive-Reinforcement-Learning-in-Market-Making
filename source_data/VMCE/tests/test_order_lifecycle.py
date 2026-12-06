import unittest
from copy import deepcopy

from abides_markets.agents.background_v2.core_background_agent import CoreBackgroundAgent
from abides_markets.orders import LimitOrder, Side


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


class OrderLifecycleTests(unittest.TestCase):
    def test_partial_fill_then_cancel_preserves_conservation(self):
        agent = _agent()
        order = LimitOrder(1, 0, "ABM", 10, Side.BID, 100, order_id=7)
        order.exchange_event_time = 1
        agent.orders[7] = deepcopy(order)
        agent._record_new_submissions(set())
        agent.order_accepted(deepcopy(order))

        fill = deepcopy(order)
        fill.quantity = 4
        fill.fill_price = 100
        fill.execution_liquidity_role = "maker"
        fill.exchange_event_time = 2
        agent.order_executed(fill)

        cancel = deepcopy(order)
        cancel.quantity = 6
        cancel.exchange_event_time = 3
        agent.order_cancelled(cancel)
        status = agent.order_status[7]
        self.assertEqual(status["requested_qty"], 10)
        self.assertEqual(status["executed_qty"], 4)
        self.assertEqual(status["cancelled_qty"], 6)
        self.assertEqual(status["active_qty"], 0)
        self.assertEqual(status["status"], "partially_filled_cancelled")
        self.assertEqual(
            [event.event_type for event in agent.episode_order_events],
            ["submit", "accepted", "fill", "cancel"],
        )
        self.assertIsNone(agent.episode_order_events[0].liquidity_role)
        self.assertIsNone(agent.episode_order_events[1].liquidity_role)
        self.assertEqual(agent.episode_order_events[2].liquidity_role, "maker")
        self.assertIsNone(agent.episode_order_events[3].liquidity_role)

    def test_terminal_boundary_expires_and_conserves_all_resting_quantity(self):
        agent = _agent()
        order = LimitOrder(1, 0, "ABM", 10, Side.ASK, 101, order_id=8)
        agent.orders[8] = deepcopy(order)
        agent._record_new_submissions(set())
        agent.order_accepted(deepcopy(order))

        fill = deepcopy(order)
        fill.quantity = 4
        fill.fill_price = 101
        fill.execution_liquidity_role = "maker"
        agent.order_executed(fill)
        events = agent.close_resting_orders_at_terminal()

        self.assertEqual(agent.orders, {})
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_type"], "terminal_expire")
        self.assertEqual(events[0]["event_source"], "terminal_boundary")
        self.assertEqual(events[0]["remaining_quantity_before"], 6)
        self.assertEqual(events[0]["remaining_quantity_after"], 0)
        self.assertEqual(events[0]["expired_quantity"], 6)
        status = agent.order_status[8]
        self.assertEqual(status["active_qty"], 0)
        self.assertEqual(status["executed_qty"], 4)
        self.assertEqual(status["expired_qty"], 6)
        self.assertEqual(status["status"], "partially_filled_terminal_expired")


if __name__ == "__main__":
    unittest.main()
