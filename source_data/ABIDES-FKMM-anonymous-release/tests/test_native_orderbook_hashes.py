import unittest
from copy import deepcopy

from abides_markets.messages.orderbook import (
    OrderAcceptedMsg,
    OrderCancelledMsg,
    OrderExecutedMsg,
    OrderModifiedMsg,
    OrderPartialCancelledMsg,
    OrderReplacedMsg,
    OrderUnfilledMsg,
)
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


def _messages(owner, message_type):
    return [message for _, message in owner.messages if isinstance(message, message_type)]


class NativeOrderBookHashTests(unittest.TestCase):
    def assert_hash(self, value):
        self.assertIsInstance(value, str)
        self.assertEqual(len(value), 64)
        int(value, 16)

    def test_acceptance_hashes_actual_book_and_is_deterministic(self):
        owner = _ExchangeOwner()
        book = OrderBook(owner, "ABM")
        empty_hash = book._book_state_hash()
        order = LimitOrder(1, 1, "ABM", 10, Side.BID, 100, order_id=11)

        book.handle_limit_order(order)

        accepted = _messages(owner, OrderAcceptedMsg)[0].order
        self.assertEqual(accepted.exchange_pre_orderbook_hash, empty_hash)
        self.assertEqual(accepted.exchange_post_orderbook_hash, book._book_state_hash())
        self.assertNotEqual(
            accepted.exchange_pre_orderbook_hash,
            accepted.exchange_post_orderbook_hash,
        )
        self.assert_hash(accepted.exchange_pre_orderbook_hash)
        self.assert_hash(accepted.exchange_post_orderbook_hash)

        copied = deepcopy(accepted)
        self.assertEqual(
            copied.exchange_pre_orderbook_hash, accepted.exchange_pre_orderbook_hash
        )
        self.assertEqual(
            copied.exchange_post_orderbook_hash, accepted.exchange_post_orderbook_hash
        )

        other = OrderBook(_ExchangeOwner(), "ABM")
        other.handle_limit_order(
            LimitOrder(1, 1, "ABM", 10, Side.BID, 100, order_id=11)
        )
        other_accepted = _messages(other.owner, OrderAcceptedMsg)[0].order
        self.assertEqual(
            accepted.exchange_pre_orderbook_hash,
            other_accepted.exchange_pre_orderbook_hash,
        )
        self.assertEqual(
            accepted.exchange_post_orderbook_hash,
            other_accepted.exchange_post_orderbook_hash,
        )

    def test_match_pair_and_market_residual_retain_native_hashes(self):
        owner = _ExchangeOwner()
        book = OrderBook(owner, "ABM")
        book.handle_limit_order(
            LimitOrder(1, 0, "ABM", 4, Side.ASK, 101, order_id=21)
        )
        pre_match_hash = book._book_state_hash()
        owner.messages.clear()

        book.handle_market_order(
            MarketOrder(2, 1, "ABM", 10, Side.BID, order_id=22)
        )

        fills = _messages(owner, OrderExecutedMsg)
        self.assertEqual(len(fills), 2)
        maker = next(message.order for message in fills if message.order.agent_id == 1)
        taker = next(message.order for message in fills if message.order.agent_id == 2)
        self.assertEqual(
            maker.exchange_event_sequence, taker.exchange_event_sequence
        )
        self.assertEqual(maker.exchange_pre_orderbook_hash, pre_match_hash)
        self.assertEqual(taker.exchange_pre_orderbook_hash, pre_match_hash)
        self.assertEqual(
            maker.exchange_post_orderbook_hash, book._book_state_hash()
        )
        self.assertEqual(
            taker.exchange_post_orderbook_hash, book._book_state_hash()
        )
        self.assertNotEqual(
            maker.exchange_pre_orderbook_hash,
            maker.exchange_post_orderbook_hash,
        )

        residual = _messages(owner, OrderUnfilledMsg)[0].order
        self.assertEqual(
            residual.exchange_pre_orderbook_hash, book._book_state_hash()
        )
        self.assertEqual(
            residual.exchange_post_orderbook_hash, book._book_state_hash()
        )

    def test_cancel_partial_cancel_and_modify_hash_actual_mutations(self):
        owner = _ExchangeOwner()
        book = OrderBook(owner, "ABM")
        order = LimitOrder(1, 0, "ABM", 10, Side.BID, 100, order_id=31)
        book.handle_limit_order(order)
        owner.messages.clear()

        before_partial = book._book_state_hash()
        book.partial_cancel_order(order, 3)
        partial = _messages(owner, OrderPartialCancelledMsg)[0].new_order
        self.assertEqual(partial.exchange_pre_orderbook_hash, before_partial)
        self.assertEqual(partial.exchange_post_orderbook_hash, book._book_state_hash())
        self.assertNotEqual(before_partial, book._book_state_hash())

        owner.messages.clear()
        before_modify = book._book_state_hash()
        modified_order = deepcopy(order)
        modified_order.quantity = 5
        book.modify_order(order, modified_order)
        modified = _messages(owner, OrderModifiedMsg)[0].new_order
        self.assertEqual(modified.exchange_pre_orderbook_hash, before_modify)
        self.assertEqual(modified.exchange_post_orderbook_hash, book._book_state_hash())
        self.assertNotEqual(before_modify, book._book_state_hash())

        owner.messages.clear()
        before_cancel = book._book_state_hash()
        book.cancel_order(order)
        cancelled = _messages(owner, OrderCancelledMsg)[0].order
        self.assertEqual(cancelled.exchange_pre_orderbook_hash, before_cancel)
        self.assertEqual(cancelled.exchange_post_orderbook_hash, book._book_state_hash())
        self.assertNotEqual(before_cancel, book._book_state_hash())

    def test_replace_message_records_atomic_pre_and_post_book(self):
        owner = _ExchangeOwner()
        book = OrderBook(owner, "ABM")
        old_order = LimitOrder(1, 0, "ABM", 8, Side.ASK, 105, order_id=41)
        book.handle_limit_order(old_order)
        owner.messages.clear()
        before_replace = book._book_state_hash()
        new_order = LimitOrder(1, 1, "ABM", 6, Side.ASK, 106, order_id=42)

        book.replace_order(1, old_order, new_order)

        replaced = _messages(owner, OrderReplacedMsg)[0]
        self.assertEqual(
            replaced.old_order.exchange_event_sequence,
            replaced.new_order.exchange_event_sequence,
        )
        self.assertEqual(
            replaced.old_order.exchange_pre_orderbook_hash, before_replace
        )
        self.assertEqual(
            replaced.new_order.exchange_pre_orderbook_hash, before_replace
        )
        self.assertEqual(
            replaced.old_order.exchange_post_orderbook_hash, book._book_state_hash()
        )
        self.assertEqual(
            replaced.new_order.exchange_post_orderbook_hash, book._book_state_hash()
        )
        self.assertNotEqual(before_replace, book._book_state_hash())


if __name__ == "__main__":
    unittest.main()
