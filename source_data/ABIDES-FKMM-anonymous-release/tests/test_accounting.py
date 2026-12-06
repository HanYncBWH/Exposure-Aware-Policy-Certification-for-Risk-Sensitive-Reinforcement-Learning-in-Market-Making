import math
import unittest

from abides_fkmm.accounting import (
    calculate_fill_accounting,
    calculate_terminal_accounting,
)


class _Side:
    def __init__(self, bid):
        self._bid = bid

    def is_bid(self):
        return self._bid


class _Order:
    def __init__(self, quantity, price, bid):
        self.quantity = quantity
        self.fill_price = price
        self.side = _Side(bid)


class AccountingTests(unittest.TestCase):
    def test_fee_and_rebate_use_execution_role(self):
        result = calculate_fill_accounting(
            [_Order(2, 100, True), _Order(3, 101, False)],
            ["maker", "taker"],
            transaction_fee_rate=1.0e-6,
            maker_rebate_rate=1.6e-5,
            mid_reference=100.0,
        )
        self.assertAlmostEqual(result.transaction_fee, 303.0e-6)
        self.assertAlmostEqual(result.maker_rebate, 200.0 * 1.6e-5)
        self.assertAlmostEqual(
            result.net_transaction_cost,
            result.transaction_fee - result.maker_rebate,
        )
        self.assertEqual(result.maker_fill_event_count, 1)
        self.assertEqual(result.taker_fill_event_count, 1)

    def test_terminal_liquidation_long_short_and_flat(self):
        long_result = calculate_terminal_accounting(
            inventory=4,
            exchange_cash=1000,
            best_bid=99,
            best_ask=101,
            mid_reference=100,
            transaction_fee_rate=1.0e-6,
        )
        self.assertEqual(long_result.side, "SELL")
        self.assertEqual(long_result.signed_fill_quantity, -4)
        self.assertEqual(long_result.inventory_after, 0)
        self.assertAlmostEqual(long_result.execution_shortfall_cost, 4)
        self.assertAlmostEqual(long_result.transaction_fee, 396.0e-6)

        short_result = calculate_terminal_accounting(
            inventory=-3,
            exchange_cash=1000,
            best_bid=99,
            best_ask=101,
            mid_reference=100,
            transaction_fee_rate=1.0e-6,
        )
        self.assertEqual(short_result.side, "BUY")
        self.assertEqual(short_result.signed_fill_quantity, 3)
        self.assertEqual(short_result.inventory_after, 0)

        flat_result = calculate_terminal_accounting(
            inventory=0,
            exchange_cash=1000,
            best_bid=99,
            best_ask=101,
            mid_reference=100,
            transaction_fee_rate=1.0e-6,
        )
        self.assertFalse(flat_result.required)
        self.assertTrue(math.isfinite(flat_result.fair_cash_after))


if __name__ == "__main__":
    unittest.main()
