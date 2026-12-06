import unittest

from abides_fkmm.action_contract import (
    contract_sha256,
    is_action_valid,
    valid_action_mask,
)
from abides_fkmm.abides_market_making_env import SubGymMarketsMarketMakingEnv_v0


class _Side:
    def __init__(self, bid):
        self._bid = bid

    def is_bid(self):
        return self._bid

    def is_ask(self):
        return not self._bid


class _OpenOrder:
    def __init__(self, quantity, bid):
        self.quantity = quantity
        self.side = _Side(bid)


class _GymAgent:
    def __init__(self, holdings=0, orders=None):
        self._holdings = holdings
        self.orders = dict(orders or {})

    def get_holdings(self, symbol):
        return self._holdings if symbol == "ABM" else 1_000_000


def _environment(holdings=0, orders=None):
    env = object.__new__(SubGymMarketsMarketMakingEnv_v0)
    env.step_index = 0
    env.cancel_all_every_n_steps = 1
    env.gym_agent = _GymAgent(holdings, orders)
    env.audit_run_metadata = {}
    env._pending_policy_decision = {}
    env.last_action_mapping = {}
    env.last_executable_orders = []
    env.ask_level = 1.0
    env.bid_level = 1.0
    env.action_to_levels = {0: (1.0, 1.0), 1: (-1.0, -1.0)}
    env.quote_participation_scale = 1.0
    env.tick_size = 1
    env.best_bid = 100
    env.best_ask = 102
    env.order_fixed_size = 10
    env.order_size_scale = 1.0
    env.inventory_limit = 10
    env.last_quoted_ask = None
    env.last_quoted_bid = None
    env.last_effective_order_size = 0
    env.last_action = -1
    env.last_requested_action = -1
    env.last_action_valid = True
    env.last_action_semantic = ""
    env.last_active_quoting = False
    env.last_liquidation_executed = False
    env._audit_order_before_submit = lambda **kwargs: None
    return env


class ActionMappingTests(unittest.TestCase):
    def test_inventory_reducing_action_does_not_requote(self):
        env = _environment(holdings=5)
        env.step_index = 1
        env.cancel_all_every_n_steps = 3
        actions = env._map_action_space_to_ABIDES_SIMULATOR_SPACE(1)
        self.assertEqual([row["type"] for row in actions], ["CCL_ALL", "MKT"])
        self.assertEqual(actions[1]["direction"], "SELL")
        self.assertNotIn("LMT", [row["type"] for row in actions])
        self.assertIsNone(env.last_quoted_bid)
        self.assertIsNone(env.last_quoted_ask)

    def test_inventory_capacity_clips_each_side(self):
        env = _environment(
            holdings=9,
            orders={"resting": _OpenOrder(quantity=2, bid=False)},
        )
        actions = env._map_action_space_to_ABIDES_SIMULATOR_SPACE(0)
        limits = [row for row in actions if row["type"] == "LMT"]
        buy = next(row for row in limits if row["direction"] == "BUY")
        sell = next(row for row in limits if row["direction"] == "SELL")
        self.assertEqual(buy["size"], 1)
        self.assertEqual(sell["size"], 10)
        self.assertTrue(env.last_action_mapping["mapping_override"])
        self.assertEqual(actions[0]["type"], "CCL_ALL")
        self.assertEqual(
            {row["provenance"]["action_mapping_fk"] for row in actions},
            {env.last_action_mapping["action_mapping_fk"]},
        )

    def test_liquidate_is_masked_and_falls_back_to_bilateral_quote_when_flat(self):
        observation = [0.0] + [0.0] * 9
        self.assertFalse(is_action_valid(observation, 1))
        self.assertFalse(bool(valid_action_mask(observation)[1]))

        env = _environment(holdings=0)
        actions = env._map_action_space_to_ABIDES_SIMULATOR_SPACE(1)

        self.assertIn("LMT", [row["type"] for row in actions])
        self.assertNotIn("MKT", [row["type"] for row in actions])
        self.assertEqual(env.last_requested_action, 1)
        self.assertEqual(env.last_action, 0)
        self.assertFalse(env.last_action_valid)
        self.assertEqual(env.last_action_semantic, "invalid_liquidate_flat_fallback")
        self.assertTrue(env.last_active_quoting)
        self.assertFalse(env.last_liquidation_executed)
        self.assertTrue(env.last_action_mapping["mapping_override"])
        self.assertEqual(
            env.last_action_mapping["mapping_reason"],
            "liquidate_invalid_at_flat_inventory",
        )
        self.assertEqual(len(contract_sha256()), 64)

    def test_liquidate_remains_valid_only_for_nonzero_inventory(self):
        observation = [0.1] + [0.0] * 9
        self.assertTrue(is_action_valid(observation, 1))
        env = _environment(holdings=5)
        env._map_action_space_to_ABIDES_SIMULATOR_SPACE(1)
        self.assertTrue(env.last_action_valid)
        self.assertTrue(env.last_liquidation_executed)
        self.assertFalse(env.last_active_quoting)


if __name__ == "__main__":
    unittest.main()
