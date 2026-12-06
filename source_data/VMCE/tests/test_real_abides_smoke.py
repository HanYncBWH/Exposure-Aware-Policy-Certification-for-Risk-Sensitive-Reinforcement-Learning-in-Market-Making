import math
import os
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from abides_fkmm import (
    CallablePolicyAdapter,
    MarketMakingEnvironment,
    RunContext,
    TraceRunner,
)


@contextmanager
def _working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class RealAbidesSmokeTests(unittest.TestCase):
    def test_trace_runner_records_a_real_short_abides_path(self):
        scenario_seed = 208
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            with _working_directory(directory):
                environment = MarketMakingEnvironment(
                    background_config="rmsc03",
                    mkt_close="09:31:30",
                    timestep_duration="30s",
                    first_interval="00:00:30",
                    order_fixed_size=1,
                    inventory_limit=10,
                    transaction_fee=1.0e-6,
                    maker_rebate=1.6e-5,
                    background_config_extra_kvargs={
                        "num_noise_agents": 1,
                        "num_value_agents": 1,
                        "num_momentum_agents": 1,
                        "execution_agents": False,
                    },
                )
                policy = CallablePolicyAdapter(
                    lambda observation: 0,
                    actor_kind="analytic",
                    policy_signature="real-smoke-policy",
                    action_count=9,
                )
                context = RunContext(
                    method="Fixed",
                    gamma=0.0,
                    policy_seed=1,
                    scenario_seed=scenario_seed,
                    horizon=1,
                    policy_signature="real-smoke-policy",
                    scenario_settings={"market": "short-smoke"},
                )

                run = TraceRunner(environment).run(policy, context)

                self.assertEqual(environment.actual_simulator_seed, scenario_seed)
                self.assertEqual(run.context.scenario_seed, scenario_seed)
                self.assertEqual(
                    run.context.scenario_settings["background_config"], "rmsc03"
                )
                self.assertEqual(
                    run.context.runtime_settings["transaction_fee"], 1.0e-6
                )
                self.assertEqual(len(run.action_rows), 1)
                self.assertEqual(len(run.step_rows), 1)
                self.assertEqual(len(run.runtime_rows), 1)
                self.assertTrue(run.step_rows[0]["done"])
                self.assertTrue(run.initial_state_hash)
                self.assertTrue(run.terminal_state_hash)
                self.assertTrue(run.formal_run_accounting_hash)
                self.assertEqual(
                    run.runtime_rows[0]["scenario_seed"], scenario_seed
                )
                for value in (
                    run.run_row["terminal_pnl"],
                    run.run_row["reward_sum"],
                    run.run_row["fee_sum"],
                    run.run_row["maker_rebate_sum"],
                    run.run_row["net_transaction_cost_sum"],
                ):
                    self.assertTrue(math.isfinite(float(value)))
                self.assertTrue(
                    math.isclose(
                        run.run_row["terminal_cash"]
                        + run.run_row["terminal_inventory"]
                        * run.run_row["terminal_mid"],
                        run.run_row["terminal_mark_to_market_value"],
                        rel_tol=0.0,
                        abs_tol=1.0e-6,
                    )
                )
                self.assertEqual(environment.gym_agent.orders, {})
                self.assertTrue(
                    all(
                        int(status.get("active_qty", 0)) == 0
                        for status in environment.gym_agent.order_status.values()
                    )
                )
                exchange_inventory_path = [
                    float(row["exchange_inventory_after"]) for row in run.step_rows
                ]
                self.assertAlmostEqual(
                    run.run_row["mean_abs_inventory"],
                    sum(abs(value) for value in exchange_inventory_path)
                    / len(exchange_inventory_path),
                )
                terminal_outcome = json.loads(run.run_row["terminal_outcome"])
                self.assertEqual(
                    terminal_outcome["terminal_exchange_inventory"],
                    exchange_inventory_path[-1],
                )
                self.assertAlmostEqual(
                    run.run_row["terminal_liquidation_cost"],
                    run.run_row["terminal_liquidation_actual_execution_shortfall"]
                    + run.run_row["terminal_liquidation_residual_proxy"]
                    + sum(
                        float(row.get("transaction_fee_cost", 0.0) or 0.0)
                        - float(row.get("maker_rebate", 0.0) or 0.0)
                        for row in run.event_rows
                        if row.get("event_type") == "terminal_liquidation"
                    ),
                )
                for event in run.event_rows:
                    if event.get("event_source") == "exchange":
                        self.assertEqual(len(event["pre_orderbook_hash"]), 64)
                        self.assertEqual(len(event["post_orderbook_hash"]), 64)


if __name__ == "__main__":
    unittest.main()
