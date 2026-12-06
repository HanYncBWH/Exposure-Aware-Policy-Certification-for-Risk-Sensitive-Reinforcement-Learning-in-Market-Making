import json
import math
import unittest

from abides_fkmm import PolicyDecision, RunContext, TraceRecorder
from abides_fkmm.trace_records import (
    canonical_action_mapping_hash,
    canonical_tensor_action_hash,
)


class TerminalTraceIntegrityTests(unittest.TestCase):
    @staticmethod
    def _context(policy_signature="integrity-policy"):
        return RunContext(
            method="SPERL",
            gamma=1.0,
            policy_seed=11,
            scenario_seed=22,
            horizon=1,
            policy_signature=policy_signature,
            scenario_settings={"symbol": "ABM"},
            runtime_settings={
                "transaction_fee": 1.0e-6,
                "maker_rebate": 1.6e-5,
            },
        ).resolved()

    @staticmethod
    def _base_info(action_mapping):
        return {
            "action_mapping": action_mapping,
            "inventory_before": 0.0,
            "inventory_after_exchange": 1.0,
            "exchange_inventory": 1.0,
            "inventory": 0.0,
            "exchange_cash": 900.0,
            "fair_cash": 998.999801,
            "midprice": 100.0,
            "last_step_exchange_cashflow": -100.0,
            "last_step_raw_reward": 0.0,
            "last_step_reward": -1.000199,
            "last_step_gross_fee": 0.000199,
            "last_step_maker_rebate": 0.0,
            "last_step_net_transaction_cost": 0.000199,
            "last_step_execution_shortfall_cost": 1.0,
            "last_step_fill_qty_abs": 1.0,
            "executed_quantity": 1.0,
            "remaining_quantity": 0.0,
            "transaction_fee_rate": 1.0e-6,
            "maker_rebate_rate": 1.6e-5,
            "terminal_liquidation_cost": 1.000099,
            "terminal_pnl": -1.000199,
            "actual_simulator_seed": 22,
        }

    @staticmethod
    def _native_event(
        event_type,
        order_id,
        *,
        remaining_before,
        remaining_after,
        event_sequence,
        event_source="exchange",
        side="BUY",
        fill_quantity=0,
        fill_price=None,
        signed_fill_quantity=0,
        liquidity_role=None,
        expired_quantity=0,
    ):
        digest_before = f"{event_sequence + 1:064x}"
        digest_after = f"{event_sequence + 2:064x}"
        return {
            "event_sequence": event_sequence,
            "exchange_event_sequence": event_sequence,
            "exchange_time": 1_000 + event_sequence,
            "event_type": event_type,
            "event_source": event_source,
            "order_id": order_id,
            "order_type": "limit",
            "symbol": "ABM",
            "agent_id": 7,
            "time_placed": 900,
            "limit_price": 100,
            "is_hidden": False,
            "side": side,
            "order_liquidity_intent": "passive",
            "liquidity_role": liquidity_role,
            "requested_quantity": 1,
            "remaining_quantity_before": remaining_before,
            "remaining_quantity_after": remaining_after,
            "signed_fill_quantity": signed_fill_quantity,
            "fill_quantity": fill_quantity,
            "fill_price": fill_price,
            "cancelled_quantity": 0,
            "unfilled_quantity": 0,
            "expired_quantity": expired_quantity,
            "counterparty_order_id": 91 if fill_quantity else None,
            "counterparty_agent_id": 19 if fill_quantity else None,
            "pre_orderbook_hash": digest_before,
            "post_orderbook_hash": digest_after,
            "run_id": "",
            "decision_index": 0,
            "requested_action_id": 1,
            "projected_action_id": 1,
            "executable_action_id": 1,
            "action_mapping_fk": "mapping-fk",
            "tensor_action_fk": "tensor-fk",
            "policy_signature": "integrity-policy",
        }

    def test_exchange_risk_terminal_components_and_event_chains_close(self):
        context = self._context()
        recorder = TraceRecorder()
        recorder.begin_run(
            context,
            initial_observation=[0.0, 1.0],
            initial_snapshot={
                "inventory": 0.0,
                "exchange_cash": 1000.0,
                "midprice": 100.0,
            },
        )
        decision = PolicyDecision(
            action_id=1,
            actor_input_tensor=(0.0, 1.0),
            raw_tensor_output=(0.1, 0.2, 0.7),
            policy_signature=context.policy_signature,
        )
        mapping = {
            **decision.to_environment_context(),
            "run_id": context.run_id,
            "executable_action_id": 1,
            "environment_canonical_action_id": 1,
            "decision_index": 0,
        }
        tensor_fk = canonical_tensor_action_hash(
            {
                **mapping,
                "policy_signature": context.policy_signature,
            }
        )
        mapping["tensor_action_fk"] = tensor_fk
        mapping_fk = canonical_action_mapping_hash(mapping)
        mapping["action_mapping_fk"] = mapping_fk
        events = [
            self._native_event(
                "submit", 4, remaining_before=0, remaining_after=1,
                event_sequence=0, event_source="policy_submission",
            ),
            self._native_event(
                "accepted", 4, remaining_before=1, remaining_after=1,
                event_sequence=1,
            ),
            self._native_event(
                "fill", 4, remaining_before=1, remaining_after=0,
                event_sequence=2, fill_quantity=1, fill_price=100,
                signed_fill_quantity=1, liquidity_role="taker",
            ),
            self._native_event(
                "submit", 5, remaining_before=0, remaining_after=1,
                event_sequence=3, event_source="policy_submission",
            ),
            self._native_event(
                "accepted", 5, remaining_before=1, remaining_after=1,
                event_sequence=4,
            ),
            self._native_event(
                "terminal_expire", 5, remaining_before=1, remaining_after=0,
                event_sequence=5, event_source="terminal_boundary",
                expired_quantity=1,
            ),
            {
                "event_sequence": None,
                "exchange_event_sequence": None,
                "exchange_time": 2_000,
                "event_type": "terminal_liquidation",
                "event_source": "terminal_accounting",
                "order_id": None,
                "order_type": "terminal",
                "symbol": "ABM",
                "agent_id": 7,
                "time_placed": 2_000,
                "limit_price": None,
                "is_hidden": None,
                "side": "SELL",
                "order_liquidity_intent": "aggressive",
                "liquidity_role": "taker",
                "requested_quantity": 1,
                "remaining_quantity_before": 1,
                "remaining_quantity_after": 0,
                "signed_fill_quantity": -1,
                "fill_quantity": 1,
                "fill_price": 99,
                "cancelled_quantity": 0,
                "unfilled_quantity": 0,
                "expired_quantity": 0,
                "counterparty_order_id": None,
                "counterparty_agent_id": None,
                "pre_orderbook_hash": None,
                "post_orderbook_hash": None,
                "cash_delta": 99,
                "execution_shortfall_cost": 1,
                "mid_reference": 100,
                "decision_index": 0,
                "requested_action_id": 1,
                "projected_action_id": 1,
                "executable_action_id": 1,
                "action_mapping_fk": "mapping-fk",
                "tensor_action_fk": "tensor-fk",
                "policy_signature": context.policy_signature,
            },
        ]
        for event in events:
            event["action_mapping_fk"] = mapping_fk
            event["tensor_action_fk"] = tensor_fk
        info = self._base_info(mapping)
        info["exchange_events"] = events
        recorder.record_step(
            decision=decision,
            observation_before=[0.0, 1.0],
            observation_after=[0.0, 1.0],
            reward=-1.000199,
            done=True,
            info=info,
        )
        run = recorder.finish_run()

        self.assertEqual(run.step_rows[0]["inventory_after"], 0.0)
        self.assertEqual(run.step_rows[0]["exchange_inventory_after"], 1.0)
        self.assertEqual(run.run_row["mean_abs_inventory"], 1.0)
        self.assertEqual(run.run_row["inventory_variance"], 0.0)
        outcome = json.loads(run.run_row["terminal_outcome"])
        self.assertEqual(outcome["terminal_inventory"], 0.0)
        self.assertEqual(outcome["terminal_exchange_inventory"], 1.0)

        self.assertAlmostEqual(run.run_row["terminal_liquidation_cost"], 1.000099)
        self.assertEqual(
            run.run_row["terminal_liquidation_actual_execution_shortfall"], 0.0
        )
        self.assertEqual(run.run_row["terminal_liquidation_residual_proxy"], 1.0)
        self.assertAlmostEqual(
            run.run_row["terminal_liquidation_reward_charge"], 1.000099
        )
        terminal = next(
            row for row in run.event_rows
            if row["event_type"] == "terminal_liquidation"
        )
        self.assertEqual(terminal["residual_closeout_proxy_cost"], 1.0)
        expiry = next(
            row for row in run.event_rows if row["event_type"] == "terminal_expire"
        )
        self.assertEqual(expiry["expired_qty"], 1.0)
        for previous, following in zip(run.event_rows, run.event_rows[1:]):
            self.assertEqual(
                previous["post_state_accounting_hash"],
                following["pre_state_accounting_hash"],
            )
        fill = next(row for row in run.event_rows if row["event_type"] == "fill")
        self.assertEqual(fill["native_order_id"], 4)
        self.assertEqual(fill["counterparty_order_id"], 91)
        self.assertEqual(fill["counterparty_agent_id"], 19)
        self.assertEqual(len(fill["pre_orderbook_hash"]), 64)
        self.assertEqual(len(fill["post_orderbook_hash"]), 64)
        self.assertTrue(math.isfinite(run.run_row["terminal_pnl"]))

        first_event = run.event_rows[0]
        original_decision_index = first_event["decision_index"]
        first_event["decision_index"] = 1
        with self.assertRaisesRegex(ValueError, "decision_index"):
            TraceRecorder._validate_cross_file_linkage(run)
        first_event["decision_index"] = original_decision_index

    def test_tampered_tensor_foreign_key_is_rejected_before_recording(self):
        context = self._context()
        recorder = TraceRecorder()
        recorder.begin_run(
            context,
            initial_observation=[0.0, 1.0],
            initial_snapshot={
                "inventory": 0.0,
                "exchange_cash": 1000.0,
                "midprice": 100.0,
            },
        )
        decision = PolicyDecision(
            action_id=0,
            actor_input_tensor=(0.0, 1.0),
            raw_tensor_output=(0.1, 0.2, 0.7),
            policy_signature=context.policy_signature,
        )
        mapping = {
            **decision.to_environment_context(),
            "run_id": context.run_id,
            "decision_index": 0,
            "executable_action_id": 0,
            "environment_canonical_action_id": 0,
            "tensor_action_fk": "0" * 64,
        }
        with self.assertRaisesRegex(ValueError, "tensor_action_fk"):
            recorder.record_step(
                decision=decision,
                observation_before=[0.0, 1.0],
                observation_after=[0.0, 1.0],
                reward=0.0,
                done=True,
                info={"action_mapping": mapping},
            )

    def test_absent_actor_tensors_produce_no_tensor_linkage_or_rows(self):
        context = self._context("analytic-policy")
        recorder = TraceRecorder()
        recorder.begin_run(
            context,
            initial_observation=[0.0],
            initial_snapshot={
                "inventory": 0.0,
                "exchange_cash": 1000.0,
                "midprice": 100.0,
            },
        )
        decision = PolicyDecision(
            action_id=0,
            actor_kind="analytic",
            policy_signature=context.policy_signature,
        )
        info = {
            "action_mapping": {
                **decision.to_environment_context(),
                "executable_action_id": 0,
                "environment_canonical_action_id": 0,
                "decision_index": 0,
                "run_id": context.run_id,
            },
            "inventory_before": 0.0,
            "inventory_after_exchange": 0.0,
            "exchange_inventory": 0.0,
            "inventory": 0.0,
            "exchange_cash": 1000.0,
            "fair_cash": 1000.0,
            "midprice": 100.0,
            "last_step_exchange_cashflow": 0.0,
            "last_step_raw_reward": 0.0,
            "last_step_reward": 0.0,
            "last_step_gross_fee": 0.0,
            "last_step_maker_rebate": 0.0,
            "last_step_net_transaction_cost": 0.0,
            "last_step_execution_shortfall_cost": 0.0,
            "last_step_fill_qty_abs": 0.0,
            "executed_quantity": 0.0,
            "remaining_quantity": 0.0,
            "transaction_fee_rate": 1.0e-6,
            "maker_rebate_rate": 1.6e-5,
            "terminal_liquidation_cost": 0.0,
            "terminal_pnl": 0.0,
            "exchange_events": [],
        }
        mapping_fk = canonical_action_mapping_hash(info["action_mapping"])
        info["action_mapping"]["action_mapping_fk"] = mapping_fk
        recorder.record_step(
            decision=decision,
            observation_before=[0.0],
            observation_after=[0.0],
            reward=0.0,
            done=True,
            info=info,
        )
        run = recorder.finish_run()
        self.assertEqual(run.tensor_rows, [])
        self.assertIsNone(run.action_rows[0]["raw_tensor_fk"])
        self.assertIsNone(run.action_rows[0]["tensor_action_fk"])
        self.assertIsNone(run.action_rows[0]["raw_tensor_mapping_hash"])
        self.assertEqual(run.action_rows[0]["action_mapping_fk"], mapping_fk)


if __name__ == "__main__":
    unittest.main()
