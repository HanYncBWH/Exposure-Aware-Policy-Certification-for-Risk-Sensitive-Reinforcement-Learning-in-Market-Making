import csv
import json
import math
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from abides_fkmm import (
    ArtifactExporter,
    CallablePolicyAdapter,
    RunContext,
    TraceRunner,
)


class _TraceEnvironment:
    transaction_fee = 1.0e-6
    maker_rebate = 1.6e-5

    def __init__(self, terminal_step=2):
        self.audit_run_metadata = {}
        self.previous_inventory = 0.0
        self.previous_exchange_cash = 1_000.0
        self.previous_mid = 100.0
        self.actual_simulator_seed = None
        self.reset_seed = None
        self.terminal_step = int(terminal_step)
        self.step_count = 0
        self.policy_context = {}

    def reset(self, seed=None):
        self.reset_seed = seed
        self.actual_simulator_seed = None if seed is None else int(seed)
        self.step_count = 0
        return np.asarray([0.0, 1.0], dtype=float)

    def set_policy_decision_context(self, payload):
        self.policy_context = dict(payload)

    def step(self, action):
        self.step_count += 1
        done = self.step_count >= self.terminal_step
        mapping = {
            **self.policy_context,
            "executable_action_id": int(action),
            "mapping_override": False,
        }
        info = {
            "action_mapping": mapping,
            "inventory_before": 0.0,
            "inventory_after_exchange": 0.0,
            "inventory": 0.0,
            "exchange_cash": 1_000.0,
            "fair_cash": 1_000.0,
            "midprice": 100.0 + self.step_count,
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
            "transaction_fee_rate": self.transaction_fee,
            "maker_rebate_rate": self.maker_rebate,
            "maker_fill_event_count": 0,
            "taker_fill_event_count": 0,
            "maker_fill_qty_abs": 0.0,
            "taker_fill_qty_abs": 0.0,
            "maker_fill_notional_abs": 0.0,
            "taker_fill_notional_abs": 0.0,
            "terminal_liquidation_cost": 0.0,
            "terminal_pnl": 0.0 if done else None,
            "actual_simulator_seed": self.actual_simulator_seed,
            "exchange_events": [],
        }
        observation = np.asarray([0.0, float(self.step_count + 1)], dtype=float)
        return observation, 0.0, done, info

    def finalize_episode(self):
        raise AssertionError("The fixture reaches done without forced finalization")


class _MisSeededTraceEnvironment(_TraceEnvironment):
    def reset(self, seed=None):
        observation = super().reset(seed=seed)
        self.actual_simulator_seed = int(seed) + 1
        return observation


def _context(seed=247):
    return RunContext(
        method="Fixed",
        gamma=0.0,
        policy_seed=13,
        scenario_seed=seed,
        horizon=2,
        policy_signature="fixed-policy",
        scenario_settings={"symbol": "ABM", "scenario": "seed-contract"},
    )


def _run(seed=247):
    environment = _TraceEnvironment()
    policy = CallablePolicyAdapter(
        lambda observation: 0,
        actor_kind="analytic",
        policy_signature="fixed-policy",
        action_count=9,
    )
    recorded = TraceRunner(environment).run(policy, _context(seed))
    return environment, recorded


class TraceRunnerContractTests(unittest.TestCase):
    def test_policy_and_environment_settings_cannot_silently_mismatch(self):
        environment = _TraceEnvironment()
        mismatched_policy = CallablePolicyAdapter(
            lambda observation: {
                "action_id": 0,
                "policy_signature": "different-policy",
            }
        )
        with self.assertRaisesRegex(ValueError, "signature"):
            TraceRunner(environment).run(mismatched_policy, _context())

        environment = _TraceEnvironment()
        context = _context()
        context = RunContext(
            **{
                **context.__dict__,
                "runtime_settings": {"transaction_fee": 2.0e-6},
            }
        )
        with self.assertRaisesRegex(ValueError, "runtime setting"):
            TraceRunner(environment).run(
                CallablePolicyAdapter(
                    lambda observation: 0,
                    policy_signature="fixed-policy",
                ),
                context,
            )

    def test_scenario_seed_is_the_explicit_simulator_seed_everywhere(self):
        environment, run = _run(247)

        self.assertEqual(environment.reset_seed, 247)
        self.assertEqual(environment.actual_simulator_seed, 247)
        self.assertEqual(run.context.scenario_seed, 247)
        self.assertEqual({row["scenario_seed"] for row in run.action_rows}, {247})
        self.assertEqual(
            {row["abides_scenario_seed"] for row in run.step_rows}, {247}
        )
        self.assertEqual(
            {row["scenario_seed"] for row in run.runtime_rows}, {247}
        )
        self.assertEqual(run.run_row["scenario_seed"], 247)

        _, repeated = _run(247)
        self.assertEqual(run.context.run_id, repeated.context.run_id)
        self.assertEqual(run.initial_state_hash, repeated.initial_state_hash)
        self.assertEqual(
            run.formal_run_accounting_hash,
            repeated.formal_run_accounting_hash,
        )

        _, other = _run(311)
        self.assertNotEqual(run.context.run_id, other.context.run_id)
        self.assertNotEqual(run.initial_state_hash, other.initial_state_hash)

    def test_environment_cannot_silently_replace_the_scenario_seed(self):
        environment = _MisSeededTraceEnvironment()
        policy = CallablePolicyAdapter(
            lambda observation: 0,
            policy_signature="fixed-policy",
        )
        with self.assertRaisesRegex(ValueError, "actual_simulator_seed"):
            TraceRunner(environment).run(policy, _context(247))

    def test_one_policy_unit_cannot_change_actor_spec_between_scenarios(self):
        first = TraceRunner(_TraceEnvironment()).run(
            CallablePolicyAdapter(
                lambda observation: 0,
                actor_kind="analytic",
                policy_signature="fixed-policy",
            ),
            _context(247),
        )
        second = TraceRunner(_TraceEnvironment()).run(
            CallablePolicyAdapter(
                lambda observation: 0,
                actor_kind="neural",
                policy_signature="fixed-policy",
            ),
            _context(311),
        )
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            with self.assertRaisesRegex(ValueError, "actor/tensor specifications"):
                ArtifactExporter(directory).export_runs([first, second])

    def test_exported_paths_are_neutral_and_numeric_payloads_are_finite(self):
        _, run = _run(247)
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            root = Path(directory)
            output = ArtifactExporter(root).export_runs([run])

            forbidden_words = (
                "not_official",
                "not-official",
                "bundle_",
                "surrogate",
                "backward",
                "reconstructed",
                "manual",
            )
            version_token = re.compile(
                r"(?:^|[_.-])v[0-9]+(?:[_.-]|$)", re.IGNORECASE
            )
            invalid_numeric_tokens = {
                "nan",
                "+nan",
                "-nan",
                "inf",
                "+inf",
                "-inf",
                "infinity",
                "+infinity",
                "-infinity",
            }

            for path in output.parent.rglob("*"):
                relative = path.relative_to(output.parent).as_posix()
                lowered = relative.lower()
                self.assertFalse(
                    any(word in lowered for word in forbidden_words), relative
                )
                self.assertIsNone(version_token.search(relative), relative)
                if not path.is_file():
                    continue
                if path.suffix == ".csv":
                    with path.open("r", encoding="utf-8", newline="") as handle:
                        for row in csv.reader(handle):
                            for value in row:
                                self.assertNotIn(
                                    value.strip().lower(), invalid_numeric_tokens
                                )
                elif path.suffix in {".json", ".jsonl"}:
                    text = path.read_text(encoding="utf-8")
                    payloads = (
                        [line for line in text.splitlines() if line.strip()]
                        if path.suffix == ".jsonl"
                        else [text]
                    )
                    for payload in payloads:
                        json.loads(
                            payload,
                            parse_constant=lambda token: (_ for _ in ()).throw(
                                AssertionError(f"non-finite JSON token: {token}")
                            ),
                        )
                elif path.suffix == ".npz":
                    with np.load(path, allow_pickle=False) as arrays:
                        for value in arrays.values():
                            if np.issubdtype(value.dtype, np.number):
                                self.assertTrue(np.isfinite(value).all(), path)

    def test_nan_is_rejected_before_a_trace_can_be_recorded(self):
        adapter = CallablePolicyAdapter(
            lambda observation: {
                "action_id": 0,
                "raw_tensor_output": [math.nan],
                "policy_signature": "bad-policy",
            }
        )
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            adapter.decide([0.0], step=0, run=_context())


if __name__ == "__main__":
    unittest.main()
