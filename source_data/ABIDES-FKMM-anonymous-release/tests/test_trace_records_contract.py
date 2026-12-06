import unittest
from decimal import Decimal

from abides_fkmm import CallablePolicyAdapter, PolicyDecision, RunContext
from abides_fkmm.trace_records import canonical_action_mapping_hash


def _context(horizon: int) -> RunContext:
    return RunContext(
        method="Fixed",
        gamma=0.0,
        policy_seed=3,
        scenario_seed=247,
        horizon=horizon,
        policy_signature="fixed-policy",
    )


class TraceRecordContractTests(unittest.TestCase):
    def test_run_context_rejects_ambiguous_seed_horizon_and_signature(self):
        invalid_changes = (
            {"scenario_seed": 247.5},
            {"policy_seed": Decimal("9007199254740992.1")},
            {"scenario_seed": 2**32},
            {"policy_seed": -1},
            {"horizon": 0},
            {"episode_index": -1},
            {"gamma": float("nan")},
            {"policy_signature": ""},
        )
        base = _context(30)
        for changes in invalid_changes:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    RunContext(**{**base.__dict__, **changes})

    def test_horizon_is_part_of_the_run_identity(self):
        h30 = _context(30).resolved()
        h60 = _context(60).resolved()

        self.assertNotEqual(h30.unit_id, h60.unit_id)
        self.assertNotEqual(h30.run_id, h60.run_id)
        self.assertNotEqual(h30.execution_id, h60.execution_id)

    def test_action_ids_are_exact_canonical_integers(self):
        for invalid in (-1, 9, 1.25, True, float("inf")):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    PolicyDecision(action_id=invalid)

        adapter = CallablePolicyAdapter(lambda observation: 2.5)
        with self.assertRaisesRegex(ValueError, "exact integer"):
            adapter.decide([0.0], step=0, run=_context(30))

        adapter = CallablePolicyAdapter(lambda observation: {"action_id": 8}, action_count=8)
        with self.assertRaisesRegex(ValueError, "outside"):
            adapter.decide([0.0], step=0, run=_context(30))

        with self.assertRaisesRegex(ValueError, "exact integer"):
            CallablePolicyAdapter(
                lambda observation: 0,
                action_count=Decimal("8.1"),
            )

    def test_discrete_callable_does_not_fabricate_actor_tensors(self):
        decision = CallablePolicyAdapter(lambda observation: 3).decide(
            [0.0], step=0, run=_context(30)
        )

        self.assertEqual(decision.action_id, 3)
        self.assertIsNone(decision.actor_input_tensor)
        self.assertIsNone(decision.raw_tensor_output)
        self.assertIsNone(decision.policy_actor_output)
        self.assertEqual(decision.tensor_kind, "")

    def test_action_mapping_hash_rejects_fractional_ids_and_steps(self):
        mapping = {
            "run_id": "run",
            "decision_index": 0,
            "requested_action_id": 1,
            "discretized_action_id": 1,
            "projected_action_id": 1,
            "executable_action_id": 1,
            "environment_canonical_action_id": 1,
            "policy_signature": "policy",
        }
        for key in (
            "decision_index",
            "requested_action_id",
            "discretized_action_id",
            "projected_action_id",
            "executable_action_id",
            "environment_canonical_action_id",
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "exact integer"):
                    canonical_action_mapping_hash({**mapping, key: 0.9})

        with self.assertRaisesRegex(ValueError, "exact integer"):
            canonical_action_mapping_hash(
                {**mapping, "decision_index": Decimal("9007199254740993.1")}
            )


if __name__ == "__main__":
    unittest.main()
