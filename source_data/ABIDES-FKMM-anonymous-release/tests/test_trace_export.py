import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from abides_fkmm import (
    ACTION_TO_LEVELS,
    ArtifactExporter,
    ArtifactTable,
    PolicyDecision,
    RunContext,
    SperlExperimentProvider,
    TraceRecorder,
)
from abides_fkmm.artifact_exporter import (
    ACTION_COLUMNS,
    ACTION_DISTRIBUTION_COLUMNS,
    ACTION_1_CAUSE_COLUMNS,
    LEDGER_COLUMNS,
    LIQUIDITY_ROLE_COLUMNS,
    METHOD_GAMMA_COLUMNS,
    TRACE_COLUMNS,
)
from abides_fkmm.trace_records import (
    FrozenEvaluationAudit,
    SperlPolicyAdapter,
    canonical_action_mapping_hash,
)


class TraceExportTests(unittest.TestCase):
    def test_export_directory_must_be_explicit_and_absolute(self):
        with self.assertRaises(ValueError):
            ArtifactExporter(Path("relative-output"))
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            with self.assertRaises(ValueError):
                ArtifactExporter(Path(directory), phase_name="../outside")
            for phase_name in ("v2", "not_official", "manual_results"):
                with self.subTest(phase_name=phase_name):
                    with self.assertRaises(ValueError):
                        ArtifactExporter(Path(directory), phase_name=phase_name)

    def _recorded_run(self, residuals=None, action_geometry=None):
        recorder = TraceRecorder()
        context = RunContext(
            method="SPERL",
            gamma=1.0,
            policy_seed=11,
            scenario_seed=22,
            horizon=1,
            policy_signature="policy-signature",
            policy_metadata={"max_iter": 20},
            scenario_settings={"symbol": "ABM"},
            runtime_settings={
                "transaction_fee": 1.0e-6,
                "maker_rebate": 1.6e-5,
                "action_to_levels": (
                    action_geometry
                    if action_geometry is not None
                    else {
                        str(action_id): list(levels)
                        for action_id, levels in ACTION_TO_LEVELS.items()
                    }
                ),
            },
        )
        run = context.resolved()
        recorder.begin_run(
            run,
            initial_observation=[0.0, 1.0],
            initial_snapshot={
                "inventory": 0.0,
                "exchange_cash": 1000.0,
                "midprice": 100.0,
                "actual_simulator_seed": 22,
            },
        )
        decision = PolicyDecision(
            action_id=1,
            actor_input_tensor=(0.0, 1.0),
            raw_tensor_output=(0.2, -0.1, 0.9),
            policy_actor_output=(0.2, -0.1, 0.9),
            raw_actor_action=0.9,
            actor_kind="sperl",
            tensor_schema_id="policy_features",
            tensor_kind="neural_actor",
            policy_signature="policy-signature",
            policy_visited_executable_residual=(
                None if residuals is None else residuals[0]
            ),
            policy_visited_local_residual=(
                None if residuals is None else residuals[1]
            ),
        )
        context_payload = decision.to_environment_context()
        context_payload.update(
            {
                "run_id": run.run_id,
                "decision_index": 0,
                "environment_canonical_action_id": 1,
                "executable_action_id": 1,
            }
        )
        mapping_fk = canonical_action_mapping_hash(context_payload)
        context_payload["action_mapping_fk"] = mapping_fk
        info = {
            "action_mapping": {
                **context_payload,
            },
            "inventory_before": 0.0,
            "inventory_after_exchange": 1.0,
            "inventory": 0.0,
            "exchange_cash": 900.0,
            "fair_cash": 998.998301,
            "midprice": 100.0,
            "last_step_exchange_cashflow": -100.0,
            "last_step_raw_reward": 0.0,
            "last_step_reward": -1.001699,
            "last_step_gross_fee": 99.0e-6,
            "last_step_maker_rebate": 100.0 * 1.6e-5,
            "last_step_net_transaction_cost": 99.0e-6 - 100.0 * 1.6e-5,
            "last_step_execution_shortfall_cost": 1.0,
            "last_step_fill_qty_abs": 1.0,
            "executed_quantity": 1.0,
            "remaining_quantity": 0.0,
            "transaction_fee_rate": 1.0e-6,
            "maker_rebate_rate": 1.6e-5,
            "maker_fill_event_count": 1,
            "taker_fill_event_count": 0,
            "maker_fill_qty_abs": 1.0,
            "taker_fill_qty_abs": 0.0,
            "maker_fill_notional_abs": 100.0,
            "taker_fill_notional_abs": 0.0,
            "terminal_liquidation_cost": 1.0 + 99.0e-6,
            "terminal_pnl": -1.001699,
            "actual_simulator_seed": 22,
            "exchange_events": [
                {
                    "event_type": "submit",
                    "decision_index": 0,
                    "requested_action_id": 1,
                    "projected_action_id": 1,
                    "executable_action_id": 1,
                    "order_id": 4,
                    "side": "BUY",
                    "liquidity_role": None,
                    "requested_quantity": 1,
                    "remaining_quantity_before": 0,
                    "remaining_quantity_after": 1,
                    "signed_fill_quantity": 0,
                    "fill_quantity": 0,
                    "action_mapping_fk": mapping_fk,
                },
                {
                    "event_type": "fill",
                    "decision_index": 0,
                    "requested_action_id": 1,
                    "projected_action_id": 1,
                    "executable_action_id": 1,
                    "order_id": 4,
                    "side": "BUY",
                    "liquidity_role": "maker",
                    "requested_quantity": 1,
                    "remaining_quantity_before": 1,
                    "remaining_quantity_after": 0,
                    "signed_fill_quantity": 1,
                    "fill_quantity": 1,
                    "fill_price": 100,
                    "action_mapping_fk": mapping_fk,
                },
                {
                    "event_type": "terminal_liquidation",
                    "event_source": "terminal_accounting",
                    "decision_index": 0,
                    "requested_action_id": 1,
                    "projected_action_id": 1,
                    "executable_action_id": 1,
                    "order_id": None,
                    "side": "SELL",
                    "liquidity_role": "taker",
                    "requested_quantity": 1,
                    "remaining_quantity_before": 1,
                    "remaining_quantity_after": 0,
                    "signed_fill_quantity": -1,
                    "fill_quantity": 1,
                    "fill_price": 99,
                    "cash_delta": 99,
                    "execution_shortfall_cost": 1,
                    "mid_reference": 100,
                    "action_mapping_fk": mapping_fk,
                },
            ],
        }
        recorder.record_step(
            decision=decision,
            observation_before=[0.0, 1.0],
            observation_after=[0.0, 1.0],
            reward=-1.001699,
            done=True,
            info=info,
        )
        return recorder.finish_run()

    def test_core_artifacts_use_existing_headers_and_no_trade_ranking_files(self):
        run = self._recorded_run()
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            exporter = ArtifactExporter(directory)
            output = exporter.export_runs([run])
            with (output / "test_action_trace.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                self.assertEqual(next(csv.reader(handle)), ACTION_COLUMNS)
            with (output / "test_trace_episode.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                self.assertEqual(next(csv.reader(handle)), TRACE_COLUMNS)
            with (output / "test_full_event_ledger.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                self.assertEqual(next(csv.reader(handle)), LEDGER_COLUMNS)
            self.assertFalse(any(output.rglob("*best*trade*")))
            self.assertFalse(any(output.rglob("*worst*trade*")))
            events = [
                json.loads(line)
                for line in (output / "raw" / "execution" / "test_exchange_events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertIsNone(events[0]["liquidity_role"])
            self.assertEqual(events[1]["liquidity_role"], "maker")
            self.assertEqual(events[2]["liquidity_role"], "taker")

            execution = output / "raw" / "execution"
            with (execution / "test_action_distribution.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, ACTION_DISTRIBUTION_COLUMNS)
                action_rows = list(reader)
            self.assertEqual([int(row["action_id"]) for row in action_rows], list(range(9)))
            action_1 = next(row for row in action_rows if row["action_id"] == "1")
            self.assertEqual(action_1["ledger_executed_count"], "1")
            self.assertEqual(float(action_1["ledger_executed_share"]), 1.0)
            self.assertAlmostEqual(
                sum(float(row["ledger_executed_share"]) for row in action_rows),
                1.0,
            )

            with (execution / "test_action_1_cause_summary.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, ACTION_1_CAUSE_COLUMNS)
                cause_rows = list(reader)
            self.assertEqual(len(cause_rows), 1)
            self.assertEqual(cause_rows[0]["cause_type"], "discrete_policy_selection")
            self.assertEqual(cause_rows[0]["action_1_count"], "1")

            with (execution / "test_liquidity_role_distribution.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, LIQUIDITY_ROLE_COLUMNS)
                role_rows = {row["liquidity_role"]: row for row in reader}
            self.assertEqual(role_rows["maker"]["exchange_fill_event_count"], "1")
            self.assertEqual(role_rows["taker"]["terminal_liquidation_event_count"], "1")

            with (output / "test_method_gamma_metrics.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, METHOD_GAMMA_COLUMNS)
                metric_rows = list(reader)
            self.assertEqual(len(metric_rows), 1)
            self.assertEqual(metric_rows[0]["formal_objective_mean_component"], "")
            self.assertEqual(metric_rows[0]["aggregate_mean_variance_objective"], "")
            self.assertEqual(metric_rows[0]["executable_rg_p95"], "")
            with (output / "test_final_eval.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                final_row = next(csv.DictReader(handle))
            self.assertEqual(final_row["selector_snapshot_count"], "")

            with (output / "policy_selector" / "test_policy_catalog.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                policy_row = next(csv.DictReader(handle))
            self.assertEqual(policy_row["selected_policy_signature"], "")
            self.assertEqual(policy_row["selector_signature"], "")
            self.assertEqual(policy_row["critic_model_signature"], "")

            policy_manifest = json.loads(
                (output / "test_policy_execution_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertNotIn("selector_evaluation_order", policy_manifest)
            stage_state = json.loads(
                (output / "test_stage_manifest.json").read_text(encoding="utf-8")
            )["state"]
            self.assertFalse(stage_state["frozen_state_audit_present"])
            self.assertNotIn("actor_parameter_update_count", stage_state)
            self.assertNotIn("critic_parameter_update_count", stage_state)

            with (output / "test_data_inventory.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                inventory_rows = list(csv.DictReader(handle))
            inventory = {row["path"]: row for row in inventory_rows}
            self.assertIn("test_action_trace.csv", inventory)
            action_bytes = (output / "test_action_trace.csv").read_bytes()
            self.assertEqual(
                inventory["test_action_trace.csv"]["sha256"],
                hashlib.sha256(action_bytes).hexdigest(),
            )
            master = json.loads(
                (output / "test_master_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(master["inventory_record_count"], len(inventory_rows))
            self.assertTrue(
                (execution / "test_execution_data_manifest.json").is_file()
            )
            self.assertTrue(
                (execution / "test_scenario_setting_manifest.json").is_file()
            )

    def test_frozen_audit_and_sperl_tensor_contract(self):
        audit = FrozenEvaluationAudit(
            "a", "a", "c", "c", "o", "o", "r", "r", "s", "s"
        )
        audit.validate()
        adapter = SperlPolicyAdapter(
            lambda observation: {
                "action_id": 1,
                "raw_tensor_output": [0.1, 0.2, 0.7],
                "policy_signature": "selected",
            }
        )
        decision = adapter.decide(
            [0.0],
            step=0,
            run=RunContext("SPERL", 1.0, 1, 2, 1, "selected"),
        )
        self.assertEqual(len(decision.raw_tensor_output), 3)
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            output = ArtifactExporter(directory).export_runs(
                [self._recorded_run()], frozen_audit=audit
            )
            state = json.loads(
                (output / "test_stage_manifest.json").read_text(encoding="utf-8")
            )["state"]
            self.assertTrue(state["frozen_state_audit_present"])
            self.assertEqual(state["actor_parameter_update_count"], 0)
            self.assertEqual(state["critic_parameter_update_count"], 0)
            self.assertEqual(state["optimizer_step_count"], 0)
            self.assertEqual(state["selector_update_count"], 0)

    def test_recorded_residuals_are_aggregated_without_inventing_missing_values(self):
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            output = ArtifactExporter(directory).export_runs(
                [self._recorded_run((0.02, 0.03))]
            )
            with (output / "test_final_eval.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                final_row = next(csv.DictReader(handle))
            with (output / "test_method_gamma_metrics.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                method_row = next(csv.DictReader(handle))
            self.assertEqual(float(final_row["executable_rg_p95"]), 0.02)
            self.assertEqual(float(final_row["local_rg_p95"]), 0.03)
            self.assertEqual(float(method_row["executable_rg_p95"]), 0.02)
            self.assertEqual(float(method_row["local_rg_p95"]), 0.03)
            self.assertEqual(method_row["formal_objective_variance_component"], "")

    def test_runtime_action_override_and_cross_file_keys_are_enforced(self):
        geometry = {
            str(action_id): list(levels)
            for action_id, levels in ACTION_TO_LEVELS.items()
        }
        geometry["0"] = [7.0, 8.0]
        run = self._recorded_run(action_geometry=geometry)
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            output = ArtifactExporter(directory).export_runs([run])
            manifest = json.loads(
                (
                    output
                    / "raw"
                    / "execution"
                    / "test_execution_data_manifest.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["canonical_action_geometry"]["0"], [7.0, 8.0])
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            with self.assertRaisesRegex(ValueError, "Duplicate run_id"):
                ArtifactExporter(directory).export_runs([run, run])
        run.event_rows[0]["action_mapping_fk"] = "unlinked"
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            with self.assertRaisesRegex(ValueError, "no action"):
                ArtifactExporter(directory).export_runs([run])

    def test_fractional_event_step_and_action_provenance_are_rejected(self):
        for field, value in (
            ("t_before", 0.9),
            ("t_after", 1.9),
            ("decision_index", 0.9),
            ("requested_action_id", 0.9),
            ("projected_action_id", 0.9),
            ("executable_action_id", 0.9),
        ):
            with self.subTest(field=field):
                run = self._recorded_run()
                run.event_rows[0][field] = value
                with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
                    with self.assertRaisesRegex(ValueError, "exact integer"):
                        ArtifactExporter(directory).export_runs([run])

    def test_post_record_accounting_and_runtime_environment_tampering_are_rejected(self):
        run = self._recorded_run()
        run.step_rows[0]["step_reward"] += 123.0
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            with self.assertRaisesRegex(ValueError, "Terminal PnL|accounting"):
                ArtifactExporter(directory).export_runs([run])

        run = self._recorded_run()
        run.runtime_rows[0]["scenario_seed"] = 23
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            with self.assertRaisesRegex(ValueError, "run context"):
                ArtifactExporter(directory).export_runs([run])

        run = self._recorded_run()
        run.runtime_rows[0]["runtime_environment_config_hash"] = "changed"
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            with self.assertRaisesRegex(ValueError, "run context"):
                ArtifactExporter(directory).export_runs([run])

    def test_provider_rejects_core_overwrite_selector_bypass_and_nonfinite_csv(self):
        audit = FrozenEvaluationAudit(
            "a", "a", "c", "c", "o", "o", "r", "r", "s", "s"
        )
        core_provider = SperlExperimentProvider(
            {"test_forward/execution_manifest.json": {"replacement": True}},
            frozen_audit=audit,
        )
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            with self.assertRaisesRegex(ValueError, "core artifact"):
                ArtifactExporter(directory).export_runs(
                    [self._recorded_run()], experiment_provider=core_provider
                )
        with self.assertRaisesRegex(ValueError, "validated selector_records"):
            SperlExperimentProvider(
                {"test_forward/selector_diagnostics.json": {}},
                frozen_audit=audit,
            )
        for relative in (
            "v2/payload.json",
            "not_official/payload.json",
            "best_trades/rows.json",
        ):
            with self.subTest(relative=relative):
                with self.assertRaises(ValueError):
                    SperlExperimentProvider(
                        {relative: {}},
                        frozen_audit=audit,
                    )
        duplicate_rank_records = (
            {
                "selection_group": "group",
                "candidate_policy_signature": "selected-policy",
                "selected_policy_signature": "selected-policy",
                "residual_feasible": True,
                "objective_rank": 1,
                "selected": True,
            },
            {
                "selection_group": "group",
                "candidate_policy_signature": "other-policy",
                "selected_policy_signature": "selected-policy",
                "residual_feasible": True,
                "objective_rank": 1,
                "selected": False,
            },
        )
        with self.assertRaisesRegex(ValueError, "ranks must be unique"):
            SperlExperimentProvider(
                {},
                frozen_audit=audit,
                selector_records=duplicate_rank_records,
            )
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            csv_path = Path(directory) / "invalid.csv"
            csv_path.write_text("metric\nNaN\n", encoding="utf-8")
            invalid_payloads = (
                ArtifactTable(("metric",), ({"metric": float("nan")},)),
                "metric\nInf\n",
                b"metric\n-Infinity\n",
                csv_path,
            )
            for index, payload in enumerate(invalid_payloads):
                with self.subTest(payload_type=type(payload).__name__):
                    with self.assertRaisesRegex(ValueError, "NaN or Inf|finite"):
                        SperlExperimentProvider(
                            {f"test_forward/extensions/input_{index}.csv": payload},
                            frozen_audit=audit,
                        )

    def test_genuine_sperl_extensions_are_linked_without_overwriting_core_metrics(self):
        audit = FrozenEvaluationAudit(
            "a", "a", "c", "c", "o", "o", "r", "r", "s", "s"
        )
        formal_row = {
            "method": "SPERL",
            "gamma": 1.0,
            "policy_count": 1,
            "scenario_observation_count": 1,
            "pnl_mean": 0.5,
            "formal_objective_mean_component": 0.5,
            "formal_objective_variance_component": 0.25,
            "formal_mean_variance_objective": 0.25,
            "objective_mean": 0.25,
            "aggregate_objective_mean_component": 0.5,
            "aggregate_objective_variance_component": 0.25,
            "within_policy_variance_component": 0.25,
            "between_policy_variance_component": 0.0,
            "aggregate_mean_variance_objective": 0.25,
        }
        selector_record = {
            "selection_group": "SPERL:1:11",
            "candidate_policy_signature": "policy-signature",
            "selected_policy_signature": "policy-signature",
            "residual_feasible": True,
            "objective_rank": 1,
            "selected": True,
        }
        provider = SperlExperimentProvider(
            {
                "test_forward/experiment_metrics/sperl_method_gamma_objectives.csv": ArtifactTable(
                    tuple(METHOD_GAMMA_COLUMNS), (formal_row,)
                ),
            },
            frozen_audit=audit,
            selector_records=(selector_record,),
        )
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as directory:
            output = ArtifactExporter(directory).export_runs(
                [self._recorded_run()],
                experiment_provider=provider,
                frozen_audit=audit,
            )
            with (output / "test_method_gamma_metrics.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["formal_objective_variance_component"], "")
            with (
                output
                / "experiment_metrics"
                / "sperl_method_gamma_objectives.csv"
            ).open("r", encoding="utf-8", newline="") as handle:
                extension_row = next(csv.DictReader(handle))
            self.assertEqual(
                float(extension_row["formal_objective_variance_component"]), 0.25
            )
            self.assertTrue(
                (
                    output
                    / "policy_selector"
                    / "test_selector_diagnostics.csv"
                ).is_file()
            )
            master = json.loads(
                (output / "test_master_manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(master["experiment_extensions"]["provider_present"])
            self.assertEqual(
                master["experiment_extensions"]["validated_selector_record_count"],
                1,
            )
            with (output / "policy_selector" / "test_policy_catalog.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                catalog_row = next(csv.DictReader(handle))
            self.assertEqual(
                catalog_row["selected_policy_signature"], "policy-signature"
            )
            with (output / "test_data_inventory.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                paths = {row["path"] for row in csv.DictReader(handle)}
            self.assertIn(
                "policy_selector/test_selector_diagnostics.csv", paths
            )


if __name__ == "__main__":
    unittest.main()
