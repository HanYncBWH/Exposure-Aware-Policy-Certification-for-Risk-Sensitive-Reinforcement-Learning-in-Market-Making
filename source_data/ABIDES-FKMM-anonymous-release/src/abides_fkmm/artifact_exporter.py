from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from .abides_market_making_env import ACTION_TO_LEVELS
from .trace_records import (
    ExperimentArtifactProvider,
    FrozenEvaluationAudit,
    canonical_action_id,
    canonical_action_mapping_hash,
    canonical_hash,
    canonical_json,
    canonical_tensor_action_hash,
    exact_integer,
    validate_neutral_relative_path,
)
from .trace_recorder import RecordedRun, TraceRecorder


ACTION_COLUMNS = "run_id,execution_id,unit_id,method,gamma,policy_seed,scenario_seed,t,actor_input_tensor,policy_actor_output,raw_tensor_output,raw_actor_action,requested_action_id,discretized_action_id,projected_action_id,projection_override,projection_reason,mapping_override,mapping_reason,policy_visited_executable_residual,policy_visited_local_residual,policy_visited_executable_residual_definition,policy_visited_local_residual_definition,critic_model_signature,environment_canonical_action_id,environment_executable_action_id,ledger_action_id,action_id,actor_kind,actor_parameter_signature,actor_config_hash,tensor_schema_id,tensor_kind,raw_tensor_fk,tensor_action_fk,action_mapping_fk,policy_signature,formal_run_accounting_hash,raw_tensor_mapping_hash".split(",")
LEDGER_COLUMNS = "run_id,unit_id,method,gamma,policy_seed,scenario_seed,episode_index,horizon,policy_signature,formal_scenario_setting_hash,runtime_environment_config_hash,initial_state_hash,terminal_state_hash,policy_visited_executable_residual_definition,policy_visited_local_residual_definition,event_id,event_sequence,event_type,t_before,t_after,side,liquidity_role,order_id,order_qty,remaining_qty_before,remaining_qty_after,signed_fill_qty,fill_qty_abs,fill_price,cash_delta,transaction_fee_cost,maker_rebate,net_transaction_cost,execution_shortfall_cost,residual_closeout_proxy_cost,residual_unfilled_qty,mid_reference,pre_orderbook_hash,post_orderbook_hash,pre_state_accounting_hash,post_state_accounting_hash,action_mapping_fk,tensor_action_fk,formal_run_accounting_hash,execution_id,native_event_sha256".split(",")
LEDGER_COLUMNS += "native_event_sequence,exchange_event_sequence,exchange_time,event_source,native_order_id,order_type,symbol,native_agent_id,time_placed,limit_price,is_hidden,order_liquidity_intent,cancelled_qty,expired_qty,counterparty_order_id,counterparty_agent_id,decision_index,requested_action_id,projected_action_id,executable_action_id,event_run_id,event_policy_signature".split(",")
LEDGER_COLUMNS += "native_mid_reference_available,mid_reference_basis".split(",")
RUN_COLUMNS = "run_id,unit_id,method,gamma,policy_seed,scenario_seed,episode_index,horizon,policy_signature,formal_scenario_setting_hash,runtime_environment_config_hash,initial_state_hash,terminal_state_hash,policy_visited_executable_residual_definition,policy_visited_local_residual_definition,raw_reward_sum,reward_sum,reward_scale,terminal_outcome,terminal_pnl,inventory_variance,mean_abs_inventory,terminal_liquidation_cost,terminal_liquidation_actual_execution_shortfall,terminal_liquidation_residual_proxy,terminal_liquidation_reward_charge,terminal_residual_unfilled_qty,terminal_inventory,terminal_cash,terminal_mid,terminal_mark_to_market_value,fee_sum,maker_rebate_sum,net_transaction_cost_sum,fair_total_cost_sum,action_1_count,action_total,action_1_share,maker_fill_count,taker_fill_count,formal_run_accounting_hash,execution_id".split(",")
FINAL_COLUMNS = "unit_id,method,gamma,policy_seed,policy_signature,scenario_count,scenario_seeds,terminal_outcomes,pnl_mean,reward_scale,raw_reward_mean_component,raw_reward_variance_component,formal_objective_mean_component,formal_objective_variance_component,formal_mean_variance_objective,objective_mean,aggregate_mean_variance_objective,inventory_variance,mean_abs_inventory,terminal_liquidation_cost,action_1_share,maker_fill_count,taker_fill_count,formal_run_accounting_hashes,executable_rg_p95,local_rg_p95,selector_snapshot_count".split(",")
TRACE_COLUMNS = "run_id,env_kind,method,gamma,seed,symbol,episode_index,logical_weight,abides_scenario_seed,t,t_before,t_after,action,intraday_phase_enabled,intraday_phase_name,intraday_phase_start_frac,intraday_phase_end_frac,intraday_phase_order_fixed_size,intraday_phase_order_fixed_size_applied,intraday_phase_inventory_limit,intraday_phase_inventory_limit_applied,intraday_phase_partial_fill_intensity,intraday_phase_partial_fill_intensity_applied,intraday_phase_quote_participation_scale,intraday_phase_quote_participation_scale_applied,intraday_phase_cancel_all_every_n_steps,intraday_phase_cancel_all_every_n_steps_applied,intraday_phase_post_fill_markout_scale,intraday_phase_post_fill_markout_scale_applied,intraday_phase_bid_post_fill_markout_scale,intraday_phase_bid_post_fill_markout_scale_applied,intraday_phase_ask_post_fill_markout_scale,intraday_phase_ask_post_fill_markout_scale_applied,intraday_phase_inventory_reducing_post_fill_markout_scale,intraday_phase_inventory_reducing_post_fill_markout_scale_applied,intraday_phase_bid_inventory_reducing_post_fill_markout_scale,intraday_phase_bid_inventory_reducing_post_fill_markout_scale_applied,intraday_phase_ask_inventory_reducing_post_fill_markout_scale,intraday_phase_ask_inventory_reducing_post_fill_markout_scale_applied,intraday_phase_inventory_reducing_relief_max_abs_before,intraday_phase_inventory_reducing_relief_max_abs_before_applied,intraday_phase_midprice_return_scale,intraday_phase_midprice_return_scale_applied,intraday_phase_midprice_jump_scale,intraday_phase_midprice_jump_scale_applied,intraday_phase_switching_smoothness,intraday_phase_switching_smoothness_applied,intraday_phase_switching_progress,intraday_phase_effective_midprice_return_scale,intraday_phase_midprice_raw_after,intraday_phase_midprice_adjusted_after,intraday_phase_midprice_return_adjustment_delta,intraday_phase_spread_scale,intraday_phase_spread_scale_applied,intraday_phase_spread_raw_after,intraday_phase_spread_adjusted_after,intraday_phase_inventory_exposure_markout_sensitivity,intraday_phase_inventory_exposure_markout_sensitivity_applied,terminal_only,step_reward,raw_step_reward,effective_step_reward,raw_minus_effective_step_reward,reward_accounting_mode,event_lifecycle_pnl_mode,event_lifecycle_pnl_delta,event_lifecycle_cumulative_pnl,objective_value,terminal_pnl,cum_reward_delta,cum_reward_after,cashflow_delta,mark_to_market_delta,snapshot_cashflow_delta,snapshot_mark_to_market_delta,raw_effective_spread_capture_delta,raw_realized_spread_delta,raw_adverse_selection_delta,raw_bid_buy_realized_spread_delta,raw_bid_buy_adverse_selection_delta,raw_ask_sell_realized_spread_delta,raw_ask_sell_adverse_selection_delta,post_fill_markout_scale_applied,post_fill_markout_adjustment_delta,inventory_reducing_markout_scale_used,bid_inventory_reducing_markout_scale_used,ask_inventory_reducing_markout_scale_used,inventory_reducing_markout_reducing,inventory_reducing_relief_max_abs_before,inventory_reducing_markout_relief_allowed,inventory_reducing_markout_adjustment_delta,inventory_exposure_markout_sensitivity_used,inventory_exposure_markout_multiplier,inventory_exposure_markout_building,inventory_exposure_markout_adjustment_delta,bid_post_fill_markout_scale_used,ask_post_fill_markout_scale_used,terminal_mark_delta,fee_delta,maker_rebate_delta,net_transaction_cost_delta,liquidity_role,maker_fill_event_count,taker_fill_event_count,maker_fill_qty_abs,taker_fill_qty_abs,maker_fill_notional_abs,taker_fill_notional_abs,slippage_reward_delta,terminal_liquidation_delta,terminal_liquidation_execution_delta,terminal_liquidation_residual_delta,terminal_liquidation_reward_charge_delta,terminal_liquidation_cost_after,inventory_before,inventory_after,inventory_delta,executed_quantity_delta,executed_quantity_after,remaining_quantity_delta,remaining_quantity_after,fill_event_count,raw_fill_event_count,state_delta_fill_fallback_used,has_execution_fill,has_inventory_exposure,side,fill_qty_abs,signed_fill_qty,fill_price,quote_price,mid_before,mid_after,quote_bid,quote_ask,quote_spread,bid_depth_top,ask_depth_top,bid_depth_3,ask_depth_3,mean_depth_top,mean_depth_3,depth_imbalance_top,depth_imbalance_3,queue_depth_proxy,ask_queue_progress,bid_queue_progress,effective_order_size,spread_capture_delta,effective_spread_capture_delta,realized_spread_delta,adverse_selection_delta,bid_buy_fill_qty_abs,ask_sell_fill_qty_abs,bid_buy_effective_spread_capture_delta,bid_buy_realized_spread_delta,bid_buy_adverse_selection_delta,ask_sell_effective_spread_capture_delta,ask_sell_realized_spread_delta,ask_sell_adverse_selection_delta,bid_buy_mid_move_after_fill_qty_weighted_sum,ask_sell_mid_move_after_fill_qty_weighted_sum,fair_transaction_fee_cost_delta,fair_maker_rebate_delta,fair_net_transaction_cost_delta,fair_terminal_liquidation_cost_delta,fair_terminal_liquidation_cost_metric_delta,fair_quote_message_cost_delta,fair_cancel_replace_cost_delta,fair_inventory_carry_cost_delta,fair_forced_liquidation_action_cost_delta,fair_total_cost_delta,fair_mark_to_market_delta,fair_cashflow_terminal_mark_delta".split(",")
METHOD_GAMMA_COLUMNS = "method,gamma,policy_count,scenario_observation_count,pnl_mean,formal_objective_mean_component,formal_objective_variance_component,formal_mean_variance_objective,objective_mean,inventory_variance,mean_abs_inventory,terminal_liquidation_cost,action_1_share,aggregate_objective_mean_component,aggregate_objective_variance_component,within_policy_variance_component,between_policy_variance_component,aggregate_mean_variance_objective,reward_scale,raw_reward_mean_component,raw_reward_variance_component,executable_rg_p95,local_rg_p95".split(",")
ACTION_DISTRIBUTION_COLUMNS = "unit_id,method,gamma,policy_seed,action_id,run_count,scenario_count,step_count,discretized_count,projected_count,environment_executable_count,ledger_executed_count,discretized_share,projected_share,environment_executable_share,ledger_executed_share,projection_override_count,mapping_override_count".split(",")
METHOD_GAMMA_ACTION_DISTRIBUTION_COLUMNS = "method,gamma,action_id,policy_count,run_count,scenario_observation_count,step_count,discretized_count,projected_count,environment_executable_count,ledger_executed_count,discretized_share,projected_share,environment_executable_share,ledger_executed_share,projection_override_count,mapping_override_count".split(",")
ACTION_1_CAUSE_COLUMNS = "unit_id,method,gamma,policy_seed,action_stage,cause_type,cause_reason,run_count,scenario_count,step_count,action_1_count,action_1_share,cause_share_within_action_1".split(",")
LIQUIDITY_ROLE_COLUMNS = "unit_id,method,gamma,policy_seed,liquidity_role,run_count,scenario_count,fill_event_count,exchange_fill_event_count,terminal_liquidation_event_count,fill_quantity_abs,fill_notional_abs,transaction_fee_cost,maker_rebate,net_transaction_cost".split(",")
INVENTORY_COLUMNS = "path,artifact_kind,semantic_role,row_count,bytes,sha256".split(",")


CORE_COLUMNS = {
    "test_action_trace.csv": ACTION_COLUMNS,
    "test_trace_episode.csv": TRACE_COLUMNS,
    "test_full_event_ledger.csv": LEDGER_COLUMNS,
    "test_run_level.csv": RUN_COLUMNS,
    "test_final_eval.csv": FINAL_COLUMNS,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Artifact rows may not contain NaN or Inf")
    if isinstance(value, (dict, list, tuple)):
        return canonical_json(value)
    return value


def _mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _population_variance(values: Sequence[float]) -> Optional[float]:
    average = _mean(values)
    if average is None:
        return None
    return sum((value - average) ** 2 for value in values) / len(values)


def _percentile_95(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), 95.0))


def _artifact_semantic_role(path: Path) -> str:
    name = path.name.lower()
    if "action" in name:
        return "action"
    if "ledger" in name or "exchange_event" in name:
        return "exchange_event"
    if "trace" in name or "accounting_step" in name:
        return "path"
    if "tensor" in name:
        return "tensor"
    if "metric" in name or "final_eval" in name or "run_level" in name:
        return "metric"
    if "runtime" in name:
        return "runtime"
    if "policy" in name or "selector" in name:
        return "policy"
    if "manifest" in name or "inventory" in name:
        return "manifest"
    return "supporting_data"


def _artifact_row_count(path: Path) -> Optional[int]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return max(0, sum(1 for _ in csv.reader(handle)) - 1)
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    return None


def _runtime_action_geometry(run: RecordedRun) -> dict[int, tuple[float, float]]:
    raw = run.context.runtime_settings.get("action_to_levels")
    if raw is None:
        return {
            canonical_action_id(action_id, "Runtime action geometry ID"): (
                float(levels[0]),
                float(levels[1]),
            )
            for action_id, levels in ACTION_TO_LEVELS.items()
        }
    if not isinstance(raw, Mapping):
        raise ValueError("Recorded runtime action_to_levels must be a mapping")
    geometry: dict[int, tuple[float, float]] = {}
    for action_id, levels in raw.items():
        if not isinstance(levels, (list, tuple)) or len(levels) != 2:
            raise ValueError("Every runtime action geometry entry must contain two levels")
        pair = (float(levels[0]), float(levels[1]))
        if not all(math.isfinite(value) for value in pair):
            raise ValueError("Runtime action geometry may not contain NaN or Inf")
        canonical_id = canonical_action_id(action_id, "Runtime action geometry ID")
        if canonical_id in geometry:
            raise ValueError("Runtime action geometry contains duplicate action IDs")
        geometry[canonical_id] = pair
    if not geometry:
        raise ValueError("Recorded runtime action geometry may not be empty")
    return geometry


class ArtifactExporter:
    """Writes model-neutral ABIDES truth and optional experiment extensions."""

    def __init__(
        self,
        output_directory: str | Path,
        *,
        phase_name: str = "test_forward",
        output_contract: str | Path | None = None,
    ) -> None:
        requested_output = Path(output_directory).expanduser()
        if not requested_output.is_absolute():
            raise ValueError("output_directory must be explicit and absolute")
        self.output_directory = requested_output.resolve()
        requested_phase = validate_neutral_relative_path(
            str(phase_name), "phase_name", single_component=True
        )
        self.phase_name = requested_phase.as_posix()
        self.phase_directory = self.output_directory / self.phase_name
        self.contract = None
        if output_contract is not None:
            self.contract = json.loads(
                Path(output_contract).read_text(encoding="utf-8")
            )

    def _columns(self, relative_path: str, fallback: Sequence[str]) -> list[str]:
        if self.contract is not None:
            phase = self.contract.get("phases", {}).get(self.phase_name, {})
            for artifact in phase.get("artifacts", []):
                if artifact.get("path") == relative_path and artifact.get("columns"):
                    return list(artifact["columns"])
        return list(fallback)

    @staticmethod
    def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                canonical_json(row)
                writer.writerow({name: _safe_value(row.get(name)) for name in columns})

    @staticmethod
    def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(canonical_json(row) + "\n")

    @staticmethod
    def _write_json(path: Path, value: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                json.loads(canonical_json(value)),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _aggregate_final(runs: Sequence[RecordedRun]) -> list[dict[str, Any]]:
        grouped: dict[str, list[RecordedRun]] = defaultdict(list)
        for run in runs:
            grouped[run.context.unit_id].append(run)
        rows: list[dict[str, Any]] = []
        for unit_id, values in sorted(grouped.items()):
            first = values[0]
            run_rows = [item.run_row for item in values]
            action_rows = [row for item in values for row in item.action_rows]
            pnl = [float(row["terminal_pnl"]) for row in run_rows]
            raw_reward = [float(row["raw_reward_sum"]) for row in run_rows]
            executable_residuals = [
                float(row["policy_visited_executable_residual"])
                for row in action_rows
                if row.get("policy_visited_executable_residual") is not None
            ]
            local_residuals = [
                float(row["policy_visited_local_residual"])
                for row in action_rows
                if row.get("policy_visited_local_residual") is not None
            ]
            pnl_mean = sum(pnl) / len(pnl)
            pnl_variance = sum((value - pnl_mean) ** 2 for value in pnl) / len(pnl)
            rows.append(
                {
                    "unit_id": unit_id,
                    "method": first.context.method,
                    "gamma": first.context.gamma,
                    "policy_seed": first.context.policy_seed,
                    "policy_signature": first.context.policy_signature,
                    "scenario_count": len(values),
                    "scenario_seeds": [item.context.scenario_seed for item in values],
                    "terminal_outcomes": [json.loads(item.run_row["terminal_outcome"]) for item in values],
                    "pnl_mean": pnl_mean,
                    "reward_scale": 1.0,
                    "raw_reward_mean_component": sum(raw_reward) / len(raw_reward),
                    "raw_reward_variance_component": sum(
                        (value - sum(raw_reward) / len(raw_reward)) ** 2
                        for value in raw_reward
                    )
                    / len(raw_reward),
                    # Formal SPERL objective fields are intentionally unavailable
                    # here.  A genuine experiment provider supplies them.
                    "formal_objective_mean_component": None,
                    "formal_objective_variance_component": None,
                    "formal_mean_variance_objective": None,
                    "objective_mean": None,
                    "aggregate_mean_variance_objective": None,
                    "inventory_variance": sum(float(row["inventory_variance"]) for row in run_rows) / len(run_rows),
                    "mean_abs_inventory": sum(float(row["mean_abs_inventory"]) for row in run_rows) / len(run_rows),
                    "terminal_liquidation_cost": sum(float(row["terminal_liquidation_cost"]) for row in run_rows) / len(run_rows),
                    "action_1_share": sum(float(row["action_1_share"]) for row in run_rows) / len(run_rows),
                    "maker_fill_count": sum(int(row["maker_fill_count"]) for row in run_rows),
                    "taker_fill_count": sum(int(row["taker_fill_count"]) for row in run_rows),
                    "formal_run_accounting_hashes": [item.formal_run_accounting_hash for item in values],
                    "executable_rg_p95": _percentile_95(executable_residuals),
                    "local_rg_p95": _percentile_95(local_residuals),
                    "selector_snapshot_count": None,
                    "pnl_variance": pnl_variance,
                }
            )
        return rows

    @staticmethod
    def _aggregate_method_gamma(runs: Sequence[RecordedRun]) -> list[dict[str, Any]]:
        grouped: dict[tuple[str, float], list[RecordedRun]] = defaultdict(list)
        for run in runs:
            grouped[(run.context.method, float(run.context.gamma))].append(run)

        rows: list[dict[str, Any]] = []
        for (method, gamma), values in sorted(grouped.items()):
            run_rows = [run.run_row for run in values]
            action_rows = [row for run in values for row in run.action_rows]
            pnl = [float(row["terminal_pnl"]) for row in run_rows]
            raw_reward = [float(row["raw_reward_sum"]) for row in run_rows]
            reward_scales = {float(row["reward_scale"]) for row in run_rows}
            executable_residuals = [
                float(row["policy_visited_executable_residual"])
                for row in action_rows
                if row.get("policy_visited_executable_residual") is not None
            ]
            local_residuals = [
                float(row["policy_visited_local_residual"])
                for row in action_rows
                if row.get("policy_visited_local_residual") is not None
            ]
            action_total = sum(int(row["action_total"]) for row in run_rows)
            action_1_count = sum(int(row["action_1_count"]) for row in run_rows)
            rows.append(
                {
                    "method": method,
                    "gamma": gamma,
                    "policy_count": len({run.context.unit_id for run in values}),
                    "scenario_observation_count": len(values),
                    "pnl_mean": _mean(pnl),
                    # A generic exchange trace does not identify a formal
                    # time-consistent or time-inconsistent experiment objective.
                    "formal_objective_mean_component": None,
                    "formal_objective_variance_component": None,
                    "formal_mean_variance_objective": None,
                    "objective_mean": None,
                    "inventory_variance": _mean(
                        [float(row["inventory_variance"]) for row in run_rows]
                    ),
                    "mean_abs_inventory": _mean(
                        [float(row["mean_abs_inventory"]) for row in run_rows]
                    ),
                    "terminal_liquidation_cost": _mean(
                        [float(row["terminal_liquidation_cost"]) for row in run_rows]
                    ),
                    "action_1_share": action_1_count / action_total if action_total else 0.0,
                    "aggregate_objective_mean_component": None,
                    "aggregate_objective_variance_component": None,
                    "within_policy_variance_component": None,
                    "between_policy_variance_component": None,
                    "aggregate_mean_variance_objective": None,
                    "reward_scale": next(iter(reward_scales)) if len(reward_scales) == 1 else None,
                    "raw_reward_mean_component": _mean(raw_reward),
                    "raw_reward_variance_component": _population_variance(raw_reward),
                    "executable_rg_p95": _percentile_95(executable_residuals),
                    "local_rg_p95": _percentile_95(local_residuals),
                }
            )
        return rows

    @staticmethod
    def _action_domain(runs: Sequence[RecordedRun]) -> list[int]:
        action_ids: set[int] = set()
        for run in runs:
            action_ids.update(_runtime_action_geometry(run))
            for row in run.action_rows:
                for field in (
                    "discretized_action_id",
                    "projected_action_id",
                    "environment_executable_action_id",
                    "ledger_action_id",
                ):
                    value = row.get(field)
                    if value is not None:
                        action_ids.add(int(value))
        return sorted(action_ids)

    @staticmethod
    def _action_schema_rows(runs: Sequence[RecordedRun]) -> list[dict[str, Any]]:
        grouped: dict[str, dict[str, Any]] = {}
        for run in runs:
            geometry = {
                str(action_id): [float(levels[0]), float(levels[1])]
                for action_id, levels in sorted(_runtime_action_geometry(run).items())
            }
            schema_hash = canonical_hash(geometry)
            group = grouped.setdefault(
                schema_hash,
                {
                    "action_schema_hash": schema_hash,
                    "action_geometry": geometry,
                    "run_ids": [],
                    "unit_ids": set(),
                    "runtime_environment_config_hashes": set(),
                },
            )
            group["run_ids"].append(run.context.run_id)
            group["unit_ids"].add(run.context.unit_id)
            group["runtime_environment_config_hashes"].add(
                canonical_hash(run.context.runtime_settings)
            )
        return [
            {
                **group,
                "run_ids": sorted(group["run_ids"]),
                "unit_ids": sorted(group["unit_ids"]),
                "runtime_environment_config_hashes": sorted(
                    group["runtime_environment_config_hashes"]
                ),
            }
            for _, group in sorted(grouped.items())
        ]

    @staticmethod
    def _action_distribution_rows(
        runs: Sequence[RecordedRun], action_domain: Sequence[int]
    ) -> list[dict[str, Any]]:
        grouped: dict[str, list[RecordedRun]] = defaultdict(list)
        for run in runs:
            grouped[run.context.unit_id].append(run)
        rows: list[dict[str, Any]] = []
        for unit_id, values in sorted(grouped.items()):
            context = values[0].context
            actions = [row for run in values for row in run.action_rows]
            total = len(actions)
            for action_id in action_domain:
                discretized_count = sum(
                    int(row["discretized_action_id"]) == action_id for row in actions
                )
                projected_count = sum(
                    int(row["projected_action_id"]) == action_id for row in actions
                )
                executable_count = sum(
                    int(row["environment_executable_action_id"]) == action_id
                    for row in actions
                )
                ledger_count = sum(
                    int(row["ledger_action_id"]) == action_id for row in actions
                )
                rows.append(
                    {
                        "unit_id": unit_id,
                        "method": context.method,
                        "gamma": context.gamma,
                        "policy_seed": context.policy_seed,
                        "action_id": action_id,
                        "run_count": len(values),
                        "scenario_count": len(
                            {run.context.scenario_seed for run in values}
                        ),
                        "step_count": total,
                        "discretized_count": discretized_count,
                        "projected_count": projected_count,
                        "environment_executable_count": executable_count,
                        "ledger_executed_count": ledger_count,
                        "discretized_share": discretized_count / total if total else 0.0,
                        "projected_share": projected_count / total if total else 0.0,
                        "environment_executable_share": executable_count / total if total else 0.0,
                        "ledger_executed_share": ledger_count / total if total else 0.0,
                        "projection_override_count": sum(
                            bool(row.get("projection_override"))
                            and int(row["projected_action_id"]) == action_id
                            for row in actions
                        ),
                        "mapping_override_count": sum(
                            bool(row.get("mapping_override"))
                            and int(row["environment_executable_action_id"]) == action_id
                            for row in actions
                        ),
                    }
                )
        return rows

    @staticmethod
    def _method_gamma_action_distribution_rows(
        runs: Sequence[RecordedRun], action_domain: Sequence[int]
    ) -> list[dict[str, Any]]:
        grouped: dict[tuple[str, float], list[RecordedRun]] = defaultdict(list)
        for run in runs:
            grouped[(run.context.method, float(run.context.gamma))].append(run)
        rows: list[dict[str, Any]] = []
        for (method, gamma), values in sorted(grouped.items()):
            actions = [row for run in values for row in run.action_rows]
            total = len(actions)
            for action_id in action_domain:
                discretized_count = sum(
                    int(row["discretized_action_id"]) == action_id for row in actions
                )
                projected_count = sum(
                    int(row["projected_action_id"]) == action_id for row in actions
                )
                executable_count = sum(
                    int(row["environment_executable_action_id"]) == action_id
                    for row in actions
                )
                ledger_count = sum(
                    int(row["ledger_action_id"]) == action_id for row in actions
                )
                rows.append(
                    {
                        "method": method,
                        "gamma": gamma,
                        "action_id": action_id,
                        "policy_count": len({run.context.unit_id for run in values}),
                        "run_count": len(values),
                        "scenario_observation_count": len(values),
                        "step_count": total,
                        "discretized_count": discretized_count,
                        "projected_count": projected_count,
                        "environment_executable_count": executable_count,
                        "ledger_executed_count": ledger_count,
                        "discretized_share": discretized_count / total if total else 0.0,
                        "projected_share": projected_count / total if total else 0.0,
                        "environment_executable_share": executable_count / total if total else 0.0,
                        "ledger_executed_share": ledger_count / total if total else 0.0,
                        "projection_override_count": sum(
                            bool(row.get("projection_override"))
                            and int(row["projected_action_id"]) == action_id
                            for row in actions
                        ),
                        "mapping_override_count": sum(
                            bool(row.get("mapping_override"))
                            and int(row["environment_executable_action_id"]) == action_id
                            for row in actions
                        ),
                    }
                )
        return rows

    @staticmethod
    def _action_1_cause_rows(runs: Sequence[RecordedRun]) -> list[dict[str, Any]]:
        grouped: dict[str, list[RecordedRun]] = defaultdict(list)
        for run in runs:
            grouped[run.context.unit_id].append(run)
        rows: list[dict[str, Any]] = []
        for unit_id, values in sorted(grouped.items()):
            context = values[0].context
            actions = [row for run in values for row in run.action_rows]
            action_1_rows = [
                row for row in actions if int(row["ledger_action_id"]) == 1
            ]
            causes: dict[tuple[str, str], int] = defaultdict(int)
            for row in action_1_rows:
                if int(row["projected_action_id"]) != 1:
                    cause_type = "environment_mapping_override"
                    cause_reason = str(row.get("mapping_reason") or "unspecified")
                elif int(row["discretized_action_id"]) != 1:
                    cause_type = "quote_projection_override"
                    cause_reason = str(row.get("projection_reason") or "unspecified")
                else:
                    cause_type = "discrete_policy_selection"
                    cause_reason = "canonical_action_1_selected"
                causes[(cause_type, cause_reason)] += 1
            if not causes:
                causes[("not_observed", "")] = 0
            for (cause_type, cause_reason), count in sorted(causes.items()):
                rows.append(
                    {
                        "unit_id": unit_id,
                        "method": context.method,
                        "gamma": context.gamma,
                        "policy_seed": context.policy_seed,
                        "action_stage": "ledger_executed_action",
                        "cause_type": cause_type,
                        "cause_reason": cause_reason,
                        "run_count": len(values),
                        "scenario_count": len(
                            {run.context.scenario_seed for run in values}
                        ),
                        "step_count": len(actions),
                        "action_1_count": count,
                        "action_1_share": count / len(actions) if actions else 0.0,
                        "cause_share_within_action_1": (
                            count / len(action_1_rows) if action_1_rows else 0.0
                        ),
                    }
                )
        return rows

    @staticmethod
    def _liquidity_role_rows(runs: Sequence[RecordedRun]) -> list[dict[str, Any]]:
        grouped: dict[str, list[RecordedRun]] = defaultdict(list)
        for run in runs:
            grouped[run.context.unit_id].append(run)
        rows: list[dict[str, Any]] = []
        for unit_id, values in sorted(grouped.items()):
            context = values[0].context
            events = [row for run in values for row in run.event_rows]
            for role in ("maker", "taker"):
                fills = [row for row in events if row.get("liquidity_role") == role]
                rows.append(
                    {
                        "unit_id": unit_id,
                        "method": context.method,
                        "gamma": context.gamma,
                        "policy_seed": context.policy_seed,
                        "liquidity_role": role,
                        "run_count": len(values),
                        "scenario_count": len(
                            {run.context.scenario_seed for run in values}
                        ),
                        "fill_event_count": len(fills),
                        "exchange_fill_event_count": sum(
                            row.get("event_type") == "fill" for row in fills
                        ),
                        "terminal_liquidation_event_count": sum(
                            row.get("event_type") == "terminal_liquidation"
                            for row in fills
                        ),
                        "fill_quantity_abs": sum(
                            float(row.get("fill_qty_abs", 0.0) or 0.0)
                            for row in fills
                        ),
                        "fill_notional_abs": sum(
                            float(row.get("fill_qty_abs", 0.0) or 0.0)
                            * float(row.get("fill_price", 0.0) or 0.0)
                            for row in fills
                        ),
                        "transaction_fee_cost": sum(
                            float(row.get("transaction_fee_cost", 0.0) or 0.0)
                            for row in fills
                        ),
                        "maker_rebate": sum(
                            float(row.get("maker_rebate", 0.0) or 0.0)
                            for row in fills
                        ),
                        "net_transaction_cost": sum(
                            float(row.get("net_transaction_cost", 0.0) or 0.0)
                            for row in fills
                        ),
                    }
                )
        return rows

    @staticmethod
    def _validate_action_linkage(runs: Sequence[RecordedRun]) -> None:
        run_ids: set[str] = set()
        execution_ids: set[str] = set()
        unit_contexts: dict[str, str] = {}
        unit_actor_specs: dict[str, tuple[str, str, str, str]] = {}
        unit_step_actor_signatures: dict[tuple[str, int], str] = {}
        event_ids: set[str] = set()
        for run in runs:
            TraceRecorder.validate_finished_run(run)
            context = run.context
            if context.policy_metadata.get("max_iter") is not None:
                exact_integer(
                    context.policy_metadata["max_iter"],
                    "Policy max_iter",
                    minimum=1,
                )
            if context.run_id in run_ids:
                raise ValueError(f"Duplicate run_id in export input: {context.run_id}")
            if context.execution_id in execution_ids:
                raise ValueError(
                    f"Duplicate execution_id in export input: {context.execution_id}"
                )
            run_ids.add(context.run_id)
            execution_ids.add(context.execution_id)
            unit_fingerprint = canonical_hash(
                {
                    "method": context.method,
                    "gamma": context.gamma,
                    "policy_seed": context.policy_seed,
                    "policy_signature": context.policy_signature,
                    "horizon": context.horizon,
                    "symbol": context.symbol,
                    "policy_metadata": context.policy_metadata,
                }
            )
            previous_fingerprint = unit_contexts.setdefault(
                context.unit_id, unit_fingerprint
            )
            if previous_fingerprint != unit_fingerprint:
                raise ValueError(
                    f"unit_id is bound to inconsistent policy context: {context.unit_id}"
                )
            if len(run.action_rows) != len(run.step_rows):
                raise ValueError("Every recorded path step must have one action row")
            geometry = _runtime_action_geometry(run)
            action_by_mapping_fk: dict[str, Mapping[str, Any]] = {}
            action_by_step: dict[int, Mapping[str, Any]] = {}
            for row in run.action_rows:
                for key, expected in (
                    ("run_id", context.run_id),
                    ("execution_id", context.execution_id),
                    ("unit_id", context.unit_id),
                    ("method", context.method),
                    ("gamma", context.gamma),
                    ("policy_seed", context.policy_seed),
                    ("scenario_seed", context.scenario_seed),
                    ("policy_signature", context.policy_signature),
                ):
                    if canonical_json(row.get(key)) != canonical_json(expected):
                        raise ValueError(
                            f"Action row {key} does not match its RecordedRun context"
                        )
                step = exact_integer(row["t"], "Action t", minimum=0)
                if step >= int(context.horizon):
                    raise ValueError("Action step is outside its declared horizon")
                if step in action_by_step:
                    raise ValueError("A run contains duplicate action step indices")
                action_by_step[step] = row
                actor_spec = tuple(
                    str(row.get(key) or "")
                    for key in (
                        "actor_kind",
                        "actor_config_hash",
                        "tensor_schema_id",
                        "tensor_kind",
                    )
                )
                previous_actor_spec = unit_actor_specs.setdefault(
                    context.unit_id, actor_spec
                )
                if previous_actor_spec != actor_spec:
                    raise ValueError(
                        "One policy unit emitted inconsistent actor/tensor specifications"
                    )
                actor_parameter_signature = str(
                    row.get("actor_parameter_signature") or ""
                )
                actor_step_key = (context.unit_id, step)
                previous_actor_signature = unit_step_actor_signatures.setdefault(
                    actor_step_key, actor_parameter_signature
                )
                if previous_actor_signature != actor_parameter_signature:
                    raise ValueError(
                        "One policy unit emitted inconsistent actor parameters for a step"
                    )
                requested = canonical_action_id(
                    row.get("requested_action_id", row["discretized_action_id"]),
                    "requested_action_id",
                )
                discretized = canonical_action_id(
                    row["discretized_action_id"], "discretized_action_id"
                )
                projected = canonical_action_id(
                    row["projected_action_id"], "projected_action_id"
                )
                canonical = canonical_action_id(
                    row["environment_canonical_action_id"],
                    "environment_canonical_action_id",
                )
                executable = canonical_action_id(
                    row["environment_executable_action_id"],
                    "environment_executable_action_id",
                )
                ledger = canonical_action_id(row["ledger_action_id"], "ledger_action_id")
                action_id = canonical_action_id(row["action_id"], "action_id")
                if any(
                    action not in geometry
                    for action in (requested, discretized, projected, executable)
                ):
                    raise ValueError(
                        "Recorded action is outside the run's actual environment action schema"
                    )
                if not bool(row.get("projection_override")) and discretized != projected:
                    raise ValueError(
                        "Projection changed a discrete action without an override record"
                    )
                if not bool(row.get("mapping_override")) and projected != executable:
                    raise ValueError(
                        "Environment mapping changed an action without an override record"
                    )
                if len({canonical, executable, ledger, action_id}) != 1:
                    raise ValueError(
                        "Environment, canonical, ledger, and recorded actions are not aligned"
                    )
                for key in ("action_mapping_fk", "formal_run_accounting_hash"):
                    if not str(row.get(key, "")):
                        raise ValueError(f"Action row is missing required linkage key: {key}")
                if row["formal_run_accounting_hash"] != run.formal_run_accounting_hash:
                    raise ValueError("Action row formal accounting hash does not match its run")
                expected_mapping_fk = canonical_action_mapping_hash(row)
                if str(row["action_mapping_fk"]) != expected_mapping_fk:
                    raise ValueError(
                        "action_mapping_fk is not reproducible from the final canonical action row"
                    )
                if expected_mapping_fk in action_by_mapping_fk:
                    raise ValueError("A run contains a duplicate action_mapping_fk")
                action_by_mapping_fk[expected_mapping_fk] = row
                tensor_link_values = (
                    row.get("raw_tensor_fk"),
                    row.get("tensor_action_fk"),
                    row.get("raw_tensor_mapping_hash"),
                )
                present_tensor_links = [
                    value for value in tensor_link_values if str(value or "")
                ]
                if len(present_tensor_links) not in {0, 3}:
                    raise ValueError(
                        "Tensor linkage fields must be either all present or all unavailable"
                    )
                if present_tensor_links:
                    if str(row["tensor_action_fk"]) != canonical_tensor_action_hash(row):
                        raise ValueError(
                            "tensor_action_fk is not reproducible from the action tensor payload"
                        )
                elif (
                    row.get("actor_input_tensor") is not None
                    or row.get("raw_tensor_output") is not None
                ):
                    raise ValueError("Tensor values exist without canonical tensor linkage")

            tensor_by_step: dict[int, Mapping[str, Any]] = {}
            for tensor_row in run.tensor_rows:
                if tensor_row.get("run_id") != context.run_id:
                    raise ValueError("Tensor row run_id does not match its RecordedRun")
                step = exact_integer(tensor_row["t"], "Tensor t", minimum=0)
                if step >= int(context.horizon):
                    raise ValueError("Tensor step is outside its declared horizon")
                if step in tensor_by_step:
                    raise ValueError("A run contains duplicate tensor step indices")
                action_row = action_by_step.get(step)
                if action_row is None:
                    raise ValueError("Tensor row has no corresponding action step")
                for key in (
                    "unit_id",
                    "scenario_seed",
                    "raw_tensor_fk",
                    "tensor_action_fk",
                    "action_mapping_fk",
                    "raw_tensor_mapping_hash",
                ):
                    if canonical_json(tensor_row.get(key)) != canonical_json(
                        action_row.get(key)
                    ):
                        raise ValueError(
                            f"Tensor row {key} does not match its action row"
                        )
                if (
                    tensor_row.get("actor_input_tensor") is None
                    or tensor_row.get("raw_tensor_output") is None
                ):
                    raise ValueError("A tensor row must contain both tensor arrays")
                tensor_payload = {
                    **tensor_row,
                    "decision_index": step,
                    "policy_signature": action_row["policy_signature"],
                }
                if str(tensor_row["tensor_action_fk"]) != canonical_tensor_action_hash(
                    tensor_payload
                ):
                    raise ValueError("Tensor row canonical FK does not close")
                tensor_by_step[step] = tensor_row

            for step, action_row in action_by_step.items():
                has_tensor_link = bool(str(action_row.get("tensor_action_fk") or ""))
                if has_tensor_link != (step in tensor_by_step):
                    raise ValueError(
                        "Action tensor linkage and sparse tensor rows are inconsistent"
                    )

            for event in run.event_rows:
                event_id = str(event.get("event_id", ""))
                if not event_id or event_id in event_ids:
                    raise ValueError("Ledger event_id must be globally present and unique")
                event_ids.add(event_id)
                for key, expected in (
                    ("run_id", context.run_id),
                    ("execution_id", context.execution_id),
                    ("unit_id", context.unit_id),
                    ("method", context.method),
                    ("gamma", context.gamma),
                    ("policy_seed", context.policy_seed),
                    ("scenario_seed", context.scenario_seed),
                    ("policy_signature", context.policy_signature),
                    ("formal_run_accounting_hash", run.formal_run_accounting_hash),
                ):
                    if canonical_json(event.get(key)) != canonical_json(expected):
                        raise ValueError(
                            f"Ledger event {key} does not match its RecordedRun context"
                        )
                mapping_fk = str(event.get("action_mapping_fk", ""))
                action_row = action_by_mapping_fk.get(mapping_fk)
                if action_row is None:
                    raise ValueError(
                        "Ledger event action_mapping_fk has no action row in the same run"
                    )
                event_t_before = exact_integer(
                    event.get("t_before"), "Ledger event t_before", minimum=0
                )
                event_t_after = exact_integer(
                    event.get("t_after"), "Ledger event t_after", minimum=1
                )
                if (
                    not 0 <= event_t_before < int(context.horizon)
                    or event_t_after != event_t_before + 1
                ):
                    raise ValueError("Ledger event occurrence step is outside its run")
                if (
                    event.get("decision_index") is None
                    or exact_integer(
                        event["decision_index"],
                        "Ledger event decision_index",
                        minimum=0,
                    )
                    != exact_integer(action_row["t"], "Action t", minimum=0)
                ):
                    raise ValueError(
                        "Ledger event decision_index does not match its action mapping"
                    )
                if exact_integer(action_row["t"], "Action t", minimum=0) > event_t_before:
                    raise ValueError("Ledger event points to an action from a future step")
                for event_key, action_key in (
                    ("requested_action_id", "requested_action_id"),
                    ("projected_action_id", "projected_action_id"),
                    ("executable_action_id", "environment_executable_action_id"),
                ):
                    if (
                        event.get(event_key) is None
                        or canonical_action_id(
                            event[event_key], f"Ledger event {event_key}"
                        )
                        != canonical_action_id(
                            action_row[action_key], f"Action {action_key}"
                        )
                    ):
                        raise ValueError(
                            f"Ledger event {event_key} does not match its action mapping"
                        )
                event_tensor_fk = str(event.get("tensor_action_fk") or "")
                action_tensor_fk = str(action_row.get("tensor_action_fk") or "")
                if event_tensor_fk != action_tensor_fk:
                    raise ValueError(
                        "Ledger event tensor_action_fk does not match its action mapping"
                    )

    @staticmethod
    def _validated_selector_records(
        runs: Sequence[RecordedRun],
        experiment_provider: Optional[ExperimentArtifactProvider],
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        if experiment_provider is None:
            return [], {}
        record_reader = getattr(experiment_provider, "selector_records", None)
        if record_reader is None:
            return [], {}
        records = [dict(row) for row in record_reader()]
        if not records:
            return [], {}
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in records:
            canonical_json(row)
            group = str(row.get("selection_group", "")).strip()
            if not group:
                raise ValueError("Selector record is missing selection_group")
            grouped[group].append(row)

        policies = {run.context.unit_id: run for run in runs}
        enriched_rows: list[dict[str, Any]] = []
        selected_by_unit: dict[str, dict[str, Any]] = {}
        for group, candidate_rows in sorted(grouped.items()):
            signatures = [
                str(row.get("candidate_policy_signature", "")).strip()
                for row in candidate_rows
            ]
            if any(not signature for signature in signatures) or len(signatures) != len(
                set(signatures)
            ):
                raise ValueError(
                    "Selector candidate signatures must be present and unique within a group"
                )
            feasible_rows = [
                row for row in candidate_rows if row.get("residual_feasible") is True
            ]
            feasible_ranks = [
                exact_integer(
                    row.get("objective_rank"),
                    "Selector objective_rank",
                    minimum=1,
                )
                for row in feasible_rows
            ]
            if len(feasible_ranks) != len(set(feasible_ranks)):
                raise ValueError("Residual-feasible selector ranks must be unique")
            selected_rows = [row for row in candidate_rows if row.get("selected") is True]
            if len(selected_rows) != 1:
                raise ValueError(
                    "Every selector group must contain exactly one typed selected record"
                )
            selected = selected_rows[0]
            if selected.get("residual_feasible") is not True:
                raise ValueError("Selected policy is not residual feasible")
            if exact_integer(
                selected.get("objective_rank"),
                "Selector objective_rank",
                minimum=1,
            ) != 1:
                raise ValueError("Selected policy is not objective rank one")
            if [
                row
                for row in feasible_rows
                if exact_integer(
                    row.get("objective_rank"),
                    "Selector objective_rank",
                    minimum=1,
                )
                == 1
            ] != [selected]:
                raise ValueError(
                    "The unique feasible rank-one candidate must be selected"
                )
            selected_signature = str(
                selected.get("selected_policy_signature", "")
            )
            if selected_signature != str(
                selected.get("candidate_policy_signature", "")
            ):
                raise ValueError("Selected and candidate policy signatures differ")
            for row in candidate_rows:
                declared_selected = str(
                    row.get("selected_policy_signature", "") or ""
                )
                if declared_selected and declared_selected != selected_signature:
                    raise ValueError(
                        "Selector group contains inconsistent selected policy signatures"
                    )
            for signature_field in ("selection_signature", "selector_signature"):
                values = {
                    str(row.get(signature_field))
                    for row in candidate_rows
                    if row.get(signature_field) not in {None, ""}
                }
                if len(values) > 1:
                    raise ValueError(
                        f"Selector group contains inconsistent {signature_field} values"
                    )

            explicit_unit = str(selected.get("unit_id", "")).strip()
            matching_units = [
                unit_id
                for unit_id, run in policies.items()
                if run.context.policy_signature == selected_signature
                and (not explicit_unit or unit_id == explicit_unit)
            ]
            if len(matching_units) != 1:
                raise ValueError(
                    "Selected policy signature must identify exactly one RecordedRun policy unit"
                )
            unit_id = matching_units[0]
            run = policies[unit_id]
            context = run.context
            for key, expected in (
                ("unit_id", unit_id),
                ("method", context.method),
                ("gamma", context.gamma),
                ("policy_seed", context.policy_seed),
            ):
                if (
                    key in selected
                    and selected[key] is not None
                    and selected[key] != ""
                ):
                    if canonical_json(selected[key]) != canonical_json(expected):
                        raise ValueError(
                            f"Selector record {key} does not match the policy catalog"
                        )
            if unit_id in selected_by_unit:
                raise ValueError("A policy unit is selected by more than one selector group")
            linked_selected = {
                **selected,
                "unit_id": unit_id,
                "method": context.method,
                "gamma": context.gamma,
                "policy_seed": context.policy_seed,
                "selected_policy_signature": context.policy_signature,
            }
            selected_by_unit[unit_id] = linked_selected
            for row in candidate_rows:
                enriched_rows.append(
                    {
                        **row,
                        "selection_group": group,
                        "unit_id": unit_id,
                        "method": context.method,
                        "gamma": context.gamma,
                        "policy_seed": context.policy_seed,
                        "selected_policy_signature": context.policy_signature,
                    }
                )
        return enriched_rows, selected_by_unit

    def _write_phase_inventory(self) -> tuple[list[dict[str, Any]], Path, Path]:
        csv_path = self.phase_directory / "test_data_inventory.csv"
        json_path = self.phase_directory / "test_data_inventory.json"
        master_path = self.phase_directory / "test_master_manifest.json"
        excluded = {csv_path.resolve(), json_path.resolve(), master_path.resolve()}
        rows: list[dict[str, Any]] = []
        for path in sorted(item for item in self.phase_directory.rglob("*") if item.is_file()):
            if path.resolve() in excluded:
                continue
            rows.append(
                {
                    "path": path.relative_to(self.phase_directory).as_posix(),
                    "artifact_kind": path.suffix.lower().lstrip(".") or "file",
                    "semantic_role": _artifact_semantic_role(path),
                    "row_count": _artifact_row_count(path),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
        self._write_csv(csv_path, INVENTORY_COLUMNS, rows)
        self._write_json(
            json_path,
            {
                "schema": "test_data_inventory",
                "phase": self.phase_name,
                "artifact_count": len(rows),
                "artifacts": rows,
            },
        )
        return rows, csv_path, json_path

    def _reject_trade_ranking_artifacts(self) -> None:
        for path in self.phase_directory.rglob("*"):
            if not path.is_file():
                continue
            validate_neutral_relative_path(
                path.relative_to(self.phase_directory), "Generated artifact path"
            )

    def _write_tensors(self, runs: Sequence[RecordedRun]) -> dict[str, Any]:
        directory = self.phase_directory / "tensor"
        directory.mkdir(parents=True, exist_ok=True)
        step_index_rows: list[dict[str, Any]] = []
        run_index_rows: list[dict[str, Any]] = []
        groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
        for run in runs:
            context = run.context
            run_index_rows.append(
                {
                    "run_id": context.run_id,
                    "unit_id": context.unit_id,
                    "method": context.method,
                    "gamma": context.gamma,
                    "policy_seed": context.policy_seed,
                    "scenario_seed": context.scenario_seed,
                    "policy_signature": context.policy_signature,
                    "formal_scenario_setting_hash": canonical_hash(context.scenario_settings),
                    "runtime_environment_config_hash": canonical_hash(context.runtime_settings),
                    "formal_run_accounting_hash": run.formal_run_accounting_hash,
                    "initial_state_hash": run.initial_state_hash,
                    "terminal_state_hash": run.terminal_state_hash,
                    "horizon": context.horizon,
                }
            )
            actions_by_step = {
                int(action_row["t"]): action_row for action_row in run.action_rows
            }
            for row in run.tensor_rows:
                action_row = actions_by_step[int(row["t"])]
                actor_input = row.get("actor_input_tensor")
                raw_output = row.get("raw_tensor_output")
                input_dimension = len(actor_input)
                output_dimension = len(raw_output)
                if input_dimension <= 0 or output_dimension <= 0:
                    raise ValueError("Closed-loop tensor shard dimensions must be positive")
                tensor_kind = str(action_row.get("tensor_kind") or "recorded_tensor")
                groups[(tensor_kind, input_dimension, output_dimension)].append(
                    {**row, "formal_run_accounting_hash": run.formal_run_accounting_hash}
                )

        shards: list[dict[str, Any]] = []
        for shard_index, (group, rows) in enumerate(sorted(groups.items())):
            tensor_kind, input_dimension, output_dimension = group
            shard_name = f"test_closed_loop_tensor_shard_{shard_index:03d}.npz"
            shard_path = directory / shard_name
            actor_input = np.asarray(
                [row["actor_input_tensor"] or () for row in rows], dtype=float
            ).reshape(len(rows), input_dimension)
            raw_output = np.asarray(
                [row["raw_tensor_output"] or () for row in rows], dtype=float
            ).reshape(len(rows), output_dimension)
            np.savez_compressed(
                shard_path,
                actor_input=actor_input,
                raw_output=raw_output,
                action_id=np.asarray([row["action_id"] for row in rows], dtype=np.int64),
                projected_action_id=np.asarray([row["projected_action_id"] for row in rows], dtype=np.int64),
                mapping_override=np.asarray([row["mapping_override"] for row in rows], dtype=np.bool_),
            )
            for shard_row, row in enumerate(rows):
                run = next(item for item in runs if item.context.run_id == row["run_id"])
                context = run.context
                step_index_rows.append(
                    {
                        "run_id": row["run_id"],
                        "unit_id": row["unit_id"],
                        "scenario_seed": row["scenario_seed"],
                        "t": row["t"],
                        "tensor_action_fk": row["tensor_action_fk"],
                        "action_mapping_fk": row["action_mapping_fk"],
                        "action_id": row["action_id"],
                        "projected_action_id": row["projected_action_id"],
                        "mapping_override": row["mapping_override"],
                        "formal_scenario_setting_hash": canonical_hash(context.scenario_settings),
                        "runtime_environment_config_hash": canonical_hash(context.runtime_settings),
                        "formal_run_accounting_hash": run.formal_run_accounting_hash,
                        "shard": shard_name,
                        "shard_row": shard_row,
                        "raw_tensor_fk": row["raw_tensor_fk"],
                        "raw_tensor_mapping_hash": row["raw_tensor_mapping_hash"],
                    }
                )
            shards.append(
                {
                    "shard": shard_name,
                    "tensor_kind": tensor_kind,
                    "actor_input_dimension": input_dimension,
                    "raw_output_dimension": output_dimension,
                    "row_count": len(rows),
                    "sha256": _sha256(shard_path),
                }
            )

        self._write_csv(
            directory / "test_closed_loop_tensor_step_index.csv",
            "run_id,unit_id,scenario_seed,t,tensor_action_fk,action_mapping_fk,action_id,projected_action_id,mapping_override,formal_scenario_setting_hash,runtime_environment_config_hash,formal_run_accounting_hash,shard,shard_row,raw_tensor_fk,raw_tensor_mapping_hash".split(","),
            sorted(step_index_rows, key=lambda row: (row["run_id"], row["t"])),
        )
        self._write_csv(
            directory / "test_closed_loop_tensor_run_index.csv",
            "run_id,unit_id,method,gamma,policy_seed,scenario_seed,policy_signature,formal_scenario_setting_hash,runtime_environment_config_hash,formal_run_accounting_hash,initial_state_hash,terminal_state_hash,horizon".split(","),
            run_index_rows,
        )
        manifest = {
            "schema": "closed_loop_tensor_manifest",
            "run_count": len(runs),
            "step_count": sum(len(run.tensor_rows) for run in runs),
            "horizon": max(run.context.horizon for run in runs),
            "lossless_native_values": True,
            "tensor_ledger_action_copy_count": 0,
            "shards": shards,
        }
        self._write_json(directory / "test_closed_loop_tensor_manifest.json", manifest)
        return manifest

    def export_runs(
        self,
        runs: Sequence[RecordedRun],
        *,
        experiment_provider: Optional[ExperimentArtifactProvider] = None,
        frozen_audit: Optional[FrozenEvaluationAudit] = None,
        require_complete_experiment: bool = False,
        mirror_test_reference: bool = False,
    ) -> Path:
        if not runs:
            raise ValueError("At least one recorded run is required")
        if frozen_audit is not None:
            frozen_audit.validate()
        self._validate_action_linkage(runs)
        selector_rows, selector_by_unit = self._validated_selector_records(
            runs, experiment_provider
        )
        self.phase_directory.mkdir(parents=True, exist_ok=True)
        action_rows = [row for run in runs for row in run.action_rows]
        step_rows = [row for run in runs for row in run.step_rows]
        event_rows = [row for run in runs for row in run.event_rows]
        run_rows = [run.run_row for run in runs]
        final_rows = self._aggregate_final(runs)
        for final_row in final_rows:
            unit_id = str(final_row["unit_id"])
            if unit_id in selector_by_unit:
                final_row["selector_snapshot_count"] = sum(
                    row["unit_id"] == unit_id for row in selector_rows
                )
        method_gamma_rows = self._aggregate_method_gamma(runs)
        action_domain = self._action_domain(runs)
        action_schema_rows = self._action_schema_rows(runs)
        action_distribution_rows = self._action_distribution_rows(
            runs, action_domain
        )
        method_gamma_action_rows = self._method_gamma_action_distribution_rows(
            runs, action_domain
        )
        action_1_cause_rows = self._action_1_cause_rows(runs)
        liquidity_role_rows = self._liquidity_role_rows(runs)

        self._write_csv(
            self.phase_directory / "test_action_trace.csv",
            self._columns("test_action_trace.csv", ACTION_COLUMNS),
            action_rows,
        )
        self._write_csv(
            self.phase_directory / "test_trace_episode.csv",
            self._columns("test_trace_episode.csv", TRACE_COLUMNS),
            step_rows,
        )
        self._write_csv(
            self.phase_directory / "test_full_event_ledger.csv",
            self._columns("test_full_event_ledger.csv", LEDGER_COLUMNS),
            event_rows,
        )
        self._write_csv(
            self.phase_directory / "test_run_level.csv",
            self._columns("test_run_level.csv", RUN_COLUMNS),
            run_rows,
        )
        self._write_csv(
            self.phase_directory / "test_final_eval.csv",
            self._columns("test_final_eval.csv", FINAL_COLUMNS),
            final_rows,
        )
        self._write_csv(
            self.phase_directory / "test_method_gamma_metrics.csv",
            self._columns("test_method_gamma_metrics.csv", METHOD_GAMMA_COLUMNS),
            method_gamma_rows,
        )
        execution_directory = self.phase_directory / "raw" / "execution"
        self._write_csv(
            execution_directory / "test_action_distribution.csv",
            ACTION_DISTRIBUTION_COLUMNS,
            action_distribution_rows,
        )
        self._write_csv(
            execution_directory / "test_method_gamma_action_distribution.csv",
            METHOD_GAMMA_ACTION_DISTRIBUTION_COLUMNS,
            method_gamma_action_rows,
        )
        self._write_csv(
            execution_directory / "test_action_1_cause_summary.csv",
            ACTION_1_CAUSE_COLUMNS,
            action_1_cause_rows,
        )
        self._write_csv(
            execution_directory / "test_liquidity_role_distribution.csv",
            LIQUIDITY_ROLE_COLUMNS,
            liquidity_role_rows,
        )
        self._write_jsonl(
            execution_directory / "test_exchange_events.jsonl",
            event_rows,
        )
        self._write_jsonl(
            self.phase_directory / "test_formal_accounting_steps.jsonl", step_rows
        )
        self._write_jsonl(
            self.phase_directory / "test_formal_accounting_runs.jsonl", run_rows
        )
        self._write_jsonl(
            self.phase_directory / "test_runtime_environment.jsonl",
            [row for run in runs for row in run.runtime_rows],
        )
        scenario_groups: dict[int, list[RecordedRun]] = defaultdict(list)
        for run in runs:
            scenario_groups[int(run.context.scenario_seed)].append(run)
        scenario_rows: list[dict[str, Any]] = []
        scenario_settings_rows: list[dict[str, Any]] = []
        for seed, group in sorted(scenario_groups.items()):
            setting_hashes = {
                canonical_hash(run.context.scenario_settings) for run in group
            }
            initial_state_hashes = {run.initial_state_hash for run in group}
            if len(setting_hashes) != 1:
                raise ValueError(
                    "A scenario seed is bound to more than one scenario setting"
                )
            if len(initial_state_hashes) != 1:
                raise ValueError(
                    "A scenario seed and setting do not reproduce one initial state"
                )
            setting_hash = next(iter(setting_hashes))
            initial_state_hash = next(iter(initial_state_hashes))
            scenario_rows.append(
                {
                    "scenario_seed": seed,
                    "formal_scenario_setting_hash": setting_hash,
                    "initial_state_hash": initial_state_hash,
                    "run_count": len(group),
                }
            )
            scenario_settings_rows.append(
                {
                    "scenario_seed": seed,
                    "formal_scenario_setting_hash": setting_hash,
                    "initial_state_hash": initial_state_hash,
                    "scenario_settings": dict(group[0].context.scenario_settings),
                    "run_ids": [run.context.run_id for run in group],
                }
            )
        self._write_csv(
            self.phase_directory / "test_scenario_hash.csv",
            ["scenario_seed", "formal_scenario_setting_hash", "initial_state_hash", "run_count"],
            scenario_rows,
        )
        self._write_json(
            execution_directory / "test_scenario_setting_manifest.json",
            {
                "schema": "scenario_setting_manifest",
                "scenario_count": len(scenario_settings_rows),
                "scenarios": scenario_settings_rows,
            },
        )
        self._write_csv(
            execution_directory / "test_execution_linkage.csv",
            "run_id,unit_id,scenario_seed,policy_signature,initial_state_hash,terminal_state_hash,formal_run_accounting_hash".split(","),
            [
                {
                    "run_id": run.context.run_id,
                    "unit_id": run.context.unit_id,
                    "scenario_seed": run.context.scenario_seed,
                    "policy_signature": run.context.policy_signature,
                    "initial_state_hash": run.initial_state_hash,
                    "terminal_state_hash": run.terminal_state_hash,
                    "formal_run_accounting_hash": run.formal_run_accounting_hash,
                }
                for run in runs
            ],
        )
        tensor_manifest = self._write_tensors(runs)

        policies: dict[str, RecordedRun] = {}
        for run in runs:
            policies.setdefault(run.context.unit_id, run)
        policy_rows: list[dict[str, Any]] = []
        for unit_id, run in sorted(policies.items()):
            metadata = dict(run.context.policy_metadata)
            selected_record = selector_by_unit.get(unit_id)
            unit_action_rows = [
                row
                for item in runs
                if item.context.unit_id == unit_id
                for row in item.action_rows
            ]
            critic_signatures = {
                str(row.get("critic_model_signature"))
                for row in unit_action_rows
                if row.get("critic_model_signature")
            }
            if len(critic_signatures) > 1:
                raise ValueError("One policy unit emitted multiple critic signatures")
            policy_rows.append(
                {
                    "unit_id": unit_id,
                    "method": run.context.method,
                    "gamma": run.context.gamma,
                    "policy_seed": run.context.policy_seed,
                    "policy_signature": run.context.policy_signature,
                    "horizon": run.context.horizon,
                    "max_iter": metadata.get("max_iter"),
                    "test_scenario_count": sum(
                        item.context.unit_id == unit_id for item in runs
                    ),
                    "test_update_count": 0,
                    "actor_kind": unit_action_rows[0].get("actor_kind"),
                    "actor_config_hash": unit_action_rows[0].get("actor_config_hash"),
                    "actor_parameter_count_per_t": metadata.get(
                        "actor_parameter_count_per_t"
                    ),
                    "actor_parameter_count": metadata.get("actor_parameter_count"),
                    "actor_state_fk_count": metadata.get("actor_state_fk_count"),
                    "actor_state_file": metadata.get("actor_state_file"),
                    "selector_snapshot_count": (
                        sum(row["unit_id"] == unit_id for row in selector_rows)
                        if selected_record is not None
                        else None
                    ),
                    "policy_parameter_payload": metadata.get(
                        "policy_parameter_payload"
                    ),
                    "policy_parameter_hash": metadata.get("policy_parameter_hash"),
                    "policy_parameter_binding_hash": metadata.get(
                        "policy_parameter_binding_hash"
                    ),
                    "inventory_bound": metadata.get("inventory_bound"),
                    "base_half_spread_levels": metadata.get(
                        "base_half_spread_levels"
                    ),
                    "inventory_variance_scale": metadata.get(
                        "inventory_variance_scale"
                    ),
                    "spread_response_scale": metadata.get("spread_response_scale"),
                    "uncertainty_half_spread_scale": metadata.get(
                        "uncertainty_half_spread_scale"
                    ),
                    "kappa": metadata.get("kappa"),
                    "volatility_floor": metadata.get("volatility_floor"),
                    "candidate_record_signature": (
                        selected_record.get("candidate_record_signature")
                        if selected_record is not None
                        else None
                    ),
                    "selected_policy_signature": (
                        selected_record["selected_policy_signature"]
                        if selected_record is not None
                        else None
                    ),
                    "selection_signature": (
                        selected_record.get("selection_signature")
                        if selected_record is not None
                        else None
                    ),
                    "selector_signature": (
                        selected_record.get("selector_signature")
                        if selected_record is not None
                        else None
                    ),
                    "critic_model_signature": (
                        next(iter(critic_signatures)) if critic_signatures else None
                    ),
                    "critic_catalog_file": metadata.get("critic_catalog_file"),
                    "critic_catalog_row_hash": metadata.get(
                        "critic_catalog_row_hash"
                    ),
                    "critic_state_file": metadata.get("critic_state_file"),
                    "target_component_contract_hash": metadata.get(
                        "target_component_contract_hash"
                    ),
                }
            )
        self._write_csv(
            self.phase_directory / "policy_selector" / "test_policy_catalog.csv",
            "unit_id,method,gamma,policy_seed,policy_signature,horizon,max_iter,test_scenario_count,test_update_count,actor_kind,actor_config_hash,actor_parameter_count_per_t,actor_parameter_count,actor_state_fk_count,actor_state_file,selector_snapshot_count,policy_parameter_payload,policy_parameter_hash,policy_parameter_binding_hash,inventory_bound,base_half_spread_levels,inventory_variance_scale,spread_response_scale,uncertainty_half_spread_scale,kappa,volatility_floor,candidate_record_signature,selected_policy_signature,selection_signature,selector_signature,critic_model_signature,critic_catalog_file,critic_catalog_row_hash,critic_state_file,target_component_contract_hash".split(","),
            policy_rows,
        )
        selector_artifact: Optional[str] = None
        if selector_rows:
            selector_artifact = (
                "policy_selector/test_selector_diagnostics.csv"
            )
            preferred_columns = [
                "selection_group",
                "unit_id",
                "method",
                "gamma",
                "policy_seed",
                "candidate_policy_signature",
                "selected_policy_signature",
                "residual_feasible",
                "objective_rank",
                "selected",
                "candidate_record_signature",
                "selection_signature",
                "selector_signature",
            ]
            extra_columns = sorted(
                {
                    key
                    for row in selector_rows
                    for key in row
                    if key not in preferred_columns
                }
            )
            self._write_csv(
                self.phase_directory / selector_artifact,
                preferred_columns + extra_columns,
                selector_rows,
            )

        provider_paths = (
            sorted(str(path) for path in experiment_provider.artifact_paths())
            if experiment_provider is not None
            else []
        )
        existing_core_artifacts = {
            str(path.resolve()).casefold()
            for path in self.phase_directory.rglob("*")
            if path.is_file()
        }
        for relative in provider_paths:
            relative_path = validate_neutral_relative_path(
                relative, "Experiment artifact path"
            )
            destination = (self.output_directory / relative_path).resolve()
            if self.output_directory not in destination.parents:
                raise ValueError(
                    f"Experiment artifact escapes output directory: {relative}"
                )
            if str(destination).casefold() in existing_core_artifacts:
                raise ValueError(
                    f"Experiment provider may not overwrite a core artifact: {relative}"
                )
        horizons = sorted({int(run.context.horizon) for run in runs})
        max_iters = sorted(
            {
                exact_integer(
                    run.context.policy_metadata["max_iter"],
                    "Policy max_iter",
                    minimum=1,
                )
                for run in runs
                if run.context.policy_metadata.get("max_iter") is not None
            }
        )
        manifest = {
            "schema": "execution_manifest",
            "phase": "Test",
            "horizon": horizons[0] if len(horizons) == 1 else None,
            "horizons": horizons,
            "max_iter": max_iters[0] if len(max_iters) == 1 else None,
            "max_iters": max_iters,
            "scenario_seeds": sorted({run.context.scenario_seed for run in runs}),
            "policy_count": len(policies),
            "run_count": len(runs),
            "step_count": len(step_rows),
            "event_count": len(event_rows),
            "test_update_count": 0,
            "accounting": {
                "transaction_fee_eligibility": "taker_fills_only",
                "maker_rebate_eligibility": "maker_fills_only",
                "transaction_fee_rates": sorted(
                    {
                        float(run.context.runtime_settings.get("transaction_fee", 0.0))
                        for run in runs
                    }
                ),
                "maker_rebate_rates": sorted(
                    {
                        float(run.context.runtime_settings.get("maker_rebate", 0.0))
                        for run in runs
                    }
                ),
            },
            "execution_order": [
                "policy_decision",
                "action_projection",
                "environment_action",
                "exchange_events",
                "full_ledger",
                "terminal_outcome",
                "run_metrics",
            ],
            "tensor_manifest": tensor_manifest,
            "experiment_extensions": {
                "provider_present": experiment_provider is not None,
                "declared_artifact_paths": provider_paths,
                "validated_selector_record_count": len(selector_rows),
                "selector_record_artifact": selector_artifact,
            },
        }
        self._write_json(self.phase_directory / "execution_manifest.json", manifest)
        self._write_json(
            self.phase_directory / "test_policy_execution_manifest.json",
            {
                **manifest,
                "policy_catalog": "policy_selector/test_policy_catalog.csv",
                "policy_decision_source": "recorded_policy_adapter",
            },
        )
        stage_state: dict[str, Any] = {
            "run_count": len(runs),
            "step_count": len(step_rows),
            "evaluation_update_operations_issued_by_trace_runner": 0,
            "frozen_state_audit_present": frozen_audit is not None,
        }
        if frozen_audit is not None:
            stage_state.update(
                {
                    "actor_parameter_update_count": frozen_audit.actor_update_count,
                    "critic_parameter_update_count": frozen_audit.critic_update_count,
                    "optimizer_step_count": frozen_audit.optimizer_step_count,
                    "replay_update_count": frozen_audit.replay_update_count,
                    "selector_update_count": frozen_audit.selector_update_count,
                    "policy_state_mode": "frozen",
                    "selector_state_mode": "frozen",
                }
            )
        self._write_json(
            self.phase_directory / "test_stage_manifest.json",
            {
                "schema": "test_stage_manifest",
                "phase": "Test",
                "state": stage_state,
            },
        )
        self._write_json(
            self.phase_directory / "test_replay_manifest.json",
            {
                "schema": "test_replay_manifest",
                "phase": "Test",
                "trace_runner_replay_transition_write_count": 0,
                "trace_runner_replay_update_call_count": 0,
                "experiment_replay_artifact_provided": any(
                    "replay" in Path(path).name.lower() for path in provider_paths
                ),
            },
        )
        self._write_json(
            execution_directory / "test_execution_data_manifest.json",
            {
                "schema": "execution_data_manifest",
                "phase": "Test",
                "canonical_action_ids": action_domain,
                "canonical_action_geometry": (
                    action_schema_rows[0]["action_geometry"]
                    if len(action_schema_rows) == 1
                    else None
                ),
                "canonical_action_schema_hash": (
                    action_schema_rows[0]["action_schema_hash"]
                    if len(action_schema_rows) == 1
                    else None
                ),
                "action_schemas": action_schema_rows,
                "row_counts": {
                    "action_trace": len(action_rows),
                    "path_trace": len(step_rows),
                    "full_event_ledger": len(event_rows),
                    "run_level": len(run_rows),
                    "policy_level": len(final_rows),
                    "method_gamma_metrics": len(method_gamma_rows),
                    "action_distribution": len(action_distribution_rows),
                    "action_1_cause_summary": len(action_1_cause_rows),
                    "liquidity_role_distribution": len(liquidity_role_rows),
                },
                "action_pipeline": [
                    "raw_tensor_output",
                    "discretized_action_id",
                    "projected_action_id",
                    "environment_executable_action_id",
                    "ledger_action_id",
                ],
                "action_alignment": {
                    "projection_equality_required_when_override_is_false": True,
                    "environment_equality_required_when_override_is_false": True,
                    "environment_canonical_ledger_equality_required": True,
                },
                "foreign_keys": {
                    "tensor_action_fk": [
                        "test_action_trace.csv",
                        "tensor/test_closed_loop_tensor_step_index.csv",
                        "test_full_event_ledger.csv",
                    ],
                    "action_mapping_fk": [
                        "test_action_trace.csv",
                        "tensor/test_closed_loop_tensor_step_index.csv",
                        "test_full_event_ledger.csv",
                    ],
                    "formal_run_accounting_hash": [
                        "test_action_trace.csv",
                        "test_full_event_ledger.csv",
                        "test_run_level.csv",
                    ],
                },
                "liquidity_role_source": "fill_and_terminal_liquidation_events",
                "formal_experiment_values_source": (
                    "experiment_provider"
                    if experiment_provider is not None
                    else "not_supplied"
                ),
            },
        )

        if frozen_audit is not None:
            self._write_json(
                self.phase_directory / "test_frozen_state_audit.json",
                frozen_audit.__dict__,
            )
        if experiment_provider is not None:
            existing_artifacts = {
                str(path.resolve()).casefold()
                for path in self.phase_directory.rglob("*")
                if path.is_file()
            }
            collisions = [
                relative
                for relative in provider_paths
                if str((self.output_directory / relative).resolve()).casefold()
                in existing_artifacts
            ]
            if collisions:
                raise ValueError(
                    "Experiment provider may not overwrite core artifacts: "
                    f"{collisions[:10]}"
                )
            experiment_provider.materialize(self.output_directory)
        self._reject_trade_ranking_artifacts()
        inventory_rows, inventory_csv, inventory_json = self._write_phase_inventory()
        core_paths = [
            "test_action_trace.csv",
            "test_trace_episode.csv",
            "test_full_event_ledger.csv",
            "test_run_level.csv",
            "test_final_eval.csv",
            "test_method_gamma_metrics.csv",
            "raw/execution/test_action_distribution.csv",
            "raw/execution/test_action_1_cause_summary.csv",
            "raw/execution/test_liquidity_role_distribution.csv",
            "tensor/test_closed_loop_tensor_manifest.json",
            "policy_selector/test_policy_catalog.csv",
            "execution_manifest.json",
        ]
        self._write_json(
            self.phase_directory / "test_master_manifest.json",
            {
                "schema": "test_master_manifest",
                "phase": self.phase_name,
                "inventory_record_count": len(inventory_rows),
                "inventory_csv": {
                    "path": inventory_csv.name,
                    "sha256": _sha256(inventory_csv),
                },
                "inventory_json": {
                    "path": inventory_json.name,
                    "sha256": _sha256(inventory_json),
                },
                "core_artifacts": [
                    {
                        "path": relative,
                        "sha256": _sha256(self.phase_directory / relative),
                    }
                    for relative in core_paths
                ],
                "experiment_extensions": {
                    "provider_present": experiment_provider is not None,
                    "declared_artifact_paths": provider_paths,
                    "validated_selector_record_count": len(selector_rows),
                    "selector_record_artifact": selector_artifact,
                },
            },
        )
        if mirror_test_reference:
            destination = self.output_directory / "test_refernce"
            if destination.exists():
                raise FileExistsError(destination)
            shutil.copytree(self.phase_directory, destination)
        if require_complete_experiment:
            self.validate_complete_output()
        return self.phase_directory

    def validate_complete_output(self) -> None:
        if self.contract is None:
            raise ValueError(
                "A captured output contract is required for complete experiment validation"
            )
        missing: list[str] = []
        mismatched_headers: list[str] = []
        for phase_name, phase in self.contract.get("phases", {}).items():
            phase_path = validate_neutral_relative_path(
                phase_name, "Contract phase name", single_component=True
            )
            for artifact in phase.get("artifacts", []):
                relative = str(artifact["path"])
                relative_path = validate_neutral_relative_path(
                    relative, "Contract artifact path"
                )
                path = self.output_directory / phase_path / relative_path
                if not path.is_file():
                    missing.append(f"{phase_name}/{relative}")
                    continue
                expected_columns = artifact.get("columns")
                if expected_columns:
                    with path.open("r", encoding="utf-8-sig", newline="") as handle:
                        actual_columns = next(csv.reader(handle), [])
                    if actual_columns != expected_columns:
                        mismatched_headers.append(f"{phase_name}/{relative}")
        if missing or mismatched_headers:
            raise ValueError(
                "Experiment output does not satisfy the captured contract: "
                f"missing={missing[:20]}, header_mismatches={mismatched_headers[:20]}"
            )
