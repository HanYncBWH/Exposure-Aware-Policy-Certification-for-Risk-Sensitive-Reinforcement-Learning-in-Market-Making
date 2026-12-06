from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional

from .trace_records import (
    PolicyAdapter,
    PolicyDecision,
    RunContext,
    canonical_action_id,
    canonical_action_mapping_hash,
    canonical_hash,
    canonical_json,
    canonical_tensor_action_hash,
    exact_integer,
    tensor_values,
)


EXECUTABLE_RESIDUAL_DEFINITION = (
    "policy-visited residual evaluated on the executable environment action"
)
LOCAL_RESIDUAL_DEFINITION = (
    "policy-visited residual evaluated on the policy-local candidate action set"
)


@dataclass
class RecordedRun:
    context: RunContext
    initial_state_hash: str
    terminal_state_hash: str = ""
    formal_run_accounting_hash: str = ""
    action_rows: list[dict[str, Any]] = field(default_factory=list)
    step_rows: list[dict[str, Any]] = field(default_factory=list)
    event_rows: list[dict[str, Any]] = field(default_factory=list)
    tensor_rows: list[dict[str, Any]] = field(default_factory=list)
    runtime_rows: list[dict[str, Any]] = field(default_factory=list)
    run_row: dict[str, Any] = field(default_factory=dict)


class TraceRecorder:
    """Records one run from policy decision through terminal accounting."""

    def __init__(self) -> None:
        self.current: Optional[RecordedRun] = None
        self._initial_snapshot: dict[str, Any] = {}
        self._order_ids: dict[Any, str] = {}
        self._action_counts: dict[int, int] = {}

    def begin_run(
        self,
        context: RunContext,
        *,
        initial_observation: Any,
        initial_snapshot: Mapping[str, Any],
    ) -> RecordedRun:
        if self.current is not None:
            raise RuntimeError("A recorded run is already active")
        run = context.resolved()
        snapshot = {
            "observation": tensor_values(initial_observation),
            **dict(initial_snapshot),
        }
        initial_hash = canonical_hash(snapshot)
        policy_metadata = dict(run.policy_metadata)
        runtime_settings = dict(run.runtime_settings)
        runtime_env_kwargs = dict(runtime_settings.get("env_kwargs", {}))
        self.current = RecordedRun(
            context=run,
            initial_state_hash=initial_hash,
            runtime_rows=[
                {
                    "schema": "test_runtime_environment",
                    "run_id": run.run_id,
                    "unit_id": run.unit_id,
                    "method": run.method,
                    "target": policy_metadata.get(
                        "target", runtime_env_kwargs.get("matched_target_mode")
                    ),
                    "gamma": run.gamma,
                    "policy_seed": run.policy_seed,
                    "scenario_seed": run.scenario_seed,
                    "selector_mode": policy_metadata.get(
                        "selector_mode", runtime_env_kwargs.get("selector_mode")
                    ),
                    "runtime_environment_config_hash": canonical_hash(
                        runtime_settings
                    ),
                    "runtime_environment_config_payload": runtime_settings,
                }
            ],
        )
        self._initial_snapshot = snapshot
        self._order_ids = {}
        self._action_counts = {}
        return self.current

    def _canonical_order_id(self, native_order_id: Any) -> Optional[str]:
        if native_order_id is None:
            return None
        if native_order_id not in self._order_ids:
            self._order_ids[native_order_id] = (
                f"{self.current.context.run_id}:order:{len(self._order_ids):06d}"
            )
        return self._order_ids[native_order_id]

    @staticmethod
    def _validate_order_lifecycle(events: list[Mapping[str, Any]]) -> None:
        remaining: dict[str, float] = {}
        for event in events:
            event_type = str(event.get("event_type", ""))
            order_id = event.get("order_id")
            if event_type == "terminal_liquidation" or order_id is None:
                continue
            order_key = str(order_id)
            before = float(event.get("remaining_qty_before", 0.0) or 0.0)
            after = float(event.get("remaining_qty_after", 0.0) or 0.0)
            if min(before, after) < 0.0:
                raise ValueError("Order lifecycle contains a negative remaining quantity")
            if event_type == "submit":
                if order_key in remaining:
                    raise ValueError("Order lifecycle contains duplicate submit events")
                requested = float(event.get("order_qty", 0.0) or 0.0)
                if not math.isclose(before, 0.0, rel_tol=0.0, abs_tol=1.0e-9):
                    raise ValueError("Submitted order must begin with zero active quantity")
                if not math.isclose(after, requested, rel_tol=0.0, abs_tol=1.0e-9):
                    raise ValueError("Submitted order quantity does not match requested quantity")
                remaining[order_key] = after
                continue
            if order_key not in remaining:
                raise ValueError("Order lifecycle event has no preceding submit event")
            if not math.isclose(
                before, remaining[order_key], rel_tol=0.0, abs_tol=1.0e-9
            ):
                raise ValueError("Order lifecycle remaining quantity is discontinuous")
            if event_type == "accepted":
                if not math.isclose(before, after, rel_tol=0.0, abs_tol=1.0e-9):
                    raise ValueError("Order acceptance cannot change remaining quantity")
            elif event_type == "fill":
                fill_quantity = float(event.get("fill_qty_abs", 0.0) or 0.0)
                if not math.isclose(
                    before - fill_quantity,
                    after,
                    rel_tol=0.0,
                    abs_tol=1.0e-9,
                ):
                    raise ValueError("Fill quantity does not close the order lifecycle")
            elif event_type == "unfilled":
                unfilled = float(event.get("residual_unfilled_qty", 0.0) or 0.0)
                if not math.isclose(
                    before - unfilled,
                    after,
                    rel_tol=0.0,
                    abs_tol=1.0e-9,
                ):
                    raise ValueError("Unfilled quantity does not close the order lifecycle")
            elif event_type in {"cancel", "partial_cancel"}:
                cancelled = float(event.get("cancelled_qty", 0.0) or 0.0)
                if not math.isclose(
                    before - cancelled,
                    after,
                    rel_tol=0.0,
                    abs_tol=1.0e-9,
                ):
                    raise ValueError("Cancellation does not close the order lifecycle")
            elif event_type == "terminal_expire":
                expired = float(event.get("expired_qty", 0.0) or 0.0)
                if not math.isclose(
                    before - expired,
                    after,
                    rel_tol=0.0,
                    abs_tol=1.0e-9,
                ) or not math.isclose(after, 0.0, rel_tol=0.0, abs_tol=1.0e-9):
                    raise ValueError("Terminal expiry does not close the order lifecycle")
            else:
                raise ValueError(f"Unknown order lifecycle event type: {event_type}")
            remaining[order_key] = after
        open_orders = {
            order_id: quantity
            for order_id, quantity in remaining.items()
            if not math.isclose(quantity, 0.0, rel_tol=0.0, abs_tol=1.0e-9)
        }
        if open_orders:
            raise ValueError(
                "Terminal lifecycle left resting order quantities open: "
                f"{open_orders}"
            )

    @staticmethod
    def _validate_cross_file_linkage(run: RecordedRun) -> None:
        actions_by_mapping: dict[str, Mapping[str, Any]] = {}
        actions_by_step: dict[int, Mapping[str, Any]] = {}
        for action in run.action_rows:
            mapping_fk = str(action.get("action_mapping_fk", ""))
            if not mapping_fk or mapping_fk != canonical_action_mapping_hash(action):
                raise ValueError(
                    "Action mapping FK is not reproducible from its canonical action row"
                )
            if mapping_fk in actions_by_mapping:
                raise ValueError("Run contains a duplicate action_mapping_fk")
            step = exact_integer(action["t"], "Action t", minimum=0)
            if step >= int(run.context.horizon):
                raise ValueError("Action step is outside its declared horizon")
            if step in actions_by_step:
                raise ValueError("Run contains duplicate action step indices")
            actions_by_mapping[mapping_fk] = action
            actions_by_step[step] = action

            tensor_fk = str(action.get("tensor_action_fk") or "")
            has_tensor_values = (
                action.get("actor_input_tensor") is not None
                and action.get("raw_tensor_output") is not None
            )
            if tensor_fk:
                if not has_tensor_values:
                    raise ValueError("Tensor FK exists without tensor values")
                if tensor_fk != canonical_tensor_action_hash(action):
                    raise ValueError(
                        "Tensor FK is not reproducible from its policy tensor row"
                    )
            elif has_tensor_values:
                raise ValueError("Policy tensor values exist without tensor_action_fk")

        tensors_by_step: dict[int, Mapping[str, Any]] = {}
        for tensor in run.tensor_rows:
            step = exact_integer(tensor["t"], "Tensor t", minimum=0)
            if step >= int(run.context.horizon):
                raise ValueError("Tensor step is outside its declared horizon")
            action = actions_by_step.get(step)
            if action is None:
                raise ValueError("Tensor row has no action row in the same run")
            if step in tensors_by_step:
                raise ValueError("Run contains duplicate tensor step indices")
            if str(tensor.get("run_id", "")) != run.context.run_id:
                raise ValueError("Tensor row run_id does not match its run")
            for key in (
                "action_mapping_fk",
                "tensor_action_fk",
                "raw_tensor_fk",
                "raw_tensor_mapping_hash",
            ):
                if canonical_json(tensor.get(key)) != canonical_json(action.get(key)):
                    raise ValueError(f"Tensor row {key} does not match its action row")
            tensor_payload = {
                **tensor,
                "policy_signature": action["policy_signature"],
                "decision_index": step,
            }
            if str(tensor["tensor_action_fk"]) != canonical_tensor_action_hash(
                tensor_payload
            ):
                raise ValueError("Tensor row canonical FK does not close")
            tensors_by_step[step] = tensor

        for step, action in actions_by_step.items():
            has_tensor_fk = bool(str(action.get("tensor_action_fk") or ""))
            if has_tensor_fk != (step in tensors_by_step):
                raise ValueError("Action and tensor rows have inconsistent tensor linkage")

        for event in run.event_rows:
            mapping_fk = str(event.get("action_mapping_fk", ""))
            action = actions_by_mapping.get(mapping_fk)
            if action is None:
                raise ValueError(
                    "Ledger event action_mapping_fk has no action in the same run"
                )
            if str(event.get("run_id", "")) != run.context.run_id:
                raise ValueError("Ledger event run_id does not match its run")
            event_t_before = exact_integer(
                event.get("t_before"), "Ledger event t_before", minimum=0
            )
            event_t_after = exact_integer(
                event.get("t_after"), "Ledger event t_after", minimum=1
            )
            if (
                not 0 <= event_t_before < int(run.context.horizon)
                or event_t_after != event_t_before + 1
            ):
                raise ValueError("Ledger event occurrence step is outside its run")
            decision_index = event.get("decision_index")
            if decision_index is None or exact_integer(
                decision_index, "Ledger event decision_index", minimum=0
            ) != exact_integer(action["t"], "Action t", minimum=0):
                raise ValueError(
                    "Ledger event decision_index does not match its action mapping"
                )
            if exact_integer(action["t"], "Action t", minimum=0) > event_t_before:
                raise ValueError("Ledger event points to an action from a future step")
            for event_key, action_key in (
                ("requested_action_id", "requested_action_id"),
                ("projected_action_id", "projected_action_id"),
                ("executable_action_id", "environment_executable_action_id"),
            ):
                event_value = event.get(event_key)
                if event_value is None or canonical_action_id(
                    event_value, f"Ledger event {event_key}"
                ) != canonical_action_id(action[action_key], f"Action {action_key}"):
                    raise ValueError(
                        f"Ledger event {event_key} does not match its action mapping"
                    )
            event_tensor_fk = str(event.get("tensor_action_fk") or "")
            action_tensor_fk = str(action.get("tensor_action_fk") or "")
            if event_tensor_fk != action_tensor_fk:
                raise ValueError(
                    "Ledger event tensor_action_fk does not match its action mapping"
                )

    @staticmethod
    def _event_costs(event: Mapping[str, Any], info: Mapping[str, Any]) -> tuple[float, float, float]:
        role = event.get("liquidity_role")
        quantity = abs(float(event.get("fill_quantity", 0.0) or 0.0))
        price = float(event.get("fill_price", 0.0) or 0.0)
        notional = quantity * price
        fee = (
            notional * float(info.get("transaction_fee_rate", 0.0))
            if role == "taker"
            else 0.0
        )
        rebate = (
            notional * float(info.get("maker_rebate_rate", 0.0))
            if role == "maker"
            else 0.0
        )
        return fee, rebate, fee - rebate

    def record_step(
        self,
        *,
        decision: PolicyDecision,
        observation_before: Any,
        observation_after: Any,
        reward: float,
        done: bool,
        info: Mapping[str, Any],
    ) -> None:
        if self.current is None:
            raise RuntimeError("No recorded run is active")
        run = self.current
        context = run.context
        t = len(run.step_rows)
        if t >= int(context.horizon):
            raise RuntimeError("Recorded steps exceed the declared horizon")
        if not math.isfinite(float(reward)):
            raise ValueError("Reward must be finite")

        mapping = dict(info.get("action_mapping", {}))
        executable_action = canonical_action_id(
            mapping.get("executable_action_id", decision.action_id),
            "executable_action_id",
        )
        projected_action = canonical_action_id(
            mapping.get(
                "projected_action_id",
                decision.action_id if decision.projected_action_id is None else decision.projected_action_id,
            ),
            "projected_action_id",
        )
        discretized_action = canonical_action_id(
            mapping.get(
                "discretized_action_id",
                projected_action if decision.discretized_action_id is None else decision.discretized_action_id,
            ),
            "discretized_action_id",
        )
        requested_action = canonical_action_id(
            mapping.get(
                "requested_action_id",
                discretized_action
                if decision.requested_action_id is None
                else decision.requested_action_id,
            ),
            "requested_action_id",
        )
        projection_override = bool(
            mapping.get("projection_override", decision.projection_override)
        )
        projection_reason = str(
            mapping.get("projection_reason", decision.projection_reason)
        )
        mapping_override = bool(mapping.get("mapping_override", decision.mapping_override))
        mapping_reason = str(mapping.get("mapping_reason", decision.mapping_reason))
        if not mapping_override and projected_action != executable_action:
            raise ValueError("Non-overridden projected and executable actions must match")
        environment_canonical_action = canonical_action_id(
            mapping.get("environment_canonical_action_id", executable_action),
            "environment_canonical_action_id",
        )
        if environment_canonical_action != executable_action:
            raise ValueError("Environment canonical and executable actions must match")
        policy_signature = decision.policy_signature or context.policy_signature
        final_mapping = {
            "run_id": context.run_id,
            "decision_index": t,
            "requested_action_id": requested_action,
            "discretized_action_id": discretized_action,
            "projected_action_id": projected_action,
            "executable_action_id": executable_action,
            "environment_canonical_action_id": environment_canonical_action,
            "projection_override": projection_override,
            "projection_reason": projection_reason,
            "mapping_override": mapping_override,
            "mapping_reason": mapping_reason,
            "policy_signature": policy_signature,
        }
        action_mapping_fk = canonical_action_mapping_hash(final_mapping)
        supplied_mapping_fk = str(mapping.get("action_mapping_fk", ""))
        if supplied_mapping_fk and supplied_mapping_fk != action_mapping_fk:
            raise ValueError(
                "Environment action_mapping_fk does not match the final canonical mapping"
            )
        has_actor_input = decision.actor_input_tensor is not None
        has_raw_output = decision.raw_tensor_output is not None
        if has_actor_input != has_raw_output:
            raise ValueError(
                "A closed-loop tensor record requires both actor input and raw output"
            )
        has_tensor_payload = has_actor_input and has_raw_output
        if has_tensor_payload:
            actor_values = tensor_values(decision.actor_input_tensor)
            raw_values = tensor_values(decision.raw_tensor_output)
            if not actor_values or not raw_values:
                raise ValueError("Closed-loop tensor dimensions must be positive")
            expected_tensor_action_fk = canonical_tensor_action_hash(
                {
                    "run_id": context.run_id,
                    "decision_index": t,
                    "actor_input_tensor": actor_values,
                    "raw_tensor_output": raw_values,
                    "policy_signature": policy_signature,
                }
            )
            supplied_tensor_action_fk = mapping.get("tensor_action_fk")
            if (
                supplied_tensor_action_fk not in {None, ""}
                and str(supplied_tensor_action_fk) != expected_tensor_action_fk
            ):
                raise ValueError(
                    "Environment tensor_action_fk does not match canonical tensor provenance"
                )
            tensor_action_fk = expected_tensor_action_fk
            raw_tensor_fk = canonical_hash(
                {
                    "actor_input": actor_values,
                    "raw_output": raw_values,
                    "tensor_schema_id": decision.tensor_schema_id,
                }
            )
            raw_mapping_hash = canonical_hash(
                {
                    "raw_tensor_fk": raw_tensor_fk,
                    "tensor_action_fk": tensor_action_fk,
                    "action_mapping_fk": action_mapping_fk,
                }
            )
        else:
            if mapping.get("tensor_action_fk") not in {None, ""}:
                raise ValueError(
                    "Environment supplied tensor_action_fk without genuine actor tensors"
                )
            tensor_action_fk = None
            raw_tensor_fk = None
            raw_mapping_hash = None
        action_row = {
            "run_id": context.run_id,
            "execution_id": context.execution_id,
            "unit_id": context.unit_id,
            "method": context.method,
            "gamma": context.gamma,
            "policy_seed": context.policy_seed,
            "scenario_seed": context.scenario_seed,
            "t": t,
            "actor_input_tensor": (
                None if decision.actor_input_tensor is None else canonical_json(decision.actor_input_tensor)
            ),
            "policy_actor_output": (
                None if decision.policy_actor_output is None else canonical_json(decision.policy_actor_output)
            ),
            "raw_tensor_output": (
                None if decision.raw_tensor_output is None else canonical_json(decision.raw_tensor_output)
            ),
            "raw_actor_action": decision.raw_actor_action,
            "requested_action_id": requested_action,
            "discretized_action_id": discretized_action,
            "projected_action_id": projected_action,
            "projection_override": projection_override,
            "projection_reason": projection_reason,
            "mapping_override": mapping_override,
            "mapping_reason": mapping_reason,
            "policy_visited_executable_residual": decision.policy_visited_executable_residual,
            "policy_visited_local_residual": decision.policy_visited_local_residual,
            "policy_visited_executable_residual_definition": EXECUTABLE_RESIDUAL_DEFINITION,
            "policy_visited_local_residual_definition": LOCAL_RESIDUAL_DEFINITION,
            "critic_model_signature": decision.critic_model_signature,
            "environment_canonical_action_id": environment_canonical_action,
            "environment_executable_action_id": executable_action,
            "ledger_action_id": executable_action,
            "action_id": executable_action,
            "actor_kind": decision.actor_kind,
            "actor_parameter_signature": decision.actor_parameter_signature,
            "actor_config_hash": decision.actor_config_hash,
            "tensor_schema_id": decision.tensor_schema_id,
            "tensor_kind": decision.tensor_kind,
            "raw_tensor_fk": raw_tensor_fk,
            "tensor_action_fk": tensor_action_fk,
            "action_mapping_fk": action_mapping_fk,
            "policy_signature": policy_signature,
            "formal_run_accounting_hash": "",
            "raw_tensor_mapping_hash": raw_mapping_hash,
        }
        run.action_rows.append(action_row)
        if has_tensor_payload:
            run.tensor_rows.append(
                {
                    "run_id": context.run_id,
                    "unit_id": context.unit_id,
                    "scenario_seed": context.scenario_seed,
                    "t": t,
                    "actor_input_tensor": actor_values,
                    "raw_tensor_output": raw_values,
                    "action_id": executable_action,
                    "projected_action_id": projected_action,
                    "mapping_override": mapping_override,
                    "raw_tensor_fk": raw_tensor_fk,
                    "tensor_action_fk": tensor_action_fk,
                    "action_mapping_fk": action_mapping_fk,
                    "raw_tensor_mapping_hash": raw_mapping_hash,
                }
            )
        self._action_counts[executable_action] = self._action_counts.get(executable_action, 0) + 1

        inventory_before = float(info.get("inventory_before", 0.0))
        inventory_after_exchange = float(
            info.get("exchange_inventory", info.get("inventory_after_exchange", 0.0))
        )
        inventory_after = float(info.get("inventory", inventory_after_exchange))
        mid_after = float(info.get("midprice", 0.0))
        mid_before = float(self._initial_snapshot.get("midprice", mid_after)) if t == 0 else float(run.step_rows[-1]["mid_after"])
        exchange_cash_after = float(info.get("exchange_cash", info.get("cash", 0.0)))
        exchange_cash_before = exchange_cash_after - float(info.get("last_step_exchange_cashflow", 0.0))
        running_inventory = inventory_before
        running_cash = exchange_cash_before
        events = [dict(item) for item in info.get("exchange_events", ())]
        terminal_event_cash_delta = 0.0
        event_fee_total = 0.0
        event_rebate_total = 0.0
        event_net_cost_total = 0.0
        event_shortfall_total = 0.0
        terminal_actual_shortfall = 0.0
        terminal_residual_proxy = 0.0
        terminal_residual_unfilled = 0.0
        exchange_inventory_from_events = inventory_before
        exchange_cash_from_events = exchange_cash_before
        prior_event_post_state: Optional[str] = None
        for native in events:
            event_type = str(native.get("event_type", ""))
            event_source = str(native.get("event_source", "") or "unspecified")
            role = native.get("liquidity_role")
            if event_type not in {"fill", "terminal_liquidation"} and role is not None:
                raise ValueError("Only fill events may carry maker/taker execution roles")
            if role not in {None, "maker", "taker"}:
                raise ValueError("Fill event contains an invalid liquidity role")
            if event_type in {"fill", "terminal_liquidation"} and role not in {
                "maker",
                "taker",
            }:
                raise ValueError("Every fill event must identify maker or taker role")
            signed_fill = float(native.get("signed_fill_quantity", 0.0) or 0.0)
            fill_quantity = abs(float(native.get("fill_quantity", 0.0) or 0.0))
            fill_price_value = native.get("fill_price")
            fill_price = None if fill_price_value is None else float(fill_price_value)
            if event_type in {"fill", "terminal_liquidation"} and (
                fill_quantity <= 0.0 or fill_price is None or fill_price <= 0.0
            ):
                raise ValueError("Fill events require positive quantity and price")
            if event_type in {"fill", "terminal_liquidation"} and not math.isclose(
                abs(signed_fill), fill_quantity, rel_tol=0.0, abs_tol=1.0e-9
            ):
                raise ValueError("Signed and absolute fill quantities do not match")
            side = str(native.get("side", "")).upper()
            if event_type in {"fill", "terminal_liquidation"} and side not in {
                "BUY",
                "SELL",
            }:
                raise ValueError("Fill event must identify BUY or SELL side")
            if event_type in {"fill", "terminal_liquidation"} and (
                (side == "BUY" and signed_fill <= 0.0)
                or (side == "SELL" and signed_fill >= 0.0)
            ):
                raise ValueError("Fill side and signed quantity do not match")
            if event_type not in {"fill", "terminal_liquidation"} and (
                fill_quantity != 0.0 or signed_fill != 0.0
            ):
                raise ValueError("Non-fill lifecycle events cannot change inventory")
            cash_delta = (
                float(native.get("cash_delta"))
                if native.get("cash_delta") is not None
                else (-signed_fill * fill_price if fill_price is not None else 0.0)
            )
            if event_type == "terminal_liquidation":
                terminal_event_cash_delta += cash_delta
            else:
                exchange_inventory_from_events += signed_fill
                exchange_cash_from_events += cash_delta
            fee, rebate, net_cost = self._event_costs(native, info)
            mid_reference_value = native.get("mid_reference")
            native_mid_reference_available = mid_reference_value is not None
            event_mid_reference = (
                mid_before
                if mid_reference_value is None
                else float(mid_reference_value)
            )
            shortfall_value = native.get("execution_shortfall_cost")
            if shortfall_value is None:
                shortfall = 0.0
                if role == "taker" and fill_price is not None:
                    if signed_fill > 0.0:
                        shortfall = max(0.0, fill_price - event_mid_reference) * fill_quantity
                    elif signed_fill < 0.0:
                        shortfall = max(0.0, event_mid_reference - fill_price) * fill_quantity
            else:
                shortfall = float(shortfall_value)
            event_fee_total += fee
            event_rebate_total += rebate
            event_net_cost_total += net_cost
            event_shortfall_total += shortfall
            residual_proxy = (
                shortfall
                if event_type == "terminal_liquidation"
                and event_source == "terminal_accounting"
                else 0.0
            )
            actual_terminal_shortfall = (
                shortfall
                if event_type == "terminal_liquidation"
                and event_source == "exchange"
                else 0.0
            )
            terminal_residual_proxy += residual_proxy
            terminal_actual_shortfall += actual_terminal_shortfall
            if event_type == "terminal_liquidation":
                terminal_residual_unfilled += float(
                    native.get("unfilled_quantity", 0.0) or 0.0
                )
            pre_state = canonical_hash(
                {"inventory": running_inventory, "cash": running_cash, "mid": mid_before}
            )
            if prior_event_post_state is not None and pre_state != prior_event_post_state:
                raise ValueError("Event accounting state hash chain is discontinuous")
            running_inventory += signed_fill
            running_cash += cash_delta
            post_state = canonical_hash(
                {"inventory": running_inventory, "cash": running_cash, "mid": mid_before}
            )
            prior_event_post_state = post_state
            event_sequence = len(run.event_rows)
            native_order_id = native.get("order_id")
            pre_orderbook_hash = native.get("pre_orderbook_hash")
            post_orderbook_hash = native.get("post_orderbook_hash")
            if event_source == "exchange" and event_type in {
                "accepted",
                "fill",
                "unfilled",
                "cancel",
                "partial_cancel",
                "modified",
                "replaced",
            }:
                for label, value in (
                    ("pre", pre_orderbook_hash),
                    ("post", post_orderbook_hash),
                ):
                    if (
                        not isinstance(value, str)
                        or len(value) != 64
                        or any(character not in "0123456789abcdef" for character in value)
                    ):
                        raise ValueError(
                            f"Native exchange event has no valid {label}-orderbook hash"
                        )
            event_run_id = str(native.get("run_id", "") or "")
            if event_run_id and event_run_id != context.run_id:
                raise ValueError("Native event run_id does not match the recorded run")
            event_policy_signature = str(
                native.get("policy_signature", "") or ""
            )
            if event_policy_signature and event_policy_signature != policy_signature:
                raise ValueError(
                    "Native event policy signature does not match the recorded policy"
                )
            native_tensor_fk = native.get("tensor_action_fk")
            event_tensor_fk = (
                str(native_tensor_fk)
                if native_tensor_fk not in {None, ""}
                else tensor_action_fk
            )
            event_row = {
                "run_id": context.run_id,
                "unit_id": context.unit_id,
                "method": context.method,
                "gamma": context.gamma,
                "policy_seed": context.policy_seed,
                "scenario_seed": context.scenario_seed,
                "episode_index": context.episode_index,
                "horizon": context.horizon,
                "policy_signature": policy_signature,
                "formal_scenario_setting_hash": canonical_hash(context.scenario_settings),
                "runtime_environment_config_hash": canonical_hash(context.runtime_settings),
                "initial_state_hash": run.initial_state_hash,
                "terminal_state_hash": "",
                "policy_visited_executable_residual_definition": EXECUTABLE_RESIDUAL_DEFINITION,
                "policy_visited_local_residual_definition": LOCAL_RESIDUAL_DEFINITION,
                "event_id": f"{context.run_id}:event:{event_sequence:06d}",
                "event_sequence": event_sequence,
                "native_event_sequence": native.get("event_sequence"),
                "exchange_event_sequence": native.get("exchange_event_sequence"),
                "exchange_time": native.get("exchange_time"),
                "event_type": event_type,
                "event_source": event_source,
                "t_before": t,
                "t_after": t + 1,
                "side": native.get("side"),
                "liquidity_role": role,
                "order_id": self._canonical_order_id(native_order_id),
                "native_order_id": native_order_id,
                "order_type": native.get("order_type"),
                "symbol": native.get("symbol"),
                "native_agent_id": native.get("agent_id"),
                "time_placed": native.get("time_placed"),
                "limit_price": native.get("limit_price"),
                "is_hidden": native.get("is_hidden"),
                "order_liquidity_intent": native.get("order_liquidity_intent"),
                "order_qty": native.get("requested_quantity"),
                "remaining_qty_before": native.get("remaining_quantity_before"),
                "remaining_qty_after": native.get("remaining_quantity_after"),
                "signed_fill_qty": signed_fill,
                "fill_qty_abs": fill_quantity,
                "fill_price": fill_price,
                "cash_delta": cash_delta,
                "transaction_fee_cost": fee,
                "maker_rebate": rebate,
                "net_transaction_cost": net_cost,
                "execution_shortfall_cost": shortfall,
                "residual_closeout_proxy_cost": residual_proxy,
                "residual_unfilled_qty": float(native.get("unfilled_quantity", 0.0) or 0.0),
                "cancelled_qty": float(native.get("cancelled_quantity", 0.0) or 0.0),
                "expired_qty": float(native.get("expired_quantity", 0.0) or 0.0),
                "mid_reference": event_mid_reference,
                "native_mid_reference_available": native_mid_reference_available,
                "mid_reference_basis": (
                    "native_event_mid"
                    if native_mid_reference_available
                    else "decision_start_mid_fallback"
                ),
                "pre_orderbook_hash": pre_orderbook_hash,
                "post_orderbook_hash": post_orderbook_hash,
                "pre_state_accounting_hash": pre_state,
                "post_state_accounting_hash": post_state,
                "counterparty_order_id": native.get("counterparty_order_id"),
                "counterparty_agent_id": native.get("counterparty_agent_id"),
                "decision_index": native.get("decision_index"),
                "requested_action_id": native.get("requested_action_id"),
                "projected_action_id": native.get("projected_action_id"),
                "executable_action_id": native.get("executable_action_id"),
                "event_run_id": event_run_id or None,
                "event_policy_signature": event_policy_signature or None,
                "action_mapping_fk": str(native.get("action_mapping_fk", action_mapping_fk)),
                "tensor_action_fk": event_tensor_fk,
                "formal_run_accounting_hash": "",
                "execution_id": context.execution_id,
                "native_event_sha256": canonical_hash(native),
            }
            run.event_rows.append(event_row)

        if not math.isclose(
            exchange_inventory_from_events,
            inventory_after_exchange,
            rel_tol=0.0,
            abs_tol=1.0e-9,
        ):
            raise ValueError(
                "Exchange inventory is not closed by native fill events: "
                f"events={exchange_inventory_from_events}, state={inventory_after_exchange}"
            )
        if not math.isclose(
            exchange_cash_from_events,
            exchange_cash_after,
            rel_tol=0.0,
            abs_tol=1.0e-6,
        ):
            raise ValueError(
                "Exchange cash is not closed by native fill events: "
                f"events={exchange_cash_from_events}, state={exchange_cash_after}"
            )
        if not math.isclose(running_inventory, inventory_after, rel_tol=0.0, abs_tol=1.0e-9):
            raise ValueError(
                "Step inventory is not closed by fill and terminal events: "
                f"events={running_inventory}, state={inventory_after}"
            )
        expected_event_cash = exchange_cash_after + terminal_event_cash_delta
        if not math.isclose(
            running_cash, expected_event_cash, rel_tol=0.0, abs_tol=1.0e-6
        ):
            raise ValueError(
                "Step cash is not closed by exchange and terminal events: "
                f"events={running_cash}, state={expected_event_cash}"
            )
        for name, event_value, info_value in (
            ("transaction fee", event_fee_total, info.get("last_step_gross_fee", 0.0)),
            ("maker rebate", event_rebate_total, info.get("last_step_maker_rebate", 0.0)),
            (
                "net transaction cost",
                event_net_cost_total,
                info.get("last_step_net_transaction_cost", 0.0),
            ),
            (
                "execution shortfall",
                event_shortfall_total,
                info.get("last_step_execution_shortfall_cost", 0.0),
            ),
        ):
            if not math.isclose(
                event_value, float(info_value), rel_tol=0.0, abs_tol=1.0e-6
            ):
                raise ValueError(
                    f"Step {name} is not closed by lifecycle events: "
                    f"events={event_value}, state={info_value}"
                )
        state_hash = canonical_hash(
            {
                "exchange_observation": tensor_values(observation_after),
                "accounted_inventory": inventory_after,
                "exchange_inventory": info.get(
                    "exchange_inventory", info.get("inventory_after_exchange")
                ),
                "exchange_cash": exchange_cash_after,
                "fair_cash": info.get("fair_cash"),
                "midprice": mid_after,
                "terminal_accounting": info.get("terminal_liquidation"),
            }
        )
        terminal_cash_value = info.get("fair_cash") if done else None
        terminal_mark_value = (
            info.get("fair_mark_to_market_value") if done else None
        )
        if done and terminal_mark_value is None and terminal_cash_value is not None:
            terminal_mark_value = (
                float(terminal_cash_value) + inventory_after * mid_after
            )
        exchange_fill_events = [
            event for event in events if event.get("event_type") == "fill"
        ]
        maker_fill_events = [
            event
            for event in exchange_fill_events
            if event.get("liquidity_role") == "maker"
        ]
        taker_fill_events = [
            event
            for event in exchange_fill_events
            if event.get("liquidity_role") == "taker"
        ]
        maker_fill_quantity = sum(
            abs(float(event.get("fill_quantity", 0.0) or 0.0))
            for event in maker_fill_events
        )
        taker_fill_quantity = sum(
            abs(float(event.get("fill_quantity", 0.0) or 0.0))
            for event in taker_fill_events
        )
        maker_fill_notional = sum(
            abs(float(event.get("fill_quantity", 0.0) or 0.0))
            * float(event.get("fill_price", 0.0) or 0.0)
            for event in maker_fill_events
        )
        taker_fill_notional = sum(
            abs(float(event.get("fill_quantity", 0.0) or 0.0))
            * float(event.get("fill_price", 0.0) or 0.0)
            for event in taker_fill_events
        )
        exchange_roles = {
            str(event.get("liquidity_role")) for event in exchange_fill_events
        }
        exchange_liquidity_role = (
            None
            if not exchange_roles
            else next(iter(exchange_roles))
            if len(exchange_roles) == 1
            else "mixed"
        )
        step_row = {
            "run_id": context.run_id,
            "env_kind": "abides_fkmm",
            "method": context.method,
            "gamma": context.gamma,
            "seed": context.policy_seed,
            "symbol": context.symbol,
            "episode_index": context.episode_index,
            "logical_weight": 1.0,
            "abides_scenario_seed": context.scenario_seed,
            "t": t,
            "t_before": t,
            "t_after": t + 1,
            "action": executable_action,
            "terminal_only": bool(done),
            "step_reward": float(reward),
            "raw_step_reward": float(info.get("last_step_raw_reward", reward)),
            "effective_step_reward": float(reward),
            "raw_minus_effective_step_reward": float(info.get("last_step_raw_reward", reward)) - float(reward),
            "reward_accounting_mode": "fair_mark_to_market",
            "terminal_pnl": info.get("terminal_pnl"),
            "cashflow_delta": float(info.get("last_step_exchange_cashflow", 0.0)),
            "mark_to_market_delta": float(info.get("last_step_raw_reward", 0.0)),
            "exchange_cash_before": exchange_cash_before,
            "exchange_cash_after": exchange_cash_after,
            "raw_mark_to_market_before": exchange_cash_before
            + inventory_before * mid_before,
            "raw_mark_to_market_after_exchange": exchange_cash_after
            + inventory_after_exchange * mid_after,
            "fee_delta": float(info.get("last_step_gross_fee", 0.0)),
            "maker_rebate_delta": float(info.get("last_step_maker_rebate", 0.0)),
            "net_transaction_cost_delta": float(info.get("last_step_net_transaction_cost", 0.0)),
            "liquidity_role": exchange_liquidity_role,
            "maker_fill_event_count": len(maker_fill_events),
            "taker_fill_event_count": len(taker_fill_events),
            "maker_fill_qty_abs": maker_fill_quantity,
            "taker_fill_qty_abs": taker_fill_quantity,
            "maker_fill_notional_abs": maker_fill_notional,
            "taker_fill_notional_abs": taker_fill_notional,
            "slippage_reward_delta": float(info.get("slippage_reward", 0.0)),
            "terminal_liquidation_delta": float(info.get("terminal_liquidation_cost", 0.0)),
            "terminal_liquidation_execution_delta": terminal_actual_shortfall,
            "terminal_liquidation_residual_delta": terminal_residual_proxy,
            "terminal_liquidation_reward_charge_delta": float(
                info.get("terminal_liquidation_cost", 0.0)
            ),
            "terminal_liquidation_cost_after": float(info.get("terminal_liquidation_cost", 0.0)),
            "inventory_before": inventory_before,
            "inventory_after": inventory_after,
            "exchange_inventory_after": inventory_after_exchange,
            "inventory_delta": inventory_after - inventory_before,
            "executed_quantity_delta": float(info.get("last_step_fill_qty_abs", 0.0)),
            "executed_quantity_after": float(info.get("executed_quantity", 0.0)),
            "remaining_quantity_after": float(info.get("remaining_quantity", 0.0)),
            "fill_event_count": sum(event.get("event_type") in {"fill", "terminal_liquidation"} for event in events),
            "raw_fill_event_count": sum(event.get("event_type") == "fill" for event in events),
            "state_delta_fill_fallback_used": False,
            "has_execution_fill": any(event.get("event_type") == "fill" for event in events),
            "has_inventory_exposure": bool(abs(inventory_after_exchange) > 0.0),
            "signed_fill_qty": sum(float(event.get("signed_fill_quantity", 0.0) or 0.0) for event in events),
            "fill_qty_abs": sum(abs(float(event.get("fill_quantity", 0.0) or 0.0)) for event in events),
            "mid_before": mid_before,
            "mid_after": mid_after,
            "quote_bid": info.get("quoted_bid"),
            "quote_ask": info.get("quoted_ask"),
            "quote_spread": (
                None
                if info.get("quoted_bid") is None or info.get("quoted_ask") is None
                else float(info["quoted_ask"]) - float(info["quoted_bid"])
            ),
            "bid_depth_top": info.get("bid_depth_top"),
            "ask_depth_top": info.get("ask_depth_top"),
            "bid_depth_3": info.get("bid_depth_3"),
            "ask_depth_3": info.get("ask_depth_3"),
            "mean_depth_top": info.get("mean_depth_top"),
            "mean_depth_3": info.get("mean_depth_3"),
            "depth_imbalance_top": info.get("depth_imbalance_top"),
            "depth_imbalance_3": info.get("depth_imbalance_3"),
            "queue_depth_proxy": info.get("queue_depth_proxy"),
            "ask_queue_progress": info.get("ask_queue_progress"),
            "bid_queue_progress": info.get("bid_queue_progress"),
            "effective_order_size": info.get("effective_order_size"),
            "fair_transaction_fee_cost_delta": float(info.get("last_step_gross_fee", 0.0)),
            "fair_maker_rebate_delta": float(info.get("last_step_maker_rebate", 0.0)),
            "fair_net_transaction_cost_delta": float(info.get("last_step_net_transaction_cost", 0.0)),
            "fair_terminal_liquidation_cost_delta": float(info.get("terminal_liquidation_cost", 0.0)),
            "fair_total_cost_delta": float(info.get("last_step_net_transaction_cost", 0.0)) + float(info.get("last_step_execution_shortfall_cost", 0.0)),
            "fair_mark_to_market_delta": float(reward),
            "fair_cashflow_terminal_mark_delta": float(reward),
            "state_accounting_hash": state_hash,
            "done": bool(done),
            "terminal_cash": terminal_cash_value,
            "terminal_mark_to_market_value": terminal_mark_value,
            "cumulative_transaction_fee": info.get("transaction_fee_paid"),
            "cumulative_maker_rebate": info.get("maker_rebate_received"),
            "cumulative_net_transaction_cost": info.get("net_transaction_cost_paid"),
        }
        run.step_rows.append(step_row)
    def finish_run(self) -> RecordedRun:
        if self.current is None:
            raise RuntimeError("No recorded run is active")
        run = self.current
        if not run.step_rows:
            raise RuntimeError("Cannot finish a run without steps")
        if len(run.step_rows) != int(run.context.horizon):
            raise RuntimeError(
                "Recorded path length does not match the declared policy horizon"
            )
        terminal_step = run.step_rows[-1]
        if not bool(terminal_step.get("done")):
            raise RuntimeError("The final recorded step has no terminal outcome")
        self._validate_order_lifecycle(run.event_rows)
        self._validate_cross_file_linkage(run)
        run.terminal_state_hash = str(terminal_step["state_accounting_hash"])
        accounting_payload = {
            "run_id": run.context.run_id,
            "actions": [
                {key: value for key, value in row.items() if key != "formal_run_accounting_hash"}
                for row in run.action_rows
            ],
            "steps": run.step_rows,
            "events": [
                {
                    key: value
                    for key, value in row.items()
                    if key not in {"formal_run_accounting_hash", "terminal_state_hash"}
                }
                for row in run.event_rows
            ],
        }
        formal_hash = canonical_hash(accounting_payload)
        run.formal_run_accounting_hash = formal_hash
        for row in run.action_rows:
            row["formal_run_accounting_hash"] = formal_hash
        for row in run.event_rows:
            row["formal_run_accounting_hash"] = formal_hash
            row["terminal_state_hash"] = run.terminal_state_hash

        rewards = [float(row["step_reward"]) for row in run.step_rows]
        raw_rewards = [float(row["raw_step_reward"]) for row in run.step_rows]
        accounted_inventories = [
            float(row["inventory_after"]) for row in run.step_rows
        ]
        inventories = [
            float(row.get("exchange_inventory_after", row["inventory_after"]))
            for row in run.step_rows
        ]
        terminal_pnl = run.step_rows[-1].get("terminal_pnl")
        if terminal_pnl is None:
            terminal_pnl = sum(rewards)
        terminal_pnl = float(terminal_pnl)
        reward_sum = sum(rewards)
        if not math.isclose(reward_sum, terminal_pnl, rel_tol=0.0, abs_tol=1.0e-6):
            raise ValueError(
                "Terminal PnL is not equal to the sum of fair step rewards: "
                f"pnl={terminal_pnl}, rewards={reward_sum}"
            )
        terminal_cash = float(terminal_step["terminal_cash"])
        terminal_mid = float(terminal_step["mid_after"])
        terminal_inventory = accounted_inventories[-1]
        terminal_exchange_inventory = inventories[-1]
        terminal_mark_to_market = float(
            terminal_step["terminal_mark_to_market_value"]
        )
        if not math.isclose(
            terminal_cash + terminal_inventory * terminal_mid,
            terminal_mark_to_market,
            rel_tol=0.0,
            abs_tol=1.0e-6,
        ):
            raise ValueError("Terminal cash, inventory, midprice, and MTM do not close")
        terminal_events = [
            row
            for row in run.event_rows
            if row.get("event_type") == "terminal_liquidation"
        ]
        if len(terminal_events) > 1:
            raise ValueError("A run contains more than one terminal liquidation event")
        terminal_liquidation_cost = float(
            terminal_step.get("terminal_liquidation_cost_after", 0.0)
        )
        terminal_actual_shortfall = sum(
            float(row.get("execution_shortfall_cost", 0.0) or 0.0)
            for row in terminal_events
            if row.get("event_source") == "exchange"
        )
        terminal_residual_proxy = sum(
            float(row.get("residual_closeout_proxy_cost", 0.0) or 0.0)
            for row in terminal_events
            if row.get("event_source") == "terminal_accounting"
        )
        terminal_fees = sum(
            float(row.get("transaction_fee_cost", 0.0) or 0.0)
            for row in terminal_events
        )
        terminal_rebates = sum(
            float(row.get("maker_rebate", 0.0) or 0.0)
            for row in terminal_events
        )
        terminal_residual_unfilled = sum(
            float(row.get("residual_unfilled_qty", 0.0) or 0.0)
            for row in terminal_events
        )
        terminal_component_total = (
            terminal_actual_shortfall
            + terminal_residual_proxy
            + terminal_fees
            - terminal_rebates
        )
        if not math.isclose(
            terminal_component_total,
            terminal_liquidation_cost,
            rel_tol=0.0,
            abs_tol=1.0e-6,
        ):
            raise ValueError(
                "Terminal liquidation components do not equal liquidation cost: "
                f"components={terminal_component_total}, cost={terminal_liquidation_cost}"
            )
        terminal_reward_charge = sum(
            float(row.get("terminal_liquidation_reward_charge_delta", 0.0) or 0.0)
            for row in run.step_rows
        )
        if not math.isclose(
            terminal_reward_charge,
            terminal_liquidation_cost,
            rel_tol=0.0,
            abs_tol=1.0e-6,
        ):
            raise ValueError(
                "Terminal liquidation reward charge does not equal liquidation cost"
            )
        mean_inventory = sum(inventories) / len(inventories)
        inventory_variance = sum((value - mean_inventory) ** 2 for value in inventories) / len(inventories)
        context = run.context
        run.run_row = {
            "run_id": context.run_id,
            "unit_id": context.unit_id,
            "method": context.method,
            "gamma": context.gamma,
            "policy_seed": context.policy_seed,
            "scenario_seed": context.scenario_seed,
            "episode_index": context.episode_index,
            "horizon": context.horizon,
            "policy_signature": context.policy_signature,
            "formal_scenario_setting_hash": canonical_hash(context.scenario_settings),
            "runtime_environment_config_hash": canonical_hash(context.runtime_settings),
            "initial_state_hash": run.initial_state_hash,
            "terminal_state_hash": run.terminal_state_hash,
            "policy_visited_executable_residual_definition": EXECUTABLE_RESIDUAL_DEFINITION,
            "policy_visited_local_residual_definition": LOCAL_RESIDUAL_DEFINITION,
            "raw_reward_sum": sum(raw_rewards),
            "reward_sum": reward_sum,
            "reward_scale": 1.0,
            "terminal_outcome": canonical_json(
                {
                    "terminal_pnl": terminal_pnl,
                    "terminal_inventory": terminal_inventory,
                    "terminal_exchange_inventory": terminal_exchange_inventory,
                    "terminal_cash": terminal_cash,
                    "terminal_mid": terminal_mid,
                    "terminal_mark_to_market_value": terminal_mark_to_market,
                    "terminal_state_hash": run.terminal_state_hash,
                }
            ),
            "terminal_pnl": terminal_pnl,
            "inventory_variance": inventory_variance,
            "mean_abs_inventory": sum(abs(value) for value in inventories) / len(inventories),
            "terminal_liquidation_cost": terminal_liquidation_cost,
            "terminal_liquidation_actual_execution_shortfall": terminal_actual_shortfall,
            "terminal_liquidation_residual_proxy": terminal_residual_proxy,
            "terminal_liquidation_reward_charge": terminal_reward_charge,
            "terminal_residual_unfilled_qty": terminal_residual_unfilled,
            "terminal_inventory": terminal_inventory,
            "terminal_cash": terminal_cash,
            "terminal_mid": terminal_mid,
            "terminal_mark_to_market_value": terminal_mark_to_market,
            "fee_sum": sum(float(row.get("fee_delta", 0.0)) for row in run.step_rows),
            "maker_rebate_sum": sum(float(row.get("maker_rebate_delta", 0.0)) for row in run.step_rows),
            "net_transaction_cost_sum": sum(float(row.get("net_transaction_cost_delta", 0.0)) for row in run.step_rows),
            "fair_total_cost_sum": sum(float(row.get("fair_total_cost_delta", 0.0)) for row in run.step_rows),
            "action_1_count": self._action_counts.get(1, 0),
            "action_total": sum(self._action_counts.values()),
            "action_1_share": self._action_counts.get(1, 0) / max(1, sum(self._action_counts.values())),
            "maker_fill_count": sum(
                row.get("event_type") == "fill"
                and row.get("liquidity_role") == "maker"
                for row in run.event_rows
            ),
            "taker_fill_count": sum(
                row.get("event_type") == "fill"
                and row.get("liquidity_role") == "taker"
                for row in run.event_rows
            ),
            "formal_run_accounting_hash": formal_hash,
            "execution_id": context.execution_id,
        }
        self.current = None
        return run

    @classmethod
    def validate_finished_run(cls, run: RecordedRun) -> None:
        """Recompute a completed run before it crosses the export boundary."""

        context = run.context
        horizon = int(context.horizon)
        if len(run.step_rows) != horizon or len(run.action_rows) != horizon:
            raise ValueError("Completed run path length does not match its horizon")
        for index, step in enumerate(run.step_rows):
            for key, expected in (
                ("run_id", context.run_id),
                ("method", context.method),
                ("gamma", context.gamma),
                ("seed", context.policy_seed),
                ("abides_scenario_seed", context.scenario_seed),
                ("episode_index", context.episode_index),
            ):
                if canonical_json(step.get(key)) != canonical_json(expected):
                    raise ValueError(f"Step row {key} does not match its run context")
            step_index = exact_integer(step.get("t"), "Step t", minimum=0)
            step_before = exact_integer(
                step.get("t_before"), "Step t_before", minimum=0
            )
            step_after = exact_integer(
                step.get("t_after"), "Step t_after", minimum=1
            )
            if (step_index, step_before, step_after) != (index, index, index + 1):
                raise ValueError("Step indices are not a complete ordered path")
            if bool(step.get("done")) != (index == horizon - 1):
                raise ValueError("Only the final path step may be terminal")
            step_action = canonical_action_id(step.get("action"), "Step action")
            action_value = canonical_action_id(
                run.action_rows[index].get("ledger_action_id"),
                "Action ledger_action_id",
            )
            if step_action != action_value:
                raise ValueError("Step action does not match its action trace row")

        if len(run.runtime_rows) != 1:
            raise ValueError("Every run must have one runtime environment row")
        runtime_hash = canonical_hash(context.runtime_settings)
        runtime = run.runtime_rows[0]
        expected_runtime = {
            "schema": "test_runtime_environment",
            "run_id": context.run_id,
            "unit_id": context.unit_id,
            "method": context.method,
            "target": dict(context.policy_metadata).get(
                "target",
                dict(context.runtime_settings).get("env_kwargs", {}).get(
                    "matched_target_mode"
                ),
            ),
            "gamma": context.gamma,
            "policy_seed": context.policy_seed,
            "scenario_seed": context.scenario_seed,
            "selector_mode": dict(context.policy_metadata).get(
                "selector_mode",
                dict(context.runtime_settings).get("env_kwargs", {}).get(
                    "selector_mode"
                ),
            ),
            "runtime_environment_config_hash": runtime_hash,
            "runtime_environment_config_payload": dict(context.runtime_settings),
        }
        if canonical_json(runtime) != canonical_json(expected_runtime):
            raise ValueError("Runtime environment row does not match its run context")

        candidate = deepcopy(run)
        validator = cls()
        validator.current = candidate
        validator._action_counts = {}
        for action in candidate.action_rows:
            action_id = canonical_action_id(
                action.get("ledger_action_id"), "Action ledger_action_id"
            )
            validator._action_counts[action_id] = (
                validator._action_counts.get(action_id, 0) + 1
            )
        expected = validator.finish_run()
        if run.terminal_state_hash != expected.terminal_state_hash:
            raise ValueError("Terminal state hash is not reproducible from the final step")
        if run.formal_run_accounting_hash != expected.formal_run_accounting_hash:
            raise ValueError("Formal accounting hash is not reproducible from run payload")
        if canonical_json(run.action_rows) != canonical_json(expected.action_rows):
            raise ValueError("Action rows do not carry the recomputed accounting hash")
        if canonical_json(run.event_rows) != canonical_json(expected.event_rows):
            raise ValueError("Ledger rows do not carry the recomputed terminal linkage")
        if canonical_json(run.runtime_rows) != canonical_json(expected.runtime_rows):
            raise ValueError("Runtime rows do not carry the recomputed runtime linkage")
        if canonical_json(run.run_row) != canonical_json(expected.run_row):
            raise ValueError("Run-level metrics are not reproducible from path and ledger")


class TraceRunner:
    """Runs any policy adapter through the same ABIDES trace path."""

    def __init__(self, environment: Any, recorder: Optional[TraceRecorder] = None) -> None:
        self.environment = environment
        self.recorder = recorder or TraceRecorder()

    @staticmethod
    def _merge_verified_settings(
        declared: Mapping[str, Any],
        actual: Mapping[str, Any],
        *,
        label: str,
    ) -> dict[str, Any]:
        merged = dict(declared)
        for key, value in actual.items():
            if key in merged and canonical_json(merged[key]) != canonical_json(value):
                raise ValueError(
                    f"Declared {label} setting does not match the environment: {key}"
                )
            merged[key] = value
        return merged

    def run(self, adapter: PolicyAdapter, context: RunContext) -> RecordedRun:
        transaction_fee = float(self.environment.transaction_fee)
        maker_rebate = float(self.environment.maker_rebate)
        if transaction_fee <= 0.0 or maker_rebate <= 0.0:
            raise ValueError("Recorded evaluations require non-zero fee and rebate rates")
        actual_scenario_settings = (
            self.environment.trace_scenario_settings()
            if hasattr(self.environment, "trace_scenario_settings")
            else {}
        )
        actual_runtime_settings = (
            self.environment.trace_runtime_settings()
            if hasattr(self.environment, "trace_runtime_settings")
            else {}
        )
        actual_runtime_settings = {
            **dict(actual_runtime_settings),
            "transaction_fee": transaction_fee,
            "maker_rebate": maker_rebate,
        }
        run = replace(
            context,
            scenario_settings=self._merge_verified_settings(
                context.scenario_settings,
                actual_scenario_settings,
                label="scenario",
            ),
            runtime_settings=self._merge_verified_settings(
                context.runtime_settings,
                actual_runtime_settings,
                label="runtime",
            ),
        ).resolved()
        self.environment.audit_run_metadata.update(
            {
                "run_id": run.run_id,
                "method": run.method,
                "gamma": run.gamma,
                "seed": run.policy_seed,
                "scenario_seed": run.scenario_seed,
            }
        )
        observation = self.environment.reset(seed=run.scenario_seed)
        actual_simulator_seed = exact_integer(
            getattr(self.environment, "actual_simulator_seed", None),
            "Environment actual_simulator_seed",
            minimum=0,
            maximum=2**32 - 1,
        )
        if actual_simulator_seed != run.scenario_seed:
            raise ValueError(
                "Environment actual_simulator_seed does not match scenario_seed"
            )
        self.recorder.begin_run(
            run,
            initial_observation=observation,
            initial_snapshot={
                "inventory": self.environment.previous_inventory,
                "exchange_cash": self.environment.previous_exchange_cash,
                "midprice": self.environment.previous_mid,
                "actual_simulator_seed": actual_simulator_seed,
            },
        )
        for step in range(run.horizon):
            decision = adapter.decide(observation, step=step, run=run)
            if (
                decision.policy_signature
                and decision.policy_signature != run.policy_signature
            ):
                raise ValueError(
                    "Policy decision signature does not match the selected run policy"
                )
            context_payload = decision.to_environment_context()
            context_payload.update({"run_id": run.run_id, "policy_signature": run.policy_signature})
            self.environment.set_policy_decision_context(context_payload)
            next_observation, reward, done, info = self.environment.step(decision.action_id)
            if step == run.horizon - 1 and not done:
                terminal_reward, terminal_info = self.environment.finalize_episode()
                reward = float(reward) + float(terminal_reward)
                info = terminal_info
                done = True
            self.recorder.record_step(
                decision=decision,
                observation_before=observation,
                observation_after=next_observation,
                reward=reward,
                done=done,
                info=info,
            )
            observation = next_observation
            if done:
                break
        return self.recorder.finish_run()
