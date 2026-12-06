"""Frozen discrete-action semantics for ABIDES-FKMM market making.

The learned-policy contract keeps nine network outputs, but action 1
(``LIQUIDATE``) is state dependent: it is valid only when inventory is
non-zero.  Policies must mask it at flat inventory.  The environment retains a
defensive, fully recorded bilateral fallback to action 0 so an out-of-contract
caller cannot turn action 1 into a silent withdrawal.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

import numpy as np


ACTION_COUNT = 9
LIQUIDATE_ACTION_ID = 1
FLAT_LIQUIDATE_FALLBACK_ACTION_ID = 0
INVENTORY_ZERO_TOLERANCE = 1.0e-8

ACTION_NAMES: dict[int, str] = {
    0: "BILATERAL_NEUTRAL",
    1: "LIQUIDATE",
    2: "BILATERAL_QUOTE_2",
    3: "BILATERAL_QUOTE_3",
    4: "BILATERAL_QUOTE_4",
    5: "BILATERAL_QUOTE_5",
    6: "BILATERAL_QUOTE_6",
    7: "BILATERAL_QUOTE_7",
    8: "BILATERAL_QUOTE_8",
}


def normalized_inventory(observation: Any) -> float:
    values = np.asarray(observation, dtype=float).reshape(-1)
    if values.size == 0 or not np.isfinite(values[0]):
        raise ValueError("observation does not expose a finite normalized inventory")
    return float(values[0])


def is_flat_observation(
    observation: Any,
    *,
    tolerance: float = INVENTORY_ZERO_TOLERANCE,
) -> bool:
    return abs(normalized_inventory(observation)) <= float(tolerance)


def valid_action_mask(
    observation: Any,
    *,
    action_count: int = ACTION_COUNT,
    tolerance: float = INVENTORY_ZERO_TOLERANCE,
) -> np.ndarray:
    count = int(action_count)
    if count != ACTION_COUNT:
        raise ValueError(f"frozen action contract requires action_count={ACTION_COUNT}")
    mask = np.ones(count, dtype=bool)
    if is_flat_observation(observation, tolerance=tolerance):
        mask[LIQUIDATE_ACTION_ID] = False
    return mask


def valid_actions(
    observation: Any,
    *,
    action_count: int = ACTION_COUNT,
) -> tuple[int, ...]:
    mask = valid_action_mask(observation, action_count=action_count)
    return tuple(int(index) for index in np.flatnonzero(mask))


def is_action_valid(
    observation: Any,
    action_id: int,
    *,
    action_count: int = ACTION_COUNT,
) -> bool:
    action = int(action_id)
    if not 0 <= action < int(action_count):
        return False
    return bool(valid_action_mask(observation, action_count=action_count)[action])


def masked_argmax(values: Sequence[float], observation: Any) -> int:
    array = np.asarray(values, dtype=float).reshape(-1)
    mask = valid_action_mask(observation, action_count=array.size)
    if not np.any(mask):
        raise RuntimeError("action contract produced an empty valid action set")
    masked = np.where(mask, array, -np.inf)
    return int(np.argmax(masked))


def action_semantic(observation: Any, action_id: int) -> str:
    action = int(action_id)
    if action == LIQUIDATE_ACTION_ID:
        return (
            "liquidation"
            if is_action_valid(observation, action)
            else "invalid_liquidate_flat_fallback"
        )
    return "active_bilateral_quote"


def contract_payload() -> dict[str, Any]:
    return {
        "schema": "abides_fkmm_action_contract_v2",
        "action_count": ACTION_COUNT,
        "action_names": {str(key): value for key, value in ACTION_NAMES.items()},
        "liquidate_action_id": LIQUIDATE_ACTION_ID,
        "liquidate_valid_if": "abs(normalized_inventory)>1e-8",
        "flat_liquidate_policy_rule": "masked_invalid",
        "flat_liquidate_environment_failsafe": {
            "executed_action_id": FLAT_LIQUIDATE_FALLBACK_ACTION_ID,
            "semantic": "active_bilateral_quote",
            "mapping_override_required": True,
            "mapping_reason": "liquidate_invalid_at_flat_inventory",
        },
        "withdraw_action_present": False,
        "inventory_zero_tolerance": INVENTORY_ZERO_TOLERANCE,
    }


def contract_sha256() -> str:
    payload = json.dumps(
        contract_payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
