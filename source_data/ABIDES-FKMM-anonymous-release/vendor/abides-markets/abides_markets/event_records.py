from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class OrderLifecycleEvent:
    """Append-only agent view of one exchange order-lifecycle event."""

    event_sequence: int
    exchange_event_sequence: Optional[int]
    exchange_time: Optional[int]
    event_type: str
    event_source: str
    order_id: int
    order_type: str
    symbol: str
    agent_id: int
    time_placed: int
    limit_price: Optional[int]
    is_hidden: Optional[bool]
    side: str
    order_liquidity_intent: str
    liquidity_role: Optional[str]
    requested_quantity: int
    remaining_quantity_before: int
    remaining_quantity_after: int
    signed_fill_quantity: int
    fill_quantity: int
    fill_price: Optional[int]
    cancelled_quantity: int
    unfilled_quantity: int
    expired_quantity: int
    counterparty_order_id: Optional[int]
    counterparty_agent_id: Optional[int]
    pre_orderbook_hash: Optional[str]
    post_orderbook_hash: Optional[str]
    run_id: str
    decision_index: Optional[int]
    requested_action_id: Optional[int]
    projected_action_id: Optional[int]
    executable_action_id: Optional[int]
    action_mapping_fk: str
    tensor_action_fk: str
    policy_signature: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
