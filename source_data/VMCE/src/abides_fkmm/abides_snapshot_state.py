from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any

import numpy as np


SNAPSHOT_SCHEMA_VERSION = 3
CHECKPOINT_SCHEMA_VERSION = 3
ALLOWED_SNAPSHOT_MODES = {
    "replay_restore",
    "fast_restore_partial",
    "fast_restore_partial_with_replay_tail",
    "fast_restore_full",
    "auto_with_fallback",
    "limited_rollout_safe_subset",
}


def _to_pure_data(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if is_dataclass(value):
        return {str(k): _to_pure_data(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _to_pure_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_pure_data(v) for v in value]
    raise TypeError(f"Non-serializable snapshot payload type: {type(value)!r}")


def _is_pure_data(value: Any) -> bool:
    try:
        _to_pure_data(value)
        return True
    except Exception:
        return False


@dataclass(frozen=True)
class ABIDESMutableExecutionState:
    """Pure-data bridge-visible mutable execution state."""

    current_time_ns: int | None
    observation: tuple[float, ...]
    env_state: tuple[float, ...]
    env_reward: float | None
    env_done: bool | None
    env_info: dict[str, Any]
    cum_reward: float
    terminal_reason: str | None
    executed_quantity: float
    remaining_quantity: float
    slippage_reward: float
    step_index: int | None
    previous_marked_to_market: float | None
    holdings: dict[str, int]
    cash: int | None
    mkt_open_ns: int | None
    mkt_close_ns: int | None
    has_subscribed: bool | None
    parsed_mkt_data_buffer: tuple["ABIDESExecutionBookSnapshot", ...]
    parsed_volume_data: "ABIDESVolumeDataSnapshot | None"
    parsed_volume_data_buffer: tuple["ABIDESVolumeDataSnapshot", ...]
    raw_state_history: tuple["ABIDESRawStateHistoryEntry", ...]


@dataclass(frozen=True)
class ABIDESOrderBookState:
    """Pure-data observable order-book summary."""

    near_touch: float | None
    far_touch: float | None
    entry_price: float | None
    best_bid: float | None
    best_ask: float | None
    spread: float | None
    source: str
    exact_restore_supported: bool
    book_snapshot: "ABIDESExecutionBookSnapshot | None" = None
    exchange_order_book_state: "ABIDESExchangeOrderBookState | None" = None


@dataclass(frozen=True)
class ABIDESBookLevelState:
    """Pure-data representation of a single normalized order-book level."""

    price: int
    quantity: int


@dataclass(frozen=True)
class ABIDESExecutionBookSnapshot:
    """Pure-data normalized top-of-book / book-slice snapshot."""

    bids: tuple[ABIDESBookLevelState, ...]
    asks: tuple[ABIDESBookLevelState, ...]
    last_transactions: tuple[int, ...]
    best_bid: int | None
    best_ask: int | None
    last_transaction: int | None
    exchange_ts: int | None = None


@dataclass(frozen=True)
class ABIDESExchangeBookOrderState:
    """Pure-data representation of a single active exchange order-book order."""

    order_id: int
    agent_id: int | None
    time_placed_ns: int | None
    symbol: str
    quantity: int | None
    side: str | None
    limit_price: int | None
    fill_price: int | None
    tag: Any = None
    is_hidden: bool = False
    is_price_to_comply: bool = False
    insert_by_id: bool = False
    is_post_only: bool = False


@dataclass(frozen=True)
class ABIDESExchangeBookOrderEntryState:
    """Pure-data queue entry within the exchange order book."""

    queue_kind: str
    queue_index: int
    order: ABIDESExchangeBookOrderState
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ABIDESExchangeOrderBookState:
    """Pure-data active exchange order-book state for exact pre-action matching."""

    symbol: str
    bids: tuple[ABIDESExchangeBookOrderEntryState, ...]
    asks: tuple[ABIDESExchangeBookOrderEntryState, ...]
    last_trade: int | None
    last_update_ts_ns: int | None
    buy_transactions: tuple[tuple[int | None, int | None], ...] = ()
    sell_transactions: tuple[tuple[int | None, int | None], ...] = ()
    active_order_count: int = 0
    history_length: int = 0
    data_subscriptions: tuple["ABIDESExchangeDataSubscriptionState", ...] = ()
    market_close_price_subscriptions: tuple[int, ...] = ()


@dataclass(frozen=True)
class ABIDESExchangeDataSubscriptionState:
    """Pure-data exchange market-data subscription entry."""

    symbol: str
    subscription_type: str
    agent_id: int
    last_update_ts_ns: int | None
    freq: int | None = None
    depth: int | None = None
    lookback: str | None = None
    event_in_progress: bool | None = None
    min_imbalance: float | None = None
    imbalance: float | None = None
    side: str | None = None


@dataclass(frozen=True)
class ABIDESRawStateHistoryEntry:
    """Pure-data reduced raw-state entry for observation reconstruction."""

    parsed_mkt_data: ABIDESExecutionBookSnapshot | None
    parsed_volume_data: "ABIDESVolumeDataSnapshot | None"
    holdings: int | None
    cash: int | None
    current_time_ns: int | None
    mkt_open_ns: int | None
    mkt_close_ns: int | None
    parsed_mkt_data_buffer: tuple["ABIDESExecutionBookSnapshot", ...] = ()
    parsed_volume_data_buffer: tuple["ABIDESVolumeDataSnapshot", ...] = ()
    starting_cash: int | None = None
    inter_wakeup_executed_orders: tuple["ABIDESOrderState", ...] = ()
    episode_executed_orders: tuple["ABIDESOrderState", ...] = ()
    parsed_inter_wakeup_executions: tuple[tuple[int | None, int | None], ...] = ()
    parsed_episode_executions: tuple[tuple[int | None, int | None], ...] = ()
    order_status: tuple["ABIDESOrderState", ...] = ()


@dataclass(frozen=True)
class ABIDESVolumeDataSnapshot:
    """Pure-data normalized volume snapshot."""

    last_transaction: int | None
    exchange_ts: int | None
    bid_volume: int | None
    ask_volume: int | None
    total_volume: int | None


@dataclass(frozen=True)
class ABIDESAgentExecutionState:
    """Pure-data execution-agent summary."""

    direction: str | None
    parent_order_size: int | None
    order_fixed_size: int | None
    step_index: int | None
    executed_quantity: float
    remaining_quantity: float
    last_discrete_action: int | None
    exact_restore_supported: bool
    outstanding_orders_state: "ABIDESOutstandingOrdersState | None" = None
    parsed_inter_wakeup_executions: tuple[tuple[int | None, int | None], ...] = ()
    parsed_episode_executions: tuple[tuple[int | None, int | None], ...] = ()


@dataclass(frozen=True)
class ABIDESOrderState:
    """Pure-data normalized outstanding/executed order summary."""

    order_id: int
    side: str | None
    quantity: int | None
    limit_price: int | None
    fill_price: int | None
    tag: str | None
    status: str
    active_qty: int | None
    executed_qty: int | None
    cancelled_qty: int | None
    agent_id: int | None = None
    time_placed_ns: int | None = None
    symbol: str | None = None
    is_hidden: bool = False
    is_price_to_comply: bool = False
    insert_by_id: bool = False
    is_post_only: bool = False


@dataclass(frozen=True)
class ABIDESOutstandingOrdersState:
    """Pure-data normalized execution-agent outstanding order state."""

    active_order_ids: tuple[int, ...]
    orders: tuple[ABIDESOrderState, ...]
    inter_wakeup_executed_orders: tuple[ABIDESOrderState, ...]
    episode_executed_orders: tuple[ABIDESOrderState, ...]


@dataclass(frozen=True)
class ABIDESKernelProgressionState:
    """Pure-data kernel progression state for reduced-tail replay."""

    current_time_ns: int | None
    step_index: int | None
    queue_size: int | None
    ttl_messages: int | None
    agent_current_time_ns: int | None
    next_scheduled_time_ns: int | None
    queue_summary: "ABIDESKernelQueueSummary | None"
    wakeup_state: "ABIDESKernelWakeupState | None"
    exact_restore_supported: bool
    queue_progression_state: "ABIDESKernelQueueProgressionState | None" = None
    latency_model_state: "ABIDESKernelLatencyModelState | None" = None
    oracle_state: "ABIDESOracleState | None" = None
    agent_random_state_cursors: tuple["ABIDESAgentRandomStateCursor", ...] = ()
    background_agent_decision_states: tuple["ABIDESBackgroundAgentDecisionState", ...] = ()
    exactness_level: str = "summary_only"
    unsupported_fields: tuple[str, ...] = ()
    required_replay_tail_reason: str | None = None


@dataclass(frozen=True)
class ABIDESRandomStateSnapshot:
    """Pure-data numpy RandomState snapshot."""

    algorithm: str
    keys: tuple[int, ...]
    pos: int
    has_gauss: int
    cached_gaussian: float


@dataclass(frozen=True)
class ABIDESAgentRandomStateCursor:
    """Lightweight per-agent RandomState cursor for wakeup-sensitive continuation."""

    agent_id: int
    algorithm: str
    pos: int
    has_gauss: int
    cached_gaussian: float
    keys_hash: str | None = None


@dataclass(frozen=True)
class ABIDESBackgroundAgentDecisionState:
    """Lightweight per-agent decision state for post-action market-outcome exactization."""

    agent_id: int
    agent_type: str
    capture_profile: str = "common"
    symbol: str | None = None
    current_time_ns: int | None = None
    prev_wake_time_ns: int | None = None
    wakeup_time_ns: int | None = None
    state: Any = None
    trading: bool | None = None
    cash: int | None = None
    position: int | None = None
    r_t: float | None = None
    sigma_t: float | None = None
    size: int | None = None
    known_bid_book_present: bool | None = None
    known_bid_price: int | None = None
    known_bid_qty: int | None = None
    known_ask_book_present: bool | None = None
    known_ask_price: int | None = None
    known_ask_qty: int | None = None
    last_trade_price: int | None = None
    exchange_time_ns: int | None = None
    daily_close_price: int | None = None
    first_wake: bool | None = None
    mkt_closed: bool | None = None
    has_subscribed: bool | None = None
    subscription_requested: bool | None = None
    last_mid_price: int | None = None
    last_spread: float | None = None
    tick_size: int | None = None
    buy_order_size: int | None = None
    sell_order_size: int | None = None
    last_time_book_order_ns: int | None = None
    book: Any = None
    transacted_bid_volume: int | None = None
    transacted_ask_volume: int | None = None
    open_orders: tuple["ABIDESOrderState", ...] = ()
    executed_orders: tuple["ABIDESOrderState", ...] = ()


@dataclass(frozen=True)
class ABIDESKernelLatencyModelState:
    """Pure-data kernel latency / send-time state used for post-action delivery exactization."""

    latency_model_name: str | None
    latency_random_state: ABIDESRandomStateSnapshot | None
    kernel_random_state: ABIDESRandomStateSnapshot | None
    current_agent_additional_delay: int | None
    agent_computation_delays: tuple[int | None, ...] = ()
    message_id_counter: int | None = None
    order_id_counter: int | None = None


@dataclass(frozen=True)
class ABIDESOracleMegashockState:
    """Pure-data pending sparse-oracle megashock state needed for continuation."""

    time_ns: int | None
    value: float | None


@dataclass(frozen=True)
class ABIDESOracleSymbolState:
    """Pure-data mutable oracle state for one symbol."""

    symbol: str
    r_time_ns: int | None = None
    r_value: int | None = None
    random_state: ABIDESRandomStateSnapshot | None = None
    next_megashock: ABIDESOracleMegashockState | None = None


@dataclass(frozen=True)
class ABIDESOracleState:
    """Pure-data mutable oracle progression state for exact post-action continuation."""

    oracle_type: str
    mkt_open_ns: int | None = None
    mkt_close_ns: int | None = None
    symbol_states: tuple[ABIDESOracleSymbolState, ...] = ()


@dataclass(frozen=True)
class ABIDESKernelQueuedEventSignature:
    """Pure-data signature for a pending kernel event."""

    current_time_ns: int | None
    sender_id: int | None
    recipient_id: int | None
    message_type: str
    is_wakeup: bool
    payload_signature: str | None = None


@dataclass(frozen=True)
class ABIDESKernelQueuedMessageState:
    """Pure-data exact queue message payload used for checkpoint restore."""

    queue_index: int
    deliver_at_ns: int | None
    sender_id: int | None
    recipient_id: int | None
    message_module: str | None
    message_class: str
    message_type: str
    payload: dict[str, Any]
    payload_signature: str | None = None
    is_wakeup: bool = False


@dataclass(frozen=True)
class ABIDESKernelTTLMessageState:
    """Pure-data TTL progression state captured from kernel surface."""

    ttl_messages: int | None
    queue_size_at_capture: int | None = None
    note: str | None = None


@dataclass(frozen=True)
class ABIDESKernelTimelineEventState:
    """Minimal pure-data event entry for timeline exactization and root-cause tracing."""

    event_type: str
    scheduled_time_ns: int | None
    target_agent_id: int | None
    source_agent_id: int | None = None
    payload_signature: str | None = None
    ordering_key: tuple[int, str, int] | None = None
    is_ttl: bool = False
    is_wakeup: bool = False


@dataclass(frozen=True)
class ABIDESTTLEventState:
    """Pure-data TTL event candidate used for checkpoint_t=3 timeline repair."""

    scheduled_time_ns: int | None
    target_agent_id: int | None
    source_agent_id: int | None = None
    payload_signature: str | None = None
    ordering_key: tuple[int, str, int] | None = None
    event_type: str = "TTLMsg"


@dataclass(frozen=True)
class ABIDESWakeupEventState:
    """Pure-data wakeup event candidate used for checkpoint_t=3 timeline repair."""

    scheduled_time_ns: int | None
    target_agent_id: int | None
    source_agent_id: int | None = None
    payload_signature: str | None = None
    ordering_key: tuple[int, str, int] | None = None
    event_type: str = "WakeupMsg"


@dataclass(frozen=True)
class ABIDESWakeupChainEventState:
    """Pure-data wakeup-chain event used for cp3 first-wakeup exactization."""

    event_type: str
    scheduled_time_ns: int | None
    target_agent_id: int | None
    source_agent_id: int | None = None
    payload_signature: str | None = None
    queue_index: int | None = None
    is_ttl_derived: bool = False
    ordering_key: tuple[int, str, int] | None = None


@dataclass(frozen=True)
class ABIDESWakeupChainState:
    """Pure-data wakeup chain summary and first-event surface."""

    wakeup_events_topk: tuple[ABIDESWakeupChainEventState, ...]
    first_wakeup_event: ABIDESWakeupChainEventState | None
    wakeup_targets_hist: dict[str, int]
    wakeup_times_hist: dict[str, int]
    wakeup_ordering_hash: str


@dataclass(frozen=True)
class ABIDESPostActionWakeupEventState:
    """Pure-data wakeup event delta captured after applying one action."""

    event_type: str
    scheduled_time_ns: int | None
    target_agent_id: int | None
    source_agent_id: int | None = None
    payload_signature: str | None = None
    ordering_key: tuple[int, str, int] | None = None
    is_new_after_action: bool = True
    derived_from_action: bool = True
    relative_rank_after_action: int | None = None


@dataclass(frozen=True)
class ABIDESPostActionWakeupChainState:
    """Pure-data wakeup-chain delta between checkpoint surface and post-action surface."""

    action_id: int | None
    action_signature: str
    post_action_wakeup_events_topk: tuple[ABIDESPostActionWakeupEventState, ...]
    first_post_action_wakeup: ABIDESPostActionWakeupEventState | None
    wakeup_targets_hist: dict[str, int]
    wakeup_times_hist: dict[str, int]
    ordering_hash: str
    new_event_count: int
    pruned_event_count: int


@dataclass(frozen=True)
class ABIDESPostActionTailEventState:
    """Pure-data post-action tail event used after first-wakeup alignment."""

    event_type: str
    scheduled_time_ns: int | None
    target_agent_id: int | None
    source_agent_id: int | None = None
    payload_signature: str | None = None
    ordering_key: tuple[int, str, int] | None = None
    is_ttl: bool = False
    is_wakeup: bool = False
    relative_rank_after_first_wakeup: int | None = None
    producer_path: str | None = None
    target_source_kind: str | None = None
    target_source_key: str | None = None
    time_source_kind: str | None = None
    time_source_key: str | None = None
    pre_enqueue_target_agent_id: int | None = None
    post_enqueue_target_agent_id: int | None = None
    pre_enqueue_time_ns: int | None = None
    post_enqueue_time_ns: int | None = None
    queue_rebuild_changed_target: bool = False
    queue_rebuild_changed_time: bool = False
    queue_rebuild_changed_order: bool = False
    source_event_signature: str | None = None
    source_event_signature_hash: str | None = None
    source_event_identity_kind: str | None = None
    source_event_identity_value: str | None = None
    source_event_identity_components: dict[str, Any] | None = None


@dataclass(frozen=True)
class ABIDESPostActionTargetMappingState:
    """Pure-data target-mapping state that drives post-action wakeup/TTL recipient selection."""

    order_owner_map: dict[str, int]
    wakeup_recipient_map: dict[str, int]
    subscription_targets: dict[str, int]
    agent_current_times: tuple[int | None, ...]
    action_to_target_linkage: dict[str, int]
    outstanding_order_to_agent_map: dict[str, int]
    target_lookup_signature: str
    mapping_namespace: str | None = None
    lookup_key: str | None = None
    resolved_target_agent_id: int | None = None
    source_object_type: str | None = None
    source_object_id: str | None = None
    producer_path: str | None = None
    action_signature: str | None = None
    pre_action_mapping_version: str | None = None
    post_action_mapping_version: str | None = None
    message_recipient_overrides: dict[str, int] | None = None
    lookup_key_source_object_type: str | None = None
    lookup_key_source_object_id: str | None = None
    lookup_key_source_field: str | None = None
    lookup_key_builder_path: str | None = None
    lookup_key_builder_inputs: dict[str, Any] | None = None
    override_applied: bool | None = None
    override_key: str | None = None
    override_value: int | None = None
    lookup_performed_before_mapping_update: bool | None = None
    lookup_performed_after_mapping_update: bool | None = None
    source_event_signature: str | None = None
    source_event_signature_hash: str | None = None
    source_event_identity_kind: str | None = None
    source_event_identity_value: str | None = None
    source_event_identity_components: dict[str, Any] | None = None
    source_object_resolved_by_signature: bool | None = None
    source_object_resolved_by_rank: bool | None = None
    tail_rank_fallback_used: bool | None = None


@dataclass(frozen=True)
class ABIDESPostActionTailClosureState:
    """Pure-data closure state after first post-action wakeup for cp3 deep-prefix restore."""

    action_id: int | None
    action_signature: str
    tail_events_topk: tuple[ABIDESPostActionTailEventState, ...]
    ttl_messages: int | None
    wakeup_targets: tuple["ABIDESKernelWakeupTargetState", ...]
    agent_current_times_ns: tuple[int | None, ...]
    event_queue_messages: tuple["ABIDESKernelQueuedMessageState", ...]
    next_event_signatures: tuple["ABIDESKernelQueuedEventSignature", ...]
    ttl_state: "ABIDESKernelTTLMessageState" | None
    min_time_ns: int | None
    max_time_ns: int | None
    event_time_hist: dict[str, int]
    ordering_hash: str
    target_mapping_state: ABIDESPostActionTargetMappingState | None = None


@dataclass(frozen=True)
class ABIDESKernelTTLTimelineState:
    """Pure-data TTL / scheduler timeline surface captured from live runtime."""

    ttl_messages_count: int | None
    ttl_message_count: int | None
    ttl_message_times: tuple[int, ...]
    next_event_times: tuple[int, ...]
    next_event_times_topk: tuple[int, ...]
    min_event_time: int | None
    max_event_time: int | None
    event_time_hist: dict[str, int]
    next_event_signature_topk: tuple[ABIDESKernelQueuedEventSignature, ...]
    wakeup_time_targets: tuple["ABIDESKernelWakeupTargetState", ...]
    timeline_ordering_hash: str
    timeline_events_topk: tuple[ABIDESKernelTimelineEventState, ...] = ()
    ttl_events: tuple[ABIDESTTLEventState, ...] = ()
    wakeup_events: tuple[ABIDESWakeupEventState, ...] = ()
    wakeup_chain_state: ABIDESWakeupChainState | None = None
    post_action_wakeup_chain_state: ABIDESPostActionWakeupChainState | None = None
    post_action_tail_closure_state: ABIDESPostActionTailClosureState | None = None
    min_time_ns: int | None = None
    max_time_ns: int | None = None


@dataclass(frozen=True)
class ABIDESKernelEventQueueState:
    """Pure-data kernel queue/wakeup state for deterministic progression restore."""

    queued_messages: tuple[ABIDESKernelQueuedMessageState, ...]
    queue_size: int | None
    next_scheduled_time_ns: int | None
    message_type_hist: dict[str, int]
    wakeup_targets: tuple["ABIDESKernelWakeupTargetState", ...]
    exact_restore_supported: bool
    unsupported_fields: tuple[str, ...] = ()
    ttl_state: ABIDESKernelTTLMessageState | None = None
    ttl_timeline_state: ABIDESKernelTTLTimelineState | None = None


ABIDESKernelEventSignature = ABIDESKernelQueuedEventSignature


@dataclass(frozen=True)
class ABIDESKernelQueueSummary:
    """Pure-data queue summary for kernel progression comparison."""

    queue_size: int | None
    next_event_signatures: tuple[ABIDESKernelQueuedEventSignature, ...]
    message_type_hist: dict[str, int]
    wakeup_event_count: int
    market_data_event_count: int


@dataclass(frozen=True)
class ABIDESKernelWakeupTargetState:
    """Pure-data pending wakeup schedule for one target agent."""

    agent_id: int | None
    scheduled_wakeup_times_ns: tuple[int, ...]
    pending_wakeup_count: int
    next_wakeup_time_ns: int | None = None


@dataclass(frozen=True)
class ABIDESKernelWakeupState:
    """Pure-data wakeup schedule summary for the gym agent."""

    agent_id: int | None
    next_wakeup_time_ns: int | None
    scheduled_wakeup_times_ns: tuple[int, ...]
    pending_wakeup_count: int
    targets: tuple[ABIDESKernelWakeupTargetState, ...] = ()


@dataclass(frozen=True)
class ABIDESKernelQueueProgressionState:
    """Pure-data queue/wakeup progression state used for deep checkpoint restore."""

    queue_size: int | None
    next_scheduled_time_ns: int | None
    message_type_hist: dict[str, int]
    next_event_signatures: tuple[ABIDESKernelQueuedEventSignature, ...]
    wakeup_targets: tuple[ABIDESKernelWakeupTargetState, ...]
    agent_current_times_ns: tuple[int | None, ...]
    queue_is_wakeup_only: bool
    exact_restore_supported: bool
    event_queue_state: ABIDESKernelEventQueueState | None = None
    ttl_state: ABIDESKernelTTLMessageState | None = None
    ttl_timeline_state: ABIDESKernelTTLTimelineState | None = None
    exactness_level: str = "summary_only"
    unsupported_fields: tuple[str, ...] = ()
    required_replay_tail_reason: str | None = None


@dataclass(frozen=True)
class ABIDESReplayTailMetadata:
    """Pure-data reduced-tail replay metadata for non-empty prefixes."""

    checkpoint_prefix: tuple[int, ...]
    checkpoint_prefix_hash: str
    full_prefix_steps: int
    reduced_tail_steps: int
    reduced_tail_saved_steps: int
    reduced_tail_saved_ratio: float


@dataclass(frozen=True)
class ABIDESRewardPrefixState:
    """Pure-data reward-prefix state captured at a stage checkpoint."""

    reward_schema_version: int
    stage_t: int
    cum_reward: float
    executed_quantity: float
    remaining_quantity: float
    slippage_reward: float
    step_reward_ledger: tuple[float, ...] = ()


@dataclass(frozen=True)
class ABIDESEventCursorState:
    """Pure-data event cursor / kernel position summary."""

    scenario_seed: int
    current_time_ns: int | None
    message_queue_size: int | None
    prefix_length: int
    has_live_kernel: bool
    exact_restore_supported: bool


@dataclass(frozen=True)
class ABIDESRestoreDiagnostics:
    """Structured restore diagnostics for fast/fallback restore paths."""

    requested_mode: str
    resolved_mode: str
    fallback_used: bool
    fallback_reason: str | None
    export_capabilities: dict[str, bool]
    restore_capabilities: dict[str, bool]
    notes: tuple[str, ...] = ()
    exception_type: str | None = None
    exception_message: str | None = None


@dataclass(frozen=True)
class ABIDESExecutionSnapshotV2:
    """Versioned pure-data ABIDES execution snapshot."""

    snapshot_schema_version: int
    snapshot_mode: str
    env_config_hash: str
    runtime_build_version: str
    sample_id: str
    stage_t: int
    action_prefix: tuple[int, ...]
    action_prefix_hash: str
    mutable_execution_state: ABIDESMutableExecutionState
    order_book_state: ABIDESOrderBookState
    agent_execution_state: ABIDESAgentExecutionState
    event_cursor_state: ABIDESEventCursorState
    kernel_progression_state: ABIDESKernelProgressionState | None = None
    replay_tail_metadata: ABIDESReplayTailMetadata | None = None
    reward_prefix_state: ABIDESRewardPrefixState | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    diagnostics: ABIDESRestoreDiagnostics | None = None


@dataclass(frozen=True)
class ABIDESExecutionCheckpointV3:
    """Per-sample, per-stage checkpoint captured from live runtime or reconstructed path."""

    checkpoint_schema_version: int
    checkpoint_capture_mode: str
    env_config_hash: str
    runtime_build_version: str
    sample_id: str
    stage_t: int
    action_prefix: tuple[int, ...]
    action_prefix_hash: str
    snapshot: ABIDESExecutionSnapshotV2
    reward_prefix_state: ABIDESRewardPrefixState | None
    observation_surface_summary: dict[str, Any]
    metadata: dict[str, Any]


def validate_checkpoint(checkpoint: ABIDESExecutionCheckpointV3) -> None:
    """Validate checkpoint schema and pure-data payload requirements."""

    if not isinstance(checkpoint, ABIDESExecutionCheckpointV3):
        raise TypeError("checkpoint must be ABIDESExecutionCheckpointV3")
    if int(checkpoint.checkpoint_schema_version) <= 0:
        raise ValueError("checkpoint_schema_version must be positive")
    if not str(checkpoint.checkpoint_capture_mode):
        raise ValueError("checkpoint_capture_mode must be non-empty")
    if not str(checkpoint.env_config_hash):
        raise ValueError("checkpoint env_config_hash must be non-empty")
    if not str(checkpoint.runtime_build_version):
        raise ValueError("checkpoint runtime_build_version must be non-empty")
    if not str(checkpoint.sample_id):
        raise ValueError("checkpoint sample_id must be non-empty")
    if int(checkpoint.stage_t) < 0:
        raise ValueError("checkpoint stage_t must be nonnegative")
    if not isinstance(checkpoint.action_prefix, tuple):
        raise TypeError("checkpoint action_prefix must be tuple")
    if not str(checkpoint.action_prefix_hash):
        raise ValueError("checkpoint action_prefix_hash must be non-empty")
    validate_snapshot(checkpoint.snapshot)
    pure_payload = {
        "checkpoint_schema_version": checkpoint.checkpoint_schema_version,
        "checkpoint_capture_mode": checkpoint.checkpoint_capture_mode,
        "env_config_hash": checkpoint.env_config_hash,
        "runtime_build_version": checkpoint.runtime_build_version,
        "sample_id": checkpoint.sample_id,
        "stage_t": checkpoint.stage_t,
        "action_prefix": checkpoint.action_prefix,
        "action_prefix_hash": checkpoint.action_prefix_hash,
        "snapshot": checkpoint.snapshot,
        "reward_prefix_state": checkpoint.reward_prefix_state,
        "observation_surface_summary": checkpoint.observation_surface_summary,
        "metadata": checkpoint.metadata,
    }
    if not _is_pure_data(pure_payload):
        raise TypeError("checkpoint contains non-pure-data payload")


def validate_snapshot(snapshot: ABIDESExecutionSnapshotV2) -> None:
    """
    Validate that the snapshot is structurally complete and contains only pure data.

    This is a schema-level validation only. It does not guarantee that the snapshot
    can restore a live ABIDES runtime without fallback.
    """

    if not isinstance(snapshot, ABIDESExecutionSnapshotV2):
        raise TypeError("snapshot must be ABIDESExecutionSnapshotV2")

    if int(snapshot.snapshot_schema_version) != int(SNAPSHOT_SCHEMA_VERSION):
        raise ValueError("unsupported snapshot_schema_version")
    if str(snapshot.snapshot_mode) not in ALLOWED_SNAPSHOT_MODES:
        raise ValueError("invalid snapshot_mode")
    if not str(snapshot.env_config_hash):
        raise ValueError("env_config_hash must be non-empty")
    if not str(snapshot.runtime_build_version):
        raise ValueError("runtime_build_version must be non-empty")
    if not str(snapshot.sample_id):
        raise ValueError("sample_id must be non-empty")
    if int(snapshot.stage_t) < 0:
        raise ValueError("stage_t must be nonnegative")
    if not isinstance(snapshot.action_prefix, tuple):
        raise TypeError("action_prefix must be a tuple")
    if not str(snapshot.action_prefix_hash):
        raise ValueError("action_prefix_hash must be non-empty")

    required_children = (
        snapshot.mutable_execution_state,
        snapshot.order_book_state,
        snapshot.agent_execution_state,
        snapshot.event_cursor_state,
        snapshot.kernel_progression_state,
        snapshot.replay_tail_metadata,
        snapshot.reward_prefix_state,
        snapshot.diagnostics,
    )
    for child in required_children:
        if child is None:
            continue
        if not is_dataclass(child):
            raise TypeError("snapshot child payload must be dataclass")
        for f in fields(child):
            getattr(child, f.name)

    pure_payload = {
        "snapshot_schema_version": snapshot.snapshot_schema_version,
        "snapshot_mode": snapshot.snapshot_mode,
        "env_config_hash": snapshot.env_config_hash,
        "runtime_build_version": snapshot.runtime_build_version,
        "sample_id": snapshot.sample_id,
        "stage_t": snapshot.stage_t,
        "action_prefix": snapshot.action_prefix,
        "action_prefix_hash": snapshot.action_prefix_hash,
        "mutable_execution_state": snapshot.mutable_execution_state,
        "order_book_state": snapshot.order_book_state,
        "agent_execution_state": snapshot.agent_execution_state,
        "event_cursor_state": snapshot.event_cursor_state,
        "kernel_progression_state": snapshot.kernel_progression_state,
        "replay_tail_metadata": snapshot.replay_tail_metadata,
        "reward_prefix_state": snapshot.reward_prefix_state,
        "metadata": snapshot.metadata,
        "diagnostics": snapshot.diagnostics,
    }
    if not _is_pure_data(pure_payload):
        raise TypeError("snapshot contains non-pure-data payload")
