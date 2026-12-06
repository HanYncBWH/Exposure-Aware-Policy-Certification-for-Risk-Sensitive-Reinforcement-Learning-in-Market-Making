from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class FillAccounting:
    fill_event_count: int
    maker_fill_event_count: int
    taker_fill_event_count: int
    fill_quantity_abs: float
    maker_fill_quantity_abs: float
    taker_fill_quantity_abs: float
    gross_notional_abs: float
    maker_fill_notional_abs: float
    taker_fill_notional_abs: float
    buy_fill_quantity_abs: float
    sell_fill_quantity_abs: float
    signed_fill_quantity: float
    exchange_cashflow_delta: float
    transaction_fee: float
    maker_rebate: float
    net_transaction_cost: float
    execution_shortfall_cost: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TerminalAccounting:
    inventory_before: float
    inventory_after: float
    side: str
    signed_fill_quantity: float
    fill_quantity_abs: float
    fill_price: float
    mid_reference: float
    exchange_cash_before: float
    exchange_cash_delta: float
    transaction_fee: float
    execution_shortfall_cost: float
    liquidation_cost: float
    fair_cash_after: float

    @property
    def required(self) -> bool:
        return bool(self.fill_quantity_abs > 0.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calculate_fill_accounting(
    orders: Iterable[Any],
    liquidity_roles: Sequence[str],
    *,
    transaction_fee_rate: float,
    maker_rebate_rate: float,
    mid_reference: float,
) -> FillAccounting:
    order_list = list(orders)
    roles = [str(role).strip().lower() for role in liquidity_roles]
    if len(order_list) != len(roles):
        raise ValueError("Every execution must have exactly one liquidity role")
    invalid_roles = sorted({role for role in roles if role not in {"maker", "taker"}})
    if invalid_roles:
        raise ValueError(f"Unknown execution liquidity roles: {invalid_roles}")

    fee_rate = _finite(transaction_fee_rate, "transaction_fee_rate")
    rebate_rate = _finite(maker_rebate_rate, "maker_rebate_rate")
    reference_mid = _finite(mid_reference, "mid_reference")
    if not 0.0 <= fee_rate < 1.0 or not 0.0 <= rebate_rate < 1.0:
        raise ValueError("fee and rebate rates must be in [0, 1)")

    quantities: list[float] = []
    prices: list[float] = []
    signed_quantities: list[float] = []
    for order in order_list:
        quantity = abs(_finite(getattr(order, "quantity", 0.0), "fill quantity"))
        price = _finite(getattr(order, "fill_price", None), "fill price")
        if quantity <= 0.0 or price <= 0.0:
            raise ValueError("fill quantity and fill price must be positive")
        side = getattr(order, "side", None)
        is_bid = bool(side is not None and side.is_bid())
        quantities.append(quantity)
        prices.append(price)
        signed_quantities.append(quantity if is_bid else -quantity)

    notionals = [quantity * price for quantity, price in zip(quantities, prices)]
    maker_notional = sum(value for value, role in zip(notionals, roles) if role == "maker")
    taker_notional = sum(value for value, role in zip(notionals, roles) if role == "taker")
    maker_quantity = sum(value for value, role in zip(quantities, roles) if role == "maker")
    taker_quantity = sum(value for value, role in zip(quantities, roles) if role == "taker")
    buy_quantity = sum(max(0.0, signed) for signed in signed_quantities)
    sell_quantity = sum(max(0.0, -signed) for signed in signed_quantities)
    exchange_cashflow = -sum(
        signed * price for signed, price in zip(signed_quantities, prices)
    )
    shortfall = 0.0
    for signed, quantity, price, role in zip(
        signed_quantities, quantities, prices, roles
    ):
        if role != "taker":
            continue
        if signed > 0.0:
            shortfall += max(0.0, price - reference_mid) * quantity
        else:
            shortfall += max(0.0, reference_mid - price) * quantity

    # Fees apply only to aggressive executions; rebates apply only to passive
    # executions.  This is intentionally not based on total notional.
    transaction_fee = fee_rate * taker_notional
    maker_rebate = rebate_rate * maker_notional
    return FillAccounting(
        fill_event_count=len(order_list),
        maker_fill_event_count=sum(role == "maker" for role in roles),
        taker_fill_event_count=sum(role == "taker" for role in roles),
        fill_quantity_abs=sum(quantities),
        maker_fill_quantity_abs=maker_quantity,
        taker_fill_quantity_abs=taker_quantity,
        gross_notional_abs=sum(notionals),
        maker_fill_notional_abs=maker_notional,
        taker_fill_notional_abs=taker_notional,
        buy_fill_quantity_abs=buy_quantity,
        sell_fill_quantity_abs=sell_quantity,
        signed_fill_quantity=sum(signed_quantities),
        exchange_cashflow_delta=exchange_cashflow,
        transaction_fee=transaction_fee,
        maker_rebate=maker_rebate,
        net_transaction_cost=transaction_fee - maker_rebate,
        execution_shortfall_cost=shortfall,
    )


def calculate_terminal_accounting(
    *,
    inventory: float,
    exchange_cash: float,
    best_bid: float,
    best_ask: float,
    mid_reference: float,
    transaction_fee_rate: float,
) -> TerminalAccounting:
    position = _finite(inventory, "inventory")
    cash = _finite(exchange_cash, "exchange_cash")
    bid = _finite(best_bid, "best_bid")
    ask = _finite(best_ask, "best_ask")
    mid = _finite(mid_reference, "mid_reference")
    fee_rate = _finite(transaction_fee_rate, "transaction_fee_rate")
    if not 0.0 <= fee_rate < 1.0:
        raise ValueError("transaction_fee_rate must be in [0, 1)")

    if position > 0.0:
        side = "SELL"
        fill_price = bid if bid > 0.0 else mid
    elif position < 0.0:
        side = "BUY"
        fill_price = ask if ask > 0.0 else mid
    else:
        side = "NONE"
        fill_price = mid

    signed_fill = -position
    quantity = abs(position)
    cash_delta = -signed_fill * fill_price
    notional = quantity * fill_price
    fee = fee_rate * notional
    shortfall = quantity * abs(mid - fill_price)
    liquidation_cost = fee + shortfall
    return TerminalAccounting(
        inventory_before=position,
        inventory_after=0.0,
        side=side,
        signed_fill_quantity=signed_fill,
        fill_quantity_abs=quantity,
        fill_price=fill_price,
        mid_reference=mid,
        exchange_cash_before=cash,
        exchange_cash_delta=cash_delta,
        transaction_fee=fee,
        execution_shortfall_cost=shortfall,
        liquidation_cost=liquidation_cost,
        fair_cash_after=cash + cash_delta - fee,
    )


def require_finite_mapping(values: Mapping[str, Any]) -> None:
    """Reject NaN/Inf while allowing explicit ``None`` for unavailable metadata."""

    for name, value in values.items():
        if value is None:
            continue
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{name} must be finite or None")
