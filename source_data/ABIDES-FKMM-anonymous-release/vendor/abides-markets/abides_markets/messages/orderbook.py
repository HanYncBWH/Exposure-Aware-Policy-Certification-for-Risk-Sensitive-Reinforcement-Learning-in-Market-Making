from abc import ABC
from dataclasses import dataclass

from abides_core import Message

from ..orders import LimitOrder, Order


@dataclass
class OrderBookMsg(Message, ABC):
    pass


@dataclass
class OrderAcceptedMsg(OrderBookMsg):
    order: LimitOrder


@dataclass
class OrderExecutedMsg(OrderBookMsg):
    order: Order


@dataclass
class OrderUnfilledMsg(OrderBookMsg):
    """Reports the residual of an immediately executable order.

    Market orders never rest in the book.  The message closes the submitting
    agent's local order lifecycle when available depth is insufficient.
    """

    order: Order
    requested_quantity: int
    filled_quantity: int
    unfilled_quantity: int


@dataclass
class OrderCancelledMsg(OrderBookMsg):
    order: LimitOrder


@dataclass
class OrderPartialCancelledMsg(OrderBookMsg):
    new_order: LimitOrder


@dataclass
class OrderModifiedMsg(OrderBookMsg):
    new_order: LimitOrder


@dataclass
class OrderReplacedMsg(OrderBookMsg):
    old_order: LimitOrder
    new_order: LimitOrder
