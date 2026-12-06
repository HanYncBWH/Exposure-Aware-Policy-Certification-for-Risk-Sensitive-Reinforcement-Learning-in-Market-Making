"""ABIDES process-global counter capture used by exact continuation benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

from .bootstrap import bootstrap

bootstrap()

from abides_core.message import Message
from abides_markets.orders import Order


@dataclass(frozen=True)
class ABIDESGlobalCounters:
    order_id_counter: int
    message_id_counter: int


def capture_global_counters() -> ABIDESGlobalCounters:
    return ABIDESGlobalCounters(
        order_id_counter=int(Order._order_id_counter),
        message_id_counter=int(getattr(Message, "_Message__message_id_counter")),
    )


def restore_global_counters(counters: ABIDESGlobalCounters) -> None:
    Order._order_id_counter = int(counters.order_id_counter)
    setattr(Message, "_Message__message_id_counter", int(counters.message_id_counter))


def reset_global_counters() -> None:
    restore_global_counters(ABIDESGlobalCounters(order_id_counter=0, message_id_counter=1))
