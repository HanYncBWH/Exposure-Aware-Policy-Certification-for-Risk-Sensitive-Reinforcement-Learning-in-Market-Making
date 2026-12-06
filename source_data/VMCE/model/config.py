"""Shared benchmark configuration and ABIDES-FKMM environment factory."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .bootstrap import bootstrap

bootstrap()


@dataclass(frozen=True)
class BenchmarkConfig:
    background_config: str = "rmsc03"
    mkt_close: str = "09:50:00"
    timestep_duration: str = "10s"
    first_interval: str = "00:00:30"
    starting_cash: int = 1_000_000
    order_fixed_size: int = 2
    inventory_limit: int = 20
    tick_size: int = 1
    transaction_fee: float = 1.0e-6
    maker_rebate: float = 1.6e-5
    quote_participation_scale: float = 1.0
    cancel_all_every_n_steps: int = 1
    terminal_liquidation: bool = True
    background_config_extra_kvargs: dict[str, Any] = field(
        default_factory=lambda: {
            "num_noise_agents": 0,
            "num_value_agents": 1,
            "num_momentum_agents": 0,
            "execution_agents": False,
            "mm_pov": 0.01,
            "mm_min_order_size": 1,
            "mm_num_ticks": 5,
        }
    )
    scenario_seeds: tuple[int, ...] = (208, 210)
    continuation_prefixes: tuple[int, ...] = (10, 30, 60, 90)
    candidate_actions: tuple[int, ...] = tuple(range(9))
    checkpoint_interval: int = 20
    utility_horizon: int = 60
    overhead_horizon: int = 60
    benchmark_repetitions: int = 1

    def environment_kwargs(self) -> dict[str, Any]:
        values = asdict(self)
        for key in (
            "scenario_seeds",
            "continuation_prefixes",
            "candidate_actions",
            "checkpoint_interval",
            "utility_horizon",
            "overhead_horizon",
            "benchmark_repetitions",
        ):
            values.pop(key, None)
        return values


def make_environment(config: BenchmarkConfig | None = None):
    from abides_fkmm import MarketMakingEnvironment
    from .runtime_state import reset_global_counters

    # Independent benchmark runs start from the same process-global ABIDES
    # order/message counters.  Exact continuation checkpoints capture and
    # restore the counters at their own stage before execution.
    reset_global_counters()
    cfg = config or BenchmarkConfig()
    return MarketMakingEnvironment(**cfg.environment_kwargs())


def deterministic_action_sequence(length: int) -> tuple[int, ...]:
    """A fixed, non-policy-dependent sequence covering symmetric/skew actions.

    Action 1 is inserted sparsely so that the benchmark exercises aggressive
    inventory reduction without turning the workload into repeated resets.
    """

    ordinary = (0, 4, 5, 2, 6, 7, 8, 3, 0, 2, 4, 5, 6, 7, 0, 8)
    sequence: list[int] = []
    for index in range(int(length)):
        if index > 0 and index % 23 == 0:
            sequence.append(1)
        else:
            sequence.append(ordinary[index % len(ordinary)])
    return tuple(sequence)
