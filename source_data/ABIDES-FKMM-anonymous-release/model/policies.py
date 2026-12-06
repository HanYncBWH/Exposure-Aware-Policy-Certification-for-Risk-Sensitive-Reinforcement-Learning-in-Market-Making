"""Policy-neutral demonstration policies sharing the same FKMM interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _flat_observation(observation: Any) -> np.ndarray:
    return np.asarray(observation, dtype=float).reshape(-1)


@dataclass
class FixedQuotePolicy:
    action: int = 0

    def act(self, observation: Any) -> int:
        del observation
        return int(self.action)


@dataclass
class InventoryHeuristicPolicy:
    threshold: float = 0.10

    def act(self, observation: Any) -> int:
        values = _flat_observation(observation)
        inventory = float(values[0]) if values.size else 0.0
        if inventory > self.threshold:
            return 4  # ask tight, bid wide: inventory-reducing for a long book
        if inventory < -self.threshold:
            return 5  # bid tight, ask wide: inventory-reducing for a short book
        return 0


@dataclass
class ASLikePolicy:
    inventory_threshold: float = 0.08
    volatility_threshold: float = 1.25

    def act(self, observation: Any) -> int:
        values = _flat_observation(observation)
        inventory = float(values[0]) if values.size > 0 else 0.0
        volatility = abs(float(values[2])) if values.size > 2 else 0.0
        time_fraction = float(values[7]) if values.size > 7 else 0.0
        if abs(inventory) > 0.75 and time_fraction > 0.70:
            return 1
        if inventory > self.inventory_threshold:
            return 6 if abs(inventory) > 0.35 else 4
        if inventory < -self.inventory_threshold:
            return 7 if abs(inventory) > 0.35 else 5
        return 2 if volatility > self.volatility_threshold else 0


class RandomPolicy:
    def __init__(self, seed: int = 0, include_liquidation: bool = False) -> None:
        self._rng = np.random.RandomState(int(seed))
        self._actions = np.array(
            tuple(range(9)) if include_liquidation else (0, 2, 3, 4, 5, 6, 7, 8),
            dtype=int,
        )

    def act(self, observation: Any) -> int:
        del observation
        return int(self._rng.choice(self._actions))
