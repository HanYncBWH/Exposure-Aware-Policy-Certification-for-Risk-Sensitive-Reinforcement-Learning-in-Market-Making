"""Small deterministic PyTorch networks used by the AI/RL benchmark."""

from __future__ import annotations

import hashlib
import io
import random
from typing import Iterable

import numpy as np
import torch
from torch import nn


def set_global_seed(seed: int, *, deterministic: bool = True) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)


def flatten_observation(observation) -> np.ndarray:
    values = np.asarray(observation, dtype=np.float32).reshape(-1)
    if values.size < 8:
        raise ValueError("ABIDES-FKMM observation has fewer than eight declared features")
    return values


def transform_observation(observation) -> np.ndarray:
    """Bound simulator features without fitting statistics on test data.

    Inventory, queue imbalance, depth, and time are already normalized. Spread,
    volatility, and tick returns can be heavy-tailed, so a fixed asinh transform
    is used.  The mapping is deterministic and shared by every policy.
    """

    x = flatten_observation(observation).astype(np.float32, copy=True)
    output = x.copy()
    output[0] = np.clip(x[0], -2.0, 2.0)
    output[1] = np.arcsinh(x[1] / 4.0)
    output[2] = np.arcsinh(x[2] / 4.0)
    output[3] = np.clip(x[3], 0.0, 1.0)
    output[4] = np.arcsinh(x[4] / 10.0)
    output[5:8] = np.clip(x[5:8], 0.0, 1.0)
    if output.size > 8:
        output[8:] = np.arcsinh(x[8:] / 10.0)
    if not np.all(np.isfinite(output)):
        raise ValueError("transformed observation contains non-finite values")
    return output.astype(np.float32, copy=False)


class MLPQNetwork(nn.Module):
    def __init__(self, input_dim: int, action_count: int, hidden: Iterable[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = int(input_dim)
        for next_width in hidden:
            layers.extend([nn.Linear(width, int(next_width)), nn.ReLU()])
            width = int(next_width)
        layers.append(nn.Linear(width, int(action_count)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MeanVarianceNetwork(nn.Module):
    """Shared trunk with mean and positive-variance heads for SimpleSPERL."""

    def __init__(self, input_dim: int, action_count: int, hidden: Iterable[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = int(input_dim)
        for next_width in hidden:
            layers.extend([nn.Linear(width, int(next_width)), nn.ReLU()])
            width = int(next_width)
        self.trunk = nn.Sequential(*layers)
        self.mean_head = nn.Linear(width, int(action_count))
        self.log_variance_head = nn.Linear(width, int(action_count))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(x)
        mean = self.mean_head(features)
        variance = torch.nn.functional.softplus(self.log_variance_head(features)) + 1.0e-6
        return mean, variance


def module_sha256(module: nn.Module) -> str:
    buffer = io.BytesIO()
    torch.save(
        {key: value.detach().cpu() for key, value in module.state_dict().items()},
        buffer,
        _use_new_zipfile_serialization=True,
    )
    return hashlib.sha256(buffer.getvalue()).hexdigest()
