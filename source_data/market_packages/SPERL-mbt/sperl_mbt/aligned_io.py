from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .aligned_config import AlignedExperimentConfig
from .aligned_model import AlignedCriticBundle
from .aligned_training import AlignedCheckpoint


def unit_name(horizon, gamma, method, policy_seed):
    return f"h{horizon}__g{float(gamma)}".replace(".", "p") + f"__{method}__p{policy_seed:02d}"


class AlignedResultWriter:
    def __init__(self, root: Path, cache_root: Path | None = None):
        self.root = root.resolve()
        self.checkpoints = self.root / "checkpoints"
        self.validation = self.root / "validation"
        self.units = (
            cache_root.resolve() if cache_root is not None else self.root / "units"
        )
        for path in (self.root, self.checkpoints, self.validation, self.units):
            path.mkdir(parents=True, exist_ok=True)

    def paths(self, horizon, gamma, method, policy_seed):
        name = unit_name(horizon, gamma, method, policy_seed)
        return self.checkpoints / f"{name}.npz", self.validation / f"{name}.npz", self.units / f"{name}.json"

    def write_checkpoints(self, horizon, gamma, method, policy_seed, checkpoints):
        path, _, _ = self.paths(horizon, gamma, method, policy_seed)
        np.savez_compressed(
            path,
            iteration=np.asarray([x.iteration for x in checkpoints], dtype=np.int64),
            theta=np.stack([x.theta for x in checkpoints]),
            f_coefficients=np.stack([x.critic.f_coefficients for x in checkpoints]),
            g_coefficients=np.stack([x.critic.g_coefficients for x in checkpoints]),
            policy_signature=np.asarray([x.policy_signature for x in checkpoints]),
            actor_update_norm=np.asarray([x.actor_update_norm for x in checkpoints]),
            projection_loss=np.asarray([x.projection_loss for x in checkpoints]),
            critic_coefficient_maximum=np.asarray([x.critic_coefficient_maximum for x in checkpoints]),
            td_residual_p50=np.asarray([x.td_residual_p50 for x in checkpoints]),
            td_residual_p95=np.asarray([x.td_residual_p95 for x in checkpoints]),
            td_residual_max=np.asarray([x.td_residual_max for x in checkpoints]),
            executable_residual_p95=np.asarray([x.executable_residual_p95 for x in checkpoints]),
            local_residual_p95=np.asarray([x.local_residual_p95 for x in checkpoints]),
            nan_inf_count=np.asarray([x.nan_inf_count for x in checkpoints]),
            action_support_violation_count=np.asarray([x.action_support_violation_count for x in checkpoints]),
            lifecycle_violation_count=np.asarray([x.lifecycle_violation_count for x in checkpoints]),
        )
        return path

    def load_checkpoints(self, horizon, gamma, method, policy_seed, config: AlignedExperimentConfig):
        path, _, _ = self.paths(horizon, gamma, method, policy_seed)
        output = []
        with np.load(path, allow_pickle=False) as data:
            for i, iteration in enumerate(data["iteration"]):
                critic = AlignedCriticBundle(data["f_coefficients"][i], data["g_coefficients"][i], horizon, config)
                output.append(
                    AlignedCheckpoint(
                        iteration=int(iteration), theta=data["theta"][i], critic=critic,
                        policy_signature=str(data["policy_signature"][i]),
                        actor_update_norm=float(data["actor_update_norm"][i]),
                        projection_loss=float(data["projection_loss"][i]),
                        critic_coefficient_maximum=float(data["critic_coefficient_maximum"][i]),
                        td_residual_p50=float(data["td_residual_p50"][i]),
                        td_residual_p95=float(data["td_residual_p95"][i]),
                        td_residual_max=float(data["td_residual_max"][i]),
                        executable_residual_p95=float(data["executable_residual_p95"][i]),
                        local_residual_p95=float(data["local_residual_p95"][i]),
                        nan_inf_count=int(data["nan_inf_count"][i]),
                        action_support_violation_count=int(data["action_support_violation_count"][i]),
                        lifecycle_violation_count=int(data["lifecycle_violation_count"][i]),
                    )
                )
        return output

    def write_validation(
        self,
        horizon,
        gamma,
        method,
        policy_seed,
        outcomes,
        objective_statistics,
        signatures,
        market_signatures,
    ):
        _, path, _ = self.paths(horizon, gamma, method, policy_seed)
        np.savez_compressed(
            path,
            iteration=np.arange(outcomes.shape[0], dtype=np.int64),
            terminal_outcome=np.asarray(outcomes, dtype=np.float64),
            objective_statistic=np.asarray(objective_statistics, dtype=np.float64),
            effective_action_signature=np.asarray(signatures),
            market_action_signature=np.asarray(market_signatures),
        )
        return path

    def write_unit(self, horizon, gamma, method, policy_seed, payload):
        _, _, path = self.paths(horizon, gamma, method, policy_seed)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def read_unit(self, horizon, gamma, method, policy_seed):
        _, _, path = self.paths(horizon, gamma, method, policy_seed)
        return json.loads(path.read_text(encoding="utf-8"))

    def write_csv(self, name, rows):
        path = self.root / name
        pd.DataFrame.from_records(rows).to_csv(path, index=False, lineterminator="\n")
        return path
