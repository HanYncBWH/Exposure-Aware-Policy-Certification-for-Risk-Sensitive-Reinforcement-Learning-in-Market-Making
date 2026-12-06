from __future__ import annotations

import hashlib
import json
import math
import operator
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence


CANONICAL_ACTION_COUNT = 9
_NON_NEUTRAL_PATH_TERMS = (
    "not_official",
    "not-official",
    "bundle_",
    "surrogate",
    "backward",
    "reconstructed",
    "manual",
)
_VERSION_PATH_TOKEN = re.compile(r"(?:^|[_.-])v[0-9]+(?:[_.-]|$)", re.IGNORECASE)


def validate_neutral_relative_path(
    value: str | Path,
    field_name: str,
    *,
    single_component: bool = False,
) -> Path:
    """Validate an output path without allowing provenance-like labels."""

    text = str(value).strip()
    path = Path(text)
    if (
        not text
        or not path.parts
        or path.is_absolute()
        or bool(path.drive)
        or any(part in {"", ".", ".."} for part in path.parts)
        or (single_component and len(path.parts) != 1)
    ):
        raise ValueError(f"{field_name} must be a neutral relative path")
    normalized = path.as_posix()
    lowered = normalized.lower()
    if any(term in lowered for term in _NON_NEUTRAL_PATH_TERMS):
        raise ValueError(f"{field_name} contains a non-neutral provenance label")
    if any(_VERSION_PATH_TOKEN.search(part) for part in path.parts):
        raise ValueError(f"{field_name} contains a version-style name")
    if "trade" in lowered and ("best" in lowered or "worst" in lowered):
        raise ValueError(f"{field_name} may not create best/worst trade rankings")
    return path


def exact_integer(
    value: Any,
    field_name: str,
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    """Normalize an integer field without truncating fractional values."""

    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an exact integer")
    if isinstance(value, (str, Decimal)):
        text = value.strip() if isinstance(value, str) else str(value)
        if not text:
            raise ValueError(f"{field_name} must be an exact integer")
        try:
            decimal_value = Decimal(text)
        except InvalidOperation as exc:
            raise ValueError(f"{field_name} must be an exact integer") from exc
        if not decimal_value.is_finite() or decimal_value != decimal_value.to_integral_value():
            raise ValueError(f"{field_name} must be an exact integer")
        normalized = int(decimal_value)
    else:
        normalized = None
    if hasattr(value, "item") and not isinstance(value, (str, bytes, Decimal)):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if normalized is None:
        try:
            normalized = operator.index(value)
        except (TypeError, ValueError) as exc:
            if not isinstance(value, float):
                raise ValueError(f"{field_name} must be an exact integer") from exc
            numeric = value
            if not math.isfinite(numeric) or not numeric.is_integer():
                raise ValueError(f"{field_name} must be an exact integer")
            normalized = int(numeric)
    normalized = int(normalized)
    if minimum is not None and normalized < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{field_name} must be at most {maximum}")
    return normalized


def canonical_action_id(value: Any, field_name: str) -> int:
    return exact_integer(
        value,
        field_name,
        minimum=0,
        maximum=CANONICAL_ACTION_COUNT - 1,
    )


def _canonical(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Trace values must be finite or explicitly unavailable")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if hasattr(value, "tolist"):
        return _canonical(value.tolist())
    if hasattr(value, "to_dict"):
        return _canonical(value.to_dict())
    if hasattr(value, "__dict__"):
        return _canonical(vars(value))
    raise TypeError(f"Unsupported trace value type: {type(value)!r}")


def canonical_json(value: Any) -> str:
    return json.dumps(
        _canonical(value),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def canonical_action_mapping_payload(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return the final environment-action fields bound by action_mapping_fk."""

    def required(*names: str) -> Any:
        for name in names:
            if name in value and value[name] is not None:
                return value[name]
        raise ValueError(f"Action mapping is missing required field: {names[0]}")

    discretized = canonical_action_id(
        required("discretized_action_id"), "discretized_action_id"
    )
    executable = canonical_action_id(
        required(
            "executable_action_id",
            "environment_executable_action_id",
            "ledger_action_id",
            "action_id",
        ),
        "executable_action_id",
    )
    return {
        "run_id": str(required("run_id")),
        "decision_index": exact_integer(
            required("decision_index", "t"), "decision_index", minimum=0
        ),
        "requested_action_id": canonical_action_id(
            value.get("requested_action_id", discretized), "requested_action_id"
        ),
        "discretized_action_id": discretized,
        "projected_action_id": canonical_action_id(
            required("projected_action_id"), "projected_action_id"
        ),
        "executable_action_id": executable,
        "environment_canonical_action_id": canonical_action_id(
            value.get("environment_canonical_action_id", executable),
            "environment_canonical_action_id",
        ),
        "projection_override": bool(value.get("projection_override", False)),
        "projection_reason": str(value.get("projection_reason", "")),
        "mapping_override": bool(value.get("mapping_override", False)),
        "mapping_reason": str(value.get("mapping_reason", "")),
        "policy_signature": str(value.get("policy_signature", "")),
    }


def canonical_action_mapping_hash(value: Mapping[str, Any]) -> str:
    return canonical_hash(canonical_action_mapping_payload(value))


def canonical_tensor_action_payload(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return the policy tensor fields bound by ``tensor_action_fk``."""

    def required(*names: str) -> Any:
        for name in names:
            if name in value and value[name] is not None:
                return value[name]
        raise ValueError(f"Tensor action linkage is missing required field: {names[0]}")

    def decoded_tensor(*names: str) -> tuple[float, ...]:
        raw = required(*names)
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Tensor action linkage contains invalid JSON: {names[0]}"
                ) from exc
        result = tensor_values(raw)
        if not result:
            raise ValueError(
                f"Tensor action linkage requires a non-empty tensor: {names[0]}"
            )
        return result

    run_id = str(required("run_id")).strip()
    policy_signature = str(required("policy_signature")).strip()
    if not run_id or not policy_signature:
        raise ValueError("Tensor action linkage requires run and policy identities")
    decision_index = exact_integer(
        required("decision_index", "t"), "Tensor action decision_index", minimum=0
    )
    return {
        "run_id": run_id,
        "decision_index": decision_index,
        "policy_signature": policy_signature,
        "actor_input_tensor": decoded_tensor("actor_input_tensor", "actor_input"),
        "raw_tensor_output": decoded_tensor("raw_tensor_output", "raw_output"),
    }


def canonical_tensor_action_hash(value: Mapping[str, Any]) -> str:
    return canonical_hash(canonical_tensor_action_payload(value))


def tensor_values(value: Any) -> Optional[tuple[float, ...]]:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "reshape"):
        value = value.reshape(-1)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        value = [value]
    result = tuple(float(item) for item in value)
    if any(not math.isfinite(item) for item in result):
        raise ValueError("Tensor trace contains NaN or Inf")
    return result


@dataclass(frozen=True)
class RunContext:
    method: str
    gamma: float
    policy_seed: int
    scenario_seed: int
    horizon: int
    policy_signature: str
    episode_index: int = 0
    symbol: str = "ABM"
    unit_id: str = ""
    run_id: str = ""
    execution_id: str = ""
    policy_metadata: Mapping[str, Any] = field(default_factory=dict)
    scenario_settings: Mapping[str, Any] = field(default_factory=dict)
    runtime_settings: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.method).strip():
            raise ValueError("method must be non-empty")
        if not str(self.policy_signature).strip():
            raise ValueError("policy_signature must be non-empty")
        if not str(self.symbol).strip():
            raise ValueError("symbol must be non-empty")
        gamma = float(self.gamma)
        if not math.isfinite(gamma) or gamma < 0.0:
            raise ValueError("gamma must be finite and non-negative")
        object.__setattr__(self, "gamma", gamma)
        integer_fields = (
            ("policy_seed", 0, None),
            ("scenario_seed", 0, 2**32 - 1),
            ("horizon", 1, None),
            ("episode_index", 0, None),
        )
        for name, minimum, maximum in integer_fields:
            normalized = exact_integer(
                getattr(self, name),
                name,
                minimum=minimum,
                maximum=maximum,
            )
            object.__setattr__(self, name, normalized)
        canonical_json(self.policy_metadata)
        canonical_json(self.scenario_settings)
        canonical_json(self.runtime_settings)

    def resolved(self) -> "RunContext":
        unit_id = self.unit_id or canonical_hash(
            {
                "method": self.method,
                "gamma": self.gamma,
                "policy_seed": self.policy_seed,
                "policy_signature": self.policy_signature,
                "horizon": self.horizon,
            }
        )[:24]
        run_id = self.run_id or canonical_hash(
            {
                "unit_id": unit_id,
                "scenario_seed": self.scenario_seed,
                "episode_index": self.episode_index,
                "horizon": self.horizon,
            }
        )[:24]
        execution_id = self.execution_id or canonical_hash(
            {
                "run_id": run_id,
                "scenario_settings": self.scenario_settings,
                "runtime_settings": self.runtime_settings,
            }
        )
        return RunContext(
            **{
                **asdict(self),
                "unit_id": unit_id,
                "run_id": run_id,
                "execution_id": execution_id,
            }
        )


@dataclass(frozen=True)
class PolicyDecision:
    action_id: int
    actor_input_tensor: Optional[tuple[float, ...]] = None
    raw_tensor_output: Optional[tuple[float, ...]] = None
    policy_actor_output: Optional[tuple[float, ...]] = None
    raw_actor_action: Any = None
    requested_action_id: Optional[int] = None
    discretized_action_id: Optional[int] = None
    projected_action_id: Optional[int] = None
    projection_override: bool = False
    projection_reason: str = ""
    mapping_override: bool = False
    mapping_reason: str = ""
    actor_kind: str = "generic"
    actor_parameter_signature: str = ""
    actor_config_hash: str = ""
    tensor_schema_id: str = ""
    tensor_kind: str = ""
    policy_signature: str = ""
    critic_model_signature: str = ""
    policy_visited_executable_residual: Optional[float] = None
    policy_visited_local_residual: Optional[float] = None

    def __post_init__(self) -> None:
        for name in (
            "action_id",
            "requested_action_id",
            "discretized_action_id",
            "projected_action_id",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            normalized = canonical_action_id(value, name)
            object.__setattr__(self, name, normalized)
        for name in (
            "policy_visited_executable_residual",
            "policy_visited_local_residual",
        ):
            value = getattr(self, name)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite or None")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PolicyDecision":
        payload = dict(value)
        for name in (
            "actor_input_tensor",
            "raw_tensor_output",
            "policy_actor_output",
        ):
            payload[name] = tensor_values(payload.get(name))
        return cls(**payload)

    def to_environment_context(self) -> dict[str, Any]:
        projected = self.action_id if self.projected_action_id is None else self.projected_action_id
        discretized = projected if self.discretized_action_id is None else self.discretized_action_id
        requested = discretized if self.requested_action_id is None else self.requested_action_id
        return {
            **asdict(self),
            "requested_action_id": int(requested),
            "discretized_action_id": int(discretized),
            "projected_action_id": int(projected),
            # The canonical FK also binds run_id and decision_index, which are
            # supplied by TraceRunner/environment rather than PolicyDecision.
            "tensor_action_fk": None,
        }


class PolicyAdapter(Protocol):
    @property
    def policy_metadata(self) -> Mapping[str, Any]: ...

    def decide(self, observation: Any, *, step: int, run: RunContext) -> PolicyDecision: ...


class CallablePolicyAdapter:
    """Model-neutral adapter for discrete, analytic, or neural policies."""

    def __init__(
        self,
        decision_function: Callable[[Any], Any],
        *,
        actor_kind: str = "generic",
        policy_signature: str = "",
        action_count: Optional[int] = CANONICAL_ACTION_COUNT,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self._decision_function = decision_function
        self._actor_kind = str(actor_kind)
        self._policy_signature = str(policy_signature)
        if action_count is None:
            self._action_count = CANONICAL_ACTION_COUNT
        else:
            normalized_count = exact_integer(
                action_count,
                "action_count",
                minimum=1,
                maximum=CANONICAL_ACTION_COUNT,
            )
            self._action_count = normalized_count
        self._metadata = dict(metadata or {})

    @property
    def policy_metadata(self) -> Mapping[str, Any]:
        return dict(self._metadata)

    def decide(self, observation: Any, *, step: int, run: RunContext) -> PolicyDecision:
        del step
        result = self._decision_function(observation)
        if isinstance(result, PolicyDecision):
            decision = result
            if not 0 <= decision.action_id < self._action_count:
                raise ValueError("Policy returned an action outside its categorical action set")
            return decision
        if isinstance(result, Mapping):
            payload = dict(result)
            payload.setdefault("actor_kind", self._actor_kind)
            payload.setdefault("policy_signature", self._policy_signature or run.policy_signature)
            decision = PolicyDecision.from_mapping(payload)
            if not 0 <= decision.action_id < self._action_count:
                raise ValueError("Policy returned an action outside its categorical action set")
            return decision
        action_id = canonical_action_id(result, "Policy action")
        if not 0 <= action_id < self._action_count:
            raise ValueError("Policy returned an action outside its categorical action set")
        return PolicyDecision(
            action_id=action_id,
            raw_actor_action=action_id,
            actor_kind=self._actor_kind,
            policy_signature=self._policy_signature or run.policy_signature,
        )


class SperlPolicyAdapter(CallablePolicyAdapter):
    """Validates the three-output SPERL decision contract without importing a trainer."""

    def decide(self, observation: Any, *, step: int, run: RunContext) -> PolicyDecision:
        decision = super().decide(observation, step=step, run=run)
        if decision.raw_tensor_output is None or len(decision.raw_tensor_output) != 3:
            raise ValueError("SPERL decisions must expose the three raw actor outputs")
        if not decision.policy_signature:
            raise ValueError("SPERL decisions must carry the selected policy signature")
        return decision


@dataclass(frozen=True)
class FrozenEvaluationAudit:
    actor_hash_before: str
    actor_hash_after: str
    critic_hash_before: str
    critic_hash_after: str
    optimizer_hash_before: str
    optimizer_hash_after: str
    replay_hash_before: str
    replay_hash_after: str
    selector_hash_before: str
    selector_hash_after: str
    actor_update_count: int = 0
    critic_update_count: int = 0
    optimizer_step_count: int = 0
    replay_update_count: int = 0
    selector_update_count: int = 0

    def validate(self) -> None:
        pairs = (
            (self.actor_hash_before, self.actor_hash_after, "actor"),
            (self.critic_hash_before, self.critic_hash_after, "critic"),
            (self.optimizer_hash_before, self.optimizer_hash_after, "optimizer"),
            (self.replay_hash_before, self.replay_hash_after, "replay"),
            (self.selector_hash_before, self.selector_hash_after, "selector"),
        )
        for before, after, name in pairs:
            if not str(before).strip() or not str(after).strip():
                raise ValueError(f"Frozen {name} audit requires non-empty state hashes")
            if before != after:
                raise ValueError(f"Test evaluation changed frozen {name} state")
        counts = (
            self.actor_update_count,
            self.critic_update_count,
            self.optimizer_step_count,
            self.replay_update_count,
            self.selector_update_count,
        )
        try:
            normalized_counts = tuple(
                exact_integer(count, "Frozen evaluation update counter", minimum=0)
                for count in counts
            )
        except ValueError as exc:
            raise ValueError(
                "Frozen evaluation update counters must be non-negative integers"
            ) from exc
        if any(
            count != 0
            for count in normalized_counts
        ):
            raise ValueError("Test evaluation must not update train or selector state")


class ExperimentArtifactProvider(Protocol):
    def artifact_paths(self) -> Sequence[str]: ...

    def materialize(self, output_directory: Path) -> None: ...
