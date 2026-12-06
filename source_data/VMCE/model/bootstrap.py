"""Runtime bootstrap for the vendored ABIDES stack.

The upstream package pins Gym 0.18, which is unavailable in some modern
Python environments.  The benchmark suite uses only Gym's Env base class,
Box/Discrete spaces, registry, and NumPy seeding.  If Gym is absent, this
module installs a narrow compatibility shim for those interfaces.  The shim
does not participate in ABIDES event scheduling, matching, order flow, or
accounting.
"""

from __future__ import annotations

import copy
import sys
import types
import _thread
import threading
from pathlib import Path
from typing import Any

import numpy as np


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_vendor_paths() -> None:
    root = repository_root()
    for path in (
        root / "src",
        root / "vendor" / "abides-core",
        root / "vendor" / "abides-markets",
        root / "vendor" / "abides-gym",
    ):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def _install_numpy_compatibility() -> None:
    # Vendored ABIDES was developed against NumPy 1.x.  These aliases are
    # benchmark-runtime compatibility only and do not change numeric values.
    aliases: dict[str, Any] = {
        "int": int,
        "float": float,
        "bool": bool,
        "object": object,
    }
    namespace = np.__dict__
    for name, value in aliases.items():
        if name not in namespace:
            setattr(np, name, value)


def _install_gym_shim() -> bool:
    try:
        __import__("gym")
        return False
    except ImportError:
        pass

    registry: dict[str, Any] = {}

    class Env:
        metadata: dict[str, Any] = {}

    class Space:
        pass

    class Discrete(Space):
        def __init__(self, n: int) -> None:
            self.n = int(n)

        def contains(self, value: Any) -> bool:
            try:
                integer = int(value)
            except Exception:
                return False
            return value == integer and 0 <= integer < self.n

    class Box(Space):
        def __init__(
            self,
            low: Any,
            high: Any,
            shape: tuple[int, ...] | None = None,
            dtype: Any = np.float32,
        ) -> None:
            self.dtype = dtype
            self.low = np.asarray(low, dtype=dtype)
            self.high = np.asarray(high, dtype=dtype)
            self.shape = tuple(shape) if shape is not None else tuple(self.low.shape)
            if self.low.shape != self.shape:
                self.low = np.broadcast_to(self.low, self.shape).astype(dtype, copy=True)
            if self.high.shape != self.shape:
                self.high = np.broadcast_to(self.high, self.shape).astype(dtype, copy=True)

        def contains(self, value: Any) -> bool:
            try:
                array = np.asarray(value, dtype=self.dtype)
            except Exception:
                return False
            return bool(
                array.shape == self.shape
                and np.all(np.isfinite(array))
                and np.all(array >= self.low)
                and np.all(array <= self.high)
            )

    def register(id: str, entry_point: Any, **_kwargs: Any) -> None:
        registry[str(id)] = entry_point

    def np_random(seed: int | None = None):
        if seed is None:
            seed = int(np.random.SeedSequence().entropy) % (2**32)
        integer_seed = int(seed)
        return np.random.RandomState(integer_seed), integer_seed

    gym = types.ModuleType("gym")
    gym.Env = Env
    gym.Space = Space
    gym.spaces = types.SimpleNamespace(Discrete=Discrete, Box=Box)
    gym.register = register
    gym.envs = types.SimpleNamespace(registry=registry)

    envs = types.ModuleType("gym.envs")
    envs.registry = registry
    registration = types.ModuleType("gym.envs.registration")
    registration.register = register
    utils = types.ModuleType("gym.utils")
    seeding = types.ModuleType("gym.utils.seeding")
    seeding.np_random = np_random
    utils.seeding = seeding

    sys.modules.update(
        {
            "gym": gym,
            "gym.envs": envs,
            "gym.envs.registration": registration,
            "gym.utils": utils,
            "gym.utils.seeding": seeding,
        }
    )
    return True


def enable_exact_deepcopy() -> None:
    """Allow exact in-memory checkpoints of the live Python ABIDES runtime.

    Module and logging-lock objects are immutable/shared runtime services.  They
    are memoized rather than copied, while the mutable market, agent, kernel,
    oracle, queue, and random-state objects are deep-copied.
    """

    copy._deepcopy_dispatch[types.ModuleType] = lambda value, memo: value
    copy._deepcopy_dispatch[_thread.LockType] = lambda value, memo: value
    copy._deepcopy_dispatch[type(threading.RLock())] = lambda value, memo: value
    # Gym 0.23's RandomNumberGenerator.__reduce__ passes a BitGenerator
    # instance where NumPy 2 expects its string name.  This made checkpoint
    # construction fail on modern hosts even though the RNG state itself is
    # perfectly cloneable.  Register an exact state-preserving copier instead
    # of relying on that incompatible pickle implementation.
    try:
        from gym.utils.seeding import RandomNumberGenerator

        def _deepcopy_gym_rng(value: Any, memo: dict[int, Any]) -> Any:
            bit_generator = type(value.bit_generator)()
            bit_generator.state = copy.deepcopy(value.bit_generator.state, memo)
            clone = type(value)(bit_generator)
            memo[id(value)] = clone
            return clone

        copy._deepcopy_dispatch[RandomNumberGenerator] = _deepcopy_gym_rng
    except (ImportError, AttributeError):
        pass


def bootstrap() -> dict[str, Any]:
    _add_vendor_paths()
    _install_numpy_compatibility()
    gym_shim = _install_gym_shim()
    enable_exact_deepcopy()
    return {
        # Runtime code uses repository_root() directly. Public provenance uses
        # a stable placeholder so artifacts never expose a contributor's home
        # directory or CI workspace.
        "repository_root": "${REPOSITORY_ROOT}",
        "gym_shim_used": bool(gym_shim),
        "python_version": sys.version,
        "numpy_version": np.__version__,
    }
