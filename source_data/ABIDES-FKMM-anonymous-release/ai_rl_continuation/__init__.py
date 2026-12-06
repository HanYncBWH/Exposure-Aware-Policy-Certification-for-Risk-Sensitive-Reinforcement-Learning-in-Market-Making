"""Continuation-assisted AI/RL utilities for ABIDES-FKMM.

The package is intentionally separate from the simulator and its systems
benchmark.  It consumes the same executable action, accounting, and
continuation contracts without modifying the ABIDES transition mechanism.
"""

from .config import AIRLConfig, MARKET_PROFILES, make_profile_config
from .ddqn import DDQNAgent, DDQNPolicy, train_online_ddqn, train_offline_ddqn
from .simple_sperl import SimpleSPERLCritic, SimpleSPERLPolicy, train_simple_sperl

__all__ = [
    "AIRLConfig",
    "MARKET_PROFILES",
    "make_profile_config",
    "DDQNAgent",
    "DDQNPolicy",
    "train_online_ddqn",
    "train_offline_ddqn",
    "SimpleSPERLCritic",
    "SimpleSPERLPolicy",
    "train_simple_sperl",
]
