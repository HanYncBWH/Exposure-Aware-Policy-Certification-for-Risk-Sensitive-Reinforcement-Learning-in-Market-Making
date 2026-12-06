from gym.envs.registration import register as _gym_register

try:
    from ray.tune.registry import register_env as _ray_register_env
except ImportError:  # Direct Gym evaluation does not require Ray/RLlib.
    _ray_register_env = None

from .envs import *


# REGISTER ENVS FOR GYM USE

_gym_register(
    id="markets-daily_investor-v0",
    entry_point=SubGymMarketsDailyInvestorEnv_v0,
)

_gym_register(
    id="markets-execution-v0",
    entry_point=SubGymMarketsExecutionEnv_v0,
)


# REGISTER ENVS FOR RAY/RLLIB USE

if _ray_register_env is not None:
    _ray_register_env(
        "markets-daily_investor-v0",
        lambda config: SubGymMarketsDailyInvestorEnv_v0(**config),
    )

    _ray_register_env(
        "markets-execution-v0",
        lambda config: SubGymMarketsExecutionEnv_v0(**config),
    )
