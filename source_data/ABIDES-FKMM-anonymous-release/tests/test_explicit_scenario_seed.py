import unittest
from unittest.mock import patch

from abides_gym.envs import core_environment as core_module
from abides_gym.envs.core_environment import AbidesGymCoreEnv


class _SeedEnvironment(AbidesGymCoreEnv):
    def raw_state_to_state(self, raw_state):
        return raw_state

    def raw_state_to_reward(self, raw_state):
        del raw_state
        return 0.0

    def raw_state_to_done(self, raw_state):
        del raw_state
        return False

    def raw_state_to_update_reward(self, raw_state):
        del raw_state
        return 0.0

    def raw_state_to_info(self, raw_state):
        del raw_state
        return {}

    def seed(self, seed=None):
        self.seed_calls.append(seed)
        return [seed]


class _GymAgent:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class _Kernel:
    last = None

    def __init__(self, random_state, **kwargs):
        self.random_state = random_state
        self.kwargs = kwargs
        self.initialized = False
        _Kernel.last = self

    def initialize(self):
        self.initialized = True

    def runner(self):
        return {"result": {"observation": "initial"}}


class ExplicitScenarioSeedTests(unittest.TestCase):
    def test_core_reset_uses_the_supplied_seed_without_an_rng_redraw(self):
        environment = object.__new__(_SeedEnvironment)
        environment.seed_calls = []
        environment.background_config_pair = [
            lambda **kwargs: {
                "agents": [],
                "start_time": 0,
                "stop_time": 1,
                "agent_latency_model": None,
                "default_computation_delay": 0,
                "custom_properties": {"configured_seed": kwargs["seed"]},
            },
            {},
        ]
        environment.extra_background_config_kvargs = {"seed": 999}
        environment.gymAgentConstructor = _GymAgent
        environment.first_interval = 0
        environment.wakeup_interval_generator = object()
        environment.state_buffer_length = 1
        environment.extra_gym_agent_kvargs = {}

        def add_agents(config, agents):
            return {**config, "agents": [*config["agents"], *agents]}

        with patch.object(core_module, "Kernel", _Kernel), patch.object(
            core_module, "config_add_agents", add_agents
        ):
            state = environment.reset(seed=358)

        self.assertEqual(state, {"observation": "initial"})
        self.assertEqual(environment.seed_calls, [358])
        self.assertEqual(environment.simulator_seed, 358)
        self.assertEqual(
            environment.background_config_pair[1]["seed"], 358
        )
        self.assertEqual(
            _Kernel.last.kwargs["custom_properties"]["configured_seed"], 358
        )
        self.assertEqual(_Kernel.last.random_state.get_state()[1][0], 358)
        self.assertTrue(_Kernel.last.initialized)


if __name__ == "__main__":
    unittest.main()
