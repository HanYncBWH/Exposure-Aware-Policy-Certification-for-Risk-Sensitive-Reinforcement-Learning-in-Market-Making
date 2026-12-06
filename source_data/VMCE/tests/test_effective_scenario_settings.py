import unittest

from abides_fkmm import MarketMakingEnvironment


class _CapturedBuild(RuntimeError):
    pass


class EffectiveScenarioSettingTests(unittest.TestCase):
    def test_reported_background_settings_are_the_values_passed_at_reset(self):
        environment = MarketMakingEnvironment(
            background_config="rmsc03",
            background_config_extra_kvargs={
                "book_logging": True,
                "exchange_log_orders": True,
                "log_orders": False,
                "execution_agents": False,
            },
        )
        captured = {}

        def capture_build(**kwargs):
            captured.update(kwargs)
            raise _CapturedBuild

        environment.background_config_pair = (
            capture_build,
            dict(environment.background_config_pair[1]),
        )
        with self.assertRaises(_CapturedBuild):
            environment.reset(seed=358)

        reported = environment.trace_scenario_settings()[
            "background_config_extra_kvargs"
        ]
        for key, value in reported.items():
            self.assertEqual(captured[key], value)
        self.assertIs(captured["book_logging"], True)
        self.assertIs(captured["exchange_log_orders"], True)
        self.assertIs(captured["log_orders"], False)
        self.assertEqual(captured["seed"], 358)
        self.assertNotIn("seed", reported)


if __name__ == "__main__":
    unittest.main()
