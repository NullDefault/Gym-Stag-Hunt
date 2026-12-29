import unittest

from gym import Env


class GymEnvironmentTests(unittest.TestCase):
    def test_markov_environments_load(self):
        # Gym 0.25 uses a custom Env metaclass that conflicts with ABCMeta.
        from gym_stag_hunt.envs import EscalationEnv, HarvestEnv, HuntEnv

        for env_class in (EscalationEnv, HarvestEnv, HuntEnv):
            with self.subTest(env=env_class.__name__):
                env = env_class(obs_type="coords")
                try:
                    self.assertIsInstance(env, Env)
                    self.assertIsNotNone(env.reset())
                finally:
                    env.close()
