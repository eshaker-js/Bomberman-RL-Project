"""The Agent Spectator with a DQN agent (Task 30). Pygame is not required.

A DQN run folder (``model.pt`` + ``config.json``, as ``rl.train_dqn`` writes
it) loads with the danger map, filter and trap it trained with, and a
spectator game on seed ``s`` is move for move the game ``rl.evaluate_agent``
plays on seed ``s`` with the same DQN policy (``rl.dqn.load_dqn_policy``,
which ``rl.eval_protocol`` uses). The network is untrained (seeded random
weights): the match is about the loop, not about playing well.

Needs numpy, gymnasium and torch; skipped with a clear reason otherwise.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import gymnasium  # noqa: F401
    import numpy as np  # noqa: F401
    import torch
except ImportError:  # pragma: no cover - depends on the machine
    torch = None

SKIP = "numpy/gymnasium/torch not installed; DQN spectator tests skipped"

if torch is not None:
    from game.environment import AGENT_ID
    from rl.bomberman_env import BombermanGymEnv, observation_shape
    from rl.config import EnvConfig
    from ui.spectator import SpectatorSession, load_agent


def make_dqn_run(folder: Path, danger_obs=True, action_mask="cautious", trap_bomb=False,
                 double_dqn=False, seed=0) -> Path:
    """A DQN run folder with an untrained, seeded ``model.pt`` and its ``config.json``."""
    from rl.dqn import QNetwork, save_model
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    network = QNetwork(observation_shape(EnvConfig(danger_obs=danger_obs)),
                       conv_channels=(8, 8, 8), features_dim=32, net_arch=(32,))
    save_model(folder / "model.pt", network, double_dqn=double_dqn, num_timesteps=0)
    env = {"danger_obs": danger_obs, "action_mask": action_mask, "trap_bomb": trap_bomb}
    (folder / "config.json").write_text(json.dumps({"env": env}), encoding="utf-8")
    return folder


def play_out(session) -> list:
    states = [session.cur]
    while not session.over:
        states.append(session.advance())
    return states


def reference_states(policy, opponents, seed: int, max_steps: int, danger_obs: bool) -> list:
    """One game played exactly as ``rl.evaluate_agent.evaluate_seeds`` plays it."""
    env = BombermanGymEnv(opponents, EnvConfig(max_steps=max_steps, danger_obs=danger_obs))
    obs, _ = env.reset(seed=seed)
    policy.reset()
    states, done = [env.state], False
    while not done:
        obs, _, terminated, truncated, _ = env.step(policy.act(obs, env.state))
        states.append(env.state)
        done = terminated or truncated
    return states


@unittest.skipIf(torch is None, SKIP)
class TestDQNAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.run_dir = make_dqn_run(cls.tmp / "dqn")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_loads_as_trained(self):
        agent = load_agent(self.run_dir)
        self.assertEqual((agent.danger_obs, agent.action_mask, agent.trap_bomb),
                         (True, "cautious", False))
        self.assertEqual((agent.algorithm, agent.short_name), ("DQN", "DQN"))
        self.assertEqual(type(agent.policy).__name__, "DQNPolicy")
        self.assertEqual(agent.policy.action_mask, "cautious")

    def test_double_dqn_and_trap_are_read_from_the_run(self):
        run = make_dqn_run(self.tmp / "double", trap_bomb=True, double_dqn=True)
        agent = load_agent(run)
        self.assertEqual((agent.algorithm, agent.short_name, agent.trap_bomb),
                         ("DoubleDQN", "DQN", True))
        self.assertTrue(agent.policy.trap_bomb)

    def test_same_game_as_the_evaluator(self):
        from rl.dqn import load_dqn_policy
        for opponents in ("rule", "noisy10"):
            for seed in (0, 1):
                with self.subTest(opponents=opponents, seed=seed):
                    session = SpectatorSession(load_agent(self.run_dir), opponents, seed,
                                               max_steps=80)
                    reference = load_dqn_policy(self.run_dir / "model.pt", "cautious", False)
                    self.assertEqual(play_out(session),
                                     reference_states(reference, opponents, seed, 80, True))

    def test_card_label_names_the_algorithm(self):
        session = SpectatorSession(load_agent(self.run_dir), "rule", 0)
        self.assertEqual(session.label(AGENT_ID), "DQN AGENT")

    def test_model_and_config_must_agree_on_the_danger_map(self):
        run = make_dqn_run(self.tmp / "mismatch", danger_obs=False)
        (run / "config.json").write_text(json.dumps({"env": {"danger_obs": True}}),
                                         encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            load_agent(run)

    def test_a_broken_model_file_is_refused(self):
        run = self.tmp / "broken"
        run.mkdir(exist_ok=True)
        (run / "model.pt").write_bytes(b"not a model")
        with self.assertRaises(ValueError):
            load_agent(run)


if __name__ == "__main__":
    unittest.main()
