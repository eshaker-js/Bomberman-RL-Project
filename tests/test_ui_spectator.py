"""Headless checks for the agent spectator's game (ui/spectator.py). Pygame is not required.

The key check: a spectator game on seed ``s`` is move for move the game
``rl.evaluate_agent`` plays on seed ``s`` with the same agent. Also: restart
and new games, the timeout at ``max_steps``, the card labels (a mixed table
by seat), loading a real run folder (a tiny PPO run with the danger map and
the safety filter, trained here in a few steps) and refusing bad folders,
and that the spectator module loads neither pygame nor torch.

Needs numpy, gymnasium, torch, stable-baselines3 and sb3-contrib for the
tests with a real model; the others only need numpy and gymnasium.
"""

import contextlib
import io
import json
import subprocess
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
except ImportError:  # pragma: no cover - depends on the machine
    gymnasium = None

try:
    import sb3_contrib  # noqa: F401
    import stable_baselines3  # noqa: F401
    import torch
except ImportError:  # pragma: no cover - depends on the machine
    torch = None

NO_GYM = "numpy/gymnasium not installed; test skipped"
NO_TORCH = "torch/stable-baselines3/sb3-contrib not installed; test skipped"

if gymnasium is not None:
    from game.environment import AGENT_ID, NPC_IDS
    from rl.bomberman_env import BombermanGymEnv, table_seats
    from rl.config import EnvConfig
    from rl.evaluate_agent import evaluate_seeds
    from ui.spectator import Agent, SpectatorSession, load_agent, opponent_names

TINY = {"n_envs": 2, "n_steps": 64, "batch_size": 32, "n_epochs": 2,
        "features_dim": 32, "conv_channels": [8, 8, 8], "env": {"max_steps": 40},
        "total_timesteps": 128}
FILTER = {**TINY, "env": {"max_steps": 40, "danger_obs": True, "action_mask": "cautious"}}
TABLE = ["rule", "noisy10", "noisy10"]


class FirstAllowed:
    """A stand-in policy: a fixed, state-dependent action, no model.

    Bombs every 7th tick and otherwise walks in a cycle, so games end in
    every way. ``resets`` counts ``reset()`` calls.
    """

    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def act(self, obs, state: dict) -> int:
        if state["steps"] % 7 == 6:
            return 5
        return (state["steps"] // 3) % 4


class Recorder:
    """Wraps a policy and records every (step, action) it chose."""

    def __init__(self, policy) -> None:
        self.policy, self.moves = policy, []

    def reset(self) -> None:
        self.policy.reset()

    def act(self, obs, state):
        action = self.policy.act(obs, state)
        self.moves.append((state["steps"], action))
        return action


def stub_agent(policy=None, danger_obs=False) -> "Agent":
    return Agent(Path("stub"), policy or FirstAllowed(), danger_obs, "off", False)


def play_out(session) -> list:
    """Advance ``session`` to the end; return every state from the start."""
    states = [session.cur]
    while not session.over:
        states.append(session.advance())
    return states


def reference_states(policy, opponents, seed: int, max_steps: int, danger_obs=False) -> list:
    """States of one game played exactly as ``rl.evaluate_agent.evaluate_seeds`` plays it."""
    env = BombermanGymEnv(opponents, EnvConfig(max_steps=max_steps, danger_obs=danger_obs))
    obs, _ = env.reset(seed=seed)
    policy.reset()
    states, done = [env.state], False
    while not done:
        obs, _, terminated, truncated, _ = env.step(policy.act(obs, env.state))
        states.append(env.state)
        done = terminated or truncated
    return states


@unittest.skipIf(gymnasium is None, NO_GYM)
class TestSpectatorSession(unittest.TestCase):
    def test_same_game_as_the_evaluator(self):
        for opponents in ("rule", "random", TABLE):
            for seed in (0, 3):
                with self.subTest(opponents=opponents, seed=seed):
                    session = SpectatorSession(stub_agent(), opponents, seed, max_steps=150)
                    self.assertEqual(play_out(session),
                                     reference_states(FirstAllowed(), opponents, seed, 150))

    def test_result_matches_evaluate_seeds(self):
        rows = []
        evaluate_seeds(BombermanGymEnv("rule", EnvConfig(max_steps=120)), FirstAllowed(),
                       range(4), rows)
        for row in rows:
            session = SpectatorSession(stub_agent(), "rule", row["seed"], max_steps=120)
            play_out(session)
            self.assertEqual((session.result, session.cur["steps"]),
                             (row["outcome"], row["steps"]), row["seed"])

    def test_timeout_at_max_steps(self):
        waiter = type("Waiter", (), {"reset": lambda self: None,
                                     "act": lambda self, obs, state: 4})()
        session = SpectatorSession(stub_agent(waiter), "random", 1, max_steps=5)
        self.assertIsNone(session.result)
        play_out(session)
        self.assertEqual(session.cur["steps"], 5)
        self.assertIsNone(session.cur["outcome"])
        self.assertTrue(session.over)
        self.assertEqual(session.result, "timeout")
        before = session.cur
        self.assertIs(session.advance(), before)  # nothing happens once it is over

    def test_restart_replays_the_same_game(self):
        policy = FirstAllowed()
        session = SpectatorSession(stub_agent(policy), "rule", 2, max_steps=100)
        first = play_out(session)
        session.restart()
        self.assertEqual(session.last_action, None)
        self.assertFalse(session.over)
        self.assertEqual(play_out(session), first)
        self.assertEqual(policy.resets, 2)

    def test_new_game_uses_the_new_seed(self):
        session = SpectatorSession(stub_agent(), "rule", 2, max_steps=60)
        play_out(session)
        session.new_game(9)
        self.assertEqual(session.seed, 9)
        self.assertEqual(session.cur["steps"], 0)
        self.assertEqual(play_out(session), reference_states(FirstAllowed(), "rule", 9, 60))

    def test_prev_is_the_state_before_the_tick(self):
        session = SpectatorSession(stub_agent(), "rule", 4, max_steps=30)
        self.assertIs(session.prev, session.cur)
        before = session.cur
        after = session.advance("ignored: nobody controls the agent")
        self.assertIs(session.prev, before)
        self.assertIs(session.cur, after)
        self.assertEqual(after["steps"], 1)
        self.assertEqual(session.last_action, FirstAllowed().act(None, before))

    def test_default_max_steps_is_the_evaluation_limit(self):
        session = SpectatorSession(stub_agent(), "rule", 0)
        self.assertEqual(session.max_steps, EnvConfig().max_steps)

    def test_labels(self):
        session = SpectatorSession(stub_agent(), "noisy10", 0)
        self.assertEqual([session.label(i) for i in (AGENT_ID, *NPC_IDS)],
                         ["AGENT", "BOT 1 NOISY10", "BOT 2 NOISY10", "BOT 3 NOISY10"])

    def test_table_labels_follow_the_seats(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                session = SpectatorSession(stub_agent(), TABLE, seed)
                seats = table_seats(seed, 3)
                self.assertEqual(session.label(seats[0]), f"BOT {seats[0]} RULE")
                self.assertEqual(session.label(seats[1]), f"BOT {seats[1]} NOISY10")
                self.assertEqual(session.env.controllers[seats[0]].__class__.__name__,
                                 "RuleBot")

    def test_short_table_leaves_waiting_seats(self):
        names = opponent_names(["rule"], 5)
        self.assertEqual(sorted(names.values()), ["rule", "wait", "wait"])


@unittest.skipIf(gymnasium is None, NO_GYM)
class TestOverlay(unittest.TestCase):
    """The D key's data: the agent's own danger map and filter for ``cur``."""

    def filtered_agent(self, trap=False):
        return Agent(Path("stub"), FirstAllowed(), True, "cautious", trap)

    def test_matches_the_danger_map_and_the_filter(self):
        from rl.danger import DANGER_SOON, danger_planes
        from rl.safety import action_mask
        session = SpectatorSession(self.filtered_agent(), "rule", 3, max_steps=200)
        checked = 0
        while not session.over:
            overlay = session.overlay()
            state = session.cur
            if not state["characters"][AGENT_ID]["dead"]:
                plane = danger_planes(state, AGENT_ID)[DANGER_SOON]
                self.assertEqual(overlay.danger, {(x, y): float(plane[y, x])
                                                  for y in range(plane.shape[0])
                                                  for x in range(plane.shape[1])
                                                  if plane[y, x] > 0})
                mask = action_mask(state, AGENT_ID, "cautious")
                self.assertEqual(overlay.blocked, tuple(
                    name for name, ok in zip(("UP", "DOWN", "LEFT", "RIGHT", "WAIT", "BOMB"),
                                             mask) if not ok))
                me = state["characters"][AGENT_ID]
                self.assertEqual(overlay.agent, (me["x"], me["y"]))
                self.assertFalse(overlay.forced_bomb)
                checked += 1
            session.advance()
            self.assertIn(session.overlay().last, ("UP", "DOWN", "LEFT", "RIGHT", "WAIT", "BOMB"))
        self.assertGreater(checked, 5)

    def test_some_game_shows_danger_and_a_blocked_move(self):
        seen_danger = seen_blocked = False
        for seed in range(4):
            session = SpectatorSession(self.filtered_agent(), "rule", seed, max_steps=150)
            while not session.over:
                overlay = session.overlay()
                seen_danger |= bool(overlay.danger)
                seen_blocked |= bool(overlay.blocked)
                session.advance()
        self.assertTrue(seen_danger and seen_blocked)

    def test_no_filter_agent(self):
        session = SpectatorSession(stub_agent(), "rule", 1)
        overlay = session.overlay()
        self.assertIsNone(overlay.blocked)
        self.assertIsNone(overlay.last)
        self.assertTrue(overlay.bomb_escape)  # the start corner always has a way out

    def test_trap_forces_the_bomb(self):
        import numpy as np
        from unittest import mock
        only_bomb = np.array([False] * 5 + [True])
        session = SpectatorSession(self.filtered_agent(trap=True), "rule", 1)
        with mock.patch("ui.spectator.action_mask", return_value=only_bomb):
            overlay = session.overlay()
        self.assertTrue(overlay.forced_bomb)
        self.assertEqual(overlay.blocked, ("UP", "DOWN", "LEFT", "RIGHT", "WAIT"))

    def test_nothing_once_the_game_is_over(self):
        session = SpectatorSession(self.filtered_agent(), "random", 1, max_steps=3)
        play_out(session)
        overlay = session.overlay()
        self.assertEqual((overlay.danger, overlay.blocked, overlay.forced_bomb), ({}, (), False))


@unittest.skipIf(gymnasium is None, NO_GYM)
class TestScore(unittest.TestCase):
    def test_counts_and_text(self):
        from ui.spectator import Score
        score = Score()
        for result in ("win", "win", "loss", "timeout"):
            score.record(result)
        self.assertEqual(score.games, 4)
        self.assertEqual(score.text(), "WIN 2  LOSS 1  DRAW 0  TIMEOUT 1")
        with self.assertRaises(ValueError):
            score.record(None)


@unittest.skipIf(gymnasium is None or torch is None, NO_TORCH)
class TestRealAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rl import train_ppo
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        config = cls.tmp / "config.json"
        config.write_text(json.dumps(FILTER), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            cls.run_dir = train_ppo.main(["--seed", "0", "--runs-dir", str(cls.tmp / "runs"),
                                      "--config", str(config)])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_loads_as_trained(self):
        agent = load_agent(self.run_dir)
        self.assertEqual((agent.danger_obs, agent.action_mask, agent.trap_bomb),
                         (True, "cautious", False))
        self.assertEqual(type(agent.policy.model).__name__, "MaskablePPO")
        self.assertTrue(agent.policy.deterministic)
        self.assertEqual((agent.algorithm, agent.short_name), ("MaskablePPO", "PPO"))  # Task 30

    def test_same_game_as_the_evaluator_with_a_real_model(self):
        from rl.evaluate_agent import PPOPolicy
        for seed in (0, 1):
            with self.subTest(seed=seed):
                session = SpectatorSession(load_agent(self.run_dir), "rule", seed, max_steps=80)
                reference = PPOPolicy(self.run_dir / "model.zip", action_mask="cautious")
                self.assertEqual(play_out(session),
                                 reference_states(reference, "rule", seed, 80, danger_obs=True))

    def test_bad_folders_refused(self):
        with self.assertRaises(ValueError):
            load_agent(self.tmp / "nowhere")
        empty = self.tmp / "empty"
        empty.mkdir(exist_ok=True)
        with self.assertRaises(ValueError):
            load_agent(empty)
        tabular = self.tmp / "tabular"
        tabular.mkdir(exist_ok=True)
        (tabular / "q_table.npz").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "PPO and DQN agents only"):
            load_agent(tabular)


@unittest.skipIf(gymnasium is None, NO_GYM)
class TestIsolation(unittest.TestCase):
    def test_spectator_module_loads_neither_pygame_nor_torch(self):
        result = subprocess.run(
            [sys.executable, "-c",
             "import sys\n"
             "import ui.spectator\n"
             "loaded = [m for m in ('pygame', 'torch', 'stable_baselines3') if m in sys.modules]\n"
             "assert not loaded, loaded\n"
             "print('ok')\n"],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
