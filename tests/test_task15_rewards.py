"""The Task 15 reward terms: ``timeout`` and ``bomb_threat``.

- ``timeout``: a game that reaches ``max_steps`` with no outcome pays
  ``reward.timeout`` on its last step and ends as ``terminated`` (not
  ``truncated``), so SB3 adds no bootstrapped value on top. Unset (None, the
  default) it is exactly the behaviour before: no penalty, ``truncated``.
- ``bomb_threat``: per bomb the agent placed on the step with a living
  opponent in its blast cross after the step, once per bomb.

Both terms only appear in a step's terms (and in ``progress.csv``) when
their config switches them on. The bomb tests use hand-made states on the
real fixed map; the timeout tests play the real wrapper against idle bots.

Needs numpy and gymnasium (torch and stable-baselines3 for the training
tests); tests are skipped with a clear reason if they are not installed.
"""

import contextlib
import copy
import csv
import io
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
    import numpy as np
except ImportError:  # pragma: no cover - depends on the machine
    np = None

try:
    import stable_baselines3  # noqa: F401
    import torch
except ImportError:  # pragma: no cover - depends on the machine
    torch = None

MISSING = "numpy/gymnasium not installed (pip install -r requirements.txt); RL test skipped"
MISSING_TORCH = "torch/stable-baselines3 not installed; training test skipped"

from game.environment import GAME_RULES, Action, BombermanEnv  # noqa: E402

if np is not None:
    from rl.bomberman_env import (
        REWARD_TERMS,
        TASK15_TERMS,
        BombermanGymEnv,
        reward_terms,
        step_reward,
        threatening_bombs,
    )
    from rl.config import EnvConfig, PPOConfig, RewardConfig, apply_overrides, config_to_dict

if torch is not None and np is not None:
    from stable_baselines3.common.callbacks import BaseCallback

    from rl import train_ppo

THREAT = 0.2  # the Task 15 plan's value; any non-zero value would do
TINY = {"n_envs": 2, "n_steps": 64, "batch_size": 32, "n_epochs": 2,
        "features_dim": 32, "conv_channels": [8, 8, 8], "env": {"max_steps": 40}}


def board():
    """A real engine state on the fixed map (no random crates), before any step.

    Row y=1 is ``#....B.B..#``: (1..4, 1) are free, (5, 1) is a crate.
    (2, 2) is a wall, (2, 3) a crate.
    """
    return BombermanEnv(with_npcs=True, **GAME_RULES).reset(seed=0)


def placed(agent_at=(1, 1), npcs=((3, 1),), dead=(), bomb_range=None, agent_dead=False):
    """``(prev, state)``: in ``state`` the agent has just placed a bomb on its cell.

    NPC 1, 2, 3 stand at ``npcs`` in that order (the others stay in their
    corners), ``dead`` lists NPC ids that are dead after the step.
    """
    prev = board()
    for character in prev["characters"]:
        if character["id"] == 0:
            character["x"], character["y"] = agent_at
    for npc_id, (x, y) in enumerate(npcs, start=1):
        prev["characters"][npc_id]["x"], prev["characters"][npc_id]["y"] = x, y
    state = copy.deepcopy(prev)
    entry = {"owner": 0, "x": agent_at[0], "y": agent_at[1], "countdown": 4}
    if bomb_range is not None:
        entry["range"] = bomb_range
    state["bombs"] = [entry]
    for npc_id in dead:
        state["characters"][npc_id]["dead"] = True
    state["characters"][0]["dead"] = agent_dead
    return prev, state


def threat(prev, state, cfg=None):
    cfg = cfg or RewardConfig(bomb_threat=THREAT)
    return step_reward(prev, state, Action.BOMB, 0, cfg)


@unittest.skipIf(np is None, MISSING)
class DefaultsTest(unittest.TestCase):
    def test_both_off_by_default(self):
        cfg = RewardConfig()
        self.assertIsNone(cfg.timeout)
        self.assertEqual(cfg.bomb_threat, 0.0)
        self.assertEqual(reward_terms(cfg), REWARD_TERMS)

    def test_terms_come_after_the_old_ones(self):
        self.assertEqual(TASK15_TERMS, ("timeout", "bomb_threat"))
        cfg = RewardConfig(timeout=-3.0, bomb_threat=THREAT)
        self.assertEqual(reward_terms(cfg), (*REWARD_TERMS, "timeout", "bomb_threat"))
        self.assertEqual(reward_terms(RewardConfig(timeout=0.0)), (*REWARD_TERMS, "timeout"))
        self.assertEqual(reward_terms(RewardConfig(bomb_threat=0.1)),
                         (*REWARD_TERMS, "bomb_threat"))

    def test_default_step_has_no_new_terms(self):
        prev, state = placed()
        _, terms = step_reward(prev, state, Action.BOMB, 0, RewardConfig())
        self.assertEqual(tuple(terms), REWARD_TERMS)


@unittest.skipIf(np is None, MISSING)
class ConfigTest(unittest.TestCase):
    def test_json_values(self):
        cfg = apply_overrides(EnvConfig(), {"reward": {"timeout": -3, "bomb_threat": 0.2}})
        self.assertEqual(cfg.reward.timeout, -3.0)
        self.assertIsInstance(cfg.reward.timeout, float)
        self.assertEqual(cfg.reward.bomb_threat, 0.2)
        back = apply_overrides(cfg, {"reward": {"timeout": None}})
        self.assertIsNone(back.reward.timeout)

    def test_bad_values_are_refused(self):
        for bad in ("-3", True, [1]):
            with self.assertRaises(TypeError):
                apply_overrides(EnvConfig(), {"reward": {"timeout": bad}})
        with self.assertRaises(TypeError):
            apply_overrides(EnvConfig(), {"reward": {"bomb_threat": None}})

    def test_saved_config_has_the_keys(self):
        saved = config_to_dict(PPOConfig())["env"]["reward"]
        self.assertIsNone(saved["timeout"])
        self.assertEqual(saved["bomb_threat"], 0.0)
        json.dumps(saved)


@unittest.skipIf(np is None, MISSING)
class BombThreatTest(unittest.TestCase):
    def test_opponent_in_range_pays(self):
        reward, terms = threat(*placed(npcs=((3, 1),)))
        self.assertEqual(terms["bomb_threat"], THREAT)
        self.assertAlmostEqual(reward, sum(terms.values()))

    def test_down_the_column_too(self):
        _, terms = threat(*placed(npcs=((1, 3),)))
        self.assertEqual(terms["bomb_threat"], THREAT)

    def test_out_of_range_pays_nothing(self):
        _, terms = threat(*placed(npcs=((4, 1),)))
        self.assertEqual(terms["bomb_threat"], 0.0)

    def test_range_buff_widens_the_cross(self):
        _, terms = threat(*placed(npcs=((4, 1),), bomb_range=3))
        self.assertEqual(terms["bomb_threat"], THREAT)

    def test_crate_stops_the_ray(self):
        # Bomb at (4, 1): (5, 1) is a crate, so (6, 1) is not reached.
        _, terms = threat(*placed(agent_at=(4, 1), npcs=((6, 1),)))
        self.assertEqual(terms["bomb_threat"], 0.0)

    def test_wall_stops_the_ray(self):
        # Bomb at (2, 1): (2, 2) is a wall, so (2, 3) is not reached.
        _, terms = threat(*placed(agent_at=(2, 1), npcs=((2, 3),)))
        self.assertEqual(terms["bomb_threat"], 0.0)

    def test_dead_opponent_does_not_count(self):
        _, terms = threat(*placed(npcs=((3, 1),), dead=(1,)))
        self.assertEqual(terms["bomb_threat"], 0.0)

    def test_once_per_bomb(self):
        _, terms = threat(*placed(npcs=((3, 1), (1, 3))))
        self.assertEqual(terms["bomb_threat"], THREAT)

    def test_a_bomb_already_there_does_not_pay_again(self):
        prev, state = placed(npcs=((3, 1),))
        prev["bombs"] = copy.deepcopy(state["bombs"])
        _, terms = threat(prev, state)
        self.assertEqual(terms["bomb_threat"], 0.0)

    def test_no_bomb_placed(self):
        prev, state = placed(npcs=((3, 1),))
        state["bombs"] = []
        _, terms = threat(prev, state)
        self.assertEqual(terms["bomb_threat"], 0.0)
        self.assertEqual(threatening_bombs(prev, state, 0), 0)

    def test_opponents_bomb_does_not_count(self):
        prev, state = placed(npcs=((3, 1),))
        state["bombs"][0]["owner"] = 1
        _, terms = threat(prev, state)
        self.assertEqual(terms["bomb_threat"], 0.0)

    def test_dead_agent_gets_nothing(self):
        _, terms = threat(*placed(npcs=((3, 1),), agent_dead=True))
        self.assertEqual(terms["bomb_threat"], 0.0)

    def test_real_engine_bomb_next_to_an_npc(self):
        # The real engine: NPC 1 waits at (3, 1), the agent bombs at (1, 1).
        env = BombermanEnv(with_npcs=True, **GAME_RULES)
        prev = env.reset(seed=0)
        env.characters[1].x, env.characters[1].y = 3, 1
        prev = env.get_state()
        state = env.step(Action.BOMB, {})
        _, terms = threat(prev, state)
        self.assertEqual(terms["bomb_threat"], THREAT)


class WaitBot:
    def reset(self, seed=None):
        pass

    def act(self, state, me):
        return Action.WAIT


@unittest.skipIf(np is None, MISSING)
class TimeoutTest(unittest.TestCase):
    def play(self, reward, max_steps=5):
        """Wait until the game ends; every step's ``(reward, terminated, truncated, info)``."""
        env = BombermanGymEnv(opponents="idle",
                              config=EnvConfig(max_steps=max_steps, reward=reward))
        env.reset(seed=3)
        steps = []
        while True:
            _, r, terminated, truncated, info = env.step(ACTION_WAIT)
            steps.append((r, terminated, truncated, info))
            if terminated or truncated:
                return steps

    def test_timeout_pays_and_terminates(self):
        steps = self.play(RewardConfig(timeout=-3.0))
        self.assertEqual(len(steps), 5)
        for r, terminated, truncated, info in steps[:-1]:
            self.assertFalse(terminated or truncated)
            self.assertEqual(info["reward_terms"]["timeout"], 0.0)
        r, terminated, truncated, info = steps[-1]
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertIsNone(info["outcome"])
        self.assertEqual(info["reward_terms"]["timeout"], -3.0)
        self.assertAlmostEqual(r, sum(info["reward_terms"].values()))
        self.assertAlmostEqual(r, -3.0 + RewardConfig().per_step)

    def test_unset_is_the_old_truncation(self):
        old = self.play(RewardConfig())
        r, terminated, truncated, info = old[-1]
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertNotIn("timeout", info["reward_terms"])
        self.assertEqual(r, RewardConfig().per_step)

    def test_other_steps_are_unchanged(self):
        old = self.play(RewardConfig())
        new = self.play(RewardConfig(timeout=-3.0))
        for (r_old, *_), (r_new, *_) in zip(old[:-1], new[:-1]):
            self.assertEqual(r_old, r_new)

    def test_real_outcome_on_the_last_step_pays_no_timeout(self):
        # Single player: the agent bombs and stays, so it dies on a known step.
        env = BombermanGymEnv(opponents=None, config=EnvConfig(max_steps=100))
        env.reset(seed=3)
        env.step(ACTION_BOMB)
        death = 1
        while True:
            death += 1
            _, _, terminated, _, info = env.step(ACTION_WAIT)
            if terminated:
                break
        self.assertEqual(info["outcome"], "loss")
        env = BombermanGymEnv(opponents=None, config=EnvConfig(
            max_steps=death, reward=RewardConfig(timeout=-3.0)))
        env.reset(seed=3)
        env.step(ACTION_BOMB)
        for _ in range(death - 1):
            _, r, terminated, truncated, info = env.step(ACTION_WAIT)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["outcome"], "loss")
        self.assertEqual(info["reward_terms"]["timeout"], 0.0)
        self.assertAlmostEqual(r, sum(info["reward_terms"].values()))


ACTION_WAIT = 4
ACTION_BOMB = 5


@unittest.skipIf(torch is None or np is None, MISSING_TORCH)
class TrainingTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def run_tiny(self, extra_env):
        config = self.tmp / f"tiny{len(list(self.tmp.iterdir()))}.json"
        tiny = json.loads(json.dumps(TINY))
        tiny["env"].update(extra_env)
        config.write_text(json.dumps(tiny))
        with contextlib.redirect_stdout(io.StringIO()):
            run = train_ppo.main(["--seed", "1", "--runs-dir", str(self.tmp / "runs"),
                                  "--config", str(config), "--timesteps", "256"])
        with open(run / "progress.csv", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        return run, rows

    def test_columns_only_when_on(self):
        _, rows = self.run_tiny({})
        self.assertNotIn("reward_terms/timeout", rows[0])
        self.assertNotIn("reward_terms/bomb_threat", rows[0])
        run, rows = self.run_tiny({"reward": {"timeout": -3.0, "bomb_threat": THREAT}})
        self.assertIn("reward_terms/timeout", rows[0])
        self.assertIn("reward_terms/bomb_threat", rows[0])
        saved = json.loads((run / "config.json").read_text())["env"]["reward"]
        self.assertEqual(saved["timeout"], -3.0)
        self.assertEqual(saved["bomb_threat"], THREAT)

    def test_sb3_sees_a_timeout_as_a_real_end(self):
        """With the penalty, SB3 is not told the game was cut off, so it adds no bootstrap."""
        flags = {}
        for name, reward in (("old", {}), ("new", {"timeout": -3.0})):
            cfg = apply_overrides(PPOConfig(), {**TINY, "opponents": "idle", "eval_opponents": "random",
                                                "env": {"max_steps": 8, "reward": reward}})
            seen = []

            class Watch(BaseCallback):
                def _on_step(self):
                    for done, info in zip(self.locals["dones"], self.locals["infos"]):
                        if done and info["outcome"] is None:
                            seen.append((info["TimeLimit.truncated"],
                                         info["reward_terms"].get("timeout")))
                    return True

            model = train_ppo.make_model(cfg, seed=1)
            model.learn(total_timesteps=256, callback=Watch())
            flags[name] = seen
        self.assertTrue(flags["old"] and flags["new"])
        self.assertTrue(all(truncated for truncated, _ in flags["old"]))
        self.assertTrue(all(not truncated and t == -3.0 for truncated, t in flags["new"]))


if __name__ == "__main__":
    unittest.main()
