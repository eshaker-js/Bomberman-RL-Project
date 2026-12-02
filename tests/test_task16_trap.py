"""The trap on top of the safety filter (Task 16).

- ``rl.safety.action_mask(..., trap_bomb=True)`` on hand-made states: an
  opponent in a dead end my bomb closes -> BOMB only; a second way out, an
  opponent already doomed, a bomb unsafe for me, no bomb left or a bomb on
  my cell, a dead opponent -> the normal mask; my range buff makes a trap;
  ``trap_bomb`` without a filter is refused;
- on states from real games the trap is off by default and, when on, only
  ever narrows the mask to BOMB alone where BOMB was allowed;
- ``EnvConfig.trap_bomb``: default False, round trip, refused without a
  filter (also before a run folder exists); ``action_masks()`` uses it;
- evaluation reads ``env.trap_bomb`` from ``config.json`` (missing = off);
  ``rl.eval_protocol --trap-bomb`` overrides it; a tiny trap run evaluates
  with the trap during training.

Needs numpy, gymnasium, torch, stable-baselines3 and sb3-contrib. Only
few-step runs, in temporary folders; every env is closed.
"""

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl.config import EnvConfig, PPOConfig, apply_overrides, config_to_dict  # noqa: E402

try:
    import gymnasium  # noqa: F401
    import numpy as np
    import sb3_contrib  # noqa: F401
    import stable_baselines3  # noqa: F401
    import torch
except ImportError:  # pragma: no cover - depends on the machine
    torch = None

MISSING = "numpy/gymnasium/torch/stable-baselines3/sb3-contrib not installed; test skipped"

if torch is not None:
    from game.environment import Cell
    from rl import eval_protocol, train_ppo
    from rl.bomberman_env import BombermanGymEnv
    from rl.evaluate_agent import ModelPolicy, run_trap_bomb
    from rl.safety import action_mask, traps_opponent

TINY = {"n_envs": 2, "n_steps": 64, "batch_size": 32, "n_epochs": 2,
        "features_dim": 32, "conv_channels": [8, 8, 8], "env": {"max_steps": 40}}
TRAP = {**TINY, "env": {"max_steps": 40, "action_mask": "cautious", "trap_bomb": True}}
UP, DOWN, LEFT, RIGHT, WAIT, BOMB = range(6)


def allowed(mask) -> list:
    return [i for i, ok in enumerate(mask) if ok]


def blank_state(me_at=(1, 1)) -> dict:
    """A real game state with every crate removed, no bombs or flames, NPCs dead."""
    env = BombermanGymEnv("idle")
    try:
        env.reset(seed=5)
        state = copy.deepcopy(env.state)
    finally:
        env.close()
    state["grid"] = [[Cell.EMPTY if cell is Cell.BLOCK else cell for cell in row]
                     for row in state["grid"]]
    state["bombs"], state["flames"] = [], []
    for character in state["characters"][1:]:
        character["dead"] = True
    state["characters"][0]["x"], state["characters"][0]["y"] = me_at
    return state


def dead_end_state() -> dict:
    """I stand at (3, 1); opponent 1 stands at (5, 1), the end of a dead end.

    Crates at (6, 1) and (5, 2) close the end, so the opponent's only way
    out is back past my cell. With range 2 my bomb burns (4, 1) and (5, 1)
    and blocks (3, 1) from the next action on: the opponent is trapped. I
    escape by (2, 1), (1, 1) and down column 1, or down column 3.
    """
    state = blank_state(me_at=(3, 1))
    state["grid"][1][6] = Cell.BLOCK
    state["grid"][2][5] = Cell.BLOCK
    opponent = state["characters"][1]
    opponent["dead"], opponent["x"], opponent["y"] = False, 5, 1
    opponent["bombs_left"] = 0  # it can't bomb, so "cautious" adds nothing
    return state


def bomb(x, y, countdown, owner=2, blast_range=2, burn=0) -> dict:
    return {"owner": owner, "x": x, "y": y, "countdown": countdown,
            "range": blast_range, "burn": burn}


def run_main(tmp: Path, overrides: dict) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    config = tmp / f"config_{len(list(tmp.glob('config_*.json')))}.json"
    config.write_text(json.dumps(overrides), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        return train_ppo.main(["--seed", "0", "--runs-dir", str(tmp / "runs"),
                               "--config", str(config)])


@unittest.skipIf(torch is None, MISSING)
class HandMadeTrapTest(unittest.TestCase):
    def test_the_dead_end_board_is_what_the_tests_assume(self):
        state = dead_end_state()
        grid = state["grid"]
        for cell in ((1, 1), (2, 1), (4, 1), (5, 1), (1, 2), (3, 2)):
            self.assertIs(grid[cell[1]][cell[0]], Cell.EMPTY, cell)
        self.assertIs(grid[2][4], Cell.WALL)  # (4, 2): no way down from (4, 1)

    def test_bomb_that_closes_the_dead_end_is_forced(self):
        state = dead_end_state()
        for mode in ("board", "cautious"):
            with self.subTest(mode=mode):
                self.assertEqual(allowed(action_mask(state, 0, mode)), list(range(6)))
                self.assertEqual(allowed(action_mask(state, 0, mode, trap_bomb=True)), [BOMB])

    def test_trap_off_is_the_task13_mask(self):
        state = dead_end_state()
        for mode in ("board", "cautious"):
            self.assertEqual(allowed(action_mask(state, 0, mode, trap_bomb=False)),
                             allowed(action_mask(state, 0, mode)))

    def test_a_second_way_out_is_no_trap(self):
        state = dead_end_state()
        state["grid"][2][5] = Cell.EMPTY  # the opponent can go down column 5
        self.assertEqual(allowed(action_mask(state, 0, "cautious", trap_bomb=True)),
                         list(range(6)))

    def test_an_opponent_already_doomed_is_no_trap(self):
        # Decision A: a bomb of opponent 2 on the opponent's own cell, about
        # to go off, already leaves it no way out. My bomb adds nothing.
        state = dead_end_state()
        state["bombs"] = [bomb(5, 1, countdown=1)]
        state = dict(state)
        self.assertFalse(traps_opponent(state, 0, [(5, 1, 1, 1, 2, 0)], {}, 2, 0))
        mask = action_mask(state, 0, "board", trap_bomb=True)
        self.assertNotEqual(allowed(mask), [BOMB])

    def test_a_bomb_unsafe_for_me_is_never_forced(self):
        # Close my own ways out: crates at (2, 1) and (3, 2). Then my bomb
        # kills me too, so the filter masks it and the trap must not force it.
        state = dead_end_state()
        state["grid"][1][2] = Cell.BLOCK
        state["grid"][2][3] = Cell.BLOCK
        mask = action_mask(state, 0, "board", trap_bomb=True)
        self.assertFalse(mask[BOMB])
        self.assertTrue(mask[RIGHT])

    def test_no_bomb_left_or_a_bomb_on_my_cell_is_no_trap(self):
        state = dead_end_state()
        state["characters"][0]["bombs_left"] = 0
        self.assertNotEqual(allowed(action_mask(state, 0, "board", trap_bomb=True)), [BOMB])
        state = dead_end_state()
        state["bombs"] = [bomb(3, 1, countdown=4, owner=0, blast_range=1)]
        state["characters"][0]["bombs_left"] = 1
        self.assertNotEqual(allowed(action_mask(state, 0, "board", trap_bomb=True)), [BOMB])

    def test_dead_opponents_are_ignored(self):
        state = dead_end_state()
        state["characters"][1]["dead"] = True
        self.assertEqual(allowed(action_mask(state, 0, "board", trap_bomb=True)),
                         list(range(6)))

    def test_my_range_buff_makes_the_trap(self):
        # Opponent one cell further, at (7, 1), closed by crates at (8, 1)
        # and (7, 2); (6, 1) is open. From (3, 1) a range-2 bomb doesn't
        # reach it (no trap: it isn't in the blast and can wait), range 4
        # does, and its only way out runs back through my blast.
        state = dead_end_state()
        state["grid"][1][6] = Cell.EMPTY
        state["grid"][2][5] = Cell.EMPTY
        state["grid"][1][8] = Cell.BLOCK
        state["grid"][2][7] = Cell.BLOCK
        state["grid"][2][5] = Cell.BLOCK  # no way down at column 5 either
        opponent = state["characters"][1]
        opponent["x"] = 7
        self.assertNotEqual(allowed(action_mask(state, 0, "board", trap_bomb=True)), [BOMB])
        state["characters"][0]["range"] = 4
        self.assertEqual(allowed(action_mask(state, 0, "board", trap_bomb=True)), [BOMB])

    def test_trap_without_a_filter_is_refused(self):
        with self.assertRaisesRegex(ValueError, "trap_bomb needs a safety filter"):
            action_mask(dead_end_state(), 0, "off", trap_bomb=True)
        with self.assertRaisesRegex(ValueError, "true or false"):
            action_mask(dead_end_state(), 0, "board", trap_bomb="yes")


@unittest.skipIf(torch is None, MISSING)
class RealGamesTrapTest(unittest.TestCase):
    def test_the_trap_only_narrows_to_bomb(self):
        env = BombermanGymEnv("noisy10", EnvConfig(max_steps=150, action_mask="cautious"))
        rng = np.random.default_rng(0)
        checked = forced = 0
        try:
            for seed in range(6):
                env.reset(seed=30_000 + seed)
                done = False
                while not done:
                    state = env.state
                    base = action_mask(state, 0, "cautious")
                    trap = action_mask(state, 0, "cautious", trap_bomb=True)
                    checked += 1
                    if not np.array_equal(base, trap):
                        forced += 1
                        self.assertTrue(base[BOMB])
                        self.assertEqual(allowed(trap), [BOMB])
                    action = int(rng.choice(allowed(base)))
                    _, _, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
        finally:
            env.close()
        self.assertGreater(checked, 100)


@unittest.skipIf(torch is None, MISSING)
class TrapConfigTest(unittest.TestCase):
    def test_default_off_and_round_trip(self):
        self.assertFalse(EnvConfig().trap_bomb)
        cfg = apply_overrides(PPOConfig(), {"env": {"action_mask": "board", "trap_bomb": True}})
        self.assertTrue(cfg.env.trap_bomb)
        self.assertEqual(apply_overrides(PPOConfig(), config_to_dict(cfg)), cfg)
        with self.assertRaises(TypeError):
            apply_overrides(PPOConfig(), {"env": {"trap_bomb": "on"}})

    def test_env_refuses_the_trap_without_a_filter(self):
        with self.assertRaisesRegex(ValueError, "trap_bomb needs a safety filter"):
            BombermanGymEnv("idle", EnvConfig(trap_bomb=True))

    def test_action_masks_uses_the_trap(self):
        env = BombermanGymEnv("idle", EnvConfig(action_mask="board", trap_bomb=True))
        try:
            env.reset(seed=3)
            env._state = dead_end_state()
            self.assertEqual(allowed(env.action_masks()), [BOMB])
            env.config = EnvConfig(action_mask="board")
            self.assertEqual(allowed(env.action_masks()), list(range(6)))
        finally:
            env.close()

    def test_training_refuses_the_trap_without_a_filter_before_a_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bad = {**TINY, "env": {"max_steps": 40, "trap_bomb": True}}
            with self.assertRaisesRegex(ValueError, "trap_bomb needs a safety filter"):
                run_main(tmp, bad)
            self.assertFalse((tmp / "runs").exists() and any((tmp / "runs").iterdir()))

    def test_model_policy_refuses_the_trap_without_a_filter(self):
        with self.assertRaisesRegex(ValueError, "trap_bomb needs a safety filter"):
            ModelPolicy(object(), action_mask="off", trap_bomb=True)
        with self.assertRaisesRegex(ValueError, "trap_bomb needs a safety filter"):
            ModelPolicy(object(), trap_bomb=True)


@unittest.skipIf(torch is None, MISSING)
class TrapRunAndEvalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.trap = run_main(cls.tmp, {**TRAP, "total_timesteps": 128,
                                      "eval_every": 128, "eval_games": 2})
        cls.filter = run_main(cls.tmp, {**TINY, "total_timesteps": 128,
                                        "env": {"max_steps": 40, "action_mask": "cautious"}})

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_run_records_and_reads_the_trap(self):
        config = json.loads((self.trap / "config.json").read_text(encoding="utf-8"))
        self.assertTrue(config["env"]["trap_bomb"])
        self.assertTrue(run_trap_bomb(self.trap))
        self.assertFalse(run_trap_bomb(self.filter))
        self.assertFalse(run_trap_bomb(self.tmp / "nowhere"))
        meta = json.loads((self.trap / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta.get("algorithm"), "MaskablePPO")

    def test_missing_key_reads_as_off(self):
        run = self.tmp / "old_run"
        run.mkdir()
        (run / "config.json").write_text(json.dumps({"env": {"action_mask": "cautious"}}),
                                         encoding="utf-8")
        self.assertFalse(run_trap_bomb(run))

    def protocol(self, run, out, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            folder, _ = eval_protocol.run_protocol(run, games=1, levels=("random",),
                                                   runs_dir=out, max_steps=20, **kwargs)
        return json.loads((folder / "eval.json").read_text(encoding="utf-8"))["settings"]

    def test_protocol_plays_with_the_trap_it_trained_with(self):
        settings = self.protocol(self.trap, self.tmp / "e_run")
        self.assertEqual((settings["trap_bomb"], settings["trained_trap_bomb"]), (True, True))
        settings = self.protocol(self.filter, self.tmp / "e_run2")
        self.assertEqual((settings["trap_bomb"], settings["trained_trap_bomb"]), (False, False))

    def test_protocol_overrides(self):
        settings = self.protocol(self.trap, self.tmp / "e_off", trap_bomb="off")
        self.assertEqual((settings["trap_bomb"], settings["action_mask"]), (False, "cautious"))
        settings = self.protocol(self.filter, self.tmp / "e_on", trap_bomb="on")
        self.assertTrue(settings["trap_bomb"])
        # The filter switched off takes the trap with it.
        settings = self.protocol(self.trap, self.tmp / "e_nofilter", action_mask="off")
        self.assertEqual((settings["trap_bomb"], settings["action_mask"]), (False, "off"))
        with self.assertRaisesRegex(ValueError, "trap_bomb needs a safety filter"):
            self.protocol(self.trap, self.tmp / "e_bad", action_mask="off", trap_bomb="on")
        with self.assertRaisesRegex(ValueError, "unknown trap_bomb"):
            self.protocol(self.trap, self.tmp / "e_bad2", trap_bomb="maybe")

    def test_protocol_command_line_has_the_switch(self):
        with contextlib.redirect_stdout(io.StringIO()):
            folder, _ = eval_protocol.main(["--run", str(self.trap), "--games", "1",
                                            "--levels", "random", "--runs-dir",
                                            str(self.tmp / "e_cli"), "--trap-bomb", "off"])
        settings = json.loads((folder / "eval.json").read_text(encoding="utf-8"))["settings"]
        self.assertFalse(settings["trap_bomb"])


if __name__ == "__main__":
    unittest.main()
