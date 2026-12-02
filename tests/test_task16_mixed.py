"""Mixed opponent tables (Task 16).

- the config form: a stage's ``opponents`` and ``PPOConfig.opponents`` take a
  list of names (kept as a tuple, written back as a JSON list); plain names
  are unchanged; malformed values are refused;
- ``rl.curriculum.check_stages`` accepts a table of 1-3 ladder levels and
  refuses unknown names, ``"idle"`` at a table, more than 3 bots;
  a run with a table needs ``eval_opponents``;
- the env: one bot per name, seats drawn from the episode seed (the same
  seed gives the same seats, every seat is used over many seeds, the bots
  keep their kinds), a seat without a bot waits;
- a tiny staged run with a table writes the ``+`` checkpoint name and
  ``meta.json`` lists the table; the plan runner accepts such a plan.

Needs numpy, gymnasium, torch and stable-baselines3. Only few-step runs, in
temporary folders; every env is closed.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl.config import PPOConfig, Stage, apply_overrides, config_to_dict  # noqa: E402

try:
    import gymnasium  # noqa: F401
    import numpy as np  # noqa: F401
    import stable_baselines3  # noqa: F401
    import torch
except ImportError:  # pragma: no cover - depends on the machine
    torch = None

MISSING = "numpy/gymnasium/torch/stable-baselines3 not installed; test skipped"

if torch is not None:
    from agents.noisy_bot import NoisyBot
    from agents.rule_bot import RuleBot
    from game.environment import NPC_IDS
    from rl import train_ppo
    from rl.bomberman_env import BombermanGymEnv, opponents_name, table_seats
    from rl.curriculum import check_stages
    from rl.run_ppo_seeds import load_plan

TABLE = ["rule", "noisy10", "noisy10"]
TINY = {"n_envs": 2, "n_steps": 64, "batch_size": 32, "n_epochs": 2,
        "features_dim": 32, "conv_channels": [8, 8, 8], "env": {"max_steps": 40}}
MIXED_STAGES = [{"opponents": "noisy10", "timesteps": 128},
                {"opponents": TABLE, "timesteps": 128}]
MIXED = {**TINY, "opponents": "noisy10", "eval_opponents": "rule",
         "total_timesteps": 256, "stages": MIXED_STAGES}


def kind(bot) -> str:
    if isinstance(bot, NoisyBot):
        return f"noisy{round(bot.epsilon * 100)}"
    return "rule" if isinstance(bot, RuleBot) else type(bot).__name__


class TableConfigTest(unittest.TestCase):
    """The JSON form, no RL packages needed."""

    def test_stage_and_run_take_a_list(self):
        cfg = apply_overrides(PPOConfig(), {"opponents": TABLE, "stages": MIXED_STAGES})
        self.assertEqual(cfg.opponents, tuple(TABLE))
        self.assertEqual(cfg.stages, (Stage("noisy10", 128), Stage(tuple(TABLE), 128)))
        saved = json.loads(json.dumps(config_to_dict(cfg)))
        self.assertEqual(saved["opponents"], TABLE)
        self.assertEqual(saved["stages"][1]["opponents"], TABLE)
        self.assertEqual(apply_overrides(PPOConfig(), saved), cfg)

    def test_plain_names_are_unchanged(self):
        cfg = apply_overrides(PPOConfig(), {"opponents": "rule",
                                            "stages": [{"opponents": "idle", "timesteps": 8}]})
        self.assertEqual(cfg.opponents, "rule")
        self.assertEqual(cfg.stages, (Stage("idle", 8),))

    def test_malformed_values_are_refused(self):
        for value in ([], [1, 2], 5, None, {"rule": 1}, ["rule", None]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    apply_overrides(PPOConfig(), {"opponents": value})
                with self.assertRaises(TypeError):
                    apply_overrides(PPOConfig(), {"stages": [{"opponents": value,
                                                              "timesteps": 8}]})


@unittest.skipIf(torch is None, MISSING)
class TableStagesTest(unittest.TestCase):
    def cfg(self, **changes):
        return apply_overrides(PPOConfig(), {**MIXED, **changes})

    def test_a_table_stage_passes(self):
        check_stages(self.cfg(), seed=0)
        first = self.cfg(opponents=TABLE, stages=[MIXED_STAGES[1], MIXED_STAGES[0]])
        check_stages(first, seed=0)
        check_stages(self.cfg(stages=[MIXED_STAGES[0],
                                      {"opponents": ["rule"], "timesteps": 128}]), seed=0)

    def test_refusals(self):
        cases = {
            "unknown bots": ["rule", "noisy7"],
            "unknown bots.*idle": ["idle", "rule"],
            "1 to 3 bots": ["rule", "noisy10", "noisy10", "noisy10"],
        }
        for message, table in cases.items():
            with self.subTest(table=table):
                cfg = self.cfg(stages=[MIXED_STAGES[0], {"opponents": table, "timesteps": 128}])
                with self.assertRaisesRegex(ValueError, r"stages\[1\]: .*" + message):
                    check_stages(cfg, seed=0)

    def test_first_stage_must_match_opponents(self):
        cfg = self.cfg(opponents=TABLE)
        with self.assertRaisesRegex(ValueError, "first stage's opponents"):
            check_stages(cfg, seed=0)

    def test_a_table_run_needs_eval_opponents(self):
        cfg = apply_overrides(PPOConfig(), {**TINY, "opponents": TABLE})
        with self.assertRaisesRegex(ValueError, "mixed table"):
            train_ppo.check_eval_opponents(cfg)
        train_ppo.check_eval_opponents(apply_overrides(cfg, {"eval_opponents": "rule"}))

    def test_names(self):
        self.assertEqual(opponents_name("rule"), "rule")
        self.assertEqual(opponents_name(tuple(TABLE)), "rule+noisy10+noisy10")
        self.assertEqual(train_ppo.stage_checkpoint_name(1, tuple(TABLE), 256),
                         "stage1_rule+noisy10+noisy10_256.zip")
        self.assertEqual(train_ppo.stage_checkpoint_name(0, "idle", 2_000_000),
                         "stage0_idle_2000000.zip")


@unittest.skipIf(torch is None, MISSING)
class TableEnvTest(unittest.TestCase):
    def test_one_bot_per_name_in_random_seats(self):
        env = BombermanGymEnv(TABLE)
        seen = Counter()
        try:
            for seed in range(60):
                env.reset(seed=seed)
                self.assertEqual(sorted(env.controllers), list(NPC_IDS))
                self.assertEqual(sorted(kind(b) for b in env.controllers.values()),
                                 ["noisy10", "noisy10", "rule"])
                rule_seat = next(s for s, b in env.controllers.items() if kind(b) == "rule")
                self.assertEqual(rule_seat, table_seats(seed, 3)[0])
                seen[rule_seat] += 1
        finally:
            env.close()
        self.assertEqual(set(seen), set(NPC_IDS))

    def test_same_seed_same_seats_and_game(self):
        def play(seed):
            env = BombermanGymEnv(TABLE)
            try:
                env.reset(seed=seed)
                seats = {s: kind(b) for s, b in env.controllers.items()}
                trace = []
                for _ in range(40):
                    _, reward, terminated, truncated, info = env.step(4)  # WAIT
                    trace.append((reward, info["outcome"],
                                  tuple((c["x"], c["y"], c["dead"])
                                        for c in env.state["characters"])))
                    if terminated or truncated:
                        break
                return seats, trace
            finally:
                env.close()
        self.assertEqual(play(11), play(11))
        self.assertEqual(table_seats(11, 3), table_seats(11, 3))

    def test_short_table_leaves_a_waiting_seat(self):
        env = BombermanGymEnv(["rule"])
        try:
            seats = set()
            for seed in range(30):
                env.reset(seed=seed)
                self.assertEqual(len(env.controllers), 1)
                seats.add(next(iter(env.controllers)))
            self.assertEqual(seats, set(NPC_IDS))
            self.assertTrue(env.engine.with_npcs)
        finally:
            env.close()

    def test_bad_tables_are_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown bots"):
            BombermanGymEnv(["rule", "idle"])
        with self.assertRaisesRegex(ValueError, "1 to 3 bots"):
            BombermanGymEnv(["rule"] * 4)

    def test_plain_level_and_bot_lists_are_unchanged(self):
        env = BombermanGymEnv("noisy10")
        bots = [RuleBot(), RuleBot()]
        listed = BombermanGymEnv(bots)
        try:
            for seed in (1, 2, 3):
                env.reset(seed=seed)
                self.assertEqual(sorted(env.controllers), list(NPC_IDS))
                listed.reset(seed=seed)
                self.assertIs(listed.controllers[1], bots[0])
                self.assertIs(listed.controllers[2], bots[1])
        finally:
            env.close()
            listed.close()


@unittest.skipIf(torch is None, MISSING)
class TableRunTest(unittest.TestCase):
    def test_staged_run_with_a_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = tmp / "c.json"
            config.write_text(json.dumps({**MIXED, "stages": [MIXED_STAGES[1],
                                                              MIXED_STAGES[0]],
                                          "opponents": TABLE}), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                run = train_ppo.main(["--seed", "0", "--runs-dir", str(tmp / "runs"),
                                      "--config", str(config)])
            meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["stages"][0]["opponents"], TABLE)
            self.assertEqual(meta["stages"][0]["checkpoint"],
                             "checkpoints/stage0_rule+noisy10+noisy10_128.zip")
            self.assertTrue((run / meta["stages"][0]["checkpoint"]).is_file())
            saved = json.loads((run / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["opponents"], TABLE)

    def test_plan_runner_accepts_a_table(self):
        plan = {"name": "p", "seeds": [0, 1], "config": TINY,
                "variants": {"m": {k: v for k, v in MIXED.items() if k not in TINY}}}
        loaded = load_plan(json.dumps(plan))
        self.assertEqual(json.loads(json.dumps(loaded["variants"]["m"]))["stages"][1]
                         ["opponents"], TABLE)


if __name__ == "__main__":
    unittest.main()
