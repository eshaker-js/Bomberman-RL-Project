"""Tests for ``rl.diagnose_dqn``: the recorder only observes, and its counts add up."""

import argparse
import unittest

import numpy as np

from rl.bomberman_env import ACTIONS, BombermanGymEnv
from rl.config import EnvConfig
from rl.diagnose_dqn import GateRecorder, compare, parse_spec, summarize
from rl.evaluate_agent import evaluate_seeds
from rl.safety import action_mask
from game.environment import AGENT_ID


class SafeCyclePolicy:
    """Deterministic: the first allowed action in a fixed rotation (no torch needed)."""

    def reset(self) -> None:
        self.t = 0

    def act(self, obs, state: dict) -> int:
        mask = action_mask(state, AGENT_ID, "cautious", True)
        self.t += 1
        for k in range(len(ACTIONS)):
            action = (self.t + k) % len(ACTIONS)
            if mask[action]:
                return action
        return 0


def env() -> BombermanGymEnv:
    return BombermanGymEnv("rule", EnvConfig(max_steps=150, danger_obs=True,
                                             action_mask="cautious", trap_bomb=True))


class RecorderTest(unittest.TestCase):
    def test_recorder_changes_nothing_and_counts_consistently(self):
        seeds = range(2_000_000, 2_000_004)
        plain_rows, recorded_rows = [], []
        plain = evaluate_seeds(env(), SafeCyclePolicy(), seeds, plain_rows)
        recorder = GateRecorder(env(), "cautious")
        recorded = evaluate_seeds(recorder, SafeCyclePolicy(), seeds, recorded_rows)
        self.assertEqual(plain, recorded)
        self.assertEqual(plain_rows, recorded_rows)
        self.assertEqual(len(recorder.games), 4)
        for game, row in zip(recorder.games, recorded_rows):
            self.assertGreaterEqual(game["npc_deaths"], row["kills"])
            self.assertLessEqual(game["trap_opportunities_bombed"], game["trap_opportunities"])
            if game["gate_opened_step"] is not None:
                self.assertIsNotNone(game["all_npcs_dead_step"])
                self.assertLessEqual(game["all_npcs_dead_step"], game["gate_opened_step"])
            self.assertIsInstance(game["cells_after_open"], int)

    def test_parse_spec(self):
        spec = parse_spec(r"x=C:\runs\a\checkpoints\model_7500000.pt:notrap")
        self.assertEqual((spec.label, spec.trap), ("x", False))
        self.assertEqual(spec.model, r"C:\runs\a\checkpoints\model_7500000.pt")
        # Check directory traversal with a path that works on both POSIX and Windows.
        checkpoint = parse_spec("x=runs/a/checkpoints/model_7500000.pt:notrap")
        self.assertEqual(checkpoint.run_dir.name, "a")
        self.assertTrue(parse_spec("y=runs/b/model.pt:trap").trap)
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_spec("z=runs/b/model.pt")

    def test_summary_and_comparison(self):
        def row(seed, outcome, opened=None, steps=800):
            return {"seed": seed, "outcome": outcome, "steps": steps, "self_kill": 0,
                    "kills": 3 if opened else 1, "crates": 4, "bombs": 9,
                    "all_npcs_dead": opened is not None,
                    "all_npcs_dead_step": opened, "gate_hidden_when_npcs_dead": False,
                    "gate_opened": opened is not None, "gate_opened_step": opened,
                    "timeout_after_open": opened is not None and outcome == "timeout",
                    "steps_open_to_end": None if opened is None else steps - opened,
                    "gate_distance_at_open": 2 if opened else None,
                    "min_gate_distance_after_open": 1 if opened else None,
                    "cells_after_open": 3 if opened else 0, "waits_after_open": 10,
                    "bombs_after_open": 0, "trap_opportunities": 2,
                    "trap_opportunities_bombed": 1}
        a = [row(1, "win", 100, 120), row(2, "timeout", 300)]
        b = [row(1, "timeout", 100), row(2, "timeout")]
        s = summarize(a)
        self.assertEqual((s["win_rate"], s["gate_opened_games"], s["timeouts_after_open"]),
                         (0.5, 2, 1))
        self.assertEqual((s["open_to_win_mean"], s["open_to_timeout_mean"]), (20, 500))
        self.assertEqual(s["trap_opportunities_bombed_share"], 0.5)
        c = compare(a, b)
        self.assertEqual(c["outcomes_a_rows_b_columns"]["win"]["timeout"], 1)
        self.assertEqual((c["gate_opened_a_only"], c["same_outcome"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
