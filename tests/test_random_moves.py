"""Integrity checks on the archived D22 post-clear control, without model files."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np


DATA = Path("docs/figures/data/dqn")
CONTROL = DATA / "random_moves"
MODES = ("normal", "nudge", "wait")


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class RandomMovesTest(unittest.TestCase):
    def test_paired_games(self):
        settings = json.loads((CONTROL / "settings.json").read_text("utf-8"))
        self.assertEqual(settings["chance"], 0.10)
        self.assertEqual(settings["maps"], [1000000, 1000199])
        games = rows(CONTROL / "games.csv")
        index = {(r["model"], r["mode"], int(r["seed"])): r for r in games}
        self.assertEqual(len(index), 6000)
        self.assertEqual(len(index), len(games))
        for i in range(10):
            label = f"seed{i}"
            official = {int(g["seed"]): g for g in rows(DATA / label / "games.csv")
                        if g["level"] == "random"}
            for seed in range(1000000, 1000200):
                normal = index[label, "normal", seed]
                for field, value in official[seed].items():
                    self.assertEqual(normal[field], value)
                self.assertEqual(normal["random_moves"], "0")
                for mode in ("nudge", "wait"):
                    r = index[label, mode, seed]
                    self.assertEqual(r["level"], "random")
                    self.assertEqual(r["opponents_dead_step"], normal["opponents_dead_step"])
                    if r["opponents_dead_step"]:
                        steps = int(r["steps"]) - int(r["opponents_dead_step"])
                        rng = np.random.default_rng([settings["noise_seed"], seed])
                        draws = rng.random((steps, 2))[:, 0]
                        self.assertEqual(int(r["random_moves"]), int((draws < .10).sum()))
                    else:
                        for field in official[seed]:
                            self.assertEqual(r[field], normal[field])
                        self.assertEqual(r["random_moves"], "0")

        summary = rows(CONTROL / "summary.csv")
        self.assertCountEqual([(r["model"], r["mode"]) for r in summary],
                              [(label, m) for label in [*settings["models"], "all"] for m in MODES])
        for row in summary:
            selected = [g for g in games if row["model"] in ("all", g["model"])
                        and g["mode"] == row["mode"]]
            self.assertEqual(int(row["games"]), len(selected))
            for outcome in ("win", "loss", "draw", "timeout"):
                self.assertEqual(int(row[outcome]), sum(g["outcome"] == outcome for g in selected))
            self.assertEqual(float(row["win_percent"]), 100 * int(row["win"]) / len(selected))
