import json
import unittest
from dataclasses import replace
from itertools import repeat

from experiments.dqn.d22_control import REFERENCE, control_config, reference_games
from experiments.dqn.mctgwod.smoke import rows
from experiments.dqn.mctgwod.train import PLAN, dqn, read

OUT = REFERENCE.parent / "d22_control"


class ControlTest(unittest.TestCase):
    def test_match_arm_a(self):
        for seed in range(3):
            model = read(REFERENCE / "experiment.json")["models"][str(seed)]
            cfg = control_config(seed, model)
            dqn.check_config(replace(cfg, device="cpu"), seed)
            data = json.loads(json.dumps(dqn.config_to_dict(cfg)))
            data["opponents"] = "random"
            for i, stage in enumerate(data["stages"]):
                stage["opponents"] = ("random", "rule", "noisy25", "random", "rule")[i % 5]
            self.assertEqual(data, read(REFERENCE / "configs" / f"seed{seed}_A.json"))

    def test_d22_rounding(self):
        cfg = control_config(0, read(REFERENCE / "experiment.json")["models"]["0"])
        original = dqn.load_json_config(PLAN)
        self.assertEqual(len(original.stages) % 4, 0)
        self.assertEqual(cfg.total_timesteps, 3_000_000)
        self.assertEqual(len(cfg.stages), 30)
        for i, stage in enumerate(cfg.stages):
            self.assertEqual(stage.timesteps, 100_000)
            self.assertEqual(stage.opponents, original.stages[i // 5].opponents)

        def labels(plan):
            for stage in plan.stages:
                yield from repeat(stage.opponents, stage.timesteps)

        changes = sum(a != b for a, b in zip(labels(original), labels(cfg)))
        self.assertEqual(changes, 2880)

    def test_reference(self):
        games = list(reference_games())
        self.assertEqual(len(games), 1500)
        self.assertEqual(len({(g["arm"], g["training_seed"], g["level"], g["seed"])
                              for g in games}), 1500)
        self.assertEqual({g["seed"] for g in games}, set(range(2000000, 2000050)))

    def test_archived_control(self):
        games = rows(OUT / "final/games.csv")
        self.assertEqual([g for g in games if g["arm"] != "old"],
                         [g for g in rows(REFERENCE / "final/games.csv") if g["arm"] in ("A", "D22")])
        index = {(g["arm"], g["training_seed"], g["level"], g["seed"]): g for g in games}
        self.assertEqual(len(games), 2250)
        self.assertEqual(len(index), len(games))
        validation = rows(OUT / "validation_games.csv")
        self.assertEqual(len(validation), 1800)
        for g in validation:
            if g.pop("timesteps") == "3000000":
                self.assertEqual(g, index["old", g["training_seed"], g["level"], g["seed"]])
        for p in rows(OUT / "final/paired.csv"):
            pairs = [(index[p["reference"], s, level, seed], g)
                     for (arm, s, level, seed), g in index.items()
                     if arm == p["arm"] and p["level"] in (level, "overall")]
            self.assertEqual(len(pairs), int(p["games"]))
            delta = [(b["outcome"] == "win") - (a["outcome"] == "win") for a, b in pairs]
            self.assertEqual(delta.count(1), int(p["gained"]))
            self.assertEqual(delta.count(-1), int(p["lost"]))
            self.assertAlmostEqual(100 * sum(delta) / len(pairs), float(p["delta_pp"]))
