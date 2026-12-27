"""Regression tests and offline checks for the five development experiments."""

import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.dqn import adaptive_epsilon as adaptive
from experiments.dqn import epsilon_pilot as pilot
from experiments.dqn import loop_pilot as loop
from experiments.dqn import masked_baselines as masked
from rl.observation import OPPONENTS
from rl.seeds import EVAL_SEEDS

DATA = Path("docs/figures/data/dqn_diagnostics")


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class DiagnosticsTest(unittest.TestCase):
    def test_published_data(self):
        self.assertFalse(any(m in EVAL_SEEDS for m in pilot.MAPS))
        config = json.loads((DATA / "05_masked/config.json").read_text())
        saved, arms = masked.previous(config)
        self.assertEqual(len(saved), 16)
        counts = {}
        total = 0
        for folder in sorted(DATA.glob("0*")):
            cfg = json.loads((folder / "config.json").read_text())
            for source, digest in cfg.get("input_sha256", {}).items():
                self.assertEqual(hashlib.sha256(Path(source).read_bytes()).hexdigest(), digest)
            for r in read(folder / "summary.csv"):
                if "epsilon" in r:
                    name = f"games_{float(r['epsilon']):.3f}.csv"
                else:
                    name = f"games_{r['level']}_{r.get('baseline', r.get('policy'))}.csv"
                rows = read(folder / name)
                self.assertEqual(len(rows), 500)
                self.assertEqual({(int(g.get("stream_id", g["training_seed"])), int(g["map_seed"]))
                                  for g in rows}, adaptive.KEYS)
                outcomes = Counter(g["outcome"] for g in rows)
                for outcome in pilot.OUTCOMES:
                    self.assertEqual(outcomes[outcome], int(r[outcome]))
                if "baseline" in r:
                    counts[masked.CONTROLS[r["baseline"]], r["level"]] = outcomes["win"]
                total += len(rows)
        self.assertEqual(total, 13000)
        counts.update({k: sum(r["outcome"] == "win" for r in group.values())
                       for k, group in arms.items()})
        for r in read(DATA / "05_masked/combined.csv"):
            a, b = (counts[r["policy"], l] for l in ("random", "rule"))
            self.assertEqual((a/5, b/5, (a+b)/10), tuple(float(r[k]) for k in
                             ("random_win_pct", "rule_win_pct", "equal_weight_win_pct")))

    def test_loop_window_masks_ties_and_resets(self):
        loop.controlled()

    def test_phase_and_rng(self):
        env = SimpleNamespace(episode_seed=pilot.MAPS.start, config=SimpleNamespace(max_steps=800),
                              action_masks=lambda: np.array([0, 1, 0, 1, 0, 1], dtype=bool))
        greedy = SimpleNamespace(reset=lambda: None, act=lambda obs, state: 3)
        ref = adaptive.AdaptivePolicy(greedy, env, 1, "B")
        policies = [loop.LoopPolicy(greedy, env, 1, n) for n in loop.POLICIES]
        for p in [ref, *policies]:
            p.reset()
        obs = np.zeros((22, 11, 11), dtype=np.float32)
        obs[OPPONENTS, 0, 1] = 1
        for step in range(100):
            state = dict(steps=step)
            action = ref.act(obs, state)
            for p in policies:
                self.assertEqual(action, p.act(obs, state))
                self.assertFalse(p.detector.trace)
                self.assertEqual(ref.explorations, p.explorations)
        obs[OPPONENTS] = 0
        for step in range(100, 104):
            state = dict(steps=step)
            self.assertEqual(ref.act(obs, state), policies[2].act(obs, state))
        self.assertEqual(ref.epsilon, .10)
        guard = masked.CombatOnly(greedy)
        guard.reset()
        with self.assertRaises(RuntimeError):
            guard.act(obs, state)
        random = pilot.EpsilonPolicy(masked.CombatOnly(None), env, 1, 1.0)
        random.reset()
        self.assertTrue(env.action_masks()[random.act(obs, state)])
        self.assertEqual(random.greedy.calls, 0)


if __name__ == "__main__":
    unittest.main()
