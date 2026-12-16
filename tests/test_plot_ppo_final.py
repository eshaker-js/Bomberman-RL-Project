"""The final PPO figures (Task 35, ``rl.plot_ppo_final``).

- ``collect`` finds the final plan folders by plan name (the newest wins),
  joins the 4 phases of a seed into one curve, and picks up the protocol
  evaluations: the one after every phase, and the final models played with
  the filter switched (filter off for the main arm, ``cautious`` added for
  the no-filter arm);
- the summaries the figures draw (win rates per seed, how the games ended);
- ``plot`` writes the 5 figures from the two CSV files alone;
- the data committed in docs/figures/data matches the published numbers
  (91.7% against rule bots over 10 seeds, the 2 x 2).

The run folders are fake, in a temporary folder: nothing trains or plays.
Needs numpy, gymnasium, torch and stable-baselines3 (``rl.run_ppo_seeds``),
and matplotlib for the drawing test.
"""

import csv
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
    import numpy  # noqa: F401
    import stable_baselines3  # noqa: F401
    import torch  # noqa: F401
    from rl import plot_ppo_final as ppf
except ImportError:  # pragma: no cover - depends on the machine
    ppf = None

try:
    import matplotlib  # noqa: F401
except ImportError:  # pragma: no cover
    matplotlib = None

DATA = ROOT / "docs" / "figures" / "data"
LEVELS = ("random", "noisy50", "noisy25", "noisy10", "rule")
CURVE_HEADER = ["timesteps", "games", "win", "loss", "draw", "timeout", "self_kills", "kills"]


def protocol_row(level: str, win: int, games: int = 200, timeout: int = 0,
                 self_kills: int = 0) -> dict:
    loss = games - win - timeout
    return {"level": level, "games": games, "win": win, "loss": loss, "draw": 0,
            "timeout": timeout, "self_kills": self_kills, "kills": 0}


def write_eval(folder: Path, run: str, mask: str, wins: int, timeout: int = 0,
               self_kills: int = 0) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows = [protocol_row(level, wins, timeout=timeout, self_kills=self_kills)
            for level in LEVELS]
    rows.append(protocol_row("total", wins * 5, games=1000))
    (folder / "eval.json").write_text(json.dumps(
        {"settings": {"run": run, "action_mask": mask, "trap_bomb": False}, "rows": rows}))


def make_plan(runs: Path, stamp: str, name: str, variant: str, seeds: list,
              phase_steps: int, win: int, mask: str) -> dict:
    """A fake plan folder with one finished run (and its protocol eval) per seed."""
    plan_dir = runs / f"{stamp}_ppo-plan_seed{seeds[0]}"
    plan_dir.mkdir(parents=True)
    (plan_dir / "plan.json").write_text(json.dumps(
        {"plan": {"name": name, "variants": {variant: {"eval_opponents": "rule"}}}}))
    status = [["variant", "seed", "status", "run_dir", "eval_dir", "note"]]
    run_dirs = {}
    for seed in seeds:
        run_rel = f"{variant}/seed{seed}/{stamp}_ppo_seed{seed}"
        eval_rel = f"{variant}/seed{seed}/{stamp}_eval-protocol_seed1000000"
        run_dir = plan_dir / run_rel
        run_dir.mkdir(parents=True)
        with open(run_dir / "eval_curve.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(CURVE_HEADER)
            for step, w in ((0, 0), (phase_steps // 2, win // 4), (phase_steps, win // 4)):
                writer.writerow([step, 50, w, 50 - w, 0, 0, 0, 0])
        write_eval(plan_dir / eval_rel, f"runs\\{plan_dir.name}\\{run_rel}", mask, win)
        status.append([variant, seed, "done", run_rel.replace("/", "\\"),
                       eval_rel.replace("/", "\\"), ""])
        run_dirs[seed] = f"runs\\{plan_dir.name}\\{run_rel}".replace("/", "\\")
    with open(plan_dir / "status.csv", "w", newline="") as handle:
        csv.writer(handle).writerows(status)
    return run_dirs


def make_final_run(runs: Path) -> dict:
    """Every plan of ``FINAL_PLANS`` with its seeds; ``{(arm, seed): final run}``."""
    finals = {}
    for i, (name, (arm, phase, variant)) in enumerate(ppf.FINAL_PLANS.items()):
        if name.endswith("seeds01"):
            seeds = [0, 1]
        elif name == "t13_ablation_7M":
            seeds = [0, 1]
        elif name.endswith("seeds234"):
            seeds = [2, 3, 4]
        elif name.endswith("seeds01234"):
            seeds = [0, 1, 2, 3, 4]
        else:
            seeds = [5, 6, 7, 8, 9]
        mask = "cautious" if arm == "filter" else "off"
        win = 40 * phase if arm == "filter" else 0
        runs_of_plan = make_plan(runs, f"20261201-{i:06d}-000000", name, variant, seeds,
                                 1000 * phase, win, mask)
        if phase == 4:
            finals.update({(arm, s): r for s, r in runs_of_plan.items()})
    return finals


@unittest.skipIf(ppf is None, "needs numpy, gymnasium, torch and stable-baselines3")
class TestCollect(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runs = Path(self.tmp.name) / "runs"
        self.finals = make_final_run(self.runs)
        # The final models played with the filter switched: filter off for the
        # main arm, the cautious filter for the no-filter arm. Plus noise: an
        # eval of a final model with its own filter (not a switch) and one of
        # an unrelated run, both to be ignored.
        for i, ((arm, seed), run) in enumerate(sorted(self.finals.items())):
            mask = "off" if arm == "filter" else "cautious"
            write_eval(self.runs / f"20261215-{i:06d}-000000_eval-protocol_seed1000000",
                       run, mask, wins=0, self_kills=190 if arm == "filter" else 10,
                       timeout=0 if arm == "filter" else 160)
        write_eval(self.runs / "20261215-900000-000000_eval-protocol_seed1000000",
                   self.finals[("filter", 0)], "cautious", wins=1)
        write_eval(self.runs / "20261215-900001-000000_eval-protocol_seed1000000",
                   "runs\\somewhere\\else", "off", wins=1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rows(self):
        curves, evals = ppf.collect(self.runs)
        # 2 arms x 10 seeds x 4 phases x 3 curve points
        self.assertEqual(len(curves), 2 * 10 * 4 * 3)
        # (2 arms x 10 seeds x 4 phases + 20 switched) x 5 levels
        self.assertEqual(len(evals), (2 * 10 * 4 + 20) * 5)
        played = {(r["arm"], r["played_with"]) for r in evals if r["phase"] == 4}
        self.assertEqual(played, {("filter", "cautious"), ("filter", "off"),
                                  ("nofilter", "off"), ("nofilter", "cautious")})
        self.assertNotIn("20261215-900000-000000_eval-protocol_seed1000000",
                         {r["eval_dir"] for r in evals})

    def test_phases_join_into_one_curve(self):
        curves, _ = ppf.collect(self.runs)
        seed3 = [r for r in curves if r["arm"] == "filter" and r["seed"] == 3]
        # Phase p is 1000 * p steps long, so phase 4 starts at 1000 + 2000 + 3000.
        starts = {r["phase"]: r["total_steps"] for r in seed3 if r["steps"] == 0}
        self.assertEqual(starts, {1: 0, 2: 1000, 3: 3000, 4: 6000})
        self.assertEqual(max(r["total_steps"] for r in seed3), 10000)

    def test_newest_plan_folder_wins(self):
        newer = make_plan(self.runs, "20261231-000000-000000", "final_t13_seeds56789",
                          "danger_filter", [5, 6, 7, 8, 9], 1000, 200, "cautious")
        _, evals = ppf.collect(self.runs)
        rates = ppf.seed_rates(evals, "filter", 1, "rule", "cautious")
        self.assertEqual(rates[5], 1.0)
        self.assertEqual(rates[2], 40 / 200)
        self.assertTrue(newer)

    def test_missing_plan_is_an_error(self):
        plan = next(p for p in self.runs.glob("*_ppo-plan_seed*")
                    if "t22_notrap_seeds01" in (p / "plan.json").read_text())
        (plan / "plan.json").unlink()
        with self.assertRaises(FileNotFoundError):
            ppf.collect(self.runs)

    def test_endings_add_up(self):
        _, evals = ppf.collect(self.runs)
        rows = [{k: str(v) for k, v in r.items()} for r in evals]  # as read from the CSV
        for arm, played, _ in ppf.TWO_BY_TWO:
            shares = ppf.endings(rows, arm, played)
            total = sum(shares[k] for k in ppf.ENDING_COLORS)
            self.assertAlmostEqual(total, 1.0)
            self.assertEqual(shares["games"], 2000)
        self.assertAlmostEqual(ppf.endings(rows, "filter", "off")["self-kill"], 0.95)
        self.assertAlmostEqual(ppf.endings(rows, "nofilter", "cautious")["timeout"], 0.8)

    @unittest.skipIf(matplotlib is None, "matplotlib not installed")
    def test_plot_from_csv_only(self):
        data = Path(self.tmp.name) / "data"
        out = Path(self.tmp.name) / "figures"
        ppf.main(["collect", str(self.runs), "--data", str(data)])
        paths = ppf.main(["plot", "--data", str(data), "--out", str(out)])
        self.assertEqual([p.name for p in paths], [name for name, _, _ in ppf.FIGURES])
        for path in paths:
            self.assertGreater(path.stat().st_size, 10_000, path)


@unittest.skipIf(ppf is None, "needs numpy, gymnasium, torch and stable-baselines3")
class TestHelpers(unittest.TestCase):
    def test_pct_rounds_like_the_reports(self):
        self.assertEqual(ppf.pct(0.9165), "91.7%")
        self.assertEqual(ppf.pct(0.0005), "0.05%")
        self.assertEqual(ppf.pct(0.005), "0.5%")
        self.assertEqual(ppf.pct(0.0), "0.0%")
        self.assertEqual(ppf.pct(1.0), "100.0%")

    def test_mean_ci(self):
        mean, low, high = ppf.mean_ci([0.9, 1.0])
        self.assertAlmostEqual(mean, 0.95)
        self.assertLess(low, mean)
        self.assertGreater(high, mean)
        self.assertEqual(ppf.mean_ci([0.5]), (0.5, "", ""))


@unittest.skipIf(ppf is None, "needs numpy, gymnasium, torch and stable-baselines3")
@unittest.skipUnless((DATA / "evals.csv").is_file(), "no docs/figures/data")
class TestCommittedData(unittest.TestCase):
    """The data behind docs/figures, against the numbers in docs/REPRODUCE.md."""

    @classmethod
    def setUpClass(cls):
        cls.evals = ppf.read_rows(DATA / "evals.csv")
        cls.curves = ppf.read_rows(DATA / "training_curves.csv")

    def test_ten_seeds_everywhere(self):
        for arm in ppf.ARMS:
            for phase in ppf.PHASES:
                rates = ppf.seed_rates(self.evals, arm, phase, "rule", ppf.as_trained(arm))
                self.assertEqual(sorted(rates), list(range(10)), (arm, phase))
            seeds = {r["seed"] for r in self.curves if r["arm"] == arm}
            self.assertEqual(len(seeds), 10)

    def test_published_numbers(self):
        rates = ppf.seed_rates(self.evals, "filter", 4, "rule", "cautious")
        mean, low, high = ppf.mean_ci(list(rates.values()))
        self.assertEqual((ppf.pct(mean), ppf.pct(low), ppf.pct(high)),
                         ("91.7%", "89.4%", "93.9%"))
        # Mean of 10 seeds after each phase (the reports: 0.4, 46.0, 82.5, 91.7).
        for phase, expected in zip(ppf.PHASES, (0.004, 0.4605, 0.8245, 0.9165)):
            rates = ppf.seed_rates(self.evals, "filter", phase, "rule", "cautious")
            self.assertAlmostEqual(ppf.mean_ci(list(rates.values()))[0], expected)
        self.assertEqual(ppf.endings(self.evals, "filter", "off")["win"], 0.0)
        self.assertAlmostEqual(ppf.endings(self.evals, "nofilter", "off")["win"], 0.0005)
        self.assertEqual(ppf.endings(self.evals, "nofilter", "cautious")["win"], 0.0)


if __name__ == "__main__":
    unittest.main()
