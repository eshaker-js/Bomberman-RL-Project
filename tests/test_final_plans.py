"""The final run's plan files in experiments/ppo/final (Task 33).

These are the plans that trained the final 10-seed PPO run (main arm, safety
filter on) and the no-filter arm. The tests guard what docs/REPRODUCE.md says
about them:

- every plan still loads with ``rl.run_ppo_seeds.load_plan`` on this code
  (templates with a stand-in folder in place of ``"__PREV__"``);
- each phase of the final chain has exactly the checked config of the plan
  that made seeds 0 and 1 (``lineage/``), so all 10 seeds share one recipe;
- each no-filter plan differs from its main-arm twin only in the safety filter
  (``action_mask`` off) and the trap (``trap_bomb`` off, it needs the filter);
- each phase starts from the variant of the phase before it, and the filled
  files in ``as_run/`` are their template with only the folder written in;
- ``final_chain.py fill`` takes the newest plan folder with the right plan
  name, and writes nothing when there is none, so the next phase fails at once.

Needs numpy, gymnasium, torch and stable-baselines3, like the other plan
runner tests. Nothing trains; ``fill`` runs on fake plan folders in a
temporary folder.
"""

import contextlib
import importlib.util
import io
import json
import os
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
    import torch
except ImportError:  # pragma: no cover - depends on the machine
    torch = None

MISSING = "numpy/gymnasium/torch/stable-baselines3 not installed; test skipped"

if torch is not None:
    from rl.run_ppo_seeds import load_plan

FINAL = ROOT / "experiments" / "ppo" / "final"
PREV = '"__PREV__"'

# phase file stem -> (plan name, the variant it trains, the variant it starts from)
MAIN = {
    "final_A1_t19_seeds234": ("final_t19_seeds234", "trap_mixed", "danger_filter"),
    "final_A2_t20_seeds234": ("final_t20_seeds234", "harder", "trap_mixed"),
    "final_A3_rh_seeds234": ("final_rule_heavy_notrap_seeds234", "rule_heavy_notrap", "harder"),
    "final_B0_t13_seeds56789": ("final_t13_seeds56789", "danger_filter", None),
    "final_B1_t19_seeds56789": ("final_t19_seeds56789", "trap_mixed", "danger_filter"),
    "final_B2_t20_seeds56789": ("final_t20_seeds56789", "harder", "trap_mixed"),
    "final_B3_rh_seeds56789": ("final_rule_heavy_notrap_seeds56789", "rule_heavy_notrap", "harder"),
}
NOFILTER = {
    f"nofilter_{b}{k}_{phase}_seeds{s}": (f"nofilter_{name}_seeds{s}", variant, source)
    for b, s in (("A", "01234"), ("B", "56789"))
    for k, phase, name, variant, source in (
        (0, "t13", "t13", "danger_only", None),
        (1, "t19", "t19", "mixed_nofilter", "danger_only"),
        (2, "t20", "t20", "harder_nofilter", "mixed_nofilter"),
        (3, "rh", "rule_heavy", "rule_heavy_nofilter", "harder_nofilter"))
}
# Final-chain phase -> the plan and variant that made seeds 0 and 1 (and phase 1
# of seeds 2 to 4).
LINEAGE = {
    "final_B0_t13_seeds56789": [("t13_ablation_7M", "danger_filter"),
                                ("t13_filter_seeds234", "danger_filter")],
    "final_A1_t19_seeds234": [("t19_trap_mixed_seeds01", "trap_mixed")],
    "final_B1_t19_seeds56789": [("t19_trap_mixed_seeds01", "trap_mixed")],
    "final_A2_t20_seeds234": [("t20_harder_table_seeds01", "harder")],
    "final_B2_t20_seeds56789": [("t20_harder_table_seeds01", "harder")],
    "final_A3_rh_seeds234": [("t22_notrap_seeds01", "rule_heavy_notrap")],
    "final_B3_rh_seeds56789": [("t22_notrap_seeds01", "rule_heavy_notrap")],
    "nofilter_A0_t13_seeds01234": [("t13_ablation_7M", "danger_only")],
    "nofilter_B0_t13_seeds56789": [("t13_ablation_7M", "danger_only")],
}


def text_of(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load(path: Path) -> dict:
    """The checked plan; a template's ``"__PREV__"`` stands in as runs/prev."""
    return load_plan(text_of(path).replace(PREV, '"runs/prev"'))


def differences(a, b, where=""):
    """Dotted keys whose values differ between two nested dicts."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            out += differences(a.get(key), b.get(key), f"{where}{key}.")
        return out
    return [] if a == b else [where.rstrip(".")]


def load_final_chain():
    spec = importlib.util.spec_from_file_location("final_chain", FINAL / "final_chain.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FilesTest(unittest.TestCase):
    def test_every_file_is_there(self):
        for stem in [*MAIN, *NOFILTER, "timing_test_nofilter"]:
            self.assertTrue((FINAL / f"{stem}.json").is_file(), stem)
        for stem in {name for pairs in LINEAGE.values() for name, _ in pairs}:
            self.assertTrue((FINAL / "lineage" / f"{stem}.json").is_file(), stem)
        for name in ("final_chain.py", "run_nofilter.sh"):
            self.assertTrue((FINAL / name).is_file(), name)

    def test_prev_only_where_a_phase_continues(self):
        for stem, (_, _, source) in {**MAIN, **NOFILTER}.items():
            text = text_of(FINAL / f"{stem}.json")
            # final_A1 continues the existing t13 models of seeds 2-4, a known folder.
            expected = 1 if source and stem != "final_A1_t19_seeds234" else 0
            self.assertEqual(text.count(PREV), expected, stem)

    def test_as_run_is_the_template_with_the_folder_written_in(self):
        filled = sorted(p.stem for p in (FINAL / "as_run").glob("*.json"))
        expected = sorted(stem for stem in {**MAIN, **NOFILTER}
                          if PREV in text_of(FINAL / f"{stem}.json"))
        self.assertEqual(filled, expected)
        for stem in filled:
            template = text_of(FINAL / f"{stem}.json")
            ran = text_of(FINAL / "as_run" / f"{stem}.json")
            head, tail = template.split(PREV)
            self.assertTrue(ran.startswith(head) and ran.endswith(tail), stem)
            folder = json.loads(ran[len(head):len(ran) - len(tail)])
            self.assertRegex(folder, r"^runs/\d{8}-\d{6}-\d{6}_ppo-plan_seed\d$", stem)


@unittest.skipIf(torch is None, MISSING)
class PlansLoadTest(unittest.TestCase):
    def test_every_plan_loads(self):
        paths = [*FINAL.glob("*.json"), *(FINAL / "as_run").glob("*.json"),
                 *(FINAL / "lineage").glob("*.json")]
        self.assertEqual(len(paths), 32)  # 16 plans, 11 filled, 5 lineage
        for path in paths:
            with self.subTest(path.name):
                load(path)

    def test_names_variants_and_chain(self):
        for stem, (name, variant, source) in {**MAIN, **NOFILTER}.items():
            with self.subTest(stem):
                plan = load(FINAL / f"{stem}.json")
                self.assertEqual(plan["name"], name)
                self.assertEqual(list(plan["variants"]), [variant])
                if source is None:
                    self.assertNotIn("start_from", plan)
                else:
                    self.assertEqual(plan["start_from"][variant]["variant"], source)
                    self.assertEqual(plan["start_from"][variant]["file"], "model")

    def test_final_phases_equal_the_plans_of_seeds_0_and_1(self):
        for stem, sources in LINEAGE.items():
            plan = load(FINAL / f"{stem}.json")
            (config,) = plan["variants"].values()
            for source, variant in sources:
                with self.subTest(stem, source=source):
                    old = load(FINAL / "lineage" / f"{source}.json")
                    self.assertEqual(differences(config, old["variants"][variant]), [])

    def test_no_filter_arm_differs_only_in_filter_and_trap(self):
        for stem, (_, variant, source) in NOFILTER.items():
            if source is None:
                continue  # phase 1 is checked against t13_ablation_7M danger_only
            twin = stem.replace("nofilter_", "final_").replace("seeds01234", "seeds234")
            with self.subTest(stem):
                (config,) = load(FINAL / f"{stem}.json")["variants"].values()
                (main,) = load(FINAL / f"{twin}.json")["variants"].values()
                self.assertEqual(config["env"]["action_mask"], "off")
                self.assertFalse(config["env"]["trap_bomb"])
                self.assertEqual(main["env"]["action_mask"], "cautious")
                allowed = {"env.action_mask", "env.trap_bomb"}
                self.assertLessEqual(set(differences(config, main)), allowed)


class FinalChainTest(unittest.TestCase):
    def setUp(self):
        self.chain = load_final_chain()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, cwd)
        self.template = self.root / "plans" / "next.json"
        self.template.parent.mkdir()
        self.template.write_text('{"start_from": {"plan_dir": "__PREV__"}}', encoding="utf-8")

    def plan_dir(self, folder: str, name: str):
        d = self.root / "runs" / folder
        d.mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps({"plan": {"name": name}}), encoding="utf-8")

    def fill(self, name: str) -> int:
        with contextlib.redirect_stdout(io.StringIO()):
            return self.chain.fill(str(self.template), name)

    def test_fill_takes_the_newest_folder_of_that_name(self):
        self.plan_dir("20261201-000000-000000_ppo-plan_seed0", "prev")
        self.plan_dir("20261202-000000-000000_ppo-plan_seed0", "prev")
        self.plan_dir("20261203-000000-000000_ppo-plan_seed0", "other")
        self.assertEqual(self.fill("prev"), 0)
        out = json.loads((self.root / "plans" / "filled" / "next.json").read_text(encoding="utf-8"))
        self.assertEqual(out["start_from"]["plan_dir"], "runs/20261202-000000-000000_ppo-plan_seed0")

    def test_fill_writes_nothing_without_a_folder(self):
        self.plan_dir("20261201-000000-000000_ppo-plan_seed0", "prev")
        self.assertEqual(self.fill("prev"), 0)
        self.assertEqual(self.fill("missing"), 1)
        # The old filled copy is gone too, so run_ppo_seeds can't start from it.
        self.assertFalse((self.root / "plans" / "filled" / "next.json").exists())


if __name__ == "__main__":
    unittest.main()
