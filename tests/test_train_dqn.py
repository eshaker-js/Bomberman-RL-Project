"""The DQN training loop of ``rl.train_dqn`` on the real game, with tiny sizes.

- updates start after ``learning_starts`` with no backlog, then exactly
  ``gradient_steps`` per ``train_freq`` transitions;
- every action (random warm-up, epsilon-greedy) is allowed by the filter's
  mask of the state it is taken in, also right after an auto-reset;
- every replay row's next observation, next mask and ``terminated`` belong
  to the step that produced them, across auto-resets: a truncation
  bootstraps, a ``reward.timeout`` end does not;
- the target network is never optimised and is a copy of the online
  network after each sync;
- an evaluation during training changes nothing in training;
- snapshots restore everything; an interrupted snapshot write leaves the
  previous snapshot usable; pause, Ctrl+C and resume through the command
  line;
- stages, checkpoints, ``init_model``, the evaluation scripts on a DQN run,
  closed files, a subproc run and (with a GPU) a CUDA run.

Needs numpy, gymnasium, torch and stable-baselines3, like the other RL tests.
Only few-step runs, in temporary folders.
"""

import contextlib
import csv
import dataclasses
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import gymnasium  # noqa: F401
    import numpy as np
    import stable_baselines3  # noqa: F401
    import torch
except ImportError:  # pragma: no cover - depends on the machine
    torch = None

MISSING = "numpy/gymnasium/torch/stable-baselines3 not installed; test skipped"
CUDA = torch is not None and torch.cuda.is_available()
NO_CUDA = "CUDA not available (no NVIDIA GPU or a CPU-only torch build)"

if torch is not None:
    from rl import train_dqn
    from rl.config import DQNConfig, apply_overrides
    from rl.curriculum import stage_seed
    from rl.dqn import compress, load_dqn_policy, read_model
    from rl.eval_protocol import run_protocol
    from rl.evaluate_agent import detect_kind
    from rl.evaluate_agent import main as evaluate_main
    from rl.seeds import TRAIN_EVAL_SEEDS
    from rl.train_dqn import CsvLog, DQNInfo, DQNTrainer, find_snapshot

TINY = {"n_envs": 2, "total_timesteps": 400, "buffer_size": 400, "learning_starts": 64,
        "batch_size": 16, "train_freq": 4, "target_update_interval": 100,
        "exploration_transitions": 200, "conv_channels": [8, 8, 8], "features_dim": 32,
        "net_arch": [32], "log_every": 50,
        "env": {"max_steps": 40, "danger_obs": True, "action_mask": "cautious"}}


def tiny(**changes) -> "DQNConfig":
    values = json.loads(json.dumps(TINY))
    for key, value in changes.items():
        if key == "env":
            values["env"].update(value)
        else:
            values[key] = value
    return apply_overrides(DQNConfig(), values)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def read_csv(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@unittest.skipIf(torch is None, MISSING)
class TrainerTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.addCleanup(self._tmp.cleanup)

    def trainer(self, cfg, seed=0, run_dir=None) -> "DQNTrainer":
        trainer = DQNTrainer(cfg, seed, run_dir)
        self.addCleanup(trainer.close)
        return trainer


class UpdateScheduleTest(TrainerTestCase):
    def test_no_updates_and_no_backlog_during_warmup(self):
        cfg = tiny(learning_starts=64, train_freq=4, gradient_steps=1)
        trainer = self.trainer(cfg)
        trainer.open_envs()
        trainer.run_steps(64)
        self.assertEqual(trainer.gradient_updates, 0)
        self.assertEqual(trainer.pending, 0)
        for _ in range(40):
            trainer.step()
            expected = (trainer.num_timesteps - 64) // 4
            self.assertEqual(trainer.gradient_updates, expected)

    def test_gradient_steps_and_odd_learning_starts(self):
        cfg = tiny(learning_starts=65, train_freq=6, gradient_steps=3)
        trainer = self.trainer(cfg)
        trainer.open_envs()
        trainer.run_steps(64)
        self.assertEqual(trainer.gradient_updates, 0)
        trainer.run_steps(100)
        self.assertEqual(trainer.num_timesteps, 164)
        self.assertEqual(trainer.gradient_updates, 3 * ((164 - 65) // 6))

    def test_target_network_is_never_optimised(self):
        cfg = tiny(target_update_interval=100)
        trainer = self.trainer(cfg)
        optimised = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
        self.assertFalse(optimised & {id(p) for p in trainer.target.parameters()})
        self.assertTrue(all(not p.requires_grad for p in trainer.target.parameters()))
        trainer.open_envs()
        trainer.run_steps(100)  # sync at exactly 100
        self.assertEqual(trainer.target_updates, 1)
        synced = {k: v.clone() for k, v in trainer.target.state_dict().items()}
        for name, value in trainer.online.state_dict().items():
            self.assertTrue(torch.equal(value, synced[name]), name)
        trainer.run_steps(60)  # updates, no sync
        self.assertGreater(trainer.gradient_updates, 0)
        for name, value in trainer.target.state_dict().items():
            self.assertTrue(torch.equal(value, synced[name]), name)
        self.assertFalse(all(torch.equal(v, synced[k])
                             for k, v in trainer.online.state_dict().items()))
        trainer.run_steps(40)  # 200: second sync
        self.assertEqual(trainer.target_updates, 2)


class RecordingTest(TrainerTestCase):
    """Record what each env really returned, then compare it with the replay rows."""

    def record(self, trainer, steps):
        events: dict = {}
        real_reset, real_step = DQNInfo.reset, DQNInfo.step
        checks = []

        def reset(env, **kwargs):
            obs, info = real_reset(env, **kwargs)
            events.setdefault(id(env), []).append(("reset", obs.copy(), info["action_mask"]))
            return obs, info

        def step(env, action):
            # The trainer's acting mask must be the filter's mask of this state.
            checks.append((np.asarray(env.unwrapped.action_masks()), int(action)))
            obs, reward, terminated, truncated, info = real_step(env, action)
            events.setdefault(id(env), []).append(
                ("step", obs.copy(), info["action_mask"], terminated, truncated, int(action)))
            return obs, reward, terminated, truncated, info

        with mock.patch.object(DQNInfo, "reset", reset), mock.patch.object(DQNInfo, "step", step):
            trainer.open_envs()
            order = [id(env) for env in trainer.vec.envs]
            trainer.run_steps(steps)
        return [events[key] for key in order], checks

    def check_alignment(self, cfg, steps=300):
        trainer = self.trainer(cfg)
        per_env, checks = self.record(trainer, steps)
        for mask, action in checks:
            self.assertTrue(mask[action], f"action {action} not allowed by {mask}")
        replay, n = trainer.replay, cfg.n_envs
        ends = {"terminated": 0, "truncated": 0}
        for i, events in enumerate(per_env):
            previous = None
            k = 0
            for event in events:
                if event[0] == "reset":
                    previous = event
                    continue
                _, obs, mask, terminated, truncated, action = event
                row = k * n + i
                self.assertTrue(np.array_equal(replay.obs[row], compress(previous[1])), row)
                self.assertTrue(previous[2][action])
                self.assertEqual(replay.actions[row], action)
                self.assertTrue(np.array_equal(replay.next_obs[row], compress(obs)), row)
                self.assertTrue(np.array_equal(replay.next_masks[row], mask), row)
                self.assertEqual(bool(replay.terminated[row]), bool(terminated), row)
                ends["terminated"] += bool(terminated)
                ends["truncated"] += bool(truncated)
                previous = event
                k += 1
        self.assertEqual(replay.size, steps)
        return ends

    def test_rows_line_up_across_truncations(self):
        ends = self.check_alignment(tiny(opponents="idle", eval_opponents="random"))
        self.assertGreater(ends["truncated"], 0)  # truncations happened and bootstrap

    def test_timeout_penalty_ends_as_terminated(self):
        ends = self.check_alignment(tiny(opponents="idle", eval_opponents="random", env={"reward": {"timeout": -1.0}}))
        self.assertEqual(ends["truncated"], 0)
        self.assertGreater(ends["terminated"], 0)

    def test_greedy_actions_respect_the_masks_too(self):
        cfg = tiny(opponents="random", learning_starts=16, exploration_initial_eps=0.0,
                   exploration_final_eps=0.0, random_warmup=False)
        self.check_alignment(cfg, steps=200)

    def test_bomb_placed_matches_the_engine(self):
        trainer = self.trainer(tiny(opponents="idle", eval_opponents="random"))
        placed, real_step = [], DQNInfo.step

        def step(env, action):
            before = len([b for b in env.unwrapped.state["bombs"] if b["owner"] == 0])
            out = real_step(env, action)
            after = len([b for b in env.unwrapped.state["bombs"] if b["owner"] == 0])
            if not (out[2] or out[3]):
                placed.append((out[4]["bomb_placed"], after > before))
            return out

        with mock.patch.object(DQNInfo, "step", step):
            trainer.open_envs()
            trainer.run_steps(300)
        self.assertTrue(any(p for p, _ in placed))
        for reported, real in placed:
            self.assertEqual(reported, real)


class EvaluationIsolationTest(TrainerTestCase):
    def test_evaluation_changes_nothing_in_training(self):
        cfg = tiny(eval_games=2)
        runs = []
        for evaluate in (False, True):
            trainer = self.trainer(cfg)
            trainer.open_envs()
            trainer.run_steps(120)
            if evaluate:
                folder = self.tmp / "eval"
                folder.mkdir()
                trainer.files["curve"] = CsvLog(folder / "c.csv", train_dqn.CURVE_FIELDS)
                trainer.files["games"] = CsvLog(folder / "g.csv", train_dqn.CURVE_GAME_FIELDS)
                torch_state = torch.get_rng_state()
                trainer.evaluate()
                self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
                for log in trainer.files.values():
                    log.close()
                trainer.files = {}
                seeds = [int(r["seed"]) for r in read_csv(folder / "g.csv")]
                self.assertEqual(seeds, [TRAIN_EVAL_SEEDS.start, TRAIN_EVAL_SEEDS.start + 1])
            runs.append(trainer)
        a, b = runs
        self.assertEqual(a.rng.bit_generator.state, b.rng.bit_generator.state)
        # Both go on with their own training envs: the same transitions and weights.
        for trainer in runs:
            trainer.run_steps(80)
        self.assertEqual(a.rng.bit_generator.state, b.rng.bit_generator.state)
        self.assertEqual(a.gradient_updates, b.gradient_updates)
        for name in ("obs", "actions", "rewards", "next_masks"):
            self.assertTrue(np.array_equal(getattr(a.replay, name), getattr(b.replay, name)))
        for name, value in a.online.state_dict().items():
            self.assertTrue(torch.equal(value, b.online.state_dict()[name]), name)


class SnapshotTest(TrainerTestCase):
    def test_restore_brings_back_everything(self):
        run = self.tmp / "run"
        run.mkdir()
        cfg = tiny()
        a = self.trainer(cfg, run_dir=run)
        a.open_envs()
        a.run_steps(150)
        a.write_snapshot()
        b = self.trainer(cfg, run_dir=run)
        b.restore(find_snapshot(run))
        for net in ("online", "target"):
            for name, value in getattr(a, net).state_dict().items():
                self.assertTrue(torch.equal(value, getattr(b, net).state_dict()[name]))
        sa, sb = a.optimizer.state_dict()["state"], b.optimizer.state_dict()["state"]
        self.assertEqual(sa.keys(), sb.keys())
        for key in sa:
            for field in ("exp_avg", "exp_avg_sq", "step"):
                self.assertTrue(torch.equal(sa[key][field], sb[key][field]))
        for name in ("obs", "next_obs", "actions", "rewards", "terminated", "next_masks"):
            self.assertTrue(np.array_equal(getattr(a.replay, name), getattr(b.replay, name)))
        self.assertEqual((a.replay.size, a.replay.pos), (b.replay.size, b.replay.pos))
        counters_a, counters_b = a.counters(), b.counters()
        for key in ("num_timesteps", "gradient_updates", "target_updates", "pending",
                    "target_block", "stage", "next_log_at", "totals"):
            self.assertEqual(counters_a[key], counters_b[key], key)
        self.assertEqual(b.resume_count, a.resume_count + 1)
        self.assertEqual(a.rng.random(), b.rng.random())

    def test_an_interrupted_write_keeps_the_previous_snapshot(self):
        run = self.tmp / "run"
        run.mkdir()
        trainer = self.trainer(tiny(), run_dir=run)
        trainer.open_envs()
        trainer.run_steps(80)
        trainer.write_snapshot()
        trainer.run_steps(40)
        # Crash while writing the new snapshot's files.
        with mock.patch.object(train_dqn.torch, "save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                trainer.write_snapshot()
        found = find_snapshot(run)
        self.assertEqual(found.name, "resume")
        self.assertEqual(json.loads((found / "complete.json").read_text())["num_timesteps"], 80)
        # Crash between the two renames: resume/ is gone, resume.old/ is used.
        real_rename = Path.rename
        calls = []

        def rename(path, target):
            calls.append(path.name)
            if path.name == "resume.tmp":
                raise OSError("power cut")
            return real_rename(path, target)

        with mock.patch.object(Path, "rename", rename):
            with self.assertRaises(OSError):
                trainer.write_snapshot()
        found = find_snapshot(run)
        self.assertEqual(found.name, "resume.old")
        self.assertEqual(json.loads((found / "complete.json").read_text())["num_timesteps"], 80)
        restored = self.trainer(tiny(), run_dir=run)
        restored.restore(found)
        self.assertEqual(restored.num_timesteps, 80)
        # The next good write cleans up.
        trainer.write_snapshot()
        self.assertEqual(sorted(p.name for p in run.iterdir() if p.name.startswith("resume")),
                         ["resume"])


class CommandLineTest(TrainerTestCase):
    def write_config(self, **changes) -> Path:
        values = json.loads(json.dumps(TINY))
        values.update({"eval_every": 200, "eval_games": 2, "checkpoint_every": 100,
                       "checkpoint_keep_every": 200, "_comment": "ignored"})
        values.update(changes)
        path = self.tmp / "config.json"
        path.write_text(json.dumps(values))
        return path

    def main(self, *args):
        with quiet():
            return train_dqn.main([*map(str, args), "--quiet"])

    def test_full_run_files(self):
        config = self.write_config()
        run, status = self.main("--config", config, "--seed", "3", "--runs-dir", self.tmp)
        self.assertEqual(status, "finished")
        self.assertTrue(run.name.endswith("_dqn_seed3"))
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual((meta["kind"], meta["algorithm"]), ("dqn", "DQN"))
        self.assertIsNotNone(meta["finished_at"])
        self.assertEqual(meta["summary"]["timesteps"], 400)
        config_json = json.loads((run / "config.json").read_text())
        self.assertNotIn("_comment", config_json)
        progress = read_csv(run / "progress.csv")
        self.assertEqual([int(r["timesteps"]) for r in progress], list(range(50, 401, 50)))
        last = progress[-1]
        for field in ("td_loss", "q_mean", "epsilon", "replay_size", "wait_frac",
                      "transitions_per_second", "reward_terms/total"):
            self.assertNotEqual(last[field], "", field)
        curve = read_csv(run / "eval_curve.csv")
        self.assertEqual([int(r["timesteps"]) for r in curve], [0, 200, 400])
        games = read_csv(run / "eval_games.csv")
        self.assertEqual({int(g["seed"]) for g in games},
                         {TRAIN_EVAL_SEEDS.start, TRAIN_EVAL_SEEDS.start + 1})
        checkpoints = sorted(p.name for p in (run / "checkpoints").iterdir())
        self.assertEqual(checkpoints, ["model_200.pt", "model_400.pt"])
        self.assertTrue((run / "model.pt").is_file())
        self.assertFalse(any(p.name.startswith("resume") for p in run.iterdir()))
        self.assertEqual(detect_kind(run), "dqn")
        self.assertEqual(read_model(run / "model.pt")["num_timesteps"], 400)

    def test_pause_and_resume(self):
        config = self.write_config()
        run, status = self.main("--config", config, "--seed", "0", "--runs-dir", self.tmp,
                                "--pause-at", "150")
        self.assertEqual(status, "paused")
        self.assertEqual(find_snapshot(run).name, "resume")
        self.assertIsNone(json.loads((run / "meta.json").read_text())["finished_at"])
        run2, status = self.main("--resume", run)
        self.assertEqual((run2, status), (run, "finished"))
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(len(meta["resumes"]), 1)
        self.assertEqual(meta["resumes"][0]["from_step"], 150)
        self.assertEqual(meta["resumes"][0]["env_seed"],
                         stage_seed(0, 0, 2) + train_dqn.RESUME_SEED_STRIDE)
        self.assertIsNotNone(meta["finished_at"])
        steps = [int(r["timesteps"]) for r in read_csv(run / "progress.csv")]
        self.assertEqual(steps, sorted(set(steps)))
        self.assertEqual(steps[-1], 400)
        curve = [int(r["timesteps"]) for r in read_csv(run / "eval_curve.csv")]
        self.assertEqual(curve, [0, 200, 400])
        self.assertFalse(any(p.name.startswith("resume") for p in run.iterdir()))
        with self.assertRaises(SystemExit):
            self.main("--resume", run)  # finished runs cannot resume

    def test_resume_cuts_rows_after_the_snapshot(self):
        config = self.write_config(eval_every=50)
        run, _ = self.main("--config", config, "--seed", "0", "--runs-dir", self.tmp,
                           "--pause-at", "100")
        # Rows written after the snapshot (a crash after it) are dropped on resume.
        with open(run / "eval_curve.csv", "a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(["150"] + [""] * 30)
        self.main("--resume", run)
        curve = [int(r["timesteps"]) for r in read_csv(run / "eval_curve.csv")]
        self.assertEqual(curve, list(range(0, 401, 50)))

    def test_ctrl_c_writes_a_snapshot(self):
        config = self.write_config()
        real_after = DQNTrainer._after_step

        def after(trainer):
            real_after(trainer)
            if trainer.num_timesteps == 120:
                trainer._request_stop(None, None)

        with mock.patch.object(DQNTrainer, "_after_step", after):
            run, status = self.main("--config", config, "--seed", "0", "--runs-dir", self.tmp)
        self.assertEqual(status, "interrupted")
        snapshot = find_snapshot(run)
        self.assertEqual(json.loads((snapshot / "complete.json").read_text())["num_timesteps"],
                         120)
        trainer = DQNTrainer(tiny(), 0)
        with self.assertRaises(KeyboardInterrupt), quiet():
            trainer._request_stop(None, None)
            self.assertTrue(trainer.stop_requested)
            trainer._request_stop(None, None)

    def test_stages(self):
        config = self.write_config(
            opponents="idle", eval_opponents="noisy10",
            stages=[{"opponents": "idle", "timesteps": 200},
                    {"opponents": ["rule", "noisy10", "noisy10"], "timesteps": 200}])
        run, _ = self.main("--config", config, "--seed", "0", "--runs-dir", self.tmp)
        meta = json.loads((run / "meta.json").read_text())
        stages = meta["stages"]
        self.assertEqual([s["start_step"] for s in stages], [0, 200])
        self.assertEqual([s["env_seed"] for s in stages], [stage_seed(0, k, 2) for k in (0, 1)])
        self.assertEqual(stages[0]["checkpoint"], "checkpoints/stage0_idle_200.pt")
        self.assertIsNone(stages[1]["checkpoint"])
        opponents = [r["opponents"] for r in read_csv(run / "progress.csv")]
        self.assertEqual(opponents[0], "idle")
        self.assertNotEqual(opponents[-1], "idle")

    def test_bad_configs_stop_before_the_folder(self):
        cases = [({"vec_env": "threads"}, "vec_env"),
                 ({"learning_starts": 8}, "batch_size <= learning_starts"),
                 ({"total_timesteps": 401}, "multiple of n_envs"),
                 ({"stages": [{"opponents": "idle", "timesteps": 100}],
                   "eval_opponents": "noisy10", "opponents": "idle"}, "")]
        for changes, message in cases:
            config = self.write_config(**changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                self.main("--config", config, "--runs-dir", self.tmp / "none")
        config = self.write_config()
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.main("--config", config, "--seed", "1000000", "--runs-dir", self.tmp / "none")
        self.assertFalse((self.tmp / "none").exists())

    def test_init_model_starts_a_new_phase(self):
        config = self.write_config(eval_every=0, checkpoint_every=0)
        source, _ = self.main("--config", config, "--seed", "0", "--runs-dir", self.tmp)
        model = source / "model.pt"
        cfg = tiny(init_model=str(model), double_dqn=True)
        record = train_dqn.inspect_init_model(cfg)
        trainer = self.trainer(cfg)
        trainer.load_init_model(record)
        self.assertTrue(record["verified"])
        self.assertEqual(record["source_seed"], 0)
        saved = read_model(model)["state_dict"]
        for net in (trainer.online, trainer.target):
            for name, value in net.state_dict().items():
                self.assertTrue(torch.equal(value, saved[name]))
        self.assertEqual((trainer.num_timesteps, trainer.replay.size), (0, 0))
        self.assertEqual(trainer.optimizer.state_dict()["state"], {})
        with self.assertRaisesRegex(ValueError, "network sizes differ"):
            train_dqn.inspect_init_model(tiny(init_model=str(model), features_dim=16))
        with self.assertRaisesRegex(ValueError, "shape"):
            train_dqn.inspect_init_model(tiny(init_model=str(model), env={"danger_obs": False}))
        # Through the command line: a placeholder refuses to start, --init-model
        # fills it, another seed's model is refused, meta records the source.
        config = self.write_config(eval_every=0, checkpoint_every=0, init_model="__D13_MODEL__")
        with self.assertRaisesRegex(ValueError, "placeholder __D13_MODEL__"):
            self.main("--config", config, "--seed", "0", "--runs-dir", self.tmp / "none")
        with self.assertRaisesRegex(ValueError, "seed 0 run; this run is seed 1"):
            self.main("--config", config, "--seed", "1", "--init-model", model,
                      "--runs-dir", self.tmp / "none")
        self.assertFalse((self.tmp / "none").exists())
        run, _ = self.main("--config", config, "--seed", "0", "--init-model", model,
                           "--runs-dir", self.tmp)
        meta = json.loads((run / "meta.json").read_text())
        self.assertTrue(meta["init_model"]["verified"])
        self.assertEqual(meta["init_model"]["num_timesteps"], 400)
        self.assertEqual(json.loads((run / "config.json").read_text())["init_model"], str(model))


class EvaluationScriptsTest(TrainerTestCase):
    def test_protocol_and_evaluate_agent_on_a_dqn_run(self):
        values = json.loads(json.dumps(TINY))
        values.update({"double_dqn": True, "total_timesteps": 100, "env":
                       {**TINY["env"], "trap_bomb": True}})
        path = self.tmp / "c.json"
        path.write_text(json.dumps(values))
        with quiet():
            run, _ = train_dqn.main(["--config", str(path), "--runs-dir", str(self.tmp),
                                     "--quiet"])
            out, rows = run_protocol(run, games=2, levels=("random", "rule"), max_steps=20,
                                     runs_dir=self.tmp, quiet=True)
        settings = json.loads((out / "eval.json").read_text())["settings"]
        self.assertEqual((settings["kind"], settings["algorithm"]), ("dqn", "DoubleDQN"))
        self.assertEqual((settings["action_mask"], settings["trap_bomb"],
                          settings["danger_obs"]), ("cautious", True, True))
        self.assertEqual(settings["first_seed"], 1_000_000)
        self.assertEqual([r["level"] for r in rows], ["random", "rule", "total"])
        with self.assertRaisesRegex(ValueError, "stochastic"):
            run_protocol(run, games=1, deterministic=False, runs_dir=self.tmp, quiet=True)
        with quiet():
            out, results = evaluate_main(["--run", str(run), "--games", "2", "--max-steps", "20",
                                          "--runs-dir", str(self.tmp)])
        self.assertEqual(results["games"], 2)
        policy = load_dqn_policy(run / "model.pt", "cautious", True)
        self.assertEqual(policy.algorithm, "DoubleDQN")

    def test_dqn_run_closes_its_files_also_on_failure(self):
        from tests.test_run_files_closed import close_all, record_opened
        values = json.loads(json.dumps(TINY))
        values.update({"eval_every": 200, "eval_games": 1, "checkpoint_every": 200})
        path = self.tmp / "c.json"
        path.write_text(json.dumps(values))
        for fail in (False, True):
            runs = self.tmp / f"runs{fail}"
            patch = (mock.patch.object(train_dqn, "save_model", side_effect=RuntimeError("boom"))
                     if fail else contextlib.nullcontext())
            with record_opened(str(runs)) as opened, patch, quiet():
                if fail:
                    with self.assertRaises(RuntimeError):
                        train_dqn.main(["--config", str(path), "--runs-dir", str(runs),
                                        "--quiet"])
                else:
                    train_dqn.main(["--config", str(path), "--runs-dir", str(runs), "--quiet"])
            self.addCleanup(close_all, opened)
            names = {Path(h.name).name for h in opened}
            self.assertIn("progress.csv", names)
            self.assertEqual([Path(h.name).name for h in opened if not h.closed], [])


class SubprocAndDeviceTest(TrainerTestCase):
    def test_subproc_matches_dummy(self):
        settings = ({}, {"opponents": ["rule", "noisy10", "rule"], "eval_opponents": "rule",
                         "env": {"trap_bomb": True, "max_steps": 30,
                                 "reward": {"timeout": -1.0}}})
        for changes in settings:
            results = []
            for vec_env in ("dummy", "subproc"):
                trainer = self.trainer(tiny(vec_env=vec_env, **changes))
                trainer.open_envs()
                trainer.run_steps(150)
                results.append((trainer, trainer.progress_row()))
                trainer.close()
            (a, row_a), (b, row_b) = results
            self.assertGreater(row_a["episodes_total"], 0)
            if changes:
                self.assertGreater(a.replay.terminated.sum(), 0)
            for name in ("obs", "actions", "rewards", "terminated", "next_obs", "next_masks"):
                self.assertTrue(np.array_equal(getattr(a.replay, name), getattr(b.replay, name)),
                                name)
            for key in row_a:
                if key not in ("transitions_per_second", "updates_per_second", "train_seconds",
                               "wall_seconds"):
                    self.assertEqual(row_a[key], row_b[key], key)

    def test_subproc_workers_import_neither_torch_nor_sb3(self):
        trainer = self.trainer(tiny(vec_env="subproc"))
        trainer.open_envs()
        vec = trainer.vec
        self.assertEqual(vec.heavy_modules(), [[], []])
        trainer.close()
        self.assertTrue(all(not p.is_alive() for p in vec.processes))

    @unittest.skipUnless(CUDA, NO_CUDA)
    def test_cuda_run_saves_a_cpu_model(self):
        trainer = self.trainer(tiny(device="cuda"))
        trainer.open_envs()
        trainer.run_steps(120)
        self.assertGreater(trainer.gradient_updates, 0)
        self.assertEqual(next(trainer.online.parameters()).device.type, "cuda")
        path = self.tmp / "model.pt"
        train_dqn.save_model(path, trainer.online)
        policy = load_dqn_policy(path, "cautious")
        self.assertEqual(next(policy.model.parameters()).device.type, "cpu")


class BenchmarkTest(TrainerTestCase):
    def test_quick_benchmark_measures_real_updates(self):
        from rl import benchmark_dqn
        with quiet():
            out, results = benchmark_dqn.main(["--quick", "--only", "4", "5", "--opponents",
                                               "random", "--runs-dir", str(self.tmp)])
        self.assertTrue((out / "benchmark.json").is_file())
        rows = results["rows"]
        self.assertEqual([(r["device"], r["n_envs"]) for r in rows], [("cuda", 4), ("cpu", 8)])
        for row in rows:
            if "skipped" in row:
                self.assertFalse(CUDA)
                continue
            self.assertGreater(row["timed_updates"], 0)
            self.assertGreaterEqual(row["timed_transitions"], benchmark_dqn.QUICK["timed"])
            self.assertGreater(row["transitions_per_second"], 0)
            self.assertEqual(set(row["hours_with_eval"]), set(benchmark_dqn.TARGETS))


DQN_DIR = ROOT / "experiments" / "dqn"
REFERENCE_DIR = ROOT / "experiments" / "ppo_reference"
# DQN phase file -> (Basel's PPO plan, its variant, the init_model placeholder).
PHASES = {
    "d13_filter": ("final_B0_t13_seeds56789", "danger_filter", None),
    "d19_trap_mixed": ("final_B1_t19_seeds56789", "trap_mixed", "__D13_MODEL__"),
    "d20_harder": ("final_B2_t20_seeds56789", "harder", "__D19_MODEL__"),
    "d22_rule_heavy_notrap": ("final_B3_rh_seeds56789", "rule_heavy_notrap", "__D20_MODEL__"),
}
# Everything the comparison holds equal between PPO and DQN.
SHARED = ("env", "opponents", "eval_opponents", "stages", "total_timesteps",
          "env_seed_offset", "eval_every", "eval_games", "n_envs")


@unittest.skipIf(torch is None, MISSING)
class ConfigTest(unittest.TestCase):
    def test_experiment_files_load(self):
        for path in sorted(DQN_DIR.glob("*.json")):
            cfg = train_dqn.load_json_config(path)
            if cfg.device == "cuda" and not CUDA:
                cfg = dataclasses.replace(cfg, device="cpu")
            with self.subTest(path.name):
                train_dqn.check_config(cfg, 0)

    @unittest.skipUnless(REFERENCE_DIR.is_dir(), "experiments/ppo_reference not present")
    def test_phases_match_the_ppo_reference_plans(self):
        from rl.config import config_to_dict
        from rl.run_ppo_seeds import load_plan
        previous_placeholder = None
        for name, (reference, variant, placeholder) in PHASES.items():
            with self.subTest(name):
                plan = load_plan((REFERENCE_DIR / f"{reference}.json").read_text(
                    encoding="utf-8"))
                ppo = plan["variants"][variant]
                cfg = train_dqn.load_json_config(DQN_DIR / f"{name}.json")
                dqn = config_to_dict(cfg)
                for key in SHARED:
                    self.assertEqual(dqn[key], ppo[key], key)
                self.assertEqual(cfg.init_model, placeholder)
                if placeholder is not None:
                    self.assertEqual(plan["start_from"][variant]["file"], "model")
                # DQN's own optimisation, not PPO's.
                self.assertEqual((cfg.batch_size, cfg.max_grad_norm), (256, 10.0))
                self.assertFalse(cfg.double_dqn)
                self.assertEqual(cfg.random_warmup, placeholder is None)
                previous_placeholder = placeholder
        self.assertEqual(previous_placeholder, "__D20_MODEL__")

    def test_confirmed_t13_settings(self):
        d13 = train_dqn.load_json_config(DQN_DIR / "d13_filter.json")
        self.assertEqual([(s.opponents, s.timesteps) for s in d13.stages],
                         [("idle", 1_998_848), ("noisy25", 1_998_848), ("noisy10", 2_998_272)])
        self.assertEqual(d13.total_timesteps, 6_995_968)
        self.assertEqual(d13.eval_opponents, "noisy25")
        self.assertEqual((d13.env.danger_obs, d13.env.action_mask, d13.env.trap_bomb),
                         (True, "cautious", False))
        self.assertEqual((d13.n_envs, d13.device, d13.vec_env), (8, "cuda", "subproc"))
        self.assertIsNone(d13.init_model)

    def test_later_phases_refuse_to_start_without_init_model(self):
        for name in ("d19_trap_mixed", "d20_harder", "d22_rule_heavy_notrap"):
            cfg = train_dqn.load_json_config(DQN_DIR / f"{name}.json")
            with self.subTest(name), self.assertRaisesRegex(ValueError, "placeholder"):
                train_dqn.inspect_init_model(cfg)


if __name__ == "__main__":
    unittest.main()
