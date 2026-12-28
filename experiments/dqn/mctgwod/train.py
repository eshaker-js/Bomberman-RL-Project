"""Experiment 6 only. Continue one D22 model with a fresh replay, target and Adam."""

import copy
import json
import math
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.dqn.mctgwod.evaluation import evaluate, summarize
from experiments.dqn.mctgwod.reward import GateFactory
from rl import train_dqn as dqn
from rl.config import Stage
from rl.dqn import DQNPolicy
from rl.dqn_envs import DQNEnvFactory, ParallelEnvs
from rl.run_logging import RunLog, git_info, utc_now, write_json
from rl.seeds import train_eval_seeds, check_training_seed

PLAN = Path("experiments/dqn/d22_rule_heavy_notrap.json")
BLOCK = ("random", "rule", "noisy25", "random", "rule")
ARMS = ("A", "B", "C")
LOGS = ("progress.csv", "shaping.csv", "eval_curve.csv", "eval_games.csv")


def config(seed, arm, model, smoke=False):
    if arm not in ARMS or seed not in range(3):
        raise ValueError((seed, arm))
    cfg = dqn.load_json_config(PLAN)
    reward = replace(cfg.env.reward, win=10.0) if arm == "B" else cfg.env.reward
    # Each validation interval has exactly the same proportions. Smoke runs
    # use a short block, retaining the full 50k warm-up and 125 Adam updates.
    stages = tuple(Stage(level, 10_400 if smoke else 100_000)
                   for level in BLOCK * (1 if smoke else 6))
    return replace(cfg, init_model=str(model), opponents=stages[0].opponents, stages=stages,
                   env_seed_offset=400_000 + seed*1000, env=replace(cfg.env, reward=reward),
                   total_timesteps=sum(stage.timesteps for stage in stages),
                   log_every=10_400 if smoke else cfg.log_every,
                   eval_every=52_000 if smoke else cfg.eval_every,
                   eval_games=2 if smoke else cfg.eval_games)


class Interval:
    def __init__(self):
        self.n = self.eligible = self.enter = self.bfs_ns = self.calls = 0
        self.episodes = self.opened = 0
        self.original = self.shaping = self.absolute = self.squares = 0.0
        self.hist = Counter()

    def add(self, info, done, enabled):
        base, f, before, after, opened, ns = info["gate_stats"]
        if not math.isfinite(base+f):
            raise FloatingPointError("Non-finite reward")
        self.n += 1
        self.eligible += before
        self.enter += after and not before
        self.bfs_ns += ns
        self.calls += enabled and after
        self.episodes += int(done)
        self.opened += int(done and opened)
        self.original += base
        self.shaping += f
        self.absolute += abs(f)
        self.squares += f*f
        self.hist[round(f, 6) if f else 0.0] += 1

    def row(self):
        n = self.n
        return dict(transitions=n, eligible_before=self.eligible, eligible_fraction=self.eligible/n,
                    entries=self.enter, entry_rate=self.enter/n, completed_episodes=self.episodes,
                    opened_episodes=self.opened, open_fraction=self.opened/self.episodes if self.episodes else "",
                    base_sum=self.original, shaping_sum=self.shaping, total_sum=self.original+self.shaping,
                    shaping_mean=self.shaping/n, abs_sum=self.absolute, abs_mean=self.absolute/n,
                    square_sum=self.squares, shaping_min=min(self.hist), shaping_max=max(self.hist),
                    nonzero=n-self.hist[0], bfs_calls=self.calls, bfs_ns=self.bfs_ns,
                    histogram=json.dumps(self.hist, sort_keys=True, separators=(",", ":")))


class Trainer(dqn.DQNTrainer):
    def __init__(self, cfg, seed, folder, meta, arm):
        super().__init__(cfg, seed, folder, meta, quiet=True)
        self.enabled = arm == "C"
        self.gate = Interval()
        self.validation_env = dqn.load_json_config(PLAN).env
        self.last_eval_at = 0  # First validation at 500k. D22 is in the final comparison.

    def open_envs(self, seed=None):
        if seed is None:
            seed = (dqn.stage_seed(self.first_env_seed, self.stage, self.cfg.n_envs)
                    + dqn.RESUME_SEED_STRIDE * self.resume_count)
        check_training_seed(seed, self.cfg.n_envs)
        self.close_envs()
        factory = DQNEnvFactory(self.stages[self.stage][2], self.cfg.env, self.cfg.high_priority)
        self.vec = ParallelEnvs([GateFactory(factory, self.cfg.gamma, self.enabled)] * self.cfg.n_envs)
        self.vec.seed(seed)
        self.obs = self.vec.reset()
        self.masks = np.stack([info["action_mask"] for info in self.vec.reset_infos])
        self.running = [self._new_episode() for _ in range(self.cfg.n_envs)]
        return seed

    def _track(self, actions, rewards, dones, infos):
        super()._track(actions, rewards, dones, infos)
        for info, done in zip(infos, dones):
            self.gate.add(info, done, self.enabled)

    def open_files(self, append):
        # The two-level evaluation adds columns to the standard single-level logs.
        self.append = append
        self.files["progress"] = dqn.CsvLog(self.run_dir/"progress.csv",
                                            dqn.progress_fields(self.cfg), append)

    def emit(self, name, rows):
        if name not in self.files:
            self.files[name] = dqn.CsvLog(self.run_dir/f"{name}.csv", tuple(rows[0]), self.append)
        self.files[name].write(rows)

    def progress_row(self):
        row = super().progress_row()
        for k, v in row.items():
            if isinstance(v, float) and not math.isfinite(v):
                raise FloatingPointError(f"{k} at {self.num_timesteps}")
        return row

    def log(self):
        if self.gate.n != self.num_timesteps-self.interval.start_step:
            raise RuntimeError("Mismatched interval")
        self.emit("shaping", [dict(timesteps=self.num_timesteps, stage=self.stage,
                                   opponents=self.stages[self.stage][2], **self.gate.row())])
        self.gate = Interval()
        super().log()
        if self.num_timesteps % 100_000 == 0:
            print(f"{self.run_dir.name} {self.num_timesteps:,} transitions "
                  f"{self.num_timesteps/self.train_seconds:.0f} t/s", flush=True)

    def _pause(self, status):
        if self.gate.n:
            self.log()
        return super()._pause(status)

    def evaluate(self):
        # Copying avoids touching the optimizer, RNG or online training mode.
        policy = DQNPolicy(copy.deepcopy(self.online).cpu().eval(), "cautious", False)
        for level in ("random", "rule"):
            start = time.perf_counter()
            games = evaluate(policy, self.validation_env, level, train_eval_seeds(self.cfg.eval_games))
            row = dict(timesteps=self.num_timesteps, level=level, **summarize(games),
                       eval_seconds=time.perf_counter()-start)
            self.emit("eval_curve", [row])
            self.emit("eval_games", [dict(timesteps=self.num_timesteps, **g) for g in games])
            print(f"{self.run_dir.name} {self.num_timesteps:,} {level} {row['win']}/{len(games)}",
                  flush=True)
        self.last_eval_at = self.num_timesteps


def read(path):
    return json.loads(path.read_text("utf-8"))


def verify_start(trainer, record):
    trainer.load_init_model(record)
    if (not record["verified"] or trainer.replay.size or trainer.optimizer.state
            or not all(torch.equal(a, b) for a, b in zip(trainer.online.parameters(),
                                                        trainer.target.parameters()))
            or next(trainer.online.parameters()).device.type != "cuda"):
        raise RuntimeError("Invalid CUDA continuation")


def branch(folder, seed, arm, model, smoke=False, *, cfg=None):
    if cfg is None:
        cfg = config(seed, arm, model["path"], smoke)
    runtime = dqn.apply_runtime(cfg)
    dqn.check_config(cfg, seed)
    record = dqn.inspect_init_model(cfg)
    if (record["source_seed"] != seed or record["sha256"] != model["sha256"]
            or record["num_timesteps"] != 7_995_392):
        raise RuntimeError("Wrong D22 checkpoint")
    expected = json.loads(json.dumps(dqn.config_to_dict(cfg)))
    resumed = folder.exists()
    if resumed:
        meta = read(folder/"meta.json")
        if (read(folder/"config.json") != expected or meta["condition"] != arm
                or meta["init_model"]["sha256"] != record["sha256"]):
            raise RuntimeError("Resume configuration mismatch")
        if meta["finished_at"]:
            if dqn.file_sha256(folder/"model.pt") != meta["model_sha256"]:
                raise RuntimeError("Final model changed")
            return meta["summary"]
        snapshot = dqn.find_snapshot(folder)
        if snapshot is None:
            raise RuntimeError("No complete snapshot")
        trainer = Trainer(cfg, seed, folder, meta, arm)
        trainer.restore(snapshot)
        for name in LOGS:
            dqn.truncate_csv(folder/name, trainer.num_timesteps)
        meta.setdefault("resumes", []).append(dict(at=utc_now(), from_step=trainer.num_timesteps,
                                                   snapshot=snapshot.name, git=git_info()))
    else:
        folder.mkdir()
        log = RunLog(folder, "dqn", seed, expected)
        meta = log.meta
        trainer = Trainer(cfg, seed, folder, meta, arm)
        verify_start(trainer, record)
        meta.update(condition=arm, algorithm=trainer.algorithm, runtime=runtime, init_model=record,
                    replay_bytes=trainer.replay.nbytes, gate_shaping=trainer.enabled,
                    fresh_adam=True, empty_initial_replay=True, target_equals_online=True)
        write_json(folder/"meta.json", meta)
        if not smoke:
            trainer.write_snapshot()  # empty replay until the first 500k snapshot
    status = trainer.train(resumed=resumed)
    if status != "finished":
        raise InterruptedError(f"{folder}: {status}")
    summary = trainer.summary()
    if (summary["timesteps"] != cfg.total_timesteps or
            summary["gradient_updates"] != (cfg.total_timesteps-cfg.learning_starts)//cfg.train_freq
            or summary["target_updates"] != cfg.total_timesteps//cfg.target_update_interval
            or not all(torch.isfinite(p).all() for p in trainer.online.parameters())):
        raise RuntimeError("Bad final counters or weights")
    meta.update(finished_at=utc_now(), summary=summary, model_sha256=dqn.file_sha256(folder/"model.pt"))
    write_json(folder/"meta.json", meta)
    return summary
