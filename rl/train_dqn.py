"""DQN (standard or Double DQN) on the full game: our own PyTorch training loop.

Run from the repository root:

    python -m rl.train_dqn --config experiments/dqn/smoke.json --seed 0
    python -m rl.train_dqn --config experiments/dqn/d13_filter.json --seed 0 --pause-at 1000000
    python -m rl.train_dqn --resume runs/<time>_dqn_seed0 --pause-at 2000000

Values come from ``rl.config.DQNConfig`` (DQN v0), optionally overridden by
a JSON file (keys starting with ``_`` are comments and ignored); command-line
options override single values on top. The envs, opponents, curriculum
stages, rewards, danger map, safety filter, trap, episode limit and seed
conventions are the PPO ones (``rl.bomberman_env``, ``rl.curriculum``,
``rl.seeds``); only the learning algorithm differs. Building blocks
(network, replay, masked actions and targets): ``rl.dqn``.

How one training step goes (``DQNTrainer.step``), for ``n_envs`` envs at once:

1. epsilon-greedy over the allowed actions: with probability epsilon a
   uniformly random allowed action, else the best allowed Q-value. Before
   ``learning_starts`` with ``random_warmup`` every action is random (still
   only allowed ones). Both random draws are made every step, so the random
   numbers never depend on the network.
2. the envs step. Each env's ``DQNInfo`` wrapper puts the filter's mask of
   the state right after the step into ``info["action_mask"]``, before the
   vectorised env resets a finished episode. So the stored next-state mask
   always belongs to the stored next observation: the terminal observation
   (``info["terminal_observation"]``) on an episode's last step, the new
   observation otherwise. The next action is chosen from the reset
   observation and its mask (``reset_infos``) for an env that just reset.
3. the transitions go to the replay with ``terminated`` only (a truncation
   bootstraps; with ``reward.timeout`` the env already makes the step limit a
   ``terminated`` step, exactly as for PPO).
4. after ``learning_starts`` transitions, ``gradient_steps`` updates per
   ``train_freq`` new transitions (transitions before ``learning_starts`` never
   count, so no backlog of updates builds up during the warm-up); the target
   network is a hard copy of the online network every
   ``target_update_interval`` transitions and is never optimised.

Run folder ``runs/<time>_dqn_seed<seed>/``: ``config.json``, ``meta.json``
(``kind: "dqn"``, ``algorithm``: ``"DQN"`` or ``"DoubleDQN"``, git, versions,
device, stages, resumes), ``progress.csv`` (one row per ``log_every``
transitions: steps, updates, stage, epsilon, replay size, TD loss, Q-values,
episode returns, lengths and outcomes, crates, kills, self-kills, bombs,
WAIT share, reward terms, speed, wall time), ``eval_curve.csv`` and
``eval_games.csv`` (the deterministic policy on ``TRAIN_EVAL_SEEDS`` every
``eval_every`` steps, at step 0 and at the end, the same columns as PPO's),
``checkpoints/model_<steps>.pt`` and ``checkpoints/stage<k>_<opponents>_<step>.pt``,
and ``model.pt`` at the end. Evaluate with ``python -m rl.eval_protocol --run <folder>``.

Stopping and resuming (the same run, the same folder): every
``checkpoint_every`` steps, at ``--pause-at`` and on Ctrl+C (the first Ctrl+C
finishes the current step and writes the snapshot; a second one stops at
once) the run writes ``resume/``: networks, optimizer, counters, random
number states and the replay. ``--resume <folder>`` restores all of it and
goes on; the progress and evaluation files are cut back to the snapshot's
step. Episodes running at the snapshot are lost: the envs start new games on
a new training seed (recorded in ``meta.json``, ``resumes``). A snapshot is
written to ``resume.tmp/`` and only then swapped in, so an interrupted write
always leaves the previous snapshot usable. ``resume/`` is deleted when the
run finishes.

A new phase is not a resume: it is a new run whose ``init_model`` is the
previous phase's ``model.pt`` (``--init-model``, the same seed's run, like
PPO's ``start_from`` with ``"file": "model"``). It loads the online weights
only, copies them to the target network, starts a fresh optimizer and an
empty replay, counts steps from 0 and takes every setting (rewards, trap,
opponents, epsilon) from its own config. A config whose ``init_model`` is a
``__PLACEHOLDER__`` refuses to start until ``--init-model`` replaces it.

    python -m rl.train_dqn --config experiments/dqn/d19_trap_mixed.json --seed 0 \\
        --init-model runs/<d13 run of seed 0>/model.pt
"""

import argparse
import csv
import dataclasses
import json
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn

from game.environment import AGENT_ID, Action
from rl.bomberman_env import ACTIONS, BombermanGymEnv, observation_shape, opponents_name, \
    reward_terms
from rl.config import DQNConfig, apply_overrides, config_to_dict
from rl.curriculum import check_stages, stage_seed
from rl.devices import DEVICES, GPU_REPRODUCIBILITY, check_device, gpu_info
from rl.dqn import (
    DQNPolicy,
    ReplayBuffer,
    algorithm_name,
    epsilon_at,
    masked_max,
    masked_random,
    network_for,
    read_model,
    save_model,
    td_targets,
)
from rl.dqn_envs import DQNEnvFactory, DQNInfo, ParallelEnvs  # noqa: F401 (DQNInfo: public here)
from rl.evaluate_agent import evaluate_seeds
from rl.init_model import file_sha256
from rl.priority import keep_awake, raise_priority
from rl.run_logging import RunLog, new_run_dir, utc_now, write_json, git_info
from rl.run_ppo_seeds import strip_comments
from rl.safety import N_ACTIONS, check_mask_mode, check_trap_bomb
from rl.seeds import check_training_seed, train_eval_seeds
from rl.train_ppo import CURVE_FIELDS, CURVE_GAME_FIELDS, check_eval_opponents, curve_row, \
    env_seed, eval_opponents

VEC_ENVS = ("dummy", "subproc")
OUTCOMES = ("win", "loss", "draw", "timeout")
WAIT = ACTIONS.index(Action.WAIT)
# Added (times the resume count) to the env seeds after a resume, so resumed
# envs never replay the games they played before. Training seeds stay below
# 2**31 and outside the reserved ranges (checked).
RESUME_SEED_STRIDE = 7_000_000
SNAPSHOT_DIRS = ("resume", "resume.old")
PROGRESS_HEAD = (
    "timesteps", "stage", "opponents", "gradient_updates", "target_updates", "epsilon",
    "replay_size", "td_loss", "q_mean", "q_max", "target_mean", "act_q_mean", "act_q_max",
    "episodes", "ep_return_mean", "ep_length_mean", "win_rate", "loss_rate", "draw_rate",
    "timeout_rate", "crates_per_episode", "kills_per_episode", "self_kill_rate",
    "bombs_per_episode", "wait_frac",
)
PROGRESS_TAIL = (
    "outcomes/win", "outcomes/loss", "outcomes/draw", "outcomes/timeout", "episodes_total",
    "transitions_per_second", "updates_per_second", "train_seconds", "wall_seconds",
)


def progress_fields(cfg: DQNConfig) -> tuple:
    """The ``progress.csv`` columns of a run (the reward terms depend on its config)."""
    terms = reward_terms(cfg.env.reward)
    return (*PROGRESS_HEAD, *(f"reward_terms/{t}" for t in terms), "reward_terms/total",
            *PROGRESS_TAIL)


# ------------------------------------------------------------------ envs

def make_envs(cfg: DQNConfig, opponents, seed: int):
    """``n_envs`` training envs against ``opponents``; env ``r`` first resets with ``seed + r``."""
    factories = [DQNEnvFactory(opponents, cfg.env, cfg.high_priority)] * cfg.n_envs
    vec = ParallelEnvs(factories) if cfg.vec_env == "subproc" else DummyVecEnv(factories)
    vec.seed(seed)
    return vec


# ------------------------------------------------------------------ config checks

def _whole(value, least: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def check_config(cfg: DQNConfig, seed: int) -> int:
    """``ValueError`` unless ``cfg`` can run with ``seed``; returns the first env seed.

    Checked before any env, process or folder exists.
    """
    if cfg.vec_env not in VEC_ENVS:
        raise ValueError(f"vec_env must be one of {VEC_ENVS}, not {cfg.vec_env!r}")
    check_mask_mode(cfg.env.action_mask)
    check_trap_bomb(cfg.env.action_mask, cfg.env.trap_bomb)
    check_device(cfg.device)
    check_eval_opponents(cfg)
    for name in ("n_envs", "batch_size", "train_freq", "gradient_steps",
                 "target_update_interval", "log_every", "eval_games", "total_timesteps"):
        if not _whole(getattr(cfg, name), 1):
            raise ValueError(f"{name} must be a whole number of at least 1, "
                             f"not {getattr(cfg, name)!r}")
    for name in ("exploration_transitions", "eval_every", "checkpoint_every",
                 "torch_threads", "env_seed_offset"):
        if not _whole(getattr(cfg, name), 0):
            raise ValueError(f"{name} must be a whole number of at least 0, "
                             f"not {getattr(cfg, name)!r}")
    if not _whole(cfg.checkpoint_keep_every, 1):
        raise ValueError("checkpoint_keep_every must be at least 1")
    if not cfg.batch_size <= cfg.learning_starts <= cfg.buffer_size:
        raise ValueError(f"need batch_size <= learning_starts <= buffer_size, got "
                         f"{cfg.batch_size}, {cfg.learning_starts}, {cfg.buffer_size}")
    for name in ("exploration_initial_eps", "exploration_final_eps"):
        if not 0.0 <= getattr(cfg, name) <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")
    if not 0.0 < cfg.gamma <= 1.0 or cfg.learning_rate <= 0 or cfg.max_grad_norm <= 0:
        raise ValueError("need 0 < gamma <= 1, learning_rate > 0 and max_grad_norm > 0")
    if cfg.total_timesteps % cfg.n_envs:
        raise ValueError(f"total_timesteps {cfg.total_timesteps} must be a multiple of "
                         f"n_envs {cfg.n_envs}")
    first = env_seed(cfg, seed)
    check_stages(cfg, first, rollout=cfg.n_envs)
    check_training_seed(first, cfg.n_envs)
    return first


def stage_plan(cfg: DQNConfig) -> list:
    """``[(start, end, opponents)]`` of every stage; one stage without ``stages``."""
    if not cfg.stages:
        return [(0, cfg.total_timesteps, cfg.opponents)]
    plan, start = [], 0
    for stage in cfg.stages:
        plan.append((start, start + stage.timesteps, stage.opponents))
        start += stage.timesteps
    return plan


def inspect_init_model(cfg: DQNConfig) -> dict | None:
    """Check ``cfg.init_model`` before anything is built; the record for ``meta.json``."""
    if cfg.init_model is None:
        return None
    if cfg.init_model.startswith("__") and cfg.init_model.endswith("__"):
        raise ValueError(f"init_model is the placeholder {cfg.init_model}: pass "
                         f"--init-model <the previous phase's run folder>/model.pt")
    path = Path(cfg.init_model)
    if not path.is_file():
        raise ValueError(f"init_model {path}: no such file")
    data = read_model(path)
    want = list(observation_shape(cfg.env))
    if list(data["obs_shape"]) != want:
        raise ValueError(f"init_model {path}: it takes observations of shape "
                         f"{data['obs_shape']}, this run gives {want} (danger_obs?)")
    sizes = {"conv_channels": list(cfg.conv_channels), "features_dim": cfg.features_dim,
             "net_arch": list(cfg.net_arch)}
    wrong = [f"{k}: {data[k]} vs {v}" for k, v in sizes.items() if data[k] != v]
    if wrong:
        raise ValueError(f"init_model {path}: network sizes differ (saved vs this run): "
                         f"{'; '.join(wrong)}")
    folder = path.parent.parent if path.parent.name == "checkpoints" else path.parent
    try:
        source_meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        source_meta = {}
    is_run = isinstance(source_meta, dict) and source_meta.get("kind") == "dqn"
    return {"path": cfg.init_model, "absolute_path": str(path.resolve()),
            "sha256": file_sha256(path), "num_timesteps": data.get("num_timesteps"),
            "source_algorithm": algorithm_name(bool(data.get("double_dqn", False))),
            "source_run_path": str(folder) if is_run else None,
            "source_seed": source_meta.get("seed") if is_run else None,
            "loaded": "online weights; target = online; fresh optimizer; empty replay",
            "verified": False}


# ------------------------------------------------------------------ files

def _read_rows(path: Path) -> tuple[list, list]:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def truncate_csv(path: Path, last_step: int) -> None:
    """Keep only the rows of ``path`` with ``timesteps <= last_step`` (for a resume)."""
    if not path.exists():
        return
    fields, rows = _read_rows(path)
    kept = [r for r in rows if r.get("timesteps") not in (None, "")
            and int(float(r["timesteps"])) <= last_step]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)


class CsvLog:
    """One CSV file of the run, opened for appending (header only when new)."""

    def __init__(self, path: Path, fields: tuple, append: bool = False) -> None:
        new = not (append and path.exists())
        self.handle = open(path, "w" if new else "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=list(fields))
        if new:
            self.writer.writeheader()

    def write(self, rows) -> None:
        self.writer.writerows(rows)
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def find_snapshot(run_dir: Path) -> Path | None:
    """The newest complete snapshot of a run: ``resume/``, else ``resume.old/``."""
    for name in SNAPSHOT_DIRS:
        folder = Path(run_dir) / name
        if (folder / "complete.json").is_file():
            return folder
    return None


# ------------------------------------------------------------------ the trainer

class Interval:
    """What happened since the last ``progress.csv`` row."""

    def __init__(self, device, step: int, updates: int) -> None:
        self.start_step, self.start_updates = step, updates
        self.waits = 0
        self.episodes: list = []
        self.train_seconds = 0.0
        self.updates = 0
        zero = torch.zeros((), device=device)
        self.loss = zero.clone()
        self.q = zero.clone()
        self.target = zero.clone()
        self.q_max = torch.full((), float("-inf"), device=device)
        self.act_q = zero.clone()
        self.act_q_max = torch.full((), float("-inf"), device=device)
        self.act_count = 0


class DQNTrainer:
    """One DQN run: the networks, the replay, the envs and every counter.

    ``run_dir`` ``None`` (the benchmark) writes no files, evaluates nothing
    and saves nothing; ``train`` needs a folder.
    """

    def __init__(self, cfg: DQNConfig, seed: int, run_dir: Path | None = None,
                 meta: dict | None = None, quiet: bool = True) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        self.first_env_seed = check_config(cfg, seed)
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.meta = meta if meta is not None else {}
        self.quiet = quiet
        self.device = torch.device(cfg.device)
        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.obs_shape = observation_shape(cfg.env)
        self.online = network_for(cfg, self.obs_shape).to(self.device)
        self.target = network_for(cfg, self.obs_shape).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        # fused: the same Adam update in one kernel (about 3x faster on the CPU).
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.learning_rate,
                                          fused=True)
        self.replay = ReplayBuffer(cfg.buffer_size, self.obs_shape)
        self.stages = stage_plan(cfg)
        self.terms = reward_terms(cfg.env.reward)
        self.algorithm = algorithm_name(cfg.double_dqn)
        # Counters (all saved in a snapshot).
        self.num_timesteps = 0
        self.gradient_updates = 0
        self.target_updates = 0
        self.pending = 0  # transitions after learning_starts not yet trained on
        self.target_block = 0
        self.stage = 0
        self.next_log_at = cfg.log_every
        self.next_eval_at = cfg.eval_every if cfg.eval_every else None
        self.last_eval_at: int | None = None
        self.next_checkpoint_at = cfg.checkpoint_every if cfg.checkpoint_every else None
        self.keep_block = 0
        self.spare_checkpoint: str | None = None
        self.totals = dict.fromkeys(OUTCOMES, 0)
        self.wall_offset = 0.0
        self.train_seconds = 0.0
        self.resume_count = 0
        # Not saved.
        self.vec = None
        self.obs = None
        self.masks = None
        self.running: list = []
        self.eval_env = None
        self.files: dict = {}
        self.stop_requested = False
        self.timing = {"env": 0.0, "act": 0.0, "learn": 0.0}
        self.started = time.perf_counter()
        self.interval = Interval(self.device, 0, 0)

    # -------------------------------------------------------------- envs

    def open_envs(self, seed: int | None = None) -> int:
        """Build and reset the current stage's envs; returns their first seed."""
        if seed is None:
            seed = stage_seed(self.first_env_seed, self.stage, self.cfg.n_envs) \
                + RESUME_SEED_STRIDE * self.resume_count
        check_training_seed(seed, self.cfg.n_envs)
        self.close_envs()
        self.vec = make_envs(self.cfg, self.stages[self.stage][2], seed)
        self.obs = self.vec.reset()
        self.masks = np.stack([np.asarray(info["action_mask"], dtype=bool)
                               for info in self.vec.reset_infos])
        self.running = [self._new_episode() for _ in range(self.cfg.n_envs)]
        return seed

    def close_envs(self) -> None:
        if self.vec is not None:
            vec, self.vec = self.vec, None
            vec.close()

    def _new_episode(self) -> dict:
        return {"return": 0.0, "length": 0, "crates": 0, "kills": 0, "self_kill": 0,
                "bombs": 0, "terms": dict.fromkeys(self.terms, 0.0)}

    # -------------------------------------------------------------- one step

    def epsilon(self) -> float:
        cfg = self.cfg
        if cfg.random_warmup and self.num_timesteps < cfg.learning_starts:
            return 1.0
        return epsilon_at(self.num_timesteps, cfg.exploration_initial_eps,
                          cfg.exploration_final_eps, cfg.exploration_transitions)

    def select_actions(self, epsilon: float) -> np.ndarray:
        """Masked epsilon-greedy actions for the current observations and masks."""
        n = self.cfg.n_envs
        explore = self.rng.random(n) < epsilon
        random_actions = masked_random(self.masks, self.rng.random((n, N_ACTIONS)))
        if explore.all():
            return random_actions
        with torch.no_grad():
            q = self.online(torch.as_tensor(self.obs, device=self.device))
            best, greedy = masked_max(q, torch.as_tensor(self.masks, device=self.device))
        stats = self.interval
        stats.act_q += best.sum()
        stats.act_q_max = torch.maximum(stats.act_q_max, best.max())
        stats.act_count += n
        return np.where(explore, random_actions, greedy.cpu().numpy())

    def step(self) -> None:
        """One step of every env, its transitions into the replay, then the due updates."""
        cfg, n = self.cfg, self.cfg.n_envs
        began = time.perf_counter()
        actions = self.select_actions(self.epsilon())
        acted = time.perf_counter()
        new_obs, rewards, dones, infos = self.vec.step(actions)
        stepped = time.perf_counter()
        reset_infos = self.vec.reset_infos
        next_obs = np.array(new_obs, copy=True)
        terminated = np.zeros(n, dtype=bool)
        next_masks = np.empty((n, N_ACTIONS), dtype=bool)
        act_masks = np.empty((n, N_ACTIONS), dtype=bool)
        for i, info in enumerate(infos):
            next_masks[i] = info["action_mask"]
            if dones[i]:
                next_obs[i] = info["terminal_observation"]
                terminated[i] = not info["TimeLimit.truncated"]
                act_masks[i] = reset_infos[i]["action_mask"]
            else:
                act_masks[i] = info["action_mask"]
        self.replay.add(self.obs, actions, rewards, terminated, next_obs, next_masks)
        self.obs, self.masks = new_obs, act_masks
        before = self.num_timesteps
        self.num_timesteps += n
        self._track(actions, rewards, dones, infos)

        if self.num_timesteps > cfg.learning_starts:
            self.pending += self.num_timesteps - max(before, cfg.learning_starts)
            while self.pending >= cfg.train_freq:
                for _ in range(cfg.gradient_steps):
                    self.update()
                self.pending -= cfg.train_freq
        block = self.num_timesteps // cfg.target_update_interval
        if block > self.target_block:
            self.target.load_state_dict(self.online.state_dict())
            self.target_updates += 1
            self.target_block = block
        ended = time.perf_counter()
        self.timing["act"] += acted - began
        self.timing["env"] += stepped - acted
        self.timing["learn"] += ended - stepped
        self.interval.train_seconds += ended - began
        self.train_seconds += ended - began

    def update(self) -> torch.Tensor:
        """One gradient step on a replay batch; returns the (detached) loss."""
        cfg = self.cfg
        obs, actions, rewards, terminated, next_obs, next_masks = self.replay.sample(
            self.rng, cfg.batch_size, self.device)
        targets = td_targets(self.online, self.target, rewards, terminated, next_obs,
                             next_masks, cfg.gamma, cfg.double_dqn)
        q = self.online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), cfg.max_grad_norm)
        self.optimizer.step()
        self.gradient_updates += 1
        stats = self.interval
        stats.updates += 1
        loss = loss.detach()
        stats.loss += loss
        q = q.detach()
        stats.q += q.mean()
        stats.q_max = torch.maximum(stats.q_max, q.max())
        stats.target += targets.mean()
        return loss

    def _track(self, actions, rewards, dones, infos) -> None:
        stats = self.interval
        stats.waits += int(np.count_nonzero(actions == WAIT))
        for i, info in enumerate(infos):
            episode = self.running[i]
            episode["return"] += float(rewards[i])
            episode["length"] += 1
            episode["bombs"] += int(info.get("bomb_placed", False))
            for term, value in info["reward_terms"].items():
                episode["terms"][term] += value
            for event in info["events"]:
                if event["type"] == "death" and AGENT_ID in event["killed_by"]:
                    if event["character"] == AGENT_ID:
                        episode["self_kill"] += 1
                    else:
                        episode["kills"] += 1
                elif event["type"] == "block_destroyed" and AGENT_ID in event["destroyed_by"]:
                    episode["crates"] += 1
            if dones[i]:
                episode["outcome"] = info["outcome"] or "timeout"
                self.totals[episode["outcome"]] += 1
                stats.episodes.append(episode)
                self.running[i] = self._new_episode()

    def run_steps(self, transitions: int) -> None:
        """Step until ``transitions`` more transitions are collected (no files; benchmark)."""
        goal = self.num_timesteps + transitions
        while self.num_timesteps < goal:
            self.step()

    # -------------------------------------------------------------- logging

    def wall_seconds(self) -> float:
        return self.wall_offset + time.perf_counter() - self.started

    def progress_row(self) -> dict:
        stats, cfg = self.interval, self.cfg
        episodes = stats.episodes
        count = len(episodes)
        transitions = self.num_timesteps - stats.start_step

        def mean(key):
            return round(sum(e[key] for e in episodes) / count, 4) if count else ""

        def rate(outcome):
            return round(sum(e["outcome"] == outcome for e in episodes) / count, 4) \
                if count else ""

        updates = stats.updates
        row = {
            "timesteps": self.num_timesteps, "stage": self.stage,
            "opponents": opponents_name(self.stages[self.stage][2]),
            "gradient_updates": self.gradient_updates, "target_updates": self.target_updates,
            "epsilon": round(self.epsilon(), 6), "replay_size": self.replay.size,
            "td_loss": round(float(stats.loss) / updates, 6) if updates else "",
            "q_mean": round(float(stats.q) / updates, 4) if updates else "",
            "q_max": round(float(stats.q_max), 4) if updates else "",
            "target_mean": round(float(stats.target) / updates, 4) if updates else "",
            "act_q_mean": round(float(stats.act_q) / stats.act_count, 4)
            if stats.act_count else "",
            "act_q_max": round(float(stats.act_q_max), 4) if stats.act_count else "",
            "episodes": count, "ep_return_mean": mean("return"),
            "ep_length_mean": mean("length"),
            "win_rate": rate("win"), "loss_rate": rate("loss"), "draw_rate": rate("draw"),
            "timeout_rate": rate("timeout"), "crates_per_episode": mean("crates"),
            "kills_per_episode": mean("kills"), "self_kill_rate": mean("self_kill"),
            "bombs_per_episode": mean("bombs"),
            "wait_frac": round(stats.waits / transitions, 4) if transitions else "",
        }
        for term in self.terms:
            row[f"reward_terms/{term}"] = (round(sum(e["terms"][term] for e in episodes)
                                                 / count, 6) if count else "")
        row["reward_terms/total"] = (round(sum(sum(e["terms"].values()) for e in episodes)
                                           / count, 6) if count else "")
        for outcome in OUTCOMES:
            row[f"outcomes/{outcome}"] = self.totals[outcome]
        row["episodes_total"] = sum(self.totals.values())
        seconds = stats.train_seconds
        row["transitions_per_second"] = round(transitions / seconds, 1) if seconds else ""
        row["updates_per_second"] = round(updates / seconds, 1) if seconds else ""
        row["train_seconds"] = round(self.train_seconds, 1)
        row["wall_seconds"] = round(self.wall_seconds(), 1)
        return row

    def log(self) -> None:
        row = self.progress_row()
        self.files["progress"].write([row])
        self.interval = Interval(self.device, self.num_timesteps, self.gradient_updates)
        if not self.quiet:
            print(f"[{utc_now()}] step {row['timesteps']:,} stage {row['stage']} "
                  f"eps {row['epsilon']} loss {row['td_loss']} win {row['win_rate']} "
                  f"episodes {row['episodes']} {row['transitions_per_second']} t/s", flush=True)

    # -------------------------------------------------------------- evaluation

    def evaluate(self) -> dict:
        """The deterministic policy on ``TRAIN_EVAL_SEEDS``: one ``eval_curve.csv`` row.

        Its own env and explicit seeds; the greedy policy draws no random
        numbers, so the training random numbers are untouched.
        """
        cfg = self.cfg
        if self.eval_env is None:
            self.eval_env = BombermanGymEnv(eval_opponents(cfg), cfg.env)
        began = time.perf_counter()
        per_game: list = []
        policy = DQNPolicy(self.online, cfg.env.action_mask, cfg.env.trap_bomb, self.algorithm)
        totals = evaluate_seeds(self.eval_env, policy, train_eval_seeds(cfg.eval_games),
                                per_game)
        now = time.perf_counter()
        row = curve_row(self.num_timesteps, totals, now - began, self.wall_seconds())
        self.files["curve"].write([row])
        self.files["games"].write({"timesteps": self.num_timesteps, **g} for g in per_game)
        self.last_eval_at = self.num_timesteps
        if not self.quiet:
            print(f"[{utc_now()}] eval at {self.num_timesteps:,} vs {eval_opponents(cfg)}: "
                  f"win {row['win']}/{row['games']}, timeout {row['timeout']}, "
                  f"self-kills {row['self_kills']}, crates {row['crates']}", flush=True)
        return row

    # -------------------------------------------------------------- saving

    def model_extra(self) -> dict:
        return {"double_dqn": self.cfg.double_dqn, "algorithm": self.algorithm,
                "num_timesteps": self.num_timesteps, "gradient_updates": self.gradient_updates}

    def save_checkpoint(self) -> Path:
        """``checkpoints/model_<steps>.pt``; keep one per ``checkpoint_keep_every`` and the latest."""
        folder = self.run_dir / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"model_{self.num_timesteps}.pt"
        save_model(path, self.online, **self.model_extra())
        if self.spare_checkpoint is not None:
            (self.run_dir / self.spare_checkpoint).unlink(missing_ok=True)
            self.spare_checkpoint = None
        block = self.num_timesteps // self.cfg.checkpoint_keep_every
        if block > self.keep_block:
            self.keep_block = block
        else:
            self.spare_checkpoint = path.relative_to(self.run_dir).as_posix()
        return path

    def counters(self) -> dict:
        return {"num_timesteps": self.num_timesteps, "gradient_updates": self.gradient_updates,
                "target_updates": self.target_updates, "pending": self.pending,
                "target_block": self.target_block, "stage": self.stage,
                "next_log_at": self.next_log_at, "next_eval_at": self.next_eval_at,
                "last_eval_at": self.last_eval_at,
                "next_checkpoint_at": self.next_checkpoint_at, "keep_block": self.keep_block,
                "spare_checkpoint": self.spare_checkpoint, "totals": dict(self.totals),
                "wall_seconds": self.wall_seconds(), "train_seconds": self.train_seconds,
                "resume_count": self.resume_count}

    def write_snapshot(self) -> Path:
        """Write ``resume/`` atomically (see the module docstring); returns it."""
        run = self.run_dir
        temporary = run / "resume.tmp"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir()
        state = {
            "online": self.online.state_dict(), "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(), "counters": self.counters(),
            "rng": self.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        torch.save(state, temporary / "state.pt")
        self.replay.save(temporary / "replay")
        write_json(temporary / "complete.json",
                   {"num_timesteps": self.num_timesteps, "written_at": utc_now()})
        final, old = run / "resume", run / "resume.old"
        if old.exists():
            shutil.rmtree(old)
        if final.exists():
            final.rename(old)
        temporary.rename(final)
        if old.exists():
            shutil.rmtree(old)
        return final

    def restore(self, folder: Path) -> None:
        """Load a snapshot written by ``write_snapshot`` (before ``train`` reopens the envs)."""
        state = torch.load(Path(folder) / "state.pt", map_location=self.device,
                           weights_only=True)
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        c = state["counters"]
        self.num_timesteps, self.gradient_updates = c["num_timesteps"], c["gradient_updates"]
        self.target_updates, self.pending = c["target_updates"], c["pending"]
        self.target_block, self.stage = c["target_block"], c["stage"]
        self.next_log_at, self.next_eval_at = c["next_log_at"], c["next_eval_at"]
        self.last_eval_at = c["last_eval_at"]
        self.next_checkpoint_at, self.keep_block = c["next_checkpoint_at"], c["keep_block"]
        self.spare_checkpoint = c["spare_checkpoint"]
        self.totals = dict(c["totals"])
        self.wall_offset, self.train_seconds = c["wall_seconds"], c["train_seconds"]
        self.resume_count = c["resume_count"] + 1
        self.replay.load(Path(folder) / "replay")
        self.started = time.perf_counter()
        self.interval = Interval(self.device, self.num_timesteps, self.gradient_updates)

    def load_init_model(self, record: dict) -> None:
        """Phase continuation: the online weights of a ``model.pt``; target = online."""
        path = Path(record["absolute_path"])
        if file_sha256(path) != record["sha256"]:
            raise RuntimeError(f"init_model {path} changed after it was checked")
        data = read_model(path)
        self.online.load_state_dict(data["state_dict"])
        self.target.load_state_dict(self.online.state_dict())
        for name, tensor in self.online.state_dict().items():
            if not torch.equal(tensor.cpu(), data["state_dict"][name]):
                raise RuntimeError(f"the weights loaded from {path} differ from the file")
        record["verified"] = True

    # -------------------------------------------------------------- the run

    def open_files(self, append: bool) -> None:
        run = self.run_dir
        self.files["progress"] = CsvLog(run / "progress.csv", progress_fields(self.cfg), append)
        if self.cfg.eval_every:
            self.files["curve"] = CsvLog(run / "eval_curve.csv", CURVE_FIELDS, append)
            self.files["games"] = CsvLog(run / "eval_games.csv", CURVE_GAME_FIELDS, append)

    def close(self) -> None:
        """Close every file and env. Safe to call more than once (also after a crash)."""
        for log in self.files.values():
            log.close()
        self.files = {}
        try:
            self.close_envs()
        finally:
            if self.eval_env is not None:
                self.eval_env.close()
                self.eval_env = None

    def _write_meta(self) -> None:
        write_json(self.run_dir / "meta.json", self.meta)

    def _stage_entry(self, seed: int) -> None:
        start, end, opponents = self.stages[self.stage]
        stages = self.meta.setdefault("stages", [])
        if not any(s["index"] == self.stage for s in stages):
            stages.append({"index": self.stage, "opponents": opponents, "timesteps": end - start,
                           "start_step": start, "env_seed": seed, "checkpoint": None})

    def _end_stage(self) -> None:
        """Save the stage checkpoint, then switch to the next stage's envs."""
        _, end, opponents = self.stages[self.stage]
        folder = self.run_dir / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"stage{self.stage}_{opponents_name(opponents)}_{end}.pt"
        save_model(path, self.online, **self.model_extra())
        for entry in self.meta.get("stages", []):
            if entry["index"] == self.stage:
                entry["checkpoint"] = path.relative_to(self.run_dir).as_posix()
        self.stage += 1
        self.running = []
        seed = self.open_envs(stage_seed(self.first_env_seed, self.stage, self.cfg.n_envs)
                              + RESUME_SEED_STRIDE * self.resume_count)
        self._stage_entry(seed)
        self._write_meta()

    def _request_stop(self, signum, frame) -> None:
        if self.stop_requested:
            raise KeyboardInterrupt
        self.stop_requested = True
        print("\nstopping after this step and writing a resume snapshot "
              "(press Ctrl+C again to stop at once, without a snapshot)", flush=True)

    def train(self, pause_at: int | None = None, resumed: bool = False) -> str:
        """Train to ``total_timesteps``; ``"finished"``, ``"paused"`` or ``"interrupted"``."""
        cfg = self.cfg
        self.open_files(append=resumed)
        previous = None
        try:
            if threading.current_thread() is threading.main_thread():
                previous = signal.signal(signal.SIGINT, self._request_stop)
            seed = self.open_envs()
            if resumed:
                self.meta.setdefault("resumes", [])[-1]["env_seed"] = seed
            self._stage_entry(seed)
            self._write_meta()
            if cfg.eval_every and self.last_eval_at is None:
                self.evaluate()
            while self.num_timesteps < cfg.total_timesteps:
                if self.stop_requested or (pause_at is not None
                                           and self.num_timesteps >= pause_at):
                    return self._pause("interrupted" if self.stop_requested else "paused")
                self.step()
                self._after_step()
            if cfg.eval_every and self.last_eval_at != self.num_timesteps:
                self.evaluate()
            if self.num_timesteps != self.interval.start_step:
                self.log()
            save_model(self.run_dir / "model.pt", self.online, **self.model_extra())
            for name in (*SNAPSHOT_DIRS, "resume.tmp"):
                shutil.rmtree(self.run_dir / name, ignore_errors=True)
            return "finished"
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
            self.close()

    def _after_step(self) -> None:
        cfg = self.cfg
        if self.num_timesteps >= self.next_log_at:
            self.log()
            while self.next_log_at <= self.num_timesteps:
                self.next_log_at += cfg.log_every
        if self.next_eval_at is not None and self.num_timesteps >= self.next_eval_at:
            self.evaluate()
            while self.next_eval_at <= self.num_timesteps:
                self.next_eval_at += cfg.eval_every
        if self.num_timesteps >= self.stages[self.stage][1] and \
                self.stage < len(self.stages) - 1:
            self._end_stage()
        if self.next_checkpoint_at is not None and self.num_timesteps >= self.next_checkpoint_at:
            while self.next_checkpoint_at <= self.num_timesteps:
                self.next_checkpoint_at += cfg.checkpoint_every
            self.save_checkpoint()
            if self.num_timesteps < cfg.total_timesteps:
                self.write_snapshot()
            self._write_meta()

    def _pause(self, status: str) -> str:
        folder = self.write_snapshot()
        self.meta.setdefault("pauses", []).append(
            {"status": status, "at_step": self.num_timesteps, "at": utc_now()})
        self._write_meta()
        print(f"{status} at step {self.num_timesteps:,}; snapshot {folder}. Continue with: "
              f"python -m rl.train_dqn --resume {self.run_dir}", flush=True)
        return status

    def summary(self) -> dict:
        return {"timesteps": self.num_timesteps, "gradient_updates": self.gradient_updates,
                "target_updates": self.target_updates, "episodes": dict(self.totals),
                "train_seconds": round(self.train_seconds, 1),
                "wall_seconds": round(self.wall_seconds(), 1)}


# ------------------------------------------------------------------ command line

def apply_runtime(cfg: DQNConfig) -> dict:
    """Set torch's threads and this process's priority; return what was set."""
    check_device(cfg.device)
    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)
    priority = raise_priority() if cfg.high_priority else "normal (high_priority off)"
    record = {"torch_threads": torch.get_num_threads(), "priority": priority,
              "vec_env": cfg.vec_env, "device": cfg.device}
    if cfg.device == "cuda":
        record["gpu"] = gpu_info()
        record["reproducibility"] = GPU_REPRODUCIBILITY
    return record


def load_json_config(path) -> DQNConfig:
    """``DQNConfig`` with the overrides in ``path`` (``_`` keys are comments)."""
    if path is None:
        return DQNConfig()
    with open(path, encoding="utf-8") as handle:
        return apply_overrides(DQNConfig(), strip_comments(json.load(handle)))


RUNTIME_OPTIONS = ("vec_env", "torch_threads", "high_priority", "device")


def parse_args(argv: list | None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", default=None, help="JSON file of DQNConfig overrides")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="override total_timesteps")
    parser.add_argument("--runs-dir", default=None, help="parent folder (default runs/)")
    parser.add_argument("--vec-env", choices=VEC_ENVS, default=None)
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--high-priority", action="store_true", default=None)
    parser.add_argument("--device", choices=DEVICES, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-games", type=int, default=None)
    parser.add_argument("--init-model", default=None,
                        help="start a new phase from this DQN model.pt (overrides the "
                             "config's init_model; the source run must have the same seed)")
    parser.add_argument("--resume", default=None,
                        help="a run folder of this script: continue it from its snapshot "
                             "(only --pause-at and the runtime options apply)")
    parser.add_argument("--pause-at", type=int, default=None,
                        help="stop with a resume snapshot once this many steps are done")
    parser.add_argument("--quiet", action="store_true", help="no progress lines")
    return parser.parse_args(argv)


def resolve_config(args) -> DQNConfig:
    cfg = load_json_config(args.config)
    overrides = {"total_timesteps": args.timesteps, "vec_env": args.vec_env,
                 "torch_threads": args.torch_threads, "high_priority": args.high_priority,
                 "device": args.device, "checkpoint_every": args.checkpoint_every,
                 "eval_every": args.eval_every, "eval_games": args.eval_games,
                 "init_model": args.init_model}
    return dataclasses.replace(cfg, **{k: v for k, v in overrides.items() if v is not None})


def main(argv: list | None = None) -> tuple[Path, str]:
    args = parse_args(argv)
    if args.resume:
        return resume(args, argv)
    cfg = resolve_config(args)
    runtime = apply_runtime(cfg)
    check_config(cfg, args.seed)  # before the run folder exists
    init_record = inspect_init_model(cfg)
    if init_record is not None and init_record["source_seed"] not in (None, args.seed):
        raise ValueError(f"init_model {cfg.init_model} comes from a seed "
                         f"{init_record['source_seed']} run; this run is seed {args.seed} "
                         f"(each seed continues its own previous phase, as PPO's start_from)")
    run_dir = new_run_dir("dqn", args.seed, args.runs_dir)
    with RunLog(run_dir, "dqn", args.seed, config_to_dict(cfg),
                argv=sys.argv if argv is None else ["-m", "rl.train_dqn", *argv]) as log:
        trainer = DQNTrainer(cfg, args.seed, run_dir, log.meta, quiet=args.quiet)
        log.meta.update({"algorithm": trainer.algorithm, "runtime": runtime,
                         "replay_bytes": trainer.replay.nbytes})
        if init_record is not None:
            trainer.load_init_model(init_record)
            log.meta["init_model"] = init_record
        write_json(run_dir / "meta.json", log.meta)
        with keep_awake():
            status = trainer.train(pause_at=args.pause_at)
        if status == "finished":
            log.finish(trainer.summary())
    print(f"run folder: {run_dir} ({status})")
    return run_dir, status


def resume(args, argv) -> tuple[Path, str]:
    """Continue an unfinished run from its newest complete snapshot."""
    run_dir = Path(args.resume)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("kind") != "dqn":
        raise SystemExit(f"{run_dir} is not a DQN run folder")
    if meta.get("finished_at"):
        raise SystemExit(f"{run_dir} already finished; start the next phase with init_model")
    snapshot = find_snapshot(run_dir)
    if snapshot is None:
        raise SystemExit(f"{run_dir} has no complete resume snapshot")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cfg = apply_overrides(DQNConfig(), config)
    changed = {k: getattr(args, k) for k in RUNTIME_OPTIONS if getattr(args, k) is not None}
    cfg = dataclasses.replace(cfg, **changed)
    runtime = apply_runtime(cfg)
    trainer = DQNTrainer(cfg, meta["seed"], run_dir, meta, quiet=args.quiet)
    trainer.restore(snapshot)
    for name in ("progress.csv", "eval_curve.csv", "eval_games.csv"):
        truncate_csv(run_dir / name, trainer.num_timesteps)
    meta.setdefault("resumes", []).append(
        {"from_step": trainer.num_timesteps, "snapshot": snapshot.name, "at": utc_now(),
         "git": git_info(), "runtime": runtime, "runtime_overrides": changed,
         "command": [sys.executable, *(sys.argv if argv is None
                                       else ["-m", "rl.train_dqn", *argv])]})
    write_json(run_dir / "meta.json", meta)
    with keep_awake():
        status = trainer.train(pause_at=args.pause_at, resumed=True)
    if status == "finished":
        meta["finished_at"] = utc_now()
        meta["summary"] = trainer.summary()
        write_json(run_dir / "meta.json", meta)
    print(f"run folder: {run_dir} ({status})")
    return run_dir, status


if __name__ == "__main__":
    main()
