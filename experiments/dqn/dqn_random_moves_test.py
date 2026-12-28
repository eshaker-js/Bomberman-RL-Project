"""Do a few random moves after the opponents are dead get the DQN agent unstuck?

Run from the repository root (nothing is trained and no run folder is changed):

    python experiments/dqn/dqn_random_moves_test.py --seeds 0
    python experiments/dqn/dqn_random_moves_test.py --chance 0.10 --workers 8

Every final DQN model plays the 200 official evaluation maps (seeds 1,000,000
to 1,000,199) against 3 random bots, three times:

- ``normal``: exactly as published, always the best allowed action. Every game
  is compared with ``docs/figures/data/dqn/seed<N>/games.csv``. If they don't
  match, the other two rows mean nothing.
- ``nudge``: the same until all 3 opponents are dead. From then on 10% of the
  moves are random moves the safety filter allows, the rest are DQN's.
- ``wait``: use the same random draws per game step. Stand still between
  interventions when allowed, otherwise take the sampled action. Different
  boards can have different allowed actions, so paired draws can yield
  different moves.

The comparison asks whether DQN actions help under this intervention.
Published scores stay the ones from ``normal``.

Results go to a new folder ``runs/<time>_dqn-random-moves/``: ``summary.csv``
(one row per model and mode), ``games.csv`` (one row per game: when the
opponents died, when the gate opened, whether the game ended up repeating
itself) and ``settings.json``.

A PPO run folder works too, with ``--run`` (its published games are not in the
repository, so there is nothing to compare ``normal`` with).
"""

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "rl" / "eval_protocol.py").is_file():
    sys.exit("Run this from the repository root (the folder with rl/ and docs/).")
sys.path.insert(0, str(ROOT))

import numpy as np

from game.environment import AGENT_ID, Action
from rl.bomberman_env import ACTIONS, BombermanGymEnv
from rl.config import EnvConfig
from rl.evaluate_agent import (
    PPOPolicy,
    check_observation,
    detect_kind,
    evaluate_seeds,
    run_settings,
    run_trap_bomb,
)

from rl.run_logging import git_info
from rl.safety import action_mask
from rl.seeds import eval_seeds

PUBLISHED = ROOT / "docs" / "figures" / "data" / "dqn"
MODES = ("normal", "nudge", "wait")
OUTCOMES = ("win", "loss", "draw", "timeout")
LEVELS = ("random", "noisy50", "noisy25", "noisy10", "rule")
WAIT = ACTIONS.index(Action.WAIT)
CHUNK = 25  # games per worker task
LAST = 200  # "cells_last_200": how many cells it visits in the last 200 steps


class Watcher:
    """The policy, plus the random moves of ``mode`` and notes on each game.

    ``rl.evaluate_agent.evaluate_seeds`` plays it like any other policy. The
    random numbers depend only on ``noise_seed`` and the map, so a rerun
    gives the same games.
    """

    def __init__(self, policy, mode: str, chance: float, noise_seed: int) -> None:
        self.policy, self.mode = policy, mode
        self.chance, self.noise_seed = chance, noise_seed

    def start(self, seed: int) -> None:
        self.rng = np.random.default_rng([self.noise_seed, seed])
        self.dead_step = self.gate_step = None
        self.random_moves = 0
        self.cells: list = []
        self.boards: dict = {}
        self.repeat_from = self.repeat_length = None

    def reset(self) -> None:
        self.policy.reset()

    def act(self, obs, state: dict) -> int:
        me, step = state["characters"][AGENT_ID], state["steps"]
        self.cells.append((me["x"], me["y"]))
        if state["all_npcs_dead"]:
            if self.dead_step is None:
                self.dead_step = step
            if self.gate_step is None and state["gate"]["state"] == "open":
                self.gate_step = step
            if self.mode != "normal":
                return self.nudged(obs, state)
            self.look_for_repeat(state, step)
        return self.policy.act(obs, state)

    def nudged(self, obs, state: dict) -> int:
        # Two draws every step, so nudge and wait get their random moves on the same steps.
        roll, pick = self.rng.random(2)
        allowed = np.flatnonzero(
            action_mask(state, AGENT_ID, self.policy.action_mask or "off", self.policy.trap_bomb))
        choice = int(allowed[int(pick * len(allowed))])
        if roll < self.chance:
            self.random_moves += 1
            return choice
        if self.mode == "nudge":
            return self.policy.act(obs, state)
        return WAIT if WAIT in allowed else choice

    def look_for_repeat(self, state: dict, step: int) -> None:
        """The first step whose whole board comes back later, and after how many steps.

        With the opponents dead and no random moves the same board always
        leads to the same next board, so from there the game can't end.
        """
        if self.repeat_from is not None:
            return
        board = repr([value for key, value in state.items() if key not in ("steps", "events")])
        first = self.boards.setdefault(board, step)
        if first != step:
            self.repeat_from, self.repeat_length = first, step - first

    def notes(self) -> dict:
        return {"opponents_dead_step": self.dead_step, "gate_open_step": self.gate_step,
                "random_moves": self.random_moves,
                "repeats_from_step": self.repeat_from, "repeat_length": self.repeat_length,
                "cells_last_200": len(set(self.cells[-LAST:]))}


def load_policy(run: Path):
    """The agent with the danger map, filter and trap it trained with, as ``rl.eval_protocol``."""
    trained, trap = run_settings(run), run_trap_bomb(run)
    if detect_kind(run) == "dqn":
        from rl.dqn import load_dqn_policy
        model = run / "model.pt"
        policy = load_dqn_policy(model, trained["action_mask"], trap)
    else:
        model = run / "model.zip"
        policy = PPOPolicy(model, action_mask=trained["action_mask"], trap_bomb=trap)
    check_observation(policy.model, trained["danger_obs"], model)
    return policy, trained["danger_obs"]


def play(task: tuple) -> list:
    """One worker task: one model, one mode, a few maps."""
    label, run, mode, level, seeds, chance, noise_seed = task
    import torch
    torch.set_num_threads(1)
    policy, danger_obs = load_policy(Path(run))
    watcher = Watcher(policy, mode, chance, noise_seed)
    env = BombermanGymEnv(level, EnvConfig(danger_obs=danger_obs))
    rows = []
    try:
        for seed in seeds:
            watcher.start(seed)
            played: list = []
            evaluate_seeds(env, watcher, [seed], played)
            rows.append({"model": label, "mode": mode, "level": level, **played[0],
                         **watcher.notes()})
    finally:
        env.close()
    return rows


def read_csv(path: Path) -> list:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_final_models(runs_dir: Path, seeds: list) -> dict:
    """``{seed: D22 run folder}`` from the run index, checked against its model hash."""
    index = {int(r["seed"]): r for r in read_csv(PUBLISHED / "runs.csv") if r["phase"] == "d22"}
    found = {}
    for seed in seeds:
        name, want = index[seed]["run"], index[seed]["model_sha256"]
        places = [runs_dir / name, runs_dir / "dqn_final" / f"seed{seed}", *runs_dir.rglob(name)]
        run = next((p for p in places if (p / "model.pt").is_file()), None)
        if run is None:
            sys.exit(f"Seed {seed}: no {name} (with model.pt) under {runs_dir}. Unpack "
                     f"dqn_final_10seeds.zip and give the directory containing dqn_final with --runs-dir.")
        if sha256(run / "model.pt") != want:
            sys.exit(f"Seed {seed}: {run / 'model.pt'} is not the published model (its "
                     f"SHA-256 differs from docs/figures/data/dqn/runs.csv).")
        found[seed] = run
    return found


def differences(rows: list, seed: int, level: str) -> int:
    """How many ``normal`` games differ from the published ones (outcome, length, kills, crates)."""
    published = {int(r["seed"]): r for r in read_csv(PUBLISHED / f"seed{seed}" / "games.csv")
                 if r["level"] == level}
    return sum(any(str(r[k]) != published[r["seed"]][k]
                   for k in ("outcome", "steps", "kills", "crates")) for r in rows)


def summarize(label: str, mode: str, level: str, rows: list) -> dict:
    timeouts = [r for r in rows if r["outcome"] == "timeout"]
    return {"model": label, "mode": mode, "level": level, "games": len(rows),
            **{o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES},
            "win_percent": round(100 * sum(r["outcome"] == "win" for r in rows) / len(rows), 2),
            "timeouts_opponents_dead": sum(r["opponents_dead_step"] is not None
                                           for r in timeouts),
            "timeouts_gate_open": sum(r["gate_open_step"] is not None for r in timeouts),
            "timeouts_repeating": sum(r["repeats_from_step"] is not None for r in timeouts)}


def show(rows: list) -> None:
    print(f"{'model':>10} {'mode':>7} {'games':>6} {'win %':>6} {'win':>5} {'loss':>5} "
          f"{'draw':>5} {'timeout':>8}   of the timeouts: bots dead / gate open / repeating")
    for r in rows:
        # Repeats are only looked for in normal play: random moves break them.
        repeating = r["timeouts_repeating"] if r["mode"] == "normal" else "-"
        print(f"{r['model']:>10} {r['mode']:>7} {r['games']:>6} {r['win_percent']:>6.1f} "
              f"{r['win']:>5} {r['loss']:>5} {r['draw']:>5} {r['timeout']:>8}   "
              f"{r['timeouts_opponents_dead']} / {r['timeouts_gate_open']} / {repeating}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"),
                        help="where the DQN run folders are (default runs)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)),
                        choices=range(10), metavar="N", help="DQN seeds (default all ten)")
    parser.add_argument("--run", type=Path,
                        help="one run folder instead, without the check against the published games")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--level", default="random", choices=LEVELS)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--chance", type=float, default=0.10,
                        help="share of random moves once the opponents are dead (default 0.10)")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--out-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if not 0 < args.chance <= 1:
        parser.error("--chance must be above 0 and at most 1")
    if not 1 <= args.games <= 200:
        parser.error("--games must be 1 to 200")

    if args.run:
        models = {args.run.name: args.run}
    else:
        models = {f"seed{s}": run for s, run in
                  find_final_models(args.runs_dir, sorted(set(args.seeds))).items()}
    modes = [m for m in MODES if m in args.modes]
    seeds = list(eval_seeds(args.games))
    tasks = [(label, str(run), mode, args.level, seeds[i:i + CHUNK], args.chance, args.noise_seed)
             for label, run in models.items() for mode in modes
             for i in range(0, len(seeds), CHUNK)]
    out = args.out_dir / f"{datetime.now():%Y%m%d-%H%M%S}_dqn-random-moves"
    out.mkdir(parents=True)
    (out / "settings.json").write_text(json.dumps({
        "models": {label: run.as_posix() for label, run in models.items()}, "modes": modes,
        "level": args.level, "maps": [seeds[0], seeds[-1]], "chance": args.chance,
        "noise_seed": args.noise_seed, "workers": args.workers, "git": git_info()},
        indent=2), encoding="utf-8")
    print(f"{len(models)} model(s) x {len(modes)} modes x {len(seeds)} games against 3 "
          f"{args.level} bots, {args.workers} workers", flush=True)

    began, games = time.perf_counter(), []
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for done, rows in enumerate(pool.imap(play, tasks), 1):
            games += rows
            print(f"\r{done}/{len(tasks)} parts, {time.perf_counter() - began:.0f} s",
                  end="", flush=True)
    print("\n")
    write_csv(out / "games.csv", games)

    summary = [summarize(label, mode, args.level,
                         [g for g in games if g["model"] == label and g["mode"] == mode])
               for label in models for mode in modes]
    if len(models) > 1:
        summary += [summarize("all", mode, args.level, [g for g in games if g["mode"] == mode])
                    for mode in modes]
    write_csv(out / "summary.csv", summary)
    show(summary)

    if "normal" in modes and not args.run:
        wrong = {label: n for label in models
                 if (n := differences([g for g in games if g["model"] == label
                                       and g["mode"] == "normal"], int(label[4:]), args.level))}
        if wrong:
            sys.exit(f"\nCHECK FAILED: normal play differs from the published games in {wrong} "
                  f"(model: games). Don't use the other rows until that's explained.")
        else:
            print("\nCheck passed: every normal game matches the published one "
                  "(outcome, length, kills, crates).")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
