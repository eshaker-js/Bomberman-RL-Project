"""Diagnostic evaluation of saved DQN models: trap assistance and gate-finishing.

Plays the deterministic (greedy) policy of each model with the existing
evaluation (``rl.evaluate_agent.evaluate_seeds``, ``rl.dqn.DQNPolicy``) on the
same ``TRAIN_EVAL_SEEDS`` games, with the safety filter's trap rule on or off,
and records per game what the training evaluation does not: bombs placed,
when the NPCs were all eliminated, when the gate was revealed and opened,
what the agent did after the gate opened, and the trap opportunities (states
where the trap rule forces BOMB) and whether the agent bombed there. It only
observes the env: training, the game and the evaluation code are unchanged.

    python -m rl.diagnose_dqn --games 200 --workers 5 \\
        --eval s0_d20_trap=runs/<d20 seed 0>/model.pt:trap \\
        --eval s0_d20_notrap=runs/<d20 seed 0>/model.pt:notrap \\
        --compare s0_d20_trap,s0_d20_notrap

A model's settings (danger map, safety filter, rewards, step limit) come from
its run folder's ``config.json`` (the folder of ``model.pt``, or the parent
of ``checkpoints/``); only ``trap_bomb`` is set by the ``:trap`` / ``:notrap``
suffix. Output: ``runs/diagnostics/<time>_<name>/`` with ``games.csv`` (one
row per model and game), ``summary.csv``/``summary.json`` and
``comparisons.json`` (game-by-game outcome tables of the ``--compare`` pairs).
"""

import argparse
import csv
import dataclasses
import json
import multiprocessing
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from game.environment import AGENT_ID, GATE_POSITION, Action
from rl.bomberman_env import ACTIONS, BombermanGymEnv, bomb_refused
from rl.config import DQNConfig, apply_overrides
from rl.evaluate_agent import evaluate_seeds
from rl.run_logging import git_info, utc_now, write_json
from rl.safety import action_mask
from rl.seeds import train_eval_seeds

OUTCOMES = ("win", "loss", "draw", "timeout")
BOMB = ACTIONS.index(Action.BOMB)
WAIT = ACTIONS.index(Action.WAIT)


@dataclasses.dataclass(frozen=True)
class Spec:
    label: str
    model: str
    trap: bool

    @property
    def run_dir(self) -> Path:
        model = Path(self.model)
        return model.parent.parent if model.parent.name == "checkpoints" else model.parent


def parse_spec(text: str) -> Spec:
    """``LABEL=PATH:trap`` or ``LABEL=PATH:notrap``."""
    label, _, rest = text.partition("=")
    path, _, trap = rest.rpartition(":")
    if not label or not path or trap not in ("trap", "notrap"):
        raise argparse.ArgumentTypeError(f"expected LABEL=PATH:trap|notrap, got {text!r}")
    return Spec(label, path, trap == "trap")


def run_config(spec: Spec) -> DQNConfig:
    config = json.loads((spec.run_dir / "config.json").read_text(encoding="utf-8"))
    return apply_overrides(DQNConfig(), config)


class GateRecorder:
    """Passes ``reset``/``step``/``state`` through to a ``BombermanGymEnv`` and records each game."""

    def __init__(self, env: BombermanGymEnv, mask_mode: str) -> None:
        self.env = env
        self.mask_mode = mask_mode
        self.games: list = []
        self.game: dict | None = None

    @property
    def state(self) -> dict:
        return self.env.state

    def reset(self, *, seed=None, options=None):
        result = self.env.reset(seed=seed, options=options)
        self.game = {"bombs": 0, "npc_deaths": 0, "all_npcs_dead_step": None,
                     "gate_hidden_when_npcs_dead": None, "gate_revealed_step": None,
                     "gate_opened_step": None, "gate_distance_at_open": None,
                     "min_gate_distance_after_open": None, "cells_after_open": set(),
                     "waits_after_open": 0, "bombs_after_open": 0,
                     "trap_opportunities": 0, "trap_opportunities_bombed": 0}
        return result

    def step(self, action):
        game, before = self.game, self.env.state
        action = int(action)
        me = before["characters"][AGENT_ID]
        if not me["dead"] and before["outcome"] is None:
            trapping = action_mask(before, AGENT_ID, self.mask_mode, True)
            if trapping.sum() == 1 and trapping[BOMB] and not np.array_equal(
                    trapping, action_mask(before, AGENT_ID, self.mask_mode, False)):
                game["trap_opportunities"] += 1
                game["trap_opportunities_bombed"] += action == BOMB
        placed = (action == BOMB and not me["dead"] and not bomb_refused(before, AGENT_ID))
        game["bombs"] += placed
        opened_before = game["gate_opened_step"] is not None
        if opened_before:
            game["waits_after_open"] += action == WAIT
            game["bombs_after_open"] += placed
        result = self.env.step(action)
        state = self.env.state
        step = state["steps"]
        for event in state["events"]:
            if event["type"] == "death" and event["character"] != AGENT_ID:
                game["npc_deaths"] += 1
            elif event["type"] == "gate_revealed":
                game["gate_revealed_step"] = step
            elif event["type"] == "gate_opened":
                game["gate_opened_step"] = step
        if game["all_npcs_dead_step"] is None and all(c["dead"] for c in state["characters"][1:]):
            game["all_npcs_dead_step"] = step
            game["gate_hidden_when_npcs_dead"] = state["gate"]["state"] == "hidden"
        agent = state["characters"][AGENT_ID]
        if game["gate_opened_step"] is not None and not agent["dead"]:
            distance = abs(agent["x"] - GATE_POSITION[0]) + abs(agent["y"] - GATE_POSITION[1])
            if not opened_before:
                game["gate_distance_at_open"] = distance
            best = game["min_gate_distance_after_open"]
            game["min_gate_distance_after_open"] = distance if best is None else min(best, distance)
            game["cells_after_open"].add((agent["x"], agent["y"]))
        if result[2] or result[3]:
            game["cells_after_open"] = len(game["cells_after_open"])
            self.games.append(game)
        return result

    def close(self) -> None:
        self.env.close()


def play(task: tuple) -> list:
    """One worker task: ``spec`` on ``seeds``; one row per game."""
    spec, seeds = task
    import torch
    torch.set_num_threads(1)
    from rl.dqn import load_dqn_policy
    from rl.evaluate_agent import check_observation

    cfg = run_config(spec)
    env_cfg = dataclasses.replace(cfg.env, trap_bomb=spec.trap)
    policy = load_dqn_policy(spec.model, env_cfg.action_mask, spec.trap)
    check_observation(policy.model, env_cfg.danger_obs, spec.model)
    recorder = GateRecorder(BombermanGymEnv("rule", env_cfg), env_cfg.action_mask)
    per_game: list = []
    try:
        evaluate_seeds(recorder, policy, seeds, per_game)
    finally:
        recorder.close()
    rows = []
    for base, extra in zip(per_game, recorder.games, strict=True):
        row = {"label": spec.label, "model": spec.model, "trap": spec.trap, **base, **extra}
        opened, end = row["gate_opened_step"], row["steps"]
        row["all_npcs_dead"] = row["all_npcs_dead_step"] is not None
        row["gate_opened"] = opened is not None
        row["timeout_after_open"] = opened is not None and row["outcome"] == "timeout"
        row["steps_open_to_end"] = end - opened if opened is not None else None
        rows.append(row)
    return rows


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 2) if values else None


def _median(values) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def summarize(rows: list) -> dict:
    n = len(rows)
    out = {"games": n}
    for outcome in OUTCOMES:
        out[f"{outcome}_rate"] = round(sum(r["outcome"] == outcome for r in rows) / n, 4)
    out["self_kill_rate"] = round(sum(r["self_kill"] > 0 for r in rows) / n, 4)
    for key in ("kills", "crates", "bombs", "steps"):
        out[f"{key}_per_game"] = round(sum(r[key] for r in rows) / n, 3)
    opened = [r for r in rows if r["gate_opened"]]
    out.update({
        "all_npcs_dead_games": sum(r["all_npcs_dead"] for r in rows),
        "agent_killed_all_3": sum(r["kills"] >= 3 for r in rows),
        "gate_hidden_when_npcs_dead": sum(bool(r["gate_hidden_when_npcs_dead"]) for r in rows),
        "gate_opened_games": len(opened),
        "wins_after_open": sum(r["outcome"] == "win" for r in opened),
        "timeouts_after_open": sum(r["timeout_after_open"] for r in rows),
        "losses_after_open": sum(r["outcome"] in ("loss", "draw") for r in opened),
        "open_to_win_mean": _mean(r["steps_open_to_end"] for r in opened if r["outcome"] == "win"),
        "open_to_win_median": _median(r["steps_open_to_end"] for r in opened
                                      if r["outcome"] == "win"),
        "open_to_timeout_mean": _mean(r["steps_open_to_end"] for r in opened
                                      if r["outcome"] == "timeout"),
        "gate_distance_at_open_mean": _mean(r["gate_distance_at_open"] for r in opened),
        "after_open_timeouts_min_gate_distance_mean": _mean(
            r["min_gate_distance_after_open"] for r in opened if r["outcome"] == "timeout"),
        "after_open_timeouts_cells_visited_mean": _mean(
            r["cells_after_open"] for r in opened if r["outcome"] == "timeout"),
        "after_open_timeouts_wait_share": _share(
            [r for r in opened if r["outcome"] == "timeout"], "waits_after_open"),
        "npcs_dead_to_open_mean": _mean(
            r["gate_opened_step"] - r["all_npcs_dead_step"] for r in opened),
        "trap_opportunities_per_game": round(sum(r["trap_opportunities"] for r in rows) / n, 3),
        "trap_opportunities_bombed_share": _ratio(
            sum(r["trap_opportunities_bombed"] for r in rows),
            sum(r["trap_opportunities"] for r in rows)),
        "timeouts_without_all_npcs_dead": sum(r["outcome"] == "timeout" and not r["all_npcs_dead"]
                                              for r in rows),
    })
    return out


def _ratio(part, whole):
    return round(part / whole, 4) if whole else None


def _share(rows: list, key: str):
    steps = sum(r["steps_open_to_end"] for r in rows)
    return _ratio(sum(r[key] for r in rows), steps)


def compare(a: list, b: list) -> dict:
    """Game-by-game: ``a``'s outcome (rows) against ``b``'s (columns) on the same seeds."""
    by_seed = {r["seed"]: r for r in b}
    table = {x: dict.fromkeys(OUTCOMES, 0) for x in OUTCOMES}
    flags = {"npcs_dead_a_only": 0, "npcs_dead_b_only": 0, "gate_opened_a_only": 0,
             "gate_opened_b_only": 0, "same_outcome": 0, "identical_game": 0}
    for ra in a:
        rb = by_seed[ra["seed"]]
        table[ra["outcome"]][rb["outcome"]] += 1
        flags["same_outcome"] += ra["outcome"] == rb["outcome"]
        flags["identical_game"] += (ra["outcome"], ra["steps"], ra["kills"], ra["crates"],
                                    ra["bombs"]) == (rb["outcome"], rb["steps"], rb["kills"],
                                                     rb["crates"], rb["bombs"])
        flags["npcs_dead_a_only"] += ra["all_npcs_dead"] and not rb["all_npcs_dead"]
        flags["npcs_dead_b_only"] += rb["all_npcs_dead"] and not ra["all_npcs_dead"]
        flags["gate_opened_a_only"] += ra["gate_opened"] and not rb["gate_opened"]
        flags["gate_opened_b_only"] += rb["gate_opened"] and not ra["gate_opened"]
    return {"outcomes_a_rows_b_columns": table, **flags}


def main(argv: list | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", dest="specs", type=parse_spec, action="append", required=True,
                        help="LABEL=PATH:trap|notrap (repeat)")
    parser.add_argument("--compare", action="append", default=[], help="LABEL_A,LABEL_B")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=50, help="games per worker task")
    parser.add_argument("--name", default="dqn_trap_gate")
    parser.add_argument("--out-dir", default="runs/diagnostics")
    args = parser.parse_args(argv)
    labels = [s.label for s in args.specs]
    if len(set(labels)) != len(labels):
        parser.error("labels must be unique")
    pairs = [tuple(c.split(",")) for c in args.compare]
    for pair in pairs:
        if len(pair) != 2 or not set(pair) <= set(labels):
            parser.error(f"--compare needs two known labels, got {pair}")
    for spec in args.specs:
        cfg = run_config(spec)
        if not Path(spec.model).is_file():
            parser.error(f"{spec.model} does not exist")
        print(f"{spec.label}: {spec.model} trap={spec.trap} mask={cfg.env.action_mask} "
              f"danger_obs={cfg.env.danger_obs} max_steps={cfg.env.max_steps}", flush=True)

    out = Path(args.out_dir) / f"{datetime.now():%Y%m%d-%H%M%S}_{args.name}"
    out.mkdir(parents=True, exist_ok=False)
    seeds = list(train_eval_seeds(args.games))
    tasks = [(spec, seeds[i:i + args.chunk]) for spec in args.specs
             for i in range(0, len(seeds), args.chunk)]
    write_json(out / "settings.json", {
        "started": utc_now(), "argv": sys.argv if argv is None else argv, "git": git_info(),
        "games": args.games, "seeds": [seeds[0], seeds[-1]], "opponents": "3 x rule",
        "policy": "deterministic greedy (DQNPolicy)", "specs": [dataclasses.asdict(s) | {
            "run_dir": str(s.run_dir)} for s in args.specs], "compare": pairs})
    began = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    rows: list = []
    with context.Pool(args.workers) as pool:
        for done, part in enumerate(pool.imap(play, tasks), 1):
            rows.extend(part)
            print(f"[{time.perf_counter() - began:6.0f} s] {done}/{len(tasks)} tasks "
                  f"({part[0]['label']})", flush=True)
    fields = list(rows[0])
    with open(out / "games.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    grouped = {label: [r for r in rows if r["label"] == label] for label in labels}
    summary = {label: summarize(group) for label, group in grouped.items()}
    write_json(out / "summary.json", summary)
    keys = list(next(iter(summary.values())))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", *keys])
        for label, values in summary.items():
            writer.writerow([label, *(values[k] for k in keys)])
    write_json(out / "comparisons.json", {
        f"{a} vs {b}": compare(grouped[a], grouped[b]) for a, b in pairs})
    print(f"{len(rows)} games in {time.perf_counter() - began:.0f} s; results folder: {out}")
    return out


if __name__ == "__main__":
    main()
