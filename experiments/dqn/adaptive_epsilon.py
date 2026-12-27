"""Run the development-only sweep with python -m experiments.dqn.adaptive_epsilon."""

import csv
import hashlib
import json
import shutil
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from agents.match import bot_seed
from experiments.dqn import epsilon_pilot as pilot
from game.environment import NPC_IDS
from rl.bomberman_env import BombermanGymEnv
from rl.evaluate_agent import evaluate_seeds
from rl.observation import GATE_OPEN, ME, OPPONENTS
from rl.run_logging import dependency_versions, git_info, new_run_dir, utc_now, write_json


POLICIES = {"A": (0.0, 0.10), "B": (0.01, 0.10), "C": (0.01, 0.05)}
SOURCES = {
    "random": Path("docs/figures/data/dqn_diagnostics/01_random"),
    "rule": Path("docs/figures/data/dqn_diagnostics/02_rule"),
}
KEYS = {(s, m) for s in pilot.TRAINING for m in pilot.MAPS}


def in_combat(obs):
    return bool(obs[OPPONENTS].any())


class AdaptivePolicy(pilot.EpsilonPolicy):
    def __init__(self, greedy, env, training_seed, name):
        self.before, self.after = POLICIES[name]
        super().__init__(greedy, env, training_seed, self.after)

    def reset(self):
        # Request the full step-indexed stream even when combat epsilon is zero.
        self.epsilon = self.after
        super().reset()
        self.combat_explorations = 0

    def act(self, obs, state):
        combat = in_combat(obs)
        self.epsilon = self.before if combat else self.after
        action = super().act(obs, state)
        if combat:
            self.combat_explorations = self.explorations
        return action


class PhaseRecorder(BombermanGymEnv):
    """Record the first opponent-free observation, including a terminal transition."""

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.cleared = None
        self.open_before = self.open_at = self.survived = False
        self.last_open = bool(obs[GATE_OPEN].any())
        return obs, info

    def step(self, action):
        result = super().step(action)
        obs = result[0]
        opened = bool(obs[GATE_OPEN].any())
        if self.cleared is None and not in_combat(obs):
            self.cleared = result[4]["steps"]
            self.open_before, self.open_at = self.last_open, opened
            self.survived = bool(obs[ME].any())
        self.last_open = opened
        return result


class SmokePolicy(AdaptivePolicy):
    """Check the adaptive action against the original policy on each combat step."""

    def reset(self):
        super().reset()
        self.reference = pilot.EpsilonPolicy(self.greedy, self.env, self.training_seed, self.before)
        self.reference.reset()
        if self.before and not np.array_equal(self.draws, self.reference.draws):
            raise RuntimeError("Mismatched exploration streams")
        self.trace = []

    def act(self, obs, state):
        # Ground truth is confined to verification and never selects the action.
        action = super().act(obs, state)
        combat = any(not state["characters"][i]["dead"] for i in NPC_IDS)
        if combat != in_combat(obs) or self.epsilon != (self.before if combat else self.after):
            raise RuntimeError("Wrong phase or epsilon")
        if combat:
            expected = self.reference.act(obs, state)
            if action != expected or self.explorations != self.reference.explorations:
                raise RuntimeError("Combat prefix differs from static policy")
        self.trace.append((action, self.epsilon, self.explorations))
        return action


def play(path, cfg, seed, name, level, maps, test=False):
    env = PhaseRecorder(level, cfg)
    policy = (SmokePolicy if test else AdaptivePolicy)(pilot.load(path, cfg), env, seed, name)
    rows = []
    try:
        for m in maps:
            games = []
            evaluate_seeds(env, policy, [m], games)
            game, = games
            steps = game["steps"]
            dead = env.cleared is not None
            if game.pop("seed") != m or (game["outcome"] == "timeout" and steps != cfg.max_steps):
                raise RuntimeError("Unexpected seed or early timeout")
            if test:
                if dead != all(env.state["characters"][i]["dead"] for i in NPC_IDS):
                    raise RuntimeError("Incorrect terminal opponent status")
                game["trace"] = policy.trace
            rows.append(dict(level=level, policy=name, training_seed=seed, map_seed=m, **game,
                             explorations=policy.explorations,
                             combat_explorations=policy.combat_explorations,
                             post_explorations=policy.explorations - policy.combat_explorations,
                             all_dead=dead, survived_clear=env.survived, last_death_step=env.cleared,
                             gate_open_before=env.open_before, gate_open_at_clear=env.open_at,
                             gate_open=env.last_open, post_steps=steps - env.cleared if dead else 0))
    finally:
        env.close()
    return rows


def smoke(path, cfg):
    checks = []
    for level in SOURCES:
        for name in POLICIES:
            args = (path, cfg, 0, name, level, pilot.MAPS[:1])
            row, = play(*args, test=True)
            if [row] != play(*args, test=True):
                raise RuntimeError("Trace failed to reproduce")
            combat = row["steps"] - row["post_steps"]
            if not combat or (level == "random" and not row["post_steps"]):
                raise RuntimeError("Insufficient phase coverage")
            checks.append(dict(level=level, policy=name, combat_actions_checked=combat,
                               post_actions_checked=row["post_steps"], reproducible_trace=True))
    return checks


def key(r):
    return int(r["training_seed"]), int(r["map_seed"])


def saved_games(settings):
    saved = {}
    for level, folder in SOURCES.items():
        prior = json.loads((folder / "config.json").read_text("utf-8"))
        for field in ("models", "env", "root_seed", "map_to_bot_seeds", "device", "torch_threads"):
            if prior[field] != json.loads(json.dumps(settings[field])):
                raise ValueError(f"{level} differs in {field}")
        if prior["opponents"] != f"3 x {level}" or tuple(prior["epsilons"]) != pilot.EPSILONS:
            raise ValueError("Incorrect static pilot")
        for eps in pilot.EPSILONS:
            path = folder / f"games_{eps:.3f}.csv"
            with path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if (len(rows) != len(KEYS) or {key(r) for r in rows} != KEYS
                    or any(float(r["epsilon"]) != eps for r in rows)):
                raise ValueError(f"Invalid pairs in {path}")
            settings["input_sha256"][path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            saved[level, eps] = {key(r): r for r in rows}
    return saved


def metrics(rows):
    def ratio(n, d):
        return n / d if d else None

    counts = pilot.summarize(rows)
    reached = sum(r["all_dead"] for r in rows)
    survived = sum(r["survived_clear"] for r in rows)
    post_win = sum(r["post_steps"] for r in rows if r["outcome"] == "win")
    return dict(**counts, all_dead_games=reached, all_dead_rate=reached / len(rows),
                survived_clear_games=survived, survived_clear_rate=survived / len(rows),
                win_given_clear=ratio(counts["win"], reached),
                win_given_survived=ratio(counts["win"], survived),
                timeout_given_clear=ratio(counts["timeout_all_dead"], reached),
                post_timeout_rate=counts["timeout_all_dead"] / len(rows),
                post_steps_to_win=ratio(post_win, counts["win"]),
                gate_open_before=sum(r["gate_open_before"] for r in rows),
                gate_open_at_clear=sum(r["gate_open_at_clear"] for r in rows),
                combat_explorations=statistics.mean(r["combat_explorations"] for r in rows),
                post_explorations=statistics.mean(r["post_explorations"] for r in rows),
                gained_vs_combat=sum(r["matched_outcome"] != "win" and r["outcome"] == "win"
                                     for r in rows),
                lost_vs_combat=sum(r["matched_outcome"] == "win" and r["outcome"] != "win"
                                   for r in rows))


def report(out, games, saved):
    pooled, per_seed, stats = [], [], []
    arms = dict(saved)
    for level in SOURCES:
        for name, (before, _) in POLICIES.items():
            group = sorted((r for r in games if r["level"] == level and r["policy"] == name), key=key)
            if len(group) != len(KEYS) or {key(r) for r in group} != KEYS:
                raise ValueError("Missing or duplicate pairs")
            for r in group:
                prior = saved[level, before][key(r)]
                r["baseline"] = saved[level, 0][key(r)]["outcome"]
                r["matched_outcome"] = prior["outcome"]
                r["matched_steps"] = int(prior["steps"])
                if r["all_dead"] != (prior["all_dead"] == "True"):
                    raise RuntimeError("Combat outcome differs from matched static game")
                if not r["post_steps"] and any(str(r[k]) != v for k, v in prior.items()
                                                if k in r and k != "baseline"):
                    raise RuntimeError("Divergence before switch")
            arms[level, name] = {key(r): r for r in group}
            pilot.save(out, f"games_{level}_{name}.csv", group)
            result = metrics(group)
            pooled.append(dict(level=level, policy=name, **result))
            seeds = [dict(level=level, policy=name, training_seed=s,
                          **metrics([r for r in group if r["training_seed"] == s]))
                     for s in pilot.TRAINING]
            per_seed.extend(seeds)
            for field in result:
                vals = [r[field] for r in seeds if r[field] is not None]
                stats.append(dict(level=level, policy=name, metric=field, seeds=len(vals),
                                  mean=statistics.mean(vals) if vals else None,
                                  sd=statistics.stdev(vals) if len(vals) > 1 else None))
    pilot.save(out, "summary.csv", pooled)
    pilot.save(out, "per_seed.csv", per_seed)
    pilot.save(out, "seed_stats.csv", stats)
    combined = []
    for s in [None, *pilot.TRAINING]:
        keys = [k for k in KEYS if s is None or k[0] == s]
        for policy in [*pilot.EPSILONS, *POLICIES]:
            wins = {level: sum(arms[level, policy][k]["outcome"] == "win" for k in keys)
                    for level in SOURCES}
            if policy == 0:
                baseline = wins
            label = f"Adaptive {policy}" if policy in POLICIES else f"Static {policy:.3f}"
            combined.append(dict(training_seed=s, policy=label,
                                 random_win_pct=100 * wins["random"] / len(keys),
                                 rule_win_pct=100 * wins["rule"] / len(keys),
                                 random_delta_pp=100 * (wins["random"] - baseline["random"]) / len(keys),
                                 rule_delta_pp=100 * (wins["rule"] - baseline["rule"]) / len(keys),
                                 equal_weight_win_pct=50 * sum(wins.values()) / len(keys)))
    pilot.save(out, "combined.csv", [r for r in combined if r["training_seed"] is None])
    pilot.save(out, "combined_per_seed.csv", [r for r in combined if r["training_seed"] is not None])


def main():
    start = time.perf_counter()
    models, cfg = pilot.checkpoints()
    settings = dict(started=utc_now(), git=git_info(), versions=dependency_versions(),
                    command="python -m experiments.dqn.adaptive_epsilon", models=models,
                    env=asdict(cfg), workers=pilot.WORKERS, device="cpu", torch_threads=1,
                    map_to_bot_seeds={m: [bot_seed(m, i) for i in NPC_IDS] for m in pilot.MAPS},
                    static_sources=SOURCES, input_sha256={}, opponents=["3 x random", "3 x rule"],
                    root_seed=pilot.ROOT_SEED, rng="PCG64([root_seed, training_seed, map_seed]), "
                    "one coin then six action keys per step, no stream restart at phase change",
                    policies=POLICIES, epsilon_order=["any obs[OPPONENTS]", "none"],
                    clear="First observation without opponents, including simultaneous draws. "
                    "Survived requires the agent alive at that moment. Gate before and at this step.",
                    metrics="Fractions unless pct or pp. Sample SD over training seeds. "
                    "Explorations per game include greedy coincidences. Matched static uses combat epsilon.")
    saved = saved_games(settings)
    settings["smoke_seed_map"] = [0, pilot.MAPS.start]
    settings["smoke_excluded"] = smoke(models[0]["path"], cfg)
    print("Smoke passed", settings["smoke_excluded"], flush=True)
    out = new_run_dir("dqn-adaptive", pilot.MAPS.start, "runs/diagnostics")
    print(out, flush=True)
    for path in (__file__, pilot.__file__):
        shutil.copyfile(path, out / Path(path).name)
    write_json(out / "config.json", settings)
    began = time.perf_counter()
    games = []
    with ProcessPoolExecutor(max_workers=pilot.WORKERS) as pool:
        tasks = [pool.submit(play, models[s]["path"], cfg, s, name, level, pilot.MAPS[i:i+10])
                 for i in range(0, len(pilot.MAPS), 10) for s in pilot.TRAINING
                 for name in POLICIES for level in SOURCES]
        for task in as_completed(tasks):
            games.extend(task.result())
            if len(games) % 100 == 0:
                print(f"{len(games)}/3000 in {time.perf_counter()-began:.1f}s", flush=True)
    elapsed = time.perf_counter() - began
    pilot.save(out, "games.csv", sorted(games, key=lambda r: (r["level"], r["policy"], key(r))))
    report(out, games, saved)
    meta = dict(finished=utc_now(), games=len(games), steps=sum(r["steps"] for r in games),
                pilot_seconds=elapsed, total_seconds=time.perf_counter() - start)
    write_json(out / "meta.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
