"""Experiment 5. From the repo root run python -m experiments.dqn.masked_baselines."""

import csv
import hashlib
import itertools
import json
import shutil
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from agents.match import bot_seed
from experiments.dqn import adaptive_epsilon as adaptive
from experiments.dqn import epsilon_pilot as pilot
from experiments.dqn import loop_pilot as loop
from experiments.dqn.loop_pilot import require
from game.environment import NPC_IDS
from rl.evaluate_agent import evaluate_seeds
from rl.run_logging import dependency_versions, git_info, new_run_dir, utc_now, write_json

LOOPS = Path("docs/figures/data/dqn_diagnostics/04_loop")
CONTROLS = {"A": "Fully random masked", "B": "Random post-combat completion"}
UNITS = {"A": "RNG repetition", "B": "training seed"}
REFERENCES = {"adaptive_B": "B", "static_01": 0.01}


class CombatOnly:
    """No model is supplied to A. B may call its model only during combat."""

    def __init__(self, model):
        self.model = model

    def reset(self):
        self.calls = 0
        if self.model is not None:
            self.model.reset()

    def act(self, obs, state):
        require(self.model is not None and adaptive.in_combat(obs), "Forbidden Q call")
        self.calls += 1
        return self.model.act(obs, state)


def play(path, cfg, seed, name, level, maps, test=False):
    require((path is None) == (name == "A"), "Incorrect checkpoint assignment")
    model = pilot.load(path, cfg) if path is not None else None
    guard = CombatOnly(model)
    env = adaptive.PhaseRecorder(level, cfg)
    policy = adaptive.AdaptivePolicy(guard, env, seed, "B")
    policy.before = 1.0 if name == "A" else 0.01
    policy.after = 1.0
    rows = []
    try:
        for m in maps:
            games = []
            if test:
                checked = SmokeCheck(policy, model, env, seed)
            evaluate_seeds(env, checked if test else policy, [m], games)
            game, = games
            steps = game["steps"]
            split = env.cleared or steps
            require(game.pop("seed") == m and (game["outcome"] != "timeout" or steps == 800),
                    "Wrong seed or premature timeout")
            require(policy.explorations + guard.calls == steps and
                    policy.explorations-policy.combat_explorations == steps-split, "Wrong phase")
            if test:
                game["trace"] = checked.trace
            rows.append(dict(level=level, baseline=name, unit=UNITS[name], stream_id=seed,
                             training_seed=seed if name == "B" else None, map_seed=m, **game,
                             q_calls=guard.calls, explorations=policy.explorations,
                             combat_explorations=policy.combat_explorations, post_explorations=steps-split,
                             all_dead=env.cleared is not None, survived_clear=env.survived,
                             last_death_step=env.cleared, gate_open_before=env.open_before,
                             gate_open_at_clear=env.open_at, gate_open=env.last_open,
                             post_steps=steps-split))
    finally:
        env.close()
    return rows


class SmokeCheck:
    def __init__(self, policy, model, env, seed):
        self.policy, self.env = policy, env
        self.reference = adaptive.AdaptivePolicy(model, env, seed, "B") if model is not None else None

    def reset(self):
        self.policy.reset()
        self.trace = []
        if self.reference:
            self.reference.reset()
            require(np.array_equal(self.reference.draws, self.policy.draws), "RNG mismatch")

    def act(self, obs, state):
        action = self.policy.act(obs, state)
        mask = self.env.action_masks()
        require(mask[action], "Masked action")
        if self.reference and adaptive.in_combat(obs):
            require(self.reference.act(obs, state) == action and
                    self.reference.explorations == self.policy.explorations, "Combat mismatch")
        else:
            keys = self.policy.draws[len(self.trace), 1:]
            require(action == max(np.flatnonzero(mask), key=keys.__getitem__), "Random action mismatch")
        self.trace.append(action)
        return action


def smoke(path, cfg):
    from rl.dqn import masked_random
    require(cfg.danger_obs and cfg.action_mask == "cautious" and not cfg.trap_bomb
            and cfg.max_steps == 800, "Wrong environment")
    # Independent continuous action keys have equiprobable rank orders.
    ranks = np.array(list(itertools.permutations(range(6)))) / 6
    for bits in range(1, 64):
        mask = np.array([bool(bits & (1 << i)) for i in range(6)])
        counts = np.bincount(masked_random(np.broadcast_to(mask, ranks.shape), ranks), minlength=6)
        require(np.array_equal(counts, mask * (len(ranks) // mask.sum())), "Nonuniform sampler")
    checks = []
    for name in CONTROLS:
        for level in adaptive.SOURCES:
            args = (None if name == "A" else path, cfg, 0, name, level, pilot.MAPS[:1])
            rows = play(*args, test=True)
            require(rows == play(*args, test=True), "Trace mismatch")
            row, = rows
            if name == "B":
                require(row["post_steps"] > 0 and row["q_calls"] > 0, "Both phases required")
            checks.append({k: row[k] for k in ("level", "baseline", "map_seed", "steps",
                                               "last_death_step", "q_calls", "post_steps")})
    return dict(nonempty_masks=63, ranks_per_mask=720, traces_reproduced=checks)


def previous(settings):
    saved = loop.prior_games(settings)
    previous_cfg = json.loads((LOOPS / "config.json").read_text("utf-8"))
    for k in ("models", "env", "map_to_bot_seeds", "root_seed", "device", "torch_threads"):
        require(previous_cfg[k] == json.loads(json.dumps(settings[k])), f"Loop run differs in {k}")
    arms = {}
    for level in adaptive.SOURCES:
        for k, label in [(0, "Greedy DQN"), (0.01, "Static 0.01"), (0.05, "Static 0.05"),
                         (0.10, "Static 0.10"), ("A", "Adaptive A"), ("B", "Adaptive B"),
                         ("C", "Adaptive C")]:
            arms[label, level] = saved[level, k]
        for name in loop.POLICIES:
            path = LOOPS / f"games_{level}_{name}.csv"
            with path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            require(len(rows) == 500 and {adaptive.key(r) for r in rows} == adaptive.KEYS, "Loop pairs")
            settings["input_sha256"][path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            arms[f"Loop {name}", level] = {adaptive.key(r): r for r in rows}
    return saved, arms


def avg(seq):
    values = list(seq)
    return statistics.mean(values) if values else None


def metrics(group):
    # Use the original tally definitions, omitting comparisons against unrelated RNG repetitions.
    counts = pilot.summarize([dict(r, baseline=r["outcome"]) for r in group])
    common = {k: counts[k] for k in ("games", *pilot.OUTCOMES, "win_rate", "loss_rate",
              "draw_rate", "timeout_rate", "death_rate", "kills_per_game", "self_kill_rate",
              "win_steps", "episode_steps", "explorations", "timeout_all_dead", "timeout_gate_open")}
    survived = [r for r in group if r["survived_clear"]]
    dead = [r for r in group if r["all_dead"]]
    return dict(**common, all_dead_games=len(dead), all_dead_rate=len(dead)/len(group),
                survived_clear_games=len(survived), survived_clear_rate=len(survived)/len(group),
                win_given_clear=avg(r["outcome"] == "win" for r in dead),
                win_given_survived=avg(r["outcome"] == "win" for r in survived),
                timeout_given_survived=avg(r["outcome"] == "timeout" for r in survived),
                post_steps_to_win=avg(r["post_steps"] for r in group if r["outcome"] == "win"),
                gate_open_before=sum(r["gate_open_before"] for r in dead),
                gate_open_at_clear=sum(r["gate_open_at_clear"] for r in dead),
                avg_q_calls=avg(r["q_calls"] for r in group),
                combat_explorations=avg(r["combat_explorations"] for r in group),
                post_explorations=avg(r["post_explorations"] for r in group))


def paired(group, ref):
    shared = [r for r in group if r["outcome"] == r[ref] == "win"]
    gained = sum(r["outcome"] == "win" and r[ref] != "win" for r in group)
    lost = sum(r["outcome"] != "win" and r[ref] == "win" for r in group)
    return dict(gained=gained, lost=lost, net=gained-lost, delta_pp=100*(gained-lost)/len(group),
                shared_wins=len(shared), B_steps=avg(r["steps"] for r in shared),
                reference_steps=avg(r[ref+"_steps"] for r in shared),
                B_post_steps=avg(r["post_steps"] for r in shared),
                reference_post_steps=avg(r[ref+"_steps"]-r["last_death_step"] for r in shared))


def report(out, rows, saved, arms):
    pooled, units, stats, paired_units, pairs = [], [], [], [], []
    controls = {}
    for name, label in CONTROLS.items():
        for level in adaptive.SOURCES:
            group = [r for r in rows if (r["baseline"], r["level"]) == (name, level)]
            keyed = {(r["stream_id"], r["map_seed"]): r for r in group}
            require(len(group) == 500 and keyed.keys() == adaptive.KEYS, "Incomplete control")
            controls[label, level] = keyed
            ids = dict(baseline=name, level=level, unit=UNITS[name])
            batches = [[r for r in group if r["stream_id"] == s] for s in pilot.TRAINING]
            if name == "B":
                for key, r in keyed.items():
                    prior = saved[level, "B"][key]
                    for field in ("last_death_step", "gate_open_at_clear", "survived_clear",
                                  "all_dead", "combat_explorations"):
                        require(str(r[field] if r[field] is not None else "") == prior[field],
                                f"Combat discrepancy {field} {key}")
                    for ref, arm in REFERENCES.items():
                        prev = saved[level, arm][key]
                        r[ref], r[ref+"_steps"] = prev["outcome"], int(prev["steps"])
                        if not r["post_steps"]:
                            require(r["outcome"] == prev["outcome"] and r["steps"] == int(prev["steps"]),
                                    "Changed terminal combat result")
                for ref in REFERENCES:
                    local = [dict(**ids, reference=ref, training_seed=s, **paired(g, ref))
                             for s, g in enumerate(batches)]
                    paired_units.extend(local)
                    changes = [r["net"] for r in local]
                    pairs.append(dict(**ids, reference=ref, **paired(group, ref),
                                      improved=sum(n>0 for n in changes), tied=changes.count(0),
                                      regressed=sum(n<0 for n in changes)))
            pilot.save(out, f"games_{level}_{name}.csv", group)
            results = metrics(group)
            pooled.append(dict(**ids, **results))
            local = [dict(**ids, stream_id=s, **metrics(batch)) for s, batch in enumerate(batches)]
            units.extend(local)
            for field in results:
                v = [r[field] for r in local if r[field] is not None]
                stats.append(dict(**ids, metric=field, n=len(v), mean=avg(v),
                                  sd=statistics.stdev(v) if len(v)>1 else None))
    combined = []
    all_arms = controls | arms
    for label, level in all_arms:
        if level == "random":
            random, rule = [sum(r["outcome"] == "win" for r in all_arms[label, lev].values())
                            for lev in ("random", "rule")]
            combined.append(dict(policy=label, random_win_pct=random/5, rule_win_pct=rule/5,
                                 equal_weight_win_pct=(random+rule)/10))
    for filename, data in (("combined", combined), ("summary", pooled), ("per_unit", units),
                           ("unit_stats", stats), ("paired", pairs), ("paired_per_seed", paired_units)):
        pilot.save(out, filename+".csv", data)


def main():
    start = time.perf_counter()
    models, cfg = pilot.checkpoints()
    settings = dict(started=utc_now(), git=git_info(), versions=dependency_versions(),
                    command="python -m experiments.dqn.masked_baselines", models=models,
                    env=asdict(cfg), workers=pilot.WORKERS, torch_threads=1, device="cpu",
                    root_seed=pilot.ROOT_SEED, rng="PCG64([root_seed, stream_id, map_seed]), "
                    "one coin and six independent action keys per step, highest allowed key wins",
                    map_to_bot_seeds={m: [bot_seed(m, i) for i in NPC_IDS] for m in pilot.MAPS},
                    opponents=["3 x random", "3 x rule"], controls=CONTROLS, units=UNITS,
                    combat_post_eps={"A": [1, 1], "B": [0.01, 1]}, models_used_by="B only",
                    static_sources=adaptive.SOURCES, adaptive_source=loop.ADAPTIVE,
                    loop_source=LOOPS, input_sha256={},
                    metrics="Pooled fractions. Sample SD over 10 units, undefined ratios blank. "
                    "All dead includes draws. Survived requires the agent alive at elimination. "
                    "Post steps exclude the elimination step. Paired comparisons are B minus reference.")
    saved, arms = previous(settings)
    settings["smoke_excluded"] = smoke(models[0]["path"], cfg)
    print("Smoke passed", settings["smoke_excluded"], flush=True)
    out = new_run_dir("dqn-masked-controls", pilot.MAPS.start, "runs/diagnostics")
    print(out, flush=True)
    for path in (__file__, pilot.__file__, adaptive.__file__, loop.__file__):
        shutil.copyfile(path, out / Path(path).name)
    write_json(out / "config.json", settings)
    began = time.perf_counter()
    games = []
    with ProcessPoolExecutor(max_workers=pilot.WORKERS) as pool:
        tasks = [pool.submit(play, None if name == "A" else models[s]["path"], cfg, s, name, level,
                             pilot.MAPS[i:i+10])
                 for i in range(0, len(pilot.MAPS), 10) for s in pilot.TRAINING
                 for name in CONTROLS for level in adaptive.SOURCES]
        for task in as_completed(tasks):
            games.extend(task.result())
            if len(games) % 100 == 0:
                print(f"{len(games)}/2000 in {time.perf_counter()-began:.1f}s", flush=True)
    elapsed = time.perf_counter()-began
    games.sort(key=lambda r: (r["baseline"], r["level"], r["stream_id"], r["map_seed"]))
    pilot.save(out, "games.csv", games)
    report(out, games, saved, arms)
    meta = dict(finished=utc_now(), games=len(games), steps=sum(r["steps"] for r in games),
                pilot_seconds=elapsed, total_seconds=time.perf_counter()-start)
    write_json(out / "meta.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
