"""Greedy CPU validation and final development ladder on the original D22 environment."""

import statistics
import time
from concurrent.futures import ProcessPoolExecutor

from agents.noisy_bot import LADDER
from experiments.dqn.adaptive_epsilon import PhaseRecorder
from experiments.dqn.epsilon_pilot import MAPS, load, save
from rl.evaluate_agent import evaluate_seeds
from rl.run_logging import write_json

LEVELS = tuple(LADDER)
ARMS = ("D22", "A", "B", "C")


def average(values):
    values = list(values)
    return statistics.mean(values) if values else None


def evaluate(policy, env_cfg, level, maps=MAPS):
    env = PhaseRecorder(level, env_cfg)
    games = []
    try:
        for m in maps:
            evaluate_seeds(env, policy, [m], games)
            r = games[-1]
            r.update(level=level, all_dead=env.cleared is not None,
                     survived_clear=env.survived, last_death_step=env.cleared,
                     gate_open=env.last_open, gate_open_at_clear=env.open_at,
                     post_steps=r["steps"]-env.cleared if env.cleared is not None else 0)
    finally:
        env.close()
    return games


def summarize(games):
    n = len(games)
    survived = [g for g in games if g["survived_clear"]]
    wins = [g for g in games if g["outcome"] == "win"]
    timeouts = [g for g in games if g["outcome"] == "timeout"]
    counts = {o: sum(g["outcome"] == o for g in games) for o in ("win", "loss", "draw", "timeout")}
    return dict(games=n, **counts, **{k+"_rate": v/n for k, v in counts.items()},
                self_kill_rate=sum(g["self_kill"] for g in games)/n,
                kills_per_game=average(g["kills"] for g in games),
                episode_steps=average(g["steps"] for g in games),
                win_steps=average(g["steps"] for g in wins),
                all_dead=sum(g["all_dead"] for g in games), survived_clear=len(survived),
                survived_clear_rate=len(survived)/n,
                completion_rate=average(g["outcome"] == "win" for g in survived),
                post_steps_to_win=average(g["post_steps"] for g in wins),
                timeout_all_dead=sum(g["all_dead"] for g in timeouts),
                timeout_gate_open=sum(g["gate_open"] for g in timeouts),
                timeout_dead_open=sum(g["gate_open"] and g["all_dead"] for g in timeouts))


def play_chunk(args):
    path, cfg, arm, seed, level, maps = args
    policy = load(path, cfg)
    return [dict(arm=arm, training_seed=seed, **r) for r in evaluate(policy, cfg, level, maps)]


def compare(out, games, *, arms=ARMS):
    expected = {(a, s, l, m) for a in arms for s in range(3) for l in LEVELS for m in MAPS}
    index = {(r["arm"], r["training_seed"], r["level"], r["seed"]): r for r in games}
    if len(games) != len(expected) or index.keys() != expected:
        raise ValueError("Final ladder has missing or duplicate pairs")
    rows, pairs, aggregate = [], [], []
    for arm in arms:
        for level in (*LEVELS, "overall"):
            group = []
            for s in range(3):
                selected = [index[arm, s, l, m] for l in LEVELS if level in (l, "overall") for m in MAPS]
                r = dict(arm=arm, level=level, training_seed=s, **summarize(selected))
                rows.append(r)
                group.append(r)
                for ref in ("D22", "A"):
                    if arm == ref or arm == "D22":
                        continue
                    matched = [(index[ref, s, g["level"], g["seed"]], g) for g in selected]
                    gains = sum(a["outcome"] != "win" and b["outcome"] == "win" for a, b in matched)
                    losses = sum(a["outcome"] == "win" and b["outcome"] != "win" for a, b in matched)
                    pairs.append(dict(arm=arm, level=level, reference=ref, training_seed=s,
                                      games=len(selected), gained=gains, lost=losses, net=gains-losses,
                                      delta_pp=100*(gains-losses)/len(selected),
                                      timeout_to_win=sum(a["outcome"] == "timeout" and b["outcome"] == "win"
                                                         for a, b in matched)))
            for key in summarize(selected):
                vals = [r[key] for r in group if r[key] is not None]
                aggregate.append(dict(arm=arm, level=level, metric=key, seeds=len(vals),
                                      mean=average(vals), sd=statistics.stdev(vals) if len(vals)>1 else None))
    save(out, "per_seed.csv", rows)
    save(out, "seed_stats.csv", aggregate)
    save(out, "paired_per_seed.csv", pairs)
    pooled = []
    for arm, ref, level in dict.fromkeys((p["arm"], p["reference"], p["level"]) for p in pairs):
        group = [r for r in pairs if (r["arm"], r["reference"], r["level"]) == (arm, ref, level)]
        totals = {k: sum(r[k] for r in group) for k in ("games", "gained", "lost", "net", "timeout_to_win")}
        pooled.append(dict(arm=arm, reference=ref, level=level, **totals,
                           delta_pp=100*totals["net"]/totals["games"],
                           sd_pp=statistics.stdev(r["delta_pp"] for r in group),
                           improved=sum(r["net"] > 0 for r in group),
                           regressed=sum(r["net"] < 0 for r in group)))
    save(out, "paired.csv", pooled)
    table = [dict(arm=a, statistic=stat, **{
        r["level"]: round(100*r[stat], 4) for r in aggregate if r["arm"] == a and r["metric"] == "win_rate"})
             for a in arms for stat in ("mean", "sd")]
    save(out, "ladder_pct.csv", table)


def final_ladder(root, models, cfg):
    out = root / "final"
    out.mkdir(exist_ok=True)
    start = time.perf_counter()
    tasks = [(models[arm, s], cfg, arm, s, level, MAPS[i:i+10])
             for arm in ARMS for s in range(3) for level in LEVELS for i in range(0, len(MAPS), 10)]
    games = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for chunk in pool.map(play_chunk, tasks):
            games.extend(chunk)
            if len(games) % 250 == 0:
                print(f"Final ladder {len(games)}/3000 in {time.perf_counter()-start:.1f}s", flush=True)
    save(out, "games.csv", games)
    compare(out, games)
    write_json(out/"meta.json", dict(seconds=time.perf_counter()-start, games=len(games),
                                     levels=LEVELS, map_seeds=list(MAPS), epsilon=0, device="cpu",
                                     final_checkpoints={f"{a}_{s}": str(path) for (a,s),path in models.items()}))
