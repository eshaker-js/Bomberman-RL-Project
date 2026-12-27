"""Development-only pilot. Run from the repo root with python -m experiments.dqn.epsilon_pilot."""

import argparse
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
from game.environment import NPC_IDS
from rl.bomberman_env import ACTIONS, BombermanGymEnv
from rl.diagnose_dqn import OUTCOMES, Spec, run_config
from rl.eval_protocol import evaluate_levels, write_csv
from rl.evaluate_agent import check_observation, evaluate_seeds
from rl.run_logging import dependency_versions, git_info, new_run_dir, utc_now, write_json
from rl.seeds import EVAL_SEEDS, train_eval_seeds

TRAINING = range(10)
MAPS = train_eval_seeds(50)
EPSILONS = (0.0, 0.005, 0.010, 0.050, 0.100)
ROOT_SEED = 220050
WORKERS = 8


def checkpoints():
    with open("docs/figures/data/dqn/runs.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "d22"]
    if sorted(int(r["seed"]) for r in rows) != list(TRAINING) or any(s in EVAL_SEEDS for s in MAPS):
        raise ValueError("Invalid model or map seed set")
    models = {}
    plan = json.loads(Path("experiments/dqn/d22_rule_heavy_notrap.json").read_text("utf-8"))
    for row in rows:
        path = Path("runs") / row["run"] / "model.pt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        env = run_config(Spec(row["run"], str(path), False)).env
        if digest != row["model_sha256"] or asdict(env) != plan["env"]:
            raise ValueError(f"Unexpected weights or environment in {path}")
        models[int(row["seed"])] = dict(path=path.as_posix(), sha256=digest)
    return models, env


class EpsilonPolicy:
    """One private stream per model/map. Align draws by step across all epsilons."""

    def __init__(self, greedy, env, training_seed, epsilon):
        self.greedy, self.env = greedy, env
        self.training_seed, self.epsilon = training_seed, epsilon

    def reset(self):
        self.greedy.reset()
        self.explorations = 0
        if self.epsilon:
            rng = np.random.Generator(np.random.PCG64(
                [ROOT_SEED, self.training_seed, self.env.episode_seed]))
            self.draws = rng.random((self.env.config.max_steps, 1 + len(ACTIONS)))

    def act(self, obs, state):
        if self.epsilon:
            draw = self.draws[state["steps"]]
            if draw[0] < self.epsilon:
                from rl.dqn import masked_random
                mask = self.env.action_masks()
                action = int(masked_random(mask[None, :], draw[None, 1:])[0])
                if not mask[action]:
                    raise RuntimeError("Exploration selected a masked action")
                self.explorations += 1
                return action
        return self.greedy.act(obs, state)


def load(path, cfg):
    import torch
    from rl.dqn import load_dqn_policy
    torch.set_num_threads(1)
    policy = load_dqn_policy(path, cfg.action_mask, cfg.trap_bomb)
    check_observation(policy.model, cfg.danger_obs, path)
    return policy


def play(path, cfg, training_seed, epsilon, maps, opponents="random"):
    greedy = load(path, cfg)
    env = BombermanGymEnv(opponents, cfg)
    policy = EpsilonPolicy(greedy, env, training_seed, epsilon)
    rows = []
    try:
        for seed in maps:
            games = []
            evaluate_seeds(env, policy, [seed], games)
            game, = games
            state = env.state
            if game["outcome"] == "timeout" and game["steps"] != cfg.max_steps:
                raise RuntimeError("Early timeout")
            rows.append(dict(training_seed=training_seed, epsilon=epsilon,
                             map_seed=game.pop("seed"), **game,
                             explorations=policy.explorations,
                             all_dead=all(state["characters"][i]["dead"] for i in NPC_IDS),
                             gate_open=state["gate"]["state"] == "open"))
    finally:
        env.close()
    return rows


def smoke(path, cfg, opponents="random"):
    maps = MAPS[:2]
    _, reference = evaluate_levels(load(path, cfg), maps, levels=(opponents,),
                                   max_steps=cfg.max_steps, danger_obs=cfg.danger_obs)
    start = time.perf_counter()
    greedy = play(path, cfg, 0, 0.0, maps, opponents)
    stochastic = play(path, cfg, 0, 0.05, maps, opponents)
    elapsed = time.perf_counter() - start
    for ref, row in zip(reference, greedy, strict=True):
        if (ref.pop("seed") != row["map_seed"] or ref.pop("level") != opponents
                or ref != {k: row[k] for k in ref} or row["explorations"]):
            raise RuntimeError("Greedy smoke test differs from the protocol")
    if not sum(r["explorations"] for r in stochastic) or stochastic != play(
            path, cfg, 0, 0.05, maps, opponents):
        raise RuntimeError("Exploration smoke test failed")
    steps = sum(r["steps"] for r in greedy + stochastic)
    return dict(training_seed=0, maps=list(maps), greedy_matches_protocol=True,
                reproducible_epsilon=0.05, timed_games=4, timed_steps=steps, timed_s=elapsed,
                estimated_s_at_400_steps=elapsed / steps * 2500 * 400 / WORKERS)


def summarize(rows):
    def ratio(n, d):
        return n / d if d else None

    n = len(rows)
    counts = {o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES}
    wins = [r for r in rows if r["outcome"] == "win"]
    timeouts = [r for r in rows if r["outcome"] == "timeout"]
    prior_timeouts = sum(r["baseline"] == "timeout" for r in rows)
    prior_wins = sum(r["baseline"] == "win" for r in rows)
    rescued = sum(r["baseline"] == "timeout" for r in wins)
    gained = sum(r["baseline"] != "win" for r in wins)
    lost = prior_wins - sum(r["baseline"] == "win" for r in wins)
    return dict(games=n, **counts, **{o + "_rate": c / n for o, c in counts.items()},
                death_rate=(counts["loss"] + counts["draw"]) / n,
                kills_per_game=sum(r["kills"] for r in rows) / n,
                self_kill_rate=sum(r["self_kill"] for r in rows) / n,
                win_steps=ratio(sum(r["steps"] for r in wins), len(wins)),
                episode_steps=sum(r["steps"] for r in rows) / n,
                explorations=sum(r["explorations"] for r in rows) / n,
                timeout_all_dead=sum(r["all_dead"] for r in timeouts),
                timeout_gate_open=sum(r["gate_open"] for r in timeouts),
                baseline_timeouts=prior_timeouts, timeout_to_win=rescued,
                timeout_to_win_rate=ratio(rescued, prior_timeouts),
                baseline_wins=prior_wins, win_to_nonwin=lost,
                nonwin_to_win=gained, nonwin_to_win_rate=ratio(gained, n - prior_wins),
                win_to_nonwin_rate=ratio(lost, prior_wins),
                net_wins=len(wins) - prior_wins, win_rate_change=(len(wins) - prior_wins) / n)


def save(out, name, rows):
    write_csv(out / name, tuple(rows[0]), rows)


def report(out, games):
    expected = {(s, m) for s in TRAINING for m in MAPS}
    baseline = {(r["training_seed"], r["map_seed"]): r["outcome"]
                for r in games if r["epsilon"] == 0}
    if len(games) != len(expected) * len(EPSILONS):
        raise ValueError("Incomplete pilot")
    pooled, per_seed, stats = [], [], []
    for eps in EPSILONS:
        group = [r for r in games if r["epsilon"] == eps]
        if len(group) != len(expected) or {(r["training_seed"], r["map_seed"]) for r in group} != expected:
            raise ValueError(f"Duplicate or missing pairs at {eps}")
        for r in group:
            r["baseline"] = baseline[r["training_seed"], r["map_seed"]]
        group.sort(key=lambda r: (r["training_seed"], r["map_seed"]))
        save(out, f"games_{eps:.3f}.csv", group)
        pooled.append(dict(epsilon=eps, **summarize(group)))
        by_seed = [dict(epsilon=eps, training_seed=s,
                        **summarize([r for r in group if r["training_seed"] == s]))
                   for s in TRAINING]
        per_seed.extend(by_seed)
        for key in summarize(group):
            values = [r[key] for r in by_seed if r[key] is not None]
            stats.append(dict(epsilon=eps, metric=key, seeds=len(values),
                              mean=statistics.mean(values) if values else None,
                              sd=statistics.stdev(values) if len(values) > 1 else None))
    save(out, "summary.csv", pooled)
    save(out, "per_seed.csv", per_seed)
    save(out, "seed_stats.csv", stats)
    return pooled, per_seed


def random_wins(folder, settings):
    """Validate the saved random run and load its win counts without replaying it."""
    prior = json.loads((folder / "config.json").read_text("utf-8"))
    for key in ("models", "env", "map_to_bot_seeds", "rng", "root_seed", "epsilons"):
        if prior[key] != json.loads(json.dumps(settings[key])):
            raise ValueError(f"Random run differs in {key}")
    if prior["opponents"] != "3 x random":
        raise ValueError("Expected the random-bot pilot")
    with (folder / "summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if (tuple(float(r["epsilon"]) for r in rows) != EPSILONS
            or any(int(r["games"]) != len(TRAINING) * len(MAPS) for r in rows)):
        raise ValueError("Incomplete random run")
    return {float(r["epsilon"]): int(r["win"]) for r in rows}


def compare(out, random, pooled, per_seed):
    rows = []
    for r in pooled:
        eps, n = r["epsilon"], r["games"]
        changes = [s["net_wins"] for s in per_seed if s["epsilon"] == eps]
        rows.append(dict(epsilon=eps, random_win_pct=100 * random[eps] / n,
                         rule_win_pct=100 * r["win"] / n,
                         random_delta_pp=100 * (random[eps] - random[0]) / n,
                         rule_delta_pp=100 * r["net_wins"] / n,
                         equal_weight_win_pct=50 * (random[eps] + r["win"]) / n,
                         rule_improved=sum(d > 0 for d in changes),
                         rule_unchanged=changes.count(0),
                         rule_regressed=sum(d < 0 for d in changes)))
    save(out, "combined.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponents", choices=("random", "rule"), default="random")
    parser.add_argument("--random-results", type=Path, help="Experiment 1 directory for comparison")
    args = parser.parse_args()
    if args.random_results and args.opponents != "rule":
        parser.error("--random-results requires --opponents rule")
    start = time.perf_counter()
    started = utc_now()
    models, cfg = checkpoints()
    command = f"python -m experiments.dqn.epsilon_pilot --opponents {args.opponents}"
    if args.random_results:
        command += f' --random-results "{args.random_results.as_posix()}"'
    settings = dict(
        started=started, git=git_info(), versions=dependency_versions(), models=models,
        command=command, workers=WORKERS, torch_threads=1,
        device="cpu", env=asdict(cfg), opponents=f"3 x {args.opponents}", epsilons=EPSILONS,
        map_to_bot_seeds={m: [bot_seed(m, i) for i in NPC_IDS] for m in MAPS},
        rng="PCG64([root_seed, training_seed, map_seed]), one coin then six action keys per step",
        root_seed=ROOT_SEED, explorations="Random branch, including greedy coincidences",
        rates="Fractions. Pooled summary and unweighted seed means with sample SD. Undefined ratios blank.",
        random_results=args.random_results)
    prior = random_wins(args.random_results, settings) if args.random_results else None
    check = smoke(models[0]["path"], cfg, args.opponents)
    print("Smoke passed:", check, flush=True)
    out = new_run_dir(f"dqn-epsilon-{args.opponents}", MAPS.start, "runs/diagnostics")
    print(out, flush=True)
    shutil.copyfile(__file__, out / Path(__file__).name)
    write_json(out / "config.json", dict(settings, smoke_excluded=check))
    began = time.perf_counter()
    games = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        tasks = [pool.submit(play, models[s]["path"], cfg, s, e, MAPS[i:i+10], args.opponents)
                 for i in range(0, len(MAPS), 10) for e in EPSILONS for s in TRAINING]
        for future in as_completed(tasks):
            games.extend(future.result())
            if len(games) % 100 == 0:
                print(f"{len(games)}/2500 in {time.perf_counter()-began:.1f}s", flush=True)
    elapsed = time.perf_counter() - began
    pooled, per_seed = report(out, games)
    if prior is not None:
        compare(out, prior, pooled, per_seed)
    meta = dict(finished=utc_now(), games=len(games), steps=sum(r["steps"] for r in games),
                pilot_seconds=elapsed, total_seconds=time.perf_counter() - start)
    write_json(out / "meta.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
