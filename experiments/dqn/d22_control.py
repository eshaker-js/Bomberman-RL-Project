"""Run python -m experiments.dqn.d22_control from the repository root.

Use --resume runs/diagnostics/<run> after interruption. Keep the indexed
D22 model folders under runs/. All reference games come from Experiment 6.
"""

import argparse
import gc
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from experiments.dqn.epsilon_pilot import MAPS, checkpoints, save
from experiments.dqn.mctgwod.chain import atomic, diagnostics
from experiments.dqn.mctgwod.evaluation import LEVELS, compare, play_chunk
from experiments.dqn.mctgwod.smoke import rows
from experiments.dqn.mctgwod.train import branch, config, dqn, read
from rl.config import Stage
from rl.priority import keep_awake
from rl.run_logging import dependency_versions, git_info, new_run_dir, utc_now, write_json

PLAN = read(Path(__file__).with_name("mctgwod") / "d22_control.json")
REFERENCE = Path("docs/figures/data/dqn_diagnostics") / PLAN["reference"]
SEEDS = PLAN["training_seeds"]
ARM = "old"


def control_config(seed, model):
    """Require the complete resolved arm A configuration before changing opponents."""
    base = config(seed, "A", model["path"])
    archive = read(REFERENCE / "configs" / f"seed{seed}_A.json")
    if (json.loads(json.dumps(dqn.config_to_dict(base))) != archive or
            read(REFERENCE / "experiment.json")["models"][str(seed)] != model):
        raise ValueError(f"Arm A configuration or starting checkpoint changed for seed {seed}")
    stages = tuple(Stage(level, PLAN["stage_steps"])
                   for level, count in PLAN["stages"] for _ in range(count))
    if [s.timesteps for s in stages] != [s.timesteps for s in base.stages]:
        raise ValueError("Reset schedule differs from arm A")
    return replace(base, stages=stages, opponents=stages[0].opponents)


def reference_games():
    """Recover typed GameTally values for Experiment 6's comparison functions."""
    for game in rows(REFERENCE / "final/games.csv"):
        if game["arm"] not in ("D22", "A"):
            continue
        for k, v in game.items():
            if k in ("arm", "level", "death_cause", "outcome"):
                continue
            if v in ("True", "False"):
                game[k] = v == "True"
            else:
                game[k] = int(v) if v else None
        yield game


def ladder(root, env):
    out = root / "final"
    out.mkdir(exist_ok=True)
    games = list(reference_games())
    tasks = [(root / f"seed{s}_old/model.pt", env, ARM, s, level, MAPS[i:i+10])
             for s in SEEDS for level in LEVELS for i in range(0, len(MAPS), 10)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for chunk in pool.map(play_chunk, tasks):
            games.extend(chunk)
    compare(out, games, arms=("D22", "A", ARM))
    save(out, "games.csv", games)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    models, env = checkpoints()
    configs = {s: control_config(s, models[s]) for s in SEEDS}
    for s, cfg in configs.items():
        dqn.check_config(cfg, s)
    if shutil.disk_usage("runs").free < 16_000_000_000:
        raise RuntimeError("Insufficient disk for model and snapshot rotation")
    reference = REFERENCE / "final/games.csv"
    inputs = dict(plan=PLAN, models={str(s): models[s] for s in SEEDS},
                  reference=reference.as_posix(), reference_sha256=dqn.file_sha256(reference),
                  map_seeds=list(MAPS), levels=list(LEVELS), epsilon=0, evaluation_device="cpu")
    root = args.resume or new_run_dir("d22-control", 0, "runs/diagnostics")
    print("ROOT", root, flush=True)
    if args.resume:
        if (root / "finished.json").exists() or read(root / "experiment.json")["inputs"] != inputs:
            raise ValueError("Already finished or inputs changed")
    else:
        write_json(root / "experiment.json", dict(started=utc_now(), inputs=inputs,
                                                  git=git_info(), versions=dependency_versions()))
    training, curves, games = [], [], []
    with keep_awake() as awake:
        print(awake, flush=True)
        for s in SEEDS:
            folder = root / f"seed{s}_old"
            print("Starting", folder, utc_now(), flush=True)
            summary = branch(folder, s, ARM, models[s], cfg=configs[s])
            training.append(diagnostics(folder, s, ARM, summary,
                                         mix=(("noisy10", 1_000_000), ("rule", 2_000_000))))
            curves.extend(dict(training_seed=s, arm=ARM, **r) for r in rows(folder / "eval_curve.csv"))
            games.extend(dict(training_seed=s, arm=ARM, **r) for r in rows(folder / "eval_games.csv"))
            save(root, "training.csv", training)
            save(root, "validation.csv", curves)
            save(root, "validation_games.csv", games)
            print("Completed", folder, summary, flush=True)
            gc.collect()
        ladder(root, env)
        atomic(root / "finished.json", dict(finished=utc_now(), validation_games=len(games),
                                            new_final_games=len(LEVELS)*len(MAPS)*len(SEEDS),
                                            transitions=sum(r["transitions"] for r in training)))
        print("Finished", root, flush=True)


if __name__ == "__main__":
    main()
