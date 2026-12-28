"""Run with --smoke-dir PATH after smoke checks. Restart with --resume ROOT."""

import argparse
import gc
import shutil
from datetime import datetime
from pathlib import Path

from experiments.dqn.epsilon_pilot import checkpoints, save
from experiments.dqn.mctgwod.evaluation import final_ladder
from experiments.dqn.mctgwod.smoke import rows
from experiments.dqn.mctgwod.train import ARMS, BLOCK, PLAN, branch, config, dqn, read
from rl.priority import keep_awake
from rl.run_logging import dependency_versions, git_info, new_run_dir, utc_now, write_json


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    write_json(tmp, data)
    tmp.replace(path)


def diagnostics(folder, seed, arm, summary, *,
                mix=(("random",1_200_000), ("noisy25",600_000), ("rule",1_200_000))):
    data = rows(folder/"shaping.csv")
    def total(field):
        return sum(float(r[field]) for r in data)
    n = total("transitions")
    episodes = total("completed_episodes")
    calls, ns = total("bfs_calls"), total("bfs_ns")
    if (n != 3_000_000 or episodes != sum(summary["episodes"].values()) or
            (total("nonzero") > 0) != (arm == "C") or
            [(int(r["timesteps"]), r["level"]) for r in rows(folder/"eval_curve.csv")] !=
            [(i, l) for i in range(500_000, 3_000_001, 500_000) for l in ("random", "rule")]
            or len(rows(folder/"eval_games.csv")) != 600):
        raise RuntimeError(f"Missing training or validation records in {folder}")
    for level, target in mix:
        if sum(int(r["transitions"]) for r in data if r["opponents"] == level) != target:
            raise RuntimeError(f"Training mix mismatch: {level}")
    return dict(training_seed=seed, arm=arm, transitions=int(n), episodes=int(episodes),
                gradient_updates=summary["gradient_updates"], target_updates=summary["target_updates"],
                train_seconds=summary["train_seconds"], wall_seconds=summary["wall_seconds"],
                transitions_per_second=n/summary["train_seconds"], eligible_fraction=total("eligible_before")/n,
                entries=int(total("entries")), entry_rate=total("entries")/n,
                open_fraction=total("opened_episodes")/episodes, base_reward=total("base_sum"),
                shaping=total("shaping_sum"), mean_shaping=total("shaping_sum")/n,
                mean_abs_shaping=total("abs_sum")/n, nonzero=int(total("nonzero")),
                min_shaping=min(float(r["shaping_min"]) for r in data),
                max_shaping=max(float(r["shaping_max"]) for r in data),
                bfs_calls=int(calls), bfs_worker_seconds=ns/1e9, bfs_us_per_call=ns/calls/1e3 if calls else None,
                bfs_us_per_transition=ns/n/1e3,
                model_sha256=dqn.file_sha256(folder/"model.pt"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-dir", type=Path)
    mode.add_argument("--resume", type=Path)
    args = parser.parse_args()
    models, env = checkpoints()
    order = [(s,a) for s in range(3) for a in ARMS]
    for s, a in order:
        dqn.check_config(config(s,a,models[s]["path"]), s)
    if args.resume:
        root = args.resume
        settings = read(root/"experiment.json")
        if (root/"finished.json").exists() or settings["models"] != {str(i):models[i] for i in range(3)}:
            raise ValueError("Finished experiment or changed models")
    else:
        checks = read(args.smoke_dir/"passed.json")
        if set(checks) != set(ARMS) or any(v["checkpoint"] != models[0]["sha256"] for v in checks.values()):
            raise ValueError("Missing smoke checks")
        free = shutil.disk_usage("runs").free
        if free < 16_000_000_000:
            raise RuntimeError("Insufficient disk for stage models and atomic replay rotation")
        root = new_run_dir("mctgwod", 0, "runs/diagnostics")
        source = root/"source"
        source.mkdir()
        for path in [*Path(__file__).parent.glob("*.py"), PLAN, Path("tests/test_mctgwod.py")]:
            shutil.copyfile(path,source/path.name)
        settings = dict(started=utc_now(), versions=dependency_versions(), git=git_info(),
                        free_bytes=free, models={s:models[s] for s in range(3)}, smoke=args.smoke_dir,
                        budget=3_000_000, order=order, stages=list(BLOCK)*6, stage_length=100_000,
                        A="D22 reward", B="D22 with win +10", C="D22 with MCTGWOD",
                        potential="-0.05 * min(20, BFS distance); 20 if no path. Zero until all opponents "
                        "are dead and gate open, zero on termination including penalized timeout. "
                        "DQN gamma * next potential minus current. Pure truncations bootstrap.",
                        movement="Four neighbors. Empty cells only. Bombs block entry but allow departure. "
                        "Flames are walkable hazards. Buffs and characters do not block movement.",
                        instrumentation="Base reward includes B's victory bonus. Progress reward terms are "
                        "base terms; episode returns include shaping. Eligible counts use source state. "
                        "Entries count transitions into eligible nonterminal states. Open fraction among "
                        "completed episodes includes terminal openings. BFS timings are summed worker elapsed ns.",
                        validation="Unshaped D22 reward, CPU greedy, cautious, trap off, development maps "
                        "2000000..2000049. Completion conditional on surviving the last opponent.")
        write_json(root/"experiment.json",settings)
    print("ROOT",root,flush=True)
    status = dict(start=utc_now(), completed=[])
    trained, curves = [], []
    final = {("D22",s): models[s]["path"] for s in range(3)}
    with keep_awake() as awake:
        print(awake,flush=True)
        status["awake"] = awake
        for s,a in order:
            folder = root/f"seed{s}_{a}"
            status.update(active=folder.name, updated=utc_now())
            atomic(root/"status.json",status)
            print("Starting",folder,utc_now(),flush=True)
            summary = branch(folder, s, a, models[s])
            trained.append(diagnostics(folder,s,a,summary))
            curves.extend(dict(training_seed=s, arm=a, **r) for r in rows(folder/"eval_curve.csv"))
            save(root,"training.csv",trained)
            save(root,"validation.csv",curves)
            final[a,s] = folder/"model.pt"
            status["completed"].append(folder.name)
            print("Completed",folder.name,summary,flush=True)
            gc.collect()
        status.update(active="final_ladder", updated=utc_now())
        atomic(root/"status.json",status)
        final_ladder(root,final,env)
        finish = utc_now()
        result = dict(started=settings["started"], finished=finish,
                      elapsed_s=(datetime.fromisoformat(finish)-datetime.fromisoformat(settings["started"])).total_seconds(),
                      transitions=sum(r["transitions"] for r in trained),
                      training_s=sum(r["train_seconds"] for r in trained),
                      branch_wall_s=sum(r["wall_seconds"] for r in trained),
                      validation_games=len(curves)*50, final_games=3000)
        atomic(root/"finished.json",result)
        status.update(active=None, updated=finish)
        atomic(root/"status.json",status)
        print("Finished",result,flush=True)


if __name__ == "__main__":
    main()
