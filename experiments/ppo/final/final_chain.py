"""Helper for the final run's chained plans (Task 25, 9.12.2026).

Each phase of the final recipe starts from the models of the phase before it
(``start_from``), but that phase's plan folder only exists once it has run. The
plan templates in this folder hold ``"__PREV__"`` in its place; ``fill`` writes
the real folder in. docs/REPRODUCE.md shows the whole chain.

Copy this folder outside the repository first (the final run used
C:\\Users\\<you>\\plans\\final on Windows and ~/final on Linux): ``fill`` writes
into filled/ next to the template, and a file written inside the repository
would mark every run's commit as dirty. as_run/ holds the filled files that
actually ran; ``fill`` never writes there.

Run it from the repository root with the project's Python:

    python <copy>/final_chain.py fill <plan template> <previous plan name>
        Finds the newest folder runs/*_ppo-plan_* whose plan.json has the name
        <previous plan name>, and writes a copy of <plan template> with
        __PREV__ replaced by that folder into filled/ next to the template.
        Prints the filled file's path. If no such folder exists, it writes
        nothing (and removes an old filled copy), so the next run_ppo_seeds
        call fails at once instead of starting from the wrong models.

    python <copy>/final_chain.py eval <plan name> [extra rl.eval_protocol options]
        Runs rl.eval_protocol on every finished run (status "done") of the
        newest plan folder with that name, passing the extra options on,
        for example --action-mask off.

    python <copy>/final_chain.py speed <plan name>
        Prints the training speed (steps per second, SB3's time/fps at the
        end of each curriculum stage) of every run of the newest plan folder
        with that name. Used for the AWS timing test.

Only the standard library; the eval calls the same Python that runs this file.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path


def newest_plan_dir(name: str, runs: Path = Path("runs")):
    found = []
    for d in runs.glob("*_ppo-plan_*"):
        f = d / "plan.json"
        if not f.is_file():
            continue
        try:
            plan = json.loads(f.read_text(encoding="utf-8"))["plan"]
        except (ValueError, KeyError):
            continue
        if plan.get("name") == name:
            found.append(d)
    return max(found, key=lambda d: d.name) if found else None


def fill(template: str, prev_name: str) -> int:
    template = Path(template)
    out = template.parent / "filled" / template.name
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        out.unlink()
    prev = newest_plan_dir(prev_name)
    if prev is None:
        print(f"final_chain: no plan folder named {prev_name!r} in runs/; {out} not written")
        return 1
    text = template.read_text(encoding="utf-8")
    if text.count('"__PREV__"') != 1:
        print(f'final_chain: {template} must contain "__PREV__" exactly once')
        return 1
    out.write_text(text.replace('"__PREV__"', json.dumps(prev.as_posix())),
                   encoding="utf-8", newline="\n")
    print(f"final_chain: {out.name} starts from {prev.as_posix()}")
    print(out)
    return 0


def evaluate(name: str, extra: list) -> int:
    plan_dir = newest_plan_dir(name)
    if plan_dir is None:
        print(f"final_chain: no plan folder named {name!r} in runs/; nothing evaluated")
        return 1
    with open(plan_dir / "status.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "done" and r["run_dir"]]
    code = 0
    for r in rows:
        run = plan_dir / r["run_dir"]
        print(f"final_chain: eval {r['variant']} seed {r['seed']} ({run.as_posix()}) {' '.join(extra)}",
              flush=True)
        code |= subprocess.call([sys.executable, "-m", "rl.eval_protocol", "--run", str(run), *extra])
    return code


def speed(name: str) -> int:
    plan_dir = newest_plan_dir(name)
    if plan_dir is None:
        print(f"final_chain: no plan folder named {name!r} in runs/")
        return 1
    for progress in sorted(plan_dir.glob("*/seed*/*_ppo_seed*/progress.csv")):
        last = {}
        with open(progress, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("time/fps"):
                    last[row.get("curriculum/stage", "")] = (row["time/fps"], row["time/total_timesteps"])
        for stage, (fps, steps) in last.items():
            print(f"{progress.parent.name} stage {stage}: {fps} steps/s (at {steps} steps)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "speed":
        sys.exit(speed(sys.argv[2]))
    if len(sys.argv) >= 4 and sys.argv[1] == "fill":
        sys.exit(fill(sys.argv[2], sys.argv[3]))
    if len(sys.argv) >= 3 and sys.argv[1] == "eval":
        sys.exit(evaluate(sys.argv[2], sys.argv[3:]))
    print(__doc__)
    sys.exit(2)
