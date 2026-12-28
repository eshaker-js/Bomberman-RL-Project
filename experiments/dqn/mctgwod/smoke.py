"""Three short CUDA continuation checks, isolated from the nine production branches."""

import csv
import math

from experiments.dqn.epsilon_pilot import checkpoints
from experiments.dqn.mctgwod.train import ARMS, branch, read
from rl.priority import keep_awake
from rl.run_logging import new_run_dir, write_json


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    root = new_run_dir("mctgwod-smoke", 0, "runs/diagnostics")
    print(root, flush=True)
    model = checkpoints()[0][0]
    checks = {}
    with keep_awake():
        for arm in ARMS:
            folder = root / arm
            result = branch(folder, 0, arm, model, smoke=True)
            stats = rows(folder/"shaping.csv")
            progress = rows(folder/"progress.csv")
            meta = read(folder/"meta.json")
            ns = sum(int(r["bfs_ns"]) for r in stats)
            calls = sum(int(r["bfs_calls"]) for r in stats)
            nonzero = sum(int(r["nonzero"]) for r in stats)
            loss = float(progress[-1]["td_loss"])
            if not (meta["init_model"]["verified"] and meta["runtime"]["device"] == "cuda"
                    and meta["init_model"]["sha256"] == model["sha256"]
                    and math.isfinite(loss) and result["gradient_updates"] == 125
                    and (nonzero > 0) == (arm == "C") and (calls > 0) == (arm == "C")
                    and all(math.isfinite(float(r["total_sum"])) for r in stats)
                    and len(rows(folder/"eval_games.csv")) == 4):
                raise RuntimeError(f"Failed smoke check for {arm}")
            checks[arm] = dict(**result, nonzero=nonzero, bfs_calls=calls, bfs_seconds=ns/1e9,
                               loss=loss, checkpoint=model["sha256"])
            print(arm, checks[arm], flush=True)
    write_json(root/"passed.json", checks)


if __name__ == "__main__":
    main()
