"""Boil the training logs of PPO runs down to five small tables.

    python experiments/checks/training_logs.py runs/<plan folder> [more folders] --out-dir <folder>

Reads every progress.csv (with its config.json) below the folders. Writes:

training_stages.csv   per run and curriculum stage: games and how they ended, reward terms per game (reward_*)
                      and the size of the PPO updates (medians)
training_updates.csv  per run: the PPO settings, the size of the updates, and the randomness left
                      in the policy at the start and at the end (maximum 1.79)
training_endings.csv  per run, opponents and ending: average reward terms of games that ended that
                      way. The log only has averages per update, so this uses the updates where
                      every finished game ended the same way.
idle_stage.csv        phase 1 runs only: the first stage (bots that never bomb), by training steps
survival_bonus.csv    runs without a start model: how often the reward for surviving an own bomb
                      was paid in the first 50,000 steps

The committed copies in docs/figures/data/checks/ were made this way from the
team's run folders. The raw folders are too big for the repository.
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

OUTCOMES = ("win", "loss", "draw", "timeout")
TERMS = ("total", "outcome", "timeout", "per_step", "wait", "bump", "kill", "crate",
         "bomb_survived", "bomb_threat")
IDLE_BINS = (0, 50_000, 200_000, 500_000, 1_000_000, 2_000_000, 3_500_000, 4_000_000)
BONUS_STEPS = 50_000


def number(value):
    return float(value) if value not in ("", None) else None


def table_name(opponents):
    return opponents if isinstance(opponents, str) else "+".join(opponents)


def read_run(path):
    """The log rows, with the outcome counters turned into games per update."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    last = dict.fromkeys(OUTCOMES, 0)
    for row in rows:
        for name in OUTCOMES:
            count = number(row.get(f"outcomes/{name}"))
            if count is None:
                count = last[name]
            # the counters start again from 0 when a run is resumed
            row[name] = int(count - last[name] if count >= last[name] else count)
            last[name] = count
        row["games"] = sum(row[name] for name in OUTCOMES)
        row["terms"] = {t: number(row.get(f"reward_terms/{t}")) or 0.0 for t in TERMS}
        row["episodes"] = number(row.get("reward_terms/episodes")) or 0.0
    return rows


def mean_terms(rows):
    games = sum(row["episodes"] for row in rows)
    return {f"reward_{t}": round(sum(row["terms"][t] * row["episodes"] for row in rows) / games, 4) if games else ""
            for t in TERMS}


def update_size(rows):
    out = {}
    for key, column in (("median_kl", "train/approx_kl"),
                        ("median_clip_fraction", "train/clip_fraction")):
        values = [number(row.get(column)) for row in rows]
        values = [value for value in values if value is not None]
        out[key] = round(statistics.median(values), 4) if values else ""
    return out


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path}: {len(rows)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    logs = {path.parent.name: path for folder in args.folders for path in folder.rglob("progress.csv")}
    if not logs:
        parser.error("no progress.csv found")
    stages_out, updates_out, endings_out, idle_out, bonus_out = [], [], [], [], []
    for name, path in sorted(logs.items()):
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        stages = config.get("stages") or [{"opponents": config["opponents"]}]
        run = {"run": name, "variant": path.parent.parent.parent.name,
               "seed": name.rsplit("seed", 1)[1]}
        rows = read_run(path)

        by_stage, by_table = defaultdict(list), defaultdict(list)
        for row in rows:
            stage = int(number(row.get("curriculum/stage")) or 0)
            row["table"] = table_name(stages[stage]["opponents"])
            by_stage[stage].append(row)
            by_table[row["table"]].append(row)
        for stage, part in sorted(by_stage.items()):
            stages_out.append({**run, "stage": stage, "opponents": part[0]["table"],
                               **{k: sum(row[k] for row in part) for k in ("games", *OUTCOMES)},
                               **mean_terms(part), **update_size(part)})

        entropy = [number(row.get("train/entropy_loss")) for row in rows]
        entropy = [value for value in entropy if value is not None]
        updates_out.append({**run, "learning_rate": config["learning_rate"],
                            "batch_size": config["batch_size"], "n_epochs": config["n_epochs"],
                            "ent_coef": config["ent_coef"], **update_size(rows),
                            "entropy_first": round(-entropy[0], 4),
                            "entropy_last": round(-entropy[-1], 4)})

        for table, part in sorted(by_table.items()):
            for ending in OUTCOMES:
                same = [row for row in part if row["games"] and row[ending] == row["games"]]
                if same:
                    endings_out.append({**run, "opponents": table, "ending": ending,
                                        "updates": len(same),
                                        "games": sum(row["games"] for row in same), **mean_terms(same)})

        reward = config["env"]["reward"]
        if reward["bomb_survived"] and not config.get("init_model"):
            part = [row for row in rows if number(row["time/total_timesteps"]) <= BONUS_STEPS]
            bonus_out.append({**run, "steps_to": BONUS_STEPS,
                              "games": round(sum(row["episodes"] for row in part)),
                              "paid_bombs": round(sum(row["terms"]["bomb_survived"] * row["episodes"]
                                                      for row in part) / reward["bomb_survived"])})

        if table_name(stages[0]["opponents"]) == "idle":
            for low, high in zip(IDLE_BINS, IDLE_BINS[1:]):
                part = [r for r in by_stage[0] if low < number(r["time/total_timesteps"]) <= high]
                terms = mean_terms(part)
                if not part or terms["reward_crate"] == "":
                    continue
                idle_out.append({**run, "filter": config["env"].get("action_mask", "off"),
                                 "steps_from": low, "steps_to": high,
                                 **{k: sum(row[k] for row in part) for k in ("games", *OUTCOMES)},
                                 "crates_per_game": round(terms["reward_crate"] / reward["crate"], 3),
                                 "paid_bombs_per_game":
                                     round(terms["reward_bomb_survived"] / reward["bomb_survived"], 3)
                                     if reward["bomb_survived"] else "",
                                 "steps_per_game": round(terms["reward_per_step"] / reward["per_step"], 1),
                                 "reward_total": terms["reward_total"]})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write(args.out_dir / "training_stages.csv", stages_out)
    write(args.out_dir / "training_updates.csv", updates_out)
    write(args.out_dir / "training_endings.csv", endings_out)
    write(args.out_dir / "idle_stage.csv", idle_out)
    write(args.out_dir / "survival_bonus.csv", bonus_out)


if __name__ == "__main__":
    main()
