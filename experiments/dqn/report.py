"""Rebuild the comparison from the published CSVs without loading any policies."""

import argparse
import csv
import statistics
from collections import Counter
from pathlib import Path

FIGURES = Path(__file__).resolve().parents[2] / "docs" / "figures"
DATA = FIGURES / "data"
DQN = DATA / "dqn"
LEVELS = ("random", "noisy50", "noisy25", "noisy10", "rule")
PHASES = ("d13", "d19", "d20", "d22")


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def dqn_wins(seed):
    folder = DQN / f"seed{seed}"
    games = read(folder / "games.csv")
    expected = {(level, s) for level in LEVELS for s in range(1_000_000, 1_000_200)}
    if len(games) != 1000 or {(r["level"], int(r["seed"])) for r in games} != expected:
        raise ValueError(f"Missing or duplicate map in {folder}")
    rows = read(folder / "protocol.csv")
    if [r["level"] for r in rows] != [*LEVELS, "total"]:
        raise ValueError(f"Unexpected levels in {folder}")
    wins = []
    for row in rows:
        level = row["level"]
        counts = Counter(g["outcome"] for g in games if level in ("total", g["level"]))
        if any(counts[k] != int(row[k]) for k in ("win", "loss", "draw", "timeout")):
            raise ValueError(f"Outcome mismatch in {folder}, {level}")
        wins.append(counts["win"])
    return wins


def ppo_wins(seed, rows):
    main = [r for r in rows if r["arm"] == "filter" and r["played_with"] == "cautious"
            and r["phase"] == "4" and int(r["seed"]) == seed]
    if len(main) != 5 or any(int(r["games"]) != 200 for r in main):
        raise ValueError(f"Invalid PPO protocol for seed {seed}")
    wins = {r["level"]: int(r["win"]) for r in main}
    return [wins[level] for level in LEVELS] + [sum(wins.values())]


def comparison():
    rows = read(DATA / "evals.csv")
    print("Win %         " + "".join(f"{k:>10}" for k in (*LEVELS, "total")))
    for name, values in (("DQN", [dqn_wins(i) for i in range(10)]),
                         ("PPO", [ppo_wins(i, rows) for i in range(10)])):
        rates = [[n / 2 for n in v[:-1]] + [v[-1] / 10] for v in values]
        for i, rates_i in enumerate(rates):
            print(f"{name} seed {i}    " + "".join(f"{r:10.2f}" for r in rates_i))
        print(f"{name} mean      " + "".join(f"{statistics.mean(r):10.2f}" for r in zip(*rates)))


def plot():
    import matplotlib.pyplot as plt

    dqn = read(DQN / "training_curves.csv")
    ppo = [r for r in read(DATA / "training_curves.csv") if r["arm"] == "filter"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True)
    fig.subplots_adjust(left=.065, right=.98, bottom=.19, top=.74, wspace=.14)
    fig.suptitle("Win rate during training", x=.065, y=.965, ha="left", weight="bold", size=17)
    fig.text(.065, .84, "50 validation games per point    /    10 training seeds per algorithm")
    for i, (phase, ax) in enumerate(zip(PHASES, axes)):
        for rows, key, color, label in ((dqn, phase, "#006b70", "DQN mean"),
                                        (ppo, str(i + 1), "#b34a16", "PPO mean")):
            series = []
            for seed in range(10):
                points = sorted((int(r["steps"]), 100 * int(r["win"]) / int(r["games"]))
                                for r in rows if r["phase"] == key and int(r["seed"]) == seed)
                steps, wins = zip(*points)
                if series and steps != grid:
                    raise ValueError(f"Different steps for {phase}, seed {seed}")
                grid = steps
                x = [step / 1e6 for step in steps]
                series.append(wins)
                if rows is dqn:
                    ax.plot(x, wins, color="#71b9b7", alpha=.45, lw=1,
                            label="DQN seeds" if seed == 0 else None)
            ax.plot(x, list(map(statistics.mean, zip(*series))), color=color, label=label, lw=2.5)
        opponent = "noisy25" if i == 0 else "rule"
        trap = "on" if i in (1, 2) else "off"
        ax.set_title(f"{phase.upper()}    {opponent} · trap {trap}", loc="left", fontsize=11)
        ax.set_ylim(-2, 102)
        ax.set_xlim(0, round(x[-1]))
        ax.set_xticks(range(0, round(x[-1]) + 1, 2))
        ax.grid(axis="y", color="#dce4e9")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    axes[0].set_ylabel("Win rate (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3,
               frameon=False, bbox_to_anchor=(.985, .98))
    fig.text(.5, .045, "Millions of transitions since the start of each phase", ha="center")
    fig.savefig(FIGURES / "dqn_ppo_training.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="also redraw the validation curves")
    args = parser.parse_args()
    comparison()
    if args.plot:
        plot()
