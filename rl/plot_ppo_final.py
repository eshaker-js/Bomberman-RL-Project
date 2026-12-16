"""Figures of the final PPO results: 10 seeds, 4 phases, with and without the filter.

Two steps, run from the repository root:

    python -m rl.plot_ppo_final collect runs      # read the run folders, write the data
    python -m rl.plot_ppo_final plot              # draw the figures from that data

``collect`` reads the final run folders (only reads them) and writes two small
CSV files into ``docs/figures/data/`` (or ``--data``):

- ``training_curves.csv``: the in-training evaluation of every run of both
  arms, one row per run and evaluation step (``eval_curve.csv``: 50 games,
  deterministic policy, every 500k steps). ``total_steps`` counts from the
  start of phase 1, so the 4 phases of a seed join into one line.
- ``evals.csv``: the protocol evaluation (``rl.eval_protocol``, 200 games per
  ladder level on the evaluation seeds 1,000,000 to 1,000,199): the one after
  every phase, as trained, plus the final models played with the filter
  switched (main arm: filter off; no-filter arm: the ``cautious`` filter
  added). That is the 2 x 2 of docs/REPRODUCE.md.

``plot`` needs only those two files (and matplotlib), so the figures can be
redrawn from the repository without the models. It writes into
``docs/figures/`` (or ``--out``):

1. ``ppo_training_curves.png``: win rate during training over the 4 phases,
   one thin line per seed and the mean, filter arm and no-filter arm side by
   side
2. ``ppo_phase_progress.png``: win rate against 3 rule bots at the end of each
   phase (protocol, as trained), mean with 95% CI and the seeds, both arms
3. ``ppo_final_per_seed.png``: every final model against 3 rule bots, with
   the 10-seed mean and its 95% CI, and the rule bot's own result
4. ``ppo_2x2.png``: how the games against 3 rule bots ended, trained with or
   without the filter x played with or without it (10 seeds each)
5. ``ppo_ladder.png``: the final models on every ladder level, with the rule
   bot playing as the agent on the same games

Which folders make up the final run is fixed in ``FINAL_PLANS`` (by plan name,
the newest plan folder with that name wins). See docs/REPRODUCE.md for the
recipe and the plans.
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from rl.plot_tabular import GRID, SERIES_COLORS, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY
from rl.run_ppo_seeds import t_975

DATA_DIR = Path("docs/figures/data")
OUT_DIR = Path("docs/figures")

ARMS = ("filter", "nofilter")
ARM_LABELS = {"filter": "trained with the filter", "nofilter": "trained without the filter"}
ARM_COLORS = {"filter": SERIES_COLORS[0], "nofilter": SERIES_COLORS[1]}
LEVELS = ("random", "noisy50", "noisy25", "noisy10", "rule")
PHASES = (1, 2, 3, 4)
PHASE_NAMES = {1: "t13", 2: "t19", 3: "t20", 4: "rule_heavy"}

# plan name -> (arm, phase, variant). Seeds 0 and 1 of the main arm come from
# the experiment plans that first made the recipe (lineage/ in
# experiments/ppo/final), seeds 2 to 4 got their phase 1 from
# t13_filter_seeds234. Every other plan is in experiments/ppo/final.
FINAL_PLANS = {
    "t13_ablation_7M": ("filter", 1, "danger_filter"),
    "t13_filter_seeds234": ("filter", 1, "danger_filter"),
    "final_t13_seeds56789": ("filter", 1, "danger_filter"),
    "t19_trap_mixed_seeds01": ("filter", 2, "trap_mixed"),
    "final_t19_seeds234": ("filter", 2, "trap_mixed"),
    "final_t19_seeds56789": ("filter", 2, "trap_mixed"),
    "t20_harder_table_seeds01": ("filter", 3, "harder"),
    "final_t20_seeds234": ("filter", 3, "harder"),
    "final_t20_seeds56789": ("filter", 3, "harder"),
    "t22_notrap_seeds01": ("filter", 4, "rule_heavy_notrap"),
    "final_rule_heavy_notrap_seeds234": ("filter", 4, "rule_heavy_notrap"),
    "final_rule_heavy_notrap_seeds56789": ("filter", 4, "rule_heavy_notrap"),
    "nofilter_t13_seeds01234": ("nofilter", 1, "danger_only"),
    "nofilter_t13_seeds56789": ("nofilter", 1, "danger_only"),
    "nofilter_t19_seeds01234": ("nofilter", 2, "mixed_nofilter"),
    "nofilter_t19_seeds56789": ("nofilter", 2, "mixed_nofilter"),
    "nofilter_t20_seeds01234": ("nofilter", 3, "harder_nofilter"),
    "nofilter_t20_seeds56789": ("nofilter", 3, "harder_nofilter"),
    "nofilter_rule_heavy_seeds01234": ("nofilter", 4, "rule_heavy_nofilter"),
    "nofilter_rule_heavy_seeds56789": ("nofilter", 4, "rule_heavy_nofilter"),
}

# The rule bot playing as the agent against 3 bots of each level, on the same
# 200 evaluation games (python -m agents.ladder_eval --games 200 --game-rules
# --first-seed 1000000, 11.12, docs/EXPERIMENTS.md and the final run report).
# Win rates. Not a run folder, so it is kept here.
RULE_BOT_WIN_RATE = {"random": 1.0, "noisy50": 0.99, "noisy25": 0.975, "noisy10": 0.96,
                     "rule": 0.005}

CURVE_FIELDS = ["arm", "seed", "phase", "variant", "eval_opponents", "steps", "total_steps",
                "games", "win", "loss", "draw", "timeout", "self_kills", "kills"]
EVAL_FIELDS = ["arm", "seed", "phase", "played_with", "trap", "level", "games", "win", "loss",
               "draw", "timeout", "self_kills", "kills", "eval_dir"]


# ------------------------------------------------------------------ collect

def _posix(path: str) -> str:
    """A path as the run files store it (Windows ``\\`` or ``/``), with ``/`` only."""
    return path.replace("\\", "/")


def find_plan_dirs(runs: Path) -> dict:
    """``{plan name: newest plan folder}`` for every name in ``FINAL_PLANS``.

    Folder names start with their creation time, so the newest sorts last.
    """
    found = {}
    for folder in sorted(runs.glob("*_ppo-plan_seed*")):
        plan_file = folder / "plan.json"
        if not plan_file.is_file():
            continue
        name = json.loads(plan_file.read_text(encoding="utf-8"))["plan"].get("name")
        if name in FINAL_PLANS:
            found[name] = folder
    missing = sorted(set(FINAL_PLANS) - set(found))
    if missing:
        raise FileNotFoundError(f"no plan folder under {runs} for: {', '.join(missing)}")
    return found


def done_runs(plan_dir: Path, variant: str) -> list:
    """``[(seed, run folder, eval folder)]`` of the finished runs of ``variant``."""
    with open(plan_dir / "status.csv", newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["variant"] == variant and r["status"] == "done"]
    return [(int(r["seed"]), plan_dir / _posix(r["run_dir"]),
             plan_dir / _posix(r["eval_dir"]) if r["eval_dir"] else None) for r in rows]


def _plan_eval_opponents(plan_dir: Path, variant: str) -> str:
    plan = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))["plan"]
    return plan["variants"][variant].get("eval_opponents") or ""


def _read_curve(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def curve_rows(runs_by_phase: dict) -> list:
    """Rows of ``training_curves.csv`` from ``{(arm, seed): {phase: (curve, opponents, variant)}}``.

    A phase's steps start at 0 (each phase is a new run from the previous
    model), so ``total_steps`` adds the last step of every earlier phase of
    the same seed.
    """
    out = []
    for (arm, seed), phases in sorted(runs_by_phase.items()):
        offset = 0
        for phase in PHASES:
            if phase not in phases:
                raise ValueError(f"{arm} seed {seed}: phase {phase} is missing")
            curve, opponents, variant = phases[phase]
            for row in curve:
                steps = int(row["timesteps"])
                out.append({"arm": arm, "seed": seed, "phase": phase, "variant": variant,
                            "eval_opponents": opponents, "steps": steps,
                            "total_steps": offset + steps,
                            **{k: int(row[k]) for k in ("games", "win", "loss", "draw",
                                                        "timeout", "self_kills", "kills")}})
            offset += max(int(r["timesteps"]) for r in curve)
    return out


def eval_rows(eval_file: Path, arm: str, seed: int, phase: int) -> list:
    """The per-level rows (no ``total``) of one ``rl.eval_protocol`` result."""
    data = json.loads(eval_file.read_text(encoding="utf-8"))
    settings = data["settings"]
    return [{"arm": arm, "seed": seed, "phase": phase, "played_with": settings["action_mask"],
             "trap": bool(settings.get("trap_bomb")), "level": row["level"],
             **{k: int(row[k]) for k in ("games", "win", "loss", "draw", "timeout",
                                          "self_kills", "kills")},
             "eval_dir": eval_file.parent.name}
            for row in data["rows"] if row["level"] != "total"]


def collect(runs: Path) -> tuple:
    """``(curve rows, eval rows)`` of the final run under ``runs``."""
    runs = Path(runs)
    plans = find_plan_dirs(runs)
    by_seed: dict = {}
    evals = []
    finals = {}  # run folder (relative to ``runs``, posix) -> (arm, seed)
    for name, (arm, phase, variant) in FINAL_PLANS.items():
        plan_dir = plans[name]
        opponents = _plan_eval_opponents(plan_dir, variant)
        for seed, run_dir, eval_dir in done_runs(plan_dir, variant):
            if phase in by_seed.get((arm, seed), {}):
                raise ValueError(f"{arm} seed {seed} phase {phase} found twice")
            by_seed.setdefault((arm, seed), {})[phase] = (
                _read_curve(run_dir / "eval_curve.csv"), opponents, variant)
            if eval_dir is None:
                raise FileNotFoundError(f"{run_dir} has no protocol evaluation")
            evals += eval_rows(eval_dir / "eval.json", arm, seed, phase)
            if phase == PHASES[-1]:
                finals[run_dir.relative_to(runs).as_posix()] = (arm, seed)
    # Evaluations of the final models with the filter switched: plain
    # rl.eval_protocol folders in runs/, matched by the run they evaluated.
    switched = {}
    for folder in sorted(runs.glob("*_eval-protocol_seed*")):
        eval_file = folder / "eval.json"
        if not eval_file.is_file():
            continue
        settings = json.loads(eval_file.read_text(encoding="utf-8"))["settings"]
        # The protocol stores the run as it was given, e.g. runs\\<plan>\\...
        run = _posix(settings["run"])
        key = next((v for k, v in finals.items() if run == k or run.endswith("/" + k)), None)
        if key is None:
            continue
        arm, _ = key
        wanted = "off" if arm == "filter" else "cautious"
        if settings["action_mask"] == wanted:
            switched[key] = eval_file  # newest last
    for (arm, seed), eval_file in sorted(switched.items()):
        evals += eval_rows(eval_file, arm, seed, PHASES[-1])
    return curve_rows(by_seed), evals


def write_rows(path: Path, fields: list, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# ------------------------------------------------------------------ summaries

def _rate(row: dict, key: str = "win") -> float:
    return int(row[key]) / int(row["games"])


def as_trained(arm: str) -> str:
    """The filter mode an arm trained (and was evaluated after each phase) with."""
    return "cautious" if arm == "filter" else "off"


def seed_rates(evals: list, arm: str, phase: int, level: str, played_with: str) -> dict:
    """``{seed: win rate}`` of one cell of ``evals.csv``."""
    return {int(r["seed"]): _rate(r) for r in evals
            if r["arm"] == arm and int(r["phase"]) == phase and r["level"] == level
            and r["played_with"] == played_with}


def endings(evals: list, arm: str, played_with: str, level: str = "rule") -> dict:
    """Shares of all games (pooled over seeds) that ended in a win, a timeout,
    the agent's own bomb (self-kill), or another death (an opponent's or a
    shared blast; a draw is a death too). They add up to 1."""
    rows = [r for r in evals if r["arm"] == arm and int(r["phase"]) == PHASES[-1]
            and r["level"] == level and r["played_with"] == played_with]
    if not rows:
        raise ValueError(f"no final evaluation of {arm} played with {played_with}")
    total = sum(int(r["games"]) for r in rows)
    win = sum(int(r["win"]) for r in rows)
    timeout = sum(int(r["timeout"]) for r in rows)
    self_kill = sum(int(r["self_kills"]) for r in rows)
    return {"win": win / total, "timeout": timeout / total, "self-kill": self_kill / total,
            "killed by others": (total - win - timeout - self_kill) / total,
            "games": total, "seeds": len(rows)}


# ------------------------------------------------------------------ figures

def _style(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(SURFACE)
    if title:
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_SECONDARY)
    for side, spine in ax.spines.items():
        spine.set_color(GRID)
        spine.set_visible(side in ("left", "bottom"))


def _percent_axis(ax, top: float = 1.0) -> None:
    from matplotlib.ticker import PercentFormatter
    ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def mean_ci(values: list) -> tuple:
    """``(mean, low, high)``: the 95% Student-t interval over seeds, as
    ``rl.run_ppo_seeds.mean_ci`` computes it but not rounded (the figures
    round for display). ``low`` and ``high`` are ``""`` with one value."""
    values = [float(v) for v in values]
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, "", ""
    half = t_975(len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - half, mean + half


def pct(rate: float) -> str:
    """``rate`` as a percent the way the reports write it: one decimal, halves
    rounded up (0.9165 -> 91.7%), two decimals below 1% (0.0005 -> 0.05%)."""
    if 0 < rate < 0.01:
        return f"{math.floor(rate * 10000 + 0.5 + 1e-9) / 100:.2f}".rstrip("0") + "%"
    return f"{math.floor(rate * 1000 + 0.5 + 1e-9) / 10:.1f}%"


def _ci_bar(mean: float, low, high) -> list:
    """Error bar lengths of a 95% CI, cut at 0 and 100% (a rate can't pass them)."""
    return [[mean - max(low, 0.0)], [min(high, 1.0) - mean]]


def _jitter(i: int, n: int, width: float = 0.24) -> float:
    return -width / 2 + width * i / max(n - 1, 1)


def fig_training_curves(plt, curves: list, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, facecolor=SURFACE)
    for ax, arm in zip(axes, ARMS):
        rows = [r for r in curves if r["arm"] == arm]
        color = ARM_COLORS[arm]
        seeds = sorted({int(r["seed"]) for r in rows})
        by_seed = {s: [r for r in rows if int(r["seed"]) == s] for s in seeds}
        # Each phase is drawn on its own: the opponents of the evaluation (and
        # the training) change at the border, so the lines don't join there.
        for s in seeds:
            for phase in PHASES:
                pts = [(int(r["total_steps"]) / 1e6, _rate(r)) for r in by_seed[s]
                       if int(r["phase"]) == phase]
                ax.plot(*zip(*pts), color=color, linewidth=0.9, alpha=0.3)
        # Mean over seeds at each (phase, step); phases are equally long for
        # every seed, so the steps line up.
        steps = sorted({(int(r["phase"]), int(r["steps"]), int(r["total_steps"]))
                        for r in rows})
        for phase in PHASES:
            mean = []
            for p, step, total in steps:
                if p != phase:
                    continue
                vals = [_rate(r) for r in rows if int(r["phase"]) == p
                        and int(r["steps"]) == step]
                mean.append((total / 1e6, sum(vals) / len(vals)))
            ax.plot(*zip(*mean), color=color, linewidth=2.2,
                    label=f"mean of {len(seeds)} seeds" if phase == PHASES[0] else None)
        # Phase borders and names.
        ends = {}
        for r in rows:
            p = int(r["phase"])
            ends[p] = max(ends.get(p, 0), int(r["total_steps"]))
        start = 0
        for phase in PHASES:
            end = ends[phase]
            if phase != PHASES[0]:
                ax.axvline(start / 1e6, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
            opp = next(r["eval_opponents"] for r in rows if int(r["phase"]) == phase)
            ax.text((start + end) / 2e6, 1.02, f"phase {phase}\nvs {opp}",
                    ha="center", va="bottom", fontsize=8.5, color=TEXT_SECONDARY)
            start = end
        _style(ax, "", "training steps (millions)", "win rate in training eval" if
               arm == ARMS[0] else "")
        ax.set_title(ARM_LABELS[arm], color=TEXT_PRIMARY, fontsize=11, loc="left", pad=30)
        _percent_axis(ax)
        ax.legend(frameon=False, labelcolor=TEXT_SECONDARY, loc="center right", fontsize=9)
    fig.suptitle("Win rate during training, 4 phases (50 games every 500k steps; phase 1 "
                 "is evaluated against noisy25 bots, phases 2 to 4 against rule bots)",
                 color=TEXT_PRIMARY, fontsize=10.5, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_phase_progress(plt, evals: list, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=SURFACE)
    offsets = {"filter": -0.12, "nofilter": 0.12}
    for arm in ARMS:
        color = ARM_COLORS[arm]
        means = []
        for phase in PHASES:
            rates = seed_rates(evals, arm, phase, "rule", as_trained(arm))
            x = phase + offsets[arm]
            ax.scatter([x + _jitter(i, len(rates), 0.12) for i in range(len(rates))],
                       list(rates.values()), s=14, color=color, alpha=0.45, linewidth=0)
            mean, low, high = mean_ci(list(rates.values()))
            means.append((x, mean))
            if low != "":
                ax.errorbar([x], [mean], yerr=_ci_bar(mean, low, high), fmt="none",
                            ecolor=color, elinewidth=2, capsize=4)
        ax.plot(*zip(*means), color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, label=ARM_LABELS[arm])
        last_x, last = means[-1]
        ax.annotate(pct(last), (last_x, last), xytext=(10, 6 if arm == "nofilter" else 0),
                    textcoords="offset points", va="center", color=TEXT_PRIMARY, fontsize=9)
    ax.axhline(RULE_BOT_WIN_RATE["rule"], color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(2.5, RULE_BOT_WIN_RATE["rule"] + 0.025,
            f"dashed: the rule bot as the agent, {pct(RULE_BOT_WIN_RATE['rule'])}",
            ha="center", color=TEXT_SECONDARY, fontsize=8.5)
    ax.set_xticks(PHASES, [f"phase {p}\n({PHASE_NAMES[p]})" for p in PHASES])
    ax.set_xlim(0.55, 4.6)
    _style(ax, "Win rate against 3 rule bots after each phase\n(200 games, as trained; "
               "mean, 95% CI over 10 seeds, dots = seeds)", "", "win rate")
    _percent_axis(ax)
    ax.legend(frameon=False, labelcolor=TEXT_SECONDARY, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_final_per_seed(plt, evals: list, path: Path) -> None:
    rates = seed_rates(evals, "filter", PHASES[-1], "rule", "cautious")
    seeds = sorted(rates)
    mean, low, high = mean_ci([rates[s] for s in seeds])
    fig, ax = plt.subplots(figsize=(8.5, 4.5), facecolor=SURFACE)
    ax.axhspan(low, high, color=ARM_COLORS["filter"], alpha=0.12, linewidth=0)
    ax.axhline(mean, color=ARM_COLORS["filter"], linewidth=1.2)
    ax.bar(seeds, [rates[s] for s in seeds], width=0.6, color=ARM_COLORS["filter"],
           edgecolor=SURFACE, linewidth=2)
    for s in seeds:
        ax.text(s, 0.04, pct(rates[s]), ha="center", va="bottom",
                fontsize=8, color=SURFACE)
    ax.text(seeds[-1] + 0.5, 0.72, f"mean {pct(mean)}\n95% CI {pct(low)}\nto {pct(high)}",
            va="center", fontsize=8.5, color=TEXT_PRIMARY)
    ax.axhline(RULE_BOT_WIN_RATE["rule"], color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(seeds[-1] + 0.5, RULE_BOT_WIN_RATE["rule"] + 0.02,
            f"rule bot as\nthe agent: {pct(RULE_BOT_WIN_RATE['rule'])}",
            color=TEXT_SECONDARY, fontsize=8.5)
    ax.set_xticks(seeds, [str(s) for s in seeds])
    ax.set_xlim(seeds[0] - 0.6, seeds[-1] + 2.4)
    _style(ax, "Final models against 3 rule bots (200 games per seed, filter on)", "seed",
           "win rate")
    _percent_axis(ax, 1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


TWO_BY_TWO = (  # (arm, played with, label)
    ("filter", "cautious", "trained with filter,\nplayed with filter"),
    ("filter", "off", "trained with filter,\nplayed without"),
    ("nofilter", "cautious", "trained without filter,\nplayed with filter"),
    ("nofilter", "off", "trained without filter,\nplayed without"),
)
ENDING_COLORS = {"win": SERIES_COLORS[0], "timeout": "#bfbfbf",
                 "self-kill": SERIES_COLORS[1], "killed by others": SERIES_COLORS[2]}


def fig_two_by_two(plt, evals: list, path: Path) -> None:
    cells = [(label, endings(evals, arm, played)) for arm, played, label in TWO_BY_TWO]
    fig, ax = plt.subplots(figsize=(9.5, 4.4), facecolor=SURFACE)
    ys = list(range(len(cells)))[::-1]
    for y, (label, shares) in zip(ys, cells):
        left = 0.0
        for name, color in ENDING_COLORS.items():
            share = shares[name]
            ax.barh(y, share, left=left, height=0.6, color=color, edgecolor=SURFACE,
                    linewidth=2, label=name if y == ys[0] else None)
            if share >= 0.06:
                ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center",
                        fontsize=9, color=SURFACE if name != "timeout" else TEXT_PRIMARY)
            left += share
        ax.text(1.01, y, f"wins {pct(shares['win'])}", va="center", fontsize=9,
                color=TEXT_PRIMARY)
    ax.set_yticks(ys, [label for label, _ in cells])
    ax.set_xlim(0, 1.13)
    from matplotlib.ticker import PercentFormatter
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    _style(ax, "How the games against 3 rule bots ended: with vs without the safety filter\n"
               "(final models, 10 seeds x 200 games per row)", "share of games", "")
    ax.grid(False)
    ax.legend(frameon=False, labelcolor=TEXT_SECONDARY, ncol=4, loc="upper center",
              bbox_to_anchor=(0.45, -0.14), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_ladder(plt, evals: list, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.6), facecolor=SURFACE)
    color = ARM_COLORS["filter"]
    means = []
    for x, level in enumerate(LEVELS):
        rates = seed_rates(evals, "filter", PHASES[-1], level, "cautious")
        seeds = sorted(rates)
        for i, s in enumerate(seeds):
            ax.scatter(x + _jitter(i, len(seeds)), rates[s], s=16, alpha=0.5, linewidth=0,
                       color=color)
        mean, low, high = mean_ci([rates[s] for s in seeds])
        means.append((x, mean))
        ax.errorbar([x], [mean], yerr=_ci_bar(mean, low, high), fmt="none", ecolor=color,
                    elinewidth=2, capsize=4)
        if 7 in rates and rates[7] < min(v for s, v in rates.items() if s != 7) - 0.1:
            ax.annotate("seed 7", (x + _jitter(seeds.index(7), len(seeds)), rates[7]),
                        xytext=(8, -2), textcoords="offset points", fontsize=8,
                        color=TEXT_SECONDARY)
    ax.plot(*zip(*means), color=color, linewidth=2, marker="o", markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=2, label="PPO with the filter (mean, "
                                                               "95% CI, dots = 10 seeds)")
    ax.plot(range(len(LEVELS)), [RULE_BOT_WIN_RATE[l] for l in LEVELS], color=TEXT_SECONDARY,
            linewidth=1.2, linestyle="--", marker="s", markersize=6,
            label="rule bot as the agent (same games)")
    ax.set_xticks(range(len(LEVELS)), [f"3 x {l}" for l in LEVELS])
    _style(ax, "Final models on every ladder level (200 games per level and seed)",
           "opponents, weakest to strongest", "win rate")
    _percent_axis(ax, 1.05)
    ax.legend(frameon=False, labelcolor=TEXT_SECONDARY, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


FIGURES = (
    ("ppo_training_curves.png", fig_training_curves, "curves"),
    ("ppo_phase_progress.png", fig_phase_progress, "evals"),
    ("ppo_final_per_seed.png", fig_final_per_seed, "evals"),
    ("ppo_2x2.png", fig_two_by_two, "evals"),
    ("ppo_ladder.png", fig_ladder, "evals"),
)


def plot(data: Path = DATA_DIR, out: Path = OUT_DIR) -> list:
    """Draw every figure from the CSV files in ``data``; return their paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, out = Path(data), Path(out)
    inputs = {"curves": read_rows(data / "training_curves.csv"),
              "evals": read_rows(data / "evals.csv")}
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, draw, source in FIGURES:
        draw(plt, inputs[source], out / name)
        paths.append(out / name)
    return paths


def main(argv: list | None = None) -> list:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="read the run folders and write the data CSVs")
    c.add_argument("runs", help="the runs folder (e.g. runs)")
    c.add_argument("--data", default=str(DATA_DIR), help=f"output folder (default {DATA_DIR})")
    p = sub.add_parser("plot", help="draw the figures from the data CSVs")
    p.add_argument("--data", default=str(DATA_DIR), help=f"data folder (default {DATA_DIR})")
    p.add_argument("--out", default=str(OUT_DIR), help=f"output folder (default {OUT_DIR})")
    args = parser.parse_args(argv)
    if args.command == "collect":
        curves, evals = collect(Path(args.runs))
        data = Path(args.data)
        write_rows(data / "training_curves.csv", CURVE_FIELDS, curves)
        write_rows(data / "evals.csv", EVAL_FIELDS, evals)
        paths = [data / "training_curves.csv", data / "evals.csv"]
        print(f"{len(curves)} curve rows, {len(evals)} evaluation rows")
    else:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            parser.error("matplotlib is not installed: pip install matplotlib")
        paths = plot(Path(args.data), Path(args.out))
    for path in paths:
        print(f"wrote {path}")
    return paths


if __name__ == "__main__":
    main()
