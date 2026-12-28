"""Rebuild the numbers of docs/CHECKS.md from the saved CSVs. No model and no game is needed.

    python experiments/checks/report_numbers.py
"""

import csv
import math
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "docs" / "figures" / "data"
LEVELS = ("random", "noisy50", "noisy25", "noisy10", "rule")
GAMMA = 0.99


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def title(text):
    print(f"\n{text}")


def wins(rows):
    return sum(row["outcome"] == "win" for row in rows)


def total(rows, key):
    return sum(int(row[key]) for row in rows)


def interval(values):
    """Mean and 95% Student t interval over eight or ten training seeds."""
    half = {8: 2.364624, 10: 2.262157}[len(values)] * stats.stdev(values) / math.sqrt(len(values))
    return f"{stats.mean(values):.2f}% (95% CI {stats.mean(values) - half:.1f} to {stats.mean(values) + half:.1f})"


def welch(a, b):
    """Welch's t-test, two sided. The p-value integrates the t density numerically."""
    va, vb = stats.variance(a) / len(a), stats.variance(b) / len(b)
    t = (stats.mean(a) - stats.mean(b)) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    scale = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    steps, width = 20_000, abs(t) / 20_000
    inside = sum(scale * (1 + ((i + 0.5) * width) ** 2 / df) ** (-(df + 1) / 2) * width
                 for i in range(steps))
    return t, df, 1 - 2 * inside


def exact_test(a, b):
    """Exact McNemar test on the games only one side won."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def new_maps():
    title("Final agents against 3 rule bots, per seed (200 maps each)")
    for name, label in (("final_games.csv", "published maps 1,000,000+"),
                        ("new_maps_a_games.csv", "new maps A 1,001,000+ (in the report)"),
                        ("new_maps_b_games.csv", "new maps B 1,010,000+")):
        games = defaultdict(list)
        for row in read(f"checks/{name}"):
            games[row["model_seed"]].append(row)
        rates = [100 * wins(games[seed]) / len(games[seed]) for seed in sorted(games)]
        print(f"  {label}: {interval(rates)}, per seed {', '.join(f'{r:g}' for r in rates)}")
        if name == "final_games.csv":
            print(f"    seeds 2 to 9, not used for any choice after phase 1: {interval(rates[2:])}")


def final_games():
    rows = read("checks/final_games.csv")
    won = [row for row in rows if row["outcome"] == "win"]
    died = [row for row in rows if row["outcome"] in ("loss", "draw")]
    causes = Counter(row["death_cause"] for row in died)
    title("Kills and deaths of the final agents (published maps)")
    print(f"  {total(rows, 'kills') / len(rows):.2f} kills per game; "
          f"{100 * sum(int(r['kills']) > 0 for r in won) / len(won):.1f}% of the {len(won)} wins include an own kill")
    print(f"  {len(died)} deaths: {dict(causes)}")
    print(f"  opponent's fresh bomb or a shared fresh blast: "
          f"{causes['opponent_fresh'] + causes['shared_fresh']} of {len(died)}")


def random_moves():
    title("Random moves with the cautious filter")
    rows = read("checks/random_moves.csv")
    for level in LEVELS:
        part = [row for row in rows if row["level"] == level]
        print(f"  {level:8s} {wins(part)} of {len(part)} ({100 * wins(part) / len(part):g}%)")


def seed7():
    title("PPO seed 7")
    groups = defaultdict(list)
    for row in read("checks/seed7_games.csv"):
        groups[row["level"], row["moves"]].append(row)
    for (level, moves), part in groups.items():
        print(f"  official evaluation, {moves} moves vs {level}: {wins(part)} of {len(part)}")
    groups = defaultdict(list)
    for row in read("checks/seed7_stuck.csv"):
        groups[row["moves"]].append(row)
    for moves, part in groups.items():
        late = [row for row in part if row["outcome"] == "timeout"]
        print(f"  replay, {moves} vs random: {wins(part)} of {len(part)}, {len(late)} timeouts: "
              f"bots dead in {sum(r['bots_dead_step'] != '' for r in late)}, "
              f"gate open in {sum(r['gate_open_step'] != '' for r in late)}, "
              f"on one cell for the last 200 steps in {sum(r['cells_last_200'] == '1' for r in late)}")


def danger():
    title("First choice before the filter acts (mean over the 10 model seeds, lowest to highest seed)")
    rows = read("checks/danger_check.csv")

    def share(player, test_filter, column, games):
        rates = []
        for seed in range(10):
            part = [r for r in rows if r["player"] == player and r["test_filter"] == test_filter
                    and int(r["model_seed"]) == seed and int(r["seed"]) < 1_000_000 + games]
            rates.append(100 * sum(float(r[column]) for r in part) / total(part, "positions"))
        return f"{stats.mean(rates):.1f}% ({min(rates):.0f} to {max(rates):.0f})"

    print("  same positions (filter-trained agent plays with the filter, first 20 maps)")
    for column in ("filter_blocked", "nofilter_blocked", "random_blocked"):
        print(f"    {column:17s}", share("filter", "on", column, 20))
    print("  each in its own games")
    print("    filter-trained   ", share("filter", "on", "filter_blocked", 30),
          "| random", share("filter", "on", "random_blocked", 30))
    print("    trained without  ", share("nofilter", "off", "nofilter_blocked", 100),
          "| random", share("nofilter", "off", "random_blocked", 100))
    part = [r for r in rows if r["player"] == "filter" and r["test_filter"] == "on"]
    print(f"  the filter overrules {100 * total(part, 'filter_blocked') / total(part, 'steps'):.1f}% of all steps "
          f"({total(part, 'steps')} steps)")
    title("Playing without the filter, or with half of it")
    for player, test_filter in (("filter", "off"), ("filter", "bomb"), ("filter", "moves"), ("nofilter", "off")):
        part = [r for r in rows if r["player"] == player and r["test_filter"] == test_filter]
        print(f"  {player:8s} filter {test_filter:5s}: {wins(part)} wins of {len(part)}, "
              f"{100 * total(part, 'self_kill') / len(part):.0f}% die by their own bomb, "
              f"alive after an escapable own bomb {total(part, 'escaped')} of {total(part, 'escapable_bombs')} "
              f"({100 * total(part, 'escaped') / total(part, 'escapable_bombs'):.1f}%)")
    part = [r for r in rows if r["player"] == "nofilter"]
    print(f"  trained without: last action was a bomb the filter blocks in {total(part, 'last_bomb_blocked')} "
          f"of the {len(part) - wins(part)} games it did not win")
    part = [r for r in part if int(r["seed"]) < 1_000_020]
    print(f"  trained without, first 20 maps: died on the same step as a bot it killed "
          f"{total(part, 'killed_on_last_step')} of {len(part)}")


def random_bombs():
    title("Random moves without the filter: alive after an own bomb with a way out")
    rows = read("checks/random_bombs.csv")
    for first_map in sorted({row["first_map"] for row in rows}):
        part = [row for row in rows if row["first_map"] == first_map]
        bombs, escaped = total(part, "escapable_bombs"), total(part, "escaped")
        print(f"  {part[0]['games']} maps from {int(first_map):,}, random seeds: {len(part)}, "
              f"{escaped} of {bombs} ({100 * escaped / bombs:.1f}%)")


def training():
    rows = read("checks/training_stages.csv")

    def count(label, select):
        part = [row for row in rows if select(row)]
        games = total(part, "games")
        print(f"  {label}: {total(part, 'win')} wins of {games} ({100 * total(part, 'win') / games:.3g}%)")
        return part

    title("Training games (from the logs)")
    for seed in "01":
        count(f"t18 seed {seed} vs 3 rule bots",
              lambda r: r["variant"] == "timeout_only" and r["seed"] == seed and r["opponents"] == "rule")
    count("t18 both seeds", lambda r: r["variant"] == "timeout_only" and r["opponents"] == "rule")
    count("t18 seed 0 vs noisy10",
          lambda r: r["variant"] == "timeout_only" and r["seed"] == "0" and r["opponents"] == "noisy10")
    for seed in "01":
        count(f"t19 seed {seed}, first mixed-table stage",
              lambda r: r["variant"] == "trap_mixed" and r["seed"] == seed and r["stage"] == "1")
    count("no-filter arm vs 3 rule bots",
          lambda r: r["variant"] in ("harder_nofilter", "rule_heavy_nofilter") and r["opponents"] == "rule")
    part = [r for r in rows if r["variant"] == "mixed_nofilter" and "+" in r["opponents"]]
    print(f"  no-filter arm on the mixed table: best single stage "
          f"{max(100 * int(r['win']) / int(r['games']) for r in part):.1f}% wins")
    part = [r for r in rows if r["variant"] == "same_table" and "+" in r["opponents"]]
    rates = [100 * int(r["win"]) / int(r["games"]) for r in part]
    print(f"  t20 control on the mixed table: {min(rates):.0f} to {max(rates):.0f}% wins per stage")
    part = [r for r in rows if r["variant"] == "threat_timeout" and r["opponents"] == "rule"]
    games = total(part, "games")
    print(f"  t17 vs 3 rule bots, per game: "
          f"{sum(float(r['reward_bomb_threat']) * int(r['games']) for r in part) / games / 0.2:.0f} "
          f"bombs near an opponent, "
          f"{sum(float(r['reward_kill']) * int(r['games']) for r in part) / games:.2f} kills")

    title("First training stage, against bots that never bomb")
    groups = defaultdict(list)
    for row in read("checks/idle_stage.csv"):
        if row["variant"] in ("danger_filter", "danger_only"):
            arm = {"danger_filter": "with the filter", "danger_only": "without, t13"}[row["variant"]]
            if row["variant"] == "danger_only" and row["run"] >= "20261209":
                arm = "without, 10-seed arm"
            groups[arm, int(row["steps_from"]), int(row["steps_to"])].append(row)
    for (arm, low, high), part in sorted(groups.items()):
        games = total(part, "games")
        crates = sum(float(r["crates_per_game"]) * int(r["games"]) for r in part) / games
        print(f"  {arm:21s} {low // 1000:4d}k to {high // 1000:4d}k steps, {len(part):2d} runs: "
              f"lost {total(part, 'loss')} of {games}, {crates:.2f} crates per game")

    title("Reward for surviving an own bomb, first 50,000 steps of the E2 runs")
    for variant in ("shaped", "shaped_explore", "shaped_explore_noisy25"):
        shares = [100 * int(r["paid_bombs"]) / int(r["games"])
                  for r in read("checks/survival_bonus.csv") if r["variant"] == variant]
        print(f"  {variant:22s} {min(shares):.1f} to {max(shares):.1f} paid bombs per 100 games")

    title("Size of the PPO updates")
    part = [r for r in rows if r["variant"] in ("crate02", "death3") and int(r["stage"]) >= 2]
    print(f"  curriculum runs, last two stages: KL {min(float(r['median_kl']) for r in part):.2f} to "
          f"{max(float(r['median_kl']) for r in part):.2f}, clip fraction "
          f"{min(float(r['median_clip_fraction']) for r in part):.2f} to "
          f"{max(float(r['median_clip_fraction']) for r in part):.2f}")
    updates = read("checks/training_updates.csv")
    small = [float(r["median_kl"]) for r in updates if r["learning_rate"] == "0.0001"]
    print(f"  the {len(small)} runs after the change: median KL {min(small):.4f} to {max(small):.4f}")
    print("  entropy at the end of the 5 runs with the first settings (maximum 1.79):",
          ", ".join(f"seed {r['seed']} {float(r['entropy_last']):.2f}" for r in updates if r["variant"] == "v0"))


def discounted(per_step, steps, ending):
    """Return of ``steps`` equal step rewards followed by one ending reward."""
    return per_step * (1 - GAMMA ** steps) / (1 - GAMMA) + ending * GAMMA ** steps


def endings():
    title("What each ending pays, plain and with gamma 0.99 (approximate: step rewards spread evenly)")
    rows = [r for r in read("checks/training_endings.csv") if r["opponents"] == "rule"]

    def logged(variant, ending):
        part = [r for r in rows if r["variant"] == variant and r["ending"] == ending]
        return sum(float(r["reward_total"]) * int(r["games"]) for r in part) / total(part, "games")

    farm = logged("threat_timeout", "timeout")
    hide = logged("timeout_only", "timeout")
    die = logged("timeout_only", "loss")
    print(f"  pilot: wait 800 steps -0.80 / {discounted(-0.001, 800, 0):.2f}; "
          f"die after 11 steps {-1 - 0.011:.2f} / {discounted(-0.001, 11, -1):.2f}")
    print(f"  idle stage: wait 800 steps -1.0 / {discounted(-1 / 800, 800, 0):.2f}")
    idle = next(r for r in read("checks/idle_stage.csv") if r["variant"] == "crate02" and r["seed"] == "0"
                and r["steps_from"] == "3500000")
    print(f"      seed 0, last 500,000 steps: {idle['crates_per_game']} crates, then dead at step "
          f"{idle['steps_per_game']}, {idle['reward_total']} per game in the log. Discounted, 3 crates and dead at 80:")
    for crates in ((15, 30, 50), (25, 45, 70), (65, 72, 78)):
        value = sum(0.2 * GAMMA ** step for step in crates) + discounted(-0.001, 80, -1)
        print(f"      crates at steps {crates}: {value:.2f}")
    print(f"  t17: farm to the timeout {farm:+.1f} / {discounted((farm + 3) / 800, 800, -3):+.1f}")
    print(f"  t18: hide to the timeout {hide:.2f} / {discounted((hide + 3) / 800, 800, -3):.2f}; "
          f"games that ended in death paid {die:.2f}")
    earned = die + 3  # what a game had collected when it ended in death, on average at step 350
    left = hide - earned
    print(f"  t18 seen from step 350: hide on {left:.2f} / "
          f"{discounted((left + 3) / 450, 450, -3):.2f}, die now -3.00")


def comparisons():
    title("Paired comparisons on the same 200 maps vs 3 rule bots (games only one side won)")
    won = {(r["variant"], r["model_seed"], r["seed"]): r["outcome"] == "win"
           for r in read("checks/tuning_games.csv")}
    maps = sorted({key[2] for key in won})
    for label, a, b in (("t20 harder / same table", "harder", "same_table"),
                        ("t22 no trap / trap, rule-heavy", "rule_heavy_notrap", "rule_heavy"),
                        ("t23 short / full recipe", "short_notrap", "rule_heavy_notrap")):
        pairs = []
        for seed in "01":
            only_a = sum(won[a, seed, m] and not won[b, seed, m] for m in maps)
            only_b = sum(won[b, seed, m] and not won[a, seed, m] for m in maps)
            pairs.append((only_a, only_b))
        both = [sum(pair[i] for pair in pairs) for i in (0, 1)]
        text = "; ".join(f"seed {s} {x} / {y} (p = {exact_test(x, y):.2g})" for s, (x, y) in enumerate(pairs))
        print(f"  {label}: {text}; both {both[0]} / {both[1]} (p = {exact_test(*both):.2g})")

    title("PPO against DQN, 3 rule bots")
    evals = [r for r in read("evals.csv") if r["arm"] == "filter" and r["phase"] == "4"
             and r["played_with"] == "cautious" and r["level"] == "rule"]
    ppo = [int(r["win"]) / 2 for r in evals]
    dqn = [wins([r for r in read(f"dqn/seed{s}/games.csv") if r["level"] == "rule"]) / 2 for s in range(10)]
    t, df, p = welch(ppo, dqn)
    print(f"  PPO {interval(ppo)}, DQN {interval(dqn)}, Welch t = {t:.1f}, df = {df:.1f}, p = {p:.1g}")

    title("Forgetting in phase 3: points lost vs 3 rule bots over each noisy10 stage (mean over seeds)")
    curves = {"PPO": [r for r in read("training_curves.csv") if r["arm"] == "filter" and r["phase"] == "3"],
              "DQN": [r for r in read("dqn/training_curves.csv") if r["phase"] == "d20"]}
    for name, rows in curves.items():
        seeds = defaultdict(list)
        for row in sorted(rows, key=lambda r: int(r["steps"])):
            seeds[row["seed"]].append(2 * int(row["win"]))
        mean = [stats.mean(values) for values in zip(*seeds.values())]
        drops = [mean[i - 1] - mean[i] for i in range(1, len(mean), 2)]
        print(f"  {name}: {', '.join(f'{d:.0f}' for d in drops)}; mean {stats.mean(drops):.1f}")


def early_runs():
    title("Before the filter")
    runs = {(r["variant"], r["model_seed"]): r for r in read("checks/early_evals.csv")}
    last = [r for (variant, _), r in runs.items() if variant == "crate02"]
    print("  curriculum runs, share of deaths by the agent's own bomb:",
          ", ".join(f"seed {r['model_seed']} {100 * int(r['self_kills']) / int(r['deaths']):.0f}%" for r in last))
    passive = runs["crate02_random", "4"]
    print(f"  an agent that never bombs (E2b crate02_random seed 4) lasts "
          f"{float(passive['mean_steps_vs_rule']):.0f} steps against 3 rule bots")


def trap_after_phase_2():
    title("Phase 2 (t19) models against 3 rule bots, trap on and off (same 200 maps)")
    trap_on = {r["seed"]: int(r["win"]) / 2 for r in read("evals.csv") if r["arm"] == "filter"
               and r["phase"] == "2" and r["trap"] == "True" and r["level"] == "rule"}
    games = defaultdict(list)
    for row in read("checks/t19_trap_off_games.csv"):
        games[row["model_seed"]].append(row)
    trap_off = {seed: 100 * wins(part) / len(part) for seed, part in games.items()}
    for label, rates in (("on ", trap_on), ("off", trap_off)):
        print(f"  trap {label}: mean {stats.mean(rates.values()):.2f}%, per seed "
              f"{', '.join(f'{rates[seed]:g}' for seed in sorted(rates))}")
    won = [row for row in read("checks/t19_trap_on_games.csv") if row["outcome"] == "win"]
    own = sum(int(row["kills"]) > 0 for row in won)
    print(f"  trap on, seeds 0 and 1: {own} of {len(won)} wins include an own kill ({100 * own / len(won):.0f}%)")


def t19_ablation():
    title("t19 with one change removed, 3 rule bots, 200 official maps (learned = at least 20% as trained)")
    games = defaultdict(list)
    for row in read("checks/t19_ablation_games.csv"):
        games[row["arm"], row["as_trained"], row["trap"]].append(row)
    for (arm, as_trained, trap), rows in games.items():
        rates = {}
        for seed in sorted({row["model_seed"] for row in rows}):
            part = [row for row in rows if row["model_seed"] == seed]
            rates[seed] = 100 * wins(part) / len(part)
        learned = f", {sum(r >= 20 for r in rates.values())} of {len(rates)} learned" if as_trained == "1" else ""
        print(f"  {arm:8s} trap {trap:3s} {'as trained' if learned else 'switched  '}: "
              f"{', '.join(f'seed {seed} {rate:g}%' for seed, rate in rates.items())}{learned}")
    for label, learned, seeds in (("the ten original t19 seeds", 9, 10), ("the control", 2, 2)):
        p = math.comb(seeds - learned + 4, 4) / math.comb(seeds + 4, 4)
        print(f"  0 of 4 against {label} ({learned} of {seeds}): p = {p:.2g} (one-sided Fisher test)")


if __name__ == "__main__":
    new_maps()
    final_games()
    random_moves()
    seed7()
    danger()
    random_bombs()
    training()
    endings()
    comparisons()
    early_runs()
    trap_after_phase_2()
    t19_ablation()
