"""Random moves without the filter: how often do they survive a bomb of their own that had a way out?

    python experiments/checks/random_bombs.py --out random_bombs.csv

The random row of the danger table in docs/CHECKS.md. Every step picks one of
the six actions, all equally likely. Bombs are counted as in danger_check.py:
the filter would allow the bomb, no other own bomb is down, and the player is
still alive 9 steps later (or has won). Three rule bots, one CSV row per seed
of the random moves.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.checks.danger_check import BOMB, hopeless  # noqa: E402
from rl.bomberman_env import BombermanGymEnv  # noqa: E402
from rl.config import EnvConfig  # noqa: E402
from rl.evaluate_agent import AGENT_ID  # noqa: E402
from rl.safety import action_mask  # noqa: E402
from rl.seeds import EVAL_SEEDS  # noqa: E402


def play(env, seed, rng):
    """One game. Returns how many bombs with a way out were placed, and how many were survived."""
    env.reset(seed=seed)
    placed, step, done = [], 0, False
    while not done:
        state = env.state
        mask = action_mask(state, AGENT_ID, "cautious", False)
        own_bomb = any(bomb["owner"] == AGENT_ID for bomb in state["bombs"])
        action = int(rng.integers(6))
        if action == BOMB and mask[BOMB] and not own_bomb and not hopeless(state, mask):
            placed.append(step)
        _, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        step += 1
    won = env.state["outcome"] == "win"
    return len(placed), sum(step - when > 9 or won for when in placed)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--first-map", type=int, default=EVAL_SEEDS.start)
    parser.add_argument("--noise-seeds", type=int, nargs="+", default=list(range(10)),
                        help="seeds of the random moves")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    env = BombermanGymEnv("rule", EnvConfig())
    rows = []
    for noise_seed in args.noise_seeds:
        rng = np.random.default_rng(noise_seed)
        games = [play(env, args.first_map + i, rng) for i in range(args.games)]
        rows.append({"first_map": args.first_map, "games": args.games, "noise_seed": noise_seed,
                     "escapable_bombs": sum(bombs for bombs, _ in games),
                     "escaped": sum(survived for _, survived in games)})
        print(rows[-1], flush=True)
    env.close()
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    bombs, survived = (sum(row[key] for row in rows) for key in ("escapable_bombs", "escaped"))
    print(f"alive after {survived} of {bombs} bombs ({100 * survived / max(1, bombs):.2f}%)")


if __name__ == "__main__":
    main()
