"""Random moves with the safety filter: how far does the filter get without a trained agent?

    python experiments/checks/random_moves.py --levels random rule --games 200 --out random_moves.csv

Every step picks one of the actions the cautious filter allows, all equally
likely. Nothing is learned. The maps are the ones of ``rl.eval_protocol``.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rl.config import EnvConfig  # noqa: E402
from rl.evaluate_agent import AGENT_ID, BombermanGymEnv, evaluate_seeds  # noqa: E402
from rl.safety import action_mask  # noqa: E402
from rl.seeds import EVAL_SEEDS  # noqa: E402

LEVELS = ("random", "noisy50", "noisy25", "noisy10", "rule")
FIELDS = ("level", "seed", "outcome", "steps", "self_kill", "kills", "crates", "death_cause")


class RandomMoves:
    def __init__(self, noise_seed, mode):
        self.rng = np.random.default_rng(noise_seed)
        self.mode = mode

    def reset(self):
        pass

    def act(self, obs, state):
        allowed = action_mask(state, AGENT_ID, self.mode, False)
        return int(self.rng.choice(np.flatnonzero(allowed)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", nargs="+", default=list(LEVELS), choices=LEVELS)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--noise-seed", type=int, default=0,
                        help="seed of the random moves, restarted for every level")
    parser.add_argument("--filter", default="cautious", choices=("cautious", "off"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    first = EVAL_SEEDS.start + args.seed_offset
    rows = []
    for level in args.levels:
        games = []
        env = BombermanGymEnv(level, EnvConfig())
        evaluate_seeds(env, RandomMoves(args.noise_seed, args.filter),
                       range(first, first + args.games), games)
        env.close()
        rows += [{**game, "level": level} for game in games]
        wins = sum(game["outcome"] == "win" for game in games)
        print(f"{level:8s} {wins} wins of {len(games)} ({100 * wins / len(games):.1f}%)", flush=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
