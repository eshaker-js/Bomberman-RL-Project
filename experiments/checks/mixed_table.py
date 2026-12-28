"""How often does a model win at a given table of three bots, before it is trained there?

    python experiments/checks/mixed_table.py --run runs/<t13 danger_filter run> \
        --table rule noisy10 noisy10 --games 120 --torch-seed 0

Moves are drawn from the policy, as in training. The default maps start at
8,000,000, which neither training plans nor evaluations start from.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rl.config import EnvConfig  # noqa: E402
from rl.evaluate_agent import BombermanGymEnv, PPOPolicy  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--table", nargs=3, default=["rule", "noisy10", "noisy10"])
    parser.add_argument("--games", type=int, default=120)
    parser.add_argument("--first-seed", type=int, default=8_000_000)
    parser.add_argument("--trap", action="store_true")
    parser.add_argument("--torch-seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(1)
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))["env"]
    mask = config.get("action_mask", "off")
    policy = PPOPolicy(args.run / "model.zip", False, mask, args.trap)
    env = BombermanGymEnv(args.table, EnvConfig(danger_obs=config["danger_obs"], action_mask=mask,
                                                trap_bomb=args.trap))
    torch.manual_seed(args.torch_seed)
    outcomes = Counter()
    for seed in range(args.first_seed, args.first_seed + args.games):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(policy.act(obs, env.state))
            done = terminated or truncated
        outcomes[env.state["outcome"] or "timeout"] += 1
    print(f"{' + '.join(args.table)}, trap {'on' if args.trap else 'off'}: "
          f"{outcomes['win']} wins of {args.games} ({100 * outcomes['win'] / args.games:.1f}%), "
          f"{dict(outcomes)}")


if __name__ == "__main__":
    main()
