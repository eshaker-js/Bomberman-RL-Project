"""Why does a PPO agent time out? Replay its games and look at the end of each one.

    python experiments/checks/stuck_games.py --run runs/ppo_final/filter/seed7 --level random --out seed7.csv

--moves top                  the most likely action, as in the official evaluation
--moves sampled              an action drawn from the policy
--moves sampled_after_kills  the most likely action until all bots are dead, then drawn

Each row says when the last bot died, when the gate was opened, and how many
cells the agent used in the last 200 steps. 1 cell means it stood still.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rl.config import EnvConfig  # noqa: E402
from rl.evaluate_agent import AGENT_ID, BombermanGymEnv, PPOPolicy  # noqa: E402
from rl.seeds import EVAL_SEEDS  # noqa: E402

FIELDS = ("moves", "level", "seed", "outcome", "steps", "bots_dead_step", "gate_open_step",
          "cells_last_200")


def play(env, policy, seed, moves):
    obs, _ = env.reset(seed=seed)
    done, step, bots_dead, gate_open, cells = False, 0, "", "", []
    while not done:
        if moves == "sampled_after_kills":
            policy.deterministic = not env.state["all_npcs_dead"]
        obs, _, terminated, truncated, _ = env.step(policy.act(obs, env.state))
        done = terminated or truncated
        step += 1
        state = env.state
        me = state["characters"][AGENT_ID]
        cells.append((me["x"], me["y"]))
        if bots_dead == "" and state["all_npcs_dead"]:
            bots_dead = step
        if gate_open == "" and state["gate"]["state"] == "open":
            gate_open = step
    return {"seed": seed, "outcome": state["outcome"] or "timeout", "steps": step,
            "bots_dead_step": bots_dead, "gate_open_step": gate_open,
            "cells_last_200": len(set(cells[-200:]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--level", default="random")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--moves", default="top",
                        choices=("top", "sampled", "sampled_after_kills"))
    parser.add_argument("--torch-seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.torch_seed)
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))["env"]
    mask = config.get("action_mask", "off")
    policy = PPOPolicy(args.run / "model.zip", args.moves != "sampled", mask, False)
    env = BombermanGymEnv(args.level, EnvConfig(danger_obs=config["danger_obs"], action_mask=mask))
    rows = []
    for seed in range(EVAL_SEEDS.start, EVAL_SEEDS.start + args.games):
        rows.append({"moves": args.moves, "level": args.level, **play(env, policy, seed, args.moves)})
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    late = [row for row in rows if row["outcome"] == "timeout"]
    print(f"{args.moves} vs {args.level}: {sum(r['outcome'] == 'win' for r in rows)} wins of {len(rows)}, "
          f"{len(late)} timeouts (all bots dead in {sum(r['bots_dead_step'] != '' for r in late)}, "
          f"gate open in {sum(r['gate_open_step'] != '' for r in late)}, "
          f"standing still in {sum(r['cells_last_200'] == 1 for r in late)})")


if __name__ == "__main__":
    main()
