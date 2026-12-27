"""What did the networks learn about danger? Ask them for their first choice before the filter acts.

    python experiments/checks/danger_check.py --filter-run runs/ppo_final/filter/seed0 \
        --nofilter-run runs/ppo_final/nofilter/seed0 --player filter --test-filter on --games 30 --out danger.csv

One network plays (``--player``), against three rule bots on the evaluation
maps, always with its most likely action. On every step where the cautious
filter blocks something, both networks are asked about the same position.

--test-filter on     the player only gets the actions the filter allows
--test-filter off    no filter
--test-filter bomb   only the BOMB action is filtered
--test-filter moves  only the moves and WAIT are filtered

One row per game:
positions            steps where the filter blocks at least one action
filter_blocked       of these, the filter-trained network's first choice is blocked
nofilter_blocked     the same for the network trained without the filter
random_blocked       expected number for a random choice (blocked actions / 6, summed)
escapable_bombs      bombs the player placed that the filter would allow, with no other own bomb down
escaped              of these, the player was still alive 9 steps later (or had won)
last_bomb_blocked    the last action was a bomb the filter would have blocked
killed_on_last_step  the player died and killed an opponent on the same step
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rl.bomberman_env import BombermanGymEnv  # noqa: E402
from rl.config import EnvConfig  # noqa: E402
from rl.evaluate_agent import AGENT_ID, load_ppo_model  # noqa: E402
from rl.safety import _safe_steps, action_mask, bombs_from_state, plan_bombs  # noqa: E402
from rl.seeds import EVAL_SEEDS  # noqa: E402

BOMB = 5
FIELDS = ("model_seed", "player", "test_filter", "seed", "outcome", "steps", "kills", "self_kill",
          "positions", "filter_blocked", "nofilter_blocked", "random_blocked", "escapable_bombs",
          "escaped", "last_bomb_blocked", "killed_on_last_step")


def probabilities(policy, obs):
    """The network's own action probabilities, without the filter."""
    with torch.no_grad():
        tensor, _ = policy.obs_to_tensor(obs)
        return policy.get_distribution(tensor).distribution.probs[0].numpy()


def allowed_actions(mask, test_filter):
    allowed = np.ones(6, bool)
    if test_filter in ("on", "bomb"):
        allowed[BOMB] = mask[BOMB]
    if test_filter in ("on", "moves"):
        allowed[:BOMB] = mask[:BOMB]
    return allowed


def play(env, nets, player, test_filter, seed):
    obs, _ = env.reset(seed=seed)
    row = dict.fromkeys(FIELDS[6:], 0)
    step, done, bombs = 0, False, []
    while not done:
        state = env.state
        mask = action_mask(state, AGENT_ID, "cautious", False)
        # When every action is deadly the filter allows all of them, so a full
        # mask never counts as a position.
        blocking = not mask.all()
        first = {}
        for name, net in nets.items():
            if blocking or name == player:
                first[name] = probabilities(net, obs)
        if blocking:
            row["positions"] += 1
            row["filter_blocked"] += int(not mask[first["filter"].argmax()])
            row["nofilter_blocked"] += int(not mask[first["nofilter"].argmax()])
            row["random_blocked"] += (~mask).sum() / 6
        action = int(np.where(allowed_actions(mask, test_filter), first[player], -1).argmax())
        own_bomb = any(bomb["owner"] == AGENT_ID for bomb in state["bombs"])
        # A full mask can also mean that nothing is safe any more. A bomb placed
        # then had no way out, so it doesn't count as escapable.
        if action == BOMB and mask[BOMB] and not own_bomb and not hopeless(state, mask):
            bombs.append(step)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        step += 1
        deaths = [e for e in env.state["events"] if e["type"] == "death"]
        died = [e for e in deaths if e["character"] == AGENT_ID]
        killed = [e for e in deaths if e["character"] != AGENT_ID and AGENT_ID in e["killed_by"]]
        row["kills"] += len(killed)
        if died:
            row["self_kill"] = int(AGENT_ID in died[0]["killed_by"])
            row["killed_on_last_step"] = int(bool(killed))
    outcome = env.state["outcome"] or "timeout"
    row["last_bomb_blocked"] = int(action == BOMB and not mask[BOMB])
    row["escapable_bombs"] = len(bombs)
    row["escaped"] = sum(step - placed > 9 or outcome == "win" for placed in bombs)
    row["random_blocked"] = round(float(row["random_blocked"]), 3)
    return {"seed": seed, "outcome": outcome, "steps": step, **row}


def hopeless(state, mask):
    """True if no move or wait is safe any more, not even from the bombs already on the board."""
    if not mask.all():
        return False
    rules, me = state["rules"], state["characters"][AGENT_ID]
    plan = plan_bombs(state["grid"], bombs_from_state(state), rules["blast_range"])
    burning = {(f["x"], f["y"]): f["ticks_left"] for f in state["flames"]}
    return not _safe_steps(state["grid"], (me["x"], me["y"]), plan, rules["flame_ticks"], burning)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--filter-run", type=Path, required=True)
    parser.add_argument("--nofilter-run", type=Path, required=True)
    parser.add_argument("--player", choices=("filter", "nofilter"), required=True)
    parser.add_argument("--test-filter", choices=("on", "off", "bomb", "moves"), required=True)
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    nets = {"filter": load_ppo_model(args.filter_run / "model.zip").policy,
            "nofilter": load_ppo_model(args.nofilter_run / "model.zip").policy}
    env = BombermanGymEnv("rule", EnvConfig(danger_obs=True))
    rows = []
    for seed in range(EVAL_SEEDS.start, EVAL_SEEDS.start + args.games):
        rows.append({"model_seed": args.filter_run.name.replace("seed", ""), "player": args.player,
                     "test_filter": args.test_filter,
                     **play(env, nets, args.player, args.test_filter, seed)})
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    total = {key: sum(row[key] for row in rows) for key in FIELDS[6:]}
    share = 100 / max(1, total["positions"])
    print(f"{args.filter_run.name} {args.player} plays, filter {args.test_filter}: "
          f"{sum(r['outcome'] == 'win' for r in rows)} wins of {len(rows)}; first choice blocked: "
          f"filter-trained {share * total['filter_blocked']:.1f}%, "
          f"trained without {share * total['nofilter_blocked']:.1f}%, "
          f"random {share * total['random_blocked']:.1f}%; "
          f"escaped {total['escaped']} of {total['escapable_bombs']} bombs")


if __name__ == "__main__":
    main()
