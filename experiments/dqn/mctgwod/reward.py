"""Training-only MCTGWOD reward and diagnostics. No torch imports in workers."""

from collections import deque
from dataclasses import dataclass
from time import perf_counter_ns

import gymnasium as gym

from game.environment import AGENT_ID, Cell
from rl.dqn_envs import DQNEnvFactory

CAP = 20
SCALE = 0.05


def eligible(state):
    return (state["gate"]["state"] == "open" and state["outcome"] is None
            and not state["characters"][AGENT_ID]["dead"]
            and all(c["dead"] for c in state["characters"] if c["id"] != AGENT_ID))


def distance(state):
    """Shortest current walkable distance, capped at 20 (including unreachable).

    As in the engine's _is_walkable, four directions, only EMPTY destinations,
    no entering a bomb cell. The agent may leave its own bomb. Flames are
    hazardous but traversable. Buffs and characters do not obstruct movement.
    No waiting, forecasting, breaking crates or simulating future bomb expiry.
    """
    grid = state["grid"]
    height, width = len(grid), len(grid[0])
    me, gate = state["characters"][AGENT_ID], state["gate"]
    start = me["x"], me["y"]
    target = gate["x"], gate["y"]
    seen = {(b["x"], b["y"]) for b in state["bombs"]}
    seen.add(start)
    queue = deque([(*start, 0)])
    while queue:
        x, y, d = queue.popleft()
        if (x, y) == target:
            return d
        if d + 1 >= CAP:
            continue
        for u, v in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
            if (0 <= u < width and 0 <= v < height and grid[v][u] is Cell.EMPTY
                    and (u, v) not in seen):
                seen.add((u, v))
                queue.append((u, v, d+1))
    return CAP


def potential(state, terminated=False):
    if terminated or not eligible(state):
        return 0.0
    return -SCALE * distance(state)


class GateReward(gym.Wrapper):
    """Apply the discounted potential difference before replay insertion.

    A D22 timeout carries -1 and sets terminated. A pure time limit with
    truncated=True and terminated=False still bootstraps from the final
    observation, so it keeps its potential. Never use the reset observation.
    """

    def __init__(self, env, gamma, enabled=False):
        super().__init__(env)
        self.gamma = gamma
        self.enabled = enabled

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        state = self.unwrapped.state
        self.active = eligible(state)
        self.phi = potential(state) if self.enabled else 0.0
        return result

    def step(self, action):
        obs, base, terminated, truncated, info = self.env.step(action)
        state = self.unwrapped.state
        opened = state["gate"]["state"] == "open"
        active = not terminated and eligible(state)
        ns, after = 0, 0.0
        if self.enabled and active:
            start = perf_counter_ns()
            after = -SCALE * distance(state)
            ns = perf_counter_ns() - start
        shaping = self.gamma * after - self.phi
        # Diagnostics only. Observation and safety mask are passed through.
        info["gate_stats"] = (base, shaping, self.active, active, opened, ns)
        self.active, self.phi = active, after
        return obs, base + shaping, terminated, truncated, info


@dataclass(frozen=True)
class GateFactory:
    factory: DQNEnvFactory
    gamma: float
    enabled: bool = False

    def __call__(self):
        return GateReward(self.factory(), self.gamma, self.enabled)
