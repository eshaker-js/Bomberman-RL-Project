"""The agent spectator's game: a trained PPO or DQN agent against three bots. Pure: no pygame.

A spectator game is exactly the game ``rl.evaluate_agent`` plays on the same
seed. It uses the same ``BombermanGymEnv`` (opponents, ``max_steps``, the
danger map when the run trained with it) and the same loop as
``evaluate_seeds``: ``policy.act(obs, state)`` with the state before the
step, then ``env.step``. The agent plays as it trained (``run_settings``,
``run_trap_bomb``) and deterministically, like every report eval. So seed
``s`` here is move for move the game the evaluator plays on seed ``s``.

A game that reaches ``max_steps`` with no outcome is a timeout, as in the
evaluation. The engine has no step limit of its own, so the session keeps
the result: ``result`` is the engine's outcome or ``"timeout"``.

The session has the shape of ``ui.session.GameSession`` (``prev``, ``cur``,
``over``, ``advance``, ``restart``, ``label``, ``seed``), so the scene and the
panel draw it the same way.

A DQN agent (a ``rl.train_dqn`` run folder with ``model.pt``, Task 30)
plays through ``rl.dqn.load_dqn_policy``, the same greedy policy
``rl.eval_protocol`` evaluates it with, so the seed-for-seed match with the
evaluator holds for DQN too.

torch and stable-baselines3 are only loaded by ``load_agent``, so the human
modes of the window start without them.
"""

from dataclasses import dataclass
from typing import NamedTuple
from pathlib import Path

from game.environment import AGENT_ID, Action
from rl.bomberman_env import BombermanGymEnv, is_table, table_seats
from rl.config import EnvConfig
from rl.danger import BOMB_ESCAPE, DANGER_SOON, danger_planes
from rl.safety import action_mask

MODE_SPECTATOR = "spectator"
ACTION_NAMES = tuple(action.name for action in Action)  # index -> "UP", ..., "BOMB"


@dataclass
class Agent:
    """A loaded agent and the settings it plays with (read from its run folder)."""

    run: Path
    policy: object  # PPOPolicy or rl.dqn.DQNPolicy: reset() and act(obs, state)
    danger_obs: bool
    action_mask: str
    trap_bomb: bool
    # "PPO", "MaskablePPO", "DQN" or "DoubleDQN" (Task 30); "" for a stand-in policy.
    algorithm: str = ""

    @property
    def short_name(self) -> str:
        """``"PPO"`` or ``"DQN"`` for the screen (``""`` when unknown)."""
        if self.algorithm.endswith("PPO"):
            return "PPO"
        if self.algorithm.endswith("DQN"):
            return "DQN"
        return self.algorithm.upper()


def load_agent(run_dir) -> Agent:
    """Load the PPO or DQN agent of a run folder (the folder ``rl.evaluate_agent --run`` takes).

    PPO: ``model.zip``; DQN (Task 30): ``model.pt``, loaded exactly as
    ``rl.eval_protocol`` loads it. Both play with the danger map, filter and
    trap the run trained with. ``ValueError`` for a folder with neither model
    or with a tabular agent, and when the model and ``config.json`` disagree
    on the danger map.
    """
    from rl.evaluate_agent import (PPOPolicy, check_observation, detect_kind, is_maskable,
                                   run_settings, run_trap_bomb)
    run = Path(run_dir)
    if not run.is_dir():
        raise ValueError(f"{run} is not a folder")
    try:
        kind = detect_kind(run)
    except FileNotFoundError as error:
        raise ValueError(str(error)) from None
    if kind not in ("ppo", "dqn"):
        raise ValueError(f"{run} holds a {kind} agent; the spectator plays PPO and DQN agents only")
    trained = run_settings(run)
    trap = run_trap_bomb(run)
    if kind == "dqn":
        from rl.dqn import load_dqn_policy  # only needed for DQN runs
        path = run / "model.pt"
        policy = load_dqn_policy(path, trained["action_mask"], trap)
        algorithm = policy.algorithm
    else:
        path = run / "model.zip"
        policy = PPOPolicy(path, action_mask=trained["action_mask"], trap_bomb=trap)
        algorithm = "MaskablePPO" if is_maskable(policy.model) else "PPO"
    check_observation(policy.model, trained["danger_obs"], path)
    return Agent(run, policy, trained["danger_obs"], trained["action_mask"], trap, algorithm)


def opponent_names(opponents, seed: int) -> dict:
    """``{npc_id: level name}`` of the bots in a game on ``seed``.

    A ladder level fills every seat; a mixed table's bots sit where
    ``table_seats`` puts them for this seed, and an empty seat is ``"WAIT"``.
    """
    if is_table(opponents):
        seats = table_seats(seed, len(opponents))
        names = {npc_id: "wait" for npc_id in (1, 2, 3)}
        names.update(dict(zip(seats, opponents)))
        return names
    return {npc_id: opponents for npc_id in (1, 2, 3)}


class Overlay(NamedTuple):
    """What the D key shows (Task 20 stage 3): what the agent sees and may do now.

    All of it is about ``cur``, the state the agent chooses its next action
    from, and is computed with the same functions as its observation and
    its filter (``rl.danger.danger_planes``, ``rl.safety.action_mask``).

    - ``danger``: ``{(x, y): level}`` for every cell a known blast will
      reach, the danger map's first plane: 1.0 burns on the next action,
      0.25 in four actions.
    - ``bomb_escape``: the danger map's second plane, a bomb dropped now
      would still leave a way out.
    - ``blocked``: names of the actions the safety filter forbids now
      (``()`` when it allows all), or ``None`` for an agent without a filter.
    - ``forced_bomb``: the trap (Task 16) forces BOMB now.
    - ``agent``: the agent's cell, ``None`` once it is dead.
    - ``last``: name of the action the agent took on the latest tick.
    """

    danger: dict
    bomb_escape: bool
    blocked: tuple | None
    forced_bomb: bool
    agent: tuple | None
    last: str | None


class SpectatorSession:
    """One spectator game: the agent (character 0) against ``opponents``, on ``seed``.

    ``opponents`` is a ladder level (``"rule"``, ``"noisy10"``, ...) or a
    mixed table such as ``["rule", "noisy10", "noisy10"]``.
    """

    mode = MODE_SPECTATOR

    def __init__(self, agent: Agent, opponents, seed: int,
                 max_steps: int | None = None) -> None:
        self.agent = agent
        self.opponents = opponents
        self.max_steps = max_steps if max_steps is not None else EnvConfig().max_steps
        self.env = BombermanGymEnv(opponents, EnvConfig(max_steps=self.max_steps,
                                                        danger_obs=agent.danger_obs))
        self.seed = seed
        self.restart()

    def restart(self) -> None:
        """Play the same game again from the start: same seed, same crates, same bots."""
        self.obs, _ = self.env.reset(seed=self.seed)
        self.agent.policy.reset()
        self.names = opponent_names(self.opponents, self.seed)
        self.prev = self.env.state
        self.cur = self.env.state
        self.timed_out = False
        self.last_action: int | None = None

    def new_game(self, seed: int) -> None:
        """Start a different game, on ``seed``."""
        self.seed = seed
        self.restart()

    @property
    def over(self) -> bool:
        return self.cur["outcome"] is not None or self.timed_out

    @property
    def result(self) -> str | None:
        """``"win"``, ``"loss"``, ``"draw"``, ``"timeout"``, or ``None`` while it runs."""
        if self.cur["outcome"] is not None:
            return self.cur["outcome"]
        return "timeout" if self.timed_out else None

    def advance(self, _human_action=None) -> dict:
        """One tick: the agent chooses from the current state, then the env steps.

        The argument is ignored; it is there so the screen can call this
        like ``GameSession.advance``. Nobody controls the agent.
        """
        if self.over:
            return self.cur
        state = self.env.state
        action = self.agent.policy.act(self.obs, state)
        self.obs, _, terminated, truncated, info = self.env.step(action)
        self.last_action = action
        self.prev = state
        self.cur = self.env.state
        # A timeout: the step limit, or (with reward.timeout) a terminated
        # last step with no outcome. Evaluation counts both as a timeout.
        if (truncated or terminated) and info["outcome"] is None:
            self.timed_out = True
        return self.cur

    def overlay(self) -> Overlay:
        """The agent's danger map and filter for ``cur`` (see ``Overlay``)."""
        state = self.cur
        me = state["characters"][AGENT_ID]
        last = None if self.last_action is None else ACTION_NAMES[self.last_action]
        if me["dead"] or self.over:
            return Overlay({}, False, None if self.agent.action_mask == "off" else (),
                           False, None if me["dead"] else (me["x"], me["y"]), last)
        planes = danger_planes(state, AGENT_ID)
        danger = {(int(x), int(y)): float(planes[DANGER_SOON, y, x])
                  for y, x in zip(*planes[DANGER_SOON].nonzero())}
        bomb_escape = bool(planes[BOMB_ESCAPE].any())
        if self.agent.action_mask == "off":
            blocked, forced = None, False
        else:
            mask = action_mask(state, AGENT_ID, self.agent.action_mask, self.agent.trap_bomb)
            blocked = tuple(name for name, ok in zip(ACTION_NAMES, mask) if not ok)
            forced = self.agent.trap_bomb and mask.sum() == 1 \
                and bool(mask[ACTION_NAMES.index("BOMB")])
        return Overlay(danger, bomb_escape, blocked, forced, (me["x"], me["y"]), last)

    def label(self, character_id: int) -> str:
        """Short name for a character's card: ``"PPO AGENT"`` / ``"DQN AGENT"`` for a loaded agent."""
        if character_id == AGENT_ID:
            name = self.agent.short_name
            return f"{name} AGENT" if name else "AGENT"
        return f"BOT {character_id} {self.names[character_id].upper()}"


class CompareSession:
    """Two agents on the same game (Task 30): same seed, same opponents, same bots.

    Each side is an ordinary ``SpectatorSession``, so each side is exactly
    the game the evaluator plays for that agent on ``seed``. Both start from
    the same map, crates and bot seeds; they stay identical until the agents
    act differently. ``advance`` moves every side that is still running by
    one tick, so the two games share one clock. The compare game is over
    when both sides are.
    """

    mode = MODE_SPECTATOR

    def __init__(self, agents, opponents, seed: int, max_steps: int | None = None) -> None:
        if len(agents) != 2:
            raise ValueError(f"a compare game needs exactly 2 agents, got {len(agents)}")
        self.opponents = opponents
        self.sides = [SpectatorSession(agent, opponents, seed, max_steps) for agent in agents]

    @property
    def seed(self) -> int:
        return self.sides[0].seed

    @property
    def agents(self) -> list:
        return [side.agent for side in self.sides]

    @property
    def over(self) -> bool:
        return all(side.over for side in self.sides)

    @property
    def results(self) -> list:
        """Each side's ``result`` (``None`` while that side runs)."""
        return [side.result for side in self.sides]

    def restart(self) -> None:
        """Both games again from the start, on the same seed."""
        for side in self.sides:
            side.restart()

    def new_game(self, seed: int) -> None:
        for side in self.sides:
            side.new_game(seed)

    def advance(self) -> list:
        """One tick on every side that is still running; return which sides moved."""
        moved = []
        for side in self.sides:
            moved.append(not side.over)
            side.advance()
        return moved


class Score:
    """Results of the games watched in one sitting, for the panel.

    Counts each finished game once, by ``SpectatorSession.result``.
    """

    RESULTS = ("win", "loss", "draw", "timeout")

    def __init__(self) -> None:
        self.counts = dict.fromkeys(self.RESULTS, 0)

    def record(self, result: str) -> None:
        if result not in self.counts:
            raise ValueError(f"unknown result {result!r}")
        self.counts[result] += 1

    @property
    def games(self) -> int:
        return sum(self.counts.values())

    def text(self) -> str:
        """Line for the screen, for example ``"WIN 7  LOSS 1  DRAW 0  TIMEOUT 0"``."""
        c = self.counts
        return f"WIN {c['win']}  LOSS {c['loss']}  DRAW {c['draw']}  TIMEOUT {c['timeout']}"
