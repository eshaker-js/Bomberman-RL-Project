"""The agent spectator's game: a trained PPO agent against three bots. Pure: no pygame.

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

torch and stable-baselines3 are only loaded by ``load_agent``, so the human
modes of the window start without them.
"""

from dataclasses import dataclass
from pathlib import Path

from game.environment import AGENT_ID
from rl.bomberman_env import BombermanGymEnv, is_table, table_seats
from rl.config import EnvConfig

MODE_SPECTATOR = "spectator"


@dataclass
class Agent:
    """A loaded agent and the settings it plays with (read from its run folder)."""

    run: Path
    policy: object  # rl.evaluate_agent.PPOPolicy: reset() and act(obs, state)
    danger_obs: bool
    action_mask: str
    trap_bomb: bool


def load_agent(run_dir) -> Agent:
    """Load the PPO agent of a run folder (the folder ``rl.evaluate_agent --run`` takes).

    ``ValueError`` for a folder without ``model.zip`` or with a tabular
    agent, and when the model and ``config.json`` disagree on the danger map.
    """
    from rl.evaluate_agent import (PPOPolicy, check_observation, detect_kind,
                                   run_settings, run_trap_bomb)
    run = Path(run_dir)
    if not run.is_dir():
        raise ValueError(f"{run} is not a folder")
    try:
        kind = detect_kind(run)
    except FileNotFoundError as error:
        raise ValueError(str(error)) from None
    if kind != "ppo":
        raise ValueError(f"{run} holds a {kind} agent; the spectator plays PPO agents only")
    trained = run_settings(run)
    trap = run_trap_bomb(run)
    policy = PPOPolicy(run / "model.zip", action_mask=trained["action_mask"], trap_bomb=trap)
    check_observation(policy.model, trained["danger_obs"], run / "model.zip")
    return Agent(run, policy, trained["danger_obs"], trained["action_mask"], trap)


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

    def label(self, character_id: int) -> str:
        """Short name for a character's card."""
        if character_id == AGENT_ID:
            return "AGENT"
        return f"BOT {character_id} {self.names[character_id].upper()}"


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
