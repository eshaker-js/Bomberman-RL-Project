"""Gymnasium wrapper of the full game for the RL agent (character 0).

The wrapper builds a ``BombermanEnv`` with the real game's rules
(``GAME_RULES``, random crates) and never changes the engine: it only reads
``get_state()`` and passes actions to ``step``.

Opponents (``opponents=``):

- a ladder level name from ``agents.noisy_bot.LADDER`` (``"random"``,
  ``"noisy50"``, ...): three fresh bots of that level play NPCs 1-3;
- ``"idle"`` (Task 11), a training-only opponent from
  ``agents.idle_bot.TRAINING_ONLY_OPPONENTS``: three bots that always WAIT.
  It is not a ladder level, so the evaluation protocol never plays it;
- a list of 1-3 controllers, any object with ``reset(seed)`` and
  ``act(state, me)`` (ladder bots now, frozen agents later): they play
  NPCs 1, 2, 3 in list order. The engine always has three NPCs, so **an NPC
  without a controller always WAITs**: it stays alive until a blast kills
  it, and the gate only opens once it is dead;
- a mixed table (Task 16): a list of 1-3 ladder level names, for example
  ``["rule", "noisy10", "noisy10"]``: one fresh bot per name. Each episode
  the bots take random NPC seats, drawn from the episode seed (``table_seats``),
  so no bot always starts in the same corner; a seat without a bot WAITs as
  above;
- ``None`` or ``[]``: single-player. The gate never opens without NPCs, so a
  single-player episode can only end in death (``"loss"``) or truncation.

Seeding: ``reset(seed=s)`` uses ``s`` directly as the engine seed, so it
gives the same crate layout and bot seeds as ``agents.match.play_game(...,
seed=s)``. ``reset()`` without a seed draws the next episode seed from the
wrapper's ``np_random`` (seeded by the last explicit seed).

Each ``step``: the NPC controllers choose from the state *before* the step
(like ``play_game``), the engine resolves one action for everyone, and the
reward is computed from the new state only (``step_reward``). ``terminated``
is True once the engine has an outcome; ``truncated`` is True at
``max_steps`` engine steps unless the episode terminated on that step.
With ``reward.timeout`` set (Task 15) that last step instead pays the
timeout penalty and is ``terminated``: the game really ends there, as a
loss would. ``info["outcome"]`` stays ``None``, so evaluation still counts
it as a timeout.
"""

import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agents.idle_bot import TRAINING_ONLY_OPPONENTS
from agents.match import bot_seed
from agents.noisy_bot import LADDER, make_bot
from agents.rule_bot import blast_cells
from game.environment import AGENT_ID, GAME_RULES, NPC_IDS, Action, BombermanEnv
from rl.config import EnvConfig, RewardConfig
from rl.danger import N_DANGER_CHANNELS, danger_planes
from rl.safety import action_mask, check_mask_mode, check_trap_bomb
from rl.observation import OBS_SHAPE, encode_observation

# Discrete action index -> engine action, in the order of the Action enum:
# 0 UP, 1 DOWN, 2 LEFT, 3 RIGHT, 4 WAIT, 5 BOMB.
ACTIONS = tuple(Action)
MOVE_ACTIONS = frozenset({Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT})

# The Task 10 terms come last, so the sum of the v0 terms keeps its order
# (with both at 0.0 every total is bit-identical to before they existed).
REWARD_TERMS = ("outcome", "kill", "crate", "per_step", "bump", "buff",
                "wait", "bomb_survived")
# The Task 15 terms come after those, and only when their config switches
# them on (``reward_terms``): with both off every step's terms, every total
# and every ``progress.csv`` column are exactly as before they existed.
TASK15_TERMS = ("timeout", "bomb_threat")
_SEED_BOUND = 2**31 - 1
# Every opponent name training accepts (Task 11): the ladder levels, then the
# training-only opponents. Evaluation accepts ladder levels only.
TRAINING_OPPONENTS = (*LADDER, *TRAINING_ONLY_OPPONENTS)


def is_table(opponents) -> bool:
    """Whether ``opponents`` is a mixed table (Task 16): a non-empty list or tuple of names."""
    return (isinstance(opponents, (list, tuple)) and len(opponents) > 0
            and all(isinstance(name, str) for name in opponents))


def check_table(opponents) -> None:
    """``ValueError`` unless the mixed table ``opponents`` has 1-3 ladder level names.

    Training-only opponents (``"idle"``) can't sit at a mixed table.
    """
    if not 1 <= len(opponents) <= len(NPC_IDS):
        raise ValueError(f"a mixed table has 1 to {len(NPC_IDS)} bots, got {len(opponents)}")
    unknown = [name for name in opponents if name not in LADDER]
    if unknown:
        raise ValueError(f"unknown bots {unknown} in the table {list(opponents)}; "
                         f"choose ladder levels {list(LADDER)}")


def opponents_name(opponents) -> str:
    """A short name for folders and logs: the level, or a table's levels joined by ``+``."""
    if isinstance(opponents, str):
        return opponents
    return "+".join(opponents)


def table_seats(episode_seed: int, count: int) -> list:
    """The NPC seats of a mixed table's ``count`` bots in one episode, in table order.

    Drawn from its own ``random.Random`` seeded by a string of the episode
    seed (hashed with SHA-512, so the same on every run and machine), so the
    bots' and the engine's random numbers are untouched.
    """
    return random.Random(f"seats:{int(episode_seed)}").sample(NPC_IDS, count)


def resolve_opponents(opponents) -> tuple[bool, dict]:
    """``(with_npcs, {npc_id: controller})`` for an ``opponents`` argument.

    A mixed table's bots get NPCs 1, 2, ... in table order here; the env
    moves them to the episode's seats on every reset.
    """
    if opponents is None:
        return False, {}
    if is_table(opponents):
        check_table(opponents)
        return True, {npc_id: make_bot(name) for npc_id, name in zip(NPC_IDS, opponents)}
    if isinstance(opponents, str):
        if opponents in TRAINING_ONLY_OPPONENTS:
            factory = TRAINING_ONLY_OPPONENTS[opponents]
            return True, {npc_id: factory() for npc_id in NPC_IDS}
        if opponents not in LADDER:
            raise ValueError(f"unknown opponents {opponents!r}; choose a ladder level "
                             f"{list(LADDER)} or a training-only opponent "
                             f"{list(TRAINING_ONLY_OPPONENTS)}")
        return True, {npc_id: make_bot(opponents) for npc_id in NPC_IDS}
    controllers = list(opponents)
    if not controllers:
        return False, {}
    if len(controllers) > len(NPC_IDS):
        raise ValueError(f"at most {len(NPC_IDS)} NPC controllers, got {len(controllers)}")
    for controller in controllers:
        if not (callable(getattr(controller, "reset", None))
                and callable(getattr(controller, "act", None))):
            raise TypeError(f"{controller!r} needs reset(seed) and act(state, me)")
    return True, dict(zip(NPC_IDS, controllers))


def reward_terms(cfg: RewardConfig) -> tuple:
    """The terms a step's reward is split into under ``cfg``, in order.

    ``REWARD_TERMS``, then ``timeout`` when ``cfg.timeout`` is set and
    ``bomb_threat`` when ``cfg.bomb_threat`` is not 0.0 (Task 15).
    """
    extra = []
    if cfg.timeout is not None:
        extra.append("timeout")
    if cfg.bomb_threat != 0.0:
        extra.append("bomb_threat")
    return (*REWARD_TERMS, *extra)


def step_reward(prev: dict, state: dict, action: Action, me: int,
                cfg: RewardConfig) -> tuple[float, dict]:
    """Reward of one step for character ``me``, and its terms (v0).

    Uses only the step's ``events``, ``outcome`` and the positions before and
    after the step:

    - ``outcome``: ``win`` / ``loss`` / ``draw`` on the step it is decided
      (a death by my own bomb is simply a loss);
    - ``kill``: per ``death`` event of another character with ``me`` in
      ``killed_by`` (lingering flames credit their blast's owners);
    - ``crate``: per ``block_destroyed`` event with ``me`` in ``destroyed_by``
      (a crate several blasts reached credits every owner in full);
    - ``per_step``: every step;
    - ``bump``: a move action after which my position is unchanged (wall,
      crate, bomb). A refused bomb is not a bump.
    - ``buff``: per ``buff_picked`` event of ``me`` that raised my level
      (a pickup at the max level earns nothing).
    - ``wait`` (Task 10, 0.0 by default): the action was ``WAIT``, or a
      ``BOMB`` the engine refused (no bomb left, or a bomb already on my
      cell), which also leaves me standing still (``bomb_refused``).
    - ``bomb_survived`` (Task 10, 0.0 by default): per own bomb that
      exploded and broke at least one crate, while I am alive after the
      step. Counted as ``min(exploded, crates)``: ``exploded`` = my bombs in
      ``prev["bombs"]`` and not in ``state["bombs"]`` (matched by cell; in a
      step a bomb leaves the list only by exploding, by its fuse or a chain
      reaction), ``crates`` = this step's ``block_destroyed`` events with
      ``me`` in ``destroyed_by``. The events don't say which bomb broke
      which crate, so this is exact when one of my bombs explodes. With two
      or more (extra-bomb buff) it is a known approximation: one bomb
      breaking 2 crates and another breaking none pays twice (one too many);
      two bombs that both reach the same single crate pay once (one too
      few). It never pays more often than crates were broken (at most 18 per
      game). A bomb placed and set off on the same step is not in ``prev``
      and is never counted, but its placer stands on its burning cell and
      dies, so it would pay nothing anyway.
    - ``bomb_threat`` (Task 15, only when ``cfg.bomb_threat`` is not 0.0):
      ``cfg.bomb_threat`` per bomb I placed on this step that has a living
      opponent in its blast cross after the step (``threatening_bombs``),
      while I am alive. Once per bomb, however many opponents stand in it.
    - ``timeout`` (Task 15, only when ``cfg.timeout`` is set): always 0.0
      here. The wrapper fills it in on the step that reaches ``max_steps``,
      since only it knows the limit.

    The terms are ``reward_terms(cfg)``; the reward is their sum in that
    order, so with the Task 15 terms off it is exactly the sum before.
    """
    terms = dict.fromkeys(reward_terms(cfg), 0.0)
    my_crates = 0
    outcome = state["outcome"]
    if outcome is not None:
        terms["outcome"] = {"win": cfg.win, "loss": cfg.loss, "draw": cfg.draw}[outcome]
    for event in state["events"]:
        if event["type"] == "death":
            if event["character"] != me and me in event["killed_by"]:
                terms["kill"] += cfg.kill
        elif event["type"] == "block_destroyed":
            if me in event["destroyed_by"]:
                terms["crate"] += cfg.crate
                my_crates += 1
        elif event["type"] == "buff_picked" and event["character"] == me:
            before = prev["characters"][me].get(event["buff"], event["level"])
            if event["level"] > before:
                terms["buff"] += cfg.buff
    terms["per_step"] = cfg.per_step
    if action in MOVE_ACTIONS:
        before = prev["characters"][me]
        after = state["characters"][me]
        if (before["x"], before["y"]) == (after["x"], after["y"]):
            terms["bump"] = cfg.bump
    if action is Action.WAIT or (action is Action.BOMB and bomb_refused(prev, me)):
        terms["wait"] = cfg.wait
    exploded = own_bomb_cells(prev, me) - own_bomb_cells(state, me)
    if exploded and not state["characters"][me]["dead"]:
        terms["bomb_survived"] = cfg.bomb_survived * min(len(exploded), my_crates)
    if "bomb_threat" in terms and not state["characters"][me]["dead"]:
        terms["bomb_threat"] = cfg.bomb_threat * threatening_bombs(prev, state, me)
    return float(sum(terms.values())), terms


def threatening_bombs(prev: dict, state: dict, me: int) -> int:
    """How many bombs ``me`` placed on this step have a living opponent in their blast.

    A placed bomb is one of ``me``'s bombs in ``state`` and not in ``prev``
    (matched by cell). Its blast cross is the engine's: its own range (the
    range buff included), walls stop a ray and don't burn, a crate or
    another bomb burns and stops it (``agents.rule_bot.blast_cells``, the
    rule bot's copy of the engine's rule, on the board after the step). The
    opponents are read after the step too, where they stand once everyone
    has moved. A bomb that exploded on the step it was placed (a chain
    reaction) is not in ``state`` and is not counted.
    """
    placed = own_bomb_cells(state, me) - own_bomb_cells(prev, me)
    if not placed:
        return 0
    blast_range = state["rules"]["blast_range"]
    on_board = {(b["x"], b["y"]): b for b in state["bombs"]}
    opponents = {(c["x"], c["y"]) for c in state["characters"]
                 if c["id"] != me and not c["dead"]}
    count = 0
    for cell in placed:
        bomb_range = on_board[cell].get("range", blast_range)
        if blast_cells(state["grid"], cell[0], cell[1], set(on_board), bomb_range) & opponents:
            count += 1
    return count


def own_bomb_cells(state: dict, me: int) -> set:
    """The cells ``(x, y)`` of ``me``'s bombs in ``state`` (one bomb per cell).

    A state without ``"bombs"`` (a hand-made test state) has no bombs; the
    engine's states always have the key.
    """
    return {(b["x"], b["y"]) for b in state.get("bombs", ()) if b["owner"] == me}


def bomb_refused(prev: dict, me: int) -> bool:
    """Would the engine refuse a ``BOMB`` of ``me`` in the state ``prev``?

    It refuses when ``me`` has no bomb left or a bomb already lies on its
    cell (``BombermanEnv._apply_action``). Exact from ``prev`` for the agent:
    it acts first (lowest ID), so no one places a bomb on its cell before it
    in the same step. Without buffs there is no ``bombs_left``; each
    character then has one bomb.
    """
    me_entry = prev["characters"][me]
    own = own_bomb_cells(prev, me)
    left = me_entry.get("bombs_left", 0 if own else 1)
    occupied = any((b["x"], b["y"]) == (me_entry["x"], me_entry["y"])
                   for b in prev.get("bombs", ()))
    return left <= 0 or occupied


def observation_shape(config: EnvConfig) -> tuple:
    """The observation's shape: ``OBS_SHAPE``, with 2 more channels when ``danger_obs`` is on.

    The danger planes (Task 13, ``rl.danger``) come after the 20 v1
    channels, so channel ``c`` < 20 means the same in both.
    """
    if config.danger_obs:
        return (OBS_SHAPE[0] + N_DANGER_CHANNELS, *OBS_SHAPE[1:])
    return OBS_SHAPE


class BombermanGymEnv(gym.Env):
    """The full game as a Gymnasium env: ``Discrete(6)`` actions, v1 grid observation.

    With ``config.danger_obs`` (Task 13) the observation also has the two
    danger planes of ``rl.danger`` (channels 20 and 21).
    ``action_masks()`` (Task 13) gives the actions the safety filter of
    ``config.action_mask`` allows in the current state (``rl.safety``);
    with ``"off"`` (default) all of them, and nothing calls it. With
    ``config.trap_bomb`` (Task 16) a bomb that traps an opponent is forced.
    """

    metadata = {"render_modes": []}

    def __init__(self, opponents="random", config: EnvConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else EnvConfig()
        check_mask_mode(self.config.action_mask)
        check_trap_bomb(self.config.action_mask, self.config.trap_bomb)
        with_npcs, self.controllers = resolve_opponents(opponents)
        # Task 16: a mixed table's bots, in table order, to reseat each episode.
        self._table_bots = list(self.controllers.values()) if is_table(opponents) else None
        self.engine = BombermanEnv(with_npcs=with_npcs, random_crates=True, **GAME_RULES)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(0.0, 1.0, shape=observation_shape(self.config),
                                            dtype=np.float32)
        self.episode_seed: int | None = None
        self._state = self.engine.get_state()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.episode_seed = int(seed)
        else:
            self.episode_seed = int(self.np_random.integers(0, _SEED_BOUND))
        self._state = self.engine.reset(seed=self.episode_seed)
        if self._table_bots is not None:
            seats = table_seats(self.episode_seed, len(self._table_bots))
            self.controllers = dict(zip(seats, self._table_bots))
        for npc_id, controller in self.controllers.items():
            controller.reset(bot_seed(self.episode_seed, npc_id))
        info = {"outcome": None, "steps": 0, "events": [],
                "episode_seed": self.episode_seed}
        return self._observe(self._state), info

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r} for {self.action_space}")
        chosen = ACTIONS[int(action)]
        prev = self._state
        npc_actions = {
            c["id"]: self.controllers[c["id"]].act(prev, c["id"])
            for c in prev["characters"]
            if c["id"] in self.controllers and not c["dead"]
        }
        self._state = self.engine.step(chosen, npc_actions if self.engine.with_npcs else None)
        state = self._state

        reward, terms = step_reward(prev, state, chosen, AGENT_ID, self.config.reward)
        terminated = state["outcome"] is not None
        truncated = not terminated and state["steps"] >= self.config.max_steps
        if truncated and self.config.reward.timeout is not None:
            # Task 15: a timeout is a real end, paid like a loss would be.
            terms["timeout"] = self.config.reward.timeout
            reward = float(sum(terms.values()))
            terminated, truncated = True, False
        info = {
            "outcome": state["outcome"],
            "steps": state["steps"],
            "events": [dict(event) for event in state["events"]],
            "episode_seed": self.episode_seed,
            "reward_terms": terms,
        }
        return self._observe(state), reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        """The allowed actions now (6 booleans in ``ACTIONS`` order), for ``MaskablePPO``.

        With ``config.trap_bomb`` (Task 16) a trapping bomb is forced.
        """
        return action_mask(self._state, AGENT_ID, self.config.action_mask,
                           self.config.trap_bomb)

    def _observe(self, state: dict) -> np.ndarray:
        """The agent's observation: v1, plus the danger planes when ``danger_obs`` is on."""
        obs = encode_observation(state, AGENT_ID)
        if self.config.danger_obs:
            obs = np.concatenate([obs, danger_planes(state, AGENT_ID)])
        return obs

    @property
    def state(self) -> dict:
        """The engine state after the latest reset or step. Read it, don't mutate it."""
        return self._state
