"""DQN building blocks: the Q-network, the compressed replay, masked actions and targets.

Used by ``rl.train_dqn`` (training) and by the evaluation (``DQNPolicy``).
Everything here is plain PyTorch and NumPy; the training loop, the envs and
the files are in ``rl.train_dqn``.

- ``QNetwork``: ``rl.networks.SmallGridCNN`` (the PPO feature extractor,
  unchanged) followed by an MLP head with one Q-value per action.
- Masks: 6 booleans per state in ``rl.bomberman_env.ACTIONS`` order, the
  safety filter's (``rl.safety.action_mask``). ``masked_argmax`` never picks
  a masked action (ties: the lowest index, ``torch.argmax``);
  ``masked_random`` picks uniformly among the allowed ones. The filter
  always allows at least one action (when nothing is safe it allows all),
  and the replay refuses a next-state mask without one, so a masked maximum
  is always finite.
- Targets (``td_targets``, computed without gradients):
  standard DQN ``r + gamma (1 - terminated) max_{a in M(s')} Q_target(s', a)``;
  Double DQN ``r + gamma (1 - terminated) Q_target(s', argmax_{a in M(s')} Q_online(s', a))``.
  Only ``terminated`` stops bootstrapping: a truncated episode (the step
  limit without ``reward.timeout``) bootstraps from its last observation.
- ``ReplayBuffer``: observations as uint8, ``round(value x 60)``. Every
  observation value of the game is a multiple of 1/60 (fuse 4, max range 5,
  flames 4 + burn 2 = 6, max bombs 3, max burn 2), so this is lossless; every
  insert checks it exactly against ``OBS_LUT`` and refuses anything else.
- Model files (``model.pt``): a dict of plain data and tensors, written with
  ``torch.save`` and read with ``torch.load(weights_only=True)``, so loading
  one never unpickles code.

DQN: V. Mnih et al., "Human-level control through deep reinforcement
learning", Nature 518, 2015. Double DQN: H. van Hasselt, A. Guez and
D. Silver, "Deep Reinforcement Learning with Double Q-learning", AAAI 2016.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from torch import nn

from game.environment import AGENT_ID
from rl.networks import SmallGridCNN
from rl.safety import N_ACTIONS, action_mask, check_mask_mode, check_trap_bomb

OBS_SCALE = 60
# The float32 value of every stored code k: float32(k / 60), as the env makes it.
OBS_LUT = (np.arange(OBS_SCALE + 1, dtype=np.float64) / OBS_SCALE).astype(np.float32)
MODEL_FORMAT = "bomberman-dqn-v1"
REPLAY_ARRAYS = ("obs", "actions", "rewards", "terminated", "next_obs", "next_masks")


def algorithm_name(double_dqn: bool) -> str:
    return "DoubleDQN" if double_dqn else "DQN"


class QNetwork(nn.Module):
    """``(C, 11, 11)`` observation -> one Q-value per action."""

    def __init__(self, obs_shape, n_actions: int = N_ACTIONS, conv_channels=(32, 64, 64),
                 features_dim: int = 256, net_arch=(256,)) -> None:
        super().__init__()
        # Read by rl.evaluate_agent.check_observation, like an SB3 model's.
        self.observation_space = spaces.Box(0.0, 1.0, shape=tuple(obs_shape), dtype=np.float32)
        self.n_actions = int(n_actions)
        self.sizes = {"conv_channels": [int(c) for c in conv_channels],
                      "features_dim": int(features_dim),
                      "net_arch": [int(w) for w in net_arch]}
        self.features = SmallGridCNN(self.observation_space, features_dim, tuple(conv_channels))
        layers, width = [], int(features_dim)
        for hidden in net_arch:
            layers += [nn.Linear(width, int(hidden)), nn.ReLU()]
            width = int(hidden)
        layers.append(nn.Linear(width, self.n_actions))
        self.head = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(obs))


def network_for(cfg, obs_shape) -> QNetwork:
    """A fresh ``QNetwork`` with the sizes of ``cfg`` (a ``DQNConfig``)."""
    return QNetwork(obs_shape, N_ACTIONS, cfg.conv_channels, cfg.features_dim, cfg.net_arch)


# ------------------------------------------------------------------ actions and targets

def masked_max(q: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(values, actions)``: the best allowed Q-value of each row and its action."""
    return q.masked_fill(~mask, float("-inf")).max(dim=1)


def masked_argmax(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The best allowed action of each row (ties: the lowest index)."""
    return q.masked_fill(~mask, float("-inf")).argmax(dim=1)


def masked_random(masks: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """One uniformly random allowed action per row.

    ``keys`` are uniform numbers in [0, 1) of the same shape as ``masks``; the
    allowed action with the largest key wins, so each allowed action is
    equally likely and a masked one never wins.
    """
    return np.where(masks, keys, -1.0).argmax(axis=1)


def epsilon_at(step: int, initial: float, final: float, transitions: int) -> float:
    """Linear epsilon: ``initial`` at step 0, ``final`` from ``transitions`` on."""
    if transitions <= 0 or step >= transitions:
        return float(final)
    return float(initial + max(step, 0) / transitions * (final - initial))


def td_targets(online: nn.Module, target: nn.Module, rewards: torch.Tensor,
               terminated: torch.Tensor, next_obs: torch.Tensor, next_masks: torch.Tensor,
               gamma: float, double_dqn: bool) -> torch.Tensor:
    """The Bellman targets of a batch (see the module docstring). No gradients."""
    with torch.no_grad():
        next_target = target(next_obs)
        if double_dqn:
            chosen = masked_argmax(online(next_obs), next_masks)
            next_value = next_target.gather(1, chosen.unsqueeze(1)).squeeze(1)
        else:
            next_value, _ = masked_max(next_target, next_masks)
        return rewards + gamma * (1.0 - terminated.float()) * next_value


# ------------------------------------------------------------------ replay

def compress(obs: np.ndarray) -> np.ndarray:
    """``obs`` as uint8 codes; ``ValueError`` unless ``OBS_LUT`` gives it back exactly."""
    codes = np.rint(np.asarray(obs, dtype=np.float32) * OBS_SCALE)
    if codes.size and (codes.min() < 0 or codes.max() > OBS_SCALE):
        raise ValueError("observation values outside [0, 1] cannot be stored")
    codes = codes.astype(np.uint8)
    if not np.array_equal(OBS_LUT[codes], obs):
        raise ValueError("an observation value is not a multiple of 1/60; the uint8 replay "
                         "would change it (did the game rules or buff levels change?)")
    return codes


class ReplayBuffer:
    """A circular buffer of transitions, observations stored losslessly as uint8.

    Each row is ``(obs, action, reward, terminated, next_obs, next_mask)``:
    ``next_mask`` is the filter's mask of ``next_obs``'s state (the state
    right after the step, also on an episode's last step), and
    ``terminated`` is True only for a real end, never for a truncation.
    """

    def __init__(self, capacity: int, obs_shape, n_actions: int = N_ACTIONS) -> None:
        if capacity < 1:
            raise ValueError("the replay capacity must be at least 1")
        self.capacity = int(capacity)
        self.obs_shape = tuple(obs_shape)
        self.obs = np.zeros((self.capacity, *self.obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((self.capacity, *self.obs_shape), dtype=np.uint8)
        self.actions = np.zeros(self.capacity, dtype=np.uint8)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=bool)
        self.next_masks = np.zeros((self.capacity, n_actions), dtype=bool)
        self.pos = 0
        self.size = 0
        self._luts: dict = {}

    @staticmethod
    def bytes_per_transition(obs_shape, n_actions: int = N_ACTIONS) -> int:
        cells = int(np.prod(obs_shape))
        return 2 * cells + 1 + 4 + 1 + n_actions

    @property
    def nbytes(self) -> int:
        return sum(getattr(self, name).nbytes for name in REPLAY_ARRAYS)

    def add(self, obs, actions, rewards, terminated, next_obs, next_masks) -> None:
        """Add one row per env (the first axis of every argument)."""
        next_masks = np.asarray(next_masks, dtype=bool)
        if not next_masks.any(axis=1).all():
            raise ValueError("a next-state mask allows no action; the filter never gives one")
        rows = (self.pos + np.arange(len(actions))) % self.capacity
        self.obs[rows] = compress(obs)
        self.next_obs[rows] = compress(next_obs)
        self.actions[rows] = actions
        self.rewards[rows] = rewards
        self.terminated[rows] = terminated
        self.next_masks[rows] = next_masks
        self.pos = int((self.pos + len(actions)) % self.capacity)
        self.size = int(min(self.size + len(actions), self.capacity))

    def _lut(self, device) -> torch.Tensor:
        key = str(device)
        if key not in self._luts:
            self._luts[key] = torch.as_tensor(OBS_LUT, device=device)
        return self._luts[key]

    def decode(self, codes: np.ndarray, device) -> torch.Tensor:
        """uint8 codes -> the exact float32 observations, on ``device``."""
        index = torch.from_numpy(np.ascontiguousarray(codes)).to(device).long()
        return self._lut(device)[index]

    def batch(self, rows: np.ndarray, device) -> tuple:
        """The rows as tensors on ``device``: obs, actions, rewards, terminated, next_obs, next_masks."""
        return (self.decode(self.obs[rows], device),
                torch.as_tensor(self.actions[rows], device=device).long(),
                torch.as_tensor(self.rewards[rows], device=device),
                torch.as_tensor(self.terminated[rows], device=device),
                self.decode(self.next_obs[rows], device),
                torch.as_tensor(self.next_masks[rows], device=device))

    def sample(self, rng: np.random.Generator, batch_size: int, device) -> tuple:
        if self.size < 1:
            raise ValueError("cannot sample from an empty replay")
        return self.batch(rng.integers(0, self.size, size=batch_size), device)

    def save(self, folder: Path) -> None:
        """Write the filled rows and the position into ``folder`` (plain .npy, no pickle)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name in REPLAY_ARRAYS:
            np.save(folder / f"{name}.npy", getattr(self, name)[:self.size], allow_pickle=False)
        meta = {"capacity": self.capacity, "size": self.size, "pos": self.pos,
                "obs_shape": list(self.obs_shape)}
        (folder / "replay.json").write_text(json.dumps(meta), encoding="utf-8")

    def load(self, folder: Path) -> None:
        """Fill this (same-capacity, same-shape) buffer from ``save``'s files."""
        folder = Path(folder)
        meta = json.loads((folder / "replay.json").read_text(encoding="utf-8"))
        if meta["capacity"] != self.capacity or tuple(meta["obs_shape"]) != self.obs_shape:
            raise ValueError(f"the saved replay has capacity {meta['capacity']} and shape "
                             f"{meta['obs_shape']}, this one {self.capacity} and "
                             f"{list(self.obs_shape)}")
        size = int(meta["size"])
        for name in REPLAY_ARRAYS:
            data = np.load(folder / f"{name}.npy", allow_pickle=False)
            if len(data) != size:
                raise ValueError(f"{folder / name}.npy has {len(data)} rows, expected {size}")
            getattr(self, name)[:size] = data
        self.size, self.pos = size, int(meta["pos"])


# ------------------------------------------------------------------ model files

def save_model(path, network: QNetwork, **extra) -> None:
    """Write ``network`` as a ``model.pt`` (atomically: a temporary file, then a rename)."""
    path = Path(path)
    data = {"format": MODEL_FORMAT,
            "state_dict": {k: v.detach().cpu() for k, v in network.state_dict().items()},
            "obs_shape": list(network.observation_space.shape),
            "n_actions": network.n_actions, **network.sizes, **extra}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)


def read_model(path) -> dict:
    """The contents of a ``model.pt`` (``ValueError`` if it is not one of ours)."""
    try:
        data = torch.load(Path(path), map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"{path} cannot be read as a DQN model.pt ({error})") from error
    if not isinstance(data, dict) or data.get("format") != MODEL_FORMAT:
        raise ValueError(f"{path} is not a DQN model of this project (format "
                         f"{data.get('format') if isinstance(data, dict) else None!r})")
    return data


def load_model(path, device="cpu") -> tuple[QNetwork, dict]:
    """``(network, data)`` from a ``model.pt``, the network on ``device``."""
    data = read_model(path)
    network = QNetwork(data["obs_shape"], data["n_actions"], data["conv_channels"],
                       data["features_dim"], data["net_arch"])
    network.load_state_dict(data["state_dict"])
    return network.to(device), data


# ------------------------------------------------------------------ evaluation

class DQNPolicy:
    """The greedy (epsilon 0) policy of a Q-network, from the observation and the state.

    ``reset()`` and ``act(obs, state)`` like ``rl.evaluate_agent.ModelPolicy``.
    With a safety filter mode (``action_mask``) the mask is computed from
    ``state`` (``rl.safety.action_mask``, with ``trap_bomb``) and the best
    allowed action is taken; ``None`` or ``"off"``: the plain argmax. Uses no
    random numbers.
    """

    deterministic = True

    def __init__(self, network: QNetwork, action_mask: str | None = None,
                 trap_bomb: bool = False, algorithm: str = "DQN") -> None:
        mode = "off" if action_mask is None else action_mask
        check_mask_mode(mode)
        check_trap_bomb(mode, trap_bomb)
        self.model = network
        self.action_mask = None if mode == "off" else mode
        self.trap_bomb = trap_bomb
        self.algorithm = algorithm

    def reset(self) -> None:
        pass

    def act(self, obs, state: dict) -> int:
        if self.action_mask is None:
            mask = np.ones(N_ACTIONS, dtype=bool)
        else:
            mask = action_mask(state, AGENT_ID, self.action_mask, self.trap_bomb)
        device = next(self.model.parameters()).device
        with torch.no_grad():
            q = self.model(torch.as_tensor(obs, device=device).unsqueeze(0))
            return int(masked_argmax(q, torch.as_tensor(mask, device=device).unsqueeze(0))[0])


def load_dqn_policy(path, action_mask: str | None = None, trap_bomb: bool = False) -> DQNPolicy:
    """The greedy policy of a saved ``model.pt``, on the CPU."""
    network, data = load_model(path, "cpu")
    network.eval()
    return DQNPolicy(network, action_mask, trap_bomb,
                     algorithm_name(bool(data.get("double_dqn", False))))
