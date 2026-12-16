"""The DQN training envs: the info wrapper, the env factory and torch-free worker processes.

Imports neither torch nor Stable-Baselines3, so a worker process that runs
only this module stays small. ``rl.train_dqn`` builds its envs from here:

- ``DQNInfo``: adds the filter's mask of the state after every step and
  reset (``info["action_mask"]``) and whether the agent's BOMB placed a
  bomb (``info["bomb_placed"]``).
- ``DQNEnvFactory``: one training env (``DQNInfo(TrainingSeedGuard(BombermanGymEnv))``).
- ``ParallelEnvs``: the ``vec_env: "subproc"`` envs, one spawned process
  each, stepped in parallel. It returns exactly what SB3's ``DummyVecEnv``
  returns (``seed``/``reset``/``step``/``reset_infos``; an env that ends
  resets at once, its last observation in ``info["terminal_observation"]``,
  ``info["TimeLimit.truncated"]`` on every step), so the same seed gives the
  same transitions with either (checked by test). Unlike SB3's
  ``SubprocVecEnv``, a worker does not import the parent's ``__main__``
  module (``rl.train_dqn``, and with it torch: about 1.4 GB of committed
  memory per process on Windows) and uses one BLAS thread: about 25 MB each.
"""

import dataclasses
import multiprocessing
import os
import signal
import sys
import types
from contextlib import contextmanager

import gymnasium as gym
import numpy as np

from game.environment import AGENT_ID, Action
from rl.bomberman_env import ACTIONS, BombermanGymEnv, bomb_refused
from rl.priority import raise_priority
from rl.seeds import TrainingSeedGuard


class DQNInfo(gym.Wrapper):
    """Adds to every step's and reset's info what the DQN loop needs from the env.

    - ``action_mask``: the safety filter's allowed actions in the state right
      after this step or reset (``BombermanGymEnv.action_masks``, all True
      with ``action_mask`` "off" or once the game is over), computed here,
      before a vectorised env resets a finished episode;
    - ``bomb_placed`` (steps only): the agent's BOMB placed a bomb (it was
      alive and the engine did not refuse it, ``bomb_refused``; exact,
      the agent acts first).
    """

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        info["action_mask"] = self._mask()
        return obs, info

    def step(self, action):
        before = self.env.unwrapped.state
        placed = (ACTIONS[int(action)] is Action.BOMB
                  and not before["characters"][AGENT_ID]["dead"]
                  and not bomb_refused(before, AGENT_ID))
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["action_mask"] = self._mask()
        info["bomb_placed"] = placed
        return obs, reward, terminated, truncated, info

    def _mask(self) -> np.ndarray:
        return np.asarray(self.env.unwrapped.action_masks(), dtype=bool)


@dataclasses.dataclass(frozen=True)
class DQNEnvFactory:
    """Builds one training env (picklable, so a worker process can build its own).

    In a worker process Ctrl+C is ignored: the trainer handles it, writes its
    snapshot and then closes the workers itself.
    """

    opponents: str | tuple
    env: object
    high_priority: bool = False

    def __call__(self) -> DQNInfo:
        if multiprocessing.parent_process() is not None:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            if self.high_priority:
                raise_priority()
        return DQNInfo(TrainingSeedGuard(BombermanGymEnv(self.opponents, self.env)))


def _worker(conn, factory) -> None:
    """One env in its own process; the commands of ``ParallelEnvs``."""
    env = factory()
    try:
        while True:
            command, data = conn.recv()
            if command == "step":
                obs, reward, terminated, truncated, info = env.step(data)
                done = terminated or truncated
                info["TimeLimit.truncated"] = truncated and not terminated
                reset_info = {}
                if done:
                    info["terminal_observation"] = obs
                    obs, reset_info = env.reset()
                conn.send((obs, reward, done, info, reset_info))
            elif command == "reset":
                conn.send(env.reset(seed=data))
            elif command == "heavy_modules":
                conn.send(sorted(m for m in ("torch", "stable_baselines3") if m in sys.modules))
            elif command == "close":
                break
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        env.close()
        conn.close()


@contextmanager
def _lean_children():
    """Processes spawned in this block skip the parent's ``__main__`` and use one BLAS thread.

    ``multiprocessing`` makes a spawned child import the parent's
    ``__main__`` module (here ``rl.train_dqn``, which imports torch); a
    stand-in ``__main__`` without a name or file makes it skip that. The
    worker needs only this module, which it imports to unpickle ``_worker``.
    """
    main, threads = sys.modules["__main__"], os.environ.get("OPENBLAS_NUM_THREADS")
    sys.modules["__main__"] = types.ModuleType("__main__")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        yield
    finally:
        sys.modules["__main__"] = main
        if threads is None:
            del os.environ["OPENBLAS_NUM_THREADS"]
        else:
            os.environ["OPENBLAS_NUM_THREADS"] = threads


class ParallelEnvs:
    """``len(factories)`` envs, one worker process each, stepped in parallel (see module doc)."""

    def __init__(self, factories: list) -> None:
        context = multiprocessing.get_context("spawn")
        self.num_envs = len(factories)
        self.remotes, self.processes = [], []
        self.closed = False
        try:
            with _lean_children():
                for factory in factories:
                    parent, child = context.Pipe()
                    process = context.Process(target=_worker, args=(child, factory),
                                              daemon=True)
                    process.start()
                    child.close()
                    self.remotes.append(parent)
                    self.processes.append(process)
        except BaseException:
            self.close()
            raise
        self.reset_infos = [{} for _ in range(self.num_envs)]
        self._seeds = [None] * self.num_envs

    def seed(self, seed: int) -> None:
        """The next ``reset`` resets env ``i`` with ``seed + i`` (as SB3's ``seed``)."""
        self._seeds = [seed + i for i in range(self.num_envs)]

    def reset(self) -> np.ndarray:
        for remote, seed in zip(self.remotes, self._seeds):
            remote.send(("reset", seed))
        results = [remote.recv() for remote in self.remotes]
        self._seeds = [None] * self.num_envs
        self.reset_infos = [info for _, info in results]
        return np.stack([obs for obs, _ in results])

    def step(self, actions) -> tuple:
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", int(action)))
        results = [remote.recv() for remote in self.remotes]
        obs, rewards, dones, infos, reset_infos = zip(*results)
        self.reset_infos = list(reset_infos)
        return (np.stack(obs), np.array(rewards, dtype=np.float32),
                np.array(dones, dtype=bool), list(infos))

    def heavy_modules(self) -> list:
        """The heavy modules each worker has imported (``[]`` each, for the tests)."""
        for remote in self.remotes:
            remote.send(("heavy_modules", None))
        return [remote.recv() for remote in self.remotes]

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
        for remote in self.remotes:
            remote.close()
