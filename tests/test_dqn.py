"""The DQN building blocks of ``rl.dqn``: replay, masked actions, targets, model files.

- the uint8 replay is lossless on real game observations (danger map on,
  buffs on, many seeds) and refuses anything it would change;
- the replay stores, wraps, samples, saves and loads rows exactly;
- masked argmax and masked random never pick a masked action, the random
  one is uniform over the allowed ones;
- standard and Double DQN targets match hand-computed values, ignore masked
  next actions, stop at ``terminated`` and carry no gradient;
- model files round-trip and reject other files;
- the evaluation policy plays the best allowed action and uses no random
  numbers.

Needs numpy, gymnasium and torch, like the other RL tests.
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import gymnasium  # noqa: F401
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - depends on the machine
    torch = None

MISSING = "numpy/gymnasium/torch not installed; test skipped"

if torch is not None:
    from rl import dqn
    from rl.bomberman_env import BombermanGymEnv
    from rl.config import EnvConfig
    from rl.dqn import (
        OBS_LUT,
        DQNPolicy,
        QNetwork,
        ReplayBuffer,
        compress,
        epsilon_at,
        load_model,
        masked_argmax,
        masked_max,
        masked_random,
        read_model,
        save_model,
        td_targets,
    )

SHAPE = (22, 11, 11)


def game_observations(games: int, steps: int, opponents="random") -> list:
    """Observations of real games (danger map on), random actions, several seeds."""
    env = BombermanGymEnv(opponents, EnvConfig(danger_obs=True, max_steps=steps))
    rng = np.random.default_rng(0)
    seen = []
    try:
        for game in range(games):
            obs, _ = env.reset(seed=500 + game)
            seen.append(obs)
            done = False
            while not done:
                obs, _, terminated, truncated, _ = env.step(int(rng.integers(6)))
                seen.append(obs)
                done = terminated or truncated
    finally:
        env.close()
    return seen


class FixedNet(torch.nn.Module if torch is not None else object):
    """A 'network' that returns given Q-values, one row per observation row."""

    def __init__(self, q):
        super().__init__()
        self.q = q

    def forward(self, obs):
        return self.q[: len(obs)].clone()


@unittest.skipIf(torch is None, MISSING)
class CompressionTest(unittest.TestCase):
    def test_real_observations_round_trip_exactly(self):
        observations = game_observations(games=12, steps=200)
        for opponents in ("noisy10", "rule"):
            observations += game_observations(games=3, steps=300, opponents=opponents)
        stacked = np.stack(observations)
        self.assertEqual(stacked.shape[1:], SHAPE)
        codes = compress(stacked)
        self.assertEqual(codes.dtype, np.uint8)
        restored = OBS_LUT[codes]
        self.assertEqual(restored.dtype, np.float32)
        # Bit for bit, not just close.
        self.assertTrue(np.array_equal(restored.view(np.uint32), stacked.view(np.uint32)))
        # The data really uses more than 0 and 1 (danger levels, fuses).
        self.assertGreater(len(np.unique(codes)), 5)

    def test_values_off_the_grid_are_refused(self):
        obs = np.zeros(SHAPE, dtype=np.float32)
        obs[0, 0, 0] = 0.5 + 1e-3
        with self.assertRaisesRegex(ValueError, "multiple of 1/60"):
            compress(obs)
        obs[0, 0, 0] = 1.5
        with self.assertRaisesRegex(ValueError, "outside"):
            compress(obs)

    def test_every_code_is_exact(self):
        values = OBS_LUT.copy()
        self.assertTrue(np.array_equal(OBS_LUT[compress(values)], values))


@unittest.skipIf(torch is None, MISSING)
class ReplayBufferTest(unittest.TestCase):
    def rows(self, n, start=0):
        rng = np.random.default_rng(start)
        obs = OBS_LUT[rng.integers(0, 61, (n, *SHAPE))]
        nxt = OBS_LUT[rng.integers(0, 61, (n, *SHAPE))]
        masks = rng.random((n, 6)) < 0.5
        masks[:, 0] = True
        return (obs, np.arange(start, start + n) % 6, np.arange(start, start + n) * 0.5,
                np.arange(n) % 3 == 0, nxt, masks)

    def test_rows_come_back_exactly(self):
        replay = ReplayBuffer(10, SHAPE)
        obs, actions, rewards, terminated, nxt, masks = self.rows(4)
        replay.add(obs, actions, rewards, terminated, nxt, masks)
        self.assertEqual((replay.size, replay.pos), (4, 4))
        got = replay.batch(np.array([2, 0]), "cpu")
        self.assertTrue(torch.equal(got[0], torch.as_tensor(obs[[2, 0]])))
        self.assertEqual(got[1].tolist(), [actions[2], actions[0]])
        self.assertEqual(got[2].tolist(), [rewards[2], rewards[0]])
        self.assertEqual(got[3].tolist(), [bool(terminated[2]), bool(terminated[0])])
        self.assertTrue(torch.equal(got[4], torch.as_tensor(nxt[[2, 0]])))
        self.assertTrue(torch.equal(got[5], torch.as_tensor(masks[[2, 0]])))
        self.assertEqual(got[0].dtype, torch.float32)

    def test_wraps_around(self):
        replay = ReplayBuffer(5, SHAPE)
        for start in (0, 3, 6):
            replay.add(*self.rows(3, start))
        self.assertEqual((replay.size, replay.pos), (5, 4))
        # Rows 0..3 hold transitions 5..8, row 4 holds transition 4.
        self.assertEqual(replay.actions.tolist(), [5 % 6, 6 % 6, 7 % 6, 8 % 6, 4 % 6])

    def test_a_next_mask_without_any_action_is_refused(self):
        replay = ReplayBuffer(5, SHAPE)
        obs, actions, rewards, terminated, nxt, masks = self.rows(2)
        masks[1] = False
        with self.assertRaisesRegex(ValueError, "allows no action"):
            replay.add(obs, actions, rewards, terminated, nxt, masks)

    def test_sample_only_from_filled_rows(self):
        replay = ReplayBuffer(100, SHAPE)
        replay.add(*self.rows(3))
        _, actions, *_ = replay.sample(np.random.default_rng(1), 200, "cpu")
        self.assertTrue(set(actions.tolist()) <= {0, 1, 2})

    def test_save_and_load(self):
        replay = ReplayBuffer(6, SHAPE)
        for start in (0, 4):
            replay.add(*self.rows(4, start))
        with tempfile.TemporaryDirectory() as tmp:
            replay.save(Path(tmp) / "replay")
            loaded = ReplayBuffer(6, SHAPE)
            loaded.load(Path(tmp) / "replay")
            for name in dqn.REPLAY_ARRAYS:
                self.assertTrue(np.array_equal(getattr(loaded, name), getattr(replay, name)),
                                name)
            self.assertEqual((loaded.size, loaded.pos), (replay.size, replay.pos))
            with self.assertRaisesRegex(ValueError, "capacity"):
                ReplayBuffer(7, SHAPE).load(Path(tmp) / "replay")

    def test_size_per_transition(self):
        replay = ReplayBuffer(10, SHAPE)
        self.assertEqual(replay.nbytes, 10 * ReplayBuffer.bytes_per_transition(SHAPE))
        self.assertEqual(ReplayBuffer.bytes_per_transition(SHAPE), 2 * 2662 + 12)


@unittest.skipIf(torch is None, MISSING)
class MaskedActionTest(unittest.TestCase):
    def test_argmax_never_picks_a_masked_action(self):
        q = torch.tensor([[9.0, 1.0, 2.0, 0.0, 0.0, 0.0],
                          [0.0, 0.0, 0.0, 0.0, 0.0, 100.0],
                          [-5.0, -1.0, -1.0, -3.0, -9.0, -2.0]])
        mask = torch.tensor([[False, True, True, True, True, True],
                             [True, True, False, True, True, False],
                             [True, False, True, True, True, True]])
        self.assertEqual(masked_argmax(q, mask).tolist(), [2, 0, 2])
        values, actions = masked_max(q, mask)
        self.assertEqual(values.tolist(), [2.0, 0.0, -1.0])
        self.assertEqual(actions.tolist(), [2, 0, 2])

    def test_ties_go_to_the_lowest_index(self):
        q = torch.ones(1, 6)
        mask = torch.tensor([[False, False, True, True, False, True]])
        self.assertEqual(masked_argmax(q, mask).tolist(), [2])

    def test_random_is_uniform_over_the_allowed_actions(self):
        rng = np.random.default_rng(3)
        masks = np.array([[True, False, True, False, True, False]] * 60_000)
        actions = masked_random(masks, rng.random(masks.shape))
        counts = np.bincount(actions, minlength=6)
        self.assertEqual(counts[[1, 3, 5]].tolist(), [0, 0, 0])
        for action in (0, 2, 4):
            self.assertAlmostEqual(counts[action] / 60_000, 1 / 3, delta=0.01)

    def test_random_with_one_allowed_action(self):
        masks = np.zeros((50, 6), dtype=bool)
        masks[:, 5] = True
        actions = masked_random(masks, np.random.default_rng(0).random(masks.shape))
        self.assertEqual(set(actions.tolist()), {5})

    def test_epsilon_schedule(self):
        self.assertEqual(epsilon_at(0, 1.0, 0.05, 100), 1.0)
        self.assertAlmostEqual(epsilon_at(50, 1.0, 0.05, 100), 0.525)
        self.assertEqual(epsilon_at(100, 1.0, 0.05, 100), 0.05)
        self.assertEqual(epsilon_at(10_000, 1.0, 0.05, 100), 0.05)
        self.assertEqual(epsilon_at(5, 1.0, 0.05, 0), 0.05)


@unittest.skipIf(torch is None, MISSING)
class TargetTest(unittest.TestCase):
    def setUp(self):
        self.rewards = torch.tensor([1.0, -1.0, 0.5])
        self.terminated = torch.tensor([False, True, False])
        self.next_obs = torch.zeros(3, *SHAPE)
        self.masks = torch.tensor([[True, True, False, True, True, True],
                                   [True] * 6,
                                   [False, False, False, False, True, False]])
        self.target_q = torch.tensor([[1.0, 2.0, 50.0, 0.0, 0.0, 3.0],
                                      [7.0, 7.0, 7.0, 7.0, 7.0, 7.0],
                                      [9.0, 9.0, 9.0, 9.0, -4.0, 9.0]])
        self.online_q = torch.tensor([[0.0, 9.0, 99.0, 0.0, 0.0, 1.0],
                                      [0.0] * 6,
                                      [5.0, 5.0, 5.0, 5.0, 0.0, 5.0]])

    def test_standard_target(self):
        y = td_targets(FixedNet(self.online_q), FixedNet(self.target_q), self.rewards,
                       self.terminated, self.next_obs, self.masks, 0.9, double_dqn=False)
        # Row 0: max over allowed of target = 3 (50 is masked); row 1: terminated;
        # row 2: only action 4 allowed.
        self.assertTrue(torch.allclose(y, torch.tensor([1 + 0.9 * 3, -1.0, 0.5 + 0.9 * -4])))

    def test_double_target(self):
        y = td_targets(FixedNet(self.online_q), FixedNet(self.target_q), self.rewards,
                       self.terminated, self.next_obs, self.masks, 0.9, double_dqn=True)
        # Row 0: online's best allowed action is 1 (99 is masked) -> target 2.
        self.assertTrue(torch.allclose(y, torch.tensor([1 + 0.9 * 2, -1.0, 0.5 + 0.9 * -4])))

    def test_no_gradient_flows_through_the_targets(self):
        online, target = QNetwork(SHAPE), QNetwork(SHAPE)
        target.requires_grad_(False)
        obs = OBS_LUT[np.random.default_rng(0).integers(0, 61, (4, *SHAPE))]
        obs = torch.as_tensor(obs)
        masks = torch.ones(4, 6, dtype=torch.bool)
        for double in (False, True):
            online.zero_grad(set_to_none=True)
            y = td_targets(online, target, torch.zeros(4), torch.zeros(4, dtype=torch.bool),
                           obs, masks, 0.99, double)
            self.assertFalse(y.requires_grad)
            self.assertIsNone(y.grad_fn)
            # A loss on the targets alone cannot reach any weight.
            with self.assertRaises(RuntimeError):
                y.sum().backward()
            # A real TD loss reaches only the online network, through Q(s, a).
            (online(obs).max(1).values - y).pow(2).mean().backward()
            self.assertTrue(all(p.grad is not None for p in online.parameters()))
            self.assertTrue(all(p.grad is None for p in target.parameters()))


@unittest.skipIf(torch is None, MISSING)
class ModelFileTest(unittest.TestCase):
    def test_round_trip(self):
        network = QNetwork(SHAPE, conv_channels=(8, 8, 8), features_dim=32, net_arch=(16,))
        obs = torch.as_tensor(OBS_LUT[np.random.default_rng(0).integers(0, 61, (3, *SHAPE))])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            save_model(path, network, double_dqn=True, num_timesteps=1234)
            self.assertFalse(path.with_name("model.pt.tmp").exists())
            loaded, data = load_model(path)
            self.assertEqual(data["num_timesteps"], 1234)
            self.assertTrue(data["double_dqn"])
            self.assertEqual(data["conv_channels"], [8, 8, 8])
            with torch.no_grad():
                self.assertTrue(torch.equal(loaded(obs), network(obs)))
            self.assertEqual(tuple(loaded.observation_space.shape), SHAPE)

    def test_other_files_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save({"weights": torch.zeros(2)}, path)
            with self.assertRaisesRegex(ValueError, "not a DQN model"):
                read_model(path)
            path.write_bytes(b"not a torch file")
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                read_model(path)


@unittest.skipIf(torch is None, MISSING)
class PolicyTest(unittest.TestCase):
    def network_preferring(self, action: int) -> QNetwork:
        network = QNetwork(SHAPE, conv_channels=(4, 4, 4), features_dim=8, net_arch=())
        with torch.no_grad():
            for p in network.parameters():
                p.zero_()
            network.head[-1].bias[action] = 10.0
            network.head[-1].bias[(action + 1) % 6] = 5.0
        return network

    def test_plays_the_best_allowed_action(self):
        env = BombermanGymEnv("random", EnvConfig(danger_obs=True, action_mask="cautious"))
        obs, _ = env.reset(seed=1)
        mask = np.array([True, True, True, True, True, True])
        policy = DQNPolicy(self.network_preferring(5), "cautious")
        with mock.patch.object(dqn, "action_mask", return_value=mask) as spy:
            self.assertEqual(policy.act(obs, env.state), 5)
        spy.assert_called_once_with(env.state, 0, "cautious", False)
        mask[5] = False
        with mock.patch.object(dqn, "action_mask", return_value=mask):
            self.assertEqual(policy.act(obs, env.state), 0)
        # Without a filter: the plain argmax.
        self.assertEqual(DQNPolicy(self.network_preferring(5)).act(obs, env.state), 5)
        env.close()

    def test_uses_no_random_numbers(self):
        env = BombermanGymEnv("random", EnvConfig(danger_obs=True, action_mask="cautious"))
        obs, _ = env.reset(seed=2)
        policy = DQNPolicy(QNetwork(SHAPE), "cautious", trap_bomb=True)
        torch_state = torch.get_rng_state()
        np_state = np.random.get_state()[1].copy()
        first = [policy.act(obs, env.state) for _ in range(5)]
        self.assertEqual(len(set(first)), 1)
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertTrue(np.array_equal(np_state, np.random.get_state()[1]))
        env.close()

    def test_trap_needs_a_filter(self):
        with self.assertRaises(ValueError):
            DQNPolicy(QNetwork(SHAPE), None, trap_bomb=True)


if __name__ == "__main__":
    unittest.main()
