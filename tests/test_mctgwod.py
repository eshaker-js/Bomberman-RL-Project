"""Experiment 6 checks on controlled states and the real training wrapper."""

import unittest
from dataclasses import replace

import gymnasium as gym
import numpy as np

from agents.noisy_bot import NoisyBot, RandomBot, RuleBot
from experiments.dqn.mctgwod.reward import GateReward, distance, potential
from experiments.dqn.mctgwod.train import ARMS, PLAN, config, dqn
from game.environment import Cell, Action
from rl.bomberman_env import BombermanGymEnv, step_reward
from rl.config import DQNConfig, PPOConfig
from rl.dqn_envs import DQNEnvFactory
from rl.seeds import is_reserved


def board(x=0, gate="open", alive=False, outcome=None):
    return dict(grid=[[Cell.EMPTY]*5 for _ in range(3)], gate=dict(state=gate, x=4, y=0),
                characters=[dict(id=0, dead=outcome=="loss", x=x, y=0),
                            dict(id=1, dead=not alive, x=1, y=1)],
                bombs=[], flames=[], events=[], outcome=outcome)


class Sequence(gym.Env):
    def __init__(self, states, truncated=False):
        self.states, self.truncated = states, truncated

    def reset(self, **kwargs):
        self.i = 0
        self.state = self.states[0]
        return None, {}

    def step(self, action):
        self.i += 1
        self.state = self.states[self.i]
        end = self.i == len(self.states)-1
        return None, 0., end and not self.truncated, end and self.truncated, {}


def rewards(states, truncated=False, enabled=True, gamma=.99):
    env = GateReward(Sequence(states, truncated), gamma, enabled)
    env.reset()
    return [env.step(0)[1] for _ in states[1:]]


class GateTest(unittest.TestCase):
    def test_geometry(self):
        state = board()
        self.assertEqual(distance(state), 4)
        state["grid"][0][2] = Cell.WALL
        state["grid"][1][2] = Cell.BLOCK
        self.assertEqual(distance(state), 8)
        state["bombs"] = [dict(x=2,y=2)]
        self.assertEqual(distance(state), 20)
        self.assertEqual(potential(state), -1)
        state["bombs"] = [dict(x=0,y=0)]
        state["flames"] = [dict(x=2,y=2)]
        self.assertEqual(distance(state), 8)
        state["grid"][2][2] = Cell.WALL
        self.assertEqual(distance(state), 20)
        state = board()
        state["grid"] = [[Cell.EMPTY]*26]
        state["gate"]["x"] = 25
        self.assertEqual(distance(state), 20)

    def test_opening_and_eligibility(self):
        for s in [board(gate="hidden"), board(gate="closed"), board(alive=True)]:
            self.assertEqual(potential(s), 0)
            self.assertAlmostEqual(rewards([s, board()], truncated=True)[0], -.99*.2)
        self.assertEqual(rewards([board(), board(1)], enabled=False), [0])
        env = GateReward(Sequence([board(), board(1)]), .99)
        env.reset()
        self.assertEqual(env.step(0)[1], 0)

    def test_moves_wait_cycles(self):
        f = rewards([board(), board(1), board(), board()], truncated=True)
        np.testing.assert_allclose(f, [.2-.99*.15, .15-.99*.2, .002])
        self.assertAlmostEqual(f[0]+.99*f[1], (1-.99**2)*.2)
        self.assertAlmostEqual(rewards([board(), board(1)], True, gamma=.8)[0], .2-.8*.15)

    def test_terminal_and_truncated(self):
        for terminal in (board(4, outcome="win"), board(1, outcome="loss"), board(1)):
            self.assertAlmostEqual(rewards([board(),terminal])[0], .2)
        self.assertAlmostEqual(rewards([board(),board(1)], True)[0], .2-.99*.15)
        cfg = dqn.load_json_config(PLAN).env
        for timeout, flags in [(-1., (True,False)), (None, (False,True))]:
            env = BombermanGymEnv("random", replace(cfg, max_steps=1,
                                  reward=replace(cfg.reward,timeout=timeout)))
            env.reset(seed=450000)
            self.assertEqual(env.step(4)[2:4], flags)
            env.close()

    def test_discounted_telescoping(self):
        for start in (board(gate="hidden"), board()):
            for last in (board(4,outcome="win"), board(1,outcome="loss"), board(3)):
                states = [start,board(),board(1),board(1),board(),board(1),board(2),board(3),last]
                for truncated in (False,True):
                    fs = rewards(states, truncated)
                    actual = sum(.99**i*f for i,f in enumerate(fs))
                    expected = -potential(start)+.99**len(fs)*potential(last,not truncated)
                    self.assertAlmostEqual(actual, expected)

    def test_control_and_win_component(self):
        original = dqn.load_json_config(PLAN)
        a,b,c = [config(0,arm,"unused") for arm in ARMS]
        self.assertEqual(a.env,original.env)
        self.assertEqual(a,c)
        self.assertEqual(b,replace(a, env=replace(a.env,reward=replace(a.env.reward,win=10.))))
        for outcome in (None,"win","loss","draw"):
            base, raised = [step_reward(board(3),board(4,outcome=outcome),Action.RIGHT,0,cfg.env.reward)
                            for cfg in (a,b)]
            bonus = 7 if outcome=="win" else 0
            self.assertAlmostEqual(raised[0]-base[0], bonus)
            self.assertEqual(raised[1],dict(base[1],outcome=base[1]["outcome"]+bonus))
        self.assertFalse(hasattr(PPOConfig().env.reward, "mctgwod"))
        self.assertFalse(hasattr(DQNConfig().env.reward, "mctgwod"))

    def test_curriculum_and_bots(self):
        for s in range(3):
            cfg = config(s,"C","unused")
            self.assertEqual(cfg.total_timesteps,3_000_000)
            for level, count, cls in (("random",12,RandomBot),("rule",12,RuleBot),("noisy25",6,NoisyBot)):
                self.assertEqual(sum(t.timesteps for t in cfg.stages if t.opponents==level),count*100000)
                env = BombermanGymEnv(level, cfg.env)
                self.assertEqual(len(env.controllers),3)
                for bot in env.controllers.values():
                    self.assertIsInstance(bot,cls)
                    if level == "noisy25":
                        self.assertEqual(bot.epsilon,.25)
                env.close()
            for i in range(30):
                start = dqn.stage_seed(cfg.env_seed_offset+s,i,8)
                self.assertFalse(any(is_reserved(start+j) for j in range(8)))

    def test_observations_masks_and_control_rewards(self):
        cfgs = [config(0,arm,"unused") for arm in ARMS]
        raw = DQNEnvFactory("random",cfgs[0].env)()
        envs = [raw]+[GateReward(DQNEnvFactory("random",cfg.env)(),cfg.gamma,arm=="C")
                     for cfg,arm in zip(cfgs,ARMS)]
        for env in envs:
            self.addCleanup(env.close)
            env.reset(seed=400000)
        for _ in range(80):
            steps = [env.step(4) for env in envs]
            self.assertEqual(steps[0][1],steps[1][1])
            for result in steps[1:]:
                self.assertEqual(result[0].shape,(22,11,11))
                np.testing.assert_array_equal(result[0],steps[0][0])
                np.testing.assert_array_equal(result[4]["action_mask"],steps[0][4]["action_mask"])
            if any(steps[0][2:4]):
                break
