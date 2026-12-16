# Bomberman RL: Final Project Report

> **DRAFT VERSION (13.12.2026), not the submitted report.** This file is a snapshot of the working draft, which is edited as a shared doc. Results still missing (the 10-seed PPO run, DQN, figures) are listed in the last section.

Dec 13, 2026

## Abstract

We train a reinforcement learning agent to win a four-player Bomberman game on an 11 x 11 board, where it must kill three scripted opponents and then reach an exit gate. Tabular Q-learning solves a reduced single-player stage on every seed, learns twice as fast with a learning rate of 1.0 (confirmed on 20 held-out seeds, p = 0.00004), and wins none of the full games. On the full game, plain PPO only learned to wait, and reward shaping moved it between waiting, hiding and dying. Three additions made it play: a safety filter that masks fatal actions, a curriculum of opponent tables that offers winnable games, and a trap that forces opponent-trapping bombs during training only. The final agent beats three rule-based bots in 94.5% and 96% of 200 held-out games (two seeds), while our hand-coded rule bot wins none. A 10-seed final run and a DQN comparison are in progress.

## 1. Project overview

We trained a reinforcement learning agent to win a four-player Bomberman game against scripted opponents. Our final agent, PPO with a learned policy and a hand-coded safety filter, wins 94.5% to 96% of games against three rule-based bots (seeds 0 and 1; the 10-seed final run is in progress).

### Goal

The agent controls one of four characters on an 11 x 11 board. It wins only by killing all three opponents and then standing on the exit gate. We set ourselves a target of 70% wins against three rule-based bots, the strongest opponent we built.

### Motivation

Bomberman is a hard test for reinforcement learning for four reasons:

- **Delayed consequences:** a bomb explodes 4 steps after it is placed, so reward arrives long after the action that caused it.
- **Self-harm:** the agent's own bomb kills it. A random agent dies within about 11 steps, so naive exploration is punished almost at once.
- **Spatial planning:** escaping a blast needs a free path, and other bombs, crates and chain reactions change which paths are free.
- **Several adversaries:** three opponents act at the same time and can trap the agent.

The same structure appears in real problems where one action can be fatal and the payoff is delayed, such as robots or autonomous systems that must explore without destroying themselves. Our safety filter follows the shielding idea from safe reinforcement learning, which restricts an agent to actions that keep it out of unrecoverable states.

### Scope

| In scope | Out of scope |
| --- | --- |
| One learning agent against three scripted bots | Self-play and teams of learning agents |
| Full observability of the 11 x 11 board | Partial observability (as in Pommerman's team modes) |
| Tabular Q-learning on a small stage, PPO on the full game, DQN as a comparison | Model-based planning and tree search |
| Our own engine with the original game's timing and three power-ups | Speed power-ups and moves of more than one cell per step |

### What is new in our approach

- **An opponent ladder** of five levels, from a random bot to a rule-based bot, used both as a training curriculum and as a fixed evaluation.
- **A safety filter with a trap** built from the rule bot's own escape check: the filter masks fatal actions, and the trap forces a bomb that removes an opponent's last escape. The trap is a training step only and is removed before the final agent.
- **A training chain of opponent tables** that moves the agent from mixed tables it can win against to three rule bots it could not beat at first.
- **A fixed evaluation protocol** on game seeds that training never plays, so every result is reproducible and comparable.

## 2. Problem formulation

We model the game as an episodic Markov decision process seen from the agent's seat: the three opponents are part of the environment, the board is fully observed, and an episode ends on a win, a loss, a draw or after 800 steps.

### 2.1 Game rules (environment dynamics)

The engine is deterministic given a seed and advances only when all four characters have chosen an action. All rule values live in one place in the code (`GAME_RULES` and `BUFF_RULES` in `game/environment.py`).

| Element | Rule |
| --- | --- |
| Board | 11 x 11 cells: a border and a grid of fixed pillar walls, 65 walkable cells |
| Crates | 18 breakable crates placed at random from the game seed; one always covers the gate at the centre (5, 5); the four corner areas stay clear so every character can escape its first bomb |
| Characters | The agent starts at (1, 1), the three opponents in the other corners; characters can share a cell and never block each other |
| Order of a step | Every living character acts, then bombs count down, then due bombs explode together |
| Bombs | Fuse of 4 steps; a new bomb blocks movement from the next step; one cell holds at most one bomb |
| Blast | A cross reaching 2 cells each way; walls stop it, a crate burns and stops it, another bomb's cell stops it and sets that bomb off in the same step (chain reaction) |
| Flames | Burned cells stay deadly for 4 steps; a blast kills every character in it, its owner included |
| Power-ups | A destroyed crate drops a power-up with probability 15% (blast range +1, up to 5), 15% (one more bomb at a time, up to 3) or 10% (burn level +1, up to 2: flames near the bomb last 5 or 6 steps); the gate crate never drops one |
| Gate | Hidden under its crate, closed once the crate burns, open once the crate is gone and every opponent is dead |
| Outcome | **Win:** the agent stands on the open gate. **Draw:** the agent dies in the same step as the last opponent. **Loss:** any other death of the agent. **Timeout:** 800 steps without an outcome |

The win condition is deliberately hard: killing all opponents is not enough, the agent must also clear the gate's crate and reach it alive.

### 2.2 States and observations

The full game state (board, characters, bombs with their timers, flames, power-ups, gate) is encoded as a stack of 11 x 11 planes with every value scaled to \[0, 1\]. The encoding is written from any character's point of view, so the same model could later play from an opponent's seat.

| Group | Channels |
| --- | --- |
| Board | walls, crates |
| Bombs and fire | bomb timer, bomb range, bomb burn level, flame time left |
| Characters | me, opponents |
| Gate | hidden, closed, open |
| Power-ups on the floor | range, extra bomb, burn |
| My levels (full planes) | bombs left, range, burn level |
| Opponents' levels (on their cells) | range, bombs left, burn level |
| Danger map (final agent only) | `danger_soon`: how soon each cell burns, including chain reactions and lingering flames; `bomb_escape`: whether placing a bomb now still leaves a way out |

The base observation has 20 channels; the final agent adds the 2 danger channels for 22. The danger planes reuse the rule bot's planning code. Checked against the engine on 974 real game states, all 16,982 predicted burning cells burned on exactly the predicted step.

### 2.3 Actions

The action space is discrete with 6 actions: up, down, left, right, wait and bomb. A move into a wall, crate or bomb leaves the agent in place and still uses the step. With the safety filter on (Section 4.3), the set of allowed actions in each state is the subset after which the agent still has a way out of every known blast.

### 2.4 Rewards

The reward is a sum of terms computed from the engine's events. Every term is a setting in `rl/config.py`, and each step logs how much every term paid.

| Term | When it pays | v0 (start) | Final agent |
| --- | --- | --- | --- |
| win | the agent stands on the open gate | +1 | +3 |
| loss | the agent dies, including by its own bomb | -1 | -3 |
| draw | the agent dies with the last opponent | -0.5 | -3 |
| timeout | the game reaches 800 steps | none | -1 |
| kill | per opponent the agent's blast kills | +0.3 | +3 |
| crate | per crate the agent's blast destroys | +0.02 | +0.2 |
| bomb\_survived | per own bomb that broke a crate while the agent lives | 0 | +0.3 |
| per step | every step | -0.001 | -0.003 |
| wait | per WAIT, or BOMB that places nothing | 0 | -0.002 |
| bump | a move that did not move the agent | -0.01 | -0.01 |
| bomb\_threat | per bomb placed with an opponent in its blast | 0 | 0 |

The final values were reached step by step (Section 5.2) and are listed here as reconstructed from the team's log; they will be checked against the final run's `config.json`. The guiding rule throughout: winning must pay more than any sum of shaping terms, so the agent cannot profit from kills or crates while losing.

### 2.5 Objective

The agent learns a policy that maximises the expected discounted return, with discount factor 0.99:

```latex
J(\pi) = \mathbb{E}_{\pi}\left[\sum_{t=0}^{T} \gamma^{t} r_{t}\right], \qquad \gamma = 0.99
```

With the timeout term on, a game that reaches 800 steps is a true terminal state. Without it, Stable-Baselines3 treats a step-limit cut as a truncation and bootstraps the value of the last state, so hiding until the timeout looked free to the agent.

### 2.6 The tiny stage for tabular Q-learning

A table cannot hold the full game, so tabular Q-learning runs on a reduced problem: one player, the fixed map, no power-ups, and an episode that ends when the first crate is destroyed or the agent dies.

- **State:** the agent's cell, its bomb (cell and countdown, or none) and its burning flames (origin cell and steps left, or none), packed into one integer. There are 4,427,865 possible indices, but training visits only about 300.
- **Why this state is Markov:** the map cannot change before the first crate burns, and the episode ends exactly then, so the board adds no information.
- **Reward:** +1 for a destroyed crate while alive, -1 for death, -0.001 per step; 200 steps at most.

## 3. Environment and baselines

We built our own engine rather than reuse Pommerman, so that every rule, timing and reward term is under our control and testable. The project has 826 automated tests, and every rule change came with tests in the same commit.

### 3.1 Software layers

1. **Engine** (`game/`): the rules only, step based, no display and no clock. It reports events (deaths, destroyed crates, chain reactions) with the owner of every bomb involved, which the reward is computed from.
2. **Gymnasium wrapper** (`rl/bomberman_env.py`): turns the engine into a standard environment with `reset(seed)` and `step(action)`, owns the 800-step limit and the choice of opponents, and passes Gymnasium's own environment checker.
3. **Agents and bots** (`agents/`, `rl/`): scripted bots read the same state and return an action, so any bot can sit in any seat.
4. **Viewer** (`ui/`): a game window for humans, and a spectator mode that replays a trained agent move for move on the same games the evaluation plays.

### 3.2 Scripted opponents

- **Random bot:** picks one of the six actions uniformly. It is the weakest possible baseline and dies by its own bomb in almost every game.
- **Rule bot:** re-plans every step in a fixed order of priorities: escape any predicted blast, take the open gate, bomb when the blast hits a crate or an opponent and an escape exists, otherwise walk by breadth-first search to the nearest useful bomb spot. It predicts when every bomb explodes, including chain reactions, and searches over (cell, time) pairs for a path to a cell no blast will reach. It also assumes that any opponent without an active bomb may drop one this step.
- **Noisy bots:** the rule bot with a share of random actions: 50% (noisy50), 25% (noisy25) or 10% (noisy10).
- **Idle bot:** always waits. Used only in training, never in evaluation.

### 3.3 The opponent ladder

The five evaluation levels form a ladder of increasing strength. Each step up the ladder is measurably harder for our own rule bot.

| Level | Random actions | Rule bot as the agent wins vs 3 bots of this level |
| --- | --- | --- |
| random | 100% | 100% |
| noisy50 | 50% | 99.5% |
| noisy25 | 25% | 99% |
| noisy10 | 10% | 94% |
| rule | 0% | 0% (0 of 100 on the evaluation seeds: 78 timeouts, 22 losses) |

The last row matters for interpreting our results: four rule bots mostly survive each other until the step limit. A hand-coded bot that cannot be killed by accident is a much harder opponent than one that occasionally blunders.

### 3.4 Evaluation protocol

Every trained agent is judged by the same protocol (`rl/eval_protocol.py`):

- **Held-out games:** evaluation uses game seeds 1,000,000 to 1,999,999, and the evaluation during training uses 2,000,000 to 2,999,999. A training environment that draws one of these seeds skips it, so training never plays an evaluation game.
- **All five levels, 200 games each,** with deterministic play (the most likely action).
- **Metrics:** win, loss, draw and timeout rates; self-kills; kills and crates per game; game length by outcome; and how the agent died (own bomb, opponent's bomb or both, fresh blast or lingering flames).
- **Several training seeds** per configuration, reported with means and 95% confidence intervals, plus game-by-game comparisons when two agents play the same 200 games.

### 3.5 Compute

PPO trained on one laptop GPU (NVIDIA GeForce RTX 3050, 6 GB) at about 1,035 steps per second against random bots and 704 against rule bots, 2.6 times faster than its CPU. The final training chain takes about 29 million steps, 7 to 7.5 hours per seed. Evaluation always runs on the CPU, so every model is evaluated the same way.

## 4. Methodology

We use three algorithms: tabular Q-learning as the course baseline on a small stage, PPO as the main agent on the full game, and DQN as the value-based comparison. On top of PPO we add a safety filter that masks fatal actions, and we train through a chain of opponent tables.

### 4.1 Algorithm choice

| Algorithm | Role | Why it fits |
| --- | --- | --- |
| Tabular Q-learning ([Watkins and Dayan, 1992](https://doi.org/10.1007/BF00992698)) | Baseline on the tiny stage | Exact, off-policy and fully interpretable. It shows what a table learns and why a table cannot scale to the full game. Our own implementation, no library |
| PPO ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)) | Main agent, full game | Handles a discrete action space with a large image-like observation, trains many environments in parallel, and its clipped update is stable without much tuning. It supports invalid-action masking, which yields a valid policy gradient ([Huang and Ontañón, 2022](https://arxiv.org/abs/2006.14171)) |
| DQN ([Mnih et al., 2015](https://doi.org/10.1038/nature14236)) | Comparison, full game | The deep value-based counterpart of Q-learning from the course, on the same observation, opponents and evaluation |

PPO and DQN come from Stable-Baselines3 ([Raffin et al., 2021](https://jmlr.org/papers/v22/20-1364.html)); PPO with masking comes from its companion package sb3-contrib (MaskablePPO).

### 4.2 Tabular Q-learning

The agent updates one table entry per step:

```latex
Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]
```

The target is only r when the episode truly ended (death or crate) and keeps the bootstrap term when it was cut by the step limit. Exploration is epsilon-greedy, with epsilon falling linearly from 1.0 to 0.05 over the first 80% of episodes. Ties between equal Q-values are broken by a seeded random generator, so every run is reproducible.

### 4.3 PPO network

Stable-Baselines3's default image network is built for 84 x 84 Atari frames, so we use a small convolutional network sized for the 11 x 11 grid:

- three 3 x 3 convolution layers with 32, 64 and 64 channels and padding 1, so the grid size is kept;
- one linear layer of 256 features;
- separate policy and value heads, each with one hidden layer of 64 units.

### 4.4 Danger map, safety filter and trap

Early PPO runs either never bombed or bombed and died. Two additions, both built on the rule bot's own escape check, changed that:

1. **Danger map** (observation): two extra planes, how soon each cell burns and whether a bomb placed now leaves a way out.
2. **Safety filter** (action mask): before every step, the actions after which the agent has no way out of any known blast are masked. A cautious variant also counts bombs that opponents could drop on this step. If every action is fatal, all actions are allowed. PPO still learns everything else: where to go, when to bomb, how to clear crates and how to hunt.
3. **Trap** (training only): when a safe bomb would take away a living opponent's last escape, BOMB becomes the only allowed action. It is switched off for the final phase of training.

The filter is a form of shielding, where a hand-written component restricts the learner to safe actions ([Alshiekh et al., 2018](https://doi.org/10.1609/aaai.v32i1.11797)). In Pommerman, an action-pruning module that removes moves leading to certain death was likewise key to making model-free learning work ([Gao et al., 2019a](https://doi.org/10.1609/aiide.v15i1.5220)).

### 4.5 Training chain

The final agent is trained in four phases. Each phase starts from the previous phase's model and plays new game seeds, and each is split into stages of 500,000 steps against a fixed opponent table.

| Phase | Steps | Opponents | Filter | Trap | Reward changes |
| --- | --- | --- | --- | --- | --- |
| 1. Filter base | 7M | idle (2M), noisy25 (2M), noisy10 (3M) | on | off | death and draw -3 |
| 2. Learn to hunt | 6M | noisy10 alternating with a mixed table of 1 rule + 2 noisy10 bots | on | on | kill +3, win +3, timeout -1 |
| 3. Harder tables | 8M | noisy10 alternating with 2 rule + 1 noisy10, then 3 rule bots | on | on | none |
| 4. Final | 8M | 3 rule bots in 12 of 16 stages, noisy10 in the other 4 | on | off | none |

Mixed tables give the agent wins it can learn from: the two noisy bots often die on their own, so a win needs only one rule bot killed. Harder tables then move it up to the evaluation opponents. In total the chain is about 29 million steps per seed.

### 4.6 Hyperparameters and tuning

| PPO setting | v0 | Final |
| --- | --- | --- |
| Parallel environments x steps per rollout | 8 x 256 | 8 x 256 |
| Batch size | 256 | 512 |
| Epochs per update | 10 | 4 |
| Learning rate | 3e-4 | 1e-4 |
| Discount gamma / GAE lambda | 0.99 / 0.95 | 0.99 / 0.95 |
| Clip range | 0.2 | 0.2 |
| Entropy coefficient | 0.01 | to confirm from the final `config.json` |

The smaller updates followed the training logs of the curriculum run, where the updates had grown far too large (approximate KL near 0.2, clip fraction near 0.5).

Tuning followed two designs:

- **Tabular:** one parameter at a time from v0 (learning rate alpha, discount gamma, epsilon decay, number of episodes), 5 seeds per value and 20 seeds for alpha, then a confirmation of the chosen value on 20 seeds never used for tuning.
- **PPO:** a sequence of experiments, each changing one design element at a time (reward terms, exploration, opponents, curriculum, filter, trap, opponent tables), mostly on seeds 0 and 1 because of compute. Every step is logged with its run folder in `docs/EXPERIMENTS.md`.

### 4.7 Evaluation metrics

- **Primary:** win rate against 3 rule bots, 200 held-out games, deterministic play.
- **Secondary:** win rate across the whole ladder, self-kills, kills and crates per game, and timeouts (to separate an agent that hides from one that fights).
- **Tabular:** whether the greedy policy solves the stage, `learned_at` (the first checkpoint from which the greedy policy always solves it), and whether it finds the shortest possible route.
- **Comparisons:** means with 95% confidence intervals across seeds; for two agents on the same games, the games only one of them won, tested with a sign test.

## 5. Results

Tabular Q-learning solves the tiny stage on every seed and learns twice as fast with alpha = 1.0, but it wins 0% of full games. PPO alone learned only to wait; with the safety filter and the training chain it wins 94.5% and 96% of games against three rule bots.

### 5.1 Tabular Q-learning on the tiny stage

Every configuration except the shortest training run solves the stage on every seed. The differences lie in how fast the greedy policy learns and whether it finds the shortest route of 7 steps, which an exhaustive breadth-first search over all action sequences confirms is the minimum.

| Parameter | Values tested (v0 in bold) | `learned_at`, mean episodes over 5 seeds | Shortest route found |
| --- | --- | --- | --- |
| Learning rate alpha | 0.01 / 0.05 / **0.1** / 0.3 / 0.5 / 1.0 | 2430 / 1280 / 970 / 640 / 790 / 540 | 5 / 5 / 4 / 3 / 5 / 5 of 5 |
| Discount gamma | 0.5 / 0.9 / 0.95 / **0.99** | 1130 / 990 / 980 / 970 | 5 / 5 / 3 / 4 of 5 |
| Epsilon decay fraction | 0.2 / 0.5 / **0.8** | 530 / 840 / 970 | 1 / 4 / 4 of 5 |
| Episodes | 300 / 1000 / **3000** | not solved / 730 / 970 | 0 / 2 / 4 of 5 |

- **Alpha has the largest effect.** With 20 seeds, alpha of 0.1 or less is clearly slower (2462, 1335 and 1008 episodes); from 0.3 up the curve is flat within the noise (662, 710, 582).
- **Confirmation on 20 new seeds (100 to 119):** alpha = 1.0 learns in 495 episodes against 998 for v0, is faster on 19 of 20 seeds (sign test p = 0.00004), and finds the shortest route on 20 of 20 seeds against 15 of 20.
- **Gamma barely matters,** because an episode lasts about 7 steps.
- **Exploration against exploitation:** the fastest epsilon decay learns soonest (530 episodes) but finds the shortest route on only 1 of 5 seeds.
- **Off-policy learning is visible in the curves:** the greedy policy solves the stage long before the success rate during training rises, because training still explores. Training success stays near 90% even with a perfect policy, since epsilon never drops below 0.05.
- **Reproducibility:** the same runs give identical numbers on two different machines and operating systems.

On the full game, the same agent (v0, seed 0, 100 games per level) wins 0% against random, noisy25 and rule bots and kills itself in 89% to 94% of games. Its state holds no crates, opponents or other bombs, so it replays a route memorised for the fixed map and walks back into its own fire. The full game needs a function approximator.

### 5.2 PPO: from waiting to winning

Each row changed one main element from the row before. Win rates are deterministic play over 200 held-out games per level, averaged over the seeds shown.

| Run | Change | Seeds | Wins vs noisy10 | Wins vs 3 rule | What the agent did |
| --- | --- | --- | --- | --- | --- |
| E2 v0 | PPO with v0 rewards, trained against random bots, 1M steps | 5 | 0% | 0% | Waited: 98.8% timeouts against random bots, 0 kills |
| E2 variants | Wait penalty, reward for surviving own bomb, more entropy, noisy25 opponents | 5 each | 0% to 4.9% | 0% | Never learned to bomb (at most 0.019 crates per game); the only wins came from walking to the gate |
| E2b | Crate reward 0.2 | 5 | 0% to 0.9% | 0% | Bombed, then died: up to 79% self-kills |
| Curriculum, death -3 | Idle bots first; death costs -3 | 2 | 0.2% | 0% | Half the self-kills, back to waiting |
| Danger map only | 2 danger planes, no filter | 2 | 58.0% | 0% | Never bombed; wins came from the gate |
| **Danger map + filter** | Safety filter on | 5 | **93.1%** | 0.2% | Really played: 7.2 crates and 0.48 kills per game |
| Aggressive mix | Larger kill and win rewards, rule and noisy10 stages alternating | 5 | 93.9% | 0.1% | Hid from rule bots: 87% timeouts |
| t17 | Timeout -3, bomb\_threat +0.2 | 2 | 90.0% | 0.75% | Reward hacking: about 55 bombs per game near rule bots, 0.12 kills |
| t18 | Timeout -3 only | 2 | 23.5% to 93% | 0% | Dying mid-game became cheaper than surviving; losses doubled |
| **t19** | Trap, mixed table, kill +3, timeout -1 | 2 | 94% / 96.5% | **48.5% / 72%** | First wins against rule bots, about 95% of them with an agent kill |
| **t20 harder** | Tables of 2, then 3 rule bots | 2 | 94% to 99% (every ladder level) | **92.5% / 92%** | Dies less in the same fights |
| **t22 (final)** | Final phase without the trap | 2 | 89% to 99% (every ladder level) | **96.0% / 94.5%** | Hunts with the filter only |

Rule bots cannot be beaten by luck: our own rule bot wins 0 of 100 games against three rule bots. Every reward change before t19 only moved the agent between hiding and dying, because a win against rule bots almost never occurred in training and there was nothing to learn from.

### 5.3 The final agent

| Agent (t22, rule-heavy, no trap) | Wins | Losses | Timeouts | Self-kills | Kills per game |
| --- | --- | --- | --- | --- | --- |
| Seed 0, vs 3 rule bots | 96.0% | 3.0% | 1.0% | 2.0% | 1.93 |
| Seed 1, vs 3 rule bots | 94.5% | 5.0% | 0.5% | 2.0% | 1.94 |

Across the whole ladder (5 levels, 1,000 games) the two seeds win 96.2% and 96.1%. About 97% of the wins include a kill by the agent itself, and timeouts stay between 0.5% and 3.5%, so the agent no longer hides.

### 5.4 Ablations

- **Filter against no filter (Section 4.4):** without the filter, an agent started from the filter agent's weights wins 66.2% against noisy10 but breaks only 1.82 crates per game; 3 of 5 seeds never bomb. With the filter: 93.1% and 7.19 crates.
- **The trap at evaluation:** switching the trap off only at evaluation drops seed 0 to 2% (t19) and 0% (t20) against rule bots, because it goes back to hiding. Seed 1 keeps 57.5% and 41.5%.
- **The trap in the final phase:** training on without it is at least as good. Over both seeds, 381 of 400 wins without the trap against 366 with it; on the same games, 33 games won only without it against 18 only with it (p = 0.049).
- **Harder tables against the same table:** 92.5% and 92% against 80% and 85.5%. On the same 200 games, 66 were won only by the harder-table agent and 28 only by the control.
- **Skipping phase 3** (t23): 90.5% and 93% against 96% and 94.5%, and still improving when it stopped, so the harder-table phase matters, not just the number of steps.
- **Deterministic against sampled actions:** sampling from the policy wins 100% against random bots but only 17.5% and 56% against rule bots (t19), against 48.5% and 72% deterministic. We report deterministic play.

### 5.5 Results still to come

- **Final PPO run on 10 seeds** of the frozen chain (about 7 to 7.5 hours per seed), with 95% confidence intervals; it replaces the 2-seed numbers above.
- **DQN** on the same observation, filter switches and evaluation protocol, side by side with PPO.
- **Figures:** tabular learning curves for alpha and epsilon decay, and PPO win rate against rule bots during training.

## 6. Discussion

Three ingredients made the difference: a constraint that removes fatal actions, a curriculum of opponents the agent can actually beat, and rewards that make winning worth more than any shortcut. Reward changes alone never got PPO past waiting or hiding.

### 6.1 Why the safety filter mattered

In Bomberman, random exploration with the bomb action is usually fatal, so the agent learns that not bombing is safest. Information alone did not fix this: the danger-map agent could see every blast coming and still never bombed. Only the filter, a constraint on the actions, made bombing safe enough to be learned, and with it the agent broke 7 crates per game.

This matches earlier work. Gao et al. found that model-free random exploration in Pommerman is typically futile and that pruning actions that lead to certain death significantly improves learning ([Gao et al., 2019a](https://doi.org/10.1609/aiide.v15i1.5220)). Huang and Ontañón showed that masking invalid actions scales where negative rewards for those actions fail ([Huang and Ontañón, 2022](https://arxiv.org/abs/2006.14171)), which is what we saw: penalties for waiting or dying moved the agent between failure modes instead of teaching it to play.

### 6.2 Lessons from reward design

- **Waiting is a strong local optimum.** Against random bots, always waiting survives 199 of 200 games and scores about -0.80, while a random agent dies after about 11 steps and scores about -1.02. Under v0, waiting was simply the best policy available to an agent that had not yet learned to bomb.
- **The price of death sets the behaviour.** With death at -1, breaking a few crates and dying paid more than surviving; with a timeout at -3, dying mid-game became cheaper than hiding to the end.
- **Shaping terms get exploited.** The bomb\_threat bonus was farmed with about 55 bombs per game near rule bots and almost no kills, so a timeout game paid more than a win. This is the specification gaming described by [Amodei et al. (2016)](https://arxiv.org/abs/1606.06565).
- **Step limits change the problem.** Stable-Baselines3 bootstraps the value of a state cut off by the step limit, so hiding until the timeout looked free. [Pardo et al. (2018)](https://proceedings.mlr.press/v80/pardo18a.html) analyse exactly this: if the limit is part of the task, timeout terminations must be treated as part of the environment. Our timeout term makes them real terminal states with a cost.

### 6.3 Curriculum and the trap

Against three rule bots the agent almost never won, so there was no signal to learn from. Mixed tables, where the two noisy bots often die on their own, gave it wins from the first stage, and harder tables then moved it up to the evaluation opponents. This is curriculum learning as surveyed by [Narvekar et al. (2020)](https://jmlr.org/papers/v21/20-212.html): a sequence of tasks that makes a target task learnable.

The trap played the role of scaffolding. Without it no agent learned to attack; with it the agent learned to hunt; and once it hunted, the trap could be removed within one 500,000-step stage with no loss. The final agent therefore needs only the danger map and the filter.

### 6.4 Comparison with existing work

Pommerman ([Resnick et al., 2018](https://arxiv.org/abs/1809.07124)) is the closest benchmark: four agents on an 11 x 11 board, six actions and an 800-step limit. It was the setting of a NeurIPS 2018 competition, which tree-search agents won ([Osogami and Takahashi, 2019](https://proceedings.mlr.press/v101/osogami19a.html)). The second-placed learning agent in the team competition combined reward shaping, curriculum learning and an action-pruning module ([Gao et al., 2019b](https://arxiv.org/abs/1905.01360)). We reached the same three ingredients independently, by testing each one against an ablation.

Our numbers cannot be compared directly with Pommerman results. Our game differs in its win condition (clearing the gate and reaching it, not only being the last alive), its power-ups, full observability, and its scripted opponents.

### 6.5 Tabular against deep reinforcement learning

The tiny stage shows the course fundamentals working exactly: an off-policy learner, a visible exploration trade-off and a provably optimal route. It also shows the limit. The tabular state is Markov only because the map is fixed, and alpha = 1.0 is best only because the stage is deterministic, so neither result carries over to the full game. The full game, with random crates, power-ups and three moving opponents, needs a function approximator that generalises across states.

### 6.6 Limitations

- **Seeds:** most PPO results use seeds 0 and 1, and the design was tuned on them. Evaluation on held-out games reduces, but does not remove, this selection effect; the 10-seed final run addresses it.
- **GPU training is not bit-identical** between runs, so PPO results are reproducible in distribution, not exactly. Tabular results are exact.
- **The filter is hand-written** and reuses the rule bot's planner. It treats crates as permanent and only knows the bombs on the board, so the final agent is a hybrid of learned and coded behaviour rather than pure reinforcement learning.
- **Several changes at once:** t19 changed four settings together (trap, mixed table, kill reward, timeout cost), so the contribution of each is not separated.
- **Scripted opponents only:** the agent never played against learning opponents or itself, and its behaviour against bots outside the ladder is untested.
- **One map size and one laptop GPU** limited the number of variants and seeds we could run.

## 7. Conclusion and future work

A PPO agent with a safety filter, trained through a chain of opponent tables, beats three rule-based bots in 94.5% to 96% of games, above our 70% target and far above our own rule bot, which wins none. Plain PPO, reward shaping and a simple curriculum all failed: the agent learned to wait, to hide or to die.

Our main findings:

1. **Constraints beat penalties for safe exploration.** Masking fatal actions made bombing learnable; seeing the danger alone and paying penalties for dying did not.
2. **A curriculum must offer winnable games.** The agent learned to beat rule bots only after training tables with one rule bot gave it wins to learn from.
3. **Scaffolding can be removed.** The trap taught the agent to hunt, and training on without it gave an agent at least as strong.
4. **Tabular Q-learning confirms the fundamentals but does not scale.** It solves the tiny stage on every seed, fastest with alpha = 1.0 because the stage is deterministic, and wins 0% of full games.

The project also produced reusable tools: a tested engine with a Gymnasium interface, a five-level opponent ladder, an evaluation protocol on held-out games, and a spectator mode that replays any evaluated game move for move.

### Future work

- **Self-play:** replace the scripted opponents with frozen copies of the agent; the observation is already written from any seat.
- **A learned filter:** train the agent to need the filter less, for example by removing it in a final phase as we did with the trap.
- **Partial observability and teams,** as in Pommerman's competition modes.
- **Separate the four t19 changes** to measure what each contributes.

## References

- Alshiekh, M., Bloem, R., Ehlers, R., Könighofer, B., Niekum, S., and Topcu, U. (2018). [Safe reinforcement learning via shielding](https://doi.org/10.1609/aaai.v32i1.11797). *Proceedings of the AAAI Conference on Artificial Intelligence*, 32, 2669–2678.
- Amodei, D., Olah, C., Steinhardt, J., Christiano, P., Schulman, J., and Mané, D. (2016). [Concrete problems in AI safety](https://arxiv.org/abs/1606.06565). arXiv:1606.06565.
- Gao, C., Kartal, B., Hernandez-Leal, P., and Taylor, M. E. (2019a). [On hard exploration for reinforcement learning: A case study in Pommerman](https://doi.org/10.1609/aiide.v15i1.5220). *Proceedings of the AAAI Conference on Artificial Intelligence and Interactive Digital Entertainment (AIIDE-19)*, 15(1).
- Gao, C., Hernandez-Leal, P., Kartal, B., and Taylor, M. E. (2019b). [Skynet: A top deep RL agent in the inaugural Pommerman team competition](https://arxiv.org/abs/1905.01360). *4th Multidisciplinary Conference on Reinforcement Learning and Decision Making (RLDM)*.
- Huang, S., and Ontañón, S. (2022). [A closer look at invalid action masking in policy gradient algorithms](https://arxiv.org/abs/2006.14171). *The International FLAIRS Conference Proceedings*, 35.
- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236). *Nature*, 518(7540), 529–533.
- Narvekar, S., Peng, B., Leonetti, M., Sinapov, J., Taylor, M. E., and Stone, P. (2020). [Curriculum learning for reinforcement learning domains: A framework and survey](https://jmlr.org/papers/v21/20-212.html). *Journal of Machine Learning Research*, 21(181), 1–50.
- Osogami, T., and Takahashi, T. (2019). [Real-time tree search with pessimistic scenarios: Winning the NeurIPS 2018 Pommerman competition](https://proceedings.mlr.press/v101/osogami19a.html). *Proceedings of the Eleventh Asian Conference on Machine Learning*, PMLR 101, 583–598.
- Pardo, F., Tavakoli, A., Levdik, V., and Kormushev, P. (2018). [Time limits in reinforcement learning](https://proceedings.mlr.press/v80/pardo18a.html). *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80, 4045–4054.
- Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., and Dormann, N. (2021). [Stable-Baselines3: Reliable reinforcement learning implementations](https://jmlr.org/papers/v22/20-1364.html). *Journal of Machine Learning Research*, 22(268), 1–8.
- Resnick, C., Eldridge, W., Ha, D., Britz, D., Foerster, J., Togelius, J., Cho, K., and Bruna, J. (2018). [Pommerman: A multi-agent playground](https://arxiv.org/abs/1809.07124). *Joint Proceedings of the AIIDE 2018 Workshops*, CEUR Workshop Proceedings 2282.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. (2017). [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347). arXiv:1707.06347.
- Sutton, R. S., and Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Towers, M., Kwiatkowski, A., Terry, J., et al. (2024). [Gymnasium: A standard interface for reinforcement learning environments](https://arxiv.org/abs/2407.17032). arXiv:2407.17032.
- Watkins, C. J. C. H., and Dayan, P. (1992). [Q-learning](https://doi.org/10.1007/BF00992698). *Machine Learning*, 8, 279–292.

## Appendix A. Reproducibility

Every result in this report can be rerun from the repository with the commands below (Python 3.12). Each run writes its own folder under `runs/` with its resolved `config.json`, a `meta.json` holding the seed, the git commit, whether the working tree had uncommitted changes and every package version, its metrics and its saved model. Kept runs are listed with their folders in `docs/EXPERIMENTS.md`.

| Step | Command |
| --- | --- |
| Install | `pip install -r requirements.txt` |
| Run the test suite (826 tests) | `python -m unittest discover -s tests` |
| Tabular sweep, 5 seeds | `python -m rl.sweep_tabular` |
| Alpha with 20 seeds | `python -m rl.sweep_tabular --plan experiments/tabular/alpha.json --seeds 20` |
| Tabular confirmation on new seeds | `python -m rl.sweep_tabular --plan experiments/tabular/confirm_alpha.json --first-seed 100 --seeds 20` |
| Tabular learning curves | `python -m rl.plot_tabular runs/<sweep folder>` |
| PPO plan (several seeds and variants) | `python -m rl.run_ppo_seeds <plan.json>` |
| Evaluate a trained agent with the protocol | `python -m rl.eval_protocol --run <run folder>` |
| PPO learning curves | `python -m rl.plot_ppo runs/<plan folder>` |
| Watch a trained agent play | `python -m ui --agent <run folder> --seed N` |

Tabular runs give identical numbers on any machine. PPO runs trained on a GPU match in distribution, not bit for bit.

## Appendix B. Team contributions

| Member | Contributions |
| --- | --- |
| Jan | The first playable engine and its original tests; DQN agent and the PPO comparison |
| Basel | Multi-character engine and game rules, game window and spectator mode, Gymnasium wrapper, opponent ladder, training and evaluation tooling, power-ups, danger map, safety filter and trap, and every PPO experiment |
| Joelle | Random and rule-based bots with the match and evaluation scripts, the tabular Q-learning experiments (sweep, learning curves, confirmation, full-game test), and this report |

## Appendix C. Use of AI tools

We used Claude (Anthropic) throughout the project. It wrote most of the code and tests from specifications we reviewed, checked each change on a clean copy of the repository, and helped analyse training logs. This report was drafted with Claude from the team's work log and then edited by the team. Every design decision, experiment run and merge was made by a team member, and every member reviewed the code they submitted.

## Before submission (remove this section from the final version)

- [ ] Replace the 2-seed PPO numbers with the 10-seed final run, with 95% confidence intervals
- [ ] Add the DQN results and a PPO against DQN comparison table
- [ ] Add figures: tabular learning curves (alpha, epsilon decay) and PPO win rate against rule bots during training
- [ ] Check the final reward values and the entropy coefficient against the final run's `config.json`
- [ ] Commit the final PPO plan files to `experiments/ppo/` and keep the final models where the lecturer can reach them
- [ ] Ask the lecturer how AI use should be stated
- [ ] Export with Arial 12, 1.5 line spacing and one-inch margins, and check the length is 8 to 20 pages without references
