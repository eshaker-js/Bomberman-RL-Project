# DQN vs PPO on the final ten seeds

**PPO wins the agreed comparison.** Against three rule bots, PPO won 1,833 of 2,000 games (91.65%) and DQN won 1,550 (77.50%). The gap was 14.15 percentage points. DQN clears the project's 70% target on average, with eight seeds above it. This compares the two recipes we ran. We did not search for the best possible DQN settings.

## Official win rates (%)

Each row uses the final D22 model, including seeds whose intermediate checkpoints scored better. Each level has 200 games per seed. The overall column gives each level equal weight. Time is the sum of the four phases' recorded wall seconds, rounded once per seed.

| DQN seed | Time (h:mm:ss) | Random | Noisy50 | Noisy25 | Noisy10 | Rule | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 7:31:13 | 51 | 71 | 78.5 | 92 | 81.5 | 74.8 |
| 1 | 7:26:08 | 32.5 | 37 | 46.5 | 67.5 | 84 | 53.5 |
| 2 | 7:25:41 | 16.5 | 25.5 | 49 | 79 | 73.5 | 48.7 |
| 3 | 7:25:06 | 33 | 39.5 | 52 | 84.5 | 83 | 58.4 |
| 4 | 7:14:21 | 49 | 38.5 | 48 | 76.5 | 83 | 59 |
| 5 | 7:03:48 | 80 | 75 | 76 | 88 | 88.5 | 81.5 |
| 6 | 6:02:29 | 9.5 | 16 | 44 | 86.5 | 63 | 43.8 |
| 7 | 6:04:00 | 24.5 | 33.5 | 41 | 71.5 | 73.5 | 48.8 |
| 8 | 6:04:30 | 36 | 43.5 | 38 | 70 | 68.5 | 51.2 |
| 9 | 6:05:43 | 31.5 | 44.5 | 72 | 84.5 | 76.5 | 61.8 |
| **DQN mean** | **6:50:18** | **36.35** | **42.40** | **54.50** | **80.00** | **77.50** | **58.15** |
| **PPO mean** | — | **86.00** | **87.90** | **92.20** | **95.50** | **91.65** | **90.65** |

The 95% Student t interval for the mean rule-bot win rate across ten training seeds is **71.8–83.2%** for DQN and **89.4–93.9%** for PPO (9 degrees of freedom). The same 200 evaluation seeds recur across models. The unit for these intervals is the trained model. [Basel's PPO data](figures/data/evals.csv) give 91.65% and 90.65% before rounding to 91.7% and 90.7%.

**Where DQN lost games.** Against random bots, all 1,273 non-wins were timeouts. Against rule bots, DQN had 219 timeouts, 225 losses and 6 draws. It averaged 0.036 kills per game against random bots and 1.70 against rule bots. In the full random-bot replay, the last opponent died between steps 7 and 46 (median 14) in every timeout. All 1,273 repeated a post-combat board state, with a period of one step in 981 games. The gate was observed open in 898 timeouts. The [December 20 replay notes](history.md) describe the same pattern in a sample of 100 timeouts and give one example (DQN seed 0, map 1,000,025). Seed 5 reached 80% against random bots while seed 6 reached 9.5%. Both count in the mean.

**Do occasional random moves help?** On the same 200 random-bot maps with all ten D22 models, replacing DQN's action with a uniformly sampled allowed action on 10% of post-combat steps increased wins from 727 (36.35%) to 1,632 (81.60%). Of the original timeouts, 926 became wins, while 21 original wins became timeouts. The control using the same random draws and waiting on other steps when allowed won 364 games (18.20%). The large difference supports a contribution from DQN's own actions when combined with the random moves. Of the 368 remaining DQN timeouts with random moves, 361 still reached an open gate. See the [paired results and replay procedure](../experiments/dqn/DIAGNOSTICS.md#standing-still-control) and [every game](figures/data/dqn/random_moves/games.csv).

## How to check the numbers

From the repository root, run `python experiments/dqn/report.py`. It checks the 200 map IDs per level and the outcome counts in each DQN [games and protocol pair](figures/data/dqn/), then prints both tables using PPO's final filtered arm. It reads saved results only. Add `--plot` to redraw the figure with Matplotlib.

![Training validation by phase. Thin lines show each DQN seed. Thick lines show the ten-seed DQN and PPO means.](figures/dqn_ppo_training.png)

[Validation data](figures/data/dqn/training_curves.csv) cover all 620 DQN measurements. Each point uses maps 2,000,000–2,000,049 at phase start, every 500,000 transitions and phase end. D13 plays noisy25, then the other phases play rule bots. The trap is on in D19 and D20. The panels restart the horizontal axis because the conditions change at phase boundaries. Only the separate 1,000-game protocol determines the final score.

## Comparison checklist

The [December 9 agreement](history.md) fixes the judging and seed count and leaves training choices open. Jan's December 16 entry marked the starting recipe and fixed settings provisional. Basel's handoff then explicitly asked to finish seeds 5–9 unchanged.

| Item | Evidence and choices |
|---|---|
| 1. Game | Both use `GAME_RULES` through `BombermanGymEnv`. Fuse and flames last four ticks, bomb capacity tops out at three, and games end at 800 steps. |
| 2. Protocol | Both use `rl.eval_protocol` with three bots of one level at a time, the five levels above, deterministic play and maps 1,000,000–1,000,199 at every level. The scripted rule bot itself won 0.5% against rule bots on these maps ([baseline](EXPERIMENTS.md)). |
| 3. Loader | The custom PyTorch model uses `model.pt`. The shared loader selects `DQNPolicy.reset/act` with greedy masked actions and zero exploration. No separate DQN scoring path. |
| 4. Held-out seeds | `check_training_seed` checks environment starts, including resumes. `DQNEnvFactory` wraps resets in `TrainingSeedGuard`. Both evaluation ranges, 1,000,000–2,999,999 inclusive, are reserved. |
| 5. Ten seeds | Seeds 0–9 ran the same four plans. Every phase reached its budget. The next phase loaded the same seed's final weights, verified by SHA-256. |
| 6. PPO compatibility | The DQN addition kept the PPO rollout default and loader branch. The engine, rewards, observation, safety code and PPO trainer were unchanged. See `tests/test_final_plans.py` and `tests/test_train_dqn.py`. |
| 7. Reporting | [Run index](figures/data/dqn/runs.csv) lists source folders, commits, dirty flags, times, transition counts, model hashes and protocol folders. The local handoff archive preserves the run files. |
| 8. Tuning | The record below covers the configurations we ran. A DQN hyperparameter sweep remains a limitation. The earlier PPO curriculum experiments are not a DQN sweep. |
| 9. Spectator | Tested all ten trained models on rule-bot game 0. Outcomes and lengths matched the game CSVs. Tested PPO seed 0 alongside DQN seed 9, agent selection, Tab, pause and result menus, game 0 and scale 2 with SDL's headless driver. |

### Budget and provenance

| Agent | Transitions per seed | Machine | Recorded time |
|---|---:|---|---|
| DQN | 28,983,296 | RTX 5060, i7-11700, 16 GB RAM | 68 h 23 min across the ten complete chains |
| PPO | 28,983,296 | RTX 3050 laptop | About 63 h of laptop compute reported by Basel, with earlier runs reused |

DQN time includes validation and checkpoint writes. It excludes separate official evaluations, downtime and discarded work. The PPO total covers a different mix of reused work, so the totals are unsuitable for a speed comparison. DQN used Python 3.13.2, PyTorch 2.15.0+cu132, Gymnasium 1.4.0, NumPy 2.5.5, SB3 and sb3-contrib 2.9.2.

- **Seeds 0–4** recorded `725fa74` with uncommitted changes for training and evaluation. `808596a` is the first commit containing the implementation. The saved configs match the plans with the runtime exception below and seed-specific model paths. The dirty runs have no source snapshot proving byte-for-byte identity with that commit. Checking out clean `725fa74` alone would omit DQN.
- **Seed 5** recorded clean `1700ecf`. **Seeds 6–9** recorded clean `6809b7c`. The training and evaluation paths match `808596a` on both clean revisions.
- **Restarts** occurred at 1M transitions in seed 0 D13 (eight in-process environments switched to eight subprocesses) and seed 6 D22 (interruption after 1.24M, last 240k repeated). The trainer restores weights, optimizer, replay, counters and RNG state, then resets unfinished episodes on fresh training seeds. CUDA reruns need not match bit for bit.

## What we tried and why

We kept the 20 base channels plus two danger channels and the cautious filter throughout, matching the successful PPO recipe. The mask applies to exploration, greedy moves and the next-state target. The trap forces selected bombs only during the middle two phases. Optional filter-off evaluations are outside this comparison. The shared protocol does not offer stochastic DQN play.

| Phase | Transitions | Opponents | Trap |
|---|---:|---|---|
| D13 | 6,995,968 | Idle, then noisy25, then noisy10 | Off |
| D19 | 5,996,544 | Alternate noisy10 with one rule and two noisy10 | On |
| D20 | 7,995,392 | Alternate noisy10 with two rule and one noisy10, then with three rule | On |
| D22 | 7,995,392 | One noisy10 stage followed by three rule stages, repeated four times | Off |

The [four JSON plans](../experiments/dqn/) give all rewards and stage lengths. D13 uses win +1, kill +0.3, step −0.001 and no separate timeout penalty. Later phases use +3, +3, −0.003 and timeout −1. Each phase after D13 copies the previous online weights to both networks and starts fresh Adam and replay state.

**Standard DQN v0, all ten seeds.** SmallGridCNN (32/64/64 channels, 256 features), one hidden layer of 256 and six action values. Adam at 0.0001, discount 0.99, Huber loss, gradient norm cap 10, 500k replay slots, one batch of 256 every 16 transitions after 50k warm-up, hard target copy every 40k. D13 starts with uniform allowed moves during warm-up and decays epsilon from 1 to 0.05 over the first 1M transitions. Later phases use the loaded policy from the start and decay from 0.2 to 0.05 over 500k. No Double DQN or mid-run retuning. Keeping one setting makes seed variation interpretable. PPO informed the shared recipe, so this comparison cannot isolate the effect of the algorithm alone.

**Engineering checks on December 13, seed 0.** The [smoke plan](../experiments/dqn/smoke.json) ran on CUDA for 6,000 transitions with a pause at 3,000. It completed 1,250 updates and won 3 of 25 test games. It was excluded from the final ten. The throughput benchmark used D13 with 50k replay, a 5k warm-up, 2k settling steps and 20k timed transitions (20,004 at 12 environments). It measured runtime rather than playing strength.

| Device, environments, Torch threads | noisy10 t/s | rule t/s |
|---|---:|---:|
| CUDA, 8 in process, 1 | 1,178 | 590 |
| CUDA, 8 subprocesses, 1 | 1,567 | 1,270 |
| CUDA, 12 subprocesses, 1 | 1,725 | 1,417 |
| CUDA, 4 in process, 1 | 1,126 | 551 |
| CPU, 8 in process, 4 | 163 | 142 |

Two noisy10 repeats at eight environments gave 1,175 and 1,125 t/s in process versus 1,596 and 1,596 in subprocesses. Eight workers preserve the reference environment count and fit the phase budgets. Twelve were faster in the benchmark but do not divide all the phase lengths evenly.

### Development experiments after D22

The [development record](../experiments/dqn/DIAGNOSTICS.md) reports five inference-time experiments on maps 2,000,000–2,000,049. On those maps, greedy DQN won 37.8% against random bots and 75.2% against rule bots. Uniform masked random play won 98.2% against random bots and 0% against rule bots. Using the network during combat and switching to uniform masked actions once the opponents died won 98.6% and 74.6%, respectively. This control shows that on these development maps, the filter and random actions can often finish games against weak bots.

Experiment 6 started three continuations from each of D22 seeds 0–2. D23 refers to arm A, which kept the D22 reward and used 3 million extra transitions on a schedule that included random, noisy25 and rule bots. On the same 150 development rule-bot games per arm, D22 won 111 (74.0%) and D23 won 115 (76.7%). D23 gained 25 wins and lost 21, and two of three seeds won fewer games. On the five-level development ladder, D22 averaged 57.07%, D23 averaged 89.60%, a +10 win reward averaged 78.67%, and gate-distance shaping averaged 85.07%. Both reward variants trailed arm A. See [all variants and paired results](../experiments/dqn/DIAGNOSTICS.md#experiment-6-three-seed-continuation).

**Did the opponent schedule help?** A matched 3-million-transition continuation using the D22 opponent sequence won 458 of 750 development games (61.07%), up from 428 (57.07%) before continuation. D23 won 672 (89.60%) on the same games, 28.53 percentage points above the old schedule, with gains on all three seeds overall. The largest gap was against random bots (92.00% vs 38.67%). This supports an effect of the changed opponent schedule at the matched budget. Against rule bots, D23 won 115 of 150 (76.67%) and the old schedule won 103 (68.67%), with deltas that varied by seed. The [control details and paired results](../experiments/dqn/DIAGNOSTICS.md#old-schedule-continuation-control) describe the rounded D22 stages and shared reset schedule.

We used maps 2,000,000–2,000,049 for development validation and pilot selection. The official scores use the final ten D22 models on maps 1,000,000–1,000,199. The standing-still control reuses the official random-bot maps for diagnosis. The continuation results are exploratory.

## Reproduction and handoff

Use the repository root and the dependencies above. Replace `<s>` with the same seed (0–9) on all four lines. Replace each directory placeholder with the folder printed by that phase. Each phase starts from the previous phase's **final** file.

```text
python -m rl.train_dqn --config experiments/dqn/d13_filter.json --seed <s>
python -m rl.train_dqn --config experiments/dqn/d19_trap_mixed.json --seed <s> --init-model <D13>/model.pt
python -m rl.train_dqn --config experiments/dqn/d20_harder.json --seed <s> --init-model <D19>/model.pt
python -m rl.train_dqn --config experiments/dqn/d22_rule_heavy_notrap.json --seed <s> --init-model <D20>/model.pt
python -m rl.eval_protocol --run <D22>
python -m ui --agent <D22> --eval-game 0 --scale 2
python -m ui --agent runs/ppo_final/filter/seed0 --agent2 <D22> --eval-game 0 --scale 2
```

The ten final D22 models are available on the [dqn-final-v1 release](https://github.com/eshaker-js/Bomberman-RL-Project/releases/tag/dqn-final-v1). See [MODELS.md](MODELS.md#dqn-dqn_final-played-with-the-filter) for the download and per-seed hashes. Extract the archive under `runs/` and use `runs/dqn_final/seed<N>/` as `<D22>` to evaluate or watch a model. The release includes the final phase's configs, metadata and validation curves. The models from the continuation experiments (D23, the two reward variants and the old-schedule control) are not published. Their hashes and per-game results are in the repository. The CSVs in this repository suffice to reproduce the comparison and chart.
