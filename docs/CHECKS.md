# Checks behind the report

Most numbers in the final report come from [EXPERIMENTS.md](EXPERIMENTS.md), [MODELS.md](MODELS.md) and [DQN.md](DQN.md). While we corrected the report on 27 December we ran some extra checks on the finished agents and went back to the training logs. This page lists those numbers, the file each one is in, and the command that makes it again.

Every number below is printed by

```
python experiments/checks/report_numbers.py
```

It only reads the CSVs in [figures/data/checks](figures/data/checks/) and the other data folders. It loads no model and takes a few seconds.

## Before you rerun a check

- Run everything from the repository root, with the packages from `requirements-lock.txt`.
- Download both PPO zips from [MODELS.md](MODELS.md) and unpack them under `runs/`, so that `runs/ppo_final/filter/seed0` and `runs/ppo_final/nofilter/seed0` exist.
- Everything ran on the CPU of a 4-core Linux machine, on the game and training code of commit eb5253c. The new maps A and the official seed 7 games used torch 2.16.0 and numpy 2.5.3, everything else torch 2.15.0 and numpy 2.5.5.
- The most likely action gives the same games every time. Sampled moves depend on the torch version.
- A smaller `--games` value plays the first maps of the same list, so its rows match the first rows of the saved CSV.

## 1. The final agents on new maps

The official evaluation uses maps 1,000,000 to 1,000,199. We had compared designs on those maps too, so we repeated the test against three rule bots on maps nobody had used. We did it twice, on two sets of 200 maps.

| Maps | Win rate, 10 seeds | 95% CI | Per seed (0 to 9) | Games |
|---|---|---|---|---|
| Official, 1,000,000 to 1,000,199 | 91.65% | 89.4 to 93.9 | 96, 94.5, 91, 91.5, 87, 95, 94, 87.5, 88.5, 91.5 | [final_games.csv](figures/data/checks/final_games.csv) |
| **New set A, 1,001,000 to 1,001,199 (the one in the report)** | **92.05%** | 90.3 to 93.8 | 92.5, 95, 92, 92.5, 88.5, 95.5, 94, 91, 88, 91.5 | [new_maps_a_games.csv](figures/data/checks/new_maps_a_games.csv) |
| New set B, 1,010,000 to 1,010,199 | 93.15% | 90.0 to 96.3 | 97, 95.5, 91, 96.5, 83.5, 97, 94.5, 94.5, 88.5, 93.5 | [new_maps_b_games.csv](figures/data/checks/new_maps_b_games.csv) |

The report uses set A. Two separate checks each picked their own maps, and A was the one with a saved file for every game when the report was corrected. For B we first had only the totals and played all 2,000 games again. The wins per seed came out the same. B is a little higher and says the same thing: the agents are not tuned to the official maps.

From t17 on we picked every design by looking at seeds 0 and 1. Seeds 2 to 9 alone win 90.75% on the official maps (95% CI 88.3 to 93.2).

```
python -m rl.eval_protocol --run runs/ppo_final/filter/seed0 --levels rule --seed-offset 1000
python -m rl.eval_protocol --run runs/ppo_final/filter/seed0 --levels rule --seed-offset 10000
```

Same for seeds 1 to 9. The CSVs hold the main columns of each run's `games.csv`.

`final_games.csv` also gives the kills and deaths in the report: 1.93 kills per game, an own kill in 97% of the wins, and 122 deaths, 71 of them from an opponent's fresh bomb (45) or a fresh blast shared with an opponent (26).

## 2. Random moves with the filter

Is the filter playing the game? An "agent" that picks any allowed move at random, 200 official games per level:

| random | noisy50 | noisy25 | noisy10 | rule |
|---|---|---|---|---|
| 96% | 96% | 95.5% | 84% | 0% |

```
python experiments/checks/random_moves.py --out random_moves.csv
```

The random moves come from numpy's `default_rng(0)`, started again for each level. Data: [random_moves.csv](figures/data/checks/random_moves.csv).

## 3. PPO seed 7 against weak bots

Seed 7 wins 87.5% against rule bots but only 24.5% against random bots. The replay shows why: in all 151 timeouts the bots were already dead, in 134 of them the gate was open, and in 147 the agent spent the last 200 steps on a single cell.

| Opponents | Moves | Wins of 200 |
|---|---|---|
| random | most likely | 49 |
| random | sampled | 200 |
| random | most likely until all bots are dead, then sampled | 200 |
| noisy50 | sampled | 199 |
| rule | most likely | 175 |
| rule | sampled | 159 |

```
python experiments/checks/stuck_games.py --run runs/ppo_final/filter/seed7 --moves top --out top.csv
python experiments/checks/stuck_games.py --run runs/ppo_final/filter/seed7 --moves sampled --out sampled.csv
python experiments/checks/stuck_games.py --run runs/ppo_final/filter/seed7 --moves sampled_after_kills --out after.csv
python -m rl.eval_protocol --run runs/ppo_final/filter/seed7 --levels random noisy50 rule --stochastic
```

Sampling uses torch seed 0. `--moves top` takes a few minutes, because 151 of its games run to step 800. Data: [seed7_stuck.csv](figures/data/checks/seed7_stuck.csv) (replays) and [seed7_games.csv](figures/data/checks/seed7_games.csv) (`rl.eval_protocol`).

**The same test as for DQN.** Jan's test with a few random moves ([DQN.md](DQN.md)), here with PPO seed 7 on the same 200 maps against 3 random bots, with 5% random allowed moves once all bots are dead (his DQN test used 10%):

| After the last bot dies | Wins of 200 |
|---|---|
| as trained, most likely move | 49 |
| 5% random allowed moves, the rest from the agent | 198 |
| the same random draws, standing still in between when allowed | 15 |

149 of the 151 timeouts became wins and no win was lost. Standing still with the same draws wins far less, so the agent's own moves do most of the work. This is one seed and one opponent level.

```
python experiments/dqn/dqn_random_moves_test.py --run runs/ppo_final/filter/seed7 --chance 0.05
```

We ran it on 27 December on commit `eb5253c`. On 31 December we ran it again with the script that is in the repo now, and all 600 games were identical. Data: [ppo_seed7_random_moves](figures/data/checks/ppo_seed7_random_moves/).

## 4. What the networks know about danger

`danger_check.py` asks both networks for their first choice before the filter acts, on steps where the filter blocks something. Three rule bots, official maps.

| | Trained with the filter | Trained without | Random choice |
|---|---|---|---|
| First choice is blocked, same positions (20 games per seed) | 40% | 19% | 38% |
| First choice is blocked, each in its own games | 40% | 4% | 38% / 45% |
| Alive 9 steps after an own bomb it could escape, filter off | 16.3% of 2,449 | 94.8% of 4,263 | 4.8% of 1,999 |

Also from these games:

- The filter overrules the filter-trained agent on 19.4% of its steps.
- With the filter off that agent wins 0 of 2,000 games. Filtering only the bomb action, or only the moves, gives 0 of 1,000 each.
- The agent trained without the filter died on the same step as a bot it killed in 182 of its first 200 games (20 per seed). In 768 of the 999 games it did not win, its last action was a bomb the filter would have blocked.

```
python experiments/checks/danger_check.py --filter-run runs/ppo_final/filter/seed0 --nofilter-run runs/ppo_final/nofilter/seed0 --player filter --test-filter on --games 30 --out danger.csv
```

The saved file has, for each seed 0 to 9: `filter on` 30 games, `filter off` 200, `filter bomb` 100, `filter moves` 100 and `nofilter off` 100. Data: [danger_check.csv](figures/data/checks/danger_check.csv), one row per game. The columns are explained at the top of the script.

The random choice in the last row plays the 200 official maps ten times, with random seeds 0 to 9, and picks one of all six actions every step. 95 of its 1,999 bombs with a way out were survived. On 1,200 other maps (from 3,000,000) it was 49 of 1,207 (4.1%). One round of 200 maps is too small for this: seed 0 alone gives 7.2%. Data: [random_bombs.csv](figures/data/checks/random_bombs.csv).

```
python experiments/checks/random_bombs.py --out random_bombs.csv
python experiments/checks/random_bombs.py --out more_maps.csv --first-map 3000000 --games 1200 --noise-seeds 2
```

## 5. The models t19 started from

Could the agent already win at t19's mixed table before it was trained there? We played its two start models (t13 `danger_filter`, seeds 0 and 1) with sampled moves, as in training, on maps from 8,000,000.

| Table | Trap | Wins |
|---|---|---|
| 1 rule + 2 noisy10 | off | 15 of 240 (6.3%) |
| 1 rule + 2 noisy10 | on | 21 of 240 (8.8%) |
| 3 rule bots | off | 1 of 120 (0.8%) |

```
python experiments/checks/mixed_table.py --run runs/<t13 danger_filter seed 0 run> --table rule noisy10 noisy10 --games 120 --torch-seed 0
python experiments/checks/mixed_table.py --run runs/<t13 danger_filter seed 0 run> --table rule noisy10 noisy10 --games 120 --torch-seed 0 --trap
python experiments/checks/mixed_table.py --run runs/<t13 danger_filter seed 0 run> --table rule rule rule --games 60 --torch-seed 0
```

**These start models are not in the release.** To repeat this you first have to train phase 1 ([REPRODUCE.md](REPRODUCE.md)), and a retrained model will give different counts. We only kept the totals ([start_models.csv](figures/data/checks/start_models.csv)). The script here is a cleaned-up version of the one we used. We tested it on the released models, not on the t13 ones.

## 6. Numbers from the training logs

The raw run folders are too big for the repository, so `training_logs.py` turns them into small tables. They cover 155 PPO runs from 24 November to 15 December: the tuning runs, the final runs and the arm without the filter. Not covered: the pilot and t17 seeds 2 to 4, which we stopped early.

```
python experiments/checks/training_logs.py runs/<plan folder> [more folders] --out-dir <folder>
```

| Number | Value | File |
|---|---|---|
| t18 wins against 3 rule bots in training | 6 of 10,492 (seed 0: 2 of 5,288, seed 1: 4 of 5,204) | [training_stages.csv](figures/data/checks/training_stages.csv) |
| t18 seed 0 against noisy10 in training | 92.6% | same |
| t19 first mixed-table stage | 6.5% and 4.3% | same |
| No-filter arm, wins against 3 rule bots in training | 20 of 1,063,177 | same |
| No-filter arm on the mixed table | at most 1.7% in any stage | same |
| t20 control on its mixed table | 91% to 95% per stage | same |
| t17 per game against rule bots | about 52 bombs near an opponent, 0.12 kills | same |
| No-filter arm, first 50,000 steps against bots that never bomb | lost 15,872 of 15,874 (with the filter: 0 of 734) | [idle_stage.csv](figures/data/checks/idle_stage.csv) |
| Update size before we changed the settings (curriculum runs, last two stages) | KL 0.15 to 0.21, clip fraction 0.43 to 0.55 | training_stages.csv |
| Update size after | median KL 0.005 to 0.011 per run | [training_updates.csv](figures/data/checks/training_updates.csv) |
| Randomness left with the first settings | entropy 0.02 and 0.01 at the end for seeds 2 and 4, 0.49 to 0.83 for the others | same |
| E2, how often surviving an own bomb was rewarded in the first 50,000 steps | 1 to 3 times per 100 games | [survival_bonus.csv](figures/data/checks/survival_bonus.csv) |
| A passive agent against 3 rule bots | dead after 38 steps on average | [early_evals.csv](figures/data/checks/early_evals.csv) |

"Bombs near an opponent" is the logged `bomb_threat` reward divided by 0.2, its value per bomb. An update can include games from two stages when the stage changes, so counts per stage can be off by a few games.

## 7. What each ending pays

`report_numbers.py` adds up the rewards of the typical endings, plain and with the discount of 0.99. The t17 and t18 sums come from the logs ([training_endings.csv](figures/data/checks/training_endings.csv)). The rest follows from the reward settings. It spreads the step rewards evenly over the game, so read the results as approximate.

The idle row is seed 0 of the curriculum run in its last 500,000 steps against idle bots: 3.4 crates per game, dead at step 83 on average, -0.464 per game ([idle_stage.csv](figures/data/checks/idle_stage.csv)). In t18 the games that ended in death paid -2.83, so by about step 350 a game had collected +0.17. Hiding on from there pays the rest of the -5.05, which is -5.2.

| Experiment | Ending | Plain | Discounted |
|---|---|---|---|
| Pilot | wait 800 steps | -0.80 | -0.10 |
| Pilot | die after 11 steps | -1.01 | -0.91 |
| Idle stage | wait 800 steps | -1.0 | -0.12 |
| Idle stage | break 3 crates and die at about step 80 | -0.46 | -0.05 to -0.2, depending on when the crates break |
| t17 | drop bombs near rule bots until the timeout | +10.6 | +1.7 |
| t18 | hide until the timeout | -5.05 | -0.26 |
| t18, from step 350 | hide on | -5.2 | -0.5 |
| t18, from step 350 | die now | -3.00 | -3.00 |

## 8. Statistics

- **Paired tests** (exact McNemar test on the maps only one side won, three rule bots, seeds 0 and 1): t20 harder tables against the same table 66 / 28 (p = 0.0001; seed 0 p = 0.0005, seed 1 p = 0.07). t22 without against with the trap 33 / 18 (p = 0.049). t23 short against full recipe, seed 0 7 / 18 (p = 0.043) and seed 1 10 / 13 (p = 0.68). The t20 agents played with the trap on. Data: [tuning_games.csv](figures/data/checks/tuning_games.csv).
- **PPO against DQN**, three rule bots, ten seeds each: Welch's t = 5.2, p = 0.0002. Data: [evals.csv](figures/data/evals.csv) and [the DQN games](figures/data/dqn/).
- **Forgetting** in phase 3: each noisy10 stage cost PPO 12 to 22 points against rule bots (mean 17) and DQN 5 points on average. This uses the 50 validation games after every stage, averaged over the seeds. Data: [training_curves.csv](figures/data/training_curves.csv) and [the DQN one](figures/data/dqn/training_curves.csv).

## 9. The trap after phase 2

How much did the agent lean on the forced bomb right after phase 2 (t19)? The ten phase 2 models against three rule bots, 200 official games per seed, most likely action:

| Trap | Mean | Seed 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| on | 46.05% | 48.5 | 72 | 60.5 | 71.5 | 2 | 36.5 | 76.5 | 24 | 29.5 | 39.5 |
| off | 16.3% | 2 | 57.5 | 31.5 | 9.5 | 1.5 | 21.5 | 0 | 10 | 5 | 24.5 |

```
python -m rl.eval_protocol --run runs/<phase 2 run> --levels rule --trap-bomb off
```

- Trap off is new: 2,000 games at commit 725fa74 ([t19_trap_off_games.csv](figures/data/checks/t19_trap_off_games.csv)). Seeds 0 and 1 had the same test on 3 December, and all 400 games came out the same.
- Trap on was not played again. Those are the evaluations we already had of the same models, on the same maps ([evals.csv](figures/data/evals.csv), phase 2).
- With the trap on, seeds 0 and 1 won 241 of 400 games, 233 of them (97%) with a kill of their own ([t19_trap_on_games.csv](figures/data/checks/t19_trap_on_games.csv), the evaluations of 3 December).
- **The phase 2 models are not in the release**, which only has the models after phase 4. They are on the laptop that trained them. Without them you first have to train phases 1 and 2 ([REPRODUCE.md](REPRODUCE.md)), and retrained models can give quite different numbers (section 10).

## 10. t19 with one change removed

t19 changed four things at once: the mixed table (1 rule bot and 2 noisy10), the trap, a bigger kill reward and a smaller timeout cost. On 27 and 28 December we trained it again without the table and again without the trap, four seeds each, with everything else the same. Two seeds of the unchanged t19 ran on the same machine as a control.

Wins against three rule bots, 200 official games per seed, most likely action:

| Version | Tested | Seed 0 | 1 | 2 | 3 | Learned |
|---|---|---|---|---|---|---|
| t19 unchanged (control) | trap on, as trained | 24.5 | 36 | | | 2 of 2 |
| | trap off | 16 | 2 | | | |
| Without the mixed table (3 rule bots instead) | trap on, as trained | 3.5 | 1 | 1 | 1.5 | **0 of 4** |
| | trap off | 2.5 | 0.5 | 0 | 0 | |
| Without the trap | trap off, as trained | 0.5 | 4 | 0 | 1 | **0 of 4** |
| | trap on | 1.5 | 4 | 1 | 1 | |

We fixed the rule before the runs started: a seed learned if it wins at least 20% as it was trained. Of the ten original t19 seeds nine pass (section 9, trap on).

- **In our runs t19 needed both the table and the trap.** None of the eight runs without one of them got past 4%, with the trap on or off in the test.
- **How sure is this?** Four failures out of four against nine of ten give p = 0.005 (one-sided Fisher test), but those ten ran on another machine. Against the two controls alone it is p = 0.07. More steps might also have helped.
- **How much each one adds is unknown.** The control got 24.5% and 36%, while the same two seeds got 48.5% and 72% on the laptop. Same code, settings and start models, so a rerun of this phase can land far from the first run. The runs start to differ after the first training update on the GPU.
- **The control still leans on the trap** at this point: seed 1 drops from 36% to 2% without it.
- We did not test the kill reward and the timeout cost on their own. Every run had them.

```
python -m rl.run_ppo_seeds experiments/ppo/t19_ablation/t19abl_seed0.json
python -m rl.eval_protocol --run runs/<run folder> --levels rule --trap-bomb off
```

The five plans are in `experiments/ppo/t19_ablation/`. They start from the phase 1 models, which are not in the release, so you first have to train phase 1 ([REPRODUCE.md](REPRODUCE.md)) and put its folder in `start_from`. `--trap-bomb on` switches the trap on for the runs trained without it. The runs trained at commit 725fa74 on an AWS g4dn.2xlarge (Tesla T4). Data: [t19_ablation_games.csv](figures/data/checks/t19_ablation_games.csv).
