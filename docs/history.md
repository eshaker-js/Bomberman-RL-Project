# History

## Next History entry goes here so older entries get pushed down, newest is on top.

## 2026-12-31 The last checks, the final report, the presentation and closing the project

**Author:** Basel Swaid  
**Commits:** `dbee90e` to `ec94f10` (11 commits), `922892d` (merge PR #24), `e869f00` to `eea82a2` (4 commits), `f9ed06c` (merge PR #25), and the last commits before the submission  
**Tests:** 948, all OK (5 skipped on Linux)

### Start here (the short version)
* **Teddy answered the tuning question.** I talked to him in person on 17.12. Our reward, curriculum and filter experiments count as the hyperparameter tuning, so no PPO sweep. This closes the open question in Part 5 of my 16.12 entry
* **The team approved the open decisions.** Everything in the older entries still marked "provisional (needs team OK)" is now team-agreed. I left the old entries as they were written
* **The presentation is done.** Jan and I gave it on 31.12 and it went well
* **The submission is this repo**, public on GitHub

### What was added since my last entry
* **Checks behind the report (27.12):** the final PPO agents win 92.05% on 200 new maps, so they aren't tuned to the official ones. Random moves with the filter win 0 of 200 against 3 rule bots. PPO seed 7 also gets unstuck with a few random moves, like Jan's DQN agents (49 to 198 wins of 200). The numbers, scripts and data are in [CHECKS.md](CHECKS.md)
* **t19 with one change removed (27 to 28.12, AWS):** without the mixed table 0 of 4 seeds learned to beat rule bots, without the trap also 0 of 4, unchanged 2 of 2. So in our runs t19 needed both. How much each one adds is still unknown
* **A correction:** my 2.12 and 5.12 entries say t18 made dying cheaper than a timeout. That ignored the discount and was wrong. We don't know why its losses went up. The 2.12 entry also counts 2 wins in about 3,500 t18 training games. The full logs give 6 in 10,492
* **Another one:** my 16.12 entry says training reproduces exactly. That was true for seed 9's tries, but GPU training isn't guaranteed to repeat exactly
* **The final report** is in [docs/report](report/), PDF and LaTeX source. It replaces the old draft. At Jan's request it got a page on the problem formulation and a page on the DQN investigation, and we cut repeated text to stay within the page limit
* **The README** now starts with our names, where to start reading, how to watch the agent and what is in each folder
* **Small fixes in the old entries:** I only filled or removed fields that were left unfinished and corrected three commit hashes
* Jan's DQN tests and the DQN models are in his 28.12 entry

### AI-assisted parts
* Claude ran the checks of 27.12, wrote their scripts and [CHECKS.md](CHECKS.md), prepared the AWS plans and analysed the results. It also corrected the docs, helped rewrite the report, built its LaTeX version, helped with the slides and drafted this entry
* I decided what to check and change, ran the t19 repeat on AWS, and applied and merged the commits

## 2026-12-28 — DQN timeouts, random moves and more training

**Author:** Jan Salama

**Commits:** `179b533`, `b48264a`, `7430ce9`

**Tests:** All 948 tests passed on Windows with CUDA available. All five focused DQN configuration and control tests also passed with CUDA hidden. We moved the control plan out of the standard DQN config directory and made the archive comparison test validate a CPU copy of the configuration.

### Why DQN timed out against random bots

The 100 timeouts we sampled on Dec 20 pointed to a problem after combat. We replayed all 2,000 official random-bot games with the ten final DQN models (D22). In all 1,273 timeouts, the bots were dead by step 46 and the board repeated after combat. The gate opened in 898 of those games.

### What we tried

- On 50 development maps, taking a random allowed action 10% of the time helped against random bots (37.8% to 83.6%) and hurt against rule bots (75.2% to 62.2%). So we saved most of the random moves for after combat. With 1% during combat and 10% after, we won 83.2% and 79.8%. Reacting to detected loops gave fewer wins than this setup.
- Fully random play with the safety filter won 98.2% against random bots and 0% against rule bots. Using DQN only during combat won 98.6% and 74.6%, respectively. To see whether DQN helped between random moves, we used the same random draws in two replays of the official random-bot games. DQN with 10% random moves after combat won **81.60%**, up from **36.35%** with its usual highest-ranked moves. Waiting when allowed between those random moves won **18.20%**. DQN's choices helped in this setup, and 361 timeouts still reached an open gate.

### What more training changed

I also wanted the agent to finish with its usual highest-ranked moves. We took three D22 models and trained each for 3 million more steps on a schedule with random, noisy25 and rule bots. On the five-level development ladder, keeping the original reward (D23) gave **89.60%**. A bigger win reward gave 78.67% and the reward for getting closer to the open gate gave 85.07%.

Both reward variants used the same opponent schedule as arm A (D23), which kept the original reward. Against rule bots, increasing the win reward to +10 resulted in 35 additional combat timeouts and 16 additional losses. The gate-distance reward could only provide guidance once the gate opened, and 11 of its 24 timeouts against random bots occurred before that happened, compared with 1 of 12 under the original reward.

To see how much came from extra practice alone, we used the same budget and reward with a rounded version of the old opponent schedule. The win rate went from **57.07%** before training to **61.07%** on the old schedule. D23 beat it overall on all three seeds. Against rule bots alone, D23 gained only four wins over the starting models (111 to 115 out of 150), and two seeds won fewer games. We reused the same 50 maps for training checks and pilot selection. In the [official ten-seed comparison](DQN.md), PPO remains ahead, **90.65%** to D22's **58.15%**.

### How to check it

The [experiment notes](../experiments/dqn/DIAGNOSTICS.md) have the saved results and reproduction commands. The ten final D22 models are now available from the [model release](MODELS.md#dqn-dqn_final-played-with-the-filter).

### Final notes on the difference between PPO and DQN

DQN is a value-based reinforcement learning algorithm that learns action values, Q(s, a), and derives its policy from them. PPO is a policy-based actor-critic algorithm that learns a policy directly, using a critic to estimate state values, V(s), and guide policy updates. Both picked their top allowed move in the official games. With equal weight for each level, random, noisy50 and noisy25 accounted for about 82% of the overall gap. We developed the training recipe around PPO. DQN reuses stored experience and PPO learns from fresh experience. How much that mattered here is unknown. On three development seeds, D23's new opponent schedule won 89.60% versus 61.07% on the matched old schedule, after 3 million extra steps with the same reward. Against rule bots, PPO still led officially, 91.65% to 77.50%. We ran DQN without a tuning sweep, so the comparison tells us how these setups performed.

### AI-assisted parts

Basel supplied the standing-still and model packaging scripts. Under my direction, Codex agents implemented and ran both follow-up controls, checked the results, prepared the docs, published the D22 models, pushed the changes and helped draft this entry.

## 2026-12-20 — DQN finished all 10 seeds and the comparison with PPO

**Author:** Jan Salama

**Commits:** `808596a` (DQN), `79dae9c` (results, data and comparison)

**Tests:** 932 passed on Windows before the documentation changes. All 16 targeted tests passed after the path test fix.

### What I did

- Finished seeds 5–9 with the settings from my first five seeds. DQN won **77.5%** against three rule bots (1,550/2,000). PPO won **91.65%** (1,833/2,000). DQN beat the 70% target on average, and PPO stays our main agent.
- The biggest gap was against random bots. DQN won 727 games and timed out in all 1,273 others. Seed 5 won 80% and seed 6 only 9.5% against those bots. Across all five levels DQN won **58.15%** and PPO **90.65%**.
- Replayed rule-bot game 0 with every final DQN model in the spectator. The outcome and number of steps matched each time. Also checked PPO seed 0 alongside DQN seed 9, the agent picker, Tab and both CHANGE AGENT menus in headless mode at scale 2.
- Fixed the Windows path assumption Basel flagged in the diagnostic test. I haven't run the suite on Linux.

### Why DQN timed out against random bots

In all 100 timeouts we randomly sampled, the bots were dead by step 46. DQN got stuck in one spot or moved in a loop, even with the gate open in 70 of those games. During evaluation it always picks the same action when it sees the same board and has the same moves available. In one game (DQN seed 0, map seed 1,000,025), the gate opened on step 29, but DQN kept trying to walk left into a wall from step 58 to step 800.

### How to check it

- [DQN.md](DQN.md) has the full comparison, checklist, settings and reproduction commands. Run `python experiments/dqn/report.py` to rebuild both tables from the CSVs. Add `--plot` for the [learning curves](figures/dqn_ppo_training.png).
- The [run index](figures/data/dqn/runs.csv) links each phase to its source folder and model hash. All ten pairs of `games.csv` and `protocol.csv` are under [figures/data/dqn](figures/data/dqn/). The models are in a separate local archive.
- Seed 6 stopped during D22 due to a power outage. I resumed from the 1M snapshot, repeating 240k transitions. All ten chains reached 28,983,296 transitions each.

### Decisions I made

- Kept the 22 channels, cautious filter and PPO curriculum, with the trap only in D19 and D20. Switching to Double DQN or tuning halfway through would have mixed two setups in one average.
- The team agreed on the ten-seed comparison and common evaluation on 9.12. Basel asked me to finish the same setup on 16.12. The DQN optimizer settings stayed fixed throughout. The speed benchmarks measured runtime, so we still have no DQN hyperparameter sweep to report.

### AI-assisted parts

Claude helped with the original implementation and the earlier runs. Codex ran seeds 6–9 and their evaluations, checked the saved games and models, tested the spectator and helped prepare the comparison, figure and this entry.

### Next task for whoever picks this up

- Joelle can replace the preliminary five-seed figures with the final table in [DQN.md](DQN.md).
- While there's time, I'd like to try training DQN without the action masks to see what it can learn on its own. That might take some tweaking.
- I'd also like to test a reward for moving closer to the gate once all opponents are dead (MCTGWOD) and see if it cuts down on timeouts against random bots.

## 2026-12-16 Stage 2 of the project: the final 10-seed PPO run, the no-filter arm, PPO vs DQN, the final models and figures, and closing PPO

**Author:** Basel Swaid  
**Commits:** `4d8e4f6` `273a455` (Task 32, EXPERIMENTS.md rows) `c01472c` `105ccfe` (Task 33, final plan files and REPRODUCE.md) `416c09a` (merge PR #21), `eeaa4f3` `b4297c3` `403a0c0` `65c832c` (Task 30, DQN in the spectator) `ace5b90` (merge PR #22), and the 2 stage commits of Task 35 (figures and the final models). All training and evals in this entry ran on `725fa74`  
**Tests:** 932 (887 on main after PR #21, + 35 new in Task 30, + 10 new in Task 35). 922 ran all OK on my laptop before Task 35

### Start here (the short version)
* **The final PPO agent wins 91.7% against 3 rule bots**, mean over 10 seeds, 95% CI 89.4 to 93.9, every seed between 87 and 96. The target was 70%. The rule bot itself wins 0.5% on the same games
* **It depends completely on the safety filter.** The same 10 models with the filter off win 0 of 10,000 games and kill themselves in about 8 steps
* **PPO trained without the filter gets nowhere.** Same recipe, same 29M steps, 10 seeds (on AWS): 1 win in 2,000 games against rule bots. So "with vs without filter, side by side" that Teddy asked for is done, at the same budget
* **No PPO hyperparameter sweep**, because Jan's DQN uses one fixed untuned setting too, and the comparison stays fair that way
* **PPO vs DQN: PPO wins**, 91.7% against 81.0% on Jan's first 5 seeds. Provisional until his seeds 5 to 9, but they can't change the winner
* **The spectator now plays DQN agents too**, and PPO and DQN side by side on the same game
* **The 20 final PPO models are on a GitHub release** (`ppo-final-v1`, see `docs/MODELS.md`), and the PPO figures for the report are in `docs/figures/`
* **PPO is closed.** What's left in the project is Jan's DQN and Joelle's report

### Part 1: the setup (9.12)
* Before the run I checked the plan against `final_project.pdf`. Three gaps came out: no no-filter arm at the same budget, PPO's own settings never swept, and no DQN yet
* **Main arm on my laptop:** the frozen recipe from 7.12 (t13 7M, then t19 6M, then t20 8M, then rule_heavy without the trap 8M, about 29M steps per seed)
  * Seeds 0 and 1 are the t22 models from 5.12, same recipe
  * Seeds 2 to 4 reused their t13 phase from 28.11 (same code and library versions), so they only ran phases 2 to 4
  * Seeds 5 to 9 ran all 4 phases
  * Seeds 0 and 1 trained on `df6607f`, the rest on `725fa74`. There's no change in `rl/`, `game/` or `agents/` between the two
* **No-filter arm on AWS**, in parallel: the same chain with the filter off in every phase (and the trap off, it needs the filter), 10 seeds, same commit and library versions. Both arms were evaluated on my laptop with the same eval
* The launch line also ran the rule bot as the agent on the same 200 eval games, and every final model with the filter off
* **PPO vs DQN is a head-to-head** (team, 9.12): each algorithm's best config gets 10 seeds and the same eval (eval protocol, eval seeds, opponents). The better one becomes the main algorithm. Jan was free to change anything on the training side

### Part 2: what happened (11 to 15.12)
* AWS ran 9.12 to 12.12 (about 62 h on a g4dn.2xlarge) and shut itself down. The laptop run started 11.12 at 14:11, a day late
* 13.12: the laptop went to sleep for almost 5 hours in the middle of seed 6. It picked up where it stopped when I opened it
* 14.12: I hibernated it to take it to class and it finished seed 8 there. Then seed 9's last phase started on battery and the battery died at 354k steps. In the evening it ran on battery again (I forgot the charger) and stopped at 966k
* 15.12: third try on the charger, done. Seed 9 was rerun with `rl.run_ppo_seeds --continue` on the same plan folder, so it restarts from the same start model and the failed folders are ignored (they have no `model.zip`)
* Nothing that failed touched a finished result. All 40 trainings reached their exact step count and each phase loaded the previous phase's model of the same seed
* **Training reproduces exactly:** seed 9's three tries had the same in-training eval at step 0, and tries 2 and 3 were identical to the last digit at 500k. The laptop's eval of the AWS models also matched AWS's own eval in every count
* About 63 h of laptop compute, the plan said 61.5. The phases against rule bots ran at about 950 steps/s, not the 1,085 I planned with

### Part 3: results of the main arm (filter on, 200 games per level, eval seeds 1,000,000 to 1,000,199)
| Seed | vs rule | vs noisy10 | whole ladder |
|---|---|---|---|
| 0 | 96.0 | 96.5 | 96.2 |
| 1 | 94.5 | 95.5 | 96.1 |
| 2 | 91.0 | 98.0 | 95.8 |
| 3 | 91.5 | 96.5 | 93.2 |
| 4 | 87.0 | 97.0 | 95.0 |
| 5 | 95.0 | 96.5 | 90.7 |
| 6 | 94.0 | 92.0 | 92.7 |
| 7 | 87.5 | 89.5 | 62.0 |
| 8 | 88.5 | 96.0 | 94.4 |
| 9 | 91.5 | 97.5 | 90.4 |
| **mean** | **91.7** | **95.5** | **90.7** |

* Real wins: about 1.93 of the 3 rule bots killed per game, 2.3% timeouts, 3.5% self-kills
* **Seed 7 is passive against weak bots:** 87.5% against rule bots, but against random bots 75.5% of games time out. It's the deterministic loop we saw in t21 and t22, when the bots never come near. It's the only reason the means against random (86.0) and noisy50 (87.9) are lower. Without seed 7 the ladder mean is 93.8
* **Phase by phase** (mean vs rule, 10 seeds): 0.4 after t13, 46.0 after t19, 82.5 after t20, 91.7 at the end. The spread between seeds goes from 24 points after t19 to 3 at the end. Seed 4 was at 2% after t19 and still ended at 87%. So the chain is robust to a bad seed in the middle, and only 10 seeds could show that

### Part 4: with vs without the filter (the 2 x 2)
Win % against 3 rule bots, 10 seeds per cell, same 200 games:

| | played with the filter | played without the filter |
|---|---|---|
| **trained with the filter** | **91.7** | 0.0 (0 of 2,000) |
| **trained without the filter** | 0.0 (0 of 2,000) | 0.05 (1 of 2,000) |

* **Trained with, played without:** dies by its own bomb in about 8 steps in 99% of games. The filter removed every trapping move for 29M steps, so it never learned to escape
* **Trained without, played without:** a kamikaze. About 1 kill per game, dies in 96% of games after about 56 steps, mostly in the same blast as the bot it killed. My guess, not checked: with kill +3 and loss -3 a trade costs nothing, while a timeout costs -1 plus the step penalty
* **Trained without, filter added at test time:** the filter blocks the suicide bombs and it has nothing else, so it hides, 81% timeouts
* It got worse with every phase: 52.9% against noisy10 after t13, 6.6% at the end
* To be fair in the report: the rewards and curriculum were tuned on the filter arm. So this shows the filter matters in this recipe, not that plain PPO can never do it

### Part 5: hyperparameter tuning
* I emailed Teddy on 9.12 asking whether our reward and curriculum experiments count as the tuning the PDF asks for, or whether a PPO sweep is expected. He answered that he can't say without many more details. So no ruling either way
* On 16.12 I emailed him again with all the details and yes or no questions. Waiting for his answer
* **Decision (16.12): no PPO sweep.** Jan's DQN runs one fixed "v0" setting for all seeds. If only PPO got a sweep the head-to-head wouldn't be fair
* What was tuned is the reward (8 rounds), the opponent curriculum (4 controlled comparisons), and the filter and the trap, one main change at a time with a measured result each time. PPO's own settings changed twice (ent_coef 0.05, and the smaller updates on 27.11). gamma, clip, gae_lambda, vf_coef, n_steps and network size were never varied, which goes in the report's limitations

### Part 6: PPO vs DQN (provisional)
* Jan's DQN on the same chain, seeds 0 to 4: **81.0%** against rule bots (73.5 to 84.0), whole ladder 58.9%. PPO: 91.7% and 90.7%
* PPO's worst seed (87.0) is above DQN's best (84.0). For DQN's 10-seed mean to reach 91.7, seeds 5 to 9 would have to average over 100%. **So PPO is the main algorithm**
* DQN is still good: 81% untuned, far over the target, and almost all its wins include a kill. Its weak spot is weak bots, it times out a lot against random bots
* I sent Jan the full PPO side (all our numbers, the agreed rules) and a script that builds the final tables from his 10 eval folders

### Part 7: what went into the repo (PR #21)
* **`docs/EXPERIMENTS.md`:** 33 new rows, every kept PPO run from E2b (25.11) to the final run, the filter-off evals, the rule bot baseline and the no-filter arm. Folders, commits and steps come from each run's own `meta.json`
* **`experiments/ppo/final/`:** the plan files of both arms, the filled copies exactly as they ran (`as_run/`), the older plans behind seeds 0 to 4 (`lineage/`), `final_chain.py` and `run_nofilter.sh`. Every plan is byte-identical to the one recorded in its run folder (SHA-256)
* **`tests/test_final_plans.py`** (9 tests): the plans still load, the final phases equal the seeds 0 and 1 recipe, and the no-filter arm differs only in the filter and the trap
* **`docs/REPRODUCE.md`:** the commit, versions, recipe, how to rerun both arms and every eval, and the numbers to expect. One line in the README points to it

### Part 8: the spectator with DQN (Task 30, PR #22)
* `python -m ui --agent <run folder>` now loads a DQN run folder too (`model.pt`), with Jan's loader, the same way the eval protocol does. So each game is still the evaluator's game on that seed
* **Side by side:** `python -m ui --agent <PPO run> --agent2 <DQN run>`. Both play the same seed against the same bots on one clock, with a score per side
* With two agents loaded, AGENT SPECTATOR opens CHOOSE AGENT: PPO, DQN or PPO VS DQN. In a game Tab switches to the next one on the same game, and the pause and result menus have CHANGE AGENT
* `--eval-game K` plays the report's eval game K (seed 1,000,000 + K), so we can show a game from the tables. `--scale 2` makes the side by side window fit a small screen
* Nothing in `rl/`, `game/` or `agents/` changed. I don't have a DQN run folder, so the DQN parts are only tested with an untrained `model.pt` so far

### Part 9: the final models and the figures (Task 35)
* **The models:** GitHub release `ppo-final-v1` has two zips, the 10 filter seeds and the 10 no-filter seeds (about 250 MB each). Each seed has `model.zip`, `config.json`, `meta.json` and `eval_curve.csv`, plus a SHA-256 list per arm
* `docs/MODELS.md` says how to download and check them, and lists per seed the win %, the source run folder on my laptop and the SHA-256 of `model.zip`. They unpack into `runs/ppo_final/<arm>/seed<N>` and work with `rl.eval_protocol --run` and `python -m ui --agent`
* **The figures**, made by `python -m rl.plot_ppo_final` from the run folders, in `docs/figures/`:
  * `ppo_training_curves.png`: in-training win rate over all 4 phases, 10 seeds, filter arm next to the no-filter arm
  * `ppo_phase_progress.png`: win % against rule bots after each phase, mean, 95% CI and each seed
  * `ppo_final_per_seed.png`: the 10 final models against rule bots, with the rule bot's 0.5%
  * `ppo_2x2.png`: how the games against rule bots ended in each cell of the 2 x 2
  * `ppo_ladder.png`: the final models at every ladder level next to the rule bot, seed 7 marked
* The data behind them is in `docs/figures/data/` (two CSVs), so the figures can be redrawn without the models. A test checks they give 91.7% (CI 89.4 to 93.9) and the 2 x 2 exactly

### Decisions I made

- **Main arm on my laptop, no-filter arm on AWS in parallel, both evaluated on my laptop**
  - Why: every earlier result came from the laptop, and running both arms one after the other would have taken about 130 hours
  - Alternatives considered: everything on the laptop, or part of the main run on AWS once it was free (it would mix machines inside one result)
  - Status: provisional (needs team OK)

- **Reuse seeds 0 and 1 (t22) and the t13 phase of seeds 2 to 4**
  - Why: same recipe, same code paths and same library versions, so a rerun would be the same experiment. It saved about 5.5 hours
  - Status: provisional (needs team OK)

- **No-filter arm: 10 seeds, the same recipe with the filter and the trap off**
  - Why: Teddy asked for with and without the filter side by side, and it's only fair at the same budget
  - Status: provisional (needs team OK)

- **Seed 9 rerun with `--continue` on the same plan folder**
  - Why: it restarts seed 9 from the same recorded start model and keeps all 5 seeds in one folder with one summary
  - Alternatives considered: a new plan for seed 9 only
  - Status: provisional (needs team OK)

- **No PPO hyperparameter sweep**
  - Why: DQN isn't swept either, and Teddy didn't say a sweep is needed
  - Alternatives considered: a one-at-a-time sweep on the t13 phase, about 30 h of laptop time
  - Status: provisional (needs team OK)

- **The final models go on a GitHub release, not in the repo**
  - Why: 20 models are about 500 MB, too big for git, and `runs/` is ignored. A release gives Teddy one link and a fixed tag
  - Status: provisional (needs team OK)

- **PPO vs DQN head-to-head: 10 seeds each, the same eval, the better one is the main algorithm. DQN goes in the spectator unless it's much worse**
  - Why: a fair way to pick the main algorithm for the report
  - Status: team-agreed (9.12)

### ANY OBJECTIONS ON:

Please reply in the group if you disagree, otherwise these become team-agreed
* The decisions marked provisional above
* No PPO sweep
* PPO as the main algorithm, unless Jan's seeds 5 to 9 show something we don't expect
* PPO is closed: no more PPO training

### AI-assisted parts
* The Claude supervisor wrote the plan files, the launch guides and the AWS guide, checked every phase on a clean copy of `main` before I ran it, and wrote the analyses of the final run and the 2 x 2 from the raw eval files
* Claude Code wrote the EXPERIMENTS.md rows, the plan files and REPRODUCE.md, the spectator code and its 35 tests, and the figure script, its 10 tests and MODELS.md. The supervisor checked each patch on a fresh copy of `main`
* I made the design calls, ran the whole final run and the evals on my laptop, ran the AWS arm, and applied and merged every change

### Open questions for the team
* Confirm everything under "ANY OBJECTIONS ON"
* Teddy's answer on hyperparameter tuning (asked again 16.12). If he says a PPO sweep is needed, we decide then

### Next task for whoever picks this up

**Jan:**
* Finish DQN seeds 5 to 9 with the same settings, then make the final PPO vs DQN tables with the script I sent you
* **Please check every DQN part of the spectator with a real DQN run folder, I don't have one:**
  * one DQN agent alone: `python -m ui --agent <your D22 run folder>`
  * PPO VS DQN: `python -m ui --agent <PPO run folder> --agent2 <your D22 run folder>`
  * the CHOOSE AGENT screen (PPO, DQN, PPO VS DQN), Tab to switch on the same game, and CHANGE AGENT in the pause and result menus
  * `--eval-game K` with your agent, and `--scale 2`
  * I can send you a PPO run folder (t22 seed 0) for the side by side
* Confirm that `808596a` is exactly the code your DQN runs used (they were made on a dirty `725fa74`), and add your `protocol.csv` and `games.csv` for all 10 seeds
* `tests/test_diagnose_dqn.py::test_parse_spec` fails on Linux (a Windows path in the test). It passes on Windows

**Joelle:** I sent you the full handover of all my work for the report: the story from start to end, every number in tables, and where each part fits in your draft. The 10-seed numbers above replace the 2-seed numbers in the draft. The PPO figures are in `docs/figures/` and the models in `docs/MODELS.md`. For the demo: `python -m ui --agent <run folder> --eval-game K`.


## 2026-12-16 — DQN halfway update (5/10 seeds)

**Author:** Jan Salama  
**Commits:** `808596a` on top of `725fa74`  
**Time spent:** ~37h across five runs, including validation and checkpoints  
**Tests:** All 878 passing, including 52 new tests

### What I did

- Got DQN running on Basel’s PPO curriculum and finished training and evaluating seeds 0–4.
- The funny part is that DQN won 81% of games against three rule bots but only 36.4% against three random bots. Most of the remaining games against random bots timed out. Across all five difficulties, DQN averaged 58.9% wins.
- For context, Basel’s first two PPO seeds won 96% and 94.5% against rule bots. We’ll compare properly once both have 10 seeds.

### How it works (only what the next person needs)

- Each seed runs D13 → D19 → D20 → D22 (~29M transitions). We reuse Basel’s observations, CNN backbone, rewards, opponents and safety settings for each phase.
- DQN applies the action mask when picking a move and when calculating the training target.
- Run `python -m rl.eval_protocol --run <D22-run-folder>` on each final model for 200 games per difficulty.

### Decisions I made

- **Starting point**: Use Basel’s best PPO setup so far.
  - Why: I wanted DQN up and running ASAP under conditions we already knew worked for PPO.
  - Alternatives considered: Start with a stripped-down setup. We’d spend time figuring out the training conditions again before having anything to compare.
  - Status: provisional (needs team OK)
- **First 10 seeds**: Keep standard DQN and the same untuned settings throughout.
  - Why: We’ll have a consistent baseline to measure future changes against.
  - Alternatives considered: Tune halfway through or switch to Double DQN. Either would split the 10 seeds across different setups.
  - Status: provisional (needs team OK)

### AI-assisted parts

- I chose the setup and approved the runs. Claude wrote the code and tests, ran training and evaluation, and helped analyze the results and draft this entry.

### ANY OBJECTIONS ON:

Please reply in the group if you disagree, otherwise these become team-agreed

- Continuing remaining seeds with the same configuration.
- This being the main comparison to PPO unless something substantial is found in the future.

### Next task for whoever picks this up

- Jan — Finish seeds 5–9 unchanged. Then investigate the timeouts, try removing training aids one at a time and look into tuning or Double DQN, investigate poor performance vs random bots.
- Joelle — Feel free to use these numbers for the report and slides. Just mark them as preliminary.

## 2026-12-13 Final report: first full draft (snapshot in docs/REPORT_DRAFT.md)

**Author:** Joelle  
**Commits:** the commit that adds this entry  
**Tests:** 826 passing, unchanged (no code changed)

### Start here (the short version)
* **The report has a first full draft:** every section of the guideline is written, in English, from this file, `docs/EXPERIMENTS.md` and the code
* **The working copy is a shared doc** that I keep editing. `docs/REPORT_DRAFT.md` is a snapshot of it, so the team can read it and comment in the PR
* **Still missing:** the 10-seed PPO numbers (Basel), DQN and the PPO vs DQN comparison (Jan), and the figures. The list is at the end of the draft
* No code changed

### What I did
* Wrote the draft: abstract, project overview, problem formulation (rules, observation, actions, rewards, objective), environment and baselines, methodology, results, discussion, conclusion, references and appendices (reproduction commands, team contributions, AI use)
* Literature: PPO, DQN, Q-learning, Stable-Baselines3, Gymnasium, Pommerman, two Pommerman papers that use action pruning like our filter (Gao et al. 2019), shielding (Alshiekh et al. 2018), invalid action masking (Huang and Ontanon 2022), curriculum learning (Narvekar et al. 2020), time limits in RL (Pardo et al. 2018) and specification gaming (Amodei et al. 2016)
* All PPO numbers are seeds 0 and 1 from the entries 25.11 to 9.12. They get replaced by the 10-seed run

### Decisions I made

- **Main storyline: from an agent that waits to one that wins**
  - Why: every PPO experiment changed one thing, so the results read as a path (Results 5.2), with the ablations after it (filter, trap, harder tables, t23, deterministic vs sampled)
  - Status: provisional (needs team OK)

- **The working copy stays a shared doc, git gets snapshots**
  - Why: comments and edits are easier in a doc, git keeps the versions
  - Status: provisional (needs team OK)

### AI-assisted parts
* Claude drafted the report from this file, `docs/EXPERIMENTS.md` and the code, and looked up and checked the references
* I directed the structure and the content, and I review and edit every section

## 2026-12-09 Stage 2 of the project: Agent Spectator mode (Task 20) and the team decisions from 7.12

**Author:** Basel Swaid  
**Commits:** `427c2d8` `445f03c` `a181fbe` (spectator, one per stage) `47d12e6` (merge PR #20)  
**Tests:** 826 passing (787 before + 39 new). 4 of them need an NVIDIA GPU and are skipped without one

### Start here (the short version)

* **The Agent Spectator works.** The NOT READY page from Task 4 is gone. You load a trained PPO run, pick the opponents and watch the agent play game after game in the normal game window
* **It shows the real agent.** A spectator game on seed s is move for move the game the evaluator plays on seed s, and a test checks that
* **The D key shows the danger map and the safety filter live**, so we can explain both in the presentation while the agent plays
* **Nothing in** `game/`**,** `rl/` **or** `agents/` **changed**, it only uses the code the agent already trains and evaluates with
* **Team decisions from 7.12:** 10 seeds for the final run, Jan does DQN, Joelle writes the final report.

### Part 1: how to run it

* `python -m ui --agent <run folder> [--seed N]`, the run folder is the same one `rl.evaluate_agent --run` takes (`model.zip` and `config.json`)
* Choose AGENT SPECTATOR, then the opponents:
  * **RULE** 3 rule bots
  * **NOISY10** 3 noisy10 bots
  * **RANDOM** 3 random bots
  * **TABLE** the training table, 1 rule + 2 noisy10 in random seats
* The agent plays the way it trained: danger map, filter and trap are read from the run's `config.json`, and it plays deterministically like in every report eval
* With `--seed N` it plays game N, then N+1, N+2 and so on, so we can open on a game we know. Without it every game gets a random seed
* The model loads before the window opens, so a wrong folder fails right away with a clear message. Without `--agent` the menu shows NO AGENT LOADED and the command to use
* The spectator only plays PPO agents for now, a DQN folder gives an error

### Part 2: what's on screen

* Same animation as the human modes, the agent is character 0 and the panel calls it AGENT
* Keys: `1` / `2` / `4` for the speed (250, 125 and 62 ms per tick), `N` next game, `D` overlay, `Esc` pause (resume, restart, next game, menu)
* A score line over the top wall counts WIN / LOSS / DRAW / TIMEOUT since you picked the opponents, so the audience sees the win rate build up. A restarted game isn't counted twice
* A game that reaches 800 ticks ends as TIMEOUT, the same limit as the eval

### Part 3: the D overlay

* Cells a blast will reach are tinted, red for the next move and orange for later
* A white X on every move the safety filter forbids
* A line under the board with the last move and BOMB OK, BOMB BLOCKED or TRAP: BOMB FORCED (NO FILTER for a run trained without the filter)
* All of it comes from `rl.danger` and `rl.safety`, the same code the agent sees, so it shows exactly what the agent knows

### Part 4: how we know it's the real agent

* The key test plays the same seeds through the spectator and through `rl.evaluate_agent.evaluate_seeds`: same results, same number of steps, and the same game states move for move with a small real MaskablePPO run with the danger map and the filter
* Smoke check in the cloud: a tiny throwaway run, `--seed 0` against rule bots lost at tick 12, and the evaluator on the same seed gives the same loss in 12 steps
* I watched the t22 seed 0 agent (96% against rule bots) on my laptop and it looks fine

### Decisions I made

- **Four opponent choices: 3 rule, 3 noisy10, 3 random, and the training table**
  - Why: the eval opponents plus the table it trained on, enough to show it beating the rule bots and how it plays against weaker bots
  - Status: provisional (needs team OK)
- **The spectator plays the eval's games: deterministic, seed s = eval seed s, 800-tick timeout**
  - Why: what we show live is the same agent and the same games as the numbers in the report, and with `--seed` we can pick a game we know
  - Status: provisional (needs team OK)
- **The 800-tick timeout is only in the spectator**
  - Why: the engine has no step limit, so the human modes stay as they were
  - Status: provisional (needs team OK)
- **The D overlay (danger map, blocked moves, bomb status)**
  - Why: it lets us explain the danger map and the filter on screen during the presentation
  - Status: provisional (needs team OK)
- **Saving a game as a GIF or video is a later separate task**
  - Why: a backup for the slides in case the live demo fails, but not needed to use the spectator
  - Status: open
- **10 seeds for the final PPO run**
  - Why: Teddy asked for more seeds. The frozen recipe is about 7 to 7.5 hours per seed, so seeds 2 to 9 are about 60 hours on my laptop
  - Status: team-agreed (7.12)
- **Jan does DQN, Joelle writes the final report**
  - Why: the two open positions from the earlier entries
  - Status: team-agreed (7.12)

### ANY OBJECTIONS ON:

Please reply in the group if you disagree, otherwise these become team-agreed

* The spectator as described above (opponents, keys, score line, D overlay)
* **New rule for all three of us:** before you start working on the project, tell the group what you're working on, so nobody changes things someone else is working on live

### AI-assisted parts

* Claude Code wrote the spectator, the screens, the D overlay and all 39 new tests
* The Claude supervisor wrote the plan, checked the patch on a clean copy of `main` (all three commits apply, same tree as the branch, 826 tests passing), and checked that the spectator's games match the evaluator's
* I made the design calls and laid out the whole task the way I wanted it, with room to compare DQN against PPO later. I merged it and checked it on the real window on my laptop

### Open questions for the team

* Confirm everything under "ANY OBJECTIONS ON"

### Next task for whoever picks this up

**PPO:** the final run of the frozen recipe on 10 seeds, I run it on my laptop.

**DQN (Jan):** when DQN is done we need a comparison section, PPO and DQN side by side on the same eval games, the way Teddy asked for it. The spectator only loads PPO agents now, so showing DQN in it needs a small addition.

**The final report (Joelle):** the spectator is ready for the presentation demo, `python -m ui --agent <run folder> --seed N`. I can give you the run folder of the agent to show.

## 2026-12-07 Stage 2 of the project: the short chain test (t23) and the final PPO recipe

**Author:** Basel Swaid  
**Commits:** none new. No code changed, t23 ran on main `dc863f5` (only the history entry on top of `df6607f`)  
**Tests:** 787 passing, unchanged. 4 of them need an NVIDIA GPU and are skipped without one

### Start here (the short version)

* **Skipping t20 doesn't pay.** t23 trains the t22 last phase (rule_heavy without the trap, 8M) straight from t19, skipping the harder table. It gets 90.5% and 93% against 3 rule bots, t22 got 96% and 94.5% on the same 200 games
* **t23 was still learning when it stopped.** To catch up it would need about the 8M steps it skipped, so the shorter chain saves almost nothing
* **The final PPO recipe is frozen:** t13 danger_filter 7M, then t19 trap + mixed table 6M, then t20 harder table with trap 8M, then rule_heavy without the trap 8M. About 29M steps and 7 to 7.5 hours per seed
* **PPO is done except for one thing:** the final run of this recipe with enough seeds for the report, as said in the 5.12 entry
* All results are seeds 0 and 1

### Part 1: t23, the short chain (6 to 7.12 night)

* Same config and same 8M steps as t22 rule_heavy_notrap, the only change is the start model: each seed starts from its t19 trap_mixed model instead of its t20 harder model. Plan folder `runs/20261206-224608-204815_ppo-plan_seed0`, 7.12 00:46 to 05:44
* The bar was t22: about 94 to 96% against 3 rule bots
* Results against 3 rule bots (200 games, deterministic, same game seeds as t22):
  | Agent | wins | loss | timeout | self-kills | kills per game |
  |---|---|---|---|---|---|
  | t22 rule_heavy_notrap seed 0 | 96.0 | 3.0 | 1.0 | 2.0 | 1.93 |
  | t22 rule_heavy_notrap seed 1 | 94.5 | 5.0 | 0.5 | 2.0 | 1.94 |
  | **t23 short_notrap seed 0** | **90.5** | 6.0 | 3.0 | 3.5 | 1.87 |
  | **t23 short_notrap seed 1** | **93.0** | 5.0 | 2.0 | 1.5 | 1.86 |
* Whole ladder (5 levels, 1,000 games): t23 94.9% and 94.3%, t22 96.2% and 96.1%
* **Game by game on the same 200 games** (only t23 won / only t22 won): seed 0 7 / 18 (p 0.043), seed 1 10 / 13 (p 0.68). Seed 0 is clearly behind, seed 1 is close
* The wins are still real fights: 96% of them include an agent kill, same as t22

### Part 2: the training curves

* t23 seed 0 started from the t19 model that only won with the trap. It needed about 1.5M steps to start bombing on its own, t22 seed 0 needed one 500k stage
* Training games against 3 rule bots (stochastic play, wins / timeouts %):
  | 3-rule stage | 1 | 3 | 7 | 11 | 15 (last) |
  |---|---|---|---|---|---|
  | t22 seed 0 | 72 / 11 | 81 / 6 | 83 / 6 | 84 / 4 | 85 / 3 |
  | t22 seed 1 | 75 / 11 | 82 / 7 | 80 / 7 | 85 / 5 | 83 / 5 |
  | t23 seed 0 | 6 / 56 | 26 / 45 | 60 / 20 | 65 / 17 | 77 / 8 |
  | t23 seed 1 | 34 / 38 | 60 / 20 | 69 / 13 | 72 / 12 | 77 / 9 |
* t22 was flat at about 84% from halfway. t23 ends at 77% and is still going up in the last three stages
* My reading (not tested): t23 is the same learning running behind by about the t20 phase it skipped. The 8M steps against the harder table are where the agent gets good at fighting rule bots, so starting the last phase from a weaker hunter means that phase has to teach it too

### Part 3: what this means

* The full chain stays. Every phase in it now has a run showing it's needed: the filter (t13 ablation), the trap and the mixed table (t17, t18 vs t19), the harder table (t20 same_table, and t23), and training the last part without the trap (t21 vs t22)
* t23 goes into the report as an extra row: it shows that the harder-table phase matters, not just the total number of steps
* **What's left for PPO** is only the final run: the frozen recipe on enough seeds for the report data

### Decisions I made

- **Final PPO recipe frozen: t13 danger_filter 7M, then t19 trap + mixed table 6M, then t20 harder table with trap 8M, then rule_heavy without the trap 8M (about 29M steps per seed)**
  - Why: the short chain (t23) is below t22 and still learning, so cutting t20 saves almost no time once it's trained to the same level
  - Alternatives considered: the short chain without t20 (t23, 90.5 and 93% vs 96 and 94.5%)
  - Status: provisional (needs team OK)
- **No more PPO tuning, only the final seeds run**
  - Why: every seed since t20 is over the 70% target, and t22 is the best agent we have
  - Status: provisional (needs team OK)

### ANY OBJECTIONS ON:

Please reply in the group if you disagree, otherwise these become team-agreed

* The frozen recipe above as the final PPO agent
* Stopping PPO tuning here

### AI-assisted parts

* No new code this time
* The Claude supervisor wrote the t23 plan file, checked it on a clean copy of `main` (only the start model differs from t22 rule_heavy_notrap), read the training logs and wrote the analysis, including the game by game comparison with t22 on the same 200 games
* I made the design calls and ran the training run and the evals on my laptop

### Open questions for the team

* Confirm everything under "ANY OBJECTIONS ON"
* **10 final seeds?** The same question as in the 5.12 entry. The full chain is about 7 to 7.5 hours per seed on my laptop, so seeds 2 to 9 are about 60 hours

### Next task for whoever picks this up

**PPO:** only the final run of the frozen recipe on the agreed number of seeds. I run it on my laptop.

**Same open positions: DQN and the final report.** Nothing new for them since the 5.12 entry, except that the PPO recipe the report describes is now fixed.

## 2026-12-05 Stage 2 of the project: first wins against rule bots (t19), the harder table (t20), and training without the trap (t21, t22)

**Author:** Basel Swaid  
**Commits:** none new. No code changed after Task 16, every run here is on main `df6607f` (Tasks 17 and 18 were only plan files and evals)  
**Tests:** 787 passing, unchanged. 4 of them need an NVIDIA GPU and are skipped without one

### Start here (the short version)

* **We beat the rule bots.** t19 (trap + mixed table, kill 3, timeout -1) is the first run that wins against 3 rule bots: 48.5% and 72%. Every run before it was 0 to 0.75%
* **And it wins by killing them.** In about 95% of the wins the agent killed at least one rule bot itself, usually two
* **A harder table works better.** t20 continued t19 with 2 and then 3 rule bots in the table: 92.5% and 92% against 3 rule bots, vs 80% and 85.5% when it kept the t19 table
* **The trap is a training step, not part of the final agent.** Switching the trap off only at eval breaks seed 0 (back to hiding), but training on without the trap (t22) gives the best agent so far: **96% and 94.5% against 3 rule bots with the danger map and the safety filter only**
* **The 70% target is met** on every seed since t20
* All results are seeds 0 and 1. The 10 seeds per final config come at the end

### Part 1: t19 results (2 to 3.12 night)

* t18 with kill 1 to 3, timeout -3 to -1, the trap on, and every rule stage replaced by the mixed table (1 rule + 2 noisy10). 12 x 500k, seeds 0 and 1 from the filter agents of the ablation. Plan folder `runs/20261202-231110-495563_ppo-plan_seed0`, 3.12 01:11 to 04:46
* Results against 3 rule bots (200 games, trap on as trained):
  | Agent | wins | loss | timeout | self-kills | kills per game |
  |---|---|---|---|---|---|
  | t18 (mean of 2 seeds) | 0.0 | 32.0 | 67.8 | 16.5 | 0.06 |
  | t19 seed 0 | 48.5 | 20.0 | 31.5 | 10.0 | 1.02 |
  | t19 seed 1 | 72.0 | 18.0 | 9.5 | 11.5 | 1.60 |
* Against noisy10 94% and 96.5%, so the ladder didn't suffer
* **It learned this during the run.** Wins in the mixed stages went from 6.5% to 77% (seed 0) and from 4% to 93% (seed 1). Seed 1 took off at stage 7, seed 0 two stages later, and the eval against rule bots was still going up at the end
* Why it worked (my reading, t19 changed four things at once so it's not tested): against 3 rule bots the agent almost never won, so there was nothing to learn from. In the mixed table the two noisy10 bots often die on their own, so a win only needs the agent to beat one rule bot, and it got that 4 to 6% of the time from the first stage. Then the skill carried over to 3 rule bots

### Part 2: t19 with the trap off and with sampled moves (3.12)

* `--trap-bomb off` at eval, same models and same 200 games:
  | t19 vs 3 rule bots | trap on | trap off | kills per game (off) |
  |---|---|---|---|
  | seed 0 | 48.5 | 2.0 | 0.37 |
  | seed 1 | 72.0 | 57.5 | 1.54 |
* Seed 0 needed the trap: without it, it goes back to hiding (70.5% timeouts). Seed 1 had learned to hunt by itself
* Against the ladder the trap changes almost nothing, noisy bots rarely get trapped
* Sampled moves (`--stochastic`) instead of the best move: 100% against random (so the random timeouts were loops of the deterministic policy), but much worse against rule bots, 17.5% and 56%. Random moves in a close fight get it killed. **The deterministic policy is the one we present**

### Part 3: t20, harder table vs same table (3 to 4.12 night)

* Continue both t19 seeds for 8M more steps (16 x 500k), new game seeds (offset 200,000), two variants:
  * `harder`: noisy10 in the even stages, 2 rule + 1 noisy10 in stages 1, 3, 5, 7, 3 rule bots in stages 9, 11, 13, 15
  * `same_table`: noisy10 in the even stages, the t19 table in every odd stage (the control)
* Plan folder `runs/20261203-171355-765239_ppo-plan_seed0`, 3.12 19:14 to 4.12 04:18
* Results against 3 rule bots (200 games, trap on):
  | Agent | wins | loss | timeout | self-kills | kills per game |
  |---|---|---|---|---|---|
  | harder seed 0 | 92.5 | 5.0 | 2.5 | 3.0 | 1.95 |
  | harder seed 1 | 92.0 | 6.5 | 1.5 | 4.5 | 1.95 |
  | same_table seed 0 | 80.0 | 14.0 | 6.0 | 9.0 | 1.77 |
  | same_table seed 1 | 85.5 | 8.0 | 6.5 | 5.5 | 1.94 |
* Against the ladder 94 to 99% for both
* **Game by game on the same 200 games:** 66 games only harder won, 28 only same_table won
* Why: same_table won 91 to 94% of its table games from the first stage, so it had nothing left to teach. The harder table started at 55 to 73% and kept climbing. Both kill about the same, harder just dies less in the same fights
* The two t19 seeds started 23.5 points apart and ended 0.5 apart, so seed 0 was just behind on the same curve
* **The eval curve is a sawtooth.** Every noisy10 stage drops the wins against rule bots by about 11 to 15 of 50, the next table stage wins them back. The final eval comes right after a table stage, so 92% is the top of the sawtooth

### Part 4: t20 with the trap off at eval (5.12)

* Same models, same 200 games, trap switched off only at eval:
  | t20 vs 3 rule bots | trap on | trap off |
  |---|---|---|
  | harder seed 0 | 92.5 | 0.0 |
  | harder seed 1 | 92.0 | 41.5 |
  | same_table seed 0 | 80.0 | 0.0 |
  | same_table seed 1 | 85.5 | 39.5 |
* Same as t19: seed 0 hides without the forced bomb, seed 1 still hunts but times out about half the games

### Part 5: t21 and t22, schedule x trap (4 to 5.12)

* Both start from the two t20 harder models, 8M more steps, new game seeds (offset 300,000). Two schedules:
  * `rule_heavy`: 3 rule bots in 12 of 16 stages, noisy10 only in stages 0, 4, 8, 12 (fewer dips in the sawtooth)
  * `harder_more`: the t20 harder schedule continued (the control)
* t21 has the trap on in training, t22 the same two schedules with the trap off in training. Each model is evaluated with the trap setting it trained with
* Plan folders `runs/20261204-234448-522311_ppo-plan_seed0` (t21, 5.12 01:44 to 11:08) and `runs/20261205-091243-643633_ppo-plan_seed0` (t22, 11:12 to 20:33)
* Results against 3 rule bots (200 games):
  | Agent | trap | wins | loss | timeout | self-kills |
  |---|---|---|---|---|---|
  | t21 rule_heavy seed 0 / 1 | on | 91.0 / 92.0 | 5.5 / 4.5 | 3.5 / 3.5 | 3.0 / 1.5 |
  | t21 harder_more seed 0 / 1 | on | 91.0 / 90.0 | 7.0 / 8.0 | 2.0 / 2.0 | 4.0 / 3.0 |
  | **t22 rule_heavy_notrap seed 0 / 1** | off | **96.0 / 94.5** | 3.0 / 5.0 | 1.0 / 0.5 | 2.0 / 2.0 |
  | t22 harder_more_notrap seed 0 / 1 | off | 92.0 / 92.5 | 6.5 / 4.5 | 1.0 / 3.0 | 4.0 / 3.0 |
* Both seeds together, wins out of 400:
  | | trap on (t21) | trap off (t22) |
  |---|---|---|
  | rule_heavy | 366 (91.5%) | **381 (95.3%)** |
  | harder_more | 362 (90.5%) | 369 (92.3%) |
* **Training without the trap is at least as good.** Game by game, rule_heavy without the trap won 33 games the trap version lost, and the trap version won 18 the other one lost (p 0.049). With 2 seeds I'd say "no worse, maybe a bit better", not "better"
* **The trap dependence goes away fast.** t22 seed 0 started at 0 of 50 wins (the t20 model with the trap off) and was at 35 of 50 after one 500k stage, and that stage was noisy10. It ended at 48 of 50
* With the trap on, t21 didn't improve on t20 (about 91%). Without it, t22 kept climbing
* rule_heavy vs harder_more is close (within noise with the trap on, rule_heavy a bit ahead without it). rule_heavy has 4 sawtooth dips instead of 8, so it spends more time near the top
* The sawtooth is still there but smaller: a noisy10 stage costs about 6 to 9 wins of 50 now
* About 97% of the wins include an agent kill and timeouts are 0.5 to 3.5%, so no hiding is left. The ladder stays at 89 to 99%

### Part 6: what this means

* **The trap got the agent hunting, and then it can go.** Without it the agent never learned to attack (t17, t18: 0 wins). With it, it learned to hunt (t19, t20). Once it hunts, the trap can be taken away in one 500k stage with no loss
* **The final agent can be danger map + safety filter only**, which is simpler to present. The trap becomes a curriculum step in the story
* The best agent so far is the chain filter base (t13, 7M) -> trap + mixed table (t19, 6M) -> harder table with trap (t20, 8M) -> rule_heavy without trap (t22, 8M), about 29M steps per seed
* For the report, no filter vs filter vs filter + trap, side by side, as decided on 2.12

### Decisions I made

- **Kill 3 and timeout -1 (t19)**
  - Why: with timeout -3 dying mid-game was cheaper than surviving (t18). -1 makes a timeout cost about the same as dying, and kill 3 makes each kill pay
  - Status: provisional (needs team OK)
- **Training tables with mixed bots (1 rule + 2 noisy10), then 2 rule + 1 noisy10, then 3 rule**
  - Why: against 3 rule bots from the start the agent never wins, so there is nothing to learn from. The mixed table gives it wins it can learn from, the harder tables then move it up to the eval opponents
  - Alternatives considered: keeping the t19 table (same_table in t20, 80 to 85.5% vs 92%)
  - Status: provisional (needs team OK)
- **The trap is a training step only, the final agent trains its last part without it**
  - Why: t22 without the trap is as good or better than with it (Part 5), and "danger map + filter" is the cleaner agent to present
  - Status: provisional (needs team OK)
- **rule_heavy schedule for the last part (noisy10 in 4 of 16 stages)**
  - Why: same results as the t20 schedule, fewer sawtooth dips
  - Status: provisional (needs team OK)
- **Deterministic play is the policy we present, sampled moves are a side note**
  - Why: sampled moves lose much more against rule bots (Part 2)
  - Status: provisional (needs team OK)
- **Only seeds 0 and 1 while tuning, about 10 seeds per final config at the end**
  - Why: one laptop, one plan per night. Teddy asked for more seeds, they go into the final runs
  - Status: provisional (needs team OK)

### ANY OBJECTIONS ON:

Please reply in the group if you disagree, otherwise these become team-agreed

* Kill 3, win 3, timeout -1, loss and draw -3
* The trap only as a training step, not in the final agent
* The mixed and harder training tables
* The 70% target counted with deterministic play

### AI-assisted parts

* No new code this time
* The Claude supervisor wrote the plan files, checked each plan on a clean copy of `main` (the plan loads, only the intended settings differ from the run before, a small test run trains and continues from the right models), read the training logs and wrote the analyses, including the game by game comparisons on the same 200 games
* I made the design calls and ran every training run and eval on my laptop

### Open questions for the team

* Confirm everything under "ANY OBJECTIONS ON"
* **10 final seeds?** 10 seeds for the final data preview is enough? too much? good enough ?

### Next task for whoever picks this up

**Same open positions: DQN and the final report.** What's new for them:

**The final report.** The main result is now an agent that beats 3 rule bots 94.5 to 96% of the time (t22, Part 5), shown next to the no-filter agent. The trap story (Part 6) explains how it got there: mixed tables and the trap to start hunting, then the trap removed. All the run folders are on my laptop, I can zip any of them.

**DQN.** Same as last time: it needs the danger map and the filter switches and the same evaluation protocol to compare fairly.

## 2026-12-02 Stage 2 of the project: timeout and bomb_threat runs, the trap and the mixed table (Task 16), and the t19 run

**Author:** Basel Swaid  
**Commits:** `040ce3c` (Task 16 stage 1 trap mask) `0979315` (stage 2 mixed opponent table) `075ac02` (merge PR #19)  
**Tests:** 787 passing (751 before + 36 new). 4 of them need an NVIDIA GPU and are skipped without one

### Start here (the short version)

* **Still 0 wins against rule bots.** Two more reward tries (t17, t18) moved the agent between hiding and dying, but it never wins
* **t17 shows reward hacking.** The bomb_threat bonus got farmed: about 55 bombs per game next to rule bots, almost no kills, and a timeout game paid more than a win
* **t18 shows death got too cheap.** Timeout -3 without the bonus made dying mid-game cheaper than surviving, so losses doubled and kills didn't go up
* **The real reason:** against noisy bots our wins come from the bots dying on their own. The agent never had to learn to kill, and rule bots never die by accident
* **Task 16 (merged today):** a trap on top of the safety filter (forced bomb when it takes away an enemy's last way out) and training tables with mixed bots (1 rule bot + 2 noisy10)
* **t19 starts tonight** with both, plus kill 3 and timeout -1. No results yet, they go in the next entry

### Part 1: t17, timeout -3 and bomb_threat 0.2 (29 to 30.11 night)

* The aggressive mix settings plus the two Task 15 terms, seeds 0 and 1 from the filter agents of the ablation (same start as the aggressive mix, so it's a clean comparison). Plan folder `runs/20261129-211508-889227_ppo-plan_seed0`, 29.11 23:15 to 30.11 03:33
* Results, mean over seeds 0 and 1:
  | Agent | wins vs rule | loss | timeout | self-kills | kills per game vs rule | wins vs noisy10 |
  |---|---|---|---|---|---|---|
  | filter + aggressive mix | 0.25 | 14.8 | 84.5 | 12.8 | 0.07 | 95.0 |
  | t17 | 0.75 | 30.3 | 69.0 | 20.0 | 0.24 | 90.0 |
* **It farmed the bonus.** In the rule stages it placed about 55 bombs per game with a rule bot in range and got 0.12 kills. A timeout game against rule bots paid +10.5 in total (about +15 of it bomb_threat), more than a win against noisy10 (+8.8)
* Seeds 2 to 4 of t17 were stopped so the GPU could go to t18

### Part 2: t18, timeout -3 only (1 to 2.12 night)

* t17 with bomb_threat 0, everything else the same. Plan folder `runs/20261201-210552-655315_ppo-plan_seed0`, 1.12 23:05 to 2.12 03:35
* Results, mean over seeds 0 and 1:
  | Agent | wins vs rule | loss | timeout | self-kills | kills per game vs rule |
  |---|---|---|---|---|---|
  | t17 | 0.75 | 30.3 | 69.0 | 20.0 | 0.24 |
  | t18 | 0.0 | 32.0 | 67.8 | 16.5 | 0.06 |
* Against noisy10, seed 1 stayed at 93% but seed 0 fell to 23.5%. In training both seeds won 92 to 93% of every noisy10 stage, so only seed 0's deterministic play broke (it gets stuck, even against random bots). A check with sampled moves runs before t19
* **Dying became the cheap way out.** In the rule stages a timeout game paid about -5.05 and a loss at about step 350 about -2.83. So the agent learned to die mid-game, and kills stayed at 0.06
* Only 2 wins against rule bots in about 3,500 rule-stage training games. There was nothing for the reward to point at

### Part 3: why it never beats rule bots

* Against noisy10 the agent wins 93% with about 0.5 kills per game, so most bots die by their own random moves. Against random and noisy50 it wins with 0.03 to 0.10 kills per game
* Rule bots don't die by accident: the rule bot itself wins 0 of 100 games against 3 rule bots
* So every reward change only moves the agent between hiding (timeouts) and dying (losses), because a win against rule bots almost never happens in training

### Part 4: the trap (Task 16)

* `env.trap_bomb` (off by default, needs the safety filter on): when a bomb is safe for the agent and it takes away a living enemy's last way out, BOMB is the only allowed action
* Uses the same escape check as the filter, run from the enemy's cell: before the bomb the enemy can escape, after it the enemy can't. An enemy already doomed by another bomb doesn't count
* Same timing as the engine: the new bomb only blocks movement from the next step
* Limit: the check treats crates as permanent, so an enemy can still get out if an earlier blast opens a crate. In a cloud test with the rule bot playing our agent, 11 of 15 forced bombs killed the enemy within 6 steps
* The evaluation plays every run with the trap it trained with. `python -m rl.eval_protocol --run <run> --trap-bomb off` plays a trap agent with its filter but without the trap, to see if it learned to hunt on its own
* The trap costs almost no speed

### Part 5: mixed tables (Task 16)

* A training stage can now play a list of bots, for example `["rule", "noisy10", "noisy10"]`
* Each game the bots get random seats (drawn from the game seed), so the rule bot isn't always in the same corner
* Such a run must set `eval_opponents`, the evaluation still plays one ladder level
* Why: the agent can only win against this table by actually killing the rule bot, and it should win often enough to learn from it
* With plain names everything is exactly as before (checked: same `progress.csv` and model weights as main for a plain run and a filter run)

### Part 6: t19, started tonight

* t18 with kill 1 to 3, timeout -3 to -1 (so a timeout costs about the same as dying), the trap on, and every rule stage replaced by the mixed table. Noisy10 and mixed stages alternate, 12 x 500k, seeds 0 and 1 from the same filter agents. The eval during training and the final eval are still against 3 rule bots
* For the report: no filter vs filter vs filter + trap, side by side
* Results in the next entry

## 2026-11-29 Stage 2 of the project: continuing training, danger map and safety filter, timeout penalty, and the PPO runs from 25.11 to 29.11 (Tasks 12 to 15)

**Author:** Basel Swaid  
**Commits:** `e8be084` (Task 12 part 1 start from a saved model) `b3e20d5` (part 2 plans that start from an earlier plan) `baa19a8` (part 3 README) `67e01c0` (test fix) `f0b4ddb` (merge PR #15) `a74467c` (Task 13 part 1 danger map) `937e892` (part 2 safety filter) `4d0c440` (part 3 evaluation and README) `524a0aa` (merge PR #16) `e48dfcd` (Task 14 init_model_convert) `6f58fdb` (merge PR #17) `f22013d` (Task 15 timeout and bomb_threat) `ba555b6` (merge PR #18)  
**Tests:** 751 passing (633 before + 118 new). 4 of them need an NVIDIA GPU and are skipped without one

### Start here (the short version)

* **We have an agent that plays for real.** With the danger map and the safety filter it wins 93% against noisy10 bots over 5 seeds, breaks about 7 crates a game and kills bots
* **Without the filter it mostly doesn't.** Same setup without the filter, only 2 of 5 seeds actually bomb, the rest win by walking to the gate
* **Nothing beats rule bots, and not even the rule bot does.** The rule bot itself playing as our agent against 3 rule bots wins 0 of 100 games. Our agent stopped dying against them (it hides until the timeout), but still 0 to 0.5% wins
* **Teddy answered (29.11):** the danger map and the filter are legit, the filter agent can be our main result if we show it next to the no-filter agent, and failing against rule bots is fine if we explain why
* **Training can now continue from any saved model**, so long runs go in pieces: look at the results, fix the settings, go on from a checkpoint
* **New reward term for timeouts** (merged today): a timeout now costs like a loss, so hiding is no longer free. The first run with it started tonight, no results yet

### Part 1: continuing training from a saved model (Task 12)

* `PPOConfig.init_model`: a run builds its model from its own config, then loads the weights and optimizer state of a saved model (`model.zip` or any checkpoint). Everything else (rewards, entropy, opponents, stages, device) comes from the new config
* Checked before the run folder exists: the file exists, it's one of our PPO models, same network sizes, same observation and action spaces. Every weight is compared with the file after loading
* The new run gets its own folder and counts its steps from 0. `meta.json` records the source file, its SHA-256 and the step it was saved at
* `env_seed_offset`: shifts the training game seeds so the next piece doesn't replay the same games
* `start_from` in a plan file: seed s starts from seed s of an earlier plan (`"model"`, latest checkpoint, a stage, or a step). Every seed is resolved before anything starts, and the whole plan is refused if one file is missing, listing every problem at once
* README section on continuing training, plus the missing README lines for Tasks 10 and 11

### Part 2: E2b, bigger crate reward (25.11 night)

* E2's shaped_explore with crates worth 0.2 instead of 0.02, trained against random, noisy25 or noisy10, 5 seeds x 1M steps. Plan folder `runs/20261125-195415-469933_ppo-plan_seed0`, 25.11 21:54 to 26.11 03:21
* Results, mean over 5 seeds (win / loss / draw / timeout, %):
  | Trained vs | vs random | vs noisy25 | vs noisy10 | vs rule | crates per game | self-kills |
  |---|---|---|---|---|---|---|
  | random | 4.6 / 8.5 / 1.4 / 85.5 | 3.4 / 54.4 / 3.3 / 38.9 | 0.7 / 91.8 / 1.2 / 6.3 | 0 / 100 / 0 / 0 | 1.21 | 16.9% |
  | noisy25 | 0.3 / 23.4 / 1.8 / 74.5 | 2.9 / 66.5 / 3.1 / 27.5 | 0.9 / 94.1 / 0.8 / 4.2 | 0 / 100 / 0 / 0 | 1.78 | 45.2% |
  | noisy10 | 0 / 56.0 / 3.0 / 41.0 | 0 / 93.3 / 1.5 / 5.2 | 0 / 98.8 / 0.3 / 0.9 | 0 / 100 / 0 / 0 | 2.63 | 79.1% |
* **It bombs now, then dies.** The harder the training opponents, the more crates and the more self-kills. Trained against noisy10 a game lasts 26 steps on average against noisy10

### Part 3: curriculum and death -3 (26 to 27.11)

* curriculum_10M (idle 4M, then noisy25, noisy10, rule 2M each, crate 0.2), started 26.11 17:56. Plan folder `runs/20261126-155640-908613_ppo-plan_seed0`. Seeds 0 and 1 finished, then I stopped it for death3
* Why I stopped it: in the idle stage the training logs showed "break about 3 crates then die" paid about -0.47 per game and waiting paid about -1.0. Dying early was the better deal
* death3: continue seeds 0 and 1 from the end of the idle stage with death and draw -3 instead of -1 and bomb_survived 0.3 instead of 0.05. Plan folder `runs/20261126-221314-938603_ppo-plan_seed0`, 27.11 00:13 to 04:10
* Results, mean over seeds 0 and 1 (win / loss / draw / timeout, %):
  | Run | vs random | vs noisy25 | vs noisy10 | vs rule | crates per game | self-kills |
  |---|---|---|---|---|---|---|
  | curriculum crate02 | 0 / 45.3 / 2.8 / 52.0 | 0.3 / 89.0 / 1.3 / 9.5 | 0 / 98.3 / 0.8 / 1.0 | 0 / 100 / 0 / 0 | 3.16 | 71.5% |
  | death3 | 0 / 16.5 / 1.5 / 82.0 | 0 / 57.0 / 3.0 / 40.0 | 0.2 / 89.0 / 1.8 / 9.0 | 0 / 100 / 0 / 0 | 2.28 | 35.4% |
* death -3 halved the self-kills but still 0 wins, and against random it went back to mostly waiting

### Part 4: the danger map (Task 13)

* `env.danger_obs` (off by default): 2 new observation channels, so the observation is 22 channels instead of 20
  * `danger_soon`: how soon each cell burns (every bomb on the board, chain reactions, range buff, lingering flames)
  * `bomb_escape`: 1 when placing a bomb now still leaves a way out
* Both are computed with the rule bot's own planning code, used read only (nothing in `agents/` changed)
* Checked against the engine itself on 974 real game states: all 16,982 predicted cells burned exactly on the predicted step, and no other cell burned
* A 22-channel run can't continue an older 20-channel model, it's refused with a clear message

### Part 5: the safety filter (Task 13)

* `env.action_mask` (`off`, `board`, `cautious`, off by default): before each step, the actions that leave the agent with no way out are masked, and training uses sb3-contrib's MaskablePPO. Same idea as "shielding" (Alshiekh et al. 2018)
  * `board`: escape every bomb really on the board
  * `cautious`: the rule bot's rule, also counting bombs the opponents could drop right now
* A masked BOMB counts as a WAIT, and when the agent is trapped every action is allowed
* PPO still learns everything else: where to go, when to bomb, crates, kills, the gate
* A random agent with the filter bombed more than 20 times in 15 games against idle bots and died 0 times
* The evaluation plays every run with the settings it trained with. `python -m rl.eval_protocol --run <run> --action-mask off` plays a filter agent without its filter
* New dependency: `sb3-contrib` 2.9.2 (same version as stable-baselines3), only needed with the filter on
* The filter costs speed: 1,129 steps/s with it, 1,409 without it (seed 0 of the ablation, end of training)

### Part 6: the ablation, danger map with and without the filter (27 and 28.11)

* Both from scratch, death3 rewards, smaller PPO updates (n_epochs 4, batch 512, learning rate 1e-4), idle 2M, noisy25 2M, noisy10 3M, no rule stage. 7M steps per seed
* Seeds 0 and 1 of both variants: `runs/20261127-141112-919989_ppo-plan_seed0`, 27.11 16:11 to 22:42
* Seeds 2, 3 and 4 of the filter: `runs/20261128-024002-405184_ppo-plan_seed2`, 28.11 04:40 to 10:06
* Results for seeds 0 and 1 (win / loss / draw / timeout, %):
  | Variant | vs random | vs noisy25 | vs noisy10 | vs rule | crates per game |
  |---|---|---|---|---|---|
  | danger map + filter | 65.8 / 0 / 0 / 34.2 | 89.2 / 1.2 / 0 / 9.5 | **94.5** / 3.0 / 1.5 / 1.0 | 0 / 27.0 / 0 / 73.0 | 9.21 |
  | danger map only | 0 / 0 / 0.2 / 99.8 | 29.0 / 3.8 / 0.5 / 66.8 | 58.0 / 25.2 / 0.2 / 16.5 | 0 / 99.0 / 0 / 1.0 | 0.00 |
* **The filter agent really plays:** 7 to 13 crates a game, 0.46 kills per game against noisy10, almost no self-kills
* **Danger map only learned to never bomb.** Its 58% vs noisy10 are gate wins with 0 crates
* Seeds 2 to 4 of the filter gave the same picture (92.2% vs noisy10), so the filter agent has 5 seeds, see Part 9

### Part 7: training the filter agent against rule bots (27 to 28.11 night)

* Continued seeds 0 and 1 of the filter agent with 4M steps only against rule bots. `runs/20261127-231044-229688_ppo-plan_seed0`, 28.11 01:10 to 04:40
* Results (win / loss / draw / timeout, %):
  | | vs random | vs noisy25 | vs noisy10 | vs rule |
  |---|---|---|---|---|
  | before (Part 6) | 65.8 / 0 / 0 / 34.2 | 89.2 / 1.2 / 0 / 9.5 | 94.5 / 3.0 / 1.5 / 1.0 | 0 / 27.0 / 0 / 73.0 |
  | after rule 4M | 82.2 / 0 / 0 / 17.8 | 70.8 / 1.0 / 0 / 28.2 | 59.2 / 3.8 / 1.2 / 35.8 | 0 / 10.0 / 0.2 / 89.8 |
* **It learned to hide.** Losses against rule bots went down to 10%, but the timeouts went up to 90% and noisy10 fell from 94.5% to 59.2%

### Part 8: a no-filter agent that starts from the filter agent (Task 14)

* `PPOConfig.init_model_convert` (off by default): a run can start from the other kind of model, a MaskablePPO filter model into plain PPO or the other way round. Same weights, checked on load. `meta.json` and `plan.json` record which kind it was and whether it was converted
* Why: the danger-map-only agent from scratch never bombed, so I wanted a no-filter agent that starts from one that already knows how to bomb
* First run: seeds 0 and 1, noisy25 1M, noisy10 2M, rule 3M, filter off. `runs/20261128-090801-528890_ppo-plan_seed0`, 28.11 11:08 to 14:20
  * At the end (after the rule stage) it doesn't bomb at all anymore: 0.00 crates, 89.2% timeouts vs noisy10, 0 wins anywhere
  * So I evaluated the checkpoint at 3M (end of noisy10, before the rule stage) separately for both seeds
* Then seeds 2, 3 and 4 the same way but stopping at 3M: `runs/20261128-235632-967696_ppo-plan_seed2`, 29.11 01:56 to 04:07
* Results per seed at 3M (wins vs noisy10, crates per game vs noisy10):
  | Seed | 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | wins vs noisy10 | 76.5% | 73.0% | 23.0% | 75.0% | 83.5% |
  | crates per game | 0.01 | 0.00 | 4.73 | 0.00 | 4.38 |
* **Only seeds 2 and 4 really play.** Seeds 0, 1 and 3 never bomb, their wins are gate wins. Without the filter, the agent forgets how to bomb safely and goes back to not bombing

### Part 9: the aggressive mix (28.11) and the 5-seed results

* Problem from Part 7: rule-only training made the agent hide. Changes, config only: noisy10 and rule stages alternate (6 x 500k each), kill 0.3 to 1.0, win 1.0 to 3.0, per step -0.001 to -0.003 (an 800-step timeout now costs 2.4, still better than dying at -3)
* All 5 seeds from the filter agents of Part 6, 6M steps each. `runs/20261128-122135-839531_ppo-plan_seed0` (seeds 0 and 1, 28.11 14:21 to 18:53) and `runs/20261128-171429-998284_ppo-plan_seed2` (seeds 2 to 4, 28.11 19:14 to 29.11 01:56)
* **The main table**, mean over 5 seeds (win / loss / draw / timeout, %):
  | Agent | vs random | vs noisy25 | vs noisy10 | vs rule | crates vs noisy10 | kills vs noisy10 |
  |---|---|---|---|---|---|---|
  | danger map + filter (Part 6) | 73.6 / 0 / 0 / 26.4 | 89.9 / 1.1 / 0.6 / 8.4 | **93.1** / 4.2 / 1.1 / 1.6 | 0.2 / 30.4 / 0.2 / 69.2 | 7.19 | 0.48 |
  | filter + aggressive mix | 89.5 / 0 / 0 / 10.5 | **95.8** / 1.0 / 0.3 / 2.9 | **93.9** / 2.8 / 0.5 / 2.8 | 0.1 / 12.4 / 0.3 / 87.2 | 6.94 | 0.45 |
  | no filter, 3M (Part 8) | 23.5 / 1.3 / 0 / 75.2 | 54.1 / 3.8 / 0.5 / 41.6 | 66.2 / 14.8 / 0.4 / 18.6 | 0 / 91.6 / 0 / 8.4 | 1.82 | 0.13 |
* The aggressive mix is better against the weaker bots and keeps noisy10, but against rule bots it still hides: 87% timeouts, 1 win in 1,000 games
* **Why nobody wins against rule bots:** our own rule bot playing as the agent against 3 rule bots, 100 games on the evaluation seeds: 0 wins, 78 timeouts, 22 losses. Against noisy10 the same rule bot wins 98%. So 4 rule bots mostly survive each other until the 800-step limit, and the 70% target is above what the hand-coded bot itself can do
* About 47 hours of GPU runs on my laptop from 25.11 to 29.11

### Part 10: timeout penalty and bomb_threat (Task 15)

* Problem: a timeout paid nothing extra in training, and Stable-Baselines3 treats a game cut at 800 steps as "the game goes on" and adds the value of the last state. So for PPO hiding until the timeout looked fine, which is part of why the agent hides against rule bots
* `reward.timeout` (off by default): a game that reaches the step limit pays this on its last step and ends as a real end, nothing is added on top. The evaluation still counts it as a timeout
* `reward.bomb_threat` (off by default): paid once per bomb the agent places with a living enemy in its blast range
* With both off, training is exactly the same as before
* The run with both on (timeout -3, bomb_threat 0.2, the 5 filter seeds) started tonight at 23:15. No results yet, they go in the next entry

### Part 11: Teddy's answer (29.11)

* The danger map and the safety filter are legitimate
* The filter agent can be our main result, but we have to show it side by side with the agent without the filter
* Losing to rule bots is fine as long as we explain why (Part 9)
* He recommends more random seeds if we have the compute

### Decisions I made

- **Long runs in pieces, continuing from checkpoints**
  - Why: look at the results, fix the settings, go on with the same model instead of starting from zero
  - Alternatives considered: one long run per seed (82 hours for the curriculum)
  - Status: provisional (needs team OK)
- **Death and draw -3 instead of -1, bomb_survived 0.3**
  - Why: with -1, breaking a few crates and dying paid more than surviving
  - Status: provisional (needs team OK)
- **Danger map and safety filter as switches, off by default, using the rule bot's escape check**
  - Why: every run before this either waited or blew itself up. The filter takes away only the moves with no way out, PPO still learns all the rest
  - Alternatives considered: only the danger map (learned to never bomb, Part 6), only death -3 (Part 3)
  - Status: OK'd by Teddy (29.11)
- **Smaller PPO updates: n_epochs 4, batch 512, learning rate 1e-4**
  - Why: in the curriculum logs the updates were way too big in the later stages (approx_kl about 0.2, clip fraction about 0.5)
  - Status: provisional (needs team OK)
- **No rule stage in the ablation, rule bots trained on separately**
  - Why: in the curriculum and in death3 the rule stage wiped out the noisy25 wins
  - Status: provisional (needs team OK)
- **No-filter agent starts from the filter agent and stops at 3M**
  - Why: from scratch it never bombs, and after the rule stage it stopped bombing again (Part 8)
  - Status: provisional (needs team OK)
- **Aggressive mix: kill 1.0, win 3.0, per step -0.003, noisy10 and rule alternating**
  - Why: training only against rule bots taught the agent to hide
  - Status: provisional (needs team OK)
- **A timeout costs like a loss (-3) and ends the game, bomb_threat 0.2, gamma stays 0.99**
  - Why: a timeout is a loss for us, and PPO saw it as "the game goes on"
  - Alternatives considered: a reward for walking toward enemies (I said no)
  - Status: provisional (needs team OK)
- **The filter agent is our main result, shown next to the no-filter agent**
  - Why: it's the only agent that really plays, and the comparison shows what the filter does
  - Status: OK'd by Teddy (29.11)

### ANY OBJECTIONS ON:

Please reply in the group if you disagree, otherwise these become team-agreed

* The danger map and the filter reuse two private rule bot methods (`_possible_bombs`, `_escape_after_bomb`) read only.
* Death, draw and timeout all at -3
* The bigger kill and win rewards of the aggressive mix
* The filter agent as the main result

### AI-assisted parts

* Claude Code wrote the code and the 118 new tests
* The Claude supervisor wrote the specs, reviewed the plans, ran small test runs in the cloud (death -3, the danger map and the mask, the rule bot against rule bots), read the training logs, and verified on its own:
  * every patch applied to a fresh copy of `main` with the full test suite
  * default training is still the exact same model after Tasks 12, 13, 14 and 15 (every weight identical)
  * loading a saved model gives exactly its weights and optimizer state
  * the danger map against the engine on 974 game states, 0 mismatches
  * that `main` on GitHub has exactly the verified code after each merge
* I made the design calls, ran every training run on my laptop, and applied and merged the code

### Open questions for the team

* Confirm everything under "ANY OBJECTIONS ON"
* **The stage 2 target** (70% wins against 3 rule bots): even the rule bot gets 0%. Do we change the target, for example to noisy10, and explain the rule bot result in the report like Teddy said?
* **More seeds:** Teddy recommends more random seeds. My laptop does about one 5-seed experiment per night
* both positions from the 25.11 entry are still open

### Next task for whoever picks this up

**Same open positions as last time: DQN and the final report** (see the 25.11 entry). What's new for them:

**DQN.** To compare fairly with PPO it needs the same two switches: the danger map (`env.danger_obs`) and the filter (`env.action_mask`), with and without, on the same evaluation protocol (`rl/eval_protocol.py`, 5 levels x 200 games). Expect the same thing as PPO without the filter: it learns to not bomb.

**The final report.** The main result is now the filter agent next to the no-filter agent (the table in Part 9), with the rule bot result to explain why nobody beats rule bots. The filter is "shielding" (Alshiekh et al. 2018), that's a starting point for the literature review. All the run folders are on my laptop, I can zip any of them.

## 2026-11-25 Stage 2 of the project: PPO tools, GPU training, reward terms, curriculum and the first PPO experiment (Tasks 8 to 11, E2)

**Author:** Basel Swaid  
**Commits:** `60a5f16` (Task 8 part 1 seeds and evaluation) `9822855` (part 2 training options) `fed33d6` `eafb1e3` (part 3 benchmark) `43daca6` (part 4 runner and plots) `1a9d0b5` (merge PR #10) `41dff1d` (Task 9 part 1 device option) `f352de7` (part 2 GPU benchmark) `617db79` (part 3 README) `bbb1411` (merge PR #11) `8bbf5ee` (Task 10 part 1 reward terms) `7c88940` (part 2 reward logging and eval_opponents) `34e875b` (part 3 E2 plan) `9fe7cef` (merge PR #12) `b4a456f` (Task 11 part 1 idle bots) `b598283` (part 2 curriculum stages) `4ac3898` (part 3 curriculum plan) `2e70bf0` (merge PR #13)  
**Tests:** 633 passing (472 before + 161 new). 3 of them need an NVIDIA GPU and are skipped without one

### Start here (the short version)

* **The rules are final.** the game exactly as it is in the code
* **PPO is our main agent**, DQN comes later as the comparison (someone needs to claim it with a strong computer)
* **I'm claiming PPO.** (if that's okay with you guys) I started it and the whole setup is already on my laptop, so I'd prefer to finish it. If someone else wants it, talk to me first and I'll walk you through exactly what I did so far, then we can swap
* **Everything for the long PPO runs is in:** fixed evaluation seeds, one evaluation protocol, a runner for several seeds with confidence intervals, plots, and a benchmark
* **Training runs on the GPU**, 2.6 times faster than the CPU on my laptop (GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU)
* **PPO learns to just stand still.** The first experiment (E2, 25 runs) tried two new reward terms, more exploration and harder opponents. None of them taught it to bomb. The only variant that wins anything (15% vs noisy25) wins by walking to the gate, not by fighting
* **Next try is a curriculum:** training first against idle bots that never move, then harder ones. The code for it is merged

### Part 1: seeds and the evaluation protocol (Task 8)

* `rl/seeds.py`: two seed ranges that **training never plays**. `EVAL_SEEDS` = 1,000,000 to 2,000,000 for the final evaluation, `TRAIN_EVAL_SEEDS` = 2,000,000 to 3,000,000 for the evaluation during training. If a training env draws one of them, it skips to the next seed (checked on 80,040 training games: 75 skipped)
* `rl/eval_protocol.py`: every PPO run is evaluated the same way, against all 5 ladder levels, 200 games each, deterministic
* **How the agent died**, in 6 classes: its own bomb, an opponent's bomb, or both, each from a fresh blast or from lingering flames
* **Game length by outcome** (steps to death, to a win, to a timeout) instead of "survival time", which would always equal game length
* Run folders now have microseconds in the name, so two runs started in the same second never clash

### Part 2: training options (Task 8)

* `rl/train_ppo.py` can evaluate during training (`eval_every`, `eval_games`) and writes `eval_curve.csv` as it goes, so a stopped run keeps every finished evaluation. The evaluation has its own env and random numbers, so it doesn't change what the run learns
* Checkpoints every N steps, threads, dummy or subprocess envs, and high priority on Windows (`rl/priority.py`, it also keeps the laptop awake)

### Part 3: the laptop benchmark (Task 8 and 9)

* `python -m rl.benchmark_ppo --high-priority` measures how fast PPO trains on this computer and prints the best settings and the steps per seed for a night
* Results on my laptop (i5-13500H, RTX 3050 6 GB, 23.11):
  | | CPU | GPU |
  |---|---|---|
  | One run vs random bots | 399.3 steps/s | **1035.0** steps/s (1 thread, dummy) |
  | One run vs rule bots | 365.9 | **703.6** (4 threads, subproc) |
  | Several runs at once (total) | 445.2 (3 runs x 4 threads) | 977.6 for 1 run, 568.8 for 2, 410.9 for 3 |
  | One 8-hour night, per seed | 2,017,280 | **5,349,376** |
* On the CPU about 97% of training time is the network (the game alone runs at 11,873 steps/s), and the CPU reached 94°C and throttled. This is why we moved to the GPU
* **On the GPU one run at a time is best.** 2 or 3 runs together are slower in total
* 16 or 32 envs are slower than 8, so `n_envs` stays 8
* Made a priority special thread that parses the reset info for the GPU so we can parse data much faster for it not to be a bottleneck

### Part 4: the runner and the plots (Task 8)

* `python -m rl.run_ppo_seeds <plan.json>` trains every seed of every variant in a plan, evaluates each with the protocol and writes `summary.csv` and `aggregate.csv` with **95% confidence intervals**
* `--continue runs/<plan folder>` finishes only what's left after a stop
* `python -m rl.plot_ppo runs/<plan folder>` draws the learning curves (win rate, self-kills, game length)
* A plan refuses to start while `total_timesteps` or `eval_every` is empty

### Part 5: training on the GPU (Task 9)

* `PPOConfig.device`: `"cpu"` (default, exactly as before) or `"cuda"`. Command line: `--device cuda`
* Stable-Baselines3 silently falls back to the CPU when CUDA is missing. Ours **stops before anything starts** and says how to check the install
* `meta.json` records the device actually used and the GPU
* Only training uses the GPU. Evaluation and loading a saved model always run on the CPU
* **GPU runs are not bit-identical**, not to CPU runs with the same seed and not between GPU reruns. Both are valid, this is why we compare means over seeds
* The CUDA torch (2.15.0+cu132) is in **a separate environment outside the repo**, the project's `.venv` stays CPU only. The README has a section on setting it up

### Part 6: the PPO pilot

* PPO v0 against 3 random bots, 301,056 steps (23.11)
* **It learned to wait.** The entropy fell to about 0.003 by 75k steps and games reached the 800-step limit by 125k
* Why: always waiting survives 199 of 200 games against random bots and scores -0.80, a random agent dies after about 11 steps and scores about -1.02. Waiting is the best thing the v0 reward allows

### Part 7: two new reward terms (Task 10)

* `wait`: paid every step the agent WAITs, and when it presses BOMB but no bomb is placed (otherwise BOMB is a free way to wait)
* `bomb_survived`: paid when the agent's own bombs explode, break crates and the agent is still alive. A bomb that breaks nothing pays nothing
* **Both are 0 in v0**, so v0 trains exactly the same model as before
* `progress.csv` now has one column per reward term (`reward_terms/<term>`), so we can see which term the agent actually collects
* `eval_opponents`: who the evaluation during training plays, when it should differ from the training opponents
* `experiments/ppo/e2_waiting.json`: the E2 plan

### Part 8: experiment E2, can PPO get past waiting? (24.11 night)

* 5 variants x 5 seeds x 999,424 steps on the GPU, each evaluated with the full protocol. Plan folder `runs/20261124-150712-251629_ppo-plan_seed0`, commit `9fe7cef`
* Variants: **v0**, **shaped** (wait -0.002, bomb_survived 0.05), **explore** (entropy bonus 0.05 instead of 0.01), **shaped_explore** (both), **shaped_explore_noisy25** (both, trained against noisy25 bots)
* 11 hours in total: 8.3 h training, 2.6 h evaluation
* Results, mean over 5 seeds (win / loss / draw / timeout, %):
  | Variant | vs random | vs noisy25 | vs noisy10 | vs rule |
  |---|---|---|---|---|
  | v0 | 0 / 0.1 / 1.1 / 98.8 | 0 / 42.6 / 4.9 / 52.5 | 0 / 92.2 / 1.1 / 6.7 | 0 / 100 / 0 / 0 |
  | shaped | 0 / 0.8 / 1.0 / 98.2 | 0 / 45.9 / 3.6 / 50.5 | 0 / 92.6 / 0.7 / 6.7 | 0 / 100 / 0 / 0 |
  | explore | 0 / 2.0 / 1.1 / 96.9 | 0 / 45.5 / 4.4 / 50.1 | 0 / 92.4 / 0.6 / 7.0 | 0 / 100 / 0 / 0 |
  | shaped_explore | 0 / 3.3 / 2.3 / 94.4 | 0 / 49.2 / 3.3 / 47.5 | 0 / 90.8 / 0.7 / 8.5 | 0 / 100 / 0 / 0 |
  | shaped_explore_noisy25 | 0 / 1.1 / 0.3 / 98.6 | **15.4** / 35.4 / 2.4 / 46.8 | **4.9** / 87.0 / 0.9 / 7.2 | 0 / 100 / 0 / 0 |
* **No variant learned to bomb:** 0 kills everywhere, at most 0.019 crates per game
* The shaped agents dodge the wait cost by walking back and forth instead of waiting
* `bomb_survived` is almost never earned, the agent has to bomb by chance first
* The noisy25 wins are passive: 0 crates and 0 kills, the agent walks to the gate after the bots blow each other up. Still the first variant that wins anything, and it came from harder opponents, not from the reward

### Part 9: idle bots and curriculum stages (Task 11)

* `agents/idle_bot.py`: **IdleBot** always WAITs. It's training only, never part of the ladder or an evaluation. Against it the agent can learn crates, kills and the gate win without being threatened
* `PPOConfig.stages`: **one run trains one model through several stages** (for example idle, then noisy25, noisy10, rule), each for a fixed number of steps. The model keeps its weights, only the opponents change
* Each stage gets new game seeds, ends with its own saved checkpoint, and is marked in `progress.csv` so the plots show where it starts
* A run against idle bots must say who it's evaluated against, otherwise it refuses to start
* `experiments/ppo/curriculum.json`: the curriculum plan. Stage lengths and the evaluation settings are still empty on purpose

### Decisions I made

- **Rules frozen exactly as coded**
  - Why: every result from here on has to be on the same game
  - Alternatives considered: flames 2 ticks with each buff adding one up to 4
  - Status: team-agreed (22.11)
- **PPO as the main algorithm, DQN as the comparison**
  - Why: PPO fits our game best, DQN is the value-based method from the course so it makes a fair comparison
  - Status: provisional (needs team OK)
  - Not necessary: could be that DQN wins in performance and it would be our go to algorithm in the representation
- **Train on the GPU, evaluate on the CPU**
  - Why: 2.6 times faster training, one exact evaluation for every model
  - Status: provisional (needs team OK)
- **The wait cost also counts a BOMB that places nothing**
  - Why: otherwise BOMB is a free way to wait
  - Status: provisional (needs team OK)
- **bomb_survived only for bombs that break crates**
  - Why: paying for any survived bomb would reward bombing empty corners
  - Alternatives considered: paying per survived bomb
  - Status: provisional (needs team OK)
- **E2 at 1M steps per seed**
  - Why: 25 runs fit in one night, and waiting shows up within the first 100k steps
  - Status: provisional (needs team OK)
- **Curriculum: idle bots first, all stages in one run, fixed steps per stage**
  - Why: the agent can only learn to bomb if trying isn't punished right away, one run per seed keeps the comparison with E2 fair, fixed steps are the same for every seed
  - Alternatives considered: moving on when a win rate is reached (seeds would train different amounts per stage)
  - Status: provisional (needs team OK)

### ANY OBJECTIONS ON:

Please reply in the group if you disagree, otherwise these become team-agreed

* The two new reward terms and their values
* Not bit-identical results on the GPU
* The curriculum with idle bots first

### AI-assisted parts

* Claude Code wrote all the code and the 161 new tests
* The Claude supervisor wrote the specs, reviewed the plans, ran the pilot, and verified the result on its own:
  * every patch applied to a fresh copy of `main` with the full test suite
  * v0 on the CPU still trains the exact same model after Tasks 9, 10 and 11 (two seeds, every weight identical)
  * the seed guard over 80,040 training games, the death classes and game lengths recounted from scratch with 0 mismatches
  * the two new reward terms recounted independently over 1,100 games, 0 mismatches
  * the E2 results recounted from the raw game files, 0 mismatches
  * that `main` on GitHub has exactly the verified code after each merge
* I made the design calls, ran the benchmarks and E2 on my laptop, and applied and merged the code

### Open questions for the team

* Confirm everything under "ANY OBJECTIONS ON"
* **Where we train:** my laptop's GPU does one experiment per night. Jan's GPU is an option to start the DQN training, open to more options  (CUDA torch, tests, benchmark)
* **DQN memory:** the default replay buffer of 1M observations is about 19 GB, it has to be cut to 100k to 200k
* The stage 2 target (70% wins against 3 rule bots) is far: today everything loses 100% to rule bots

### Next task for whoever picks this up

**Open positions: DQN and the final report.** PPO is taken (me, see above), these two are free:

**DQN training until it's done.** DQN is our comparison for PPO, so it should run on the same game, the same opponents and the same evaluation protocol (`rl/eval_protocol.py`, 5 levels x 200 games, `EVAL_SEEDS`). Start with a short run to see how fast it trains on your machine, cut the replay buffer (the default 1M observations is about 19 GB, 100k to 200k is 2 to 4 GB), and expect it to learn to wait too, like PPO did. The E2 results and the reward terms from Task 10 are there to reuse. It's done when DQN has 5 seeds evaluated with the protocol and logged in `docs/EXPERIMENTS.md`, so the report can compare it to PPO.

**The final report.** This covers everything we hand in besides the code: the written report, the literature review, the presentation and the reproduction steps. Everything for it so far is in this file and in `docs/EXPERIMENTS.md`: the problem formulation (observation, actions, rewards in `rl/config.py`), the tabular results, the PPO pilot and E2. It needs an owner who starts the structure now and fills in the results as they come:

* **The written report:** 8 to 20 pages (not counting references), Arial 12, 1.5 line spacing, one-inch margins. Sections from the guideline: Project Overview, Problem Formulation, Methodology (algorithms, implementation, hyperparameter tuning), Results (numbers and what the agent actually does), Discussion (comparison to existing work, limitations), Conclusion. Also a part on what's new in our approach (the opponent ladder, the curriculum with idle bots)
* **The literature review:** why PPO and DQN fit our problem, backed by papers, and the existing work we compare to in the Discussion
* **The presentation:** 15 minutes on 31.12 with slides, 10% of the grade. The spectator mode (after training) gives us the demo
* **Reproduction steps:** a README section with the exact command for every result in the report, the filled plan files committed to `experiments/`, and the final models kept somewhere the team and the lecturer can reach
* **AI use:** the guideline doesn't mention AI tools. Check the course site or ask Teddy how he wants it stated, since Claude Code wrote most of the code

## 2026-11-10 Stage 2, part 1: tabular Q-learning experiments on the tiny stage

**Author:** Joelle  
**Commits:** `b3202a3` (sweep, plots, tests) + the commit that adds this entry and `docs/EXPERIMENTS.md`  
**Tests:** 472 passing (457 before + 15 new in `tests/test_sweep_tabular.py`)

### Start here (the short version)

* **The tabular half of stage 2 is done:** Q-learning on the tiny stage, 4 hyperparameters, 5 to 20 seeds each, plus a confirmation on 20 seeds never used for tuning
* **Main result:** alpha = 1.0 learns about **twice as fast** as v0 (alpha = 0.1) and always finds the shortest route. Confirmed on seeds 100 to 119: faster on 19 of 20 seeds (sign test p = 0.00004)
* **The tabular agent fails completely on the full game** (0% wins, about 90% self-kills): its state cannot see crates or opponents. This is our argument for PPO
* **The PPO half of stage 2 is not started** and needs an owner
* All runs are on commit `b3202a3` with a clean working tree, logged in `docs/EXPERIMENTS.md`

### What I did

* `rl/sweep_tabular.py`: runs a hyperparameter sweep over several seeds and writes summary tables
* `rl/plot_tabular.py`: one learning-curve figure per parameter
* `tests/test_sweep_tabular.py`: 15 tests
* `experiments/tabular/`: the plan files of the alpha and confirmation runs
* `rl/train_tabular.py` (Basel's file): an optional `on_episode_end` hook so the sweep can test the agent during training. Training itself is unchanged, a test checks the Q-table is identical with and without the hook
* `requirements.txt`: added `matplotlib` (only needed for the figures)

### How it works

* `python -m rl.sweep_tabular` runs the default plan with 5 seeds. `--plan experiments/tabular/alpha.json --seeds 20` runs another plan
* **One parameter at a time:** every config is v0 with exactly one value changed. v0 itself runs once per seed and is shared by all groups (13 configs, not 16)
* Every 50 episodes the **greedy** policy (no exploration) plays one game. `learned_at` = the first checkpoint from which every later one succeeds
* Why greedy and not training success: with `epsilon_end = 0.05`, training success stays around 90% even when the policy is already perfect
* `optimal` = the agent takes the fewest steps possible. That minimum (7 steps) is not assumed: `shortest_solution` finds it by a breadth-first search over every action sequence, directly on the engine
* Every run is a normal tabular run folder inside one sweep folder, plus `plan.json`, `summary.csv`, `checkpoints.csv` and `aggregate.csv`
* `python -m rl.plot_tabular runs/<sweep folder>` writes `plots/<param>.png`: left the share of seeds whose greedy policy solves the stage, right the training success (moving average, mean and std over seeds)

### Results

Main sweep, 5 seeds (`learned_at` = mean and std over seeds, lower is faster):

| Parameter | Value | Solved | Optimal | learned_at |
|---|---|---|---|---|
| alpha | 0.01 / 0.05 / **0.1 (v0)** / 0.3 / 0.5 / 1.0 | all 5/5 | 5, 5, 4, 3, 5, 5 | 2430, 1280, 970, 640, 790, **540** |
| gamma | 0.5 / 0.9 / 0.95 / **0.99 (v0)** | all 5/5 | 5, 5, 3, 4 | 1130, 990, 980, 970 |
| epsilon_decay_fraction | 0.2 / 0.5 / **0.8 (v0)** | all 5/5 | **1**, 4, 4 | **530**, 840, 970 |
| episodes | 300 / 1000 / **3000 (v0)** | **0/5**, 5/5, 5/5 | 0, 2, 4 | n/a, 730, 970 |

Alpha with 20 seeds: 0.01: 2462, 0.05: 1335, 0.1: 1008, 0.3: 662, 0.5: 710, 1.0: 582. Optimal route 20/20 only for 0.5 and 1.0

Confirmation on new seeds 100 to 119:

| | v0 (alpha 0.1) | Tuned (alpha 1.0) |
|---|---|---|
| learned_at | 998 +- 170 | **495 +- 203** |
| Optimal route | 15/20 | **20/20** |
| Faster on the same seed | | **19 of 20** (p = 0.00004) |

v0 agent (seed 0) on the full game, 100 games each:

| Opponents | Win | Draw | Loss | Timeout | Self-kill |
|---|---|---|---|---|---|
| 3 random | 0% | 5% | 89% | 6% | 94% |
| 3 noisy25 | 0% | 0% | 97% | 3% | 89% |
| 3 rule | 0% | 0% | 100% | 0% | 91% |

### What we learned

* **alpha has the largest effect.** 0.1 and below are clearly slower. From 0.3 up it is a plateau within the noise, even with 20 seeds
* **alpha = 1.0 works because the tiny stage is deterministic:** the same action in the same state always gives the same result, so there is no noise to average. This should not carry over to the full game
* **gamma barely matters** because an episode is only about 7 steps long
* **Exploration vs exploitation:** faster epsilon decay learns sooner (530) but only 1 of 5 seeds found the optimal route
* **300 episodes are not enough.** But episodes and the epsilon schedule are coupled (epsilon decays over a fraction of the episodes), so 1000 vs 3000 mostly measures the schedule
* **Q-learning is off-policy:** the greedy policy solves the stage long before training success rises, because the agent is still exploring
* **Why tabular fails on the full game:** it memorised one route for the fixed map. On random maps the crate it expects is not there and it walks back into its own fire. Its state has no crates, opponents or other bombs, and a table cannot hold the full observation, so the full game needs function approximation (PPO)

### Decisions I made

- **Measure learning with the greedy policy at checkpoints**
  - Why: training success is capped by exploration (epsilon 0.05), so it never shows when the policy is learned
  - Alternatives considered: 90% training success over 100 episodes (v0 only reached 83%)
  - Status: provisional (needs team OK)
- **One parameter at a time, v0 shared**
  - Why: every difference comes from one value, 13 configs instead of a 216 config grid
  - Alternatives considered: a full grid (misses nothing, but 16 times more runs and harder to read)
  - Status: provisional (needs team OK)
- **Confirm on seeds never used for tuning (100 to 119)**
  - Why: choosing and confirming on the same seeds would overstate the gain
  - Status: provisional (needs team OK)
- **Tuned tiny-stage config: alpha = 1.0, everything else v0**
  - Why: fastest, optimal route on every seed, and a single change keeps the comparison clean
  - Alternatives considered: alpha 1.0 with epsilon decay 0.5 (faster maybe, but never tested together)
  - Status: provisional. `TabularConfig` in `rl/config.py` is unchanged, it is the team's call whether v0 should become 1.0
- **matplotlib in requirements.txt**
  - Why: the figures for the report. Only `rl.plot_tabular` imports it, its test skips without it
  - Status: provisional (needs team OK)

### AI-assisted parts

* Claude wrote the sweep, plot and test code and the hook, checked the 7-step optimum by exhaustive search, and checked that the results are identical on two different machines
* I chose the tuned config, ran every experiment on my machine, and committed

### Open questions for the team

* **Who takes PPO?** The M1 done-criterion (a trained agent beats random bots over 3 seeds) can only be reached with PPO
* OK to add `matplotlib`?
* **Small bug in** `new_run_dir`**:** folders are named by the second, so two runs of the same kind and seed started in the same second crash with `FileExistsError` (happened with `evaluate_agent` run twice quickly). The sweep avoids it with subfolders. Possible fix: add milliseconds or a counter
* The epsilon schedule depends on the episode count. Should it decay over a fixed number of episodes instead?
* Should the v0 tabular alpha become 1.0?

### Next task for whoever picks this up

**Stage 2, part 2: PPO.** First measure how long PPO training takes on your machine with a short run, then train PPO against `random` with several seeds, find how many steps and which settings it needs before it stops just waiting, evaluate on unseen seeds, log in `docs/EXPERIMENTS.md`, and climb the ladder. `rl/sweep_tabular.py` shows a pattern for running seeds and summarising them.

## 2026-11-10 Buffs, fuse 4 everywhere, last items of stage 1 of the project (Task 7)

**Author:** Basel Swaid  
**Commits:** `818911c` (part 1 engine) `9078cc6` (part 2 bots and evaluation) `596c1fa` (part 2b bot fix) `417b2ac` (part 3 observation and reward) `43eaef4` (part 4 UI) `2826b73` (part 5 README) `2ad685c` (part 6 Windows fix) `d6c25de` (merge PR #8) 
**Tests:** 457 passing (353 before + 104 new)

### Start here (the short version)

* **Stage 1 of the project is finished.** Everything is set up for training
* **The game is now fuse 4 everywhere:** humans in the UI, the bots, the evaluation and the agent all play the exact same rules
* **Three buffs:** bigger blast (range), extra bomb, and burn (fire that lasts longer around the bomb). Speed was dropped
* The rule bot understands buffs, the agent's observation shows them, and the UI draws them
* Old saved PPO models no longer load (the observation changed). They were only smoke runs anyway
* **Install the RL packages** (`pip install -r requirements.txt`), otherwise 72+ tests are skipped and you aren't really testing the RL code

### The rules now

* `GAME_RULES` = fuse **4**, flames **4**, buffs on. The engine defaults (fuse 4, flames 1, no buffs) didn't change, so the old tests still describe the original game
* Games stop at **800 steps** in both training and evaluation (evaluation used 400 before)
* With buffs off the engine plays **exactly** like before (checked on 20,000 random games against the old engine)

### Part 1: buffs in the engine

* All buff numbers live in **one place**, `BUFF_RULES` in `game/environment.py` (v0):
  | Buff | Effect per pickup | Start | Max | Drop chance |
  |---|---|---|---|---|
  | Range | +1 blast range | 2 | 5 | 15% |
  | Extra bomb | +1 bomb at the same time | 1 | 3 | 15% |
  | Burn | +1 burn level | 0 | 2 | 10% |
* **Burn:** level 1 = the bomb's cell and 1 tile each way burn **5** ticks, level 2 = 2 tiles each way burn **6** ticks. The rest of the blast burns the normal 4. It never goes past the blast
* **Drops:** each destroyed crate rolls once (40% total, about 6 to 7 buffs per game). The gate crate never drops. Drops use their **own random stream**, so a seed still gives exactly the same crates
* **Pickup:** walk onto it. If two characters land on it together, a random one gets it (not the lowest id, that would always favour our agent)
* A fresh blast destroys buffs on the floor, but not the ones it just dropped. Lingering flames don't destroy buffs
* **Each bomb remembers** the range and burn its owner had when placing it
* A fresh blast never shortens a cell that is already burning longer
* New: `state["buffs"]`, `state["buff_rules"]`, each character's levels and bombs left, each bomb's range and burn, and the events `buff_dropped`, `buff_picked`, `buff_destroyed`
* `start_buffs` lets a game start with characters already buffed (used by the measurement tool, maybe useful for curriculum later)

### Part 2: bots and evaluation

* **Rule bot**: reads each bomb's own range and burn, handles several bombs, and only places a second bomb if it can still escape everything
* **A bug the builder found (part 2b):** when ranges were different, the bot thought an opponent's *possible* bomb would stop its own longer blast, so it walked into its own fire. Fixed, with a test. Without buffs the bot plays exactly as before (240 of 240 games identical)
* New tool `agents/buff_eval.py`: the rule bot starts with a buff against 3 rule bots or 3 `noisy25` bots, and reports wins, survival, kills and self-kills
* **The ladder still gets harder level by level** (200 games each, final code):
  | Level | Win as agent vs 3 random | Rule bot's win vs 3 of this level |
  |---|---|---|
  | random | 0% | 100% |
  | noisy50 | 0.5% | 99.5% |
  | noisy25 | 19% | 99% |
  | noisy10 | 52% | 94% |
  | rule | 100% | 1% (73% timeouts) |

  The noisy levels are much weaker as agents with fuse 4 than with fuse 9 (noisy25 was 59.5%)

### Part 3: what the agent sees and gets

* The observation now has **20 layers** (was 10). New: each bomb's range and burn, buffs on the floor (one layer per type), my bombs left, my range, my burn, and each opponent's range, bombs left and burn. Everything stays between 0 and 1
* The agent still has **6 actions**
* New reward term `buff` for picking up a buff, only when it really raises a level. **v0 = 0** (off)
* The tabular tiny stage stays without buffs

### Part 4: UI

* Three original buff icons that bob on the floor, a pop when they drop, a sparkle when picked up, a puff when destroyed
* Cells burning longer than normal are drawn as **pink embers**
* The side panel shows each character's levels as pips
* Buffs are drawn above flames, otherwise a fresh drop would be hidden under its own crate's fire

### Part 5 and 6: README and a Windows fix

* README: a new section with the `rl/` commands and the buff rules, plus the sentences that became false (fuse 9, one bomb)
* **Windows bug (from Task 6):** the PPO script never closed its `progress.csv`, and Windows can't delete an open file, so 2 tests failed on Windows only. Now every log file and training env is closed, even if a run crashes. 5 new tests check it

### Decisions I made

- **Fuse 4 everywhere**
  - Why: the bomb reward arrives 4 ticks after placing instead of 9, so the agent learns faster, and one rule set means the agent never plays different rules than it trained on
  - Alternatives considered: fuse 9 for humans and 4 for training (the agent would misjudge bombs in the real game)
  - Status: provisional (needs team OK)
- **Keep the 800 step limit, also in evaluation**
  - Why: better a long game than cutting one off early
  - Status: provisional (needs team OK)
- **Three buffs, speed dropped**
  - Why: speed changes how movement works and brought too many edge cases (two moves per tick, fire on the middle tile, 22 actions). Range, extra bomb and burn only touch bombs
  - Alternatives considered: speed as 2 moves per tick
  - Status: provisional (needs team OK), speed can come back later as an extra
- **Burn 5 then 6 ticks**
  - Why: 8 ticks would trap the agent in its own fire a lot early in training
  - Alternatives considered: 6 then 8 ticks
  - Status: provisional (needs team OK)
- **Drop rates 15% / 15% / 10%**
  - Why: about 6 to 7 buffs per game, more chaotic
  - Status: provisional, to decide again with the trained agent
- **Random tie when two characters take the same buff**
  - Why: lowest id would always favour our agent
  - Status: provisional (needs team OK)
- **Buff reward off (0) for now**
  - Why: first see if the agent picks buffs up on its own
  - Status: provisional (needs team OK)

### ANY OBJECTIONS ON:

* Fuse 4 everywhere and the 800 step limit
* The three buffs and their numbers in `BUFF_RULES`
* Dropping speed
* The 20 observation layers

### AI-assisted parts

* Claude Code wrote all the code and the 104 new tests
* The Claude supervisor wrote the spec, reviewed the plan, and verified the result on its own:
  * the engine with buffs off against the old engine on 20,000 random games
  * its own model of the blast and buff rules compared step by step over 9,000 random games
  * the drop rates and the random tie
  * the observation and reward against its own version on 400 games from all 4 points of view
  * the ladder re-run on the final code
  * the new tests really fail without the Windows fix
* I made the design calls (fuse, buffs, burn, drop rates), and applied and merged the code

### Open questions for the team

* **Extra bomb max 2 or 3?** With fuse 4 you need a new cell for every bomb, so you can place one at most every other tick, and your first bomb explodes 4 ticks after you placed it. A third bomb can only go down on the tick your first one explodes, so level 3 almost does nothing
* **Drop rates:** the buff measurement only measures our simple bot (it can't escape long blasts and almost never uses a second bomb). Decide with the trained agent
* README line 5 still says there's no training code

### Next task for whoever picks this up

**Stage 2 of the project: the first real training runs.** Everything is ready. The idea is to show that our setup actually learns something before trying anything fancy: tabular Q-learning on the tiny stage, and PPO against the easiest opponents first, each with several seeds, evaluated on games it never trained on and logged in `docs/EXPERIMENTS.md`. Expect the first PPO runs to learn to just wait (that's what the smoke runs did), so a big part of this task is finding out how many steps and which settings it needs before it starts bombing crates and surviving. Then climb the ladder.

## 2026-11-05 Stage 1 of the project setup: evaluation, opponent ladder, Gym wrapper, training scripts (Task 6)

**Author:** Basel Swaid  
**Commits:** `dfa12f0` (part 1 evaluation) `d993524` (part 2 ladder) `97ff122` (part 3 Gym wrapper) `4930028` (part 4 training scripts) `682cb88` (merge PR #7)  
**Tests:** 353 passing (256 before + 97 new).

### Start here (the short version)

* Stage 1 of the project is now about **setup only**: everything needed so stage 2 of the project can start training on day one. **Nothing was trained for real yet**, only tiny smoke runs to prove every script works end to end
* Four new pieces:
  1. **Evaluation can play the real game timing** (`--game-rules`)
  2. **An opponent ladder** from easy to hard: `random < noisy50 < noisy25 < noisy10 < rule`
  3. **A Gym wrapper** in `rl/` that turns our game into a standard RL environment
  4. **Training scripts** for tabular Q-learning and PPO, an agent evaluator, and run logging
* **Every MDP number (rewards, step limit, hyperparameters) lives in one file:** `rl/config.py`, marked v0. Changing a value never needs code changes

### New packages

* `requirements.txt` now has `numpy`, `gymnasium`, `torch` and `stable-baselines3` (min versions that work on Python 3.10 to 3.13)
* Install: `pip install -r requirements.txt` (on Windows this gives the small CPU torch automatically)
* On Linux run `pip install torch --index-url https://download.pytorch.org/whl/cpu` first or pip downloads several GB of GPU libraries we don't need
* You can still play the game and run the old tests without these packages, the RL tests just skip

### Part 1: evaluation with the real rules

* `agents/match.py`: `play_game(..., rules=None)`. No `rules` means exactly the old behavior (checked on 150 games against the old file)
* `agents/evaluate.py`: new `--game-rules` flag, and the output now prints which rules were used
* Run: `python -m agents.evaluate --games 200 --game-rules`
* Result with the real rules: rule bot as agent vs 3 random bots wins 100%, random bot wins 0%

### Part 2: opponent difficulty ladder

* New file `agents/noisy_bot.py`: a rule bot that takes a random action some % of the time (Joelle's `rule_bot.py` and `random_bot.py` are untouched)
* `LADDER` has 5 levels: `random`, `noisy50` (50% random), `noisy25`, `noisy10`, `rule`
* Run both ladder tables: `python -m agents.ladder_eval --games 200 --game-rules`
* It really is a ladder (200 games each, real rules):
  | Level | Win as agent vs 3 random | Rule bot's win vs 3 of this level |
  |---|---|---|
  | random | 0% | 100% |
  | noisy50 | 30% | 99% |
  | noisy25 | 59.5% | 75.5% |
  | noisy10 | 83.5% | 27% |
  | rule | 100% | 0% (90.5% timeouts) |
* Why it matters: stage 2 of the project can train in steps (random first, then harder levels) instead of jumping straight from "opponents kill themselves" to "opponents never die"

### Part 3: the Gym wrapper (`rl/`)

* `rl/bomberman_env.py`: `BombermanGymEnv(opponents=...)`, a standard Gymnasium environment around our engine. **The engine itself is untouched**
* Always plays the real game: `GAME_RULES` and random crates
* **Opponents** are a parameter:
  * a ladder level name like `"random"` or `"noisy25"` (3 bots of that level)
  * a list of your own controllers (later: frozen copies of our agent)
  * or `None` for single player (you can only lose there, the gate never opens without NPCs)
  * NPCs that get no controller just stand still and wait
* **Actions:** 6 (up, down, left, right, wait, bomb) as numbers 0 to 5
* **Observation:** 10 layers of 11×11 grids, all values between 0 and 1
  1. walls
  2. crates
  3. bombs (how long until they explode)
  4. flames (how long they still burn)
  5. me
  6. opponents
  7. gate hidden
  8. gate closed
  9. gate open
  10. "my bomb is ready" (the whole layer is 1 or 0)
* The observation can be built **from any character's point of view** (`encode_observation(state, me)`), so a frozen agent playing as an NPC sees itself as "me"
* **Reward v0** (all in `rl/config.py`):
  | Event | Reward |
  |---|---|
  | win | +1.0 |
  | loss (any death, including my own bomb) | −1.0 |
  | draw | −0.5 |
  | each opponent my blast killed (lingering flames count) | +0.3 |
  | each crate my blast destroyed | +0.02 |
  | every step | −0.001 |
  | a move that didn't move me (wall, crate, bomb) | −0.01 |
* `info["reward_terms"]` shows how much each term contributed on every step, useful in stage 2 of the project to see *why* the agent gets its reward
* **Episode ends** (`terminated`) on win, loss or draw. **Cut off** (`truncated`) after 800 steps (about 3.3 minutes of play)
* Seeds match `play_game`: `env.reset(seed=5)` is exactly the same game as the bot evaluation with seed 5, so agents and bots are compared on identical games
* Passes Gymnasium's official `check_env`

### Part 4: training scripts and logging (smoke runs only)

* **Tabular Q-learning** (our own code, no library): `python -m rl.train_tabular --episodes 3000 --seed 0`
  * Plays a **tiny practice stage** (`rl/tabular_env.py`): single player, fixed map, the episode ends when the first crate is destroyed or the agent dies
  * Reward: +1 crate destroyed while alive, −1 death, −0.001 per step
  * State: my position + my bomb (cell and countdown) + where my old flames still burn
  * Smoke run: 2 seconds, the agent destroys a crate without dying in 100% of the evaluation games
* **PPO** (Stable-Baselines3, cited in the code): `python -m rl.train_ppo --timesteps 10000 --seed 0`
  * Plays the full game vs 3 random bots, with a small network made for our 11×11 grid (SB3's default needs bigger images)
  * Smoke run: under a minute. The agent mostly learns to wait (expected after only 10,000 steps, that's what stage 2 of the project fixes)
* **Evaluate any saved agent:** `python -m rl.evaluate_agent --run runs/<folder> --opponents random` (tabular also has `--stage tiny|full`)
* **Every run gets its own folder** in `runs/` (ignored by git) with its config, seed, git commit, whether there were uncommitted changes, package versions, metrics and the saved model, so every result can be reproduced
* `docs/EXPERIMENTS.md` is ready: one row per run we want to keep (smoke runs don't go there)
* Every script takes `--config my_overrides.json` to change values without touching code, for example `{"max_steps": 600, "reward": {"kill": 0.5}}`

### Decisions I made

- **Stage 1 of the project is setup only, training moves to stage 2**
  - Why: experiments should start on a finished setup, not one that keeps changing
  - Alternatives considered: first training runs already in stage 1 (would mix building and research)
  - Status: provisional (needs team OK)
- **All MDP values in one config file, marked v0**
  - Why: the team can change any number at the meeting without anyone rewriting code
  - Alternatives considered: values spread across the scripts
  - Status: provisional (needs team OK)
- **The reward v0 table above, with the win larger than everything else combined**
  - Why: kills and crates guide the agent but never pay more than winning, so kamikaze kills don't pay off
  - Alternatives considered: only win/loss rewards (very slow to learn), bigger kill rewards (risk of suicide attacks)
  - Status: provisional (needs team OK)
- **Episode cut off at 800 steps**
  - Why: long enough to finish a real game, short enough that a waiting agent doesn't run forever
  - Alternatives considered: 400 (the evaluation limit, too short with the 9 tick fuse)
  - Status: provisional (needs team OK)
- **Tabular only on a tiny stage**
  - Why: a table can't hold the full game, the tiny stage is our "fundamentals" algorithm from the course
  - Alternatives considered: tabular on the full game (billions of states, can't work)
  - Status: provisional (needs team OK)
- **PPO first, DQN in stage 2 of the project**
  - Why: PPO is more forgiving for a first setup
  - Status: provisional (needs team OK)
- **NPCs without a controller stand still**
  - Why: lets us build an easy "target practice" stage for the curriculum later
  - Alternatives considered: removing extra NPCs (changes the game)
  - Status: provisional (needs team OK)
- **Opponent ladder levels 50%, 25% and 10% random**
  - Why: the two tables above show each step really is harder
  - Status: provisional (needs team OK)

### ANY OBJECTIONS ON:

Please reply in the group if you disagree, otherwise these become team-agreed

* The reward values, the 800 step limit and the PPO and tabular settings in `rl/config.py`
* The observation layers
* The ladder levels
* Moving all real training to stage 2 of the project

### AI-assisted parts

* Claude Code wrote all the code and the 97 new tests
* The Claude supervisor planned the spec, reviewed the plan, and verified the result on its own machine with every package installed:
  * every part's tests
  * the old evaluation unchanged on 150 games
  * the ladder order on seeds the builder never used
  * the wrapper's rewards and observation compared step by step with its **own independent implementation** over 330 games (every reward term covered)
  * its own smoke runs
* I made the design calls and applied and merged the code

### Open questions for the team

* Confirm everything under "ANY OBJECTIONS ON"
* **Buffs** (bigger blast, speed) are the last game item of stage 1 of the project. We need to decide how speed works when one step is one tile
* Literature review and report skeleton: who takes them (the guideline wants the algorithm choice justified with state of the art research)
* `agents/evaluate.py` still stops games at 400 steps: with the real timing, rule bot vs rule bot times out 90% of the time
* Give the Claude GitHub App access to the repo (every task so far needed a patch file instead of a direct push)
* README: add the `rl/` commands

### Next task for whoever picks this up

**Buffs (last item of stage 1 of the project).** Crates should sometimes drop a buff when destroyed, with a probability per buff. We planned a bigger blast range and more speed(idk if thats relevant). The engine already reads its rules from settings, so buffs should fit the same way, and the wrapper's observation will need a layer for buffs on the floor and for each character's current buffs. Speed needs a decision first, because one step is exactly one tile.

**Stage 2 of the project: first real training.** Everything is ready: pick an opponent level, run `rl.train_tabular` or `rl.train_ppo` with a real number of steps and several seeds, evaluate with `rl.evaluate_agent`, and log every run you keep in `docs/EXPERIMENTS.md`. Start with the tiny stage and PPO vs `random`, then climb the ladder.

## 2026-11-02 Retro UI and real game timing (Tasks 4 and 5) + track B review

**Author:** Basel Swaid  
**Commits:** `e95e102` (merged Joelle's PR #4) `b78935e` `05c5c60` `588e56f` (UI) `efacc27` (merge PR #5) `7a020d8` `1e887b1` `59733c2` (timing) `03cb261` (merge PR #6)  
**Tests:** 256 passing (104 before today + 109 UI + 43 timing) and UI tests skip cleanly without pygame

### What I did

* Built a playable retro game window in `ui/` (Task 4)
* Measured the original game's timing from a gameplay video and matched our game to it (Task 5)
* Updated the rule bot so it understands the new timing
* Each task was planned first, reviewed, built in stages and verified before merging

### How it works

* Start the game with `python -m ui` from the repo folder
* Start screen has three modes
  * **Free World** you alone with no bots to test the rules
  * **Player vs Bots** you against 3 bots (Random, Rule or Mixed)
  * **Agent Spectator** a NOT READY placeholder until we have a trained agent
* The game ticks every 250 ms by itself and the last key you pressed is your move (holding a key keeps walking and no key means wait)
* Characters slide between cells and flames fade out as they burn down
* The UI only reads the game state and sends actions so it never changes any rule and training never opens a window
* Real game timing lives in one place: `GAME_RULES` in `game/environment.py` (fuse 9 ticks and flames 4 ticks)
* `BombermanEnv()` still uses the old values (fuse 4 and flames 1) so all old tests are untouched and the real game uses `BombermanEnv(**GAME_RULES)`
* Flames stay deadly while they burn: walking into a burning cell kills you
* The state now has `flames` (burning cells with ticks left) and `rules` (the timing this game uses)
* `game/play.py` is still the simple debug client with the old rules

### Decisions I made

- **Auto tick every 250 ms in the UI**
  - Why: feels like a real game and matches the measured walking speed of the original (0.26 s per tile)
  - Alternatives considered: tick only when a key is pressed (turn based, does not feel like the original)
  - Status: provisional (needs team OK)
- **Bomb fuse 9 ticks (about 2.25 s)**
  - Why: measured from the original game, a longer tick would have made walking twice as slow
  - Alternatives considered: keeping 4 ticks with a longer tick (slow motion and still only 4 steps to escape)
  - Status: provisional (needs team OK)
- **Flames stay deadly for 4 ticks (about 1 s)**
  - Why: measured from the original game where flames kill while they burn
  - Alternatives considered: flames only visual after the first tick (confusing to walk through fire)
  - Status: provisional (needs team OK)
- **Fuse and flames are settings with the old values as defaults**
  - Why: old tests stay untouched and humans and the agent play the same `GAME_RULES`
  - Alternatives considered: changing the constants (would break most existing tests)
  - Status: provisional (needs team OK)
- **I approved updating the rule bot** (`agents/rule_bot.py` only, minimal lines)
  - Why: the bot had the old fuse built in and walked into burning flames, under the new rules it won only 3.5% and now wins 100% with no self kills
  - Status: done
- **Retro look: pixel art and font drawn in code with the PICO-8 palette, dark grey floor**
  - Why: our own art with no image files or licenses, the grey floor keeps bombs visible (black hid them)
  - Alternatives considered: free art packs (not ours), black floor (bombs disappeared)
  - Status: provisional (needs team OK)
- **Game name is a placeholder "BOMB ARENA"** in one constant in `ui/config.py`
  - Status: open, the team picks the real name

### ANY OBJECTIONS ON:

* **Game timing:** the bomb now explodes after 9 ticks (about 2.25 s) and flames stay deadly for 4 ticks (about 1 s), measured from the original game. The agent will learn with these values through `GAME_RULES`
* **Rule bot update:** I changed `agents/rule_bot.py` (only the needed lines) so it reads the timing from the game and avoids burning flames. Under the new timing it went from 3.5% wins to 100% and with the old timing it plays exactly as before
* **UI and how the game plays:** `python -m ui` with three modes (Free World, Player vs Bots, Agent Spectator placeholder), an automatic tick every 250 ms (your last key is your move and no key means wait), smooth movement and fading flames
* **How the game looks:** retro pixel art drawn in code with the PICO-8 colors, four original hooded characters (blue, red, green, orange), dark grey floor, black border on the closed gate, placeholder name "BOMB ARENA"

### AI-assisted parts

* Claude Code wrote the UI, the timing changes, the bot update and all new tests
* The Claude supervisor planned the specs, reviewed every plan, measured the original game's timing frame by frame from my video, and verified each patch (default rules identical to Jan's original engine on 20,000 games, the new flame rules checked over 1,200 full games)

## 2026-10-31 Track B baseline bots (random bot + rule bot)

**Author:** Joelle  
**Commits:** 755fdca (bots, match runner, evaluation, tests)  
**Tests:** 104 passing (88 earlier tests unchanged + 16 new in `tests/test_bots.py`)

### What I did

- Added the `agents/` package with a random bot and a rule-based bot
- Added `agents/match.py` to play one seeded game between any four bots and record what happened
- Added `agents/evaluate.py` to compare the bots over many seeded games
- Added `tests/test_bots.py`
- `game/environment.py` and all earlier tests are untouched

### How it works

- Every bot has `reset(seed)` and `act(state, me)`: it reads `env.get_state()` and the ID it controls and returns one `Action`, so the same bot can sit in any seat (agent or NPC)
- `RandomBot`: a uniformly random action out of all six every turn, seeded
- `RuleBot` re-plans every turn in this order: survive, take the open gate (agent only), bomb if it hits a crate or an opponent and an escape exists, walk to the nearest such bomb spot, wait
- Survival: it predicts on which action each bomb explodes, including chain reactions, and searches over (cell, time) for a way to a cell no blast will reach
- It also assumes any opponent without an active bomb might drop one this action, and prefers moves that stay safe even then
- Play a game: `play_game({0: RuleBot(), 1: RandomBot(), 2: RandomBot(), 3: RandomBot()}, seed=0)`
- Compare the bots: `python -m agents.evaluate` (add `--games 500` for more)

### Results (`python -m agents.evaluate --games 200`, seeds 0..199)

- Agent seat vs 3 random NPCs: rule bot wins 100% (0 suicides, 8.6 crates per game); random bot wins 0%, loses 96.5%, draws 3.5%, and always dies by its own bomb
- Mixed table (2 rule + 2 random, seats rotated): rule bots died 0%, random bots 87%
- 4 rule bots against each other: nobody died in 40 games, all hit the 400 step limit
- Rule bot alone (single player): clears all 18 crates and never dies (30 seeds, fixed and random maps)

### Decisions I made

- **Bot interface**: `reset(seed)` + `act(state, me)` reading only `get_state()`
  - Why: the bots stay outside the engine and the Gym wrapper can swap any of them into any NPC seat
  - Alternatives considered: giving bots the env object (they could change the game by accident)
  - Status: provisional (needs team OK)
- **Random bot uses all six actions equally, including BOMB**
  - Why: the weakest possible baseline, no knowledge at all
  - Alternatives considered: a random bot that avoids suicide (that is already a small rule bot)
  - Status: provisional (needs team OK)
- **Rule bot is cautious about opponents' next bomb**
  - Why: without it the rule bot lost 1 of 60 games (seed 0): an NPC bombed the only exit of the corner it fled into. With it: 0 losses in 200 games
  - Alternatives considered: ignoring bombs not yet placed (simpler, 1.7% losses)
  - Status: provisional (needs team OK)
- **The 400 step limit lives in** `agents/match.py` **only and is reported as** `"timeout"`
  - Why: evaluation needs games to end; the training episode limit is still the Gym wrapper's job (track C)
  - Alternatives considered: adding a limit to the engine (against the track A decision)
  - Status: provisional (needs team OK)
- **Each bot's seed is** `game_seed * 1000 + character_id`
  - Why: every bot in every game gets a different but reproducible seed
  - Status: provisional (needs team OK)

### AI-assisted parts

- Claude wrote the bots, the match and evaluation scripts and the tests, and found and fixed the corner-trap loss
- I reviewed the code, ran the tests and the evaluation, and committed

### Open questions for the team

- Rule bots never kill each other. If the agent later trains against rule bot NPCs it must kill all of them to open the gate, which may be close to impossible. Do we want a more aggressive variant, or a rule bot that takes a random action some percent of the time?
- Rule bots get few kills against random bots because random bots usually kill themselves first
- README.md still describes one player and does not mention `agents/`

### Next task for whoever picks this up

- Track C (Gym wrapper): team call first on observation, rewards and step limit. The NPC controller can use these bots directly: `bot.act(state, npc_id)`
- Track D can use `agents/evaluate.py` as the fixed evaluation against the random and rule bots

## 2026-10-30 Track A game rules (movement, gate, random crates, chains)

**Author:** Basel Swaid  
**Commits:** `9e88720` `8ca580e` `5fb70a9` `2b0abef` (stages 1 to 4) `7f4c3d6` (merge PR #2) `2bae4dd` (cleanup) `694814c` (merge PR #3)
**Tests:** 88 passing (17 original unchanged + 33 Task 1 of which 5 rewritten for the new rules + 38 new)

### Repository cleanup

The repo is now organized into folders and nothing in the game or the tests behaves differently. The engine moved from `environment.py` to `game/environment.py` and the Pygame client from `play.py` to `game/play.py`, with an empty `game/__init__.py` so `game` works as a package. This file moved from `history.md` to `docs/history.md` and the checklist from `WORKFLOW.md` to `docs/WORKFLOW.md`, while `README.md` and `requirements.txt` stay in the root and all tests stay in `tests/`. Every move kept its git history, and `environment.py` and `history.md` are byte for byte the same as before. The only line changes are imports (`from environment import` became `from game.environment import`) and file paths in the tests, `play.py`, the README and the checklist, so Jan's 17 original tests check exactly what they checked before. I also added a `.gitignore` and stopped tracking the auto generated `__pycache__` files, so running the game or the tests no longer shows fake changes in git and the `PYTHONDONTWRITEBYTECODE` trick is not needed anymore. 
**What changes for everyone:** start the game with `python -m game.play` from the repo folder (`python play.py` no longer works), import the engine in new code with `from game.environment import ...`, and keep `game/__init__.py` empty. New folders like `agents/` for bots and `rl/` for the Gym wrapper will be created by the tasks that need them.

### What I did

* Settled the track A rules
* Had Claude plan all 4 stages first and implement them one commit per stage
* Claude and I verified every stage plus 20,000 single player games against the original engine and 1,500 full bot games against the new rules
* Applied the patch and merged PR #2

### How it works

* Characters pass through each other and can share a cell
* A new bomb blocks movement from the next tick so anyone stepping in on the same tick still gets in
* You can step off a bomb but never back on and each cell holds one bomb
* Gate at `(5,5)` under the center crate: hidden then closed then open once its crate is gone and all NPCs are dead
* Outcome is checked at the end of every step in `get_state()["outcome"]`
  * **win** agent alive on the open gate
  * **draw** agent dies together with the last NPC
  * **loss** any other agent death
* Any outcome freezes the game until `reset()`
* `BombermanEnv(random_crates=True)` places 18 crates with one always on the gate and keeps the 4 corner zones clear
* `reset(seed=42)` gives the same layout every time
* Chain reactions: a blast that reaches a bomb sets it off in the same tick
* New events: `bomb_triggered` `gate_revealed` `gate_opened`

### Decisions I made

- **Characters pass through each other**: they can share a cell and touching does nothing
  - Why: move order stops mattering, so frozen self-play copies behave the same from any slot
  - Alternatives considered: blocking each other (kept the order advantage and needed swap rules)
  - Status: provisional (needs team OK)
- **A new bomb blocks from the next tick**: anyone stepping into its cell on the same tick still gets in
  - Why: nobody gets trapped by a bomb dropped on their target cell in the same tick
  - Alternatives considered: blocking immediately (unfair depending on who acts first); bombs never blocking (kills bomb trapping)
  - Status: provisional (needs team OK)
- **Gate at (5,5) under the center crate**: hidden, then closed, then open once its crate is gone and all NPCs are dead
  - Why: the win needs both clearing the map and reaching a goal, like the original game
  - Alternatives considered: winning just by killing every NPC (too simple a goal)
  - Status: provisional (needs team OK)
- **The closed gate is normal floor**: you can walk on it and bomb it, and it can't be destroyed
  - Why: simplest option and it doesn't block paths through the center
  - Alternatives considered: blocking like a wall until it opens
  - Status: provisional (needs team OK)
- **Win, loss, draw**: win = alive on the open gate, draw = dying together with the last NPC, loss = any other death
  - Why: every agent death gets a clear result and any outcome freezes the game
  - Alternatives considered: counting a shared death as a loss (punishes the agent for finishing the job)
  - Status: provisional (needs team OK)
- **Random crates keep 18 crates and clear corner zones**: one crate always sits on the gate
  - Why: same difficulty as the fixed map and every spawn always has an escape
  - Alternatives considered: a random crate count (makes results harder to compare)
  - Status: provisional (needs team OK)
- **Chain reactions**: a blast that reaches a bomb sets it off in the same tick, credited to that bomb's owner
  - Why: matches the original game and keeps the event data factual for rewards later
  - Alternatives considered: blasts stopping at bombs (our 28.10 rule, now replaced)
  - Status: provisional (needs team OK)
- **The step limit lives in the Gym wrapper**, not the engine
  - Why: training stages can use different limits without touching the game rules
  - Alternatives considered: a fixed limit in the engine
  - Status: provisional (needs team OK)

**Replaces from 28.10:** characters block each other / no chain reactions / agent death ends the game (now any outcome freezes the game)

### AI-assisted parts

* Claude Code wrote the engine changes and all new tests
* The Claude supervisor reviewed the plan and every stage and ran the large game checks
* I made the design calls with the team and applied and merged the code

### Open questions

* `play.py` still shows only the single player game
* `README.md` still describes one player
* GitHub App access for the builder and `.gitignore` cleanup need the repo owner's OK

### Next task

**Track B: baseline bots.** We need simple scripted opponents so the agent has someone to play against before any trained agents exist. They train the first generation, and they stay as fixed opponents for evaluation forever, so every later generation is measured against the same thing. At minimum we want a random bot as the weakest baseline and a rule-based bot that plays sensibly: it should survive its own bombs, avoid blasts (including chain reactions), break crates and go after opponents. The bots must live outside the engine without changing `environment.py`, plug into the game through the NPC actions `env.step` already accepts, and be reproducible when seeded. How the rule bot decides what to do is up to whoever builds it. It's done when there are tests for its behavior and the rule bot clearly beats the random bot over many seeded games, since that is also our first sanity check for evaluation.

**Track C: Gym wrapper.** This turns our engine into a standard Gymnasium environment, so Stable-Baselines3 and our own tabular code can train on it. It must follow the Gymnasium API (`reset` with a seed, `step` returning observation, reward, terminated, truncated, info) and wrap `BombermanEnv` without changing it. It should also own two things the engine deliberately leaves out: the episode step limit, and the choice of who controls the NPCs. That choice should be swappable, because the NPCs start as the track B bots and later become frozen copies of our agent. For the same reason, the observation has to work from any character's point of view, so a frozen agent playing as an NPC sees the board as itself. **Before anyone codes this we need a team call** to decide what the agent observes, every reward term and its value, and the step limit, because together these are the problem formulation the course grades most heavily. It's done when it passes Gymnasium's own environment checker and has tests for the decisions we make in that call.

## 2026-10-28 Multi-character engine (agent + 3 NPCs)

**Author:** Basel Swaid  
**Commits:** `71ca046` `6aaf256` (workflow) `d19e3cb` (code) `4b95d49` (merge PR #1)  
**Tests:** 50 passing (17 original unchanged + 33 new)

### What I did

* Added `WORKFLOW.md` for team handoffs
* Added the multi-character rules
* Extended the engine to one agent plus three NPCs without changing single-player behavior
* Had the plan reviewed first and the code verified after
* Ran the tests locally and merged PR #1

### How it works

* `BombermanEnv()` is the old single-player game
* `BombermanEnv(with_npcs=True)` adds NPCs 1 2 3 at `(9,1)` `(1,9)` `(9,9)` and the agent stays at `(1,1)`
* NPC actions are passed in: `env.step(Action.RIGHT, {1: Action.UP})` and missing NPCs wait
* Each step: characters act 0 then 1 2 3, bombs count down, due bombs explode together
* `get_state()` adds `characters` `bombs` `events` `all_npcs_dead`
* Events list deaths and destroyed blocks with every bomb owner involved
* New tests live in `tests/test_multi_character.py` and the 17 old tests must stay unchanged
* Set `PYTHONDONTWRITEBYTECODE=1` before running tests or git shows fake `.pyc` changes

### Decisions I made (provisional until the whole team agrees)

* **One bomb per character** to keep it simple (more bombs later)
* **Characters block each other and touching does no damage** because our NPCs are bombers not monsters
* **Agent acts first then NPCs in order** because it is simple and deterministic (simultaneous moves need extra collision rules)
* **No chain reactions yet** so a blast stops at another bomb without setting it off
* **Blasts hurt everyone including the owner** so bombing stays risky
* **A dead character's bomb still explodes** so timing stays predictable
* **Four fixed corner spawns** each with a tested escape route (random maps later)
* **All NPCs dead is reported but is not a win yet** and agent death still ends the game
* **Events keep every bomb owner** so we decide reward credit later instead of now

### AI-assisted parts

* Claude Code wrote the engine changes and the 33 new tests
* I reviewed the plan and the code and compared with Claude 20,000 random games against the old engine
* I made the design calls and applied and merged the code

### Open questions

* Teammates needs to confirm the rules above
* Still open: episode length, draws, random crates, exit door, buffs
* `README.md` still says one player and `play.py` does not draw NPCs
* Housekeeping: committed `__pycache__` and no `.gitignore`

### Next task

* If we agree on M1 below: claim one track in the chat
* If not: build the scripted NPC bots in a separate module

### Proposed milestone M1: full game + first learning agent (target 15.11)

* **A Rules:** win loss draw, episode limit, seeded random crates, chain reactions (buffs and exit door move to M2)
* **B NPC bots:** random bot and a rule bot that bombs crates and escapes with BFS
* **C RL setup:** Gym wrapper, shared evaluation script with fixed seeds, logging
* **D First results:** tabular Q-learning on a small stage and one PPO or DQN run against random bots
* **Team call first** to decide observation, reward and episode length together since that is the graded part
* **Done when** rules are frozen and tested and a trained agent beats random bots over 3 seeds
* A B C can run in parallel now with one person each and D comes after

## 2026-10-25 — First playable environment

Basic version of Bomberman, currently starts with a pre-determined 11x11 grid.

The grid has 3 types of cells:
Empty
Wall = unwalkable terrain.
Block = breakable terrain (with a bomb)

The game takes place in a class called BombermanEnv.
The class keeps data on the following:

1. Grid State.
2. Player Location
3. If the player is dead.
4. Bomb Location
5. Explosion (active cells marked as explosion that kill the player if he is in them)
6. Number of steps

At every turn the player can take an action:

1. Move (U,D,L,R)
2. Plant Bomb
3. Wait

The bomb is a class that keeps track of the bombs location and its timer. Currently a bomb is placed with a timer value of 4 (steps).

After every action/step, the env class returns the current state including all the data stated above^

Cursor also generated a file "play.py" that allows you to run the environment as a game and try it for yourself.
Controls: WASD/ARROWKEYS - Move | Space - Bomb | N or . - Wait | R - Reset | Esc - Quit 
(this is also detailed in the game window.)
I suggest running the game and experimenting after reading this.

### Next Tasks:

Right now when the player tries to walk on unwalkable terrain (block or wall) the game doesn't move the player (good) but consumes a move and doesn't provide feedback (probably bad, but might be ok, we need to decide together)

This is still a very early version, serves mainly as a skeleton we can start from.

I do think we can start running a simple RL Model and see if it can learn to move, explode a block and survive its own bomb as a first step. (that's what I'd want to do next if I'm the one progressing again)
