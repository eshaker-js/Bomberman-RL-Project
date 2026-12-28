# How to reproduce the final PPO results

This guide rebuilds the project's final PPO results from scratch:

- **Main arm:** PPO with the danger map and the safety filter, 10 seeds (0 to 9), about 29M training steps per seed. Final result: 91.7% wins against 3 rule bots (95% CI 89.4 to 93.9 over seeds).
- **No-filter arm:** the same recipe with the safety filter and the trap off, 10 seeds. It is the "with vs without the filter" comparison at the same budget.
- **Evaluation:** every final model on the 5 ladder levels, with and without the filter at test time (the 2 x 2 table), plus the rule bot itself as a scripted baseline.

All plan files are in `experiments/ppo/final/`. Nothing here needs a code change.

To use the trained models without retraining, download them instead: [MODELS.md](MODELS.md). Figures of these results: [figures/](figures/).

## 1. Setup: install, copy the plans, check out the commit

Do these three steps in this order. The plan files and this guide were added to the repository after the final run, so they are not on the commit that trained it. Checking that commit out first makes `experiments/ppo/final/` disappear from the working folder. Keep this page open on GitHub, or read it from your copy of step 2.

**Step 1.** Clone the repository and install the versions of the final run:

```text
git clone https://github.com/eshaker-js/Bomberman-RL-Project
cd Bomberman-RL-Project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
```

On Linux or macOS the fourth line is `source .venv/bin/activate`. For training on the GPU, install the CUDA build of torch 2.15.0 before the last line (see "Training on the GPU" in the README).

**Step 2.** Copy the plan files, and this guide, to a folder **outside** the repository. The run commands below use this copy. Windows PowerShell:

```text
$F = "$HOME\plans\final"
New-Item -ItemType Directory -Force "$HOME\plans" | Out-Null
Copy-Item -Recurse experiments\ppo\final $F
Copy-Item docs\REPRODUCE.md "$HOME\plans"
```

Linux or macOS:

```text
cp -r experiments/ppo/final ~/final
cp docs/REPRODUCE.md ~/
```

The copy has to be outside the repository for a second reason too: `final_chain.py fill` writes into `filled/` next to the plans, and any new file inside the repository marks every run's commit as dirty.

**Step 3.** Check out the commit that ran:

```text
git checkout 725fa74
```

`git checkout main` brings you back to the current code. Always run the commands below from the repository root.

**Why this commit.** Use **`725fa74`** for an exact rerun: every final-run training and every evaluation in this guide ran on it, with a clean tree (`meta.json` of each run records the commit and a dirty flag). Seeds 0 to 4 got their first phase on `524a0aa` and seeds 0 and 1 their later phases on `df6607f`; the code paths those configs use are the same as on `725fa74` (a tiny phase-1 training on `524a0aa` and on the main of 9.12 gave identical weights and identical eval games). Later commits added DQN and touched `rl/config.py`, `rl/curriculum.py` and `rl/eval_protocol.py`; `tests/test_final_plans.py` checks that the plans still load and keep the same configs on the current code, but only `725fa74` is the code that actually ran.

Versions used on every run (recorded in each `plan.json` and `meta.json`):

| package | version |
|---|---|
| Python | 3.13.12 |
| torch | 2.15.0+cu132 |
| stable-baselines3 | 2.9.2 |
| sb3-contrib | 2.9.2 (must match stable-baselines3; the filter uses `MaskablePPO`) |
| gymnasium | 1.4.0 |
| numpy | 2.5.5 |
| pygame | 2.6.1 |

Machines: the main arm trained on a laptop (Windows 11, Intel i5-13500H, RTX 3050 6 GB); the no-filter arm on an AWS g4dn.2xlarge (Ubuntu, 8 vCPU, T4). Training uses the GPU (`"device": "cuda"` in every plan); every evaluation runs on the CPU. `requirements-lock.txt` holds the package versions of the table.

On AWS's Deep Learning AMI, run `unset LD_LIBRARY_PATH` before training: the AMI points it at its own CUDA libraries, and torch then fails to load cuDNN.

**Expect different numbers for single seeds.** GPU training is not bit-identical between runs, even with the same seed, and one phase can end far from the first run (section 7). What is exact: the evaluation games (seeds 1,000,000 to 1,000,199) and, for a given model, its evaluation result on any machine (the laptop and AWS evaluations of the same 10 no-filter models matched in every count).

## 2. The recipe

Every seed goes through 4 phases. Each phase continues the previous phase's final model of the same seed (`start_from`, weights and optimizer state), with new rewards and opponents. All PPO settings are the same in every phase: learning_rate 1e-4, n_epochs 4, batch_size 512, ent_coef 0.05, n_envs 8, n_steps 256, the defaults of `rl/config.py` for the rest.

| # | Phase (variant) | Steps | Starts from | `env_seed_offset` | Opponents | Filter | Trap |
|---|---|---|---|---|---|---|---|
| 1 | t13 (`danger_filter`) | 6,995,968 | fresh network | 0 | idle 2M, noisy25 2M, noisy10 3M | on (`cautious`) | off |
| 2 | t19 (`trap_mixed`) | 5,996,544 | phase 1 | 100,000 | noisy10 alternating with a mixed table [rule, noisy10, noisy10] | on | on |
| 3 | t20 (`harder`) | 7,995,392 | phase 2 | 200,000 | noisy10 alternating with [rule, rule, noisy10], then with 3 rule bots | on | on |
| 4 | rule_heavy (`rule_heavy_notrap`) | 7,995,392 | phase 3 | 300,000 | noisy10 then 3 x rule, 4 times | on | off |

Phase 4's model is the final model. The rewards are in each plan file (phase 1: the death3 rewards; phases 2 to 4 add kill 3, win 3, timeout -1, per_step -0.003).

The no-filter arm is the same table with `action_mask` off in every phase and the trap off (the trap needs the filter). Its variants are named `danger_only`, `mixed_nofilter`, `harder_nofilter` and `rule_heavy_nofilter`.

## 3. The files

`experiments/ppo/final/`:

| file | what it is |
|---|---|
| `final_A1..A3_*_seeds234.json` | main arm, seeds 2 to 4, phases 2 to 4 (phase 1 of these seeds is `lineage/t13_filter_seeds234.json`) |
| `final_B0..B3_*_seeds56789.json` | main arm, seeds 5 to 9, all 4 phases |
| `nofilter_A0..A3_*_seeds01234.json`, `nofilter_B0..B3_*_seeds56789.json` | no-filter arm, seeds 0 to 4 and 5 to 9, all 4 phases |
| `timing_test_nofilter.json` | an 8-minute speed test (steps/s only, the model is not used) |
| `final_chain.py` | helper: `fill` writes the previous phase's plan folder into the next plan, `eval` runs `rl.eval_protocol` on every finished run of a plan, `speed` prints steps/s |
| `run_nofilter.sh` | the whole no-filter arm as one bash script (Linux) |
| `as_run/` | the filled plan files exactly as they ran, with our plan folder names written in |
| `lineage/` | the earlier plans that made seeds 0 and 1 (all 4 phases) and phase 1 of seeds 2 to 4 |

Every file in `experiments/ppo/final/`, `as_run/` and `lineage/` that trained something is byte-identical to the file that ran: its SHA-256 equals the `sha256` recorded in that plan folder's `plan.json`. (`experiments/ppo_reference/final_B0..B3_*.json` are identical copies of the B templates, added with the DQN work.)

**Templates and `__PREV__`.** A phase that continues another one needs that phase's plan folder (`runs/<time>_ppo-plan_seed<first seed>`), which only exists once it has run. The templates hold `"__PREV__"` in its place, and `final_chain.py fill <template> <previous plan name>` writes a copy with the newest folder of that plan name into `filled/` next to the template. If there is no such folder, it writes nothing, so the next phase fails at once instead of starting from the wrong models.

**The copy.** The commands below call the copy from section 1, step 2 `$F` (PowerShell) or `~/final` (bash). The final run used the same layout.

## 4. Main arm (filter on), seeds 0 to 9

### Seeds 2 to 9 (the final run, 11 to 15.12)

Windows PowerShell, from the repository root, one line so nothing waits at the prompt. Batch A (seeds 2 to 4) first needs phase 1 of those seeds: run `lineage\t13_filter_seeds234.json`, then write its plan folder into the copy of `final_A1_t19_seeds234.json`, in `start_from.plan_dir` (it holds ours, `runs/20261128-024002-405184_ppo-plan_seed2`). Do that before you paste the long line.

```text
$py = ".venv\Scripts\python.exe"; $F = "$HOME\plans\final"
& $py -m rl.run_ppo_seeds "$F\lineage\t13_filter_seeds234.json"
& $py -m rl.run_ppo_seeds "$F\final_A1_t19_seeds234.json"; & $py "$F\final_chain.py" fill "$F\final_A2_t20_seeds234.json" final_t19_seeds234; & $py -m rl.run_ppo_seeds "$F\filled\final_A2_t20_seeds234.json"; & $py "$F\final_chain.py" fill "$F\final_A3_rh_seeds234.json" final_t20_seeds234; & $py -m rl.run_ppo_seeds "$F\filled\final_A3_rh_seeds234.json"; & $py -m rl.run_ppo_seeds "$F\final_B0_t13_seeds56789.json"; & $py "$F\final_chain.py" fill "$F\final_B1_t19_seeds56789.json" final_t13_seeds56789; & $py -m rl.run_ppo_seeds "$F\filled\final_B1_t19_seeds56789.json"; & $py "$F\final_chain.py" fill "$F\final_B2_t20_seeds56789.json" final_t19_seeds56789; & $py -m rl.run_ppo_seeds "$F\filled\final_B2_t20_seeds56789.json"; & $py "$F\final_chain.py" fill "$F\final_B3_rh_seeds56789.json" final_t20_seeds56789; & $py -m rl.run_ppo_seeds "$F\filled\final_B3_rh_seeds56789.json"
```

On Linux, the same chain in bash. Seeds 5 to 9, for example (seeds 2 to 4 work the same way with the `A` plans):

```text
python -m rl.run_ppo_seeds ~/final/final_B0_t13_seeds56789.json
python ~/final/final_chain.py fill ~/final/final_B1_t19_seeds56789.json final_t13_seeds56789
python -m rl.run_ppo_seeds ~/final/filled/final_B1_t19_seeds56789.json
python ~/final/final_chain.py fill ~/final/final_B2_t20_seeds56789.json final_t19_seeds56789
python -m rl.run_ppo_seeds ~/final/filled/final_B2_t20_seeds56789.json
python ~/final/final_chain.py fill ~/final/final_B3_rh_seeds56789.json final_t20_seeds56789
python -m rl.run_ppo_seeds ~/final/filled/final_B3_rh_seeds56789.json
```

If a plan stops in the middle (crash, power), don't start it again: `python -m rl.run_ppo_seeds --continue runs/<that plan folder>` trains only the runs that did not finish, from the same start files, then run the remaining phases. Our seed 9 of phase 4 was redone this way after two power failures.

### Seeds 0 and 1

These were trained earlier, as experiments, by the plans in `lineage/`:

1. `t13_ablation_7M.json` (variant `danger_filter`; its second variant `danger_only` is the filter ablation)
2. `t19_trap_mixed_seeds01.json`
3. `t20_harder_table_seeds01.json` (variant `harder`; `same_table` was a control)
4. `t22_notrap_seeds01.json` (variant `rule_heavy_notrap`; `harder_more_notrap` was a control)

Plans 2 to 4 hold our plan folder names in `start_from.plan_dir`; replace each with your folder of the plan before it. The other variants are extra runs that the final models don't need.

The quicker way to the same thing: the `final_B*` plans with `"seeds": [0, 1]`. `tests/test_final_plans.py` checks that every final phase has exactly the config of the plan that made seeds 0 and 1, and each run's game seeds come from its own seed and `env_seed_offset`, so the result is the same recipe and the same training games.

### Time

On the laptop, per seed (training plus its eval): phase 1 1 h 45 to 1 h 49, phase 2 1 h 50 to 1 h 57, phase 3 2 h 23 to 2 h 34, phase 4 2 h 23 to 2 h 32, so about 8 h 30 per seed from scratch. Seeds 2 to 9 took about 63 h of compute. Most of the disk space goes to checkpoints (every 250k steps, one kept per 1M).

## 5. No-filter arm, seeds 0 to 9

On a Linux GPU machine, from the repository root, with the copy in `~/final`:

```text
unset LD_LIBRARY_PATH
PY=.venv/bin/python bash ~/final/run_nofilter.sh A B 2>&1 | tee ~/nofilter.log
```

`A` is seeds 0 to 4 and `B` seeds 5 to 9, each through its 4 phases, each phase filled from the one before. `A` alone gives 5 seeds. On a g4dn.2xlarge it took about 7 h per seed, about 70 h for both batches. `timing_test_nofilter.json` (about 8 minutes) measures the speed first: `python -m rl.run_ppo_seeds ~/final/timing_test_nofilter.json; python ~/final/final_chain.py speed timing_test_nofilter`.

Run folders hold only relative paths, so the whole `runs/` folder can be packed (`tar czf nofilter_runs.tgz --exclude=checkpoints runs`) and unpacked into another machine's repository to evaluate there.

## 6. Evaluation

All evaluations run on the CPU, play 200 games per ladder level (random, noisy50, noisy25, noisy10, rule) on the evaluation seeds 1,000,000 to 1,000,199, with the deterministic policy. Each writes a new `runs/<time>_eval-protocol_seed1000000` folder and never changes the trained run.

1. **Filter on, as trained.** `rl.run_ppo_seeds` already runs this after every training: see `eval.json` in each run folder and the plan folder's `summary.csv` and `aggregate.csv` (5 seeds, 95% CI).
2. **Rule-bot baseline** (the rule bot playing as the agent against 3 bots of each level, same 200 game seeds):
   ```text
   python -m agents.ladder_eval --games 200 --game-rules --first-seed 1000000
   ```
3. **Main arm, filter off at test time:**
   ```text
   python <copy>/final_chain.py eval final_rule_heavy_notrap_seeds234 --action-mask off
   python <copy>/final_chain.py eval final_rule_heavy_notrap_seeds56789 --action-mask off
   python -m rl.eval_protocol --run runs/<t22 plan folder>/rule_heavy_notrap/seed0/<run> --action-mask off
   ```
   (the last one for seeds 0 and 1, which come from `t22_notrap_seeds01`).
4. **No-filter arm, as trained and with the filter added at test time:**
   ```text
   python <copy>/final_chain.py eval nofilter_rule_heavy_seeds01234
   python <copy>/final_chain.py eval nofilter_rule_heavy_seeds56789
   python <copy>/final_chain.py eval nofilter_rule_heavy_seeds01234 --action-mask cautious
   python <copy>/final_chain.py eval nofilter_rule_heavy_seeds56789 --action-mask cautious
   ```
   The main arm trained with `cautious`, so that is the filter added here; the trap stays off.

Times on the laptop: a filter-on eval takes 4 to 14 minutes per model, a filter-off eval of the main arm about 20 seconds (it dies fast), the no-filter arm 3 to 7 minutes as trained and 11 to 16 minutes with the filter (its games run to the 800-step limit).

The 10-seed numbers below are the mean of the per-seed win rates, with a 95% t-interval across the 10 seeds (n = 10), the same method as the runner's `aggregate.csv`.

## 7. What to expect

Our results, to compare a rerun against.

Main arm, final models, filter on (mean of 10 seeds, win %):

| random | noisy50 | noisy25 | noisy10 | **rule** | whole ladder |
|---|---|---|---|---|---|
| 86.0 | 87.9 | 92.2 | 95.5 | **91.7** (CI 89.4 to 93.9, seeds 87 to 96) | 90.7 |

Seed 7 is weak against easy bots (24.5% against random, by timeouts), which pulls the easy levels down; the other 9 seeds win at least 82.5% at every level.

Win % against 3 rule bots, per phase (mean of 10 seeds, the runner's eval): phase 1 0.4, phase 2 46.0, phase 3 82.5, phase 4 91.7. Phases 2 and 3 train with the trap and were evaluated with it on. Phases 1 and 4 have no trap, so the final 91.7% is without it. Seeds 0 and 1 were also evaluated with the trap off: 2.0 and 57.5% after phase 2, 0 and 41.5% after phase 3 (`EXPERIMENTS.md`, rows of 2026-12-03 and 2026-12-05).

Rule bot as the agent against 3 rule bots: 0.5% wins (77% timeouts).

The 2 x 2 against 3 rule bots (10 seeds per cell, 2,000 games):

| | played with the filter | played without |
|---|---|---|
| **trained with the filter** | 91.7% | 0.0% (99% self-kill within about 8 steps) |
| **trained without the filter** | 0.0% (81% timeouts) | 0.05% (96% self-kill, about 1 kill per game) |

Compare the 10-seed means and intervals, not single seeds. We have not repeated the full recipe. When we repeated phase 2 for two seeds on another GPU, they got 24.5% and 36% against rule bots instead of 48.5% and 72% ([CHECKS.md](CHECKS.md), section 10).
