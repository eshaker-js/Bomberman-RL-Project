# Final PPO and DQN models

`runs/` is not in Git (the PPO run folders are about 17 GB with checkpoints), so the final PPO models are published as two zip files on the repository's GitHub release **`ppo-final-v1`**:

| File | What it holds |
|---|---|
| [`ppo_final_filter_10seeds.zip`](https://github.com/eshaker-js/Bomberman-RL-Project/releases/download/ppo-final-v1/ppo_final_filter_10seeds.zip) | **Main arm**, the project's final agent: PPO with the danger map and the safety filter, seeds 0 to 9, about 29M training steps each. 91.7% wins against 3 rule bots (95% CI 89.4 to 93.9) |
| [`ppo_final_nofilter_10seeds.zip`](https://github.com/eshaker-js/Bomberman-RL-Project/releases/download/ppo-final-v1/ppo_final_nofilter_10seeds.zip) | **No-filter arm**: the same recipe and budget with the safety filter (and the trap) off in training, seeds 0 to 9. The "with vs without the filter" comparison |

Both zips are listed with their SHA-256 on the [release page](https://github.com/eshaker-js/Bomberman-RL-Project/releases/tag/ppo-final-v1). How the models were trained: [REPRODUCE.md](REPRODUCE.md). The figures of these runs: [figures/](figures/).

## What is inside

Each zip unpacks into `runs/ppo_final/<arm>/seed<N>/`, one folder per seed, each a normal PPO run folder that every tool of the repository accepts:

```text
runs/ppo_final/filter/seed0/
    model.zip        the trained policy (MaskablePPO, about 25 MB)
    config.json      the config it trained with (danger map, filter, trap, rewards, ...)
    meta.json        commit, library versions, machine, timings
    eval_curve.csv   its evaluation during the last phase (50 games every 500k steps)
runs/ppo_final/filter/SHA256SUMS.txt
runs/ppo_final/filter/SOURCES.txt
```

`SHA256SUMS.txt` holds the SHA-256 of every file in the zip. `SOURCES.txt` names the run folder each seed was copied from (the folders in the tables below). Only the final phase's model is included: the first three phases and the checkpoints are not needed to use or evaluate the agent.

## Download and use

From the repository root, after the install in the README (the models need torch, stable-baselines3 and sb3-contrib). Windows PowerShell:

```text
$rel = "https://github.com/eshaker-js/Bomberman-RL-Project/releases/download/ppo-final-v1"
Invoke-WebRequest "$rel/ppo_final_filter_10seeds.zip" -OutFile ppo_final_filter_10seeds.zip
Get-FileHash ppo_final_filter_10seeds.zip -Algorithm SHA256
Expand-Archive ppo_final_filter_10seeds.zip -DestinationPath runs
```

Linux or macOS:

```text
curl -LO https://github.com/eshaker-js/Bomberman-RL-Project/releases/download/ppo-final-v1/ppo_final_filter_10seeds.zip
sha256sum ppo_final_filter_10seeds.zip
unzip ppo_final_filter_10seeds.zip -d runs
```

Compare the hash with the release page. The no-filter zip works the same way and unpacks into `runs/ppo_final/nofilter/`.

Then:

```text
# watch seed 0 play (choose Agent Spectator, then the opponents)
python -m ui --agent runs/ppo_final/filter/seed0

# the evaluation protocol: 200 games per ladder level, seeds 1,000,000 to 1,000,199
python -m rl.eval_protocol --run runs/ppo_final/filter/seed0

# the same model with the safety filter switched off (the 2 x 2)
python -m rl.eval_protocol --run runs/ppo_final/filter/seed0 --action-mask off

# a no-filter model with the filter added at test time
python -m rl.eval_protocol --run runs/ppo_final/nofilter/seed0 --action-mask cautious
```

The evaluation is deterministic for a given model: it gives exactly the counts below on any machine (the laptop and AWS evaluations of the same no-filter models matched in every count). A filter-on evaluation takes about 4 to 14 minutes per model on a laptop CPU.

## The models

Win % against 3 rule bots, 200 games, from the protocol evaluation of each run (`docs/figures/data/evals.csv`). Every model trained on commit `725fa74` with a clean tree, except seeds 0 and 1 of the main arm (`df6607f`, same code path, see REPRODUCE.md section 1).

### Main arm (`ppo_final/filter/`), played with the filter

| Seed | Win % vs rule | Filter off at test time | Source run folder | SHA-256 of `model.zip` |
|---|---|---|---|---|
| 0 | 96.0 | 0.0 | `20261205-091243-643633_ppo-plan_seed0/rule_heavy_notrap/seed0/20261205-091245-851245_ppo_seed0` | `e5243f8fbcfe633e6d57638fa3f18124aaf2c0d3f9794cefb346ac4824ef9cc8` |
| 1 | 94.5 | 0.0 | `20261205-091243-643633_ppo-plan_seed0/rule_heavy_notrap/seed1/20261205-113455-100998_ppo_seed1` | `d0db0aa9fe49fb377aee1b8fd527ce6bd6c8cc1e257c687bee3e3458b9dc1435` |
| 2 | 91.0 | 0.0 | `20261212-011217-256304_ppo-plan_seed2/rule_heavy_notrap/seed2/20261212-011219-584333_ppo_seed2` | `ce911485be6134b9e681e153f29984cf72b7f4beb80d897238da3ac3e709ea00` |
| 3 | 91.5 | 0.0 | `20261212-011217-256304_ppo-plan_seed2/rule_heavy_notrap/seed3/20261212-033627-072427_ppo_seed3` | `02d35d7a29aac309ccef6f19d7b5fbeb15960cf21d6a066fda260f915d58190b` |
| 4 | 87.0 | 0.0 | `20261212-011217-256304_ppo-plan_seed2/rule_heavy_notrap/seed4/20261212-060039-030804_ppo_seed4` | `758d0ba254c38a543304843afd85feb33ce8da8510aa38a018484ee95827b82a` |
| 5 | 95.0 | 0.0 | `20261213-195159-203978_ppo-plan_seed5/rule_heavy_notrap/seed5/20261213-195201-512377_ppo_seed5` | `e582f9799d1de7cab646594ff603f9408429505ea5e0a87447504c4b0b6931e1` |
| 6 | 94.0 | 0.0 | `20261213-195159-203978_ppo-plan_seed5/rule_heavy_notrap/seed6/20261213-221509-910484_ppo_seed6` | `20f76cdbed57ad0a16b7ab2992beabc4443a8c38c3168b88efefdc6d5ee64f53` |
| 7 | 87.5 | 0.0 | `20261213-195159-203978_ppo-plan_seed5/rule_heavy_notrap/seed7/20261214-003835-414624_ppo_seed7` | `c02e59ee804c2130d94906d9603181d85442f4f1903f470ef17927834f1d346e` |
| 8 | 88.5 | 0.0 | `20261213-195159-203978_ppo-plan_seed5/rule_heavy_notrap/seed8/20261214-031103-591075_ppo_seed8` | `9b4a73c924deb690ffdca8ec03a814f24277cc85e4d67fdc577118dcaf3182d3` |
| 9 | 91.5 | 0.0 | `20261213-195159-203978_ppo-plan_seed5/rule_heavy_notrap/seed9/20261215-175121-539237_ppo_seed9` | `aa8930a0d481b3874eb257c3d4103adf77dc290e3f85beccf3ca42f059706ccf` |

Seed 9 is the third attempt of that run (the first two stopped when the laptop lost power and were redone with `--continue`); the folder above is the one `status.csv` lists as done. Seed 7 wins against rule bots like the others but often runs out the clock against weak bots (24.5% against random).

### No-filter arm (`ppo_final/nofilter/`), played as trained (no filter)

| Seed | Win % vs rule | With the filter added | Source run folder | SHA-256 of `model.zip` |
|---|---|---|---|---|
| 0 | 0.5 | 0.0 | `20261210-130036-436164_ppo-plan_seed0/rule_heavy_nofilter/seed0/20261210-130038-070639_ppo_seed0` | `65c7cd96872cc693e92e4253369af391165ef5e154d972678e766c967914ad54` |
| 1 | 0.0 | 0.0 | `20261210-130036-436164_ppo-plan_seed0/rule_heavy_nofilter/seed1/20261210-145137-555840_ppo_seed1` | `9c50139b9af574b3c323b3855c4877a1f31b687d8298913d3d5a091374bc0370` |
| 2 | 0.0 | 0.0 | `20261210-130036-436164_ppo-plan_seed0/rule_heavy_nofilter/seed2/20261210-164607-672612_ppo_seed2` | `1241559a6e29f2e7282e499f3660a8e10ba0ae8480be4fb47197e2221063eef7` |
| 3 | 0.0 | 0.0 | `20261210-130036-436164_ppo-plan_seed0/rule_heavy_nofilter/seed3/20261210-183852-984352_ppo_seed3` | `fd00f56f4eed0c0f17c28c3b0a7bcbe90a8b1ebf2eb2af15de227e4528323057` |
| 4 | 0.0 | 0.0 | `20261210-130036-436164_ppo-plan_seed0/rule_heavy_nofilter/seed4/20261210-203156-646777_ppo_seed4` | `469909753244d17ad1c9a075d45ec382a531b6664faf77f9bbd3110639c6e3d6` |
| 5 | 0.0 | 0.0 | `20261211-200002-745261_ppo-plan_seed5/rule_heavy_nofilter/seed5/20261211-200004-381338_ppo_seed5` | `c505c2eb9318487b84d2bdea2cb707f048c1f212031b841bf18fb91cb7d6026a` |
| 6 | 0.0 | 0.0 | `20261211-200002-745261_ppo-plan_seed5/rule_heavy_nofilter/seed6/20261211-215046-475565_ppo_seed6` | `5b81d1f8b1dfed520729be9641c68e05f2eac4aa6990a8f96fae43fab8150e54` |
| 7 | 0.0 | 0.0 | `20261211-200002-745261_ppo-plan_seed5/rule_heavy_nofilter/seed7/20261211-234012-348708_ppo_seed7` | `09473b89b082ae46d27e131a8c1f919d4fa5bceb55fa84279967fe4f72db9087` |
| 8 | 0.0 | 0.0 | `20261211-200002-745261_ppo-plan_seed5/rule_heavy_nofilter/seed8/20261212-013253-714389_ppo_seed8` | `91394c0aa1892742659cd93b16088f8cab963663204b2b798179385e8648c207` |
| 9 | 0.0 | 0.0 | `20261211-200002-745261_ppo-plan_seed5/rule_heavy_nofilter/seed9/20261212-032505-219351_ppo_seed9` | `fbc69220731acdf0d828c0aad8256f4b14ca7a037e9e3830e41006b5ce2d95da` |

These trained on AWS (g4dn.2xlarge) and were evaluated again on the laptop with identical counts.

## DQN (`dqn_final/`), played with the filter

The [dqn-final-v1 release](https://github.com/eshaker-js/Bomberman-RL-Project/releases/tag/dqn-final-v1) provides [dqn_final_10seeds.zip](https://github.com/eshaker-js/Bomberman-RL-Project/releases/download/dqn-final-v1/dqn_final_10seeds.zip) with final D22 models for seeds 0–9. The zip's SHA-256 is `bc3019f3d427a136e1bea318cc57c14ef3c9df79397e8242e0fb5e610704eaba`. Extract under `runs/` to get `runs/dqn_final/seed<N>/` with `model.pt`, `config.json`, `meta.json` and `eval_curve.csv`. The `dqn_final/` folder contains `SHA256SUMS.txt` and `SOURCES.txt`. See [DQN.md](DQN.md) for the official comparison.

From the repository root in PowerShell, after downloading the archive and installing the project requirements:

```powershell
Get-FileHash dqn_final_10seeds.zip -Algorithm SHA256
Expand-Archive dqn_final_10seeds.zip -DestinationPath runs
python -m rl.eval_protocol --run runs/dqn_final/seed0
python -m ui --agent runs/dqn_final/seed0
```

Each win rate is based on 200 games against three bots of the named type.

| Seed | Win % vs rule | Win % vs random | Source run folder | SHA-256 of `model.pt` |
|---|---:|---:|---|---|
| 0 | 81.5 | 51.0 | `20261213-185947-222246_dqn_seed0` | `2ffcc6a8e2bcc376c31b59a0e54ae3bfdf09d34c00154a84a801e8db5d460557` |
| 1 | 84.0 | 32.5 | `20261214-051611-420209_dqn_seed1` | `0f5c32111ef7942f6c414b5486d7ddd3fde0e0e3c2e5499aa9cdcaa57819cef9` |
| 2 | 73.5 | 16.5 | `20261215-050327-379009_dqn_seed2` | `78893482483aa5aaaf877c1ac88ff0636ffa070dc1d5a019ce8da28f712e5a7c` |
| 3 | 83.0 | 33.0 | `20261215-122839-061238_dqn_seed3` | `aee059be8da555b5ad9101f84110775441420bb1081946ae97674b6d7578c5f6` |
| 4 | 83.0 | 49.0 | `20261215-205221-719432_dqn_seed4` | `d556b0daf1f1b24b7e99b8e79228de76ce4a4deafd072194d7d59e81b6d030fd` |
| 5 | 88.5 | 80.0 | `20261216-132427-811578_dqn_seed5` | `025089af17efecc8ec56d6bbc92ec48f7433599324b8a31526d43c13abcc4955` |
| 6 | 63.0 | 9.5 | `20261217-144804-252491_dqn_seed6` | `a8babf564ad9fe051f833831f2fadff03522578c235353825d694f65ce63b155` |
| 7 | 73.5 | 24.5 | `20261219-075513-960951_dqn_seed7` | `6f10a77584fcd22fdf1e5c3d83450fdce815a42f16fa43b4ab4cfa403b7d845d` |
| 8 | 68.5 | 36.0 | `20261219-200851-916653_dqn_seed8` | `137134a47737ba9342cda717112717496915db78fd2154bacba4f78f6856fda6` |
| 9 | 76.5 | 31.5 | `20261220-021513-706967_dqn_seed9` | `6c2083aee07fd12d379de10914cd7a9c8346ec01298b32237ed7ccfd98bb249f` |

## Figures

`python -m rl.plot_ppo_final plot` redraws the five figures in [figures/](figures/) from the CSV files in `figures/data/` (no models needed). `python -m rl.plot_ppo_final collect runs` rebuilds those CSV files from the full run folders (all 4 phases of both arms, not only the final models in these zips).

| Figure | Shows |
|---|---|
| `ppo_training_curves.png` | win rate during training over the 4 phases, 10 seeds, filter vs no filter |
| `ppo_phase_progress.png` | win rate against 3 rule bots after each phase, both arms. The main arm played phases 2 and 3 with the trap on, phases 1 and 4 without it |
| `ppo_final_per_seed.png` | every final model against 3 rule bots, with the rule bot's own 0.5% |
| `ppo_2x2.png` | how the games against rule bots ended, trained with or without the filter x played with or without it |
| `ppo_ladder.png` | the final models on every ladder level, next to the rule bot playing the same games |
