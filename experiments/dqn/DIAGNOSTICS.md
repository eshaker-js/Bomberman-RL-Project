# DQN development experiments

## Experiments 1–5 after D22

Directories 01–05 of the [saved data](../../docs/figures/data/dqn_diagnostics/)
contain 13,000 games.
Each setting uses maps 2,000,000–2,000,049, three bots of one type and ten
training seeds or RNG repetitions. The two-level mean is exploratory.
The project's [official comparison](../../docs/DQN.md) uses five levels on
maps 1,000,000–1,000,199.

| Experiment | Development result on random and rule maps |
|---|---|
| [1. Random-bot epsilon sweep](../../docs/figures/data/dqn_diagnostics/01_random/summary.csv) | Greedy DQN won 37.8%. Static epsilon .005, .01, .05 and .10 won 56.2%, 62.6%, 77.6% and 83.6%. |
| [2. Rule-bot epsilon sweep](../../docs/figures/data/dqn_diagnostics/02_rule/combined.csv) | The same settings, starting with greedy, won 75.2%, 76.6%, 79.8%, 71.8% and 62.2%. Higher exploration helped against random bots while hurting against rule bots. |
| [3. Post-combat epsilon](../../docs/figures/data/dqn_diagnostics/03_adaptive/combined.csv) | Adaptive B (.01 during combat, .10 afterwards) won 83.2% against random and 79.8% against rule bots, the highest equal-weight mean of the static and adaptive DQN arms (81.5%). |
| [4. Exact-loop overrides](../../docs/figures/data/dqn_diagnostics/04_loop/combined.csv) | Loop A, B and C won 73.6%, 52.6% and 81.4% against random bots and 79.8% each against rule bots. The smallest random-bot drop from Adaptive B was 1.8 percentage points for Loop C. |
| [5. Masked controls](../../docs/figures/data/dqn_diagnostics/05_masked/combined.csv) | Fully random masked play won 98.2% against random and 0% against rule bots. Using DQN in combat and uniform allowed actions afterwards won 98.6% and 74.6%. |

Uniform masked play's high win rate against random bots means that an
improvement with extra random moves alone cannot show that DQN found the gate.
The controls use 50 development maps, and their stochastic repetitions need
not generalize to additional maps.

From the repository root, install the project requirements and run the offline checks.
These read the split game files, verify the recorded inputs and outcomes, and
check the combined table without loading weights.

```text
python -m unittest discover -s tests -p test_dqn_diagnostics.py
```

Each numbered directory includes the run configuration, timing, one CSV per
game set, pooled summaries, and means and sample SDs across the ten units.
The [combined table](../../docs/figures/data/dqn_diagnostics/05_masked/combined.csv)
includes both controls. The [static sweep](../../docs/figures/data/dqn_diagnostics/02_rule/combined.csv)
also includes epsilon 0.005. Undefined conditional metrics are blank.
The recorded Git revision is the base of the original working tree. Paths and
input hashes in the archived configs refer to the portable CSVs with LF endings.

### Reproduce experiments 1–5

Place the ten D22 run directories from the [run index](../../docs/figures/data/dqn/runs.csv)
under `runs/` with their original names, `config.json` and `model.pt`.
The scripts check SHA-256 and the D22 environment before evaluating on CPU.
If using the [published D22 archive](../../docs/MODELS.md#dqn-dqn_final-played-with-the-filter),
extract it under `runs/` and copy the seed folders to their original names
from PowerShell. Existing run folders are skipped.

```powershell
Import-Csv docs/figures/data/dqn/runs.csv | Where-Object phase -eq d22 | ForEach-Object {
    $destination = Join-Path runs $_.run
    if (!(Test-Path -LiteralPath $destination)) {
        Copy-Item -LiteralPath "runs/dqn_final/seed$($_.seed)" -Destination $destination -Recurse
    }
}
```

Run each command from the repository root. Each pilot creates a new directory
under `runs/diagnostics/`. Pass the new loop directory to the offline loop report.
Earlier reference arms are read from the checked-in CSVs so individual runs
can be repeated independently.

```text
python -m experiments.dqn.epsilon_pilot --opponents random
python -m experiments.dqn.epsilon_pilot --opponents rule --random-results docs/figures/data/dqn_diagnostics/01_random
python -m experiments.dqn.adaptive_epsilon
python -m experiments.dqn.loop_pilot
python -m experiments.dqn.loop_report <fresh-loop-run>
python -m experiments.dqn.masked_baselines
```

1. The random-bot sweep uses fixed epsilon 0, .005, .01, .05 and .10.
2. The rule-bot sweep changes only the opponent. The shared script includes
   additional kill, death and paired metrics introduced in experiment 2.
3. Adaptive A, B and C switch from 0/.01/.01 to .10/.10/.05 respectively
   when the opponents channel becomes empty.
4. Loop A and B play greedily after combat. On the fifth occurrence of an
   exact observation and mask in 20 decisions, A samples a non-greedy allowed
   action and B takes the second-ranked action. C applies B's override to
   Adaptive B. The report requires the fresh run's large event and state
   traces, which stay local. The archived completion table compares shared
   wins with Adaptive B and counts periodic endings of at least 100 steps.
5. Masked A uses no network. Its ten stream IDs are stochastic repetitions.
   Masked B uses .01 during combat and uniform masked actions afterwards.

All stochastic arms draw the same per-step exploration coin and six action
keys from PCG64 seeded with [220050, stream ID, map seed]. Loop escapes use
220051 as the first seed component. A random draw counts even if it chooses
the greedy move. All-dead counts include simultaneous draws. Survival requires
the agent to be alive when the final opponent dies. Post-combat steps start
with the next action. Paired rows match model and map. Comparisons against
the fully random agent describe stochastic repetitions.

## Experiment 6: three-seed continuation

D23 refers to **arm A** in this document. Each branch starts with the same
seed's final D22 online weights, copies them to the target network, and creates
fresh Adam and replay state. All nine branches ran 3 million transitions on
seeds 0–2. Each played 30 stages of 100,000 transitions on homogeneous
opponent tables. The repeating sequence was random, rule, noisy25, random,
rule (40% random, 40% rule, 20% noisy25). The branches used the cautious filter,
danger channels and no trap.

| Arm | Training reward | Random | Noisy50 | Noisy25 | Noisy10 | Rule | Overall |
|---|---|---:|---:|---:|---:|---:|---:|
| D22 | Original model before continuation | 32.00 | 42.00 | 55.33 | 82.00 | 74.00 | 57.07 |
| A (D23) | D22 reward, win +3 | 92.00 | 92.00 | 95.33 | 92.00 | 76.67 | 89.60 |
| B | D22 reward with win +10 | 88.00 | 84.67 | 84.67 | 93.33 | 42.67 | 78.67 |
| C | D22 reward, win +3, plus MCTGWOD gate-distance shaping | 84.00 | 88.67 | 86.00 | 93.33 | 73.33 | 85.07 |

The table shows win percentages, with 50 maps per difficulty per seed and equal
weight across the five levels. Relative to A, B lost 10.93 percentage points
overall and 34.00 against rule bots, where every seed regressed. C lost 4.53
points overall and 8.00 against random bots, where every seed regressed.
On random maps, the agent survived the last opponent's death in all 150 games
per arm. Timeouts dropped from 102 for D22 to 12 for A, 18 for B and 24 for C.
Of those, 70, 11, 5 and 13, respectively, ended with all opponents dead and the
gate open.

| Seed | D22 wins vs rule | D23 wins vs rule | Gained wins | Lost wins | Δ (pp) |
|---|---:|---:|---:|---:|---:|
| 0 | 36/50 | 34/50 | 6 | 8 | −4.00 |
| 1 | 43/50 | 41/50 | 6 | 8 | −4.00 |
| 2 | 32/50 | 40/50 | 13 | 5 | +16.00 |
| **Total** | **111/150** | **115/150** | **25** | **21** | **+2.67** |

Pairs match the training seed, map and opponent level. The sample SD of the
three rule-bot deltas was 11.55 percentage points. On the full ladder A gained
285 wins and lost 41 relative to D22 across 750 pairs (+32.53 percentage
points). These are three trained models per arm. The repeated maps are paired
games, and the development ladder cannot measure generalization to new maps.
Every branch used the same changed schedule. Comparing A with D22 alone
combines the effects of extra training and the schedule change.

### Reproduce experiment 6

Experiment 6 reused maps 2,000,000–2,000,049 for intermediate validation
(random and rule bots) and the final five-level pilot. These development
results informed the choice of A for follow-up. Models were taken at 3 million
transitions in every branch. The official ten-seed evaluation uses maps
1,000,000–1,000,199 and the original D22 models.

The [archive](../../docs/figures/data/dqn_diagnostics/exp06_mctgwod/) records
the effective branch configs, CUDA smoke checks, timings, validation and final
games, and per-seed and paired results. The [archive guide](../../docs/figures/data/dqn_diagnostics/exp06_mctgwod/README.md)
lists the fields and their provenance.

With the original D22 folder names in `runs/` as above, run from the project
root. The smoke command prints the folder to pass to the chain. It checks
all three arms on CUDA. The full chain took about 5 hours 39 minutes on an
RTX 5060. It needs at least 16 GB free under `runs/`.

```text
python -m unittest discover -s tests -p test_mctgwod.py
python -m experiments.dqn.mctgwod.smoke
python -m experiments.dqn.mctgwod.chain --smoke-dir <smoke-run>
```

The chain's reward wrapper supplies shaping only in arm C. Its potential is
zero until every opponent is dead and the gate is open. The active potential
is −0.05 times four-neighbor breadth-first-search distance to the gate,
capped at 20 (also used when the gate is unreachable). The shaping term is
`0.99 * next_potential - current_potential`. Terminations including the
penalized timeout have zero next potential. All evaluations use the unshaped
D22 environment. CUDA reruns can produce different weights.

## Standing-still control

The ten published D22 models played the 200 official random-bot maps
1,000,000–1,000,199 in three evaluation modes with the cautious mask and trap
off. The replay check matched the published outcome, length, kill count and
crate count in all 2,000 normal games.

| Mode | Post-combat actions | Wins | Timeouts | Timeouts with gate observed open |
|---|---|---:|---:|---:|
| Normal | Greedy DQN | 727 (36.35%) | 1,273 | 898 |
| Nudge | 10% uniformly sampled allowed actions, otherwise greedy DQN | 1,632 (81.60%) | 368 | 361 |
| Wait | 10% uniformly sampled allowed actions, otherwise WAIT if allowed | 364 (18.20%) | 1,636 | 793 |

Nudge converted 926 baseline timeouts to wins and turned 21 baseline wins
into timeouts (+45.25 percentage points). Nudge won 1,336 pairs that Wait
timed out on, and Wait won 68 that Nudge timed out on (+63.40 points for
Nudge). The two modes use the same selection and timing draws for each map
after combat. Once trajectories diverge, the mask can turn the same draw
into different actions. On unscheduled steps, Wait uses the same sampled
allowed action if WAIT is masked out. The saved random-move count includes
scheduled triggers only.

In all 1,273 normal timeouts, the last opponent died by step 46 (range 7–46,
median 14). In each game, the observed post-combat board state repeated
exactly when comparing state without its step counter and event list. The
first repeated state recurred after one step in 981 games, after two steps
in 87 games, and after 10–42 steps in the remaining 205. Gate-open status was
observed during agent decisions. Nudge's advantage over Wait supports a
contribution from the network's actions under this intervention. The gain over
Normal is consistent with occasional random moves disrupting repeated behavior.
The 361 remaining open-gate timeouts show how often this intervention still
failed after the gate was available. These observations are specific to this
intervention and the fixed official random-bot maps.

The [settings](../../docs/figures/data/dqn/random_moves/settings.json),
[summary](../../docs/figures/data/dqn/random_moves/summary.csv) and
[6,000 per-game rows](../../docs/figures/data/dqn/random_moves/games.csv)
use the same ten D22 checkpoints as the official comparison. Run from the
repository root with the models in their original folders or under
`runs/dqn_final/` from the release.

```text
python experiments/dqn/dqn_random_moves_test.py --chance 0.10 --workers 8
```

## Old-schedule continuation control

The [control plan](mctgwod/d22_control.json) uses the same three D22 starting
checkpoints, reward, fresh optimizer and replay, 3-million-transition budget
and 30 evenly spaced stage starts with fresh environments as arm A. It uses
the D22 opponent sequence from a cycle boundary, with each 499,712-transition stage rounded to
five 100,000-transition blocks. The sequence is 5 noisy10 blocks, 15 rule
blocks, 5 noisy10 blocks and 5 rule blocks. This yields 1,000,000 noisy10 and
2,000,000 rule transitions. An exact 3-million-transition prefix would contain
999,424 noisy10 and 2,000,576 rule transitions. Rounding changes 2,880
opponent assignments across the three switches and keeps the reset schedule
and initial environment seeds aligned with A.

Both continuations are evaluated against the same opponents on maps
2,000,000–2,000,049. The control played 750 new games and paired them against
the 750 archived games for each reference arm. The five opponent levels have
equal weight in the overall column.

| Arm | Random | Noisy50 | Noisy25 | Noisy10 | Rule | Overall |
|---|---:|---:|---:|---:|---:|---:|
| D22, before extra training | 32.00% | 42.00% | 55.33% | 82.00% | 74.00% | 57.07% (428/750) |
| Continuation on old schedule | 38.67% | 46.67% | 65.33% | 86.00% | 68.67% | 61.07% (458/750) |
| A (D23), continuation on new schedule | 92.00% | 92.00% | 95.33% | 92.00% | 76.67% | 89.60% (672/750) |

| Seed | D22 wins | Old-schedule wins | D23 wins | Old vs D22 gains/losses | D23 vs old gains/losses | D23 vs old Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 172/250 | 166/250 | 212/250 | 36/42 | 70/24 | +18.40 |
| 1 | 131/250 | 125/250 | 226/250 | 44/50 | 112/11 | +40.40 |
| 2 | 125/250 | 167/250 | 234/250 | 68/26 | 75/8 | +26.80 |
| **Total** | **428/750** | **458/750** | **672/750** | **148/118** | **257/43** | **+28.53** |

Against rule bots only, D22, old schedule and D23 won 36, 40 and 34 of
50 games on seed 0, 43, 26 and 41 on seed 1, and 32, 37 and 40 on seed 2.
D23 gained 32 wins and lost 20 against the old-schedule control
(+8.00 percentage points), with seed deltas of −12, +30 and +6 points.

Extra training on the old sequence gained 4.00 percentage points overall
versus D22, with one seed improving and two regressing. D23 outscored the
old schedule overall on all three seeds. Its largest gains were on random
(+53.33 points) and noisy50 (+45.33 points). This supports a substantial
schedule effect at the matched budget. The comparison changes opponent
mixture and order together. The estimate applies to the three starting
checkpoints, the rounded D22 opponent sequence with A's reset schedule, and
the reused development maps.

The [archive](../../docs/figures/data/dqn_diagnostics/d22_control/) includes
the resolved configs and validation data. See the
[final games](../../docs/figures/data/dqn_diagnostics/d22_control/final/games.csv),
[aggregate pairs](../../docs/figures/data/dqn_diagnostics/d22_control/final/paired.csv)
and [per-seed pairs](../../docs/figures/data/dqn_diagnostics/d22_control/final/paired_per_seed.csv).
The CSVs give the last comparison as old schedule versus A.

Run from the repository root with the indexed D22 model folders under `runs/`,
using the same CUDA setup as Experiment 6. The runner reads the archived A
configs and compares against the archived D22 and A games.

```text
python -m experiments.dqn.d22_control
```
