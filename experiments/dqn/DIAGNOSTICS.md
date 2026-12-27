# D22 development experiments 1–5

The [saved data](../../docs/figures/data/dqn_diagnostics/) contain 13,000 games.
Each setting uses maps 2,000,000–2,000,049, three bots of one type and ten
training seeds or RNG repetitions. The two-level mean is exploratory.
The project's [official comparison](../../docs/DQN.md) uses a separate five-level protocol.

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

## Reproduce the runs

Place the ten D22 run directories from the [run index](../../docs/figures/data/dqn/runs.csv)
under `runs/` with their original names, `config.json` and `model.pt`.
The scripts check SHA-256 and the D22 environment before evaluating on CPU.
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
