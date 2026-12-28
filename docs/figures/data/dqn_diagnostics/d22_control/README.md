# D22 opponent sequence with matched resets and rounded stages

Run `python -m experiments.dqn.d22_control` from the repository root with the indexed D22 checkpoints under `runs/`. The plan is in `experiments/dqn/mctgwod/d22_control.json`. This archive comes from `20261228-121217-886106_d22-control_seed0`.

Each of seeds 0–2 continued from the same D22 checkpoint as Experiment 6 arm A, with the same D22 reward, fresh Adam, empty replay, target copied from online weights and 30 environment starts of 100,000 steps. The original D22 cycle is noisy10, rule, rule, rule for 499,712 steps each. Its exact 3M prefix has 999,424 noisy10 and 2,000,576 rule steps. Using 500,000-step blocks preserves A's reset timing and environment seeds. It changes the opponent on 2,880 steps across three switches, giving 1M noisy10 and 2M rule steps.

`initialization.json` records the startup checks and stage seeds from each training log. `configs/` holds the resolved plans. `validation_games.csv` contains six evaluations per seed against random and rule bots. The final checkpoint was fixed in advance.

`final/games.csv` pairs 750 new games (`old`) with 1,500 archived games (`D22` and `A`) from [Experiment 6](../exp06_mctgwod/final/games.csv). Each seed played five opponent levels on development maps 2,000,000–2,000,049. In `paired.csv`, gains and losses refer to the arm relative to the reference. A won 672/750, old won 458/750 and D22 won 428/750. A beat old overall for all three seeds. These development results cover three training seeds and leave official scores unchanged.
