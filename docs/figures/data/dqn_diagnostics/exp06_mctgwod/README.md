# Experiment 6 results

This archive comes from run `20261227-215848-159689_mctgwod_seed0` and its
preceding CUDA smoke run. [Methods, comparisons and reproduction commands](../../../../../experiments/dqn/DIAGNOSTICS.md#experiment-6-three-seed-continuation).

| Artifact | Contents |
|---|---|
| [Experiment settings](experiment.json) and [branch configs](configs/) | Exact opponent sequence, input model paths and hashes, dependency versions and the nine resolved trainer configs. Branch A and C use identical trainer JSONs because the reward wrapper is enabled by arm in the chain. |
| [Smoke checks](smoke_passed.json), [training summary](training.csv) and [completion record](finished.json) | Smoke outcomes and update counters, per-branch shaping activity, timing, model hashes and the overall budget. |
| [Validation curve](validation.csv) and [validation games](validation_games.csv) | Six evaluations per branch at 500,000-transition intervals against random and rule bots. The game file combines the original per-branch CSVs and adds `training_seed` and `arm`. |
| [Final games](final/games.csv) and [evaluation settings](final/meta.json) | One record per arm, training seed, opponent level and map seed. The `seed` column identifies the map. The four arms share 50 maps per opponent level, for 3,000 rows. |
| [Ladder table](final/ladder_pct.csv), [per-seed metrics](final/per_seed.csv) and [seed statistics](final/seed_stats.csv) | Final outcomes, completion metrics and win percentages. SDs are sample SDs over training seeds. |
| [Paired comparisons](final/paired.csv) and [per-seed pairs](final/paired_per_seed.csv) | A, B and C versus D22, and B and C versus A. A gained win is a new win on a pair the reference failed to win. A lost win is the reverse. |

Files use LF line endings and the run path references are relative to the
repository root. The recorded Git revision was the base of a dirty working
tree. The original run saved a source snapshot of the five Experiment 6 Python
modules, the base D22 JSON and the experiment test file. All seven matched the
corresponding repository files byte for byte when this archive was prepared.
The checkpoint paths in the final evaluation settings record provenance.
