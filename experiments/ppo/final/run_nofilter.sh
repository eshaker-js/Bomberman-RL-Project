#!/usr/bin/env bash
# No-filter arm of the final run (Task 25, 9.12.2026), for the AWS instance.
# Copy experiments/ppo/final to ~/final (outside the repo, so filled/ does not
# make the runs dirty), then run from the repository root:
#   bash ~/final/run_nofilter.sh A B
# (PY = the Python of the venv that trains; default ~/venv/bin/python)
# A = seeds 0-4, B = seeds 5-9; each batch runs its 4 phases in order
# (t13 danger_only 7M > t19 mixed 6M > t20 harder 8M > rule_heavy 8M), every
# phase starting from the previous phase's models (final_chain.py fill).
# If a phase fails, the later phases of that batch refuse to start at once.
F="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-$HOME/venv/bin/python}"
for batch in "$@"; do
  case "$batch" in
    A) s=01234 ;;
    B) s=56789 ;;
    *) echo "unknown batch $batch (use A and/or B)"; exit 2 ;;
  esac
  echo "=== batch $batch (seeds $s) starts $(date -u +%FT%TZ)"
  "$PY" -m rl.run_ppo_seeds "$F/nofilter_${batch}0_t13_seeds$s.json"
  "$PY" "$F/final_chain.py" fill "$F/nofilter_${batch}1_t19_seeds$s.json" "nofilter_t13_seeds$s"
  "$PY" -m rl.run_ppo_seeds "$F/filled/nofilter_${batch}1_t19_seeds$s.json"
  "$PY" "$F/final_chain.py" fill "$F/nofilter_${batch}2_t20_seeds$s.json" "nofilter_t19_seeds$s"
  "$PY" -m rl.run_ppo_seeds "$F/filled/nofilter_${batch}2_t20_seeds$s.json"
  "$PY" "$F/final_chain.py" fill "$F/nofilter_${batch}3_rh_seeds$s.json" "nofilter_t20_seeds$s"
  "$PY" -m rl.run_ppo_seeds "$F/filled/nofilter_${batch}3_rh_seeds$s.json"
  echo "=== batch $batch (seeds $s) ends $(date -u +%FT%TZ)"
done
