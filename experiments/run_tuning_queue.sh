#!/bin/bash
# stream A / B of the development tuning; resumable
cd "$(dirname "$0")/.."
O=numerical_gate/alt_learners_tuning
for L in "$@"; do
  [ -f $O/$L.json ] && continue
  python3 experiments/tune_alt_learners.py --learner $L --output $O/$L.json > $O/$L.log 2>&1
done
echo STREAM DONE "$@"
