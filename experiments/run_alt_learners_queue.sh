#!/bin/bash
# usage: run_alt_learners_queue.sh <registry.yaml> <stream index> <number of streams>
# runs every (campaign, arm, replicate) job of the registry not yet done; resumable
cd "$(dirname "$0")/.."
REG=$1; S=${2:-0}; N=${3:-1}
ARMS=$(python3 -c "import json,sys;print(' '.join(json.load(open('$REG'))['arms']))")
k=0
for C in compartment open; do for A in $ARMS; do for R in $(seq 0 11); do
  k=$((k+1)); [ $((k % N)) -ne $S ] && continue
  f=outputs/alt_learners_campaign_v1/$C/$A/rep$(printf %02d $R).json
  [ -f $f ] && continue
  python3 ${RUNNER:-experiments/run_alt_learners_campaign.py} --registry $REG --campaign $C --arm $A --replicate $R 2>&1 \
    | grep -v "^Sampl\|^Seq\|^Comp\|^>\|^\s*$" | tail -1
done; done; done
echo "QUEUE DONE $REG stream $S"
