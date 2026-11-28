#!/bin/bash
# Resumable run queue for ogs_compartment_campaign_v1 (finished runs are skipped).
set -u
cd /home/claude/proto
REG=$PWD/experiments/ogs_compartment_campaign_v1.yaml
LOCK=$PWD/experiments/ogs_compartment_campaign_v1.lock.json
B=$PWD/numerical_gate/ogs_compartment_v1
run() { python3 experiments/run_ogs_batch_v2.py --registry $REG --lock $LOCK "$@" 2>&1 | grep -E "OK|FAIL|Error|error" ; }
# stage 1: sentinels (production and screening fidelity, nominal and upper)
for fid in production screening; do
  run --manifest $B/sentinel_manifest.csv --output-root $B/sentinels_$fid --fidelity ${fid}_fidelity --compartment --suffix _nominal
  run --manifest $B/sentinel_manifest.csv --output-root $B/sentinels_$fid --fidelity ${fid}_fidelity --compartment --suffix _upper --upper
done
python3 experiments/analyze_ogs_compartment_sentinels.py || { echo "GATE FAILED: stopping"; exit 3; }
# stage 2: closed test set, then pools
run --manifest $B/test_manifest.csv --output-root $B/runs --compartment
for r in 00 01 02 03 04 05 06 07 08 09 10 11; do
  run --manifest $B/pool_${r}_manifest.csv --output-root $B/runs --compartment
done
# stage 3: 200 m patch sensitivity on the open-reservoir test set
run --manifest $PWD/numerical_gate/ogs_oracle_v1/test_manifest.csv --output-root $B/open_test_patch200
echo "QUEUE COMPLETE"
