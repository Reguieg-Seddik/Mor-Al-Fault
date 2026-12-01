#!/bin/bash
# Resumable queue for smeaheia_site_campaign_v1 (finished runs are skipped).
set -u
cd "$(dirname "$0")/.."
S=$PWD/site
run() { python3 site/run_site_batch.py "$@" 2>&1 | grep -E "OK|FAIL|Error|error" ; }
for fid in production screening; do
  run --manifest $S/manifests/sentinel_manifest.csv --output-root $S/sentinels_$fid --fidelity ${fid}_fidelity --suffix _nominal
  run --manifest $S/manifests/sentinel_manifest.csv --output-root $S/sentinels_$fid --fidelity ${fid}_fidelity --suffix _upper --upper
done
if [ ! -f $S/outputs/site_m0r_calibration.json ]; then
  python3 site/analyze_site_sentinels.py || { echo "GATE FAILED: stopping"; exit 3; }
fi
python3 -c "import json,sys; sys.exit(0 if json.load(open('$S/outputs/site_m0r_calibration.json'))['fidelity_gate_passed'] else 3)" || { echo "GATE FAILED: stopping"; exit 3; }
run --manifest $S/manifests/test_manifest.csv --output-root $S/runs
for r in 00 01 02 03 04 05 06 07; do
  run --manifest $S/manifests/pool_${r}_manifest.csv --output-root $S/runs
done
echo "QUEUE COMPLETE"
