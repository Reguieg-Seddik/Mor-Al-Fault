#!/bin/bash
# one foreground chunk of the resumable site queue (stage 2 onwards; gate already passed)
cd "$(dirname "$0")/.."
S=$PWD/site
for m in test pool_00 pool_01 pool_02 pool_03 pool_04 pool_05 pool_06 pool_07; do
  python3 site/run_site_batch.py --manifest $S/manifests/${m}_manifest.csv --output-root $S/runs 2>&1 | grep -c OK
done
