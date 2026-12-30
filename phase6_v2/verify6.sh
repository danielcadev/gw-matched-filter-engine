#!/usr/bin/env bash
# Run from the engine root. No reference products are regenerated.
set -euo pipefail
source phase6_v2/env.sh
sha256sum -c --quiet phase6_v2/code.sha256
sha256sum -c --quiet phase6_v2/validation.sha256
test "$(find phase6_v2/runs -name time.json | wc -l)" -eq 18
for part in stats6 check6 pycbc6 injections6; do
    echo "$part" "$(date -u)"
    taskset -c 5,6 nice -n 10 python -u "phase6_v2/$part.py" 2>&1 | tee "phase6_v2/logs/$part.log"
done
echo 'Verification complete'
