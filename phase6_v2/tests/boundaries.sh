#!/usr/bin/env bash
set -euo pipefail
source phase6_v2/env.sh
taskset -c 5,6 nice -n 10 hipcc --offload-arch="${GPU_ARCH:-gfx1200}" -std=c++17 -O3 -ffp-contract=off \
    -Iphase3 -Iphase5 -Iphase6_v2 phase6_v2/tests/boundaries.hip -lrocfft -o phase6_v2/tests/boundaries
taskset -c 5 nice -n 10 phase6_v2/tests/boundaries
