#!/usr/bin/env bash
set -euo pipefail
source phase6_v2/env.sh
taskset -c 5,6 nice -n 10 hipcc --offload-arch="${GPU_ARCH:-gfx1200}" -std=c++17 -O3 -ffp-contract=off \
    -fPIC -shared -Iphase3 -Iphase5 phase6_v2/hybrid.hip -lrocfft -o phase6_v2/hybrid.so
ldd phase6_v2/hybrid.so | grep -E 'rocfft|amdhip64'
