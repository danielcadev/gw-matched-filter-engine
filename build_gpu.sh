set -euo pipefail
source env.sh
flags=(--offload-arch="${GPU_ARCH:-gfx1200}" -std=c++17 -O3 -ffp-contract=off)
hipcc "${flags[@]}" phase3/smoke.hip -lrocfft -o phase3/smoke
hipcc "${flags[@]}" -fPIC -shared phase3/gpu.hip -lrocfft -o phase3/gpu64.so
hipcc "${flags[@]}" -fPIC -shared -DSINGLE phase3/gpu.hip -lrocfft -o phase3/gpu32.so
hipcc "${flags[@]}" -fPIC -shared -Iphase3 phase5/peaks.hip -lrocfft -o phase5/peaks.so
sha256sum phase3/gpu{32,64}.so phase5/peaks.so
