# Use the same one-thread libraries and GPU backend as the v2 benchmark.
source phase6_v2/env.sh
export W="$root/o4a_sweep"
export PYTHONPATH="$W:$PYTHONPATH"
mkdir -p "$W"/{metadata,raw,runs,tmp}
test "$(df -B1 --output=avail . | tail -1)" -gt 214748364800 || return 1
