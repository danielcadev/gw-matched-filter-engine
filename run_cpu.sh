set -euo pipefail
source env.sh
sha256sum -c PLAN.sha256
mkdir -p logs phase1 phase2 bench
case "${1:-all}" in
 all)
    bash build.sh > logs/build 2>&1
    taskset -c 5,6 nice -n 10 python audit.py > logs/replay 2>&1
    taskset -c 5,6 nice -n 10 python replay_check.py > logs/offline 2>&1
    taskset -c 5 nice -n 10 python numeric.py > logs/edges 2>&1
    taskset -c 5,6 nice -n 10 python prepare.py > logs/prepare 2>&1
    taskset -c 5 nice -n 10 python -u phase1.py > logs/phase1 2>&1
    taskset -c 6 nice -n 10 python verify_pairs.py > logs/verify_pairs 2>&1
    ;;
 after-phase1|benchmark|scan|pairs) ;;
 *) exit 2;;
esac
if [[ "${1:-all}" == all || "${1:-all}" == after-phase1 ]]; then
    taskset -c 5 nice -n 10 python differences.py > logs/differences 2>&1
fi
if [[ "${1:-all}" != scan && "${1:-all}" != pairs ]]; then
    nice -n 10 python -u benchmark.py > logs/bench 2>&1
fi
if [[ "${1:-all}" != pairs ]]; then
    taskset -c 5 nice -n 10 python -u phase2.py H1 > logs/H1 2>&1 &
    first=$!
    if (( $(awk '/MemAvailable:/ {print $2}' /proc/meminfo) < 3500000 )); then
        wait "$first"
        first=''
    fi
    taskset -c 6 nice -n 10 python -u phase2.py L1 > logs/L1 2>&1
    if [ -n "$first" ]; then wait "$first"; fi
fi
taskset -c 5 nice -n 10 python -u coincidence.py > logs/coincidence 2>&1
