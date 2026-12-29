set -euo pipefail
source env.sh
sha256sum --check phase3/PLAN.sha256
taskset -c 5 nice -n 10 python -u phase3/validate.py small >phase3/logs/small 2>&1
python -c 'from admission import wait_for_memory; wait_for_memory(3000)'
taskset -c 5 nice -n 10 python -u phase3/validate.py H1 >phase3/logs/H1 2>&1 &
first=$!
taskset -c 6 nice -n 10 python -u phase3/validate.py L1 >phase3/logs/L1 2>&1
wait "$first"
for code in pairs compare check;do
  taskset -c 5 nice -n 10 python -u phase3/results.py "$code" >"phase3/logs/$code" 2>&1
done
