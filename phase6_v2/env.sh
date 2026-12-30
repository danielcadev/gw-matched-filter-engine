# Source from the checkout root after activating the Python environment.
source env.sh
export V="$root/phase6_v2"
export PYTHONPATH="$V:$PYTHONPATH"
mkdir -p "$V"/{runs,logs}
