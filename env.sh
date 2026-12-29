# Source from the checkout root after activating the Python environment.
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$root" || return 1
export PYTHONPATH="$root/phase5_5:$root/phase5:$root/phase4:$root:$root/phase3"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/.cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export ROCFFT_RTC_CACHE_PATH="$XDG_CACHE_HOME/rocfft.db"
export HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
if [[ -n ${ROCM_PATH:-} ]]; then
    export PATH="$ROCM_PATH/bin:$PATH"
    export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" hour phase3/{bench,large,small,logs} phase{4,5}/{runs,logs} phase5/{small,large}
