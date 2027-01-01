# Run one bank across several Slurm tasks

Use a source build that includes `gw-mf-engine merge-shards`. Each process
filters a disjoint range of templates against **all** the requested strain.
A single CPU merge restores the full peak order, then runs the same coincidence,
clustering, time slides, ranking and FAR calculation as an ordinary search.
No MPI service or GPU-to-GPU transfer is required.

**Validation status.** CPU tests compare unpartitioned runs with 1, 2, 4
and 8 shards using NumPy spectra and PyCBC HDF5 mass banks. They require
byte-identical peak and coincidence arrays and CSV tables, including
background counts and FAR. The Slurm examples below are launch templates.
We have yet to measure multi-GPU scaling, end-to-end latency or real-time
throughput on LUMI-G or an NVIDIA cluster.

## Try two ranks on CPU

Use the same immutable bank file and GWOSC files for every rank. Choose a
fresh output directory for each worker. The order of paths at merge is free.

```bash
set -e
for k in 0 1; do
  gw-mf-engine search --backend cpu --h1 H1.h5 --l1 L1.h5 \
    --bank bank.npy --bank-chunk-size 128 --shard "$k/2" --out "parts/rank-$k"
done
gw-mf-engine merge-shards parts/rank-* --out combined --details
```

- `--shard k/N` is zero-based. For `T` rows, let `q, r = divmod(T, N)`.
  Rank `k` starts at `k*q + min(k, r)` and takes `q + int(k < r)` rows.
  For 17 rows on four tasks the ranges are `[0,5)`, `[5,9)`, `[9,13)`
  and `[13,17)`. Template IDs stay global. Even an empty rank writes a shard.
- Without `--shard`, a multi-task `srun` supplies `SLURM_PROCID` and
  `SLURM_NTASKS`. Each task writes to `--out/shard-<rank>` under the
  shared output root. A single task runs an ordinary search. Explicit
  `--shard` takes precedence and writes directly to its own `--out` directory.
- Keep the same build, backend, precision, detector geometry, time range
  and exclusions across ranks. Each task may set its own
  `--bank-chunk-size` (1–1,024). The reader maps only the needed rows of
  a `.npy` file or reads and synthesizes its slice of a PyCBC `.hdf` bank.
  Install the `waveforms` extra for mass tables. CSV also works but each
  task must scan the file to count rows.
- The CLI respects `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`.
  With one GPU assigned per task, leave `--device-id` unset. If tasks see
  a common list, pass the **node-local** rank as `--device-id` in the task
  shell. This is a zero-based index into that list. For example,
  `CUDA_VISIBLE_DEVICES=5,2` with `--device-id 1` selects device 2.
  Global Slurm ranks identify bank ranges and can exceed the local GPU count.

In Python the sharding choice is explicit. Environment-based Slurm rank
detection applies to the CLI only.

```python
from gw_mf_engine import merge_shards, search

for k in range(2):
    part = search("H1.h5", "L1.h5", "bank.npy", backend="cpu",
                  bank_chunk_size=128, shard=(k, 2))
    part.write(f"python-parts/{k}")
result = merge_shards(["python-parts/1", "python-parts/0"])
result.write("python-combined", details=True, pycbc_hdf=True)
```

## Slurm launch templates

Build in a compatible environment using the [source instructions](quickstart.md#install-from-source).
Activate it and load the required runtime libraries for the batch job. Replace
the account and partition with values for your site. Run from a shared
directory containing the input files. Allow disk space for one peak file per
detector per rank, the reconstructed arrays and temporary unclustered matches.
Use disk-backed `TMPDIR` on each node when available. The merge runs once,
after a successful search step. Both scripts assume more than one task.

### LUMI-G style AMD node

This example assumes eight visible MI250X compute dies per node, a HIP
build targeting `gfx90a` and the same device list for every task. Each task
selects one die using its local rank. If the site already binds one device
per task, omit `--gpu-bind=none` and `--device-id "$SLURM_LOCALID"`.

```bash
#!/bin/bash
#SBATCH --account=YOUR_PROJECT
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --gpus-per-node=8
#SBATCH --time=00:30:00
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export run="hip-$SLURM_JOB_ID"
srun --kill-on-bad-exit=1 --gpu-bind=none bash -c '
  exec gw-mf-engine search --backend hip --device-id "$SLURM_LOCALID" \
    --h1 H1.h5 --l1 L1.h5 --bank bank.hdf --bank-chunk-size 256 \
    --precision fp64 --out "$run/parts"
'
gw-mf-engine merge-shards "$run"/parts/shard-* --out "$run/final" --details
```

### NVIDIA CUDA node

Here Slurm exposes one GPU per task. Use a CUDA build targeting the
allocated devices. Leave the task's visibility mask in place.

```bash
#!/bin/bash
#SBATCH --account=YOUR_PROJECT
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --time=00:30:00
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run="cuda-$SLURM_JOB_ID"
srun --kill-on-bad-exit=1 --gpu-bind=single:1 \
  gw-mf-engine search --backend cuda --h1 H1.h5 --l1 L1.h5 \
    --bank bank.npy --bank-chunk-size 256 --precision fp64 --out "$run/parts"
gw-mf-engine merge-shards "$run"/parts/shard-* --out "$run/final" --details
```

For multiple nodes increase `--nodes` and the total `--ntasks` together.
Keep tasks per node equal to the number of assigned logical GPUs. Check the
site's binding policy on a small allocation before scaling up.

## What the merge verifies

A worker writes one `<IFO>.npy` per detector and then `shard.json`. Workers
retain all single-detector peaks, including those rejected by the veto.
A local cluster winner can lose to a template on another rank, changing
which nearby candidates survive. The merge therefore ranks the complete
bank on each shift and counts the shared background exposure **once**.
The same rule applies to `--coincidence combined` on H1, L1 and V1.

Supply every rank exactly once. The merge checks rank coverage, input and
conditioning fingerprints, configuration, peak array shapes, template
ranges and SHA-256 of the peak data. To avoid a full bank read per rank,
the shared file is identified by name, inode, size and modification time.
Use a read-only shared bank with stable file identity across nodes. Verify
its checksum separately before the job. Independently staged copies may
have different file identities.

The final directory contains `candidates.csv`, `raw.csv`, `slides.csv` and
`summary.json`. Add `--details` for all merged NPY records and `--pycbc-hdf`
for the [PyCBC tables](quickstart.md#pycbc-hdf5-interchange). The summary
reports normalized-bank hashes per rank in `normalized_shard_sha256`.
Worker times live in their manifests. The merged `seconds.total` covers the
CPU merge through ranking. Measure elapsed time from launch through final
output for an end-to-end comparison, including shared I/O and stragglers.
