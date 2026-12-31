# Contributing to gw-mf-engine

Start with the [quickstart](docs/quickstart.md). The installable code lives in
`src/gw_mf_engine`. Root-level benchmark scripts and `measurements/` preserve
the published [v2 experiment](https://doi.org/10.5281/zenodo.25794931).
Keep those files unchanged when developing the package.

## Report a problem

Use [GitHub issues](https://github.com/danielcadev/gw-matched-filter-engine/issues).
Include a small reproducer, expected and observed behavior, Python and library
versions, backend and precision. For a scientific discrepancy include the input
hashes, bank row, scored GPS range and the first differing tick or slide.
For GPU problems include the architecture and ROCm or CUDA version. Remove
private paths and credentials. Link to public data instead of uploading strain.

## Develop and test

Work in a branch with a private Python environment and FFTW development files.
Run these commands from the root of a fresh checkout of `main`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[test,waveforms]' -Ccmake.define.GW_HIP=OFF
python -m pytest -q -m 'not gpu and not regression'
```

Reinstall after source changes, including native edits. The CPU workflow runs
offline tests on pushes and pull requests. Pushes to `main` and manual runs
also fetch the six checksummed GWOSC files for the CPU regressions.
Use the [GPU instructions](docs/quickstart.md#benchmark-and-verify-a-gpu)
to check HIP or CUDA. Require the vendor with `GW_MF_GPU=hip` or
`GW_MF_GPU=cuda`. Test collection never downloads data.

## Propose a change

Keep pull requests focused. Explain the research use case, add a failing test
for a bug and document any effect on output semantics. Report tested backends
and any unavailable hardware. For numerical changes include both real-hour
replays, exact discrete comparisons and pointwise errors where available.
For speed claims include the hardware, timing boundary, repetitions, spread,
input hashes, shared load and control results. Preserve the original tolerances.
Discuss statistical changes separately from performance work.

Use clear English, Python formatted with Ruff, and C++17 with explicit ownership
of native resources. Describe material use of generative tools and how you
checked the output. Contributions are distributed under the [MIT license](LICENSE).
The [code of conduct](CODE_OF_CONDUCT.md) applies to all project interactions.
