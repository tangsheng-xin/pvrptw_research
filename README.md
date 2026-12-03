# PVRPTW research: asynchronous GA–TS (C++) and batched differentiable optimisation (PyTorch)

```
pvrptw_research/
  benchmarks/       shared INPUTS: Cordeau et al. (2001) instances, published reference values, checksums, tools
  algo1_gats/       Algorithm 1: asynchronous route-block GA + tabu search (C++17)          -> algo1_gats/README.md
                    results of the current data: algo1_gats/REPORT.md (also covers Algorithm 2 Stage 1)
  algo2_difopt/     Algorithm 2: batched differentiable optimisation (PyTorch)               -> algo2_difopt/README.md
  REFACTORING.md    what changed in the restructuring (old -> new locations, removed parts)
```

Both algorithm folders have the same structure:

| folder | content |
|---|---|
| `algorithms/` | only algorithm implementations and dataset preprocessing |
| `experiments/` | experiment workflow, calls of the algorithms, loading of configurations (no parameter values) |
| `configs/` | one JSON per experiment (`<id>.json`) + `shared/` parameters; every key documented in `configs/README.md` |
| `data/` | experimental results only: `data/<id>/<id>__<content>.<ext>`; every file/column documented in `data/README.md` |
| `utils/` | paths, reading/writing configs and results, environment, validator / GPU-platform client, `tests/` (verification only, never writes to `data/`) |
| `run_all.py` | regenerates all data of the algorithm in the right order |

```bash
cd algo1_gats && python3 -I run_all.py                        # Algorithm 1: build, tests, calibrations, experiments
cd algo2_difopt && ../.venv/bin/python run_all.py             # Algorithm 2: Stage 1 -> Stage 2 -> Stage 3 (rented GPU)
```

On Windows use `..\.venv\Scripts\python.exe run_all.py` for Algorithm 2 (setup and the AutoDL token for Stage 3:
`algo2_difopt/README.md`). `.gitattributes` keeps LF line endings on every OS, so the instance checksums,
configuration hashes and remote shell scripts are identical on Windows.

The 20 Cordeau (2001) PVRPTW instances are included in `benchmarks/instances/cordeau2001_pvrptw/` (checksums in
`benchmarks/manifest.json`); the raw downloads in `benchmarks/sources/` (third-party PDFs / archives) are not.
Raw Algorithm-1 event logs (`events.jsonl`) are kept locally only.

Environment: macOS 27.2.1, Apple M5 (10 cores: 4 performance + 6 efficiency, no SMT), 24 GB RAM; Apple clang
21.0.0 (C++17, -O3); Python 3.15.2 venv (`.venv`, PyTorch 2.15.0, NumPy 2.5.5, SciPy 1.18.1).
