# PVRPTW research project: asynchronous GA–TS (C++) and batched differentiable optimisation (PyTorch)

```
pvrptw_research/
  data/                 dataset description, reference values, checksum manifest (see data/DATASETS.md)
  tools/                dataset manifest builder, PDF text extraction helper
  algo1_gats/           Algorithm 1: asynchronous route-block GA + tabu search (C++17)   -> algo1_gats/README.md
  algo2_difopt/         Algorithm 2: batched differentiable optimisation (PyTorch)         -> algo2_difopt/README.md
  FINAL_REPORT.md       what was implemented, tested, executed, and what remains uncertain
```

**The benchmark instances are not included in this repository.** Download the 20 Cordeau (2001) PVRPTW files
from the source listed in `data/DATASETS.md` to `data/instances/cordeau2001_pvrptw/prNN.txt` (NN = 01..20) and
compare against the SHA-256 checksums in `data/manifest.json`. Build Algorithm 1 with `make` in `algo1_gats/`.

**Raw Algorithm 1 event logs are not included either.** The per-run `events.jsonl` files of Algorithm 1
(calibration, dry run, tests and the production campaign; about 550 MB uncompressed) are kept locally only.
All conclusions are computed from the files that are included: `runs.csv`, `analysis.json`, `ledger.json`,
and each run's `run_summary.json`, `best_solution.json`, `validation.json` and `run_config.json`.
Algorithm 2's `events.jsonl` files are included.

Environment used: macOS 27.2.1 (Darwin 27.2.0), Apple M5 (10 cores: 4 performance + 6 efficiency, no SMT),
24 GB RAM; Apple clang 21.0.0 (C++17, -O3 -DNDEBUG); CMake 4.4.5 (pip, user-local venv); Python 3.15.2 venv
(`.venv`).
