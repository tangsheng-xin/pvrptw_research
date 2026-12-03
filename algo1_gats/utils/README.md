# utils/ — utility functions

| module | role |
|---|---|
| `paths.py` | project paths and the data file naming rule `data/<id>/<id>__<content>.<ext>` |
| `io.py` | reading/writing configuration files and results (atomic JSON, JSONL, CSV), flattening of solver keys |
| `env.py` | machine / toolchain description, physical core count, load average |
| `validator.py` | independent solution validator (`python3 -I utils/validator.py INSTANCE SOLUTION.json`) |
| `recovery.py` | recovery of a run's best result from its append-only event log after a crash |
| `tests/` | correctness tests (`run_tests.py` runs all). They only verify the algorithm and the workflow: temporary files go to the system temp directory and pass/fail reports to `tests/reports/`, never to `data/` |

No GPU-platform client is needed for Algorithm 1 (CPU only); see `algo2_difopt/utils/gpu_platform.py`.

Tests: `unit_tests.cpp` (48 C++ checks: parsing, schedules, incremental vs full evaluation, crossover invariants,
construction policies), `test_exact_tiny.py` (solver optimum = exhaustive enumeration on 8 tiny instances),
`test_robustness.py` (deadline, worker crash, forced kill, SIGTERM, no batch barrier, log recovery),
`test_pipeline.py` (miniature scaling → budget → selection → main chain through `experiments/`).
