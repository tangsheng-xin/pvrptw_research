# Restructuring notes (2026-12-02)

## Removed

* **Algorithm 1 method E** (crossover only at initialisation, then independent TS) — removed from the solver
  (`parallel.hpp`, `main.cpp` accepts only A–D) together with its ablation experiment and analysis.
* **All earlier experimental data** (it was scattered and easy to confuse with new results): Algorithm 1
  `campaigns/` (production + dry run), `calib/` run folders, `tests_out/`, `scratch/`; Algorithm 2 `runs/`
  (stage 1, smoke, stage 2 incl. aborted attempt and dry run, stage 3 plan); `FINAL_REPORT.md` (described the
  deleted data). The previous state is still in git history (commit `c0d6e5e`; without the raw Algorithm-1
  `events.jsonl` logs, which were never committed).
* The Algorithm-1 "TS engine bug-hunt" pilot (`calib/ts_engine/`): it predates two bug fixes, so its variants are
  not reproducible with the current code; the tenure, hardware and method-parameter calibrations are kept as
  configurations.

## Moved / replaced

| old | new |
|---|---|
| `data/` (instances, references, downloads) | `benchmarks/` (`instances/`, `references/`, `manifest.json`, `sources/`) |
| `tools/build_data_manifest.py`, `tools/pdftext.swift` | `benchmarks/tools/build_manifest.py`, `benchmarks/tools/pdftext.swift` |
| `algo1_gats/src/*.hpp, main.cpp` | `algo1_gats/algorithms/solver/` |
| `algo1_gats/src/tests.cpp` | `algo1_gats/utils/tests/unit_tests.cpp` |
| `algo1_gats/configs/base.json` (+ hidden C++ defaults) | `algo1_gats/configs/shared/a1_solver_base.json` (every solver key explicit) |
| `algo1_gats/tools/make_manifest.py` + `configs/production_manifest.json` | one config per experiment `configs/a1_*.json`; the expanded design is written to `data/<id>/<id>__design.json` by `experiments/design.py` |
| `algo1_gats/calib/methods/run_method_pilot.sh` | `configs/a1_calib_method_params.json` |
| `algo1_gats/tools/campaign.py` | `experiments/runner.py` (ledger, budget, runs) + `experiments/export.py` |
| `algo1_gats/tools/analyze_campaign.py` | `experiments/analysis.py` (+ `experiments/select_workers.py`) |
| `algo1_gats/tools/validate_solution.py` | `utils/validator.py` (instance reader in `algorithms/preprocessing/cordeau.py`) |
| `algo1_gats/tools/recover_run.py` | `utils/recovery.py` |
| `algo1_gats/tools/exact_tiny.py`, `robustness_tests.py` | `utils/tests/test_exact_tiny.py`, `test_robustness.py` (temporary dirs only) |
| `algo2_difopt/pvrptw_dopt/{model,optimizer,decode,validate,scheduler}.py` | `algo2_difopt/algorithms/core/` |
| `algo2_difopt/pvrptw_dopt/instance.py` | `algo2_difopt/algorithms/preprocessing/instance.py` |
| `algo2_difopt/pvrptw_dopt/experiment.py`, `run_stage2.py`, `cli.py` | `experiments/stage2.py`, `stage3_plan.py`, `run_experiment.py` |
| `algo2_difopt/pvrptw_dopt/artifacts.py` | `utils/io.py`, `utils/env.py`, `experiments/records.py` |
| `algo2_difopt/pvrptw_dopt/autodl.py` | `utils/gpu_platform.py` |
| `algo2_difopt/tests/test_stage1.py`, `cli smoke` | `utils/tests/test_stage1.py`, `utils/tests/test_smoke.py` |
| `algo2_difopt/configs/stage2*.json`, `stage3.json` | `configs/a2_stage2.json`, `configs/a2_stage3.json`, `configs/shared/a2_solver_base.json`; the dry-run config became `utils/tests/test_stage2_dryrun.py` |

## Behavioural changes

* Values that were hard-coded in workflow code are now configuration keys (Algorithm 2: isolation cap, time
  margins, default baseline budget, device-pilot sizes; Algorithm 1: everything, incl. run order seed and
  trajectory checkpoints).
* Tests only verify: temporary outputs go to the system temp directory and reports to `utils/tests/reports/`;
  nothing is written to `data/`. Algorithm 2's Stage 1 is this test suite.
* New result files at several levels of detail: per-group summaries and summary trajectories, per-run rows and
  trajectories (best cost at fixed times), incumbent histories, best solutions (JSONL), raw run folders.
* Algorithm 1 runs the solver from `algo1_gats/` with relative paths (no absolute user paths in the data);
  an experiment refuses to resume when its design changed (config, solver parameters, instance table,
  selected W or solver source revision).

## Experiment parameters changed (Algorithm 1)

| experiment | before | now |
|---|---|---|
| worker scaling | W = 1, 4 (+ W = 10 from the main runs), 120 s | W = 10, 15, 20 (all run), 120 s |
| fixed computing budget | W = 10 × 48 s vs W = 4 × 120 s | W × time = 960: W = 10 × 96 s, 15 × 64 s, 20 × 48 s |
| ablation E | 3 replicates on pr04, pr14 | removed |
| main | W = 10, 120 s | W selected by `a1_analysis_worker_selection`, 180 s |

Everything else (instances, methods, replicates, pairing, solver parameters) is unchanged. Algorithm 2: Stages 2
and 3 are configured but not run; only Stage 1 (validation) is executed.

## Update 2026-12-03 (Algorithm 2 Stage 3, Windows, dataset)

* Stage 3 is now executable from the local computer: `algo2_difopt/run_all.py` (stage `a2_stage3`) rents one GPU
  through the AutoDL developer API (`utils/gpu_platform.py`), uploads and runs `experiments/stage3.py` over SSH
  (`utils/remote_host.py`, `utils/remote/`), downloads `data/a2_stage3/` before powering the instance off
  (`experiments/stage3_remote.py`). `experiments/stage3_plan.py` (dry run only) was replaced; the dry run is
  `run_all.py --only a2_stage3 --dry-run`. The developer token lives in `algo2_difopt/.env` (template
  `.env.example`, ignored by git). Tests: `utils/tests/test_stage3_workflow.py` (mock AutoDL API, no account).
* Windows compatibility of Algorithm 2: UTF-8 for every text file, OS-independent source revision (LF), CPU info
  per platform, UTF-8 console output, venv paths in the docs; `.gitattributes` keeps LF line endings (instance
  checksums and remote shell scripts stay identical) and CSV bytes unchanged.
* The 20 benchmark instances are now in the repository (`benchmarks/instances/`); `benchmarks/sources/` is not.
* Stage 3 of Algorithm 2 now uses the instances of Algorithm 1's main experiment (pr02, pr04, pr10, pr14, pr16;
  before: pr03, pr13, pr08, pr04), so both algorithms are compared on the same instances; a test keeps the two
  lists equal.
