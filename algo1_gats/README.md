# Algorithm 1 — Asynchronous route-block GA + tabu search for the PVRPTW (C++17)

Research question: does exchanging good route blocks (crossover) between asynchronous tabu-search workers improve
results compared with the same number of independent tabu-search workers?

## Layout

```
algo1_gats/
  REPORT.md             results of the current data/ (calibrations, W selection, main experiment, caveats)
  run_all.py            regenerates everything: build -> tests -> calibrations -> experiments (order inside)
  Makefile, CMakeLists.txt   build of build/pvsolve (solver) and build/pvtests (unit tests)
  algorithms/           ONLY algorithm code and dataset preprocessing
    solver/             C++ solver: instance, solution, construction/seed bank, tabu search, crossover, async coordinator
    preprocessing/      Cordeau-format reader + instance statistics; generator of configs/shared/a1_instances.json
  experiments/          experiment workflow (no parameter values): load configs, expand design, call the solver,
                        ledger/budget, export, summaries, worker selection; entry: run_experiment.py
  configs/              one JSON per experiment + shared solver parameters and instance table   -> configs/README.md
  data/                 experimental results, one folder per config, files <id>__*            -> data/README.md
  utils/                paths, JSON/CSV I/O, environment, independent validator, log recovery,
                        tests/ (correctness tests; they never write to data/)
```

The algorithm is CPU-only (worker processes); it needs no GPU platform (the GPU-platform client is in
`algo2_difopt/utils/gpu_platform.py`).

## Quick start

```bash
cd algo1_gats
python3 -I run_all.py --plan             # designs and time estimates
python3 -I run_all.py                    # build, test, run every calibration/experiment (resumable)
python3 -I experiments/run_experiment.py a1_exp_worker_scaling      # one experiment
python3 -I utils/tests/run_tests.py      # all correctness tests (reports in utils/tests/reports/)
```

Benchmark instances and reference values are shared with Algorithm 2 in `../benchmarks/` (see its README).
Requirements: clang++ (C++17), Python 3 standard library only.

## Pipeline (`run_all.py`)

1. `make all`, then `utils/tests/run_tests.py` (instance table check, 48 C++ unit/property checks, exact
   enumeration on 8 tiny instances, robustness of the asynchronous runtime, end-to-end dry run of the experiment
   workflow). Experiments start only if all tests pass.
2. Calibrations on tuning instances: `a1_calib_tenure`, `a1_calib_hardware`, `a1_calib_method_params`. Their
   decisions are already frozen in `configs/shared/a1_solver_base.json`; the summaries report whether the
   re-run still agrees (`matches_solver_base`).
3. `a1_exp_worker_scaling`: W = 10, 15, 20 at 120 s (A and D, pr04 and pr14, 3 paired replicates).
4. `a1_exp_fixed_budget`: W = 10, 15, 20 with W × time = 960 worker-seconds (96 / 64 / 48 s).
5. `a1_analysis_worker_selection`: selects W (rule in `configs/README.md`).
6. `a1_exp_main`: methods A–D on pr02, pr04, pr10, pr14, pr16, 4 paired replicates, 180 s per run, selected W.

Each experiment is resumable (ledger) and refuses to mix designs: if its configuration, solver parameters,
instance table, selected W or solver source changed, rerun it with `--fresh`.

## Solver command line (used by `experiments/solver_cli.py`)

```bash
./build/pvsolve info  --instance ../benchmarks/instances/cordeau2001_pvrptw/pr04.txt
./build/pvsolve bank  --instance F --config configs/shared/a1_solver_base.json --set bank_seed=1 --out B.bank
./build/pvsolve solve --instance F --config configs/shared/a1_solver_base.json --set method=D --set workers=10 \
      --set time_limit=120 --set bank_file=B.bank --set out_dir=OUT --set run_id=R --set reference_value=7755.77
./build/pvsolve eval  --instance F --routes routes.txt        # lines: "<day0> c1 c2 ..."
python3 -I utils/validator.py F OUT/best_solution.json         # independent validator
```

## Design summary (algorithms/solver)

* **Representation**: day-labelled depot-to-depot routes; visit-day sets define the schedule. Invariants (valid
  ids/days, ≤ 1 visit per customer and day) always hold; patterns, capacity, time windows, depot return, route
  duration and daily fleet may be violated temporarily.
* **Penalised score** Φ = C + λP·VP + λQ·VQ + λT·VT + λD·VD + λK·VK (pattern distance, capacity, lateness incl.
  depot return, route-duration excess with optimal departure delay, fleet excess); adaptive penalties every 50
  iterations toward 50 % satisfied with dead band ±10 %, ×1.25 / ×0.85, bounds [0.05, 10⁴]×initial.
* **Shared TS engine** (identical for all methods): granular neighbourhoods, 25 % visit sampling, same-day
  relocate / swap / 2-opt / 2-opt* / segment relocation, cross-day relocation, visit addition/deletion,
  coordinated pattern change, randomized tenure, aspiration, frequency diversification; incremental evaluation
  verified against full recomputation in the unit tests.
* **Initialisation**: 48-candidate seed bank per (instance, bank seed), 4 pattern × 4 route policies with
  frequency penalties, identical short repair, quality filter, farthest-first selection of 20 seeds.
* **Crossovers** (D): day crossover and neighbourhood crossover (route blocks of a spatial region) with
  bounded reconciliation.
* **Asynchrony**: separate worker processes (fork + pipes, shared-memory stop flag), one outstanding task per
  worker, immediate refill (no generation barrier); the coordinator keeps the population (biased fitness, elite
  protection, bounded infeasible pool) and the feasible incumbent; cooperative deadline + internal and external
  watchdogs.
* Methods: A independent TS, B restart TS, C population without crossover, D full route-block GA–TS. The former
  ablation method E (crossover only at initialisation) and its experiment were removed.
