# Algorithm 1 — Asynchronous route-block GA + tabu search for the PVRPTW (C++17)

Research question: does exchanging good route blocks (crossover) improve search outcomes and useful diversity
compared with the best result of the same number of independent tabu-search workers?

## Build

```bash
cd algo1_gats
make all                      # clang++ -std=c++17 -O3 -DNDEBUG  -> build/pvsolve, build/pvtests
# or: cmake -S . -B build_cmake -DCMAKE_BUILD_TYPE=Release && cmake --build build_cmake
```
No third-party libraries; no hidden multithreading (each worker is a single-threaded process). The source
revision embedded in the binary is a SHA-256 of the concatenated sources (`pvsolve env`).

## Command line

```bash
./build/pvsolve info  --instance ../data/instances/cordeau2001_pvrptw/pr04.txt
./build/pvsolve bank  --instance F --config configs/base.json --set bank_seed=1 --out pr04_b1.bank
./build/pvsolve solve --instance F --config configs/base.json --set method=D --set workers=10 \
      --set time_limit=120 --set bank_file=pr04_b1.bank --set out_dir=out/run1 --set run_id=run1 \
      --set reference_value=7755.77
./build/pvsolve eval  --instance F --routes routes.txt        # lines: "<day0> c1 c2 ..."
python3 -I tools/validate_solution.py F out/run1/best_solution.json   # independent validator
```
Methods: `A` independent TS, `B` independent restart TS (perturbation / bank restarts after
`restart.noimp_iters` non-improving iterations), `C` asynchronous population without crossover (one parent +
perturbation + TS), `D` full asynchronous route-block GA–TS, `E` ablation (crossover only at initialisation,
then independent TS). All configuration keys and defaults: `src/config.hpp`; resolved configs are stored in
every run directory.

## Design summary

* **Representation**: day-labelled depot-to-depot routes; visit-day sets define the schedule. Invariants
  (valid ids/days, ≤ 1 visit per customer and day, ordered sequences) always hold; patterns, capacity, time
  windows, depot return, route duration and daily fleet may be violated temporarily.
* **Penalised score** Φ = C + λP·VP + λQ·VQ + λT·VT + λD·VD + λK·VK. VP = Σ_i min_p Hamming(visits_i, p) (wrong
  frequency *and* illegal day combinations); VQ capacity excess (demand units); VT customer lateness + depot
  return lateness (time units; late starts propagate); VD route-duration excess (duration with the optimal
  departure delay min(W, F) — exact for feasible routes); VK non-empty routes above m (routes). Initial
  λ: P = K = 2·mean depot distance, Q = mean depot distance / mean demand, T = D = 1; adaptive every 50
  iterations toward a 50 % satisfied fraction with dead band ±10 %, ×1.25 / ×0.85, bounds [0.05, 10⁴]×initial.
  Raw components are logged so historical scores are never compared across penalty states.
* **Shared TS engine** (identical for all methods): granular neighbourhoods (12 correlated neighbours,
  Vidal et al. correlation with time-window terms), 25 % visit sampling per iteration, same-day relocate /
  swap / 2-opt / 2-opt* / segment relocation, cross-day relocation, visit addition/deletion, coordinated
  pattern change; attribute tabu lists with randomized tenure (15·log10 n ± 50 %), aspiration, Cordeau-style
  frequency diversification (λ = 0.015). Incremental evaluation via prefix/suffix caches with early
  termination (verified against complete recomputation in `pvtests`).
* **Initialisation**: 48-candidate bank per (instance, bank_seed) from 4 pattern policies × 4 route policies
  (sweep, time-window insertion, regret-2, k-means clusters) with arc/grouping frequency penalties, a short
  identical repair TS (150 iterations), a quality filter (best 75 %) and farthest-first selection of 20 seeds
  using the combined distance (pattern disagreement over flexible customers, Jaccard of day-labelled co-route
  pairs, Jaccard of directed day-labelled arcs; empty-set Jaccard = 0). Banks are generated before the runs
  that use them (`campaigns/*/banks`); their generation time is charged to every run (`end_to_end_charged_s`).
* **Crossovers**: day crossover (complete daily plans, days chosen with a bias toward the parent with lower
  cost per visit) and neighbourhood crossover (P1 routes/contiguous segments spanning a spatial region; P2
  maximal runs not already present, ranked by normalised savings, inserted as segments at the best penalised
  position). Bounded reconciliation (visit add/delete/relocation toward nearest allowed pattern, route
  merging) with a temporary inherited-arc-breaking penalty that is absent during TS.
* **Asynchrony**: separate worker **processes** (fork + pipes, shared-memory cancel flag); one outstanding
  task per worker; immediate refill on result arrival (no generation barrier); coordinator keeps the
  population (biased fitness, local competition, elite protection), a bounded infeasible pool compared with
  common reference coefficients, and the feasible incumbent. Cooperative deadline + internal watchdog +
  external orchestrator watchdog.

## Outputs (per run directory)

| file | content |
|---|---|
| `run_config.json` | resolved configuration, config hash, environment, instance checksum, bank info |
| `events.jsonl` | append-only events (schema below), `t` = seconds since search start (steady clock) |
| `run_summary.json` | schema `pvrptw-run-summary/1` (atomic write): status, termination, best feasible (+gap, discovery/receipt time), targets (hit or censored), timing, CPU, memory, task/population/search aggregates, last diversity checkpoint, worker failures |
| `best_solution.json` | schema `pvrptw-solution/1`: days → routes (customers, departure, service starts, load, distance, duration), pattern codes, solver evaluation |
| `validation.json` | independent validator result (written by the orchestrator) |
| `run_status.json` | running / final status marker (crash detection) |

Event types: `run_start`, `task_dispatch`, `task_result` (timings: construct, reconcile, TS, round trip;
pre/post-TS evaluations; crossover info incl. inherited blocks and arc retention; novelty vs. the task's
reference archive; improvement over the better feasible parent; worker λ; search counters), `improvement`
(worker best; discovery + receipt time), `incumbent`, `snapshot` (per worker, fixed checkpoints),
`diversity` (pairwise current-state, worker-best-feasible and population diversity with components),
`penalty` (λ and violation vector samples), `worker_failure`, `shutdown_begin`, `forced_kill`, `run_end`.

Campaign directory: `ledger.json` (persistent budget ledger), `runs.csv` (one row per run incl. skipped and
failed runs), `campaign_summary.json`, `banks/`, `runs/<run_id>/`.

## Tests

```bash
make test                                                   # unit/property tests (48 checks)
python3 -I tools/exact_tiny.py build/pvsolve tests_out/exact_tiny 8          # exact enumeration
python3 -I tools/robustness_tests.py build/pvsolve <inst> <bank> tests_out/robustness
```
