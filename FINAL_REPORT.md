# Final report — PVRPTW: asynchronous route-block GA–TS (Algorithm 1) and batched differentiable optimisation (Algorithm 2)

Date of execution: 2026-11-30 / 2026-12-01. Machine: Apple M5 (4 performance + 6 efficiency cores, no SMT),
24 GB RAM, macOS 27.2.1; Apple clang 21.0.0 (C++17, `-O3 -DNDEBUG`); Python 3.15.2; PyTorch 2.15.0 (CPU + MPS).
No plots, figures, LaTeX tables or manuscript text were produced; all raw data is preserved for later analysis.

## 1. Data and references (both algorithms)

* Instances: Cordeau, Laporte & Mercier (2001) PVRPTW set pr01–pr20 from `neumann.hec.ca/chairedistributique/data/pvrptw/new/`
  (SHA-256 per file in `data/manifest.json`; format and interpretation in `data/DATASETS.md`). Objective: total
  Euclidean distance (double precision), fixed per-day fleet m, capacity Q, time windows with waiting, depot
  closing time, route duration ≤ D with free departure time. No lexicographic fleet objective.
* References: Vidal, Crainic, Gendreau & Prins, CIRRELT-2011-61 (technical-report version of C&OR 2013), Table 2,
  `reference = min(previous BKS, HGSADC best of all experiments)` → **best-known feasible (published), not proven
  optimal**. The published journal version was not accessible and was not cross-checked; later improvements may exist.
* **Discrepancy found:** for pr17–pr20 the files allow m = 4/8/12/16 vehicles, the table lists 5/10/15/20. These
  four references are marked not directly comparable and were not used.
* The suggested Vidal archive (`Vidal_al13_C&OR_benchmark.zip`) contains the *new* 360–960-customer instances
  (not used); `UHGS_EC.pdf` contains no Cordeau-2001 PVRPTW table.

## 2. Algorithm 1 — asynchronous route-block GA–TS (C++17)

### Implemented
`algo1_gats/` (see its README): day-labelled route representation with invariant checks; penalised score with
pattern distance VP (Hamming distance to the nearest allowed pattern), capacity, lateness (customers + depot
return), route-duration excess and fleet excess, adaptive penalties with dead band and bounds; one shared
granular tabu-search engine (same-day relocate/swap/2-opt/2-opt*/segment relocation, cross-day relocation, visit
addition/deletion, coordinated pattern change, randomized tenure, aspiration, Cordeau-style frequency
diversification); diversified seed bank (4 pattern × 4 route construction policies, arc/grouping frequency
penalties, quality filter, farthest-first selection on the 3-component distance); day and neighbourhood
route-block crossovers with bounded reconciliation; asynchronous coordinator with separate worker **processes**,
one outstanding task per worker, immediate refill, diversity-aware population with elite protection; methods
A (independent TS), B (independent restart TS), C (async population, no crossover), D (full async GA–TS) and E
(ablation: crossover only at initialisation). Independent stdlib-only validator, campaign orchestrator with
persistent ledger, cooperative deadlines + internal and external watchdogs.

### Tested (before production)
* `pvtests`: 48 checks — pattern parsing (day 1 = left-most bit), hand-computed schedules (waiting, lateness,
  depot return, duration with delayed departure), missing/excess/illegal patterns, same-day duplicates, fleet
  excess, serialization, distance properties; 20 000 random incremental-vs-full route evaluations (0 mismatches);
  900 applied tabu moves checked against complete recomputation (0 mismatches); 40 crossovers (no duplicates, every
  inherited arc exists in a parent, reconciliation VP → 0); all 16 construction policies.
* Exact enumeration on 8 tiny instances (4 with binding duration limits): solver optimum = enumeration optimum on 8/8.
* Robustness: deadline, worker crash, ignored cancellation → forced kill, SIGTERM, unequal task durations (no batch
  barrier: max refill gap 77 µs), coordinator SIGKILL + log recovery — all pass.
* Two defects found and fixed during calibration (null 2-opt* move causing cycling; penalty upper bound too low).

### Calibration (outside the production budget; `algo1_gats/calib/CALIBRATION.md`)
Tuning instances only (pr03, pr09, pr13; pr08 for development). Tenure factor 15 (shared engine); B restart after
1000 non-improving iterations; C/D task length 1500 iterations (equal tuning effort: 3 settings × 2 instances each).
Hardware: aggregate TS throughput 5.5k it/s (W=1) → 30.0k it/s (W=10), i.e. 5.4×; W=10 = full occupancy of the
10 heterogeneous cores, not oversubscribed.

### Production campaign (`algo1_gats/campaigns/prod/`)
* Manifest `configs/production_manifest.json` (sha256 in `calib/PRODUCTION_PLAN.json`), frozen binary
  `build/pvsolve_prod`, source revision `src-sha256:e1dbfdb02bed60e1`. Estimated 4.02 h; planned limit 5.5 h;
  global limit 6 h.
* **Actual production elapsed: 13 809 s = 3.84 h (one session, no interruption) — within the 6-hour budget.**
* **122/122 runs completed; 0 failed, 0 censored, 0 skipped; 122/122 final solutions validated feasible by the
  independent validator.** Time to first feasible solution ≤ 0.49 s in every run (seed banks contain feasible seeds).
* Final instances (never used in tuning): pr02 (96 customers), pr04 (192), pr10 (288, 6 days), pr14 (192, wide
  windows), pr16 (288, wide windows). Main comparison: W = 10 workers, 120 s, 4 paired replicates (same bank and
  seed per block, randomized method order).
* Declared interference: three runs (`main_pr04_r2_B`, `main_pr04_r2_C`, `main_pr10_r2_D`) overlapped short
  lowest-priority Algorithm-2 test jobs (≤ 2 min) and the background PyTorch download/installation; conclusions
  below are unchanged when these runs are excluded.

### Numerical observations (gap to the published best-known value, %, mean ± sd over 4 replicates, W = 10, 120 s)

| instance | A indep. TS | B restart TS | C pop., no crossover | D GA–TS |
|---|---|---|---|---|
| pr02 | 1.49 ± 0.30 | **0.10 ± 0.06** | 0.15 ± 0.14 | 0.35 ± 0.32 |
| pr04 | 6.22 ± 0.52 | 2.45 ± 0.30 | **1.80 ± 0.21** | 1.82 ± 0.42 |
| pr10 | 11.31 ± 0.48 | 5.95 ± 0.40 | 4.62 ± 0.61 | **2.68 ± 0.45** |
| pr14 | 5.19 ± 0.46 | 2.62 ± 0.25 | 2.08 ± 0.47 | **1.17 ± 0.67** |
| pr16 | 6.25 ± 0.58 | 3.91 ± 0.31 | 2.21 ± 0.47 | **2.14 ± 0.97** |
| mean | 6.09 | 3.00 | 2.17 | **1.63** |

Paired comparisons (20 pairs = 5 instances × 4 replicates; negative = first method better):

| comparison | mean rel. diff. | pair wins/losses | instance-level wins/losses (sign test p) |
|---|---|---|---|
| D vs A | −4.14 % | 20/0 | 5/0 (p = 0.0625, the minimum possible with 5 instances) |
| D vs B | −1.31 % | 17/3 | 4/1 (p = 0.38) |
| D vs C | −0.52 % | 11/8 (1 tie) | 3/2 (p = 1.0) |
| C vs A | −3.65 % | 20/0 | 5/0 (p = 0.0625) |
| B vs A | −2.88 % | 20/0 | 5/0 (p = 0.0625) |

* Scaling (fixed 120 s; pr04/pr14; 3–4 reps): A improves only slowly with more workers (pr04: 7.5 → 6.8 → 6.2 % for
  W = 1/4/10); D at W = 1 (2.9 %, 2.1 %) is already better than A at W = 10 (6.2 %, 5.2 %); D at W = 4 vs W = 10 is
  similar on pr04 (1.8 vs 1.8 %) and better at W = 10 on pr14 (2.0 vs 1.2 %).
* Fixed aggregate CPU (~475 worker-CPU-s: W = 10 × 48 s vs W = 4 × 120 s): mixed — A 6.1 vs 6.8 % (pr04), 5.5 vs
  5.3 % (pr14); D 1.9 vs 1.8 % (pr04), 1.5 vs 2.0 % (pr14). No consistent efficiency difference with n = 3.
* Ablation E (crossover only at initialisation, then independent TS): 5.4 % (pr04) and 5.0 % (pr14), close to A
  (6.0 / 5.0 %) and far from D (1.8 / 1.2 %): the benefit comes from **ongoing** exchange, not from the initial
  recombination of diverse seeds.
* Diversity (mean pairwise distance, last checkpoint, 0 = identical, 1 = disjoint): worker-best feasible solutions
  0.75–0.83 for A/B, 0.06–0.36 for C, 0.04–0.27 for D; D's population collapses most (20 % of D's offspring were
  near-duplicates of population members vs 1.6 % for C; median post-TS novelty 0.06–0.08 for D vs 0.16 for C;
  inherited-arc retention after TS ≈ 0.94; offspring better than their better parent in 4–5 % of D tasks).

### Does the evidence support the research question?
* **Better quality than the best of W independent TS workers (A): yes**, consistently (20/20 pairs, all 5
  instances; 3.6–8.6 percentage points of gap). Restart TS (B) closes part of the gap, but D is still better on
  4/5 instances (17/20 pairs).
* **Is the improvement due to exchanging route blocks (crossover)? Not established.** The population framework
  without crossover (C) captures most of the gain; D vs C is inconclusive overall (11/8 pairs, 3/2 instances),
  with a notable D advantage only on the largest 6-day instance pr10 (−1.85 %) and on pr14 (−0.89 %).
* **Useful diversity: not supported.** D *reduces* diversity among workers far below the independent baselines;
  its advantage coincides with intensification (sharing good solutions), not with higher diversity. Diversity
  alone is not evidence of improvement (A is the most diverse and the worst).
* **Scaling:** more workers help all methods modestly; D benefits more than A on pr14 only; fixed-CPU comparison
  inconclusive.
* Limitations: 4 replicates on 5 instances (instance-level tests cannot reach p < 0.06); 120 s runs are far
  shorter than the published reference runs (HGSADC 1–110 min per run), so gaps are not comparable to the
  literature's run lengths; one machine with heterogeneous cores; the shared TS engine was tuned only lightly
  (equal effort for all methods); synchronous GA–TS (optional) was not run.

## 3. Algorithm 2 — batched differentiable optimisation (PyTorch)

### Implemented (`algo2_difopt/`, see its README)
Pattern logits with masked temperature softmax; route-position variables P (no empty column, L = n positions)
with Euclidean projection onto {p ≥ 0, Σp ≤ 1} after every update; clipped service-start variables; stable
softplus-based smooth violations; link, travel (matmul/reductions only), capacity, prefix, temporal (valid big-M),
window, return and discreteness terms exactly as specified, summed per candidate; `travel_time_factor` /
explicit time matrix. **Documented extension:** the Cordeau benchmark's route-duration limit (free departure time
T0, duration term); without a duration limit the model is exactly the specified one. Batched projected Adam
with per-candidate state, learning rates, coefficients and schedules; four initialisation families; decoder (one
complete pattern per customer, per-day maximum-weight assignment guaranteeing coverage, compaction, exact
schedules with waiting); bounded repair (route re-ordering by windows, violation-minimising relocation descent,
tightest-first reinsertion, depth-1 ejection, complete-pattern changes, feasibility-preserving improvement);
validator; randomized-pattern construction and discrete-multistart baselines; asynchronous scheduler (one
device-owning process, slot packing, bounded spawn-pool decode queue, throughput-based admission with
hysteresis, OOM backoff, NVML when available, deadline/checkpoint/watchdog); AutoDL client (dry run only).

### Stage 1 — verified
16/16 tests (`runs/stage1/`): projection KKT (2 000 rows, max violation 5e-15), smooth bound ε·ln2 and
stability, discrete travel equality and zero hard residuals on 7 planted variants (waiting, unused vehicles,
full-length route, tight capacity, competing patterns, duration limit), infeasible instance rejected, float64
gradcheck, decoding coverage, one-day reduction, fixed-pattern day decomposition, CPU/MPS agreement (gradient
rel. diff 2.5e-7), tiny exact enumeration (optimum on 2/3 tiny instances, +1.8 % on the third). CPU smoke
test: `runs/smoke/`.

### Stage 2 — executed (`runs/stage2/`, details in `runs/stage2/summary.md`)
* **Elapsed 1 616 s (27 min) including pilot and one aborted attempt — within the 4-hour limit.** Attempt 1
  was stopped after ~1 min because decoding+repair produced 0 feasible solutions; the shared repair was
  strengthened (also used by the baselines), Stage-1 tests re-run, and the stage resumed on the same clock.
* Device: CPU (throughput-based choice; CPU and MPS within 4 %). Tuning on pr01 → baseline configuration frozen
  (no single change beat it; none of the combinations were therefore formed).
* Held-out pr11: 20/20 trials feasible, mean gap 16–21 % by initialisation family (best single solution 9.7 %);
  random-construction baseline 16.3 %, discrete multistart 6.6 %. Auxiliary pr07 (72 customers): 9/20 feasible,
  gaps 24–36 %; baselines 26.2 % and 12.9 % (5/5 each).
* **0 % of raw decoded solutions were feasible before repair** (0/668); 45.5 % after repair.
* Time-to-target (reference, +1 %, +5 %): never reached (all censored).

### Stage 3 — not executed
Skipped at the user's explicit decision (no AutoDL account, token or spending authorisation used). Only the
dry-run plan exists (`runs/stage3_plan/`), and the AutoDL request fields / GPU ids / image remain unverified.

### Answers to the required questions
* Was the implementation verified? **Yes** (Stage 1, 16/16; all 68 saved Stage-2 solutions also pass the
  independent Algorithm-1 validator).
* Did it find feasible periodic solutions? **Yes, but only through repair**: 0/668 raw decodes were feasible;
  pr11 20/20 trials feasible after repair, pr07 9/20.
* Best tested configuration: the **baseline** (lr 0.05, λ = 10, τ 1→0.05, ε 0.05→0.005, discreteness ramp after
  30 %); weak evidence (3 seeds, one tuning instance).
* Sensitivity to initialisation: moderate; geographic starts best on both held-out instances (pr11 16.1 %,
  pr07 23.7 %), capacity-balanced worst on pr11 (20.9 %); feasibility on pr07 varied 1/5–3/5 by family.
* Time-to-target / fixed budget: targets never reached; feasible solution available by 25 % / 100 % of the
  latency in 12 / 20 of 20 pr11 trials.
* Did asynchronous batching help? **Throughput yes** (CPU 3.4×, MPS 6.3× candidate-steps/s from batch 1 to 32);
  **quality no** (isolated reruns gave identical costs), while per-trial latency rose (≈ 4 s isolated vs ≈ 60 s packed).
* Were the limits respected? Stage 2: yes (27 min ≤ 4 h). Stage 3: not run. Algorithm 1: 3.84 h ≤ 6 h.
* Overall: on these benchmarks the differentiable optimiser plus repair does **not** beat a randomized
  construction with the same repair, and is clearly worse than the discrete multistart baseline.

## 4. Build and execution

```bash
# Algorithm 1
cd algo1_gats && make all && make test
python3 -I tools/campaign.py run --manifest configs/production_manifest.json --campaign-dir campaigns/prod
python3 -I tools/analyze_campaign.py campaigns/prod
# Algorithm 2
cd algo2_difopt && ../.venv/bin/python -m pytest -q tests/
../.venv/bin/python run_stage2.py configs/stage2.json runs/stage2
../.venv/bin/python -m pvrptw_dopt.cli stage3-plan --config configs/stage3.json --out runs/stage3_plan
```
Environment setup: Xcode command-line tools (clang) were present; CMake 4.4.5 installed user-locally with pip;
PyTorch 2.15.0 installed from a checksum-verified wheel from download.pytorch.org (PyPI file host was unreachable).

## 5. Output locations and schemas
* Algorithm 1: `algo1_gats/campaigns/prod/` — `ledger.json` (budget ledger, `pvrptw-campaign-ledger/1`),
  `runs.csv` (one row per run), `campaign_summary.json`, `analysis.json` (`a1-analysis/1`), `banks/`,
  `runs/<id>/{run_config.json, events.jsonl, run_summary.json (pvrptw-run-summary/1), best_solution.json
  (pvrptw-solution/1), validation.json (pvrptw-validation/1)}`. Calibration: `algo1_gats/calib/`; tests:
  `algo1_gats/tests_out/`. Event/field definitions: `algo1_gats/README.md`. (Algorithm 1 `events.jsonl` files are
  not included in the GitHub repository because of their size; see `README.md`.)
* Algorithm 2: `algo2_difopt/runs/stage2/` — `manifest.json`, `runs.csv`, `events.jsonl`, `solutions/*.json`
  (same solution schema), `tuning_summary.json`, `robustness_summary.csv`, `baselines.json`, `stage_status.json`,
  `ATTEMPTS.json`, `summary.md`, `pilot/`. Stage 1: `runs/stage1/`; Stage 3 plan: `runs/stage3_plan/`.

## 6. Left uncertain
* Reference values come from a technical-report PDF (text extraction), not the journal version; newer BKS may exist.
* Instance mapping a/b ↔ pr01–10/pr11–20 is inferred; pr17–pr20 fleet mismatch unresolved (excluded).
* Algorithm 1: short runs (120 s) relative to the literature; small replication; heterogeneous cores; three runs
  with declared minor overlap; whether route-block crossover (rather than the population mechanism) causes the
  improvement remains open (D vs C inconclusive).
* Algorithm 2: results depend heavily on the repair; the duration-limit extension is ours; tuning evidence weak;
  many periodic decodes skipped by the bounded queue; Stage 3 (≥ 100 customers on a rented GPU) not executed.
