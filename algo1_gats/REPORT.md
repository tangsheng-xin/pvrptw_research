# Algorithm 1 — results of the restructured experiment programme (run 2026-12-02/03)

All numbers below are read from `data/<id>/<id>__summary.csv|json`, `__runs.csv` and
`data/a1_analysis_worker_selection/a1_analysis_worker_selection__decision.json`; nothing was edited by hand.
`gap` = (best feasible cost − published best-known value) / published value × 100 (references in
`../benchmarks/references/`). "W/L" counts paired blocks (same instance, replicate, seed bank and seed) in which the
first setting was better / worse; `p` is the two-sided sign test on those pairs.

## Execution

* One uninterrupted `python3 -I run_all.py` (build → tests → all stages), 6.17 h wall clock, Apple M5
  (10 physical cores: 4 performance + 6 efficiency), macOS, no interruption, no retried run.
* 189 solver runs: tenure 12, hardware 5, method parameters 20, worker scaling 36, fixed budget 36, main 80.
  Every run ended with a feasible solution that the independent validator (`utils/validator.py`) accepted; a
  second, separate re-validation of all 189 `best_solution.json` files after the run found 0 errors and
  |recomputed − reported cost| ≤ 5·10⁻⁸.
* The C++ unit/property tests, exact enumeration on tiny instances, robustness tests and the end-to-end pipeline
  test all passed before the first experiment started (`utils/tests/reports/`).

## 1. Calibrations (tuning instances, frozen decisions re-checked)

| calibration | setting | result | agrees with `a1_solver_base.json` |
|---|---|---|---|
| `a1_calib_tenure` (pr03/pr13/pr09, A, W=1, 10 s, 2 seeds) | tenure factor 7.5 vs 15 | 15 better on all three instances (mean gap 7.06/4.92/11.33 % vs 8.02/6.90/11.69 %) | yes (15) |
| `a1_calib_hardware` (pr09, A, 20 s) | W = 1, 2, 4, 8, 10 | throughput 5 390 → 29 335 it/s (×5.4 at W=10; efficiency cores are slower), `cores_busy` 9.44 at W=10; gap 10.93 → 7.80 % | — (descriptive) |
| `a1_calib_method_params` (pr03/pr09, W=10, 30 s, 1 seed) | B: restart after 1000/2000/4000 non-improving iterations | ranks tie 1000 = 2000 (mean rank 1.5 each; 1000 wins pr09, 2000 wins pr03); the tie rule picks the variant marked default (2000) | **no** — base keeps 1000 |
| | C: task length 500/1500/4000 | 1500 best (mean rank 1) | yes (1500) |
| | D: task length 500/1500/4000 | three-way tie (mean rank 2 each) → default 1500 | yes (1500) |

The B disagreement is a tie with one seed per instance, i.e. the re-run does not distinguish 1000 from 2000. As
instructed ("other experiments unchanged"), the solver base was **not** changed; B in all experiments below uses
1000. If B should use the re-run's tie-break instead, `restart.noimp_iters` in `configs/shared/a1_solver_base.json`
would have to change and the scaling, fixed-budget and main experiments would have to be rerun with `--fresh`.

## 2. Worker scaling (`a1_exp_worker_scaling`: pr04, pr14; A, D; 120 s; 3 paired replicates)

Mean gap % (sd over 3 replicates):

| instance / method | W = 10 | W = 15 | W = 20 |
|---|---|---|---|
| pr04 / A | 6.02 (0.42) | 6.03 (0.25) | 6.03 (0.25) |
| pr04 / D | 1.62 (0.45) | 1.60 (0.57) | 1.79 (0.92) |
| pr14 / A | 5.00 (0.31) | 5.35 (0.53) | 5.44 (0.66) |
| pr14 / D | 0.96 (0.19) | 1.58 (0.67) | 1.18 (0.83) |

Pairs, all methods: 15 vs 10 mean +0.235 %, W/L 3/8, p = 0.23; 20 vs 10 +0.206 %, 3/8, p = 0.23; 20 vs 15 −0.026 %,
3/4, p = 1. More workers did not help at a fixed wall-clock limit. `cores_busy` stayed at 9.5–9.7 for every W:
with 10 physical cores, W = 15 and 20 time-share the same CPU, so each worker gets less CPU. (For A, W = 15 and
W = 20 give identical costs in every replicate: A's workers are deterministic independent searches, and the worker
that finds the best solution exists in both settings — it only reaches it later at W = 20.)

## 3. Fixed computing budget (`a1_exp_fixed_budget`: W × time = 960 worker-seconds)

| instance / method | W = 10 × 96 s | W = 15 × 64 s | W = 20 × 48 s |
|---|---|---|---|
| pr04 / A | 6.08 | 6.03 | 6.28 |
| pr04 / D | 1.77 | 1.62 | 1.76 |
| pr14 / A | 5.11 | 5.47 | 5.53 |
| pr14 / D | 1.44 | 1.13 | 1.78 |

Pairs, all methods: 15 vs 10 −0.040 %, W/L 5/4, p = 1; 20 vs 10 +0.228 %, 3/9, p = 0.15; 20 vs 15 +0.269 %, 1/11,
**p = 0.006**. W = 20 is clearly worst; W = 15 and W = 10 are indistinguishable. On this machine the budget is
nominal only: W = 15 × 64 s receives about 2/3 of the CPU time of W = 10 × 96 s (both use ≈ 9.6 cores), so W = 15
matching W = 10 with less CPU is a hint that more, shorter workers could pay off on hardware with ≥ 15 cores — not
tested here.

## 4. Choice of W (`a1_analysis_worker_selection`)

Rule (config): rank W within every (source, instance, method) cell by mean gap; an instance prefers the lowest
mean rank; if instances disagree, the largest instance decides; ties → fewer workers.

* pr04 prefers W = 15 (mean ranks 10: 2.00, 15: 1.38, 20: 2.63); pr14 prefers W = 10 (1.25, 2.00, 2.75).
* pr04 and pr14 have identical size (n = 192, 384 visits, t = 4), so their cells are pooled:
  10: 1.625, 15: 1.6875, 20: 2.6875 → **W = 10**. The margin over W = 15 is small; W = 20 is clearly worse.

## 5. Main experiment (`a1_exp_main`: pr02, pr04, pr10, pr14, pr16; A–D; W = 10; 180 s; 4 paired replicates)

Mean gap % (sd), 4 runs per cell:

| instance | A | B | C | D |
|---|---|---|---|---|
| pr02 | 1.37 (0.23) | **0.04** (0.02) | 0.06 (0.09) | 0.37 (0.37) |
| pr04 | 6.21 (0.51) | 2.10 (0.13) | 1.32 (0.43) | **1.28** (0.20) |
| pr10 | 11.22 (0.53) | 5.65 (0.67) | 4.41 (0.26) | **3.10** (0.88) |
| pr14 | 5.14 (0.47) | 2.25 (0.21) | 1.31 (1.14) | **1.06** (0.34) |
| pr16 | 6.18 (0.59) | 3.52 (0.11) | 1.89 (0.49) | **1.35** (0.22) |
| mean | 6.02 | 2.71 | 1.80 | **1.43** |

Paired comparisons (20 blocks each):

| comparison | mean difference | W/L | p |
|---|---|---|---|
| D vs A | −4.27 % | 20/0 | < 0.001 |
| C vs A | −3.94 % | 20/0 | < 0.001 |
| B vs A | −3.09 % | 20/0 | < 0.001 |
| D vs B | −1.23 % | 17/3 | 0.003 |
| C vs B | −0.88 % | 17/3 | 0.003 |
| D vs C | −0.35 % | 12/8 | 0.50 |

Per instance, D − C (W/L): pr02 +0.31 (1/3), pr04 −0.04 (2/2), pr10 −1.31 (4/0), pr14 −0.25 (2/2),
pr16 −0.55 (3/1).

Mean gap over time (pooled over instances, `__summary_trajectory.csv`):

| t (s) | 10 | 30 | 60 | 90 | 120 | 180 |
|---|---|---|---|---|---|---|
| A | 7.17 | 6.58 | 6.25 | 6.15 | 6.07 | 6.02 |
| B | 5.66 | 4.48 | 3.58 | 3.19 | 2.98 | 2.71 |
| C | 4.50 | 3.17 | 2.48 | 2.25 | 2.03 | 1.80 |
| D | 4.64 | 2.94 | 1.91 | 1.59 | 1.52 | 1.43 |

Findings:

* A population with a shared coordinator (C) and a restart strategy (B) both beat independent tabu search (A) in
  every one of the 20 blocks. The population (C) beats restarts (B) in 17/20 blocks.
* Route-block crossover (D) has the lowest mean gap on the four large instances and overall, but its advantage
  over the population without crossover (C) is **not significant** at 180 s (12/8, p = 0.50). It is consistent only
  on pr10 (the largest, 4/0) and appears on pr16 (3/1); on the smallest instance pr02, C and B are better.
* D's lead over C is largest at 60–90 s (≈ 0.6 points) and shrinks afterwards: D finds its final best earlier
  (mean discovery at 128 s vs 144 s for C) and improves little after 90 s, while C keeps improving. Extending the
  run from the former 120 s to 180 s therefore narrowed the D–C gap (0.51 → 0.37 points pooled).
* Best solutions found: pr02 5026.568 (equal to the published 5026.57 at its precision), pr04 +0.70 %,
  pr10 +2.12 %, pr14 +0.49 %, pr16 +1.01 % above the published best-known values.

## Caveats

* **Cores**: W = 15 and W = 20 exceed the 10 physical cores; conclusions about more workers hold for this machine,
  not for W on dedicated cores. The 4 + 6 performance/efficiency-core mix also makes workers unequal in speed.
* **Background load**: the 1-minute load average at run start was ≈ 20–30 in the main experiment (recorded per run
  in `load_avg_1m_start`); `cores_busy` stayed at 9.7–9.8, so the solver's CPU share was not materially reduced.
* **Sample size**: 3–4 replicates per cell; the calibrations use 1–2 seeds. Differences below ≈ 0.3 points
  (e.g. W = 10 vs 15, D vs C on pr04/pr14) are within the replicate spread.
* **B parameter**: see section 1 (re-run tie; base unchanged at 1000).

## Algorithm 2 (for completeness)

Only Stage 1 (validation) was run, as instructed: `algo2_difopt/run_all.py --only validate` → 19/19 tests
passed (18 Stage-1 tests: projection KKT, smoothing error bounds, 7 planted instances with exact costs, infeasible
example, gradient check, decoding coverage, one-day reduction, fixed-pattern decomposition, CPU/MPS agreement,
tiny exact instances, solver-base consistency, parsing of all benchmark instances; plus the CPU smoke test).
Additionally the Stage-2 workflow dry run in a temporary directory passed (20/20 with it). Reports:
`../algo2_difopt/utils/tests/reports/`. Stages 2 and 3 were not run; `algo2_difopt/data/` contains no results.
