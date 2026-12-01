# Algorithm 1 — calibration / pilot records (NOT production; outside the 6-hour production budget)

All pilots used only tuning/development instances (pr03, pr09, pr13, pr08-dev); none of the final evaluation
instances (pr02, pr04, pr10, pr14, pr16) was used before production.

| pilot | directory | setup | outcome / decision |
|---|---|---|---|
| TS engine bug hunt | `calib/ts_engine/` | A, W=1, 10 s, pr08/pr03, 8 engine variants | found and fixed (1) a null 2-opt* move (both tails empty → Δ=0, never tabu → endless cycling) and (2) λ upper bound too low (VD stuck at 0.16 with λ_D at 200×initial) → bound raised to 10⁴×initial. Earlier results in this folder pre-date the fixes. |
| TS tenure | `calib/ts_engine2/` | A, W=1, 10 s, pr03/pr13/pr09 × 2 seeds, tenure factor 7.5 vs 15 | 15 better on pr03 (2/2) and pr13 (2/2), mixed on pr09 → `ts.tenure_factor=15` for the shared engine (all methods). |
| hardware scaling | `calib/hw/` | A on pr09, 20 s, W = 1,2,4,8,10 | aggregate TS iterations/s 5521 / 10731 / 19128 / 26917 / 29993 (W=10: 5.4× W=1; per-worker rate falls from 5.5k to 3.0k it/s); 9.6 cores busy at W=10; coordinator CPU ≤ 0.06 s per run; peak RSS ≈ 3–6 MB per process; shutdown ≤ 0.06 s. W=10 kept (full occupancy of 4P+6E cores, not oversubscribed). |
| method parameters (equal effort) | `calib/methods/` | W=10, 30 s, pr03 & pr09, 1 seed; B: restart no-improvement {1000,2000,4000}; C,D: task iterations {500,1500,4000}; A: none | rule: lowest mean rank over the two instances (ties → default). B → 1000, C → 1500, D → 1500. Coordinator integration ≤ 2.9 s per 30 s run at 500-iteration tasks; worker idle between tasks ≈ 0.5–1.5 ms. |
| thresholds | `calib/methods/*D_task1500*`, `*C_task1500*` | post-TS novelty vs. archive: q10 0.03–0.13, median 0.13–0.22; arc retention median 0.87–0.89 | novelty threshold 0.10 and duplicate ε 0.02 kept (predeclared defaults, consistent with these distributions). |
| robustness | `tests_out/robustness/` | deadline, worker crash, watchdog kill, SIGTERM, unequal task durations, coordinator SIGKILL + log recovery | all pass (see `robustness_results.json`). |
| exact check | `tests_out/exact_tiny/` | 8 tiny instances (6 customers, 3 days; 4 with tight route-duration limits) | solver = exact enumeration optimum on all 8; solutions validated independently. |

Production plan (manifest, estimate, reserve, hardware limits): `calib/PRODUCTION_PLAN.json`.
