# Stage 2 summary (Algorithm 2, published small PVRPTW benchmarks)

* Stage clock: started before the device pilot (`STAGE_START_WALL`); **elapsed 1 616 s (26.9 min) ≤ 4 h** including
  the pilot and an aborted first attempt (`ATTEMPTS.json`: attempt 1 produced 0 feasible solutions in 80 decodes
  and was stopped after ~1 min to strengthen the shared repair; the clock was not reset).
* Device: CPU chosen by the measured-throughput rule (CPU 2 885 vs MPS 2 791 candidate-steps/s at batch 32;
  the two are within 4 %). No MPS CPU-fallback occurred (fallback disabled; no unsupported-op errors). No GPU
  utilisation numbers exist (CPU run; none were invented).
* Instances: tuning pr01 (48 customers), held-out pr11 (48), auxiliary held-out pr07 (72, outside the
  preferred 20–50 range). References: published best-known feasible values (Vidal et al. 2013, CIRRELT-2011-61).
* 81/81 trials completed (39 tuning, 40 held-out, 2 isolation); 20 baseline runs. 68 saved solutions, all
  feasible according to the package validator AND the independent Algorithm-1 validator.

## Tuning (pr01, family random_diffuse, seeds 1–3, 3 000 steps)
One-at-a-time ×{0.25, 4} (lr ×{0.5, 2}) on λ_link, lr, τ_x schedule, ε, discreteness schedule, feasibility scale.
Only the baseline was feasible on all 3 seeds (best costs 3 422 / 3 582 / 3 692; reference 2 909.02). Under the
predeclared rule (success count, then mean cost) no setting beat the baseline, so no combination was formed and
**the baseline configuration was frozen**. Several settings (lr ×2, τ ×0.25, feasibility ×4) produced no feasible
solution on any seed. With 3 seeds and erratic feasibility this ranking is weak evidence.

## Held-out robustness (frozen config; 4 initialisation families × 5 seeds)
| instance | method / family | success | mean cost (sd) | best | mean gap |
|---|---|---|---|---|---|
| pr11 | random diffuse | 5/5 | 2 673 (56) | 2 590 | 17.4 % |
| pr11 | random concentrated | 5/5 | 2 715 (107) | 2 562 | 19.2 % |
| pr11 | geographic | 5/5 | 2 644 (94) | 2 499 | 16.1 % |
| pr11 | capacity balanced | 5/5 | 2 754 (76) | 2 661 | 20.9 % |
| pr11 | baseline: random-pattern construction + repair (60 s) | 5/5 | 2 648 (81) | 2 517 | 16.3 % |
| pr11 | baseline: discrete multistart with pattern moves (60 s) | 5/5 | 2 427 (21) | 2 395 | 6.6 % |
| pr07 | random diffuse | 1/5 | 9 212 | 9 212 | 35.8 % |
| pr07 | random concentrated | 2/5 | 8 554 (420) | 8 257 | 26.1 % |
| pr07 | geographic | 3/5 | 8 393 (77) | 8 323 | 23.7 % |
| pr07 | capacity balanced | 3/5 | 8 610 (180) | 8 442 | 26.9 % |
| pr07 | baseline: random construction (388 s) | 5/5 | 8 560 (162) | 8 385 | 26.2 % |
| pr07 | baseline: discrete multistart (388 s) | 5/5 | 7 660 (98) | 7 539 | 12.9 % |

Baseline budgets equal the median end-to-end solver latency of the frozen trials on that instance.

## Timing
* Time-to-target (reference, +1 %, +5 %): **not reached by any trial** (all 40 held-out observations censored at
  their solver latency: ≈ 60 s on pr11, ≈ 388 s on pr07).
* Fixed budget: feasible solution available by 25 % / 50 % / 100 % of the trial latency in 12 / 12 / 20 of 20
  pr11 trials and 8 / 9 / 9 of 20 pr07 trials.
* Latency split (means, held-out): pr11 — shared-run latency 59.8 s, optimisation share 3.3 s, decode+repair CPU
  1.9 s; pr07 — 378 s, 19.3 s, 32.7 s. Latency is dominated by waiting in the packed batch and the bounded decode
  queue, not by the trial's own computation.
* Isolation vs. shared: the same two trials run alone took 3.7–4.8 s instead of 60.6 s and produced **identical
  costs** (2 720, 2 677), confirming that packing does not change a trial's optimisation.

## Batching
Pilot (pr01): CPU 851 → 2 885 candidate-steps/s from batch 1 to 32 (3.4×), MPS 442 → 2 791 (6.3×); batch 64 does
not help further. In the run, the adaptive admission doubled concurrency 8 → 16 → 32 → 39 as throughput rose
(282 → 1 946 candidate-steps/s). Batching improved **throughput**; it did not change per-trial solution quality
(identical isolated results) and increased per-trial latency.

## Conclusions (evidence-based)
* Implementation verified: Stage-1 tests 16/16 (projection, smooth bounds, discrete travel equality, residuals,
  gradcheck, coverage, one-day reduction, fixed-pattern decomposition, CPU/MPS agreement, tiny exact).
* Feasible periodic solutions: yes on pr11 (20/20) after repair; partially on pr07 (9/20). **0 % of raw decoded
  continuous solutions were feasible before repair** (0/668 decodes); 45.5 % after repair.
* Quality: 16–21 % above the published references on pr11 — no better than random-pattern construction with the
  same repair (16.3 %) and clearly worse than the discrete multistart baseline (6.6 %). On this evidence the
  continuous optimisation does not add value beyond the shared repair/improvement.
* Initialisation sensitivity: moderate; geographic starts were best on both instances (16.1 %, 23.7 %),
  capacity-balanced worst on pr11; success on pr07 ranged from 1/5 (random diffuse) to 3/5.
* Limitations: one tuning instance; 3 tuning seeds; 385 of 1 053 periodic decode requests were skipped by the
  bounded queue (final decodes never); the duration-limit extension is a documented addition; Stage 3 not
  executed (user decision). Logging note: in this run's `events.jsonl`, `incumbent` events have `t` = credit time
  relative to trial admission (use `wall` for ordering); fixed after the run.
