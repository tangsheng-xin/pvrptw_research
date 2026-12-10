# Algorithm 2 — Batched differentiable optimisation of visiting patterns and daily routes (PVRPTW, PyTorch)

## Install / run

```bash
cd pvrptw_research
python3 -m venv .venv && .venv/bin/pip install -r algo2_difopt/requirements.txt
cd algo2_difopt
../.venv/bin/python -m pytest -q tests/                     # Stage 1 (CPU; MPS agreement if available)
../.venv/bin/python -m pvrptw_dopt.cli smoke --out runs/smoke                      # CPU smoke test, no cloud
../.venv/bin/python -m pvrptw_dopt.cli pilot --out runs/pilot --instance pr01      # device / batching pilot
../.venv/bin/python -m pvrptw_dopt.cli stage2 --config configs/stage2.json --out runs/stage2
../.venv/bin/python -m pvrptw_dopt.cli stage3-plan --config configs/stage3.json --out runs/stage3_plan  # AutoDL dry run
```

## Model (spec §A) — implementation map

| spec item | code |
|---|---|
| pattern logits α, softmax over allowed patterns with temperature τ_x, y = Σ_k A x | `model.pattern_probs`, `losses` |
| P_dmli ≥ 0, row sums ≤ 1, L = n positions, no empty column | `optimizer.Batch` (shape `[B,D,M,n,n]`) |
| projection onto S = {p ≥ 0, Σp ≤ 1} after each update, outside autograd | `model.project_capped_simplex` |
| T_dml ∈ [0, H_d] (clipped after update) | `Batch.opt_step` |
| s_ε(z)=ε·softplus(z/ε), ψ=s² (stable softplus) | `model.s_eps`, `model.psi` |
| link, travel (matmul + reductions, no per-position pair tensor), capacity, prefix, time (valid big-M K_d = H_d + h_max + t_max), windows, return, discreteness | `model.losses` |
| per-candidate λ / ε / τ / lr, sum of per-candidate losses | `Batch.lam/eps/tau/lr`, `total_loss` |
| `travel_time_factor` κ (t = κc) or explicit time matrix (precedence) | `instance.build` |
| **documented extension**: Cordeau route-duration limit D (free departure T0_dm, duration term ψ(T_l + h + t_i0 − T0 − Dur)) | `losses()["dur"]`; disabled when the instance has no duration limit (then T0 = 0, exactly the specified model) |

Normalisation: travel / mean depot distance; time quantities / max_d H_d; capacity residuals / Q. All aggregates
are sums as specified. Raw physical residuals (`model.hard_residuals`) are logged separately.

Optimizer: projected Adam with **per-candidate** step counts, moments and learning rates (`optimizer.Batch`);
betas shared (not tuned). Schedules (`optimizer.schedule_values`): τ_x geometric τ0→τ_min, ε geometric
ε0→ε_min, discreteness weights ramp after 30 % warm-up, feasibility/link pressure increases ×5 over the run.

Initialisation families: `random_diffuse`, `random_concentrated` (random pattern logits +3), `geographic`
(neighbour-cohesive patterns + sweep route sketch), `capacity_balanced` (load-balanced patterns + time-ordered
round-robin sketch).

## Decoding / repair / validation (spec §B)

`decode.decode`: one complete allowed pattern per customer (argmax x_i), per-day maximum-weight assignment of
exactly the selected customers to unique (vehicle, position) slots (`scipy.optimize.linear_sum_assignment`),
compaction, exact schedule with waiting. `decode.repair`: bounded strip/reinsert, complete-pattern changes when
a day cannot absorb a customer, feasibility-preserving relocate/2-opt improvement. `validate.evaluate`: original
inequalities, tolerance 1e-6 (time, load). Solution files use the same schema as Algorithm 1 and are also
checked with the independent validator `algo1_gats/tools/validate_solution.py`.

## Scheduler (spec §D)

`scheduler.Scheduler`: one device-owning process; compatible trials (same instance) packed into slots of one
batch; independent admission/removal; bounded CPU decode queue (spawn process pool); throughput-based
admission control with hysteresis and OOM backoff; NVML telemetry when available (never invented on MPS);
admission stops at deadline − reserve; active trials are checkpointed; watchdog hard-terminates.

## Artifacts (spec §F)

`runs/<stage>/manifest.json`, `runs.csv`, `events.jsonl`, `solutions/*.json`, `tuning_summary.json`,
`robustness_summary.csv`, `baselines.json`, `stage_status.json`, `summary.md`. Time-to-target uses the
incumbent credit time (completion of the decode/repair job, relative to trial admission); unreached targets
are censored (null hit time + limit).
