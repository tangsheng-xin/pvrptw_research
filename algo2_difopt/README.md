# Algorithm 2 — Batched differentiable optimisation of visiting patterns and daily routes (PVRPTW, PyTorch)

Current round: **only Stage 1 (algorithm validation) is executed**; Stages 2 and 3 are fully configured and
runnable but not run (`run_all.py --only a2_stage2` / `a2_stage3` when wanted).

## Layout

```
algo2_difopt/
  run_all.py            regenerates everything: validate (Stage 1) -> a2_stage2 -> a2_stage3 (dry-run plan)
  requirements.txt
  algorithms/           ONLY algorithm code and dataset preprocessing
    core/               model (losses, projection), optimizer (batched projected Adam, init families), decode/repair,
                        validate (exact evaluation), scheduler (asynchronous batching of trials)
    preprocessing/      instance.py: Cordeau reader -> tensors, synthetic planted instances
  experiments/          workflow only: config.py (load configs), stage2.py (pilot, tuning, held-out, baselines,
                        export), stage3_plan.py (dry run), records.py (result rows), run_experiment.py (entry)
  configs/              a2_stage2.json, a2_stage3.json, shared/a2_solver_base.json          -> configs/README.md
  data/                 experimental results <id>/<id>__* (empty until Stage 2/3 are run)  -> data/README.md
  utils/                paths, io (event log, JSON/CSV), env, gpu_platform (AutoDL client, dry run by default),
                        tests/ (Stage-1 validation; never writes to data/)
```

## Install / run

```bash
cd pvrptw_research
python3 -m venv .venv && .venv/bin/pip install -r algo2_difopt/requirements.txt
cd algo2_difopt
../.venv/bin/python run_all.py --only validate            # Stage 1: algorithm validation (pytest)
../.venv/bin/python utils/tests/run_tests.py --stage2-dryrun   # + dry run of the Stage-2 workflow (temp dir)
../.venv/bin/python run_all.py --only a2_stage2           # Stage 2 (<= 4 h, CPU/MPS)   [not run now]
../.venv/bin/python run_all.py --only a2_stage3           # Stage 3 dry-run plan (no cloud calls)
```

Stage-1 reports: `utils/tests/reports/stage1_report.json` (numerical verification record), `junit.xml`,
`test_report.json`.

## Stage 1 — what is verified (`utils/tests/test_stage1.py`, `test_smoke.py`)

Projection onto {p ≥ 0, Σp ≤ 1} (KKT / variational inequality on 2 000 rows, idempotence); smooth violation
function (sup error ε·ln2, stability at extremes); 7 planted instances (discrete travel equality, zero hard
residuals: waiting, unused vehicles, full route, tight capacity, competing patterns, duration limit); infeasible
instance rejected; float64 gradcheck; decoding coverage; one-day reduction; fixed-pattern day decomposition;
CPU/MPS agreement (if MPS exists); tiny exact enumeration vs optimiser + decoder + repair; shared solver
parameters = algorithm defaults; all 20 benchmark files parse with matching checksums; CPU smoke test of the
whole trial pipeline.

## Model (spec §A) — implementation map

| spec item | code |
|---|---|
| pattern logits α, softmax over allowed patterns with temperature τ_x, y = Σ_k A x | `algorithms/core/model.pattern_probs`, `losses` |
| P_dmli ≥ 0, row sums ≤ 1, L = n positions, no empty column | `algorithms/core/optimizer.Batch` (shape `[B,D,M,n,n]`) |
| projection onto S = {p ≥ 0, Σp ≤ 1} after each update, outside autograd | `algorithms/core/model.project_capped_simplex` |
| T_dml ∈ [0, H_d] (clipped after update) | `Batch.opt_step` |
| s_ε(z)=ε·softplus(z/ε), ψ=s² (stable softplus) | `algorithms/core/model.s_eps`, `algorithms/core/model.psi` |
| link, travel (matmul + reductions, no per-position pair tensor), capacity, prefix, time (valid big-M K_d = H_d + h_max + t_max), windows, return, discreteness | `algorithms/core/model.losses` |
| per-candidate λ / ε / τ / lr, sum of per-candidate losses | `Batch.lam/eps/tau/lr`, `total_loss` |
| `travel_time_factor` κ (t = κc) or explicit time matrix (precedence) | `algorithms/preprocessing/instance.build` |
| **documented extension**: Cordeau route-duration limit D (free departure T0_dm, duration term ψ(T_l + h + t_i0 − T0 − Dur)) | `model.losses()["dur"]`; disabled when the instance has no duration limit (then T0 = 0, exactly the specified model) |

Normalisation: travel / mean depot distance; time quantities / max_d H_d; capacity residuals / Q. All aggregates
are sums as specified. Raw physical residuals (`algorithms/core/model.hard_residuals`) are logged separately.

Optimizer: projected Adam with **per-candidate** step counts, moments and learning rates (`algorithms/core/optimizer.Batch`);
betas shared (not tuned). Schedules (`algorithms/core/optimizer.schedule_values`): τ_x geometric τ0→τ_min, ε geometric
ε0→ε_min, discreteness weights ramp after 30 % warm-up, feasibility/link pressure increases ×5 over the run.

Initialisation families: `random_diffuse`, `random_concentrated` (random pattern logits +3), `geographic`
(neighbour-cohesive patterns + sweep route sketch), `capacity_balanced` (load-balanced patterns + time-ordered
round-robin sketch).

## Decoding / repair / validation (spec §B)

`algorithms/core/decode.decode`: one complete allowed pattern per customer (argmax x_i), per-day maximum-weight assignment of
exactly the selected customers to unique (vehicle, position) slots (`scipy.optimize.linear_sum_assignment`),
compaction, exact schedule with waiting. `decode.repair`: bounded strip/reinsert, complete-pattern changes when
a day cannot absorb a customer, feasibility-preserving relocate/2-opt improvement. `algorithms/core/validate.evaluate`: original
inequalities, tolerance 1e-6 (time, load). Solution files use the same schema as Algorithm 1 and are also
checked with the independent validator `algo1_gats/utils/validator.py`.

## Scheduler (spec §D)

`algorithms/core/scheduler.Scheduler`: one device-owning process; compatible trials (same instance) packed into slots of one
batch; independent admission/removal; bounded CPU decode queue (spawn process pool); throughput-based
admission control with hysteresis and OOM backoff; NVML telemetry when available (never invented on MPS);
admission stops at deadline − reserve; active trials are checkpointed; watchdog hard-terminates.

## Results of Stage 2 (when run)

`data/a2_stage2/a2_stage2__*` — see `data/README.md` for every file and column. Time-to-target uses the
incumbent credit time (completion of the decode/repair job, relative to trial admission); unreached targets are
censored (null hit time + limit).
