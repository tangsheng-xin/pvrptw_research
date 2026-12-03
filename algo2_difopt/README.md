# Algorithm 2 — Batched differentiable optimisation of visiting patterns and daily routes (PVRPTW, PyTorch)

Status: Stage 1 (algorithm validation) has been run. Stages 2 and 3 are configured and runnable but not run yet
(to be run by a collaborator). Stage 2 runs on the local computer (Windows, macOS or Linux; CPU / CUDA / MPS).
Stage 3 is started on the local computer as well: `run_all.py` rents one GPU through the AutoDL developer API,
runs the experiment there, downloads the results into `data/a2_stage3/` and then powers the instance off.

## Layout

```
algo2_difopt/
  run_all.py            regenerates everything: validate (Stage 1) -> a2_stage2 (local) -> a2_stage3 (rented GPU)
  .env.example          template of the local secrets file .env (AutoDL developer token; .env is never committed)
  requirements.txt
  algorithms/           ONLY algorithm code and dataset preprocessing
    core/               model (losses, projection), optimizer (batched projected Adam, init families), decode/repair,
                        validate (exact evaluation), scheduler (asynchronous batching of trials)
    preprocessing/      instance.py: Cordeau reader -> tensors, synthetic planted instances
  experiments/          workflow only: config.py (load configs), stage2.py (pilot, tuning, held-out, baselines,
                        export), stage3.py (Stage 3 on the GPU machine), stage3_remote.py (local orchestration:
                        create instance, upload, run, download, power off), records.py, run_experiment.py (entry)
  configs/              a2_stage2.json, a2_stage3.json, shared/a2_solver_base.json          -> configs/README.md
  data/                 experimental results <id>/<id>__* (empty until Stage 2/3 are run)  -> data/README.md
  utils/                paths, io (event log, JSON/CSV), env, dotenv (.env reader), gpu_platform (AutoDL API client),
                        remote_host (SSH/SFTP), keep_awake, remote/ (scripts run on the GPU machine),
                        tests/ (verification only; never writes to data/)
```

## Install / run

Python 3.10 or newer (PyTorch >= 2.9). Windows (PowerShell or cmd):

```bat
cd pvrptw_research
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r algo2_difopt\requirements.txt
cd algo2_difopt
..\.venv\Scripts\python run_all.py
```

The default `pip install torch` on Windows is the CPU build; for a local NVIDIA GPU install the CUDA build first
(see pytorch.org, e.g. `--index-url https://download.pytorch.org/whl/cu128`). macOS / Linux: replace
`.venv\Scripts\python` by `.venv/bin/python`.

```bash
python run_all.py                              # Stage 1 -> Stage 2 (<= 4 h, local) -> Stage 3 (rented GPU, <= 6.5 h)
python run_all.py --only validate              # Stage 1: algorithm validation (pytest; writes no data)
python utils/tests/run_tests.py --stage2-dryrun  # + dry run of the Stage-2 workflow (temp dir)
python run_all.py --only a2_stage2             # Stage 2 only
python run_all.py --only a2_stage3 --dry-run   # Stage 3: print the planned API calls (no network)
python run_all.py --only a2_stage3             # Stage 3 only (needs the Stage-2 result and .env)
python run_all.py --only a2_stage3 --recover   # after an interruption: download data + power off the instance
```

## Stage 3 on a rented GPU (AutoDL)

1. Token: on the first run `run_all.py` creates `algo2_difopt/.env` from `.env.example`. Fill in
   `AUTODL_TOKEN=` (AutoDL console -> 账号 -> 设置 -> 开发者Token; the Pro API needs a verified account) and set
   `AUTODL_AUTHORISE_SPENDING=yes`. `.env` is ignored by git; never commit or share it.
2. Check `configs/a2_stage3.json -> platform` (GPU `gpu_spec_uuid`, `image_uuid`, `cuda_v_from`, `max_rental_hours`,
   values marked VERIFY) against the AutoDL console.
3. `python run_all.py --only a2_stage3` (or the full pipeline). The workflow (`experiments/stage3_remote.py`):
   creates one pay-as-you-go instance -> waits for `running` -> SSH (paramiko, password from the API) -> uploads
   code, instances and the Stage-2 frozen configuration -> creates a Python env and installs PyTorch
   (`utils/remote/setup_env.sh`), checks the GPU -> runs `experiments/stage3.py` as a detached job -> polls it ->
   **downloads `data/a2_stage3/` and the remote logs (SHA-256 verified) before power off** (the AutoDL docs do
   not say whether files can be downloaded from a powered-off instance) -> `power_off` -> waits until the status
   reports off. Download and power off also run after errors or Ctrl+C.
4. Spending limits: the run is capped at `max_rental_hours` after creation (the experiment is stopped at
   cap - `download_reserve_min`); an on-instance watchdog (`utils/remote/watchdog.py`) powers the instance off
   at the cap if the local computer is gone (it uses an uploaded copy of the token, readable only by root and
   deleted before power off; disable with `remote_watchdog: false`). The local computer is kept awake meanwhile.
   A powered-off Pro instance keeps its disk (small daily storage fee) and is released by AutoDL after 60 days;
   `release_after_download: true` releases it right after a verified download.
5. If the run is interrupted (crash, lost network): `python run_all.py --only a2_stage3 --recover` downloads
   the data of the recorded instance and powers it off (`--power-on` if it is already off and its data are still
   needed). A new Stage-3 run refuses to start while a recorded instance is not confirmed off.

Not verifiable without an account (2026-12-03): AutoDL status names other than `running` (off is expected to be
`shutdown`), price units, network/mirror speed on the instance; the workflow logs these instead of assuming them.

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
