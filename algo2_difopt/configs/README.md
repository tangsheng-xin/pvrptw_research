# Algorithm 2 — configuration files

One configuration per experiment, `configs/<experiment_id>.json`; results go to `data/<experiment_id>/`.
Keys starting with `_` are comments. `experiment_id` must equal the file name. Naming rule: `a2_<stage>.json`.

| file | kind | status |
|---|---|---|
| `shared/a2_solver_base.json` | shared | optimiser hyper-parameters (equal to `algorithms/core/optimizer.BASE_CONFIG`; checked by a Stage-1 test) |
| `a2_stage2.json` | experiment | Stage 2 on small published instances — **not run in the current round** |
| `a2_stage3.json` | plan | Stage 3 on a rented GPU — **not run**; only a dry-run plan can be produced |

Stage 1 (algorithm validation) has no configuration: it is the test suite in `utils/tests/` (test parameters are
part of the tests).

## Keys shared by all configurations

| key | meaning |
|---|---|
| `experiment_id`, `kind`, `title`, `question` | identity (`kind`: `experiment` or `plan`) and research question |
| `solver_base` | shared solver parameters (relative to `configs/`) |
| `solver_overrides` | solver parameters changed for this experiment (keys of the solver base) |
| `device` | `auto` (highest measured throughput in the device pilot), `cpu`, `mps` or `cuda` |
| `stage_deadline_h` | one hard wall-clock limit for the whole stage (setup and pilot included) |

## Stage 2 (`a2_stage2.json`)

| key | value | meaning |
|---|---|---|
| `dev_instances` | pr01 | tuning / development instance |
| `heldout_instances`, `aux_heldout` | pr11 / pr07 | held-out instance (48 customers) and auxiliary held-out instance (72 customers, outside the preferred range) |
| `tuning_family` | random_diffuse | initialisation family used for tuning |
| `seeds_tuning`, `seeds_final` | 1–3 / 1–5 | seeds of tuning trials / held-out trials |
| `max_seconds_per_trial` | 600 | cap per trial |
| `sweep` | {param: [low, high]} | individual sensitivity: each solver multiplier set to each value with the others at the base (`link_mult`, `lr_mult`, `tau_mult`, `eps_mult`, `disc_mult`, `feas_scale`) |
| `caps_min` | setup 30, individual 110, combination 35, heldout 45, final 20 | phase caps (minutes) inside the stage deadline |
| `isolation_cap_min` | 8 | cap of the isolation (batch of one) timing subset |
| `combination_min_remaining_s` | 600 | combinations are evaluated only if this much time remains |
| `hard_deadline_margin_s` | 60 | scheduler watchdog hard deadline = stage deadline − margin |
| `baseline_default_budget_s` | 60 | baseline budget when no solver latency was measured |
| `baseline_deadline_margin_s` | 30 | baselines are skipped if they would end later than deadline − reserve − margin |
| `reserve_s` | 120 | admission stops at deadline − reserve |
| `cpu_workers`, `decode_queue` | 6, 12 | decode/repair process pool and its bounded queue |
| `max_batch`, `init_concurrency` | 48, 8 | maximum slots per batch; initial concurrency target |
| `repair_seconds` | 10 | repair time per decode job |
| `pilot_batch_sizes`, `pilot_steps` | [1…64], 30 | device/batching pilot |
| `trajectory_fracs` | 0.1 … 1.0 | fractions of each trial's latency at which the best cost is reported (`__trajectory.csv`) |
| `solver_overrides` | steps 3000, decode_every 250 | optimisation steps per trial and decode interval |

Selection rule (fixed in the workflow): rank configurations by (feasible seeds desc, mean best cost asc) on the
development instance; combine individually improving settings (top-2, top-3, all) and evaluate them; freeze the
best observed configuration before the held-out runs.

## Stage 3 (`a2_stage3.json`)

`instances` (≥ 100 customers: pr03, pr13, pr08, pr04), `frozen_config_from` (= `a2_stage2`, its tuning result),
`seeds`, `init_families`, `allocation_min` (minutes for setup/pilot, experiments, recovery, export/shutdown),
`assumed_price_cny_per_hour` (null until read from the live price list), `max_rental_hours`.

## Solver parameters (`shared/a2_solver_base.json`)

| key | value | meaning |
|---|---|---|
| `lr`, `lr_mult` | 0.05, 1 | Adam learning rate and its multiplier |
| `beta1`, `beta2`, `adam_eps` | 0.9, 0.999, 1e-8 | Adam constants (not tuned) |
| `lam_link`, `lam_cap`, `lam_prefix`, `lam_time`, `lam_window`, `lam_ret`, `lam_dur` | 10 each | weights of the link, capacity, prefix, temporal, window, return and duration terms |
| `lam_pdisc_max`, `lam_rdisc_max`, `disc_warmup_frac` | 2, 2, 0.3 | final weights of pattern / route discreteness terms, ramped after 30 % of the run |
| `tau0`, `tau_min`, `tau_mult` | 1, 0.05, 1 | pattern softmax temperature schedule (geometric) |
| `eps0`, `eps_min`, `eps_mult` | 0.05, 0.005, 1 | smoothing ε of the violation function (geometric) |
| `feas_scale`, `link_mult`, `disc_mult` | 1 each | multipliers of feasibility pressure (×5 over the run), link term, discreteness terms |
| `steps`, `decode_every` | 1500, 100 | optimisation steps per trial; steps between decode/repair jobs |
