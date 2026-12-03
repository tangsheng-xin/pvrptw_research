# Algorithm 1 — configuration files

Every experiment has exactly one configuration file `configs/<experiment_id>.json`; its results are written to
`data/<experiment_id>/<experiment_id>__*` (see `data/README.md`). Values live only here — the code in
`experiments/` contains the workflow but no parameter values. Keys starting with `_` are comments and are ignored.

## Files

| file | kind | purpose |
|---|---|---|
| `shared/a1_solver_base.json` | shared | algorithm parameters of the solver, identical for every experiment and method (A–D) |
| `shared/a1_instances.json` | shared | instance table: file, checksum, size statistics, published reference value (**generated** by `algorithms/preprocessing/instance_table.py`, do not edit) |
| `a1_calib_tenure.json` | calibration | tabu tenure factor 7.5 vs 15 (tuning instances) |
| `a1_calib_hardware.json` | calibration | TS throughput vs number of worker processes |
| `a1_calib_method_params.json` | calibration | restart threshold of B, task length of C/D |
| `a1_exp_worker_scaling.json` | experiment | W = 10/15/20 at a fixed 120 s wall-clock limit |
| `a1_exp_fixed_budget.json` | experiment | W = 10/15/20 at a fixed budget W × time = 960 worker-seconds |
| `a1_analysis_worker_selection.json` | analysis | chooses W for the main experiment from the two experiments above |
| `a1_exp_main.json` | experiment | methods A–D on the 5 final instances, 180 s per run, W from the selection |

**Naming rule.** `a1_<kind>_<name>.json` with kind ∈ {`calib`, `exp`, `analysis`}; `experiment_id` inside the file
must equal the file name without `.json` (checked). Run order: `run_all.py`.

Methods: **A** independent tabu search (one long TS per worker), **B** independent restart TS, **C** asynchronous
population without crossover, **D** asynchronous route-block GA–TS (the proposed method). (The former ablation
method E and its experiment were removed.)

Instances: tuning instances pr03, pr09, pr13 (calibration only), development instance pr08 (tests only), final
instances pr02, pr04, pr10, pr14, pr16 (never used for tuning).

## 1. Keys shared by all experiment and calibration configurations (`kind` = `experiment` / `calibration`)

| key | type | meaning |
|---|---|---|
| `experiment_id` | string | = file name; prefix of every data file of this experiment |
| `kind` | string | `experiment`, `calibration` or `analysis` |
| `title`, `question` | string | short description / research question answered |
| `solver_base` | path | shared solver parameters (relative to `configs/`) |
| `instance_table` | path | shared instance table (relative to `configs/`) |
| `instances` | list | instance names (keys of the instance table) |
| `methods` | list | subset of `A`, `B`, `C`, `D` |
| `workers` | list of int, or reference | numbers of worker processes W. A reference `{"from_analysis": "<analysis id>", "key": "selected_workers"}` reads the value from `data/<analysis id>/<analysis id>__decision.json` |
| `time_limit_s` | number or null | wall-clock search limit per run (s). Exactly one of `time_limit_s` / `worker_seconds_budget` is set |
| `worker_seconds_budget` | number or null | fixed computing budget: time limit = budget / W (s) |
| `replicates` | list of int | replicate ids r; the RNG seed of a run is r |
| `bank_seed` | `"replicate"` or int | seed of the initial seed bank: the replicate id (paired design) or a fixed value |
| `variants` | list | parameter variants; each `{label, default, methods, solver_overrides}`: `methods` = null (all methods) or the methods the variant applies to; `default` marks the predeclared default (tie-break in calibrations) |
| `solver_overrides` | object | solver parameters changed for every run of this experiment (same keys as the solver base) |
| `run_order_seed` | int | seed of the random run order inside each block |
| `budget_s` | number | hard wall-clock budget of the whole experiment (s); deadline = start + budget |
| `reserve_s` | number | a block is started only if its estimate ends before deadline − reserve |
| `watchdog_margin_s` | number | external watchdog kills a run after time limit + margin |
| `est_overhead_s`, `est_bank_s` | number | per-run overhead / per-bank generation estimate used for planning |
| `trajectory_checkpoints_s` | list | time points (s) at which the best cost of every run is reported (`__trajectory.csv`); points ≥ the time limit are replaced by the time limit |
| `analysis.metric` | string | `gap_pct` (gap to the reference, %) or `best_cost` |
| `analysis.group_by` | list | grouping of the summary tables (`instance`, `method`, `workers`, `variant`, …) |
| `analysis.paired` | list | paired comparisons: `factor` (compared design variable), `levels` (pairs [a, b], reported as a vs b), `match_on` (keys identifying a pair: same instance / replicate ⇒ same bank and seed), `stratify_by` (also reported separately per value; `"all"` = pooled) |
| `analysis.variant_selection` | object or null | calibration decision: `per` (groups, e.g. method), `rank_within` (cells, e.g. instance), `metric`, `rule` = `lowest_mean_rank`, `tie_break` = `default_variant` |

Design expansion: blocks = (replicate, instance) in replicate-major order; each block contains every
(method, variant, W) combination once in a seeded random order; all runs of a block share the seed bank and the
seed. Run id: `<instance>_r<replicate>_<method>_W<workers>_T<time limit>[_<variant>]`.

### Values specific to individual experiments

| experiment | instances | methods | W | time | replicates | special |
|---|---|---|---|---|---|---|
| `a1_calib_tenure` | pr03, pr13, pr09 | A | 1 | 10 s | 1, 2 (bank seed fixed 1) | variants `ten7.5` (default) / `ten15` override `ts.tenure_factor`; `snapshot_interval` 10 |
| `a1_calib_hardware` | pr09 | A | 1, 2, 4, 8, 10 | 20 s | 1 | throughput only (no selection) |
| `a1_calib_method_params` | pr03, pr09 | A–D | 10 | 30 s | 1 | variants: B `restart.noimp_iters` ∈ {1000, 2000*, 4000}; C/D `ts.task_iters` ∈ {500, 1500*, 4000} (* = default) |
| `a1_exp_worker_scaling` | pr04, pr14 | A, D | 10, 15, 20 | 120 s | 1, 2, 3 | paired W comparisons 15 vs 10, 20 vs 10, 20 vs 15 per method |
| `a1_exp_fixed_budget` | pr04, pr14 | A, D | 10, 15, 20 | 960/W = 96, 64, 48 s | 1, 2, 3 | `time_limit_s` null, `worker_seconds_budget` 960 |
| `a1_exp_main` | pr02, pr04, pr10, pr14, pr16 | A–D | from selection | 180 s | 1–4 | paired method comparisons D–A, D–B, D–C, C–A, B–A, C–B |

Note on W > number of cores: this machine has 10 physical cores (4 performance + 6 efficiency). With W = 15 or
20 worker processes share cores, so at a fixed wall-clock limit the total CPU time does not grow beyond ~10
cores × time; the `cores_busy` / `ts_it_per_s` columns of the results make this visible.

## 2. Keys of the analysis configuration (`a1_analysis_worker_selection.json`)

| key | meaning |
|---|---|
| `sources` | experiment ids whose `__runs.csv` are used (`a1_exp_worker_scaling`, `a1_exp_fixed_budget`) |
| `methods`, `workers` | methods and candidate worker counts considered (same meaning as above) |
| `metric` | quantity ranked (`gap_pct`; lower is better) |
| `instance_size_keys` | instance-table columns defining "larger" (compared lexicographically: `n`, then `total_visits`, then `t`) |
| `tie_break` | `fewer_workers` (cheaper) or `more_workers` |

Rule: rank W inside every (source, instance, method) cell by the mean metric (ties share ranks); an instance
prefers the W with the lowest mean rank over its cells; if instances disagree, the preferred W of the largest
instance wins (instances tied in size are pooled). pr04 and pr14 have the same size (192 customers, 384 visits,
4 days), so if they disagree their cells are pooled.

## 3. Solver parameters (`shared/a1_solver_base.json`, also usable in any `solver_overrides`)

Nested objects are flattened with `.` by the solver (`{"ts": {"task_iters": 1500}}` ≡ `ts.task_iters`).
Run-identity keys (`method`, `workers`, `time_limit`, `seed`, `bank_seed`, `bank_file`, `out_dir`, `run_id`,
`campaign_id`, `deadline_unix`, `reference_value`, `reference_category`) are set by `experiments/` per run and
are rejected in configuration files. `debug.*` keys exist only for the robustness tests.

| key | value | meaning |
|---|---|---|
| `bank_size` | 48 | candidate solutions constructed for the seed bank (4 pattern × 4 route policies, repeated) |
| `n_seeds` | 20 | seeds kept in the bank (farthest-first selection on the 3-component solution distance) |
| `bank_quality_keep` | 0.75 | fraction of best bank candidates kept before diversity selection |
| `bank_repair_iters` | 150 | TS iterations of the identical short repair applied to every bank candidate |
| `shutdown_grace` | 3 | seconds the coordinator waits for cooperative worker shutdown before killing |
| `snapshot_interval` | 12 | seconds between diversity checkpoints (logging only) |
| `penalty_sample_interval` | 2 | seconds between penalty/violation samples per worker (logging only) |
| `full_solution_rate` | 0.25 | minimum seconds between full-solution transmissions of worker improvements |
| `targets_rel` | 0, 0.01, 0.02, 0.05, 0.1 | time-to-target levels relative to the reference value |
| `ts.granular_k` | 12 | correlated neighbours per customer (granular neighbourhoods) |
| `ts.sample_fraction` / `ts.min_sample` | 0.25 / 40 | fraction (and minimum number) of visits sampled per TS iteration |
| `ts.tenure_factor` / `ts.tenure_spread` | 15 / 0.5 | tabu tenure = factor · log10(n), randomized ± spread |
| `ts.pattern_move_prob` | 0.03 | probability of evaluating coordinated pattern-change moves |
| `ts.adapt_interval` | 50 | iterations between penalty adaptations |
| `ts.target_feasible`, `ts.dead_band` | 0.5, 0.1 | target fraction of satisfied constraints and dead band of the adaptation |
| `ts.pen_inc`, `ts.pen_dec` | 1.25, 0.85 | multiplicative penalty increase / decrease |
| `ts.pen_min_factor`, `ts.pen_max_factor` | 0.05, 10000 | penalty bounds relative to the initial penalty |
| `ts.extra_routes` | 1 | empty route slots per day beyond the fleet size m (fleet excess is penalised) |
| `ts.task_iters` | 1500 | TS iterations of one offspring task (C, D) |
| `ts.div_lambda` | 0.015 | Cordeau-style frequency diversification weight |
| `restart.noimp_iters` | 1000 | B: non-improving iterations before a restart |
| `restart.perturb_prob` | 0.7 | B: probability that a restart perturbs the best solution (else a bank seed) |
| `perturb.strength` | 0.15 | fraction of visits moved by a perturbation (B restarts, C mutation) |
| `pop.size`, `pop.n_elite`, `pop.n_close` | 20, 4, 3 | population size, protected elites, neighbours in the diversity contribution |
| `pop.dup_eps` | 0.02 | distance below which a returned solution is a duplicate |
| `pop.infeasible_cap` | 10 | size of the bounded infeasible pool |
| `pop.p2_candidates`, `pop.p2_dist_weight` | 4, 1.0 | second-parent candidates and weight of distance vs quality |
| `pop.active_separation` | false | avoid parents currently in use by another worker |
| `xo.p_day` | 0.5 | probability of day crossover (else neighbourhood crossover) |
| `xo.region_min_frac`, `xo.region_max_frac` | 0.2, 0.5 | spatial region size of the neighbourhood crossover (fraction of customers) |
| `xo.day_bias` | 2.0 | bias toward days of the parent with lower cost per visit |
| `xo.whole_route_frac` | 0.7 | inherit the whole route if the block covers this fraction of it |
| `xo.arc_break_penalty` | 0.1 | temporary penalty for breaking inherited arcs during reconciliation |
| `xo.reconcile_ops_factor` | 4 | bound on reconciliation operations (× violations) |
| `div.w_pattern`, `div.w_group`, `div.w_arc` | 1/3 each | weights of the 3 distance components (pattern, co-route groups, arcs) |
| `div.novel_threshold` | 0.1 | minimum distance to the reference archive for a "novel" return |
| `init.arc_penalty`, `init.group_penalty` | 0.3, 0.1 | frequency penalties diversifying bank construction |

## 4. Instance table (`shared/a1_instances.json`)

`instance_dir` (relative to `algo1_gats/`), `reference_source`, `reference_rule`, and per instance: `file`,
`sha256`, `n` (customers), `m` (vehicles per day), `t` (days), `D` (max route duration), `Q` (capacity),
`total_visits` (Σ visit frequencies), `total_demand`, `mean_tw_width`, `flexible_customers` (customers with more
than one allowed pattern), `time_windows` (narrow pr01–10 / wide pr11–20), `reference_value` (best-known
feasible published value, null if not comparable), `reference_category`, `directly_comparable`
(pr17–pr20: false — fleet size of the file differs from the published table), `reference_note`.
