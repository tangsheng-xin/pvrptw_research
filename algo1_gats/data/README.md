# Algorithm 1 — experimental data

Only experiment results live here (tests never write here). One folder per configuration file:

```
data/<experiment_id>/<experiment_id>__<content>.<ext>      <experiment_id> = stem of configs/<experiment_id>.json
```

All files of one experiment share the prefix `<experiment_id>__`; regenerate everything with
`python3 -I run_all.py` (or one experiment with `python3 -I experiments/run_experiment.py <experiment_id>`).

## Levels of detail (experiment and calibration folders)

| level | file | content |
|---|---|---|
| L1 brief | `__summary.csv` | one row per group (`analysis.group_by`): mean/sd/min/max of cost and gap, throughput, CPU, diversity, targets reached |
| L1 brief | `__summary_trajectory.csv` | per group and time point: mean / sd / min / max gap of the best cost found so far |
| L1 brief | `__summary.json` | everything of `__summary.csv` + paired comparisons + calibration decisions + status counts + notes |
| L2 per run | `__runs.csv` | one row per run: final best cost, gap, timing, CPU, iterations, diversity, validation |
| L2 per run | `__trajectory.csv` | best feasible cost of every run at the configured checkpoint times |
| L3 detail | `__incumbents.csv` | every improvement of a run's best feasible cost (discovery time, cost, worker) |
| L3 detail | `__best_solutions.jsonl` | the best solution of every run (all days, routes, service starts, loads), one JSON per line |
| L4 raw | `__raw/<run_id>/` | solver outputs of a run (below) |
| inputs | `__banks/<id>__bank_<instance>_b<seed>.bank(.json)` | seed banks generated for the experiment (+ generation statistics) |
| meta | `__design.json` | resolved configuration, expanded run list (blocks), estimate, checksums, solver source revision |
| meta | `__ledger.json` | execution record: start/deadline, sessions, environment, per bank and per run status, timings, commands |

Analysis folder (`a1_analysis_worker_selection/`): `__decision.json` (L1: selected W, rule, per-instance
preferences, effective cores) and `__ranks.csv` (L2: every (source, instance, method, W) cell with mean metric
and rank).

## Columns

### Keys shared by most files

| column | meaning |
|---|---|
| `experiment_id`, `run_id`, `block_id` | experiment, run (`<instance>_r<rep>_<method>_W<W>_T<time>[_<variant>]`), block (`<instance>_r<rep>`) |
| `instance`, `method`, `workers`, `variant` | design variables (methods A–D, W worker processes, variant label of a calibration) |
| `time_limit_s`, `worker_seconds` | wall-clock search limit; W × time limit |
| `replicate`, `seed`, `bank_seed` | replicate id; RNG seed; seed of the seed bank (runs of a block share both) |
| `best_cost` | total distance of the best feasible solution (validated) |
| `reference_value`, `gap_pct` | published best-known value; 100 × (cost − reference) / reference |

### `__runs.csv`

| column | meaning |
|---|---|
| `ledger_status` | `done`, `failed`, `watchdog_killed`, `interrupted`, `skipped_deadline`, `skipped_no_bank`, `pending` |
| `solver_status`, `termination` | solver status (`completed`, `completed_with_worker_failures`, `interrupted`, …) and reason (`time_limit`, `campaign_deadline`, `signal`) |
| `validated_feasible` | result of the independent validator (`utils/validator.py`) on `best_solution.json` |
| `discovery_t` | search time (s) at which the best solution was found by a worker |
| `best_reported_cost` | best cost reported by any worker (including cost-only improvement messages) |
| `first_feasible_t`, `first_feasible_censored` | time to the first feasible solution |
| `target_rel_<x>_hit_t` | first time the cost was ≤ reference × (1 + x); empty = not reached (censored at the time limit) |
| `search_wall_s`, `init_s`, `shutdown_s`, `process_wall_s` | search wall time, initialisation, shutdown, total process time (s) |
| `bank_generation_s`, `end_to_end_charged_s` | bank generation time charged to the run; process time + bank time |
| `aggregate_cpu_s`, `coordinator_cpu_s`, `workers_cpu_s` | CPU seconds (user + sys) of all processes / coordinator / workers |
| `cores_busy` | workers_cpu_s / search_wall_s = average number of busy cores (≤ physical cores) |
| `ts_iterations`, `ts_it_per_s`, `ts_it_per_s_per_worker` | total TS iterations of all workers; per second; per second and worker |
| `evaluations`, `task_results` | move evaluations; tasks returned to the coordinator |
| `coordinator_maxrss_bytes`, `worker_maxrss_max_bytes` | peak memory |
| `div_current_mean_total`, `div_worker_best_mean_total`, `div_population_mean_total` | mean pairwise distance (0 = identical, 1 = disjoint) at the last diversity checkpoint between workers' current solutions / workers' best feasible solutions / population members |
| `pop_duplicates`, `pop_novel_returns`, `pop_feasible_returns`, `pop_improved_over_parent` | population statistics (C, D) |
| `worker_failures`, `load_avg_1m_start` | crashed workers; machine 1-min load average when the run started (interference check) |
| `config_hash`, `source_revision`, `orch_elapsed_s` | hash of the algorithm configuration, solver source revision, wall time measured by the orchestrator |

### `__trajectory.csv` / `__summary_trajectory.csv`

`t_s` checkpoint time (s since search start), `worker_seconds_at_t` = W × t, `best_cost` / `gap_pct` of the best
feasible solution discovered at or before t (empty if none yet). The summary version adds `n_runs`,
`n_with_feasible`, `best_cost_mean`, `gap_pct_mean/sd/min/max` per group and time point. Discovery times come
from the workers' improvement messages (exact discovery time), so the curve can reach the final cost slightly
before the coordinator received the full solution.

### `__incumbents.csv`

`discovery_t`, `receipt_t` (time the coordinator received it), `cost`, `gap_pct`, `worker`, `event`
(`improvement` = worker message, `incumbent` = validated full solution, e.g. population seeds at t = 0).

### `__summary.csv` (one row per group)

`n_runs`, `n_done`, `n_validated_feasible`; `best_cost_mean/sd/min/max`; `gap_pct_mean/sd/median/min/max`;
`first_feasible_t_mean`; `ts_iterations_mean`, `ts_it_per_s_mean`, `ts_it_per_s_per_worker_mean`,
`ts_speedup_vs_min_workers` (throughput relative to the smallest W of the same cell); `workers_cpu_s_mean`,
`cores_busy_mean`, `task_results_mean`; `div_current_mean`, `div_worker_best_mean`, `div_population_mean`;
`target_rel_<x>_reached` (runs reaching the target) and `target_rel_<x>_median_hit_t`. Only validated feasible
runs enter the statistics; the others are counted in `n_runs − n_validated_feasible`.

### `__summary.json`

`status_counts`, `not_validated`, `elapsed_s`, `within_budget`, `physical_cores`, `oversubscription_note`,
`groups` (= `__summary.csv`), and

* `paired[]`: `factor`, `a`, `b`, stratum keys (value or `"all"`), `n_pairs`, `mean_rel_diff_pct` /
  `median_rel_diff_pct` of 100 × (cost_a − cost_b) / cost_b (negative = a better), `wins_a`, `losses_a`, `ties`,
  `sign_test_p_pairs` (exact two-sided), `per_instance_mean_rel_diff_pct`, `instance_wins_a`,
  `instance_losses_a`, `sign_test_p_instances` (the conservative test: replicates of one instance are not
  independent benchmark instances);
* `variant_selection[]` (calibrations): `mean_rank` per variant, `mean_metric_by_cell`, `selected`, `tie`,
  `selected_overrides`, `solver_base_values`, `matches_solver_base` (whether the frozen solver base already uses
  the selected value).

### `__raw/<run_id>/`

`run_config.json` (resolved solver configuration, environment, instance checksum), `run_summary.json`
(schema `pvrptw-run-summary/1`), `best_solution.json` (schema `pvrptw-solution/1`), `validation.json`
(independent validator), `run_status.json`, `stdout.txt`, `stderr.txt`, `trajectory_steps.json` (cached
improvement steps), and `events.jsonl` — the append-only event log (`run_start`, `task_dispatch`, `task_result`,
`improvement`, `incumbent`, `snapshot`, `diversity`, `penalty`, `worker_failure`, `shutdown_begin`,
`forced_kill`, `run_end`; `t` = seconds since search start). The event logs are large and are excluded from git
(`.gitignore`); every other file is small.

### Analysis `__decision.json` / `__ranks.csv`

`selected_workers`, `candidate_workers`, `decision` (which branch of the rule applied), `decision_basis_instances`,
`per_instance` (preferred W, tie flag, mean rank per W, number of cells, size keys), `cores_busy_by_source_and_workers`,
`physical_cores`, `oversubscription_note`, checksums of the source files. `__ranks.csv`: `source`, `instance`,
`method`, `workers`, `n_runs`, `metric`, `metric_mean`, `metric_sd`, `cores_busy_mean`, `rank`.
