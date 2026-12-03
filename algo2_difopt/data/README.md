# Algorithm 2 — experimental data

Empty in the current round (only Stage-1 validation was run; tests never write here). When Stage 2 / 3 are run:

```
data/<experiment_id>/<experiment_id>__<content>.<ext>     <experiment_id> = stem of configs/<experiment_id>.json
```

## `a2_stage2/`

| level | file | content |
|---|---|---|
| L1 brief | `__summary.csv` | held-out robustness per (instance, method, init family): n, success rate, mean/sd/min/max cost, mean gap, latency; plus the two discrete baselines |
| L1 brief | `__tuning.json` | baseline configuration, individual sensitivity, combinations, selected (frozen) configuration and rule |
| L2 per trial | `__runs.csv` | one row per trial (columns below) |
| L2 per trial | `__trajectory.csv` | best cost of each trial at `trajectory_fracs` of its latency: `trial_id`, `phase`, `instance`, `config_label`, `init_family`, `seed`, `frac_of_latency`, `t_s`, `best_cost`, `gap_pct` |
| L2 | `__baselines.json` | random-construction and discrete-multistart baselines: budget, best, starts, gap, incumbents, time to +5 % |
| L3 detail | `__best_solutions.jsonl` | best solution of every trial / baseline (schema `pvrptw-solution/1`, all routes), one per line |
| L4 raw | `__events.jsonl` | append-only event log of the stage (`t` = seconds since stage start) |
| L4 raw | `__checkpoints/` | optimiser variables of trials stopped at the deadline |
| meta | `__design.json` | resolved configuration and solver parameters, device choice, source revision, environment, checksums |
| meta | `__device_pilot.json`, `__status.json`, `__start_wall.txt` | device/batching pilot; elapsed time vs limit; stage clock start |

`__runs.csv` columns: `trial_id`, `stage`, `phase` (individual / combination / heldout / isolation), `group`,
`instance`, `config_label`, `config_hash`, `init_family`, `seed`, `isolated`, `device`, `status`, `max_steps`,
`steps`, `queue_wait_s`, `init_s`, `shared_run_latency_s`, `solver_latency_s` (admission → last decode credited),
`gpu_share_s`, `decode_repair_cpu_s`, `decodes`, `decodes_skipped`, `feasible_found`, `best_cost`,
`reference_value`, `reference_category`, `gap_pct`, `t_target_{ref,1pct,5pct}` (+ `_censored`), `time_limit_s`,
`cost_at_{25,50,100}pct` (best cost at these fractions of the latency), `pre_repair_feasible_frac`,
`post_repair_feasible_frac`, `mean_pre_repair_viol_load`, `mean_pre_repair_viol_late`, `repair_pattern_changes`,
`final_link`, `final_rdisc`, `final_pdisc` (last loss terms).

## `a2_stage3/`

`__plan.json` (dry-run plan: GPU, image, price ceiling, shutdown and storage policy, blockers) and
`__dry_run_calls.jsonl` (API calls that would be sent, tokens redacted; nothing is sent).
