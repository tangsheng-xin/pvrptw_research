# experiments/ — experiment workflow (contains no parameter values)

| module | role |
|---|---|
| `run_experiment.py` | entry point: `python3 -I experiments/run_experiment.py <experiment_id> [--plan|--fresh|--export]` |
| `config.py` | loads `configs/<id>.json`, checks keys, merges the shared solver base with overrides, resolves `workers` references |
| `design.py` | expands a configuration into blocks of paired runs; time estimate |
| `solver_cli.py` | builds the `pvsolve` command lines (bank, solve, info) |
| `runner.py` | design file, ledger and budget, seed banks, runs with external watchdog, independent validation |
| `export.py` | `__runs.csv`, `__trajectory.csv`, `__incumbents.csv`, `__best_solutions.jsonl` |
| `analysis.py` | `__summary.csv/json`, `__summary_trajectory.csv`, paired comparisons, calibration decisions |
| `select_workers.py` | worker-count selection (analysis configuration) -> `__decision.json`, `__ranks.csv` |
