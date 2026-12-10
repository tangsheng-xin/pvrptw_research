# experiments/ — experiment workflow (contains no parameter values)

`run_experiment.py <id>` (entry), `config.py` (load + check configs, merge solver base and overrides),
`stage2.py` (stage clock, device pilot, tuning, combinations, held-out, isolation, baselines, export),
`stage3_plan.py` (GPU-platform dry-run plan), `records.py` (result rows, trajectory, time-to-target).
