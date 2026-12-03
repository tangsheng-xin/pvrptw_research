# experiments/ — experiment workflow (contains no parameter values)

`run_experiment.py <id>` (entry), `config.py` (load + check configs, merge solver base and overrides),
`stage2.py` (stage clock, device pilot, tuning, combinations, held-out, isolation, baselines, export),
`stage3.py` (Stage 3 itself, runs on the rented GPU), `stage3_remote.py` (local orchestration of Stage 3: bundle,
create instance, upload, setup, run, download, power off, recover, dry run), `records.py` (result rows,
trajectory, time-to-target).
