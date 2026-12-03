# utils/ — utility functions

| module | role |
|---|---|
| `paths.py` | project paths and the data naming rule `data/<id>/<id>__<content>.<ext>` |
| `io.py` | event log writer, atomic JSON / JSONL / CSV writers, config reading helpers |
| `env.py` | software/hardware environment, source revision |
| `dotenv.py` | reads the local secrets file `algo2_difopt/.env` (created from `.env.example`; key names only are ever printed) |
| `gpu_platform.py` | connection to the GPU platform: AutoDL 容器实例Pro API client (create, snapshot, status, list, power_on, power_off, release; token only in the Authorization header, responses redacted in logs) and a dry-run client |
| `remote_host.py` | SSH/SFTP to the GPU machine with paramiko (`SSHHost`), and a local test double (`LocalHost`) |
| `keep_awake.py` | keeps the local computer awake while it orchestrates Stage 3 (Windows SetThreadExecutionState, macOS caffeinate) |
| `remote/` | scripts run ON the GPU machine: `job.sh` (detached jobs with pid/exit files), `setup_env.sh` (Python env, PyTorch, CUDA check), `watchdog.py` (powers the instance off at the rental cap if the local computer is gone) |
| `tests/` | verification only (`run_tests.py`): `test_stage1.py` (Stage 1 = algorithm validation), `test_smoke.py`, `test_stage3_workflow.py` (Stage-3 workflow against a mock AutoDL API, no account needed), optional `test_stage2_dryrun.py`. Temporary outputs go to the system temp directory; reports to `tests/reports/`; nothing is written to `data/` |
