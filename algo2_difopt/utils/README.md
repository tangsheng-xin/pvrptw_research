# utils/ — utility functions

| module | role |
|---|---|
| `paths.py` | project paths and the data naming rule `data/<id>/<id>__<content>.<ext>` |
| `io.py` | event log writer, atomic JSON / JSONL / CSV writers, config reading helpers |
| `env.py` | software/hardware environment, source revision |
| `gpu_platform.py` | connection to the GPU platform (AutoDL API client; dry run by default, refuses billable calls without token, verified API fields and explicit spending authorisation) |
| `tests/` | Stage 1 = algorithm validation (`run_tests.py`): `test_stage1.py`, `test_smoke.py`, optional `test_stage2_dryrun.py`. Temporary outputs go to the system temp directory; reports to `tests/reports/`; nothing is written to `data/` |
