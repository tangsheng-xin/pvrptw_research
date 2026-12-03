"""Dry run of the Stage-2 experiment workflow on a miniature configuration (verification of experiments/stage2.py).

Derived from configs/a2_stage2.json with tiny budgets (1 seed, 60 steps, 0.1 h stage limit, small sweep);
the data directory is redirected to a temporary directory, so nothing is written to data/. Slow (~minutes);
only run with utils/tests/run_tests.py --stage2-dryrun.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments import config, stage2  # noqa: E402
from utils import io, paths  # noqa: E402

TINY = dict(stage_deadline_h=0.1, aux_heldout=[], seeds_tuning=[1], seeds_final=[1], max_seconds_per_trial=60,
            sweep={"lr_mult": [2], "link_mult": [4]}, reserve_s=20, cpu_workers=2, decode_queue=4, max_batch=8, init_concurrency=4,
            repair_seconds=2, pilot_batch_sizes=[1, 4], pilot_steps=5, isolation_cap_min=2, combination_min_remaining_s=60)
FILES = [("design", "json"), ("device_pilot", "json"), ("events", "jsonl"), ("runs", "csv"), ("trajectory", "csv"),
         ("best_solutions", "jsonl"), ("tuning", "json"), ("summary", "csv"), ("baselines", "json"), ("status", "json")]


def test_stage2_dryrun():
    cfg = config.load("a2_stage2")
    cfg.update(TINY)
    cfg["_solver"] = dict(cfg["_solver"], steps=60, decode_every=30)
    real = paths.DATA_DIR
    with tempfile.TemporaryDirectory(prefix="a2_stage2_dry_", ignore_cleanup_errors=True) as tmp:
        paths.DATA_DIR = tmp
        try:
            st = stage2.run(cfg, fresh=True)
            missing = [f"{c}.{e}" for c, e in FILES if not os.path.exists(paths.data_file("a2_stage2", c, e))]
            assert not missing, missing
            assert st["final"] and st["within_limit"]
            with open(paths.data_file("a2_stage2", "runs", "csv"), encoding="utf-8") as fh:
                rows = list(fh)
            assert len(rows) > 1
            io.atomic_json(os.path.join(paths.TEST_REPORT_DIR, "stage2_dryrun.json"), dict(ok=True, trials=len(rows) - 1, status=st))
        finally:
            paths.DATA_DIR = real
