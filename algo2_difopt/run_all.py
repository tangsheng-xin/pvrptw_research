#!/usr/bin/env python3
"""Regenerate everything of Algorithm 2: Stage 1 (validation tests) -> Stage 2 -> Stage 3 dry-run plan.

  ../.venv/bin/python run_all.py                          # all stages
  ../.venv/bin/python run_all.py --only validate          # Stage 1 only (algorithm validation; writes no data)
  ../.venv/bin/python run_all.py --only a2_stage2 --fresh # one experiment, discarding its old data

Stages: validate (utils/tests/run_tests.py), a2_stage2 (configs/a2_stage2.json -> data/a2_stage2/),
a2_stage3 (configs/a2_stage3.json -> data/a2_stage3/, dry-run plan only; real execution needs the user's
GPU-platform account and spending authorisation, see utils/gpu_platform.py).
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
PIPELINE = ["validate", "a2_stage2", "a2_stage3"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma separated stages: validate, a2_stage2, a2_stage3")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    stages = [s.strip() for s in a.only.split(",")] if a.only else PIPELINE
    t0 = time.time()
    if "validate" in stages:
        print("== validate (Stage 1)", flush=True)
        if subprocess.run([sys.executable, "utils/tests/run_tests.py"], cwd=ROOT).returncode != 0:
            raise SystemExit("Stage-1 validation failed: no experiment is started (see utils/tests/reports/)")
    from experiments import run_experiment
    for exp in [s for s in stages if s != "validate"]:
        print(f"== {exp} ({(time.time() - t0) / 3600:.2f} h elapsed)", flush=True)
        run_experiment.main([exp] + (["--fresh"] if a.fresh else []))
    print(f"== done in {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
