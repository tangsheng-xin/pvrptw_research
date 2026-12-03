#!/usr/bin/env python3
"""Regenerate everything of Algorithm 2: Stage 1 (validation tests) -> Stage 2 (this computer) -> Stage 3 (rented GPU).

  python run_all.py                            # all stages
  python run_all.py --only validate            # Stage 1 only (algorithm validation; writes no data)
  python run_all.py --only a2_stage2 --fresh   # one experiment, discarding its old data
  python run_all.py --only a2_stage3 --dry-run # Stage 3: show what would be sent to the GPU platform (no network)
  python run_all.py --only a2_stage3 --recover # Stage 3: download + power off an instance left by an interrupted run

`python` = the project's virtual environment: ../.venv/bin/python (macOS/Linux), ..\\.venv\\Scripts\\python.exe (Windows).

Stages: validate (utils/tests/run_tests.py), a2_stage2 (configs/a2_stage2.json -> data/a2_stage2/),
a2_stage3 (configs/a2_stage3.json -> data/a2_stage3/): creates one AutoDL GPU instance with the developer token,
runs Stage 3 on it, downloads the results into data/a2_stage3/ and then powers the instance off.

Secrets: this script loads algo2_difopt/.env (created from .env.example on first use; never committed):
  AUTODL_TOKEN=<developer token>          AutoDL console -> 账号 -> 设置 -> 开发者Token
  AUTODL_AUTHORISE_SPENDING=yes           explicit permission to rent the GPU (billed per hour)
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
    for stream in (sys.stdout, sys.stderr):  # Windows consoles/pipes may not be UTF-8
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma separated stages: validate, a2_stage2, a2_stage3")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="a2_stage3: print the planned GPU-platform calls only")
    ap.add_argument("--recover", action="store_true", help="a2_stage3: download data of a recorded instance and power it off")
    ap.add_argument("--power-on", action="store_true", help="with --recover: power a stopped instance on to download its data")
    a = ap.parse_args()
    from utils import dotenv
    if dotenv.ensure_env_file():
        print(f"created {dotenv.ENV_FILE} from .env.example: fill AUTODL_TOKEN (and AUTODL_AUTHORISE_SPENDING=yes) before Stage 3",
              flush=True)
    loaded = dotenv.load()
    if loaded:
        print("loaded from .env:", ", ".join(sorted(loaded)), flush=True)  # key names only, never values
    stages = [s.strip() for s in a.only.split(",")] if a.only else PIPELINE
    unknown = [s for s in stages if s not in PIPELINE]
    if unknown:
        raise SystemExit(f"unknown stages {unknown}; choose from {PIPELINE}")
    t0 = time.time()
    if "validate" in stages:
        print("== validate (Stage 1)", flush=True)
        if subprocess.run([sys.executable, os.path.join("utils", "tests", "run_tests.py")], cwd=ROOT).returncode != 0:
            raise SystemExit("Stage-1 validation failed: no experiment is started (see utils/tests/reports/)")
    from experiments import run_experiment
    for exp in [s for s in stages if s != "validate"]:
        print(f"== {exp} ({(time.time() - t0) / 3600:.2f} h elapsed)", flush=True)
        args = [exp] + (["--fresh"] if a.fresh else [])
        if exp == "a2_stage3":
            args += (["--dry-run"] if a.dry_run else []) + (["--recover"] if a.recover else []) + (["--power-on"] if a.power_on else [])
        run_experiment.main(args)
    print(f"== done in {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
