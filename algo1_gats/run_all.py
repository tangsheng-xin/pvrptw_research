#!/usr/bin/env python3
"""Regenerate everything of Algorithm 1: build -> tests -> calibration -> worker scaling -> fixed budget ->
worker selection -> main experiment.

  python3 -I run_all.py                      # all stages; completed experiments are resumed / skipped
  python3 -I run_all.py --fresh              # delete each experiment's data folder before running it
  python3 -I run_all.py --only a1_exp_main   # selected stages / experiment ids (comma separated)
  python3 -I run_all.py --plan               # print the design estimates only

Stages (in order): build, tests, then the experiment ids below. Each experiment reads configs/<id>.json and
writes data/<id>/<id>__*. Tests never write to data/. The order matters: a1_exp_main reads its number of
workers from data/a1_analysis_worker_selection/a1_analysis_worker_selection__decision.json.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

PIPELINE = [
    "a1_calib_tenure",               # calibration (tuning instances only)
    "a1_calib_hardware",
    "a1_calib_method_params",
    "a1_exp_worker_scaling",         # does adding workers help at a fixed wall-clock limit?
    "a1_exp_fixed_budget",           # is it worth the extra resources at a fixed worker-seconds budget?
    "a1_analysis_worker_selection",  # choose W from the two experiments above
    "a1_exp_main",                   # methods A-D with the selected W
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma separated stages: build, tests and/or experiment ids")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    stages = ["build", "tests"] + PIPELINE
    if a.only:
        stages = [s.strip() for s in a.only.split(",")]
    if a.skip_tests:
        stages = [s for s in stages if s != "tests"]
    t0 = time.time()
    if "build" in stages and not a.plan:
        print("== build", flush=True)
        subprocess.run(["make", "all"], cwd=ROOT, check=True)
    if "tests" in stages and not a.plan:
        print("== tests", flush=True)
        if subprocess.run([sys.executable, "-I", "utils/tests/run_tests.py"], cwd=ROOT).returncode != 0:
            raise SystemExit("tests failed: no experiment is started (see utils/tests/reports/test_report.json)")
    from experiments import run_experiment
    for exp in [s for s in stages if s not in ("build", "tests")]:
        print(f"== {exp}  ({(time.time() - t0) / 3600:.2f} h elapsed)", flush=True)
        args = [exp] + (["--plan"] if a.plan else []) + (["--fresh"] if a.fresh else [])
        if a.plan and exp == "a1_exp_main" and not os.path.exists(os.path.join(ROOT, "data", "a1_analysis_worker_selection")):
            print("  (number of workers is decided by a1_analysis_worker_selection; plan not available yet)")
            continue
        if a.plan and exp.startswith("a1_analysis"):
            continue
        run_experiment.main(args)
    print(f"== done in {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
