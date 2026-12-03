#!/usr/bin/env python3
"""Run every Algorithm-1 correctness test (verification only; nothing is written to data/).

  1. instance table is consistent with benchmarks/          (algorithms/preprocessing/instance_table.py --check)
  2. C++ unit / property tests                              (build/pvtests on the development instance pr08)
  3. exact enumeration on tiny instances                    (test_exact_tiny.py)
  4. robustness / scheduling (deadline, crash, kill, ...)   (test_robustness.py)
  5. end-to-end experiment workflow on a miniature design   (test_pipeline.py)
Report: utils/tests/reports/test_report.json (+ one JSON per test). Exit code 0 iff all pass.
Usage: python3 -I utils/tests/run_tests.py [--quick]      (--quick skips 3-5)
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils import env, io, paths  # noqa: E402
from utils.tests import test_exact_tiny, test_pipeline, test_robustness  # noqa: E402


def _cmd(name, args):
    t0 = time.monotonic()
    p = subprocess.run(args, capture_output=True, text=True, cwd=paths.ALGO_ROOT)
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    return dict(test=name, ok=p.returncode == 0, seconds=time.monotonic() - t0, output_tail=tail)


def _py(name, fn):
    t0 = time.monotonic()
    try:
        ok = bool(fn())
        err = None
    except Exception as e:  # noqa: BLE001
        ok, err = False, repr(e)
    return dict(test=name, ok=ok, seconds=time.monotonic() - t0, error=err)


def main():
    quick = "--quick" in sys.argv
    res = [_cmd("instance_table", [sys.executable, "-I", "algorithms/preprocessing/instance_table.py", "--check"]),
           _cmd("unit_tests_cpp", [paths.UNIT_TEST_BIN, paths.instance_path("pr08.txt")])]
    if not quick:
        res.append(_py("exact_tiny", lambda: test_exact_tiny.main(8)))
        res.append(_py("robustness", test_robustness.main))
        res.append(_py("pipeline", test_pipeline.main))
    ok = all(r["ok"] for r in res)
    io.write_json(os.path.join(paths.TEST_REPORT_DIR, "test_report.json"),
                  dict(schema_version="a1-test-report/1", ok=ok, quick=quick, finished_wall=time.time(), results=res,
                       environment=env.environment()))
    print("\n".join(f"{'PASS' if r['ok'] else 'FAIL'} {r['test']} ({r['seconds']:.1f}s)" for r in res))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
