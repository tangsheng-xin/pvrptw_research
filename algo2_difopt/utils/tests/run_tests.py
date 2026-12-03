#!/usr/bin/env python3
"""Stage 1 of Algorithm 2 = algorithm validation: run every correctness test with pytest (verification only).

  python utils/tests/run_tests.py                  # Stage-1 tests, CPU smoke test, Stage-3 workflow test (mock platform)
  python utils/tests/run_tests.py --stage2-dryrun  # also the Stage-2 workflow dry run (~5 min)
(python = ../.venv/bin/python on macOS/Linux, ..\\.venv\\Scripts\\python.exe on Windows)
Reports: utils/tests/reports/ (stage1_report.json, junit.xml, test_report.json). Nothing is written to data/.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from utils import env, io, paths  # noqa: E402


def main():
    os.makedirs(paths.TEST_REPORT_DIR, exist_ok=True)
    files = ["utils/tests/test_stage1.py", "utils/tests/test_smoke.py", "utils/tests/test_stage3_workflow.py"]
    if "--stage2-dryrun" in sys.argv:
        files.append("utils/tests/test_stage2_dryrun.py")
    t0 = time.monotonic()
    junit = os.path.join(paths.TEST_REPORT_DIR, "junit.xml")
    envv = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={junit}", *files], cwd=ROOT, env=envv)
    ok = p.returncode == 0
    io.atomic_json(os.path.join(paths.TEST_REPORT_DIR, "test_report.json"),
                   dict(schema_version="a2-test-report/1", ok=ok, files=files, seconds=time.monotonic() - t0, finished_wall=time.time(),
                        junit=os.path.relpath(junit, ROOT), stage1_report="utils/tests/reports/stage1_report.json",
                        environment=env.env_info("cpu")))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
