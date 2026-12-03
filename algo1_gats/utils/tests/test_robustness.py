#!/usr/bin/env python3
"""Robustness / scheduling tests for the asynchronous solver (verification only: all solver outputs go to a
temporary directory; the pass/fail report is written to utils/tests/reports/robustness.json, never to data/).

1. deadline: run ends within time_limit + init + grace (+ small margin);
2. worker_crash: worker 1 aborts at t=2 s; run continues, failure recorded, summary written;
3. ignore_cancel: workers ignore the cooperative stop -> coordinator force-kills them within grace + reap;
4. sigterm: external SIGTERM -> status 'interrupted', summary + solution written promptly;
5. unequal_tasks: worker 0 sleeps 400 ms per task; other workers are refilled immediately (no batch barrier);
6. coordinator_sigkill + log recovery: coordinator killed with SIGKILL; events.jsonl remains parseable.
Usage: python3 -I utils/tests/test_robustness.py [INSTANCE]     (default: development instance pr08)
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils import io, paths  # noqa: E402
from utils import recovery as recover_run  # noqa: E402

BASE = os.path.join(paths.SHARED_CONFIG_DIR, "a1_solver_base.json")


def run(binary, inst, bank, out, *sets, timeout=120):
    args = [binary, "solve", "--instance", inst, "--config", BASE, "--set", f"bank_file={bank}", "--set", f"out_dir={out}", "--set", f"run_id={os.path.basename(out)}"]
    for s in sets:
        args += ["--set", s]
    t0 = time.monotonic()
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return time.monotonic() - t0, p


def summary(out):
    return json.load(open(os.path.join(out, "run_summary.json")))


def main(inst=None):
    binary = paths.SOLVER_BIN
    inst = inst or (sys.argv[1] if len(sys.argv) > 1 else paths.instance_path("pr08.txt"))
    tmp = tempfile.TemporaryDirectory(prefix="a1_robustness_")
    root = tmp.name
    bank = os.path.join(root, "test.bank")
    subprocess.run([binary, "bank", "--instance", inst, "--config", BASE, "--set", "bank_seed=1", "--out", bank], check=True, capture_output=True)
    res = {}
    # 1. deadline
    out = os.path.join(root, "deadline")
    el, p = run(binary, inst, bank, out, "method=D", "workers=4", "time_limit=5")
    s = summary(out)
    res["deadline"] = dict(elapsed=el, limit=5, shutdown_s=s["timing"]["shutdown_s"], status=s["status"],
                           ok=el <= 5 + 1.0 + 3.0)
    # 2. worker crash
    out = os.path.join(root, "worker_crash")
    el, p = run(binary, inst, bank, out, "method=D", "workers=4", "time_limit=6", "debug.crash_worker_at=2")
    s = summary(out)
    res["worker_crash"] = dict(elapsed=el, status=s["status"], failures=s["worker_failures"], best=s["best_feasible"]["cost"],
                               ok=s["status"] == "completed_with_worker_failures" and len(s["worker_failures"]) == 1 and s["best_feasible"]["found"])
    # 3. ignore cancel -> forced kill
    out = os.path.join(root, "ignore_cancel")
    el, p = run(binary, inst, bank, out, "method=A", "workers=2", "time_limit=4", "debug.ignore_cancel=true", "shutdown_grace=2")
    s = summary(out)
    res["ignore_cancel"] = dict(elapsed=el, killed=s["workers_force_killed"], shutdown_s=s["timing"]["shutdown_s"],
                                ok=s["workers_force_killed"] == 2 and el <= 4 + 2 + 1.5 + 1.0)
    # 4. SIGTERM
    out = os.path.join(root, "sigterm")
    args = [binary, "solve", "--instance", inst, "--config", BASE, "--set", f"bank_file={bank}", "--set", f"out_dir={out}", "--set", "run_id=sigterm",
            "--set", "method=B", "--set", "workers=4", "--set", "time_limit=60"]
    t0 = time.monotonic()
    pr = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(3)
    pr.send_signal(signal.SIGTERM)
    pr.wait(timeout=30)
    el = time.monotonic() - t0
    s = summary(out)
    res["sigterm"] = dict(elapsed=el, status=s["status"], termination=s["termination_reason"], best=s["best_feasible"]["cost"],
                          ok=s["status"] == "interrupted" and el < 10 and s["best_feasible"]["found"])
    # 5. unequal task durations: no batch barrier
    out = os.path.join(root, "unequal_tasks")
    el, p = run(binary, inst, bank, out, "method=D", "workers=4", "time_limit=8", "debug.slow_worker_ms=400", "ts.task_iters=300")
    ev = [json.loads(l) for l in open(os.path.join(out, "events.jsonl"))]
    per = {}
    gaps = []
    last_res = {}
    for e in ev:
        if e["ev"] == "task_result":
            per[e["worker"]] = per.get(e["worker"], 0) + 1
            last_res[e["worker"]] = e["t"]
        if e["ev"] == "task_dispatch" and e["worker"] in last_res:
            gaps.append(e["t"] - last_res.pop(e["worker"]))
    fast = [per.get(w, 0) for w in (1, 2, 3)]
    res["unequal_tasks"] = dict(tasks_per_worker=per, max_refill_gap_s=max(gaps) if gaps else None,
                                mean_refill_gap_s=sum(gaps) / len(gaps) if gaps else None,
                                ok=min(fast) > 2 * per.get(0, 0) and (max(gaps) if gaps else 1) < 0.1)
    # 6. coordinator SIGKILL + log recovery
    out = os.path.join(root, "coord_sigkill")
    args = [binary, "solve", "--instance", inst, "--config", BASE, "--set", f"bank_file={bank}", "--set", f"out_dir={out}", "--set", "run_id=coord_sigkill",
            "--set", "method=D", "--set", "workers=4", "--set", "time_limit=8"]
    pr = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    time.sleep(4)
    os.kill(pr.pid, signal.SIGKILL)
    pr.wait()
    time.sleep(0.5)
    try:  # orphaned workers normally die on SIGPIPE when their pipe is closed; clean up any leftover
        os.killpg(pr.pid, signal.SIGKILL)
        orphans_left = True
    except ProcessLookupError:
        orphans_left = False
    rec = recover_run.recover(out)
    res["coord_sigkill_recovery"] = dict(recovery=rec, orphan_workers_found_after_0_5s=orphans_left, ok=(not rec["summary_exists"]) and rec["events_parsed"] > 0 and rec["best_incumbent_cost"] is not None)
    res["all_ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
    io.write_json(os.path.join(paths.TEST_REPORT_DIR, "robustness.json"), res)
    for k, v in res.items():
        print(k, v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "recovery"})
    tmp.cleanup()
    return res["all_ok"]


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
