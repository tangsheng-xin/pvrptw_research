#!/usr/bin/env python3
"""End-to-end dry run of the experiment workflow on a miniature design (verification only).

Builds tiny copies of the worker-scaling, fixed-budget, worker-selection and main configurations (instance pr01,
2-3 workers, 1-2 s runs) in a temporary directory and runs them through experiments/ exactly like run_all.py,
with the data directory redirected to the temporary directory. Checks that every expected result file exists,
that every run is validated feasible, that the selected W is propagated into the main design and that resuming
an unchanged design re-runs nothing. Nothing is written to data/; the report goes to
utils/tests/reports/pipeline.json.
Usage: python3 -I utils/tests/test_pipeline.py
"""
import contextlib
import io as _io
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils import io, paths  # noqa: E402

CHK = [1, 2]
TINY = dict(solver_base="shared/a1_solver_base.json", instance_table="shared/a1_instances.json", instances=["pr01"],
            replicates=[1, 2], bank_seed="replicate", variants=[{"label": "default", "default": True, "methods": None, "solver_overrides": {}}],
            solver_overrides={"bank_size": 12, "n_seeds": 6, "snapshot_interval": 1}, run_order_seed=1, budget_s=600, reserve_s=5,
            watchdog_margin_s=20, est_overhead_s=1, est_bank_s=1, trajectory_checkpoints_s=CHK)
PAIRED = [{"factor": "workers", "levels": [[3, 2]], "match_on": ["instance", "method", "replicate"], "stratify_by": ["method"]}]
FILES = ["design.json", "ledger.json", "runs.csv", "trajectory.csv", "incumbents.csv", "best_solutions.jsonl", "summary.csv",
         "summary_trajectory.csv", "summary.json"]


def configs(cdir):
    cf = []
    for eid, extra in [
        ("t_exp_scaling", dict(kind="experiment", methods=["A", "D"], workers=[2, 3], time_limit_s=2, worker_seconds_budget=None,
                               analysis=dict(metric="gap_pct", group_by=["instance", "method", "workers"], paired=PAIRED, variant_selection=None))),
        ("t_exp_budget", dict(kind="experiment", methods=["A", "D"], workers=[2, 3], time_limit_s=None, worker_seconds_budget=6,
                              analysis=dict(metric="gap_pct", group_by=["instance", "method", "workers"], paired=PAIRED, variant_selection=None))),
        ("t_analysis_sel", dict(kind="analysis", sources=["t_exp_scaling", "t_exp_budget"], methods=["A", "D"], workers=[2, 3],
                                metric="gap_pct", instance_size_keys=["n", "total_visits", "t"], tie_break="fewer_workers")),
        ("t_exp_main", dict(kind="experiment", methods=["A", "B", "C", "D"], workers={"from_analysis": "t_analysis_sel", "key": "selected_workers"},
                            time_limit_s=2, worker_seconds_budget=None, replicates=[1],
                            analysis=dict(metric="gap_pct", group_by=["instance", "method"],
                                          paired=[{"factor": "method", "levels": [["D", "A"]], "match_on": ["instance", "replicate"], "stratify_by": []}],
                                          variant_selection=None))),
    ]:
        c = dict(experiment_id=eid, title=eid, question="pipeline test")
        if extra["kind"] == "analysis":
            c.update(instance_table="shared/a1_instances.json")
        else:
            c.update(TINY)
        c.update(extra)
        p = os.path.join(cdir, eid + ".json")
        io.write_json(p, c)
        cf.append((eid, p))
    return cf


def main():
    from experiments import run_experiment
    tmp = tempfile.TemporaryDirectory(prefix="a1_pipeline_")
    real_data = paths.DATA_DIR
    paths.DATA_DIR = os.path.join(tmp.name, "data")
    checks, ok = [], True
    try:
        for eid, p in configs(tmp.name):
            buf = _io.StringIO()
            with contextlib.redirect_stdout(buf):
                run_experiment.main([p])
            if eid.startswith("t_analysis"):
                dec = io.read_json(paths.data_file(eid, "decision", "json"))
                checks.append(dict(check=f"{eid}: decision written", ok=dec["selected_workers"] in (2, 3), selected=dec["selected_workers"]))
                continue
            missing = [f for f in FILES if not os.path.exists(paths.data_file(eid, f.split(".")[0], f.split(".")[1]))]
            runs = io.read_csv(paths.data_file(eid, "runs", "csv"))
            bad = [r["run_id"] for r in runs if r["ledger_status"] != "done" or r["validated_feasible"] is not True]
            traj = io.read_csv(paths.data_file(eid, "trajectory", "csv"))
            checks.append(dict(check=f"{eid}: files", ok=not missing, missing=missing))
            checks.append(dict(check=f"{eid}: all runs done and validated feasible", ok=not bad and len(runs) > 0, runs=len(runs), bad=bad))
            last = {}
            for t in traj:
                last[t["run_id"]] = t
            mism = [r["run_id"] for r in runs if last.get(r["run_id"], {}).get("best_cost") is None
                    or last[r["run_id"]]["best_cost"] > r["best_cost"] + 1e-6 * r["best_cost"]]
            checks.append(dict(check=f"{eid}: trajectory ends at (or below) the validated best cost", ok=not mism, mismatches=mism))
            if eid == "t_exp_main":
                dec = io.read_json(paths.data_file("t_analysis_sel", "decision", "json"))
                ws = {r["workers"] for r in runs}
                checks.append(dict(check="selected W propagated to the main design", ok=ws == {dec["selected_workers"]}, workers=sorted(ws)))
            if eid == "t_exp_budget":
                bad_t = [r["run_id"] for r in runs if abs(r["workers"] * r["time_limit_s"] - 6) > 1e-9]
                checks.append(dict(check="fixed budget: workers x time_limit = budget", ok=not bad_t, bad=bad_t))
        # resume of an unchanged design must not start any run
        before = io.read_json(paths.data_file("t_exp_scaling", "ledger", "json"))
        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf):
            run_experiment.main([os.path.join(tmp.name, "t_exp_scaling.json")])
        after = io.read_json(paths.data_file("t_exp_scaling", "ledger", "json"))
        reran = [k for k in before["runs"] if before["runs"][k].get("start_wall") != after["runs"][k].get("start_wall")]
        checks.append(dict(check="resume of a completed experiment re-runs nothing", ok=not reran and len(after["sessions"]) == 2, reran=reran))
    finally:
        paths.DATA_DIR = real_data
        tmp.cleanup()
    ok = all(c["ok"] for c in checks)
    for c in checks:
        print(("PASS " if c["ok"] else "FAIL ") + c["check"])
    io.write_json(os.path.join(paths.TEST_REPORT_DIR, "pipeline.json"), dict(schema_version="a1-pipeline-test/1", ok=ok, checks=checks))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
