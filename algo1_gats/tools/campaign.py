#!/usr/bin/env python3
"""Experiment campaign orchestrator with a persistent ledger and ONE global wall-clock deadline.

  python3 -I tools/campaign.py plan    --manifest M.json
  python3 -I tools/campaign.py run     --manifest M.json --campaign-dir DIR
  python3 -I tools/campaign.py export  --campaign-dir DIR

Budget rules (see docs/EXPERIMENTS.md):
  * production_start_wall is written once to DIR/ledger.json and never reset (resuming keeps it);
  * global deadline = production_start_wall + budget_s; every solver run receives --set deadline_unix=<deadline>
    (cooperative stop) and is additionally killed by this orchestrator (external watchdog) if it exceeds
    time_limit + watchdog_margin_s;
  * interruption handling (declared): wall time during an interruption COUNTS against the budget; runs found
    in state 'running' when resuming are marked 'interrupted' and are not retried;
  * stop policy (declared, predeclared balanced schedule): blocks run in manifest order; a block is started only
    if its estimated duration fits before deadline - reserve_s; otherwise it and all later blocks are 'skipped'
    so the deadline never selectively removes individual methods from a block.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import recover_run  # noqa: E402
import validate_solution as V  # noqa: E402

ROOT = os.path.dirname(HERE)


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_manifest(path):
    m = json.load(open(path))
    m["_sha256"] = sha256_file(path)
    return m


def est_run(m, r):
    return r["time_limit"] + m["est_overhead_s"]


def plan(m):
    blocks = m["blocks"]
    tot = sum(est_run(m, r) for b in blocks for r in b["runs"])
    banks = m.get("est_bank_s", 0) * len(m["banks"])
    out = dict(blocks=len(blocks), runs=sum(len(b["runs"]) for b in blocks), est_runs_s=tot, est_banks_s=banks,
               est_total_s=tot + banks, est_total_h=(tot + banks) / 3600, budget_s=m["budget_s"], reserve_s=m["reserve_s"],
               planned_limit_s=m["planned_s"])
    return out


def environment():
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"
    return dict(
        platform=platform.platform(), machine=platform.machine(), python=sys.version.split()[0],
        cpu_brand=sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        physical_cpu=sh(["sysctl", "-n", "hw.physicalcpu"]), logical_cpu=sh(["sysctl", "-n", "hw.logicalcpu"]),
        perf_cores=sh(["sysctl", "-n", "hw.perflevel0.physicalcpu"]), eff_cores=sh(["sysctl", "-n", "hw.perflevel1.physicalcpu"]),
        memsize_bytes=sh(["sysctl", "-n", "hw.memsize"]), os_version=sh(["sw_vers", "-productVersion"]),
        compiler=sh(["clang++", "--version"]).split("\n")[0], solver_env=sh([os.path.join(ROOT, "build", "pvsolve"), "env"]),
    )


def run_cmd(m, r, run_dir, deadline):
    args = [os.path.join(ROOT, m["binary"]), "solve", "--instance", os.path.join(ROOT, m["instances"][r["instance"]]["path"]),
            "--config", os.path.join(ROOT, m["base_config"])]
    sets = dict(m.get("common_sets", {}))
    sets.update(r.get("sets", {}))
    sets.update(dict(method=r["method"], workers=r["workers"], seed=r["seed"], time_limit=r["time_limit"], out_dir=run_dir,
                     run_id=r["run_id"], campaign_id=m["campaign_id"], deadline_unix=f"{deadline:.3f}",
                     bank_file=r["_bank_path"], bank_seed=r["bank_seed"]))
    ref = m["instances"][r["instance"]].get("reference_value")
    if ref is not None:
        sets["reference_value"] = ref
        sets["reference_category"] = m["instances"][r["instance"]].get("reference_category", "none")
    for k, v in sets.items():
        args += ["--set", f"{k}={v}"]
    return args


def execute(m, r, run_dir, deadline):
    os.makedirs(run_dir, exist_ok=True)
    args = run_cmd(m, r, run_dir, deadline)
    limit = r["time_limit"] + m["watchdog_margin_s"]
    limit = min(limit, max(1.0, deadline - time.time() + 5))
    t0w, t0 = time.time(), time.monotonic()
    with open(os.path.join(run_dir, "stdout.txt"), "w") as fo, open(os.path.join(run_dir, "stderr.txt"), "w") as fe:
        p = subprocess.Popen(args, stdout=fo, stderr=fe, start_new_session=True)
        status = "done"
        try:
            rc = p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            status = "watchdog_killed"
            try:
                os.killpg(p.pid, signal.SIGTERM)
                rc = p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                rc = p.wait()
        try:  # no orphans may survive a run
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    rec = dict(status=status, exit_code=rc, start_wall=t0w, end_wall=time.time(), elapsed_s=time.monotonic() - t0,
               command=" ".join(args))
    sp = os.path.join(run_dir, "run_summary.json")
    if os.path.exists(sp):
        s = json.load(open(sp))
        rec["solver_status"] = s["status"]
        rec["termination"] = s["termination_reason"]
        solp = os.path.join(run_dir, "best_solution.json")
        if os.path.exists(solp):
            I = V.read_instance(os.path.join(ROOT, m["instances"][r["instance"]]["path"]))
            val = V.validate(I, json.load(open(solp)))
            atomic_json(os.path.join(run_dir, "validation.json"), val)
            rec["validated_feasible"] = val["feasible"]
            rec["validated_cost"] = val["objective_recomputed"]
        else:
            rec["validated_feasible"] = None
        if rc != 0 and status == "done":
            rec["status"] = "failed"
    else:
        rec["status"] = "failed" if status == "done" else status
        rec["recovery"] = recover_run.recover(run_dir)
        atomic_json(os.path.join(run_dir, "recovery.json"), rec["recovery"])
    return rec


def ensure_banks(m, cdir, ledger, deadline, save):
    os.makedirs(os.path.join(cdir, "banks"), exist_ok=True)
    for b in m["banks"]:
        key = f"{b['instance']}_b{b['bank_seed']}"
        path = os.path.join(cdir, "banks", key + ".bank")
        if key in ledger["banks"] and ledger["banks"][key]["status"] == "done" and os.path.exists(path):
            continue
        if time.time() > deadline - m["reserve_s"]:
            ledger["banks"][key] = dict(status="skipped_deadline")
            save()
            continue
        args = [os.path.join(ROOT, m["binary"]), "bank", "--instance", os.path.join(ROOT, m["instances"][b["instance"]]["path"]),
                "--config", os.path.join(ROOT, m["base_config"]), "--set", f"bank_seed={b['bank_seed']}", "--out", path]
        for k, v in m.get("common_sets", {}).items():
            args += ["--set", f"{k}={v}"]
        t0w, t0 = time.time(), time.monotonic()
        p = subprocess.run(args, capture_output=True, text=True, timeout=600)
        st = json.load(open(path + ".json"))["stats"] if p.returncode == 0 else None
        ledger["banks"][key] = dict(status="done" if p.returncode == 0 else "failed", path=os.path.relpath(path, ROOT), start_wall=t0w,
                                    elapsed_s=time.monotonic() - t0, generation_time_s=st["generation_time_s"] if st else None,
                                    stderr=p.stderr[-2000:])
        save()


def run_campaign(m, cdir):
    os.makedirs(cdir, exist_ok=True)
    lp = os.path.join(cdir, "ledger.json")
    now = time.time()
    if os.path.exists(lp):
        ledger = json.load(open(lp))
        if ledger["manifest_sha256"] != m["_sha256"]:
            raise SystemExit("manifest changed since the campaign started; refusing to resume")
        for rid, rr in ledger["runs"].items():
            if rr.get("status") == "running":
                rr["status"] = "interrupted"
        ledger["sessions"].append(dict(start_wall=now, end_wall=None))
    else:
        ledger = dict(schema_version="pvrptw-campaign-ledger/1", campaign_id=m["campaign_id"], manifest_sha256=m["_sha256"],
                      production_start_wall=now, budget_s=m["budget_s"], deadline_wall=now + m["budget_s"],
                      interruption_policy="interruption wall time counts against the budget; runs found 'running' on resume are marked 'interrupted' and not retried",
                      stop_policy="blocks in manifest order; a block starts only if its estimate fits before deadline - reserve_s; otherwise remaining blocks are skipped",
                      sessions=[dict(start_wall=now, end_wall=None)], banks={}, runs={}, environment=environment())
    deadline = ledger["deadline_wall"]

    def save():
        ledger["cumulative_production_elapsed_s"] = time.time() - ledger["production_start_wall"]
        atomic_json(lp, ledger)

    save()
    ensure_banks(m, cdir, ledger, deadline, save)
    stop = False
    for b in m["blocks"]:
        pending = [r for r in b["runs"] if ledger["runs"].get(r["run_id"], {}).get("status") in (None, "pending")]
        if not pending:
            continue
        est = sum(est_run(m, r) for r in pending)
        if stop or time.time() + est > deadline - m["reserve_s"]:
            stop = True
            for r in pending:
                ledger["runs"][r["run_id"]] = dict(status="skipped_deadline", block_id=b["block_id"])
            save()
            continue
        for r in pending:
            key = f"{r['instance']}_b{r['bank_seed']}"
            bank = ledger["banks"].get(key, {})
            if bank.get("status") != "done":
                ledger["runs"][r["run_id"]] = dict(status="skipped_no_bank", block_id=b["block_id"])
                save()
                continue
            r["_bank_path"] = os.path.join(ROOT, bank["path"])
            ledger["runs"][r["run_id"]] = dict(status="running", block_id=b["block_id"], start_wall=time.time())
            save()
            rec = execute(m, r, os.path.join(cdir, "runs", r["run_id"]), deadline)
            rec["block_id"] = b["block_id"]
            ledger["runs"][r["run_id"]] = rec
            save()
            print(f"[{time.strftime('%H:%M:%S')}] {r['run_id']} {rec['status']} cost={rec.get('validated_cost')} "
                  f"elapsed={rec['elapsed_s']:.1f}s budget_used={(time.time() - ledger['production_start_wall']) / 3600:.3f}h", flush=True)
    ledger["sessions"][-1]["end_wall"] = time.time()
    ledger["production_end_wall"] = time.time()
    save()
    export(m, cdir)


FIELDS = ["run_id", "block_id", "instance", "method", "workers", "seed", "bank_seed", "time_limit", "ledger_status", "solver_status",
          "termination", "validated_feasible", "best_cost", "reference_value", "reference_category", "gap_pct", "discovery_t",
          "first_feasible_t", "first_feasible_censored", "target_rel_0_hit_t", "target_rel_0.01_hit_t", "target_rel_0.02_hit_t",
          "target_rel_0.05_hit_t", "target_rel_0.1_hit_t", "search_wall_s", "init_s", "shutdown_s", "process_wall_s",
          "bank_generation_s", "end_to_end_charged_s", "aggregate_cpu_s", "coordinator_cpu_s", "workers_cpu_s",
          "coordinator_maxrss_bytes", "worker_maxrss_max_bytes", "task_results", "ts_iterations", "evaluations",
          "div_current_mean_total", "div_worker_best_mean_total", "div_population_mean_total", "pop_duplicates", "pop_novel_returns",
          "pop_feasible_returns", "pop_improved_over_parent", "worker_failures", "config_hash", "source_revision", "orch_elapsed_s"]


def export(m, cdir):
    ledger = json.load(open(os.path.join(cdir, "ledger.json")))
    rows = []
    for b in m["blocks"]:
        for r in b["runs"]:
            lr = ledger["runs"].get(r["run_id"], {})
            row = dict(run_id=r["run_id"], block_id=b["block_id"], instance=r["instance"], method=r["method"], workers=r["workers"],
                       seed=r["seed"], bank_seed=r["bank_seed"], time_limit=r["time_limit"], ledger_status=lr.get("status", "pending"),
                       validated_feasible=lr.get("validated_feasible"), orch_elapsed_s=lr.get("elapsed_s"))
            sp = os.path.join(cdir, "runs", r["run_id"], "run_summary.json")
            if os.path.exists(sp):
                s = json.load(open(sp))
                bf = s["best_feasible"]
                tg = {f"target_rel_{t['rel']:g}_hit_t": t["hit_t"] for t in s["targets"]}
                dv = s.get("last_diversity") or {}

                def mt(x):
                    return (x or {}).get("mean_total") if isinstance(x, dict) else None
                row.update(solver_status=s["status"], termination=s["termination_reason"], best_cost=bf["cost"],
                           reference_value=s["reference_value"], reference_category=s["reference_category"], gap_pct=bf["gap_pct"],
                           discovery_t=bf["discovery_t"], first_feasible_t=s["time_to_first_feasible"]["t"],
                           first_feasible_censored=s["time_to_first_feasible"]["censored"],
                           search_wall_s=s["timing"]["search_wall_s"], init_s=s["timing"]["init_s"], shutdown_s=s["timing"]["shutdown_s"],
                           process_wall_s=s["timing"]["process_wall_s"], bank_generation_s=s["timing"]["bank_generation_s_charged"],
                           end_to_end_charged_s=s["timing"]["end_to_end_charged_s"], aggregate_cpu_s=s["cpu"]["aggregate_cpu_s"],
                           coordinator_cpu_s=s["cpu"]["coordinator_user_s"] + s["cpu"]["coordinator_sys_s"],
                           workers_cpu_s=s["cpu"]["workers_user_s"] + s["cpu"]["workers_sys_s"],
                           coordinator_maxrss_bytes=s["memory"]["coordinator_maxrss_bytes"], worker_maxrss_max_bytes=s["memory"]["worker_maxrss_max_bytes"],
                           task_results=s["tasks"]["results"], ts_iterations=s["search_aggregate"]["iterations"],
                           evaluations=s["search_aggregate"]["evaluations"], div_current_mean_total=mt(dv.get("current_state")),
                           div_worker_best_mean_total=mt(dv.get("worker_best_feasible")), div_population_mean_total=mt(dv.get("population_feasible")),
                           pop_duplicates=s["population"]["duplicates"], pop_novel_returns=s["population"]["novel_returns"],
                           pop_feasible_returns=s["population"]["feasible_returns"], pop_improved_over_parent=s["population"]["improved_over_better_parent"],
                           worker_failures=len(s["worker_failures"]), config_hash=s["config_hash"], source_revision=s["source_revision"], **tg)
            rows.append(row)
    tmp = os.path.join(cdir, "runs.csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in FIELDS})
    os.replace(tmp, os.path.join(cdir, "runs.csv"))
    counts = {}
    for row in rows:
        counts[row["ledger_status"]] = counts.get(row["ledger_status"], 0) + 1
    end = ledger.get("production_end_wall") or time.time()
    atomic_json(os.path.join(cdir, "campaign_summary.json"), dict(
        schema_version="pvrptw-campaign-summary/1", campaign_id=ledger["campaign_id"], production_start_wall=ledger["production_start_wall"],
        production_end_wall=ledger.get("production_end_wall"), production_elapsed_s=end - ledger["production_start_wall"],
        budget_s=ledger["budget_s"], within_budget=(end - ledger["production_start_wall"]) <= ledger["budget_s"], run_status_counts=counts,
        sessions=ledger["sessions"]))
    print(json.dumps(counts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "export"])
    ap.add_argument("--manifest")
    ap.add_argument("--campaign-dir")
    a = ap.parse_args()
    if a.cmd == "plan":
        print(json.dumps(plan(load_manifest(a.manifest)), indent=1))
    elif a.cmd == "run":
        run_campaign(load_manifest(a.manifest), a.campaign_dir)
    else:
        export(load_manifest(a.manifest) if a.manifest else json.load(open(os.path.join(a.campaign_dir, "manifest_copy.json"))), a.campaign_dir)


if __name__ == "__main__":
    main()
