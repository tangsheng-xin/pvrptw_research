"""Execution of one experiment: design file, persistent ledger, seed banks, solver runs, validation.

Budget rules (all values from the configuration):
  * the experiment start (wall clock) is written once to the ledger and never reset; deadline = start + budget_s;
    resuming an interrupted experiment keeps the clock (interruption time counts against the budget);
  * every solver run receives --set deadline_unix=<deadline> (cooperative stop) and is killed by this process
    (external watchdog) if it exceeds time_limit + watchdog_margin_s;
  * runs found 'running' when resuming are marked 'interrupted' and are not retried;
  * stop policy: blocks run in design order; a block starts only if its estimate fits before deadline - reserve_s,
    otherwise it and all later blocks are 'skipped_deadline' (the deadline never removes single methods of a block).
Resuming requires an identical design (same configuration, solver parameters, instance table and solver source
revision); otherwise the experiment must be restarted with --fresh.
"""
import os
import shutil
import signal
import subprocess
import time

from utils import env, io, paths, recovery
from utils import validator as V

from . import design as D
from . import solver_cli as S

LEDGER_SCHEMA = "a1-ledger/2"
DESIGN_SCHEMA = "a1-design/2"


def design_document(cfg, rcfg, blocks):
    public_cfg = io.strip_comments({k: v for k, v in cfg.items() if not k.startswith("_")})
    doc = dict(
        schema_version=DESIGN_SCHEMA, experiment_id=cfg["experiment_id"], title=cfg["title"], question=cfg["question"],
        config_file=os.path.relpath(cfg["_path"], paths.ALGO_ROOT), config_sha256=cfg["_sha256"], config=public_cfg,
        solver_base_file=os.path.relpath(rcfg["_solver_base_path"], paths.ALGO_ROOT), solver_base_sha256=rcfg["_solver_base_sha256"],
        solver_base=rcfg["_solver_base_flat"], instance_table_sha256=rcfg["_instance_table_sha256"], instances=rcfg["_instances"],
        workers_resolved=rcfg["workers"], workers_provenance=rcfg["_workers_provenance"],
        solver_source_revision=S.source_revision(), estimate=D.estimate(rcfg, blocks), blocks=blocks,
    )
    doc["design_sha256"] = io.sha256_json({k: doc[k] for k in ("config_sha256", "solver_base_sha256", "instance_table_sha256",
                                                                 "workers_resolved", "solver_source_revision", "blocks")})
    return doc


def execute_run(rcfg, run, run_dir, bank_path, deadline):
    os.makedirs(run_dir, exist_ok=True)
    args = S.solve_cmd(rcfg, run, run_dir, bank_path, deadline)
    limit = run["time_limit_s"] + rcfg["watchdog_margin_s"]
    limit = min(limit, max(1.0, deadline - time.time() + 5))
    t0w, t0 = time.time(), time.monotonic()
    load0 = env.load_average()
    with open(os.path.join(run_dir, "stdout.txt"), "w") as fo, open(os.path.join(run_dir, "stderr.txt"), "w") as fe:
        p = subprocess.Popen(args, stdout=fo, stderr=fe, start_new_session=True, cwd=paths.ALGO_ROOT)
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
        try:  # no orphaned worker may survive a run
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    rec = dict(status=status, exit_code=rc, start_wall=t0w, end_wall=time.time(), elapsed_s=time.monotonic() - t0,
               load_avg_start=load0, command=" ".join(args))
    sp = os.path.join(run_dir, "run_summary.json")
    if os.path.exists(sp):
        s = io.read_json(sp)
        rec["solver_status"] = s["status"]
        rec["termination"] = s["termination_reason"]
        solp = os.path.join(run_dir, "best_solution.json")
        if os.path.exists(solp):
            inst = V.read_instance(S.instance_file(rcfg, run["instance"]))
            val = V.validate(inst, io.read_json(solp))
            io.write_json(os.path.join(run_dir, "validation.json"), val)
            rec["validated_feasible"] = val["feasible"]
            rec["validated_cost"] = val["objective_recomputed"]
        else:
            rec["validated_feasible"] = None
        if rc != 0 and status == "done":
            rec["status"] = "failed"
    else:
        rec["status"] = "failed" if status == "done" else status
        rec["recovery"] = recovery.recover(run_dir)
        io.write_json(os.path.join(run_dir, "recovery.json"), rec["recovery"])
    return rec


def ensure_banks(rcfg, blocks, ledger, deadline, save):
    os.makedirs(paths.bank_dir(rcfg["experiment_id"]), exist_ok=True)
    for inst, seed in D.banks_needed(blocks):
        key = f"{inst}_b{seed}"
        path = os.path.join(paths.bank_dir(rcfg["experiment_id"]), f"{rcfg['experiment_id']}__bank_{key}.bank")
        if ledger["banks"].get(key, {}).get("status") == "done" and os.path.exists(path):
            continue
        if time.time() > deadline - rcfg["reserve_s"]:
            ledger["banks"][key] = dict(status="skipped_deadline")
            save()
            continue
        t0w, t0 = time.time(), time.monotonic()
        p = S.run_in_root(S.bank_cmd(rcfg, inst, seed, path), capture_output=True, text=True, timeout=900)
        st = io.read_json(path + ".json")["stats"] if p.returncode == 0 else None
        ledger["banks"][key] = dict(status="done" if p.returncode == 0 else "failed", path=os.path.relpath(path, paths.ALGO_ROOT),
                                    start_wall=t0w, elapsed_s=time.monotonic() - t0,
                                    generation_time_s=st.get("generation_time_s") if st else None, stderr=p.stderr[-2000:])
        save()
        print(f"[{time.strftime('%H:%M:%S')}] bank {key}: {ledger['banks'][key]['status']} ({ledger['banks'][key]['elapsed_s']:.1f}s)", flush=True)


def run(cfg, rcfg, fresh=False):
    """Run (or resume) all pending runs of the experiment. Returns the design document."""
    exp = cfg["experiment_id"]
    edir = paths.experiment_dir(exp)
    if fresh and os.path.isdir(edir):
        shutil.rmtree(edir)
    os.makedirs(edir, exist_ok=True)
    blocks = D.expand(rcfg)
    doc = design_document(cfg, rcfg, blocks)
    dpath, lpath = paths.data_file(exp, "design", "json"), paths.data_file(exp, "ledger", "json")
    now = time.time()
    if os.path.exists(lpath):
        ledger = io.read_json(lpath)
        if ledger["design_sha256"] != doc["design_sha256"]:
            raise SystemExit(f"{exp}: the design changed since this experiment started (config, solver parameters, instance "
                             f"table, selected workers or solver source). Re-run with --fresh to discard the old data.")
        for rr in ledger["runs"].values():
            if rr.get("status") == "running":
                rr["status"] = "interrupted"
        ledger["sessions"].append(dict(start_wall=now, end_wall=None, environment_load=env.load_average()))
    else:
        io.write_json(dpath, doc)
        ledger = dict(schema_version=LEDGER_SCHEMA, experiment_id=exp, design_sha256=doc["design_sha256"], start_wall=now,
                      budget_s=rcfg["budget_s"], deadline_wall=now + rcfg["budget_s"],
                      interruption_policy="interruption wall time counts against the budget; runs found 'running' on resume are "
                                          "marked 'interrupted' and not retried",
                      stop_policy="blocks in design order; a block starts only if its estimate fits before deadline - reserve_s; "
                                  "otherwise the remaining blocks are skipped",
                      sessions=[dict(start_wall=now, end_wall=None, environment_load=env.load_average())], banks={}, runs={},
                      environment=env.environment())
    deadline = ledger["deadline_wall"]

    def save():
        ledger["elapsed_s"] = time.time() - ledger["start_wall"]
        io.write_json(lpath, ledger)

    save()
    est = doc["estimate"]
    print(f"[{time.strftime('%H:%M:%S')}] {exp}: {est['runs']} runs in {est['blocks']} blocks, estimated {est['est_total_h']:.2f} h "
          f"(budget {rcfg['budget_s'] / 3600:.2f} h)", flush=True)
    ensure_banks(rcfg, blocks, ledger, deadline, save)
    stop = False
    for b in blocks:
        pending = [r for r in b["runs"] if ledger["runs"].get(r["run_id"], {}).get("status") in (None, "pending")]
        if not pending:
            continue
        est_b = sum(r["time_limit_s"] + rcfg["est_overhead_s"] for r in pending)
        if stop or time.time() + est_b > deadline - rcfg["reserve_s"]:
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
            ledger["runs"][r["run_id"]] = dict(status="running", block_id=b["block_id"], start_wall=time.time())
            save()
            rec = execute_run(rcfg, r, os.path.join(paths.raw_dir(exp), r["run_id"]), os.path.join(paths.ALGO_ROOT, bank["path"]), deadline)
            rec["block_id"] = b["block_id"]
            ledger["runs"][r["run_id"]] = rec
            save()
            print(f"[{time.strftime('%H:%M:%S')}] {exp} {r['run_id']} {rec['status']} cost={rec.get('validated_cost')} "
                  f"feasible={rec.get('validated_feasible')} elapsed={rec['elapsed_s']:.1f}s "
                  f"used={(time.time() - ledger['start_wall']) / 3600:.3f}h", flush=True)
    ledger["sessions"][-1]["end_wall"] = time.time()
    ledger["end_wall"] = time.time()
    save()
    return doc
