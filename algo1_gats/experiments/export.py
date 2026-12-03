"""Export of an experiment's results at several levels of detail (file schemas: data/README.md).

  <id>__runs.csv              one row per run (final best cost, gap, timing, CPU, throughput, diversity)
  <id>__trajectory.csv        best feasible cost of every run at the checkpoint times of the configuration
  <id>__incumbents.csv        every improvement of a run's best feasible cost (time, cost, worker)
  <id>__best_solutions.jsonl  the best solution (all routes, schedules) of every run, one JSON object per line
The trajectory of a run is computed from its events.jsonl (improvement / incumbent events, discovery time) and
cached in <id>__raw/<run_id>/trajectory_steps.json, so the export can be repeated without the large event logs.
"""
import json
import os

from utils import io, paths


def run_fields(targets):
    tf = [f"target_rel_{t:g}_hit_t" for t in targets]
    return (["experiment_id", "run_id", "block_id", "instance", "method", "workers", "time_limit_s", "worker_seconds", "replicate",
             "seed", "bank_seed", "variant", "ledger_status", "solver_status", "termination", "validated_feasible", "best_cost",
             "reference_value", "reference_category", "gap_pct", "discovery_t", "best_reported_cost", "first_feasible_t",
             "first_feasible_censored"] + tf +
            ["search_wall_s", "init_s", "shutdown_s", "process_wall_s", "bank_generation_s", "end_to_end_charged_s",
             "aggregate_cpu_s", "coordinator_cpu_s", "workers_cpu_s", "cores_busy", "ts_iterations", "ts_it_per_s",
             "ts_it_per_s_per_worker", "evaluations", "task_results", "coordinator_maxrss_bytes", "worker_maxrss_max_bytes",
             "div_current_mean_total", "div_worker_best_mean_total", "div_population_mean_total", "pop_duplicates",
             "pop_novel_returns", "pop_feasible_returns", "pop_improved_over_parent", "worker_failures", "load_avg_1m_start",
             "config_hash", "source_revision", "orch_elapsed_s"])


TRAJ_FIELDS = ["experiment_id", "run_id", "instance", "method", "workers", "time_limit_s", "replicate", "variant", "t_s",
               "worker_seconds_at_t", "best_cost", "gap_pct"]
INC_FIELDS = ["experiment_id", "run_id", "instance", "method", "workers", "time_limit_s", "replicate", "variant", "discovery_t",
              "receipt_t", "cost", "gap_pct", "worker", "event"]


def _gap(cost, ref):
    return None if cost is None or not ref else 100.0 * (cost - ref) / ref


def _mt(x):
    return x.get("mean_total") if isinstance(x, dict) else None


def incumbent_steps(run_dir):
    """Strictly improving (discovery_t, cost) steps of the run's best feasible cost, cached next to the raw log."""
    cache = os.path.join(run_dir, "trajectory_steps.json")
    evp = os.path.join(run_dir, "events.jsonl")
    if os.path.exists(cache) and (not os.path.exists(evp) or os.path.getmtime(cache) >= os.path.getmtime(evp)):
        return io.read_json(cache)["steps"]
    if not os.path.exists(evp):
        return []
    pts = []
    with open(evp, "rb") as f:
        for raw in f:
            if b'"ev":"improvement"' not in raw and b'"ev":"incumbent"' not in raw:
                continue
            try:
                e = json.loads(raw)
            except ValueError:
                continue
            if e.get("cost") is None or e.get("discovery_t") is None:
                continue
            pts.append((float(e["discovery_t"]), float(e["cost"]), e.get("receipt_t"), e.get("worker"), e["ev"]))
    pts.sort(key=lambda p: (p[0], p[1]))
    steps, best = [], None
    for t, c, rt, w, ev in pts:
        if best is None or c < best - 1e-9:
            best = c
            steps.append(dict(discovery_t=t, cost=c, receipt_t=rt, worker=w, event=ev))
    io.write_json(cache, dict(schema_version="a1-trajectory-steps/1", source="events.jsonl improvement+incumbent events", steps=steps))
    return steps


def checkpoints(rcfg, T):
    cps = [float(c) for c in rcfg["trajectory_checkpoints_s"] if c < T - 1e-9]
    return cps + [float(T)]


def export(rcfg, doc):
    exp = rcfg["experiment_id"]
    ledger = io.read_json(paths.data_file(exp, "ledger", "json"))
    targets = rcfg["_solver_base_flat"]["targets_rel"]
    rows, traj, incs, sols = [], [], [], []
    for b in doc["blocks"]:
        for r in b["runs"]:
            lr = ledger["runs"].get(r["run_id"], {})
            ref = rcfg["_instances"][r["instance"]].get("reference_value")
            ident = dict(experiment_id=exp, run_id=r["run_id"], instance=r["instance"], method=r["method"], workers=r["workers"],
                         time_limit_s=r["time_limit_s"], replicate=r["replicate"], variant=r["variant"])
            row = dict(ident, block_id=b["block_id"], worker_seconds=r["worker_seconds"], seed=r["seed"], bank_seed=r["bank_seed"],
                       ledger_status=lr.get("status", "pending"), validated_feasible=lr.get("validated_feasible"),
                       orch_elapsed_s=lr.get("elapsed_s"), reference_value=ref,
                       load_avg_1m_start=(lr.get("load_avg_start") or [None])[0])
            run_dir = os.path.join(paths.raw_dir(exp), r["run_id"])
            sp = os.path.join(run_dir, "run_summary.json")
            if os.path.exists(sp):
                s = io.read_json(sp)
                bf, tm, cpu = s["best_feasible"], s["timing"], s["cpu"]
                dv = s.get("last_diversity") or {}
                wcpu = cpu["workers_user_s"] + cpu["workers_sys_s"]
                its = s["search_aggregate"]["iterations"]
                wall = tm["search_wall_s"] or None
                row.update(solver_status=s["status"], termination=s["termination_reason"], best_cost=bf["cost"],
                           reference_category=s["reference_category"], gap_pct=bf["gap_pct"], discovery_t=bf["discovery_t"],
                           best_reported_cost=s.get("best_reported_cost"), first_feasible_t=s["time_to_first_feasible"]["t"],
                           first_feasible_censored=s["time_to_first_feasible"]["censored"], search_wall_s=tm["search_wall_s"],
                           init_s=tm["init_s"], shutdown_s=tm["shutdown_s"], process_wall_s=tm["process_wall_s"],
                           bank_generation_s=tm["bank_generation_s_charged"], end_to_end_charged_s=tm["end_to_end_charged_s"],
                           aggregate_cpu_s=cpu["aggregate_cpu_s"], coordinator_cpu_s=cpu["coordinator_user_s"] + cpu["coordinator_sys_s"],
                           workers_cpu_s=wcpu, cores_busy=wcpu / wall if wall else None, ts_iterations=its,
                           ts_it_per_s=its / wall if wall else None,
                           ts_it_per_s_per_worker=its / wall / r["workers"] if wall else None,
                           evaluations=s["search_aggregate"]["evaluations"], task_results=s["tasks"]["results"],
                           coordinator_maxrss_bytes=s["memory"]["coordinator_maxrss_bytes"],
                           worker_maxrss_max_bytes=s["memory"]["worker_maxrss_max_bytes"],
                           div_current_mean_total=_mt(dv.get("current_state")), div_worker_best_mean_total=_mt(dv.get("worker_best_feasible")),
                           div_population_mean_total=_mt(dv.get("population_feasible")), pop_duplicates=s["population"]["duplicates"],
                           pop_novel_returns=s["population"]["novel_returns"], pop_feasible_returns=s["population"]["feasible_returns"],
                           pop_improved_over_parent=s["population"]["improved_over_better_parent"],
                           worker_failures=len(s["worker_failures"]), config_hash=s["config_hash"], source_revision=s["source_revision"],
                           **{f"target_rel_{t['rel']:g}_hit_t": t["hit_t"] for t in s["targets"]})
                steps = incumbent_steps(run_dir)
                for st in steps:
                    incs.append(dict(ident, discovery_t=st["discovery_t"], receipt_t=st["receipt_t"], cost=st["cost"],
                                     gap_pct=_gap(st["cost"], ref), worker=st["worker"], event=st["event"]))
                k, best = 0, None
                for c in checkpoints(rcfg, r["time_limit_s"]):
                    while k < len(steps) and steps[k]["discovery_t"] <= c + 1e-9:
                        best = steps[k]["cost"]
                        k += 1
                    traj.append(dict(ident, t_s=c, worker_seconds_at_t=c * r["workers"], best_cost=best, gap_pct=_gap(best, ref)))
                solp = os.path.join(run_dir, "best_solution.json")
                if os.path.exists(solp):
                    sols.append(dict(ident, best_cost=bf["cost"], gap_pct=bf["gap_pct"], validated_feasible=lr.get("validated_feasible"),
                                     discovery_t=bf["discovery_t"], solution=io.read_json(solp)))
            rows.append(row)
    io.write_csv(paths.data_file(exp, "runs", "csv"), rows, run_fields(targets))
    io.write_csv(paths.data_file(exp, "trajectory", "csv"), traj, TRAJ_FIELDS)
    io.write_csv(paths.data_file(exp, "incumbents", "csv"), incs, INC_FIELDS)
    io.write_jsonl(paths.data_file(exp, "best_solutions", "jsonl"), sols)
    return rows, traj
