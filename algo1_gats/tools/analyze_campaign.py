#!/usr/bin/env python3
"""Numerical summary of a campaign (no plots). Reads runs.csv + run directories; writes analysis.json.

Statistics: per-instance means; paired differences within (instance, replicate) blocks (shared bank and seed);
exact two-sided sign tests at the PAIR level and at the INSTANCE level (instance means), because replicate
seeds of one instance are not independent benchmark instances. Failed / infeasible runs are counted, never
dropped silently.
Usage: python3 -I analyze_campaign.py CAMPAIGN_DIR
"""
import csv
import json
import math
import os
import statistics as S
import sys
from collections import defaultdict


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return min(1.0, p)


def summarize(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return dict(n=0)
    return dict(n=len(v), mean=S.mean(v), sd=S.stdev(v) if len(v) > 1 else None, min=min(v), max=max(v))


def main(cdir):
    rows = list(csv.DictReader(open(os.path.join(cdir, "runs.csv"))))
    for r in rows:
        for k in ("best_cost", "gap_pct", "workers", "time_limit", "seed", "first_feasible_t", "div_current_mean_total", "div_worker_best_mean_total",
                  "div_population_mean_total", "aggregate_cpu_s", "ts_iterations", "task_results", "target_rel_0.01_hit_t", "target_rel_0.02_hit_t",
                  "target_rel_0.05_hit_t", "target_rel_0.1_hit_t", "pop_duplicates", "pop_novel_returns", "pop_improved_over_parent"):
            r[k] = fnum(r.get(k))
    out = dict(schema_version="a1-analysis/1", status_counts=defaultdict(int))
    for r in rows:
        out["status_counts"][r["ledger_status"]] += 1
        if r["ledger_status"] == "done" and r["validated_feasible"] != "True":
            out.setdefault("not_validated", []).append(r["run_id"])
    main_rows = [r for r in rows if r["run_id"].startswith("main_") and r["ledger_status"] == "done"]
    # ---- per instance x method
    per = defaultdict(list)
    for r in main_rows:
        per[(r["instance"], r["method"])].append(r)
    table = []
    for (inst, m), rr in sorted(per.items()):
        tt = {}
        for tkey in ("0.01", "0.02", "0.05", "0.1"):
            hits = [r[f"target_rel_{tkey}_hit_t"] for r in rr if r[f"target_rel_{tkey}_hit_t"] is not None]
            tt[tkey] = dict(reached=len(hits), of=len(rr), median_hit_t=S.median(hits) if hits else None)
        table.append(dict(instance=inst, method=m, runs=len(rr), feasible=sum(1 for r in rr if r["best_cost"] is not None),
                          cost=summarize([r["best_cost"] for r in rr]), gap_pct=summarize([r["gap_pct"] for r in rr]), time_to_target=tt,
                          first_feasible_t=summarize([r["first_feasible_t"] for r in rr]),
                          div_current=summarize([r["div_current_mean_total"] for r in rr]),
                          div_worker_best=summarize([r["div_worker_best_mean_total"] for r in rr]),
                          div_population=summarize([r["div_population_mean_total"] for r in rr]),
                          ts_iterations=summarize([r["ts_iterations"] for r in rr]), cpu_s=summarize([r["aggregate_cpu_s"] for r in rr])))
    out["main_table"] = table
    # ---- paired comparisons (same instance, replicate)
    blk = defaultdict(dict)
    for r in main_rows:
        blk[(r["instance"], int(r["seed"]))][r["method"]] = r
    pairs = {}
    for a, b in (("D", "A"), ("D", "B"), ("D", "C"), ("C", "A"), ("B", "A"), ("C", "B")):
        diffs, w, l, t = [], 0, 0, 0
        inst_means = defaultdict(list)
        for (inst, rep), ms in blk.items():
            if a in ms and b in ms and ms[a]["best_cost"] is not None and ms[b]["best_cost"] is not None:
                d = 100 * (ms[a]["best_cost"] - ms[b]["best_cost"]) / ms[b]["best_cost"]
                diffs.append(d)
                inst_means[inst].append(d)
                if d < -1e-9: w += 1
                elif d > 1e-9: l += 1
                else: t += 1
        iw = sum(1 for v in inst_means.values() if S.mean(v) < 0)
        il = sum(1 for v in inst_means.values() if S.mean(v) > 0)
        pairs[f"{a}_vs_{b}"] = dict(
            definition=f"relative cost difference 100*({a}-{b})/{b} within paired blocks; negative = {a} better",
            n_pairs=len(diffs), mean_rel_diff_pct=S.mean(diffs) if diffs else None, median_rel_diff_pct=S.median(diffs) if diffs else None,
            wins=w, losses=l, ties=t, sign_test_p_pairs=sign_test(w, l),
            per_instance_mean_rel_diff_pct={k: S.mean(v) for k, v in sorted(inst_means.items())},
            instance_wins=iw, instance_losses=il, sign_test_p_instances=sign_test(iw, il),
            caveat="pairs within an instance share the instance; the instance-level test is the conservative one")
    out["paired"] = pairs
    # ---- scaling (A, D on scaling instances: W=1,4 from scale_*, W=10 from main)
    sc = defaultdict(list)
    scale_inst = sorted({r["instance"] for r in rows if r["run_id"].startswith("scale_")})
    for r in rows:
        if r["ledger_status"] != "done" or r["instance"] not in scale_inst or r["method"] not in ("A", "D"):
            continue
        if r["run_id"].startswith("scale_") or r["run_id"].startswith("main_"):
            sc[(r["instance"], r["method"], int(r["workers"]))].append(r)
    out["scaling_fixed_wall"] = [dict(instance=k[0], method=k[1], workers=k[2], gap_pct=summarize([r["gap_pct"] for r in v]),
                                      ts_iterations=summarize([r["ts_iterations"] for r in v]), cpu_s=summarize([r["aggregate_cpu_s"] for r in v]))
                                 for k, v in sorted(sc.items())]
    # ---- fixed aggregate CPU budget: W=4,T=120 (scale runs) vs W=10,T=48 (cpu runs)
    cpu = defaultdict(list)
    for r in rows:
        if r["ledger_status"] != "done":
            continue
        if r["run_id"].startswith("cpu_"):
            cpu[(r["instance"], r["method"], "W10_T48")].append(r)
        if r["run_id"].startswith("scale_") and int(r["workers"]) == 4:
            cpu[(r["instance"], r["method"], "W4_T120")].append(r)
    out["fixed_cpu_budget"] = [dict(instance=k[0], method=k[1], config=k[2], gap_pct=summarize([r["gap_pct"] for r in v]),
                                    cpu_s=summarize([r["aggregate_cpu_s"] for r in v])) for k, v in sorted(cpu.items())]
    # ---- ablation E vs A, D (main runs) on ablation instances
    ab = defaultdict(list)
    abl_inst = sorted({r["instance"] for r in rows if r["run_id"].startswith("abl_")})
    for r in rows:
        if r["ledger_status"] == "done" and r["instance"] in abl_inst and (r["run_id"].startswith("abl_") or (r["run_id"].startswith("main_") and int(r["seed"]) <= 3)):
            ab[(r["instance"], r["method"])].append(r)
    out["ablation_xinit"] = [dict(instance=k[0], method=k[1], gap_pct=summarize([r["gap_pct"] for r in v]),
                                  div_worker_best=summarize([r["div_worker_best_mean_total"] for r in v])) for k, v in sorted(ab.items())]
    # ---- diversity summary across main runs per method
    out["diversity_by_method"] = {m: dict(current=summarize([r["div_current_mean_total"] for r in main_rows if r["method"] == m]),
                                          worker_best=summarize([r["div_worker_best_mean_total"] for r in main_rows if r["method"] == m]),
                                          population=summarize([r["div_population_mean_total"] for r in main_rows if r["method"] == m]))
                                  for m in "ABCD"}
    out["status_counts"] = dict(out["status_counts"])
    json.dump(out, open(os.path.join(cdir, "analysis.json"), "w"), indent=1)
    # concise console report
    print("status:", out["status_counts"])
    for t in table:
        g = t["gap_pct"]
        print(f"{t['instance']} {t['method']} runs={t['runs']} feas={t['feasible']} gap mean={g.get('mean', float('nan')):.3f} sd={g.get('sd') or 0:.3f} "
              f"min={g.get('min', float('nan')):.3f}  div_cur={t['div_current'].get('mean')}  div_best={t['div_worker_best'].get('mean')}")
    for k, v in pairs.items():
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ("definition", "caveat", "per_instance_mean_rel_diff_pct")})


if __name__ == "__main__":
    main(sys.argv[1])
