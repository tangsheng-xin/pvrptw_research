"""Numerical summaries of an experiment (no plots). Which summaries are computed is set by the 'analysis'
section of the configuration:

  group_by            -> <id>__summary.csv (one row per group) and <id>__summary_trajectory.csv (group x time point)
  paired              -> paired comparisons between levels of one factor, matched on 'match_on'
                         (same instance / replicate => same seed bank and RNG seed), with exact two-sided sign tests
                         at the pair level and at the instance level (instance means)
  variant_selection   -> calibration decision: rank variants by mean metric within every 'rank_within' cell,
                         select the lowest mean rank per 'per' group, ties -> the variant marked default
Everything is also collected in <id>__summary.json. Failed or infeasible runs are counted, never dropped silently.
"""
import math
import statistics as st
from collections import defaultdict

from utils import env, io, paths

TARGET_KEYS = ("0.01", "0.02", "0.05", "0.1")


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2)


def stats(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return dict(n=0, mean=None, sd=None, median=None, min=None, max=None)
    return dict(n=len(v), mean=st.mean(v), sd=st.stdev(v) if len(v) > 1 else None, median=st.median(v), min=min(v), max=max(v))


def _sort_key(key):
    """Numbers sort numerically, everything else as text (so W = 2 comes before W = 10)."""
    return tuple((0, x, "") if isinstance(x, (int, float)) and not isinstance(x, bool) else (1, 0, str(x)) for x in key)


def _ok(r):
    return r["ledger_status"] == "done" and r.get("validated_feasible") is True


def group_table(rows, group_by):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in group_by)].append(r)
    out = []
    for key, rr in sorted(groups.items(), key=lambda kv: _sort_key(kv[0])):
        ok = [r for r in rr if _ok(r)]
        c, g = stats([r["best_cost"] for r in ok]), stats([r["gap_pct"] for r in ok])
        row = dict(zip(group_by, key), n_runs=len(rr), n_done=sum(1 for r in rr if r["ledger_status"] == "done"),
                   n_validated_feasible=len(ok),
                   best_cost_mean=c["mean"], best_cost_sd=c["sd"], best_cost_min=c["min"], best_cost_max=c["max"],
                   gap_pct_mean=g["mean"], gap_pct_sd=g["sd"], gap_pct_median=g["median"], gap_pct_min=g["min"], gap_pct_max=g["max"],
                   first_feasible_t_mean=stats([r["first_feasible_t"] for r in ok])["mean"],
                   ts_iterations_mean=stats([r["ts_iterations"] for r in ok])["mean"],
                   ts_it_per_s_mean=stats([r["ts_it_per_s"] for r in ok])["mean"],
                   ts_it_per_s_per_worker_mean=stats([r["ts_it_per_s_per_worker"] for r in ok])["mean"],
                   workers_cpu_s_mean=stats([r["workers_cpu_s"] for r in ok])["mean"],
                   cores_busy_mean=stats([r["cores_busy"] for r in ok])["mean"],
                   task_results_mean=stats([r["task_results"] for r in ok])["mean"],
                   div_current_mean=stats([r["div_current_mean_total"] for r in ok])["mean"],
                   div_worker_best_mean=stats([r["div_worker_best_mean_total"] for r in ok])["mean"],
                   div_population_mean=stats([r["div_population_mean_total"] for r in ok])["mean"])
        for t in TARGET_KEYS:
            hits = [r.get(f"target_rel_{t}_hit_t") for r in ok if r.get(f"target_rel_{t}_hit_t") is not None]
            row[f"target_rel_{t}_reached"] = len(hits)
            row[f"target_rel_{t}_median_hit_t"] = st.median(hits) if hits else None
        out.append(row)
    if "workers" in group_by:  # throughput relative to the smallest worker count of the same cell
        others = [k for k in group_by if k != "workers"]
        base = {}
        for row in out:
            k = tuple(row[x] for x in others)
            if row["ts_it_per_s_mean"] and (k not in base or row["workers"] < base[k][0]):
                base[k] = (row["workers"], row["ts_it_per_s_mean"])
        for row in out:
            b = base.get(tuple(row[x] for x in others))
            row["ts_speedup_vs_min_workers"] = row["ts_it_per_s_mean"] / b[1] if b and row["ts_it_per_s_mean"] else None
    return out


def group_fields(group_by):
    f = list(group_by) + ["n_runs", "n_done", "n_validated_feasible", "best_cost_mean", "best_cost_sd", "best_cost_min", "best_cost_max",
                          "gap_pct_mean", "gap_pct_sd", "gap_pct_median", "gap_pct_min", "gap_pct_max", "first_feasible_t_mean",
                          "ts_iterations_mean", "ts_it_per_s_mean", "ts_it_per_s_per_worker_mean"]
    if "workers" in group_by:
        f.append("ts_speedup_vs_min_workers")
    f += ["workers_cpu_s_mean", "cores_busy_mean", "task_results_mean", "div_current_mean", "div_worker_best_mean", "div_population_mean"]
    for t in TARGET_KEYS:
        f += [f"target_rel_{t}_reached", f"target_rel_{t}_median_hit_t"]
    return f


def trajectory_table(rows, traj, group_by):
    ok_ids = {r["run_id"] for r in rows if _ok(r)}
    groups = defaultdict(list)
    for t in traj:
        if t["run_id"] in ok_ids:
            groups[tuple(t[k] for k in group_by) + (t["t_s"],)].append(t)
    out = []
    for key, tt in sorted(groups.items(), key=lambda kv: _sort_key(kv[0])):
        c, g = stats([t["best_cost"] for t in tt]), stats([t["gap_pct"] for t in tt])
        out.append(dict(zip(group_by, key[:-1]), t_s=key[-1], n_runs=len(tt), n_with_feasible=c["n"], best_cost_mean=c["mean"],
                        gap_pct_mean=g["mean"], gap_pct_sd=g["sd"], gap_pct_min=g["min"], gap_pct_max=g["max"]))
    return out


def paired(rows, spec):
    factor, match_on, strat = spec["factor"], spec["match_on"], spec.get("stratify_by", [])
    cells = defaultdict(dict)
    for r in rows:
        if _ok(r):
            cells[tuple(r[k] for k in match_on)][r[factor]] = r
    out = []
    strata_values = sorted({tuple(r[k] for k in strat) for r in rows}, key=_sort_key) if strat else [()]
    scopes = [(dict(zip(strat, sv)), sv) for sv in strata_values] + ([({k: "all" for k in strat}, None)] if strat else [])
    for a, b in spec["levels"]:
        for label, sv in scopes:
            diffs, w, l, t = [], 0, 0, 0
            inst = defaultdict(list)
            for key, lv in cells.items():
                kd = dict(zip(match_on, key))
                if sv is not None and tuple(kd[k] for k in strat) != sv:
                    continue
                if a in lv and b in lv:
                    d = 100.0 * (lv[a]["best_cost"] - lv[b]["best_cost"]) / lv[b]["best_cost"]
                    diffs.append(d)
                    inst[kd["instance"]].append(d)
                    if d < -1e-9:
                        w += 1
                    elif d > 1e-9:
                        l += 1
                    else:
                        t += 1
            iw = sum(1 for v in inst.values() if st.mean(v) < 0)
            il = sum(1 for v in inst.values() if st.mean(v) > 0)
            out.append(dict(factor=factor, a=a, b=b, **label, n_pairs=len(diffs),
                            mean_rel_diff_pct=st.mean(diffs) if diffs else None, median_rel_diff_pct=st.median(diffs) if diffs else None,
                            wins_a=w, losses_a=l, ties=t, sign_test_p_pairs=sign_test(w, l),
                            per_instance_mean_rel_diff_pct={k: st.mean(v) for k, v in sorted(inst.items())},
                            instance_wins_a=iw, instance_losses_a=il, sign_test_p_instances=sign_test(iw, il),
                            definition=f"100*(cost[{factor}={a}] - cost[{factor}={b}])/cost[{factor}={b}] within pairs matched on "
                                       f"{match_on}; negative = {a} better"))
    return out


def variant_selection(rows, rcfg, spec):
    metric = spec["metric"]
    out = []
    per_groups = defaultdict(list)
    for r in rows:
        if _ok(r):
            per_groups[tuple(r[k] for k in spec["per"])].append(r)
    variants = {v["label"]: v for v in rcfg["variants"]}
    base = rcfg["_solver_base_flat"]
    for pkey, rr in sorted(per_groups.items()):
        cells = defaultdict(lambda: defaultdict(list))
        for r in rr:
            cells[tuple(r[k] for k in spec["rank_within"])][r["variant"]].append(r[metric])
        ranks = defaultdict(list)
        means = {}
        for ck, vv in cells.items():
            m = {v: st.mean(x) for v, x in vv.items()}
            means[str(ck)] = m
            order = sorted(m.values())
            for v, val in m.items():  # average rank for ties
                pos = [i + 1 for i, o in enumerate(order) if abs(o - val) <= 1e-9]
                ranks[v].append(st.mean(pos))
        mean_rank = {v: st.mean(x) for v, x in ranks.items()}
        if not mean_rank:
            continue
        best = min(mean_rank.values())
        tied = [v for v, x in mean_rank.items() if abs(x - best) <= 1e-9]
        defaults = [v for v in tied if variants[v].get("default")]
        sel = defaults[0] if (len(tied) > 1 and defaults) else sorted(tied)[0]
        ov = variants[sel]["_overrides_flat"]
        out.append(dict(**dict(zip(spec["per"], pkey)), variants=sorted(mean_rank), mean_rank=mean_rank, mean_metric_by_cell=means,
                        selected=sel, tie=len(tied) > 1, selected_overrides=ov,
                        solver_base_values={k: base.get(k) for k in ov},
                        matches_solver_base=all(_same(base.get(k), v) for k, v in ov.items()),
                        rule=f"lowest mean rank of mean {metric} over {spec['rank_within']} cells; ties -> default variant"))
    return out


def _same(a, b):
    try:
        return abs(float(a) - float(b)) <= 1e-12
    except (TypeError, ValueError):
        return a == b


def summarize(rcfg, doc, rows, traj):
    exp, A = rcfg["experiment_id"], rcfg["analysis"]
    gb = A["group_by"]
    groups = group_table(rows, gb)
    io.write_csv(paths.data_file(exp, "summary", "csv"), groups, group_fields(gb))
    ttab = trajectory_table(rows, traj, gb)
    io.write_csv(paths.data_file(exp, "summary_trajectory", "csv"), ttab,
                 list(gb) + ["t_s", "n_runs", "n_with_feasible", "best_cost_mean", "gap_pct_mean", "gap_pct_sd", "gap_pct_min", "gap_pct_max"])
    ledger = io.read_json(paths.data_file(exp, "ledger", "json"))
    counts = defaultdict(int)
    for r in rows:
        counts[r["ledger_status"]] += 1
    cores = env.physical_cores()
    over = sorted({w for w in rcfg["workers"] if cores and w > cores})
    out = dict(schema_version="a1-summary/2", experiment_id=exp, title=rcfg["title"], question=rcfg["question"],
               design_sha256=doc["design_sha256"], status_counts=dict(counts),
               not_validated=[r["run_id"] for r in rows if r["ledger_status"] == "done" and r.get("validated_feasible") is not True],
               elapsed_s=ledger.get("elapsed_s"), within_budget=(ledger.get("elapsed_s") or 0) <= rcfg["budget_s"],
               physical_cores=cores, workers_levels=rcfg["workers"],
               oversubscription_note=(f"W = {over} exceed the {cores} physical cores of this machine: worker processes share cores, "
                                      f"so more workers do not add CPU time at a fixed wall-clock limit (see cores_busy_mean)") if over else None,
               metric=A["metric"], group_by=gb, groups=groups,
               paired=[p for spec in A.get("paired") or [] for p in paired(rows, spec)],
               variant_selection=variant_selection(rows, rcfg, A["variant_selection"]) if A.get("variant_selection") else None)
    io.write_json(paths.data_file(exp, "summary", "json"), out)
    return out


def print_summary(s):
    print(f"== {s['experiment_id']}: {s['status_counts']}  not validated: {len(s['not_validated'])}")
    for g in s["groups"]:
        key = " ".join(f"{k}={g[k]}" for k in s["group_by"])
        gm = g["gap_pct_mean"]
        print(f"  {key:38s} n={g['n_validated_feasible']}/{g['n_runs']} cost={_f(g['best_cost_mean'])} gap={_f(gm, 3)}"
              f"±{_f(g['gap_pct_sd'], 3)} it/s={_f(g['ts_it_per_s_mean'], 0)} cores={_f(g['cores_busy_mean'], 2)}")
    for p in s["paired"]:
        extra = {k: v for k, v in p.items() if k not in ("factor", "a", "b", "definition", "per_instance_mean_rel_diff_pct", "n_pairs",
                                                        "mean_rel_diff_pct", "median_rel_diff_pct", "wins_a", "losses_a", "ties",
                                                        "sign_test_p_pairs", "instance_wins_a", "instance_losses_a", "sign_test_p_instances")}
        print(f"  {p['factor']} {p['a']} vs {p['b']} {extra}: n={p['n_pairs']} mean={_f(p['mean_rel_diff_pct'], 3)}% "
              f"W/L={p['wins_a']}/{p['losses_a']} p={_f(p['sign_test_p_pairs'], 3)}")
    for v in s.get("variant_selection") or []:
        print(f"  selection {v.get('method')}: {v['selected']} mean_rank={v['mean_rank']} matches_solver_base={v['matches_solver_base']}")
    if s.get("oversubscription_note"):
        print("  NOTE:", s["oversubscription_note"])


def _f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"
