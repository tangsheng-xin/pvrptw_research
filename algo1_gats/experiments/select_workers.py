"""Worker-count selection from the worker-scaling and fixed-budget experiments (analysis configuration).

Decision rule (all parameters from the configuration):
 1. for every (source experiment, instance, method) cell, rank the candidate worker counts by the mean of
    `metric` over the cell's validated runs (1 = best; ties share the average rank);
 2. preferred W of an instance = lowest mean rank over its cells (ties -> `tie_break`);
 3. if all instances prefer the same W, select it; otherwise select the preferred W of the largest instance,
    instances being compared lexicographically on `instance_size_keys` (larger first). Instances that are tied
    in size are pooled (mean rank over all their cells).
Outputs: <id>__decision.json (selected W, rationale, per-instance preferences) and <id>__ranks.csv (every cell).
"""
import os
import statistics as st
from collections import defaultdict

from utils import env, io, paths


def _ranks(means):
    order = sorted(means.values())
    return {w: st.mean([i + 1 for i, o in enumerate(order) if abs(o - v) <= 1e-12]) for w, v in means.items()}


def _pick(mean_rank, tie_break):
    best = min(mean_rank.values())
    tied = sorted(w for w, r in mean_rank.items() if abs(r - best) <= 1e-12)
    if tie_break == "fewer_workers":
        return tied[0], len(tied) > 1
    if tie_break == "more_workers":
        return tied[-1], len(tied) > 1
    raise ValueError(f"unknown tie_break {tie_break}")


def run(cfg, rcfg):
    exp, metric, cand = cfg["experiment_id"], cfg["metric"], rcfg["workers"]
    rows_out, cells = [], defaultdict(dict)
    throughput = defaultdict(list)
    for src in cfg["sources"]:
        p = paths.data_file(src, "runs", "csv")
        if not os.path.exists(p):
            raise SystemExit(f"{exp}: source data {os.path.relpath(p, paths.ALGO_ROOT)} missing (run {src} first)")
        rows = [r for r in io.read_csv(p) if r["ledger_status"] == "done" and r["validated_feasible"] is True
                and r["method"] in cfg["methods"] and r["workers"] in cand]
        by = defaultdict(list)
        for r in rows:
            by[(r["instance"], r["method"], r["workers"])].append(r)
            throughput[(src, r["workers"])].append(r["cores_busy"])
        for inst, m in sorted({(k[0], k[1]) for k in by}):
            means = {w: st.mean([r[metric] for r in by[(inst, m, w)]]) for w in cand if by.get((inst, m, w))}
            if len(means) < 2:
                continue
            rk = _ranks(means)
            cells[inst][(src, m)] = rk
            for w in cand:
                rr = by.get((inst, m, w), [])
                vals = [r[metric] for r in rr]
                rows_out.append(dict(source=src, instance=inst, method=m, workers=w, n_runs=len(rr), metric=metric,
                                     metric_mean=st.mean(vals) if vals else None, metric_sd=st.stdev(vals) if len(vals) > 1 else None,
                                     cores_busy_mean=st.mean([r["cores_busy"] for r in rr]) if rr else None, rank=rk.get(w)))
    if not cells:
        raise SystemExit(f"{exp}: no usable runs in the source experiments")
    sizes = {i: rcfg["_instances_all"][i] for i in cells}
    prefs = {}
    for inst, cc in cells.items():
        mr = {w: st.mean([rk[w] for rk in cc.values() if w in rk]) for w in cand}
        w, tie = _pick(mr, cfg["tie_break"])
        prefs[inst] = dict(preferred_workers=w, tie=tie, mean_rank=mr, cells=len(cc),
                           size={k: sizes[inst][k] for k in cfg["instance_size_keys"]})
    distinct = sorted({p["preferred_workers"] for p in prefs.values()})
    if len(distinct) == 1:
        selected, how = distinct[0], "all instances prefer the same number of workers"
        basis = sorted(prefs)
    else:
        key = lambda i: tuple(sizes[i][k] for k in cfg["instance_size_keys"])  # noqa: E731
        top = max(key(i) for i in prefs)
        basis = sorted(i for i in prefs if key(i) == top)
        if len(basis) == 1:
            selected = prefs[basis[0]]["preferred_workers"]
            how = f"instances disagree; the largest instance ({basis[0]}) decides"
        else:
            mr = {w: st.mean([rk[w] for i in basis for rk in cells[i].values() if w in rk]) for w in cand}
            selected, _ = _pick(mr, cfg["tie_break"])
            how = (f"instances disagree and the largest instances {basis} are tied on {cfg['instance_size_keys']}; "
                   f"their cells are pooled (pooled mean ranks {mr})")
    cores = env.physical_cores()
    dec = dict(schema_version="a1-worker-selection/1", experiment_id=exp, selected_workers=selected, candidate_workers=cand,
               decision=how, decision_basis_instances=basis, metric=metric, methods=cfg["methods"], sources=cfg["sources"],
               instance_size_keys=cfg["instance_size_keys"], tie_break=cfg["tie_break"], per_instance=prefs,
               source_sha256={s: io.sha256_file(paths.data_file(s, "runs", "csv")) for s in cfg["sources"]},
               cores_busy_by_source_and_workers={f"{s}|W{w}": st.mean([x for x in v if x is not None]) for (s, w), v in sorted(throughput.items())},
               physical_cores=cores,
               oversubscription_note=(f"candidate W above {cores} physical cores share CPU cores on this machine"
                                      if cores and max(cand) > cores else None),
               config_sha256=cfg["_sha256"])
    os.makedirs(paths.experiment_dir(exp), exist_ok=True)
    io.write_csv(paths.data_file(exp, "ranks", "csv"), rows_out,
                 ["source", "instance", "method", "workers", "n_runs", "metric", "metric_mean", "metric_sd", "cores_busy_mean", "rank"])
    io.write_json(paths.data_file(exp, "decision", "json"), dec)
    print(f"== {exp}: selected W = {selected} ({how})")
    for i, p in sorted(prefs.items()):
        print(f"  {i}: preferred W={p['preferred_workers']} mean ranks={p['mean_rank']} size={p['size']}")
    return dec
