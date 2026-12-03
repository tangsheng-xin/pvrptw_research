"""Result records of Algorithm-2 trials: one runs.csv row per trial, trajectory rows (best cost at fractions of
the trial latency), time-to-target with censoring, gaps."""
from __future__ import annotations

import hashlib
import json


def time_to_target(incumbents, target, limit):
    """incumbents: list of {t, cost} sorted by t. Censored (hit_t None) when never reached."""
    for inc in sorted(incumbents, key=lambda r: r["t"]):
        if inc["cost"] <= target + 1e-9:
            return dict(hit_t=inc["t"], censored=False, limit=limit)
    return dict(hit_t=None, censored=True, limit=limit)


def best_by(incumbents, T):
    c = [r["cost"] for r in incumbents if r["t"] <= T]
    return min(c) if c else None


def gap(c, ref):
    return None if (c is None or ref is None or ref <= 0) else 100.0 * (c - ref) / ref


RUN_FIELDS = ["trial_id", "stage", "phase", "group", "instance", "config_label", "config_hash", "init_family", "seed", "isolated",
              "device", "status", "max_steps", "steps", "queue_wait_s", "init_s", "shared_run_latency_s", "solver_latency_s",
              "gpu_share_s", "decode_repair_cpu_s", "decodes", "decodes_skipped", "feasible_found", "best_cost", "reference_value",
              "reference_category", "gap_pct", "t_target_ref", "t_target_ref_censored", "t_target_1pct", "t_target_1pct_censored",
              "t_target_5pct", "t_target_5pct_censored", "time_limit_s", "cost_at_25pct", "cost_at_50pct", "cost_at_100pct",
              "pre_repair_feasible_frac", "post_repair_feasible_frac", "mean_pre_repair_viol_load", "mean_pre_repair_viol_late",
              "repair_pattern_changes", "final_link", "final_rdisc", "final_pdisc"]


def trial_row(tr, stage, phase, device, inst_name):
    limit = (tr.last_done_t - tr.admit_t) if (tr.last_done_t and tr.admit_t) else None
    ref = tr.reference
    row = dict(trial_id=tr.trial_id, stage=stage, phase=phase, group=tr.group, instance=inst_name, config_label=tr.cfg.get("_label"),
               config_hash=hashlib.sha256(json.dumps({k: v for k, v in tr.cfg.items() if not k.startswith("_")}, sort_keys=True).encode()).hexdigest()[:12],
               init_family=tr.family, seed=tr.seed, isolated=tr.isolated, device=device, status=tr.status, max_steps=tr.max_steps,
               steps=tr.steps, queue_wait_s=(tr.admit_t - tr.submit_t) if tr.admit_t else None, init_s=tr.init_s,
               shared_run_latency_s=(tr.end_t - tr.admit_t) if (tr.end_t and tr.admit_t) else None, solver_latency_s=limit,
               gpu_share_s=tr.gpu_share_s, decode_repair_cpu_s=tr.decode_s, decodes=tr.decodes, decodes_skipped=tr.decodes_skipped,
               feasible_found=tr.best_cost is not None, best_cost=tr.best_cost, reference_value=ref, reference_category=tr.reference_category,
               gap_pct=gap(tr.best_cost, ref), time_limit_s=limit)
    if ref:
        for key, f in (("ref", 0.0), ("1pct", 0.01), ("5pct", 0.05)):
            tt = time_to_target(tr.incumbents, ref * (1 + f), limit)
            row[f"t_target_{key}"] = tt["hit_t"]
            row[f"t_target_{key}_censored"] = tt["censored"]
    if limit:
        for key, f in (("25pct", 0.25), ("50pct", 0.5), ("100pct", 1.0)):
            row[f"cost_at_{key}"] = best_by(tr.incumbents, f * limit)
    if tr.pre_repair:
        n = len(tr.pre_repair)
        row["pre_repair_feasible_frac"] = sum(1 for r in tr.pre_repair if r["pre"]["feasible"]) / n
        row["post_repair_feasible_frac"] = sum(1 for r in tr.pre_repair if r["post"]["feasible"]) / n
        row["mean_pre_repair_viol_load"] = sum(r["pre"]["violations"]["load"] for r in tr.pre_repair) / n
        row["mean_pre_repair_viol_late"] = sum(r["pre"]["violations"]["late"] for r in tr.pre_repair) / n
        row["repair_pattern_changes"] = sum(r["repair"]["pattern_changes"] for r in tr.pre_repair)
    if tr.last_terms:
        row["final_link"] = tr.last_terms.get("link"); row["final_rdisc"] = tr.last_terms.get("rdisc"); row["final_pdisc"] = tr.last_terms.get("pdisc")
    return row




TRAJ_FIELDS = ["trial_id", "phase", "instance", "config_label", "init_family", "seed", "frac_of_latency", "t_s", "best_cost", "gap_pct"]


def trajectory_rows(tr, phase, inst_name, fracs):
    """Best feasible cost of a trial at fixed fractions of its solver latency (credit time of decode jobs)."""
    limit = (tr.last_done_t - tr.admit_t) if (tr.last_done_t and tr.admit_t) else None
    out = []
    if not limit:
        return out
    for f in fracs:
        b = best_by(tr.incumbents, f * limit)
        out.append(dict(trial_id=tr.trial_id, phase=phase, instance=inst_name, config_label=tr.cfg.get("_label"), init_family=tr.family,
                        seed=tr.seed, frac_of_latency=f, t_s=f * limit, best_cost=b, gap_pct=gap(b, tr.reference)))
    return out
