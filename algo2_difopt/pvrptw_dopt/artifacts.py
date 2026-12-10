"""Structured artifacts: events.jsonl writer, runs.csv rows, timing metrics (time-to-target with censoring,
fixed-budget quality), manifest helpers."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time


def _clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        try:
            return _clean(o.item())
        except Exception:  # noqa: BLE001
            return str(o)
    return o


class Events:
    """Append-only JSONL; t = seconds since stage start (time.monotonic), wall = UNIX time."""

    def __init__(self, path, t0=None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f = open(path, "a", buffering=1)
        self.t0 = t0 if t0 is not None else time.monotonic()
        self.lock = threading.Lock()
        self.closed = False

    def log(self, ev, **kw):
        if self.closed:
            return
        rec = dict(ev=ev, t=time.monotonic() - self.t0, wall=time.time())
        rec.update({k: v for k, v in kw.items() if k not in ("ev", "t", "wall")})  # reserved keys are never overwritten
        with self.lock:
            self.f.write(json.dumps(_clean(rec), separators=(",", ":")) + "\n")

    def close(self):
        if not self.closed:
            self.f.flush()
            os.fsync(self.f.fileno())
            self.f.close()
            self.closed = True


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_clean(obj), f, indent=1)
    os.replace(tmp, path)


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


def env_info(device_str):
    import numpy as np
    import scipy
    import torch
    info = dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(), torch=torch.__version__,
                numpy=np.__version__, scipy=scipy.__version__, device=device_str,
                mps_available=bool(torch.backends.mps.is_available()), cuda_available=bool(torch.cuda.is_available()),
                mps_fallback_env=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "unset (fallback disabled -> unsupported ops raise)"),
                torch_threads=torch.get_num_threads())
    try:
        info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        info["memsize"] = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return info


def source_revision(root):
    h = hashlib.sha256()
    for dp, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            if f.endswith(".py"):
                h.update(open(os.path.join(dp, f), "rb").read())
    return "py-src-sha256:" + h.hexdigest()[:16]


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


def write_csv(path, rows, fields):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    os.replace(tmp, path)
