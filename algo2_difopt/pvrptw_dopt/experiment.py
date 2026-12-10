"""Stage drivers (spec section C): device pilot, Stage-2 tuning / combination / held-out robustness with
baselines and isolation timing, export of all artifacts. Stage 3 requires rented GPU resources (see autodl.py).
"""
from __future__ import annotations

import concurrent.futures as cf
import copy
import json
import math
import multiprocessing as mp
import os
import random
import statistics
import time

import numpy as np
import torch

from . import artifacts as A
from .decode import construct_random, improve, pattern_local_search, repair
from .instance import load_cordeau
from .optimizer import BASE_CONFIG, INIT_FAMILIES, Batch
from .scheduler import Scheduler, Trial
from .validate import evaluate, solution_json

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # pvrptw_research/


def pick_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def load_refs():
    return json.load(open(os.path.join(ROOT, "data", "references", "pvrptw_references.json")))["instances"]


def load_instances(keys):
    out = {}
    for k in keys:
        out[k] = load_cordeau(os.path.join(ROOT, "data", "instances", "cordeau2001_pvrptw", f"{k}.txt"))
    return out


# ---------------------------------------------------------------- device / batching pilot
def device_pilot(inst, devices, batch_sizes, steps=30, events=None):
    res = []
    for dev in devices:
        for B in batch_sizes:
            try:
                bt = Batch(inst, B, dev)
                for b in range(B):
                    cfg = dict(BASE_CONFIG); cfg["_label"] = "pilot"
                    bt.admit(b, f"p{b}", cfg, "random_diffuse", b)
                bt.opt_step()  # warm-up
                if dev.type == "mps":
                    torch.mps.synchronize()
                t0 = time.monotonic()
                for _ in range(steps):
                    bt.opt_step()
                if dev.type == "mps":
                    torch.mps.synchronize()
                dt = (time.monotonic() - t0) / steps
                r = dict(device=dev.type, batch=B, step_s=dt, candidate_steps_per_s=B / dt, ok=True)
            except Exception as e:  # noqa: BLE001
                r = dict(device=dev.type, batch=B, ok=False, error=repr(e)[:500])
            res.append(r)
            if events:
                events.log("device_pilot", **r)
            print(r, flush=True)
    return res


# ---------------------------------------------------------------- discrete baselines (CPU processes)
def baseline_job(inst, kind, seed, budget_s):
    rng = random.Random(seed)
    t0 = time.monotonic()
    deadline = t0 + budget_s
    best, best_sol, inc, starts = None, None, [], 0
    while time.monotonic() < deadline:
        starts += 1
        pat, routes = construct_random(inst, rng)
        rp, rr, st = repair(inst, pat, routes, rng, deadline=deadline, pattern_changes=(kind == "multistart"))
        if kind == "multistart":
            for _ in range(3):
                if time.monotonic() >= deadline:
                    break
                rp, rr = pattern_local_search(inst, rp, rr, rng, deadline, st)
                rrl = {d: list(rr[d]) + [[] for _ in range(inst.M - len(rr[d]))] for d in range(inst.D)}
                improve(inst, rrl, [0], deadline, st)
                rr = {d: [r for r in rrl[d] if r] for d in range(inst.D)}
        ev = evaluate(inst, rp, rr)
        t = time.monotonic() - t0
        if ev["feasible"] and t <= budget_s + 1e-9 and (best is None or ev["cost"] < best - 1e-9):
            best, best_sol = ev["cost"], solution_json(inst, rp, rr, extra=dict(baseline=kind, seed=seed, credit_t=t))
            inc.append(dict(t=t, cost=best))
    return dict(kind=kind, seed=seed, budget_s=budget_s, best=best, incumbents=inc, starts=starts, solution=best_sol,
                wall_s=time.monotonic() - t0)


# ---------------------------------------------------------------- ranking rule (predeclared)
def rank_key(rows):
    """(success count desc, mean best cost over successful seeds asc)."""
    succ = [r["best_cost"] for r in rows if r["best_cost"] is not None]
    return (-len(succ), statistics.mean(succ) if succ else math.inf)


class Stage2:
    def __init__(self, cfgpath, outdir):
        self.C = json.load(open(cfgpath))
        self.out = outdir
        os.makedirs(os.path.join(outdir, "solutions"), exist_ok=True)
        self.t0 = time.monotonic()
        # one hard stage deadline, measured from the recorded stage start (which precedes the device pilot)
        start_wall = self.C.get("stage_start_wall") or time.time()
        self.wall0 = start_wall
        self.deadline = self.t0 + (start_wall + self.C["stage_deadline_h"] * 3600 - time.time())
        self.events = A.Events(os.path.join(outdir, "events.jsonl"), self.t0)
        self.device = pick_device(self.C["device"])
        self.refs = load_refs()
        keys = self.C["dev_instances"] + self.C["heldout_instances"] + self.C.get("aux_heldout", [])
        self.instances = load_instances(keys)
        self.rows, self.trials = [], []
        self.tuning = dict(baseline_config=None, individual=[], combinations=[], selected=None)
        self.baselines = []
        self.config_changes = []
        self.events.log("stage_start", stage=2, deadline_s=self.C["stage_deadline_h"] * 3600, device=str(self.device),
                        config=self.C)

    def phase_deadline(self, minutes_from_now):
        return min(self.deadline, time.monotonic() + 60 * minutes_from_now)

    def cfg(self, label, **over):
        c = dict(BASE_CONFIG)
        c.update(self.C.get("base_overrides", {}))
        c.update(over)
        c["steps"] = self.C["steps"]
        c["decode_every"] = self.C["decode_every"]
        c["_label"] = label
        return c

    def make_trials(self, phase, inst_key, cfgs, families, seeds, isolated=False):
        ref = self.refs.get(inst_key, {})
        out = []
        for c in cfgs:
            for fam in families:
                for s in seeds:
                    tid = f"s2_{phase}_{inst_key}_{c['_label']}_{fam}_s{s}" + ("_iso" if isolated else "")
                    out.append(Trial(trial_id=tid, instance_key=inst_key, cfg=c, family=fam, seed=s, max_steps=c["steps"],
                                     max_seconds=self.C["max_seconds_per_trial"], out_dir=os.path.join(self.out, "checkpoints"),
                                     group=phase, reference=ref.get("reference_value") if ref.get("directly_comparable") else None,
                                     reference_category=ref.get("reference_category", "none") if ref.get("directly_comparable") else "none",
                                     isolated=isolated))
        return out

    def run_trials(self, phase, trials, deadline, max_batch=None, init_conc=None, adaptive=True):
        sch = Scheduler(self.instances, self.device, self.events, stage_deadline=deadline, reserve_s=self.C["reserve_s"],
                        hard_deadline=self.deadline - 60, cpu_workers=self.C["cpu_workers"], decode_queue=self.C["decode_queue"],
                        max_batch=max_batch or self.C["max_batch"], init_concurrency=init_conc or self.C["init_concurrency"],
                        repair_seconds=self.C["repair_seconds"], adaptive=adaptive)
        by_inst = {}
        for tr in trials:
            by_inst.setdefault(tr.instance_key, []).append(tr)
        try:
            for k, grp in by_inst.items():
                sch.run_group(grp)
        finally:
            sch.close()
        for tr in sch.done:
            row = A.trial_row(tr, 2, phase, self.device.type, tr.instance_key)
            self.rows.append(row)
            self.trials.append(tr)
            if tr.best_solution:
                A.atomic_json(os.path.join(self.out, "solutions", f"{tr.trial_id}.json"), tr.best_solution)
        self.export()
        return [A.trial_row(tr, 2, phase, self.device.type, tr.instance_key) for tr in sch.done]

    # ---------------------------------------------- phases
    def run(self):
        C = self.C
        dev = C["dev_instances"][0]
        fam = C["tuning_family"]
        # individual sensitivity
        base = self.cfg("baseline")
        self.tuning["baseline_config"] = base
        cfgs = [base]
        for p, vals in C["sweep"].items():
            for v in vals:
                cfgs.append(self.cfg(f"{p}={v}", **{p: v}))
        dl = self.phase_deadline(C["caps_min"]["individual"])
        rows = self.run_trials("individual", self.make_trials("individual", dev, cfgs, [fam], C["seeds_tuning"]), dl)
        res = {}
        for r in rows:
            res.setdefault(r["config_label"], []).append(r)
        for lab, rr in res.items():
            self.tuning["individual"].append(dict(label=lab, success=-rank_key(rr)[0], mean_best=rank_key(rr)[1],
                                                  seeds=[dict(seed=r["seed"], best=r["best_cost"], status=r["status"]) for r in rr]))
        base_key = rank_key(res.get("baseline", []))
        better = []
        for p, vals in C["sweep"].items():
            cand = [(rank_key(res[f"{p}={v}"]), v) for v in vals if f"{p}={v}" in res]
            cand = [c for c in cand if c[0] < base_key]
            if cand:
                better.append((min(cand)[0], p, min(cand)[1]))
        better.sort()
        self.events.log("individual_summary", improving=[dict(param=p, value=v, key=list(k)) for k, p, v in better])
        # combinations of individually improving settings (evaluated, never assumed)
        combos = []
        if len(better) >= 2:
            combos.append(("combo_top2", {better[0][1]: better[0][2], better[1][1]: better[1][2]}))
        if len(better) >= 3:
            combos.append(("combo_top3", {b[1]: b[2] for b in better[:3]}))
            combos.append(("combo_all", {b[1]: b[2] for b in better}))
        allres = dict(res)
        if combos and time.monotonic() < self.deadline - 600:
            ccfgs = [self.cfg(lab, **ov) for lab, ov in combos]
            rows = self.run_trials("combination", self.make_trials("combination", dev, ccfgs, [fam], C["seeds_tuning"]),
                                   self.phase_deadline(C["caps_min"]["combination"]))
            cres = {}
            for r in rows:
                cres.setdefault(r["config_label"], []).append(r)
            for lab, ov in combos:
                rr = cres.get(lab, [])
                self.tuning["combinations"].append(dict(label=lab, overrides=ov, success=-rank_key(rr)[0], mean_best=rank_key(rr)[1],
                                                        seeds=[dict(seed=r["seed"], best=r["best_cost"]) for r in rr]))
                allres[lab] = rr
        # selection: best observed configuration on the development instance (frozen afterwards)
        sel = min(allres.items(), key=lambda kv: rank_key(kv[1]))[0]
        over = {}
        if sel != "baseline":
            if sel.startswith("combo"):
                over = [c for c in combos if c[0] == sel][0][1]
            else:
                p, v = sel.split("=")
                over = {p: float(v)}
        frozen = self.cfg("frozen", **over)
        self.tuning["selected"] = dict(label=sel, overrides=over, config=frozen, rule="(success count desc, mean best cost asc) over tuning seeds")
        self.events.log("config_frozen", label=sel, overrides=over)
        self.export()
        # held-out robustness: all initialisation families x final seeds (identical settings, matched seeds)
        dl = self.phase_deadline(C["caps_min"]["heldout"])
        tr = []
        for k in C["heldout_instances"] + C.get("aux_heldout", []):
            tr += self.make_trials("heldout", k, [frozen], INIT_FAMILIES, C["seeds_final"])
        rows = self.run_trials("heldout", tr, dl)
        # isolation subset (contention measurement): same frozen config, batch of one
        iso = self.make_trials("isolation", C["heldout_instances"][0], [frozen], [fam], C["seeds_final"][:2], isolated=True)
        self.run_trials("isolation", iso, self.phase_deadline(8), max_batch=1, init_conc=1, adaptive=False)
        # discrete baselines with comparable end-to-end budgets (median frozen solver latency on that instance)
        for k in C["heldout_instances"] + C.get("aux_heldout", []):
            lat = [r["solver_latency_s"] for r in rows if r["instance"] == k and r["solver_latency_s"]]
            budget = float(np.median(lat)) if lat else 60.0
            if time.monotonic() + budget + 30 > self.deadline - C["reserve_s"]:
                self.events.log("baseline_skipped", instance=k, reason="stage deadline")
                continue
            jobs = []
            with cf.ProcessPoolExecutor(max_workers=C["cpu_workers"], mp_context=mp.get_context("spawn")) as ex:
                for kind in ("random_construction", "multistart"):
                    for s in C["seeds_final"]:
                        jobs.append(ex.submit(baseline_job, self.instances[k], kind, s, budget))
                for j in jobs:
                    r = j.result()
                    ref = self.refs.get(k, {})
                    refv = ref.get("reference_value") if ref.get("directly_comparable") else None
                    rec = dict(instance=k, kind=r["kind"], seed=r["seed"], budget_s=r["budget_s"], best=r["best"], starts=r["starts"],
                               gap_pct=A.gap(r["best"], refv), incumbents=r["incumbents"],
                               t_target_5pct=A.time_to_target(r["incumbents"], refv * 1.05, r["budget_s"]) if refv else None)
                    self.baselines.append(rec)
                    self.events.log("baseline_result", **{kk: vv for kk, vv in rec.items() if kk != "incumbents"})
                    if r["solution"]:
                        A.atomic_json(os.path.join(self.out, "solutions", f"s2_baseline_{k}_{r['kind']}_s{r['seed']}.json"), r["solution"])
        self.export(final=True)

    # ---------------------------------------------- export
    def export(self, final=False):
        A.write_csv(os.path.join(self.out, "runs.csv"), self.rows, A.RUN_FIELDS)
        A.atomic_json(os.path.join(self.out, "tuning_summary.json"), dict(schema_version="a2-tuning/1", **self.tuning,
                                                                             config_changes=self.config_changes))
        rob = []
        for k in self.C["heldout_instances"] + self.C.get("aux_heldout", []):
            for fam in INIT_FAMILIES:
                rr = [r for r in self.rows if r["phase"] == "heldout" and r["instance"] == k and r["init_family"] == fam]
                if not rr:
                    continue
                costs = [r["best_cost"] for r in rr if r["best_cost"] is not None]
                lat = [r["solver_latency_s"] for r in rr if r["solver_latency_s"]]
                rob.append(dict(instance=k, method="difopt_frozen", init_family=fam, n=len(rr), success_rate=len(costs) / len(rr),
                                mean_cost=statistics.mean(costs) if costs else None, sd_cost=statistics.stdev(costs) if len(costs) > 1 else None,
                                min_cost=min(costs) if costs else None, max_cost=max(costs) if costs else None,
                                mean_gap_pct=statistics.mean([r["gap_pct"] for r in rr if r["gap_pct"] is not None]) if costs and rr[0]["reference_value"] else None,
                                mean_solver_latency_s=statistics.mean(lat) if lat else None, sd_solver_latency_s=statistics.stdev(lat) if len(lat) > 1 else None))
            for kind in ("random_construction", "multistart"):
                bb = [b for b in self.baselines if b["instance"] == k and b["kind"] == kind]
                if not bb:
                    continue
                costs = [b["best"] for b in bb if b["best"] is not None]
                rob.append(dict(instance=k, method=f"baseline_{kind}", init_family="n/a", n=len(bb), success_rate=len(costs) / len(bb),
                                mean_cost=statistics.mean(costs) if costs else None, sd_cost=statistics.stdev(costs) if len(costs) > 1 else None,
                                min_cost=min(costs) if costs else None, max_cost=max(costs) if costs else None,
                                mean_gap_pct=statistics.mean([b["gap_pct"] for b in bb if b["gap_pct"] is not None]) if costs and bb[0]["gap_pct"] is not None else None,
                                mean_solver_latency_s=bb[0]["budget_s"], sd_solver_latency_s=None))
        A.write_csv(os.path.join(self.out, "robustness_summary.csv"), rob,
                    ["instance", "method", "init_family", "n", "success_rate", "mean_cost", "sd_cost", "min_cost", "max_cost", "mean_gap_pct",
                     "mean_solver_latency_s", "sd_solver_latency_s"])
        A.atomic_json(os.path.join(self.out, "baselines.json"), self.baselines)
        el = time.time() - self.wall0  # measured from the recorded stage start (includes pilot/setup)
        A.atomic_json(os.path.join(self.out, "stage_status.json"), dict(stage=2, stage_start_wall=self.wall0, elapsed_s=el,
                                                                          deadline_s=self.C["stage_deadline_h"] * 3600, final=final,
                                                                          within_limit=el <= self.C["stage_deadline_h"] * 3600))
        if final:
            self.events.log("stage_end", elapsed_s=time.monotonic() - self.t0)
            self.events.close()
