"""Stage-2 experiment workflow (spec section C): device/batching pilot, tuning (individual sensitivity and
combinations) on the development instance, held-out robustness over all initialisation families, isolation
timing, discrete baselines with comparable budgets, and export of all results to data/<id>/<id>__*.
Every parameter value comes from the configuration file (configs/a2_stage2.json); this module only contains the
workflow. Stage 3 (rented GPU) is experiments/stage3.py, orchestrated by experiments/stage3_remote.py.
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

from algorithms.core.decode import construct_random, improve, pattern_local_search, repair
from algorithms.core.optimizer import INIT_FAMILIES, Batch
from algorithms.core.scheduler import Scheduler, Trial
from algorithms.core.validate import evaluate, solution_json
from algorithms.preprocessing.instance import load_cordeau
from utils import env, io, paths
from utils.io import Events

from . import records as R


def pick_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def load_refs():
    return io.read_json(paths.REFERENCES_FILE)["instances"]


def load_instances(keys):
    return {k: load_cordeau(paths.instance_file(k)) for k in keys}


# ---------------------------------------------------------------- device / batching pilot
def device_pilot(inst, devices, batch_sizes, steps, base_cfg, events=None):
    res = []
    for dev in devices:
        for B in batch_sizes:
            try:
                bt = Batch(inst, B, dev)
                for b in range(B):
                    cfg = dict(base_cfg); cfg["_label"] = "pilot"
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
    def __init__(self, cfg, start_wall):
        self.C = cfg
        self.exp = cfg["experiment_id"]
        self.out = paths.experiment_dir(self.exp)
        os.makedirs(self.out, exist_ok=True)
        self.t0 = time.monotonic()
        # one hard stage deadline, measured from the recorded stage start (which precedes the device pilot)
        self.wall0 = start_wall
        self.deadline = self.t0 + (start_wall + self.C["stage_deadline_h"] * 3600 - time.time())
        self.events = Events(self.f("events", "jsonl"), self.t0)
        self.device = pick_device(self.C["device"])
        self.refs = load_refs()
        keys = self.C["dev_instances"] + self.C["heldout_instances"] + self.C.get("aux_heldout", [])
        self.instances = load_instances(keys)
        self.rows, self.trials, self.traj = [], [], []
        self.tuning = dict(baseline_config=None, individual=[], combinations=[], selected=None)
        self.baselines, self.baseline_solutions = [], []
        self.config_changes = []
        self.events.log("stage_start", stage=2, deadline_s=self.C["stage_deadline_h"] * 3600, device=str(self.device),
                        config={k: v for k, v in self.C.items() if not k.startswith("_")})

    def f(self, content, ext=None):
        return paths.data_file(self.exp, content, ext)

    def phase_deadline(self, minutes_from_now):
        return min(self.deadline, time.monotonic() + 60 * minutes_from_now)

    def cfg(self, label, **over):
        c = dict(self.C["_solver"])  # shared solver parameters + experiment overrides
        c.update(over)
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
                                     max_seconds=self.C["max_seconds_per_trial"], out_dir=self.f("checkpoints"),
                                     group=phase, reference=ref.get("reference_value") if ref.get("directly_comparable") else None,
                                     reference_category=ref.get("reference_category", "none") if ref.get("directly_comparable") else "none",
                                     isolated=isolated))
        return out

    def run_trials(self, phase, trials, deadline, max_batch=None, init_conc=None, adaptive=True):
        sch = Scheduler(self.instances, self.device, self.events, stage_deadline=deadline, reserve_s=self.C["reserve_s"],
                        hard_deadline=self.deadline - self.C["hard_deadline_margin_s"], cpu_workers=self.C["cpu_workers"], decode_queue=self.C["decode_queue"],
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
            row = R.trial_row(tr, 2, phase, self.device.type, tr.instance_key)
            self.rows.append(row)
            self.trials.append((phase, tr))
            self.traj += R.trajectory_rows(tr, phase, tr.instance_key, self.C["trajectory_fracs"])
        self.export()
        return [R.trial_row(tr, 2, phase, self.device.type, tr.instance_key) for tr in sch.done]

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
        if combos and time.monotonic() < self.deadline - self.C["combination_min_remaining_s"]:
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
        self.run_trials("isolation", iso, self.phase_deadline(C["isolation_cap_min"]), max_batch=1, init_conc=1, adaptive=False)
        # discrete baselines with comparable end-to-end budgets (median frozen solver latency on that instance)
        for k in C["heldout_instances"] + C.get("aux_heldout", []):
            lat = [r["solver_latency_s"] for r in rows if r["instance"] == k and r["solver_latency_s"]]
            budget = float(np.median(lat)) if lat else float(C["baseline_default_budget_s"])
            if time.monotonic() + budget + C["baseline_deadline_margin_s"] > self.deadline - C["reserve_s"]:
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
                               gap_pct=R.gap(r["best"], refv), incumbents=r["incumbents"],
                               t_target_5pct=R.time_to_target(r["incumbents"], refv * 1.05, r["budget_s"]) if refv else None)
                    self.baselines.append(rec)
                    self.events.log("baseline_result", **{kk: vv for kk, vv in rec.items() if kk != "incumbents"})
                    if r["solution"]:
                        self.baseline_solutions.append(dict(trial_id=f"s2_baseline_{k}_{r['kind']}_s{r['seed']}", phase="baseline",
                                                            instance=k, best_cost=r["best"], solution=r["solution"]))
        self.export(final=True)

    # ---------------------------------------------- export
    def export(self, final=False):
        io.write_csv(self.f("runs", "csv"), self.rows, R.RUN_FIELDS)
        io.write_csv(self.f("trajectory", "csv"), self.traj, R.TRAJ_FIELDS)
        io.write_jsonl(self.f("best_solutions", "jsonl"),
                       [dict(trial_id=tr.trial_id, phase=ph, instance=tr.instance_key, init_family=tr.family, seed=tr.seed,
                             best_cost=tr.best_cost, solution=tr.best_solution) for ph, tr in self.trials if tr.best_solution]
                       + self.baseline_solutions)
        io.atomic_json(self.f("tuning", "json"), dict(schema_version="a2-tuning/1", **self.tuning, config_changes=self.config_changes))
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
        io.write_csv(self.f("summary", "csv"), rob,
                    ["instance", "method", "init_family", "n", "success_rate", "mean_cost", "sd_cost", "min_cost", "max_cost", "mean_gap_pct",
                     "mean_solver_latency_s", "sd_solver_latency_s"])
        io.atomic_json(self.f("baselines", "json"), self.baselines)
        el = time.time() - self.wall0  # measured from the recorded stage start (includes pilot/setup)
        io.atomic_json(self.f("status", "json"), dict(stage=2, stage_start_wall=self.wall0, elapsed_s=el,
                                                                          deadline_s=self.C["stage_deadline_h"] * 3600, final=final,
                                                                          within_limit=el <= self.C["stage_deadline_h"] * 3600))
        if final:
            self.events.log("stage_end", elapsed_s=time.monotonic() - self.t0)
            self.events.close()


# ---------------------------------------------------------------- entry point (stage clock, pilot, device choice)
def design_document(cfg, extra=None):
    refs = io.read_json(paths.REFERENCES_FILE)
    d = dict(schema_version="a2-design/1", experiment_id=cfg["experiment_id"], title=cfg["title"], question=cfg["question"],
             config_file=os.path.relpath(cfg["_path"], paths.ALGO_ROOT), config_sha256=cfg["_sha256"],
             config={k: v for k, v in cfg.items() if not k.startswith("_")}, solver=cfg["_solver"],
             solver_base_sha256=cfg["_solver_base_sha256"], created_wall=time.time(),
             source_revision=env.source_revision(paths.ALGORITHM_DIR, paths.EXPERIMENT_DIR),
             environment=env.env_info(str(pick_device(cfg["device"]))),
             dataset_manifest_sha256=io.sha256_file(paths.DATASET_MANIFEST), references=refs["source"],
             normalization=dict(travel="L_travel / cost_scale, cost_scale = mean depot distance", time="time / time_scale, time_scale = max_d H_d",
                                capacity="(W - Q)/Q", aggregates="sums over index sets (as specified); per-candidate losses summed over the batch"),
             nondeterminism="MPS/CUDA reductions may be non-deterministic; scipy assignment and Python repair are deterministic given seeds")
    if extra:
        d.update(extra)
    return d


def run(cfg, fresh=False):
    """Run Stage 2. The stage clock starts BEFORE the device pilot and is never reset when resuming."""
    import shutil
    exp = cfg["experiment_id"]
    out = paths.experiment_dir(exp)
    if fresh and os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    sf = paths.data_file(exp, "start_wall", "txt")
    if os.path.exists(sf):
        with open(sf, encoding="utf-8") as fh:
            start = float(fh.read())
    else:
        start = time.time()
        with open(sf, "w", encoding="utf-8") as fh:
            fh.write(repr(start))
    dev0 = cfg["dev_instances"][0]
    inst = load_instances([dev0])[dev0]
    devs = [torch.device("cpu")] + ([torch.device("mps")] if torch.backends.mps.is_available() else []) + \
           ([torch.device("cuda")] if torch.cuda.is_available() else [])
    res = device_pilot(inst, devs, cfg["pilot_batch_sizes"], cfg["pilot_steps"], cfg["_solver"])
    io.atomic_json(paths.data_file(exp, "device_pilot", "json"), dict(instance=dev0, results=res))
    ok = [r for r in res if r.get("ok") and r["batch"] <= cfg["max_batch"]]
    best = max(ok, key=lambda r: r["candidate_steps_per_s"])
    if cfg["device"] == "auto":
        choice = dict(chosen=best["device"], at_batch=best["batch"], candidate_steps_per_s=best["candidate_steps_per_s"],
                      rule="device with the highest measured candidate-steps/s at any batch <= max_batch")
    else:
        choice = dict(chosen=cfg["device"], rule="fixed by the configuration")
    run_cfg = dict(cfg, device=choice["chosen"])
    io.atomic_json(paths.data_file(exp, "design", "json"), design_document(run_cfg, dict(stage_start_wall=start, device_choice=choice)))
    print("device choice:", choice, flush=True)
    s = Stage2(run_cfg, start)
    s.run()
    io.atomic_json(paths.data_file(exp, "design", "json"),
                   design_document(run_cfg, dict(stage_start_wall=start, device_choice=choice, stage_end_wall=time.time())))
    st = io.read_json(paths.data_file(exp, "status", "json"))
    print("stage elapsed (incl. pilot): %.1f s; within limit: %s" % (time.time() - start, st["within_limit"]))
    return st
