"""Stage-3 experiment (runs ON the rented GPU machine; started by experiments/stage3_remote.py).

Question: does the configuration frozen in Stage 2 scale to the larger published instances listed in
configs/a2_stage3.json? Every (instance, initialisation family, seed) trial uses the frozen configuration
unchanged (plus the experiment's 'solver_overrides', empty by default); trials of one instance share the GPU through
the scheduler (algorithms/core/scheduler.py). A short device pilot records throughput per batch size first.

Input : data/a2_stage3/a2_stage3__frozen_config.json (written by the local workflow from Stage-2 tuning.json).
Output: data/a2_stage3/a2_stage3__{design.json, device_pilot.json, events.jsonl, runs.csv, trajectory.csv,
        best_solutions.jsonl, summary.csv, status.json, checkpoints/}  (schemas in data/README.md).
All parameter values come from the configuration; this module only contains the workflow.
"""
from __future__ import annotations

import os
import signal
import statistics
import threading
import time

import torch

from algorithms.core.scheduler import Scheduler, Trial
from utils import io, paths
from utils.io import Events

from . import records as R
from .stage2 import design_document, device_pilot, load_instances, load_refs, pick_device


def frozen_config(cfg):
    path = paths.data_file(cfg["experiment_id"], "frozen_config", "json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: Stage 3 needs the configuration frozen by {cfg['frozen_config_from']}")
    doc = io.read_json(path)
    solver = dict(doc["config"])
    solver.update(cfg.get("solver_overrides") or {})
    solver["_label"] = "frozen" + ("+overrides" if cfg.get("solver_overrides") else "")
    return solver, doc


class Stage3:
    def __init__(self, cfg, solver, start_wall, deadline_s):
        self.C, self.solver, self.exp = cfg, solver, cfg["experiment_id"]
        os.makedirs(paths.experiment_dir(self.exp), exist_ok=True)
        self.t0 = time.monotonic()
        self.wall0 = start_wall
        self.deadline = self.t0 + deadline_s
        self.events = Events(self.f("events", "jsonl"), self.t0)
        self.device = pick_device(cfg["device"])
        self.refs = load_refs()
        self.instances = load_instances(cfg["instances"])
        self.rows, self.trials, self.traj, self.done_instances = [], [], [], []
        self.events.log("stage_start", stage=3, deadline_s=deadline_s, device=str(self.device),
                        config={k: v for k, v in cfg.items() if not k.startswith("_")})

    def f(self, content, ext=None):
        return paths.data_file(self.exp, content, ext)

    def make_trials(self, key):
        ref = self.refs.get(key, {})
        comparable = bool(ref.get("directly_comparable"))
        out = []
        for fam in self.C["init_families"]:
            for s in self.C["seeds"]:
                out.append(Trial(trial_id=f"s3_{key}_{fam}_s{s}", instance_key=key, cfg=self.solver, family=fam, seed=s,
                                 max_steps=self.solver["steps"], max_seconds=self.C["max_seconds_per_trial"], out_dir=self.f("checkpoints"),
                                 group="final", reference=ref.get("reference_value") if comparable else None,
                                 reference_category=ref.get("reference_category", "none") if comparable else "none"))
        return out

    def run(self):
        C = self.C
        sch = Scheduler(self.instances, self.device, self.events, stage_deadline=self.deadline - C["hard_deadline_margin_s"],
                        reserve_s=C["reserve_s"], hard_deadline=self.deadline, cpu_workers=C["cpu_workers"],
                        decode_queue=C["decode_queue"], max_batch=C["max_batch"], init_concurrency=C["init_concurrency"],
                        repair_seconds=C["repair_seconds"], adaptive=True)
        interrupted = None
        try:
            for key in C["instances"]:
                if time.monotonic() >= self.deadline - C["hard_deadline_margin_s"] - C["reserve_s"]:
                    self.events.log("instance_skipped", instance=key, reason="stage deadline")
                    continue
                n_before = len(sch.done)
                sch.run_group(self.make_trials(key))
                for tr in sch.done[n_before:]:
                    self.rows.append(R.trial_row(tr, 3, "final", self.device.type, tr.instance_key))
                    self.trials.append(tr)
                    self.traj += R.trajectory_rows(tr, "final", tr.instance_key, C["trajectory_fracs"])
                self.done_instances.append(key)
                self.export()
        except BaseException as e:  # noqa: BLE001 - SIGTERM from the local workflow at the rental cap, Ctrl+C
            interrupted = e
            self.events.log("interrupted", error=f"{type(e).__name__}: {e}")
        finally:
            sch.close()
        self.export(final=interrupted is None, interrupted=interrupted)
        if interrupted is not None:
            raise interrupted

    def export(self, final=False, interrupted=None):
        io.write_csv(self.f("runs", "csv"), self.rows, R.RUN_FIELDS)
        io.write_csv(self.f("trajectory", "csv"), self.traj, R.TRAJ_FIELDS)
        io.write_jsonl(self.f("best_solutions", "jsonl"),
                       [dict(trial_id=tr.trial_id, phase="final", instance=tr.instance_key, init_family=tr.family, seed=tr.seed,
                             best_cost=tr.best_cost, solution=tr.best_solution) for tr in self.trials if tr.best_solution])
        summ = []
        for key in self.C["instances"]:
            for fam in self.C["init_families"]:
                rr = [r for r in self.rows if r["instance"] == key and r["init_family"] == fam]
                if not rr:
                    continue
                costs = [r["best_cost"] for r in rr if r["best_cost"] is not None]
                gaps = [r["gap_pct"] for r in rr if r["gap_pct"] is not None]
                lat = [r["solver_latency_s"] for r in rr if r["solver_latency_s"]]
                summ.append(dict(instance=key, init_family=fam, n=len(rr), success_rate=len(costs) / len(rr),
                                 mean_cost=statistics.mean(costs) if costs else None,
                                 sd_cost=statistics.stdev(costs) if len(costs) > 1 else None,
                                 min_cost=min(costs) if costs else None, max_cost=max(costs) if costs else None,
                                 mean_gap_pct=statistics.mean(gaps) if gaps else None, min_gap_pct=min(gaps) if gaps else None,
                                 mean_solver_latency_s=statistics.mean(lat) if lat else None,
                                 mean_steps=statistics.mean([r["steps"] for r in rr])))
        io.write_csv(self.f("summary", "csv"), summ,
                     ["instance", "init_family", "n", "success_rate", "mean_cost", "sd_cost", "min_cost", "max_cost", "mean_gap_pct",
                      "min_gap_pct", "mean_solver_latency_s", "mean_steps"])
        el = time.time() - self.wall0
        io.atomic_json(self.f("status", "json"), dict(stage=3, stage_start_wall=self.wall0, elapsed_s=el, final=final,
                                                      interrupted=None if interrupted is None else type(interrupted).__name__,
                                                      instances_done=self.done_instances, instances=self.C["instances"],
                                                      trials_done=len(self.rows), device=self.device.type,
                                                      within_limit=el <= self.C["stage_deadline_h"] * 3600 + 60))
        if final or interrupted is not None:
            self.events.log("stage_end", elapsed_s=time.monotonic() - self.t0)
            self.events.close()


def run(cfg, deadline_s=None):
    """Run Stage 3 on this machine (the GPU host). deadline_s caps the stage below stage_deadline_h (the local
    workflow passes the time left before the rental cap)."""
    exp = cfg["experiment_id"]
    start = time.time()
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        def _term(signum, frame):  # the local workflow stops the job with SIGTERM at the rental cap
            raise SystemExit(143)
        signal.signal(signal.SIGTERM, _term)
    limit = cfg["stage_deadline_h"] * 3600
    deadline_s = min(limit, deadline_s) if deadline_s else limit
    solver, frozen_doc = frozen_config(cfg)
    dev = pick_device(cfg["device"])
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise SystemExit("configuration requires device 'cuda' but PyTorch sees no CUDA GPU")
    inst0 = cfg["instances"][0]
    pilot = device_pilot(load_instances([inst0])[inst0], [dev], cfg["pilot_batch_sizes"], cfg["pilot_steps"], solver)
    io.atomic_json(paths.data_file(exp, "device_pilot", "json"), dict(instance=inst0, results=pilot))
    run_cfg = dict(cfg, device=dev.type)
    extra = dict(stage_start_wall=start, deadline_s=deadline_s, frozen_config_source=frozen_doc.get("source"),
                 frozen_label=frozen_doc.get("label"), solver_used=solver)
    io.atomic_json(paths.data_file(exp, "design", "json"), design_document(run_cfg, extra))
    s = Stage3(run_cfg, solver, start, deadline_s - (time.time() - start))
    s.run()
    io.atomic_json(paths.data_file(exp, "design", "json"), design_document(run_cfg, dict(extra, stage_end_wall=time.time())))
    st = io.read_json(paths.data_file(exp, "status", "json"))
    print("stage 3 elapsed: %.1f s; trials: %d; instances done: %s" % (time.time() - start, st["trials_done"], st["instances_done"]), flush=True)
    return st
