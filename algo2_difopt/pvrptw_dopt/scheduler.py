"""Deadline-aware asynchronous experiment scheduler (spec section D).

* ONE device-owning process (this one) packs compatible trials (same instance -> same shapes) into independent
  slots of a Batch; slots are admitted/removed independently with fresh optimizer state.
* CPU decoding / repair / validation runs asynchronously in a spawn-based process pool behind a BOUNDED queue
  (a decode request is skipped -- and logged -- when the queue is full).
* Admission control: concurrency target adapted from MEASURED throughput (candidate-steps/s) with hysteresis,
  conservative max, and OOM backoff. On NVIDIA, NVML utilisation/free-memory moving averages are logged when
  pynvml is available; on Apple MPS only measured throughput and torch.mps allocated memory are used (no
  utilisation number is ever invented).
* Deadline handling: admission stops at deadline - reserve; active trials are checkpointed and final-decoded;
  a watchdog thread hard-terminates the process at the hard deadline.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import os
import random
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .decode import decode, repair
from .optimizer import Batch
from .validate import evaluate, solution_json


@dataclass
class Trial:
    trial_id: str
    instance_key: str
    cfg: dict
    family: str
    seed: int
    max_steps: int
    max_seconds: float
    out_dir: str
    group: str = ""
    mem_estimate_mb: float = 0.0
    reference: float | None = None
    reference_category: str = "none"
    isolated: bool = False
    # runtime state
    submit_t: float = 0.0
    admit_t: float | None = None
    end_t: float | None = None
    last_done_t: float | None = None
    steps: int = 0
    gpu_share_s: float = 0.0
    init_s: float = 0.0
    decode_s: float = 0.0
    decodes: int = 0
    decodes_skipped: int = 0
    pending: int = 0
    status: str = "queued"
    best_cost: float | None = None
    best_solution: dict | None = None
    incumbents: list = field(default_factory=list)
    pre_repair: list = field(default_factory=list)
    last_terms: dict | None = None
    emergency: list = field(default_factory=list)


# ---------------------------------------------------------------- CPU worker side
_W_INST = {}


def _winit(instances):
    global _W_INST
    _W_INST = instances
    torch.set_num_threads(1)


def decode_job(instance_key, snap, seed, repair_seconds):
    t0 = time.monotonic()
    inst = _W_INST[instance_key]
    pat, routes = decode(inst, snap)
    pre = evaluate(inst, pat, routes)
    t1 = time.monotonic()
    # bounded repair: up to 3 attempts with different random orders, keep the first feasible (else the last)
    dl = time.monotonic() + repair_seconds
    for att in range(3):
        rp, rr, st = repair(inst, pat, routes, random.Random(seed * 3 + att), deadline=dl)
        post = evaluate(inst, rp, rr)
        st["attempt"] = att + 1
        if post["feasible"] or time.monotonic() > dl:
            break
    return dict(pre=dict(feasible=pre["feasible"], cost=pre["cost"], violations=pre["violations"]),
                post=dict(feasible=post["feasible"], cost=post["cost"], violations=post["violations"]),
                repair_stats=st, pat={int(k): list(v) for k, v in rp.items()}, routes={int(d): r for d, r in rr.items()},
                t_decode=t1 - t0, t_repair=time.monotonic() - t1)


# ---------------------------------------------------------------- telemetry
class Telemetry:
    def __init__(self, device):
        self.device = device
        self.nvml = None
        if device.type == "cuda":
            try:
                import pynvml  # type: ignore
                pynvml.nvmlInit()
                self.nvml = pynvml
                self.h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
            except Exception:  # noqa: BLE001
                self.nvml = None
        self.util_ma = None
        self.free_ma = None

    def sample(self):
        out = dict(device=self.device.type)
        if self.nvml is not None:
            u = self.nvml.nvmlDeviceGetUtilizationRates(self.h).gpu
            mem = self.nvml.nvmlDeviceGetMemoryInfo(self.h)
            self.util_ma = u if self.util_ma is None else 0.8 * self.util_ma + 0.2 * u
            free = mem.free / 2 ** 20
            self.free_ma = free if self.free_ma is None else 0.8 * self.free_ma + 0.2 * free
            out.update(gpu_util_pct=u, gpu_util_ma=self.util_ma, gpu_free_mb=free, gpu_free_ma=self.free_ma)
        elif self.device.type == "mps":
            out.update(mps_allocated_mb=torch.mps.current_allocated_memory() / 2 ** 20,
                       mps_driver_mb=torch.mps.driver_allocated_memory() / 2 ** 20, gpu_util_pct=None)
        elif self.device.type == "cuda":
            out.update(cuda_allocated_mb=torch.cuda.memory_allocated() / 2 ** 20, gpu_util_pct=None)
        return out


# ---------------------------------------------------------------- scheduler
class Scheduler:
    def __init__(self, instances: dict, device, events, *, stage_deadline: float, reserve_s: float = 60.0,
                 hard_deadline: float | None = None, cpu_workers: int = 4, decode_queue: int = 8, max_batch: int = 32,
                 init_concurrency: int = 4, repair_seconds: float = 5.0, dtype=torch.float32, adaptive=True):
        self.instances, self.device, self.events = instances, device, events
        self.stage_deadline, self.reserve_s = stage_deadline, reserve_s
        self.hard_deadline = hard_deadline or (stage_deadline + 120)
        self.max_batch, self.target, self.adaptive = max_batch, init_concurrency, adaptive
        self.repair_seconds, self.dtype = repair_seconds, dtype
        self.decode_queue = decode_queue
        self.pool = cf.ProcessPoolExecutor(max_workers=cpu_workers, mp_context=mp.get_context("spawn"),
                                           initializer=_winit, initargs=(instances,))
        self.tel = Telemetry(device)
        self.inflight = {}
        self.thr_hist = []
        self.done = []
        self._stop_watchdog = False
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _watchdog(self):
        while not self._stop_watchdog:
            if time.monotonic() > self.hard_deadline:
                self.events.log("hard_termination", reason="hard deadline exceeded")
                self.events.close()
                os._exit(3)
            time.sleep(0.5)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=False)
        self._stop_watchdog = True

    # ---------------------------------------------- decode plumbing
    def _submit_decode(self, tr: Trial, snap, step, final=False):
        if len(self.inflight) >= self.decode_queue and not final:
            tr.decodes_skipped += 1
            self.events.log("decode_skipped", trial=tr.trial_id, step=step, reason="bounded queue full")
            return
        fut = self.pool.submit(decode_job, tr.instance_key, snap, tr.seed * 7919 + step, self.repair_seconds)
        self.inflight[fut] = (tr, step, time.monotonic(), final)
        tr.pending += 1

    def _collect(self, block=False, timeout=None):
        if not self.inflight:
            return
        done, _ = cf.wait(list(self.inflight), timeout=(timeout if block else 0), return_when=cf.FIRST_COMPLETED if not block else cf.ALL_COMPLETED)
        for fut in done:
            tr, step, t_sub, final = self.inflight.pop(fut)
            tr.pending -= 1
            now = time.monotonic()
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                self.events.log("decode_error", trial=tr.trial_id, error=repr(e))
                continue
            tr.decodes += 1
            tr.decode_s += r["t_decode"] + r["t_repair"]
            tr.last_done_t = now
            rec = dict(step=step, credit_t=now - tr.admit_t, snapshot_t=t_sub - tr.admit_t, pre=r["pre"], post=r["post"],
                       repair=r["repair_stats"], t_decode=r["t_decode"], t_repair=r["t_repair"])
            tr.pre_repair.append(rec)
            self.events.log("decode", trial=tr.trial_id, **rec)
            if r["post"]["feasible"] and (tr.best_cost is None or r["post"]["cost"] < tr.best_cost - 1e-9):
                tr.best_cost = r["post"]["cost"]
                inst = self.instances[tr.instance_key]
                tr.best_solution = solution_json(inst, {int(k): tuple(v) for k, v in r["pat"].items()}, {int(d): rr for d, rr in r["routes"].items()},
                                                 extra=dict(trial_id=tr.trial_id, credit_t=rec["credit_t"], step=step))
                tr.incumbents.append(dict(t=rec["credit_t"], cost=tr.best_cost, step=step))
                self.events.log("incumbent", trial=tr.trial_id, credit_t=rec["credit_t"], cost=tr.best_cost, step=step)

    # ---------------------------------------------- main loop for one instance group
    def run_group(self, trials: list):
        if not trials:
            return
        inst = self.instances[trials[0].instance_key]
        queue = list(trials)
        now = time.monotonic()
        for tr in queue:
            tr.submit_t = now
        B = self.max_batch
        while True:
            try:
                batch = Batch(inst, B, self.device, self.dtype)
                break
            except RuntimeError as e:  # OOM backoff on allocation
                if "out of memory" not in str(e).lower() or B <= 1:
                    raise
                B //= 2
                self.events.log("oom_backoff", stage="allocate", new_max_batch=B)
        self.target = min(self.target, B)
        slot_trial = {}
        cutoff = self.stage_deadline - self.reserve_s
        step_count, window_t, window_cs = 0, time.monotonic(), 0
        last_adjust_thr, direction = None, +1
        self.events.log("group_start", instance=trials[0].instance_key, trials=len(trials), max_batch=B, target=self.target)
        while queue or slot_trial:
            now = time.monotonic()
            # ---- admission
            if now < cutoff:
                for b in batch.free_slots():
                    if not queue or len(slot_trial) >= self.target:
                        break
                    tr = queue.pop(0)
                    t0 = time.monotonic()
                    batch.admit(b, tr.trial_id, tr.cfg, tr.family, tr.seed)
                    tr.init_s = time.monotonic() - t0
                    tr.admit_t, tr.status = time.monotonic(), "running"
                    slot_trial[b] = tr
                    self.events.log("admit", trial=tr.trial_id, slot=b, concurrent=len(slot_trial), queue_wait_s=tr.admit_t - tr.submit_t,
                                    init_s=tr.init_s)
            elif queue:
                for tr in queue:
                    tr.status = "not_started_deadline"
                    self.done.append(tr)
                    self.events.log("not_admitted", trial=tr.trial_id, reason="admission stopped before stage deadline")
                queue = []
            if not slot_trial:
                break
            # ---- one optimisation step for all active slots
            t0 = time.monotonic()
            try:
                terms = batch.opt_step()
                if self.device.type == "mps":
                    torch.mps.synchronize()
                elif self.device.type == "cuda":
                    torch.cuda.synchronize()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    self.target = max(1, len(slot_trial) // 2)
                    self.events.log("oom_backoff", stage="step", new_target=self.target)
                    # evict the most recently admitted trials back to the queue
                    for b in sorted(slot_trial, key=lambda k: -slot_trial[k].admit_t)[: len(slot_trial) - self.target]:
                        tr = slot_trial.pop(b); batch.remove(b); tr.status = "queued"; tr.steps = 0; queue.insert(0, tr)
                    continue
                raise
            dt = time.monotonic() - t0
            nact = len(slot_trial)
            step_count += 1
            window_cs += nact
            finished = []
            for b, tr in slot_trial.items():
                tr.steps += 1
                tr.gpu_share_s += dt / nact
                if tr.steps % 10 == 0:  # schedules (tau, eps, lambda) refreshed every 10 steps per candidate
                    batch.update_schedules(b)
                if tr.steps % tr.cfg["decode_every"] == 0:
                    tr.last_terms = {k: float(v[b]) for k, v in terms.items()}
                    self._submit_decode(tr, batch.snapshot(b), tr.steps)
                    self.events.log("terms", trial=tr.trial_id, step=tr.steps, **tr.last_terms,
                                    tau=float(batch.tau[b]), eps=float(batch.eps[b]))
                over = tr.steps >= tr.max_steps or (time.monotonic() - tr.admit_t) >= tr.max_seconds
                if over or time.monotonic() >= self.stage_deadline - self.reserve_s / 2:
                    finished.append((b, "completed" if over else "deadline_checkpointed"))
            for b, why in finished:
                tr = slot_trial.pop(b)
                tr.last_terms = {k: float(v[b]) for k, v in terms.items()}
                snap = batch.snapshot(b)
                if why != "completed":
                    os.makedirs(tr.out_dir, exist_ok=True)
                    torch.save({k: v[b].detach().cpu() for k, v in batch.vars.items()}, os.path.join(tr.out_dir, f"{tr.trial_id}_checkpoint.pt"))
                self._submit_decode(tr, snap, tr.steps, final=True)
                tr.end_t, tr.status = time.monotonic(), why
                batch.remove(b)
                self.done.append(tr)
                self.events.log("trial_end", trial=tr.trial_id, status=why, steps=tr.steps, wall_s=tr.end_t - tr.admit_t, gpu_share_s=tr.gpu_share_s)
            self._collect()
            # ---- throughput-based admission control with hysteresis
            if time.monotonic() - window_t >= 5.0:
                thr = window_cs / (time.monotonic() - window_t)
                self.events.log("throughput", candidate_steps_per_s=thr, concurrent=nact, target=self.target, **self.tel.sample())
                if self.adaptive:
                    if last_adjust_thr is None or thr > last_adjust_thr * 1.10:
                        new = min(B, self.target * 2) if direction > 0 else self.target
                    elif thr < last_adjust_thr * 0.95:
                        direction = -1
                        new = max(1, self.target // 2) if self.target > 1 else 1
                    else:
                        new = self.target
                    if new != self.target:
                        self.events.log("concurrency_change", old=self.target, new=new, throughput=thr, previous_throughput=last_adjust_thr)
                        self.target = new
                    last_adjust_thr = thr
                window_t, window_cs = time.monotonic(), 0
        # wait for final decodes of this group (bounded by the hard deadline)
        self._collect(block=True, timeout=max(1.0, self.hard_deadline - time.monotonic() - 30))
        del batch
        if self.device.type == "mps":
            torch.mps.empty_cache()
