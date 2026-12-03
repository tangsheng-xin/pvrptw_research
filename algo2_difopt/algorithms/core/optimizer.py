"""Batched projected Adam with per-candidate state, schedules, and initialisation families.

A Batch holds B slots for ONE instance (compatible shapes). Each slot is an independent trial: own variables,
own Adam moments and step count, own learning rate / coefficient / schedule tensors. Slots can be admitted and
removed independently (inactive slots are excluded from the summed loss, so they get zero gradient, and their
optimizer state is not advanced). The loss optimised is the SUM of per-candidate losses, so the gradient of a
candidate does not depend on the batch size.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .model import TERMS, Statics, losses, project_capped_simplex, total_loss

# ---------------------------------------------------------------- configuration and schedules
BASE_CONFIG = dict(
    lr=0.05, beta1=0.9, beta2=0.999, adam_eps=1e-8,
    lam_link=10.0, lam_cap=10.0, lam_prefix=10.0, lam_time=10.0, lam_window=10.0, lam_ret=10.0, lam_dur=10.0,
    lam_pdisc_max=2.0, lam_rdisc_max=2.0, disc_warmup_frac=0.3,
    tau0=1.0, tau_min=0.05, eps0=0.05, eps_min=0.005,
    feas_scale=1.0, link_mult=1.0, disc_mult=1.0, eps_mult=1.0, tau_mult=1.0, lr_mult=1.0,
    steps=1500, decode_every=100,
)


def schedule_values(cfg, frac):
    """Per-candidate scheduled quantities at progress frac in [0,1]."""
    tau = max(cfg["tau_min"], cfg["tau0"] * cfg["tau_mult"] * (cfg["tau_min"] / cfg["tau0"]) ** frac)
    eps = max(cfg["eps_min"] * cfg["eps_mult"], cfg["eps0"] * cfg["eps_mult"] * (cfg["eps_min"] / cfg["eps0"]) ** frac)
    ramp = 0.0 if frac < cfg["disc_warmup_frac"] else (frac - cfg["disc_warmup_frac"]) / (1 - cfg["disc_warmup_frac"])
    fs = cfg["feas_scale"] * (1.0 + 4.0 * frac)  # feasibility pressure increases during the run
    lam = dict(link=cfg["lam_link"] * cfg["link_mult"] * (1.0 + 4.0 * frac), cap=cfg["lam_cap"] * fs, prefix=cfg["lam_prefix"] * fs,
               time=cfg["lam_time"] * fs, window=cfg["lam_window"] * fs, ret=cfg["lam_ret"] * fs, dur=cfg["lam_dur"] * fs,
               pdisc=cfg["lam_pdisc_max"] * cfg["disc_mult"] * ramp, rdisc=cfg["lam_rdisc_max"] * cfg["disc_mult"] * ramp)
    return tau, eps, [lam[k] for k in TERMS]


# ---------------------------------------------------------------- initialisation families
INIT_FAMILIES = ["random_diffuse", "random_concentrated", "geographic", "capacity_balanced"]


def _balanced_patterns(inst, rng):
    load = np.zeros(inst.D)
    order = list(range(1, inst.n + 1))
    rng.shuffle(order)
    order.sort(key=lambda i: -inst.q[i] * inst.freq[i])
    pat = {}
    for i in order:
        best, bv = None, math.inf
        for p in inst.patterns[i]:
            v = sum((load[d] + inst.q[i]) ** 2 for d in p) + 1e-3 * rng.random()
            if v < bv:
                bv, best = v, p
        pat[i] = best
        for d in best:
            load[d] += inst.q[i]
    return pat


def _geo_patterns(inst, rng):
    ang = np.arctan2(inst.xy[1:, 1] - inst.xy[0, 1], inst.xy[1:, 0] - inst.xy[0, 0])
    pat, onday = {}, [set() for _ in range(inst.D)]
    order = list(np.argsort(ang) + 1)
    for i in order:
        near = np.argsort(inst.C[i, 1:])[:8] + 1
        best, bv = None, -math.inf
        for p in inst.patterns[i]:
            v = sum(1.0 for d in p for j in near if j in onday[d]) + 1e-3 * rng.random()
            if v > bv:
                bv, best = v, p
        pat[int(i)] = best
        for d in best:
            onday[d].add(int(i))
    return pat


def _routes_from_patterns(inst, pat, rng, mode):
    """Simple route sketches used for informed P initialisation: sweep (geographic) or time ordered."""
    routes = {}
    ang = np.arctan2(inst.xy[:, 1] - inst.xy[0, 1], inst.xy[:, 0] - inst.xy[0, 0])
    for d in range(inst.D):
        cust = [i for i in range(1, inst.n + 1) if d in pat[i]]
        if mode == "geographic":
            th0 = rng.random() * 2 * math.pi
            cust.sort(key=lambda i: (ang[i] - th0) % (2 * math.pi))
            k = max(1, min(inst.M, math.ceil(sum(inst.q[i] for i in cust) / max(1e-9, inst.Q) * 1.2)))
            chunks = np.array_split(np.array(cust, dtype=int), k) if cust else []
            rts = [sorted(list(map(int, c)), key=lambda i: inst.a[d, i]) for c in chunks]
        else:
            cust.sort(key=lambda i: inst.a[d, i])
            rts = [[] for _ in range(inst.M)]
            loads = np.zeros(inst.M)
            for i in cust:
                m = int(np.argmin(loads))
                rts[m].append(i)
                loads[m] += inst.q[i]
        routes[d] = [r for r in rts if r]
    return routes


def init_slot(inst, st: Statics, family: str, seed: int, device, dtype):
    """Return (alpha[n,K], P[D,M,L,n], T[D,M,L], T0[D,M]) for one candidate."""
    rng = np.random.default_rng(seed)
    n, D, M, L, K = inst.n, inst.D, inst.M, inst.n, st.K
    alpha = rng.normal(0, 0.01, size=(n, K))
    exp_visits = np.zeros(D)
    for i in range(1, n + 1):
        for p in inst.patterns[i]:
            for d in p:
                exp_visits[d] += 1.0 / len(inst.patterns[i])
    P = np.zeros((D, M, L, n))
    T = np.zeros((D, M, L))
    sketch = None
    if family in ("random_diffuse", "random_concentrated"):
        if family == "random_concentrated":
            for i in range(1, n + 1):
                k = rng.integers(len(inst.patterns[i]))
                alpha[i - 1, k] += 3.0
        for d in range(D):
            occ = min(1.0, exp_visits[d] / (M * L)) * 1.0
            P[d] = rng.uniform(0.5, 1.5, size=(M, L, n)) * occ / n
    else:
        pat = _geo_patterns(inst, rng) if family == "geographic" else _balanced_patterns(inst, rng)
        for i in range(1, n + 1):
            k = inst.patterns[i].index(pat[i])
            alpha[i - 1, k] += 3.0
        sketch = _routes_from_patterns(inst, pat, rng, "geographic" if family == "geographic" else "time")
        for d in range(D):
            P[d] = rng.uniform(0.5, 1.5, size=(M, L, n)) * 0.2 / n
            for m, r in enumerate(sketch[d][:M]):
                for l, c in enumerate(r):
                    P[d, m, l, c - 1] += 0.7
    for d in range(D):
        for m in range(M):
            T[d, m] = np.sort(rng.uniform(0, inst.H[d], size=L)) / st.time_scale
        if sketch is not None:
            from .validate import route_eval
            for m, r in enumerate(sketch[d][:M]):
                ev = route_eval(inst, d, r)
                for l, s in enumerate(ev["start"]):
                    T[d, m, l] = s / st.time_scale
    T0 = np.zeros((D, M))
    tt = lambda x: torch.as_tensor(x, device=device, dtype=dtype)  # noqa: E731
    Pt = project_capped_simplex(tt(P))
    return tt(alpha), Pt, tt(T), tt(T0)


# ---------------------------------------------------------------- batch with independent per-slot state
class Batch:
    def __init__(self, inst, B, device, dtype=torch.float32, normalization=True):
        self.inst, self.B, self.device, self.dtype = inst, B, device, dtype
        self.st = Statics(inst, device, dtype, normalization)
        n, D, M, L, K = inst.n, inst.D, inst.M, inst.n, self.st.K
        z = lambda *s: torch.zeros(*s, device=device, dtype=dtype)  # noqa: E731
        self.vars = dict(alpha=z(B, n, K), P=z(B, D, M, L, n), T=z(B, D, M, L), T0=z(B, D, M))
        self.m1 = {k: torch.zeros_like(v) for k, v in self.vars.items()}
        self.m2 = {k: torch.zeros_like(v) for k, v in self.vars.items()}
        self.step = torch.zeros(B, device=device, dtype=dtype)
        self.active = torch.zeros(B, dtype=torch.bool, device=device)
        self.lr = z(B); self.eps = torch.ones(B, device=device, dtype=dtype) * 0.05; self.tau = torch.ones(B, device=device, dtype=dtype)
        self.lam = z(B, len(TERMS))
        self.cfg = [None] * B
        self.trial = [None] * B
        self.hmax = self.st.H.view(1, -1, 1)

    def free_slots(self):
        return [b for b in range(self.B) if not bool(self.active[b])]

    def admit(self, b, trial, cfg, family, seed):
        a, P, T, T0 = init_slot(self.inst, self.st, family, seed, self.device, self.dtype)
        with torch.no_grad():
            self.vars["alpha"][b] = a; self.vars["P"][b] = P; self.vars["T"][b] = T; self.vars["T0"][b] = T0
            for k in self.vars:
                self.m1[k][b] = 0; self.m2[k][b] = 0
            self.step[b] = 0
            self.active[b] = True
            self.lr[b] = cfg["lr"] * cfg["lr_mult"]
        self.cfg[b] = cfg
        self.trial[b] = trial
        self.update_schedules(b)

    def remove(self, b):
        self.active[b] = False
        self.cfg[b] = None
        self.trial[b] = None

    def update_schedules(self, b):
        cfg = self.cfg[b]
        frac = min(1.0, float(self.step[b]) / max(1, cfg["steps"]))
        tau, eps, lam = schedule_values(cfg, frac)
        self.tau[b] = tau; self.eps[b] = eps
        self.lam[b] = torch.as_tensor(lam, device=self.device, dtype=self.dtype)

    def loss_terms(self):
        return losses(self.vars, self.st, self.eps, self.tau)

    def opt_step(self):
        """One projected-Adam step for all active slots. Returns per-candidate terms (detached)."""
        for v in self.vars.values():
            v.requires_grad_(True)
        terms = self.loss_terms()
        Lb = total_loss(terms, self.lam)
        act = self.active.to(self.dtype)
        (Lb * act).sum().backward()
        with torch.no_grad():
            self.step += act
            t = self.step.clamp_min(1)
            b1, b2 = self.cfg_any("beta1"), self.cfg_any("beta2")
            bc1 = 1 - b1 ** t; bc2 = 1 - b2 ** t
            for k, v in self.vars.items():
                g = v.grad
                if g is None:
                    continue
                shape = (-1,) + (1,) * (v.dim() - 1)
                am = act.view(shape)
                self.m1[k].mul_(1 - (1 - b1) * am).add_((1 - b1) * am * g)
                self.m2[k].mul_(1 - (1 - b2) * am).add_((1 - b2) * am * g * g)
                upd = (self.m1[k] / bc1.view(shape)) / ((self.m2[k] / bc2.view(shape)).sqrt() + 1e-8)
                v.sub_(self.lr.view(shape) * am * upd)
                v.grad = None
            # projections outside the gradient graph
            self.vars["P"].copy_(project_capped_simplex(self.vars["P"]))
            Hm = self.st.H.view(1, -1, 1, 1)
            self.vars["T"].copy_(torch.minimum(self.vars["T"].clamp_min(0), Hm))
            self.vars["T0"].copy_(torch.minimum(self.vars["T0"].clamp_min(0), self.st.H.view(1, -1, 1)))
        for v in self.vars.values():
            v.requires_grad_(False)
        det = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in terms.items() if not k.startswith("_")}
        det["total"] = Lb.detach()
        return det

    def cfg_any(self, key):
        for c in self.cfg:
            if c is not None:
                return c[key]
        return BASE_CONFIG[key]

    def snapshot(self, b):
        """CPU numpy copy of the slot needed by the decoder."""
        with torch.no_grad():
            x = torch.softmax((self.vars["alpha"][b] / self.tau[b]).masked_fill(~self.st.patmask, float("-inf")), -1)
            return dict(x=x.float().cpu().numpy(), P=self.vars["P"][b].float().cpu().numpy(), T=self.vars["T"][b].float().cpu().numpy())
