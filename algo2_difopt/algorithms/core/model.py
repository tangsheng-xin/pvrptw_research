"""Batched differentiable PVRPTW model (spec section A).

Leading batch dimension B: every candidate has independent variables, coefficients and optimizer state.
Variables (per candidate):
  alpha[n, K]        pattern logits (masked for non-existent patterns)
  P[D, M, L, n]      route-position assignment, rows projected onto S = {p >= 0, sum p <= 1}; L = n positions
  T[D, M, L]         service-start times (normalised: T_phys / time_scale), clipped to [0, H_d]
  T0[D, M]           departure times (only for the documented duration-limit extension), clipped to [0, H_d]
No empty-customer column exists: unused positions have row sums below one.

Normalisation (documented, configurable): travel enters as L_travel / cost_scale (cost_scale = mean depot
distance); all time quantities are divided by time_scale = max_d H_d before the smooth violation function;
capacity residuals are divided by Q. Each aggregate is a SUM over its index set (as specified). Raw physical
quantities (distance units, demand units, time units; hard positive parts) are reported separately.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

TERMS = ["link", "cap", "prefix", "time", "window", "ret", "dur", "pdisc", "rdisc"]


def s_eps(z, eps):
    """s_eps(z) = eps * log(1 + exp(z/eps)); numerically stable via softplus (linear above threshold)."""
    return eps * F.softplus(z / eps)


def psi(z, eps):
    return s_eps(z, eps) ** 2


def project_capped_simplex(P: torch.Tensor) -> torch.Tensor:
    """Euclidean projection of every row (last dim) onto {p >= 0, sum p <= 1}.

    If sum(max(p,0)) <= 1 the projection is max(p,0); otherwise it is the projection onto the probability
    simplex (sort-based algorithm of Held et al. / Duchi et al.). Applied outside the autograd graph.
    """
    with torch.no_grad():
        shp = P.shape
        X = P.reshape(-1, shp[-1])
        Xp = X.clamp_min(0.0)
        need = Xp.sum(-1) > 1.0
        if bool(need.any()):
            Y = X[need]
            Us, _ = torch.sort(Y, dim=-1, descending=True)
            css = Us.cumsum(-1) - 1.0
            idx = torch.arange(1, Y.shape[-1] + 1, device=Y.device, dtype=Y.dtype)
            cond = (Us - css / idx) > 0
            rho = cond.sum(-1, keepdim=True) - 1  # cond holds on a prefix of the sorted entries -> last index
            theta = css.gather(-1, rho) / (rho + 1).to(Y.dtype)
            Xp[need] = (Y - theta).clamp_min(0.0)
        return Xp.reshape(shp)


class Statics:
    """Instance tensors on a device (shared by all candidates of one instance)."""

    def __init__(self, inst, device, dtype=torch.float32, normalization=True):
        self.inst = inst
        n, D = inst.n, inst.D
        self.n, self.D, self.M, self.L = n, D, inst.M, n
        self.cost_scale = float(np.mean(inst.C[0, 1:])) if normalization else 1.0
        self.time_scale = float(np.max(inst.H)) if normalization else 1.0
        cs, ts = self.cost_scale, self.time_scale
        tt = lambda x: torch.as_tensor(np.asarray(x), device=device, dtype=dtype)  # noqa: E731
        self.c0 = tt(inst.C[0, 1:] / cs); self.ci0 = tt(inst.C[1:, 0] / cs); self.Cc = tt(inst.C[1:, 1:] / cs)
        self.t0 = tt(inst.Tt[0, 1:] / ts); self.ti0 = tt(inst.Tt[1:, 0] / ts); self.Tc = tt(inst.Tt[1:, 1:] / ts)
        self.q = tt(inst.q[1:]); self.Q = float(inst.Q)
        self.h = tt(inst.h[1:] / ts)
        self.a = tt(inst.a[:, 1:] / ts); self.b = tt(inst.b[:, 1:] / ts)
        self.H = tt(inst.H / ts)
        self.has_dur = bool(np.all(np.isfinite(inst.dur)))
        self.Dur = tt(np.where(np.isfinite(inst.dur), inst.dur, 0.0) / ts)
        A, mask = inst.pattern_incidence()
        self.A = tt(A); self.patmask = torch.as_tensor(mask, device=device)
        self.K = A.shape[-1]
        hmax = float(inst.h.max()); tmax = float(inst.Tt.max())
        # valid big-M: K_d >= H_d + h_max + t_max (normalised)
        self.Kbig = tt((inst.H + hmax + tmax) / ts)
        self.device, self.dtype = device, dtype


def pattern_probs(alpha, st: Statics, tau):
    """x_ik = softmax_k(alpha_ik / tau) over allowed patterns (masked)."""
    z = alpha / tau.view(-1, 1, 1)
    z = z.masked_fill(~st.patmask.unsqueeze(0), float("-inf"))
    return torch.softmax(z, dim=-1)


def losses(vars_, st: Statics, eps, tau):
    """Return dict of per-candidate (shape [B]) loss terms (optimisation scale) for the current variables.

    vars_: dict(alpha[B,n,K], P[B,D,M,L,n], T[B,D,M,L], T0[B,D,M] or None)
    eps, tau: [B] tensors (per-candidate smoothing scale and pattern temperature)
    """
    alpha, P, T, T0 = vars_["alpha"], vars_["P"], vars_["T"], vars_.get("T0")
    B = P.shape[0]
    e5 = eps.view(-1, 1, 1, 1, 1); e4 = eps.view(-1, 1, 1, 1); e3 = eps.view(-1, 1, 1)
    x = pattern_probs(alpha, st, tau)                                   # [B,n,K]
    y = torch.einsum("bnk,ndk->bdn", x, st.A)                           # [B,D,n] daily visit mass
    u = P.sum(-1)                                                       # [B,D,M,L]
    zeros = torch.zeros_like(u[..., :1])
    u_next = torch.cat([u[..., 1:], zeros], dim=-1)                     # u_{l+1}, with u_{L+1} = 0
    out = {}
    # link
    out["link"] = ((P.sum(dim=(2, 3)) - y) ** 2).sum(dim=(1, 2))
    # travel (normalised): departure + consecutive + return from last occupied position
    dep = (P[:, :, :, 0, :] * st.c0).sum(-1)                            # [B,D,M]
    X = torch.matmul(P[:, :, :, :-1, :], st.Cc)                         # [B,D,M,L-1,n]
    cons = (X * P[:, :, :, 1:, :]).sum(dim=(-1, -2))
    ret = ((P * st.ci0).sum(-1) * (1.0 - u_next)).sum(-1)
    out["travel"] = (dep + cons + ret).sum(dim=(1, 2))
    # capacity (residual normalised by Q)
    W = (P * st.q).sum(dim=(-1, -2))                                    # [B,D,M]
    out["cap"] = psi((W - st.Q) / st.Q, e3).sum(dim=(1, 2))
    # prefix occupancy
    out["prefix"] = psi(u[..., 1:] - u[..., :-1], e4).sum(dim=(1, 2, 3))
    # temporal consistency
    Kb = st.Kbig.view(1, -1, 1)                                         # [1,D,1]
    # departure: free T0 only under the documented duration-limit extension; otherwise exactly time 0 (spec model)
    T0v = T0 if (T0 is not None and st.has_dur) else torch.zeros_like(T[..., 0])
    z1 = (P[:, :, :, 0, :] * st.t0).sum(-1) + T0v - T[..., 0] - Kb * (1.0 - u[..., 0])
    hbar = (P * st.h).sum(-1)                                           # [B,D,M,L]
    tbar = (torch.matmul(P[:, :, :, :-1, :], st.Tc) * P[:, :, :, 1:, :]).sum(-1)  # [B,D,M,L-1]
    z = T[..., :-1] + hbar[..., :-1] + tbar - T[..., 1:] - Kb.unsqueeze(-1) * (2.0 - u[..., :-1] - u[..., 1:])
    out["time"] = psi(z1, e3).sum(dim=(1, 2)) + psi(z, e4).sum(dim=(1, 2, 3))
    # windows: sum_{d,m,l,i} P * [psi(a - T) + psi(T - b)]
    Te = T.unsqueeze(-1)                                                # [B,D,M,L,1]
    a = st.a.view(1, st.D, 1, 1, -1); b = st.b.view(1, st.D, 1, 1, -1)
    out["window"] = (P * (psi(a - Te, e5) + psi(Te - b, e5))).sum(dim=(1, 2, 3, 4))
    # return deadline: only the last occupied position contributes for discrete prefix routes
    last = P * (1.0 - u_next).unsqueeze(-1)                             # [B,D,M,L,n]
    Hd = st.H.view(1, -1, 1, 1, 1)
    arrive_back = Te + st.h + st.ti0                                    # [B,D,M,L,n]
    out["ret"] = (last * psi(arrive_back - Hd, e5)).sum(dim=(1, 2, 3, 4))
    # documented extension: route duration limit with free departure T0
    if st.has_dur and T0 is not None:
        Dd = st.Dur.view(1, -1, 1, 1, 1)
        out["dur"] = (last * psi(arrive_back - T0.unsqueeze(-1).unsqueeze(-1) - Dd, e5)).sum(dim=(1, 2, 3, 4))
    else:
        out["dur"] = torch.zeros(B, device=P.device, dtype=P.dtype)
    # discreteness
    out["pdisc"] = (1.0 - (x ** 2).sum(-1)).sum(-1)
    out["rdisc"] = (P * (1.0 - P)).sum(dim=(1, 2, 3, 4))
    out["_x"] = x
    out["_y"] = y
    out["_u"] = u
    return out


def total_loss(terms, lam):
    """lam: [B, len(TERMS)] per-candidate coefficients. Returns per-candidate loss [B]."""
    Lb = terms["travel"].clone()
    for k, name in enumerate(TERMS):
        Lb = Lb + lam[:, k] * terms[name]
    return Lb


def hard_residuals(vars_, st: Statics):
    """Raw physical residuals with exact positive parts (for logging; not used in optimisation)."""
    with torch.no_grad():
        P, T = vars_["P"], vars_["T"]
        u = P.sum(-1)
        W = (P * st.q).sum(dim=(-1, -2))
        cap = (W - st.Q).clamp_min(0).sum(dim=(1, 2))
        prefix = (u[..., 1:] - u[..., :-1]).clamp_min(0).sum(dim=(1, 2, 3))
        Te = T.unsqueeze(-1)
        a = st.a.view(1, st.D, 1, 1, -1); b = st.b.view(1, st.D, 1, 1, -1)
        win = (P * ((a - Te).clamp_min(0) + (Te - b).clamp_min(0))).sum(dim=(1, 2, 3, 4)) * st.time_scale
        frac = (P * (1 - P)).sum(dim=(1, 2, 3, 4))
        return dict(cap_excess=cap, prefix_violation=prefix, window_violation_time=win, route_fractionality=frac)
