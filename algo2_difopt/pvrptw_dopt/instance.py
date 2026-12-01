"""PVRPTW instances: Cordeau et al. format parser, reproducible synthetic generator with planted feasible
schedules, and tensor views used by the differentiable model.

Conventions (match Vidal et al. 2013 / Cordeau et al. 2001 for the published benchmark):
  * travel cost c_ij = Euclidean distance (double precision, no rounding);
  * travel time t_ij = travel_time_factor * c_ij unless an explicit travel-time matrix is given (takes precedence);
  * service-start windows [a_di, b_di] (identical for all days in the Cordeau files);
  * earliest depot departure e_0 = 0, return deadline H_d = depot closing time l_0;
  * route-duration limit Dur_d (Cordeau files: "D"); implemented as a DOCUMENTED EXTENSION of the specified
    model (free departure time T0_dm, duration = return - T0 <= Dur_d). Instances without a duration limit
    (Dur_d = inf) reduce exactly to the specified model with departure at time 0.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import random
from typing import Optional

import numpy as np


@dataclasses.dataclass
class Instance:
    name: str
    n: int                       # customers 1..n (index 0 = depot)
    D: int                       # days
    M: int                       # vehicles per day
    Q: float                     # capacity
    xy: np.ndarray               # (n+1, 2)
    q: np.ndarray                # (n+1,) demand per visit
    h: np.ndarray                # (n+1,) service duration
    a: np.ndarray                # (D, n+1) window start
    b: np.ndarray                # (D, n+1) window end
    H: np.ndarray                # (D,) return deadline
    dur: np.ndarray              # (D,) route-duration limit (inf = none)
    patterns: list               # per customer i (1..n): list of tuples of day indices; patterns[0] = []
    freq: np.ndarray             # (n+1,)
    C: np.ndarray                # (n+1, n+1) travel cost
    Tt: np.ndarray               # (n+1, n+1) travel time
    sha256: str = ""
    source: str = ""
    travel_time_factor: float = 1.0
    explicit_time_matrix: bool = False
    planted: Optional[dict] = None   # planted solution for synthetic instances

    @property
    def Kmax(self) -> int:
        return max(len(p) for p in self.patterns[1:])

    def pattern_incidence(self) -> tuple[np.ndarray, np.ndarray]:
        """A[i, d, k] in {0,1} (i over customers 0..n-1 i.e. ids 1..n) and mask[i, k] of existing patterns."""
        K = self.Kmax
        A = np.zeros((self.n, self.D, K), dtype=np.float64)
        mask = np.zeros((self.n, K), dtype=bool)
        for i in range(1, self.n + 1):
            for k, p in enumerate(self.patterns[i]):
                mask[i - 1, k] = True
                for d in p:
                    A[i - 1, d, k] = 1.0
        return A, mask

    def to_json_meta(self) -> dict:
        return dict(name=self.name, n=self.n, D=self.D, M=self.M, Q=self.Q, sha256=self.sha256, source=self.source,
                    travel_time_factor=self.travel_time_factor, explicit_time_matrix=self.explicit_time_matrix,
                    duration_limits=[None if not math.isfinite(x) else float(x) for x in self.dur],
                    return_deadlines=[float(x) for x in self.H])


def _dist(xy):
    d = xy[:, None, :] - xy[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def build(name, xy, q, h, a, b, H, dur, patterns, M, Q, travel_time_factor=1.0, time_matrix=None, source="", sha=""):
    C = _dist(np.asarray(xy, dtype=np.float64))
    if time_matrix is not None:
        Tt, explicit = np.asarray(time_matrix, dtype=np.float64), True
    else:
        if not travel_time_factor > 0:
            raise ValueError("travel_time_factor must be > 0")
        Tt, explicit = travel_time_factor * C, False
    n = len(q) - 1
    freq = np.array([0] + [len(patterns[i][0]) for i in range(1, n + 1)])
    return Instance(name=name, n=n, D=len(H), M=M, Q=float(Q), xy=np.asarray(xy, float), q=np.asarray(q, float),
                    h=np.asarray(h, float), a=np.asarray(a, float), b=np.asarray(b, float), H=np.asarray(H, float),
                    dur=np.asarray(dur, float), patterns=patterns, freq=freq, C=C, Tt=Tt, sha256=sha, source=source,
                    travel_time_factor=travel_time_factor, explicit_time_matrix=explicit)


def load_cordeau(path: str, travel_time_factor: float = 1.0, time_matrix=None, use_duration_limit: bool = True) -> Instance:
    raw = open(path, "rb").read()
    tok = raw.decode().split()
    p = 0

    def nxt():
        nonlocal p
        p += 1
        return tok[p - 1]

    typ, m, n, t = int(nxt()), int(nxt()), int(nxt()), int(nxt())
    if typ != 5:
        raise ValueError(f"{path}: type {typ} is not PVRPTW")
    DQ = [(float(nxt()), float(nxt())) for _ in range(t)]
    if len({x[1] for x in DQ}) != 1:
        raise ValueError("heterogeneous capacities per day are not supported (not present in Cordeau PVRPTW files)")
    xy, q, h, e, l, pats = [], [], [], [], [], []
    for k in range(n + 1):
        i = int(nxt())
        assert i == k
        x, y, d, dem = float(nxt()), float(nxt()), float(nxt()), float(nxt())
        f, na = int(nxt()), int(nxt())
        codes = [int(nxt()) for _ in range(na)]
        ee, ll = float(nxt()), float(nxt())
        xy.append((x, y)); q.append(dem); h.append(d); e.append(ee); l.append(ll)
        ps = []
        for c in codes:
            days = tuple(dd for dd in range(t) if (c >> (t - 1 - dd)) & 1)  # day 1 = left-most bit
            assert len(days) == f
            ps.append(days)
        pats.append(ps)
    a = np.tile(np.array(e), (t, 1))
    b = np.tile(np.array(l), (t, 1))
    H = np.full(t, l[0])
    dur = np.array([d for d, _ in DQ]) if use_duration_limit else np.full(t, np.inf)
    import os
    return build(os.path.basename(path).split(".")[0], xy, q, h, a, b, H, dur, pats, m, DQ[0][1], travel_time_factor,
                 time_matrix, source=path, sha=hashlib.sha256(raw).hexdigest())


def synthetic_planted(seed: int, n: int = 8, D: int = 3, M: int = 2, *, waiting=True, tight_capacity=False,
                      full_route=False, competing=True, infeasible=False, duration_limit=None) -> Instance:
    """Reproducible synthetic PVRPTW with a planted feasible schedule.

    Planted routes are built first; time windows are then placed around the planted service times (with slack,
    and optionally starting later than the planted arrival so the planted solution must wait). Alternative
    ('competing') patterns are added for some customers. `full_route` puts every customer of day 0 on vehicle 0
    (so a route uses all n positions when all customers visit day 0). `infeasible` shrinks one window so that no
    route can reach it in time (validator must reject every solution).
    """
    rng = random.Random(seed)
    xy = [(0.0, 0.0)] + [(rng.uniform(-30, 30), rng.uniform(-30, 30)) for _ in range(n)]
    C = _dist(np.array(xy))
    q = [0.0] + [float(rng.randint(1, 6)) for _ in range(n)]
    h = [0.0] + [float(rng.randint(1, 5)) for _ in range(n)]
    # planted patterns
    planted_pat = [()]
    for i in range(1, n + 1):
        if full_route:
            planted_pat.append((0,))
            continue
        f = rng.choice([1, 1, 2]) if D >= 2 else 1
        planted_pat.append(tuple(sorted(rng.sample(range(D), f))))
    routes = {d: [[] for _ in range(M)] for d in range(D)}
    for d in range(D):
        cust = [i for i in range(1, n + 1) if d in planted_pat[i]]
        rng.shuffle(cust)
        if full_route:
            routes[d][0] = cust
        else:
            used = rng.randint(1, max(1, M - 1)) if M > 1 else 1  # leave at least one vehicle unused when M > 1
            for k, c in enumerate(cust):
                routes[d][k % used].append(c)
    # planted schedule (departure 0), windows around planted start times
    a = np.zeros((D, n + 1)); b = np.zeros((D, n + 1))
    planted_start = {}
    maxret = 0.0
    for d in range(D):
        for r in routes[d]:
            t, prev = 0.0, 0
            for c in r:
                arr = t + C[prev, c]
                wait = rng.uniform(2, 10) if (waiting and rng.random() < 0.4) else 0.0
                S = arr + wait
                planted_start[(d, c)] = S
                t, prev = S + h[c], c
            maxret = max(maxret, t + C[prev, 0])
    for d in range(D):
        for i in range(1, n + 1):
            if (d, i) in planted_start:
                S = planted_start[(d, i)]
                lo = S if (waiting and rng.random() < 0.5) else max(0.0, S - rng.uniform(5, 30))
                a[d, i], b[d, i] = lo, S + rng.uniform(5, 40)
            else:
                a[d, i] = rng.uniform(0, 60)
                b[d, i] = a[d, i] + rng.uniform(30, 120)
    H = np.full(D, math.ceil(maxret + 20))
    a[:, 0], b[:, 0] = 0.0, H
    loads = [sum(q[c] for c in r) for d in range(D) for r in routes[d]]
    Q = max(loads) if tight_capacity else max(loads) + rng.randint(3, 15)
    patterns = [[]]
    for i in range(1, n + 1):
        ps = [planted_pat[i]]
        if competing and not full_route and rng.random() < 0.6:
            f = len(planted_pat[i])
            for _ in range(2):
                alt = tuple(sorted(rng.sample(range(D), f)))
                if alt not in ps:
                    ps.append(alt)
        rng.shuffle(ps)
        patterns.append(ps)
    dur = np.full(D, np.inf if duration_limit is None else duration_limit)
    if infeasible:
        i = 1
        a[:, i] = 0.0
        b[:, i] = max(0.0, C[0, i] - 1.0)  # window closes before the vehicle can possibly arrive
    inst = build(f"synth_s{seed}_n{n}_D{D}_M{M}", xy, q, h, a, b, H, dur, patterns, M, Q, source="synthetic_planted",
                 sha=hashlib.sha256(json.dumps([seed, n, D, M, waiting, tight_capacity, full_route, competing, infeasible,
                                                duration_limit]).encode()).hexdigest())
    inst.planted = dict(patterns={i: list(planted_pat[i]) for i in range(1, n + 1)},
                        routes={d: [list(r) for r in routes[d]] for d in range(D)}, feasible_by_construction=not infeasible)
    return inst
