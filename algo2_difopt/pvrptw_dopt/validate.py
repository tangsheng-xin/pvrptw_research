"""Exact discrete evaluation and validation (original inequalities with a documented tolerance).

Schedule with waiting (spec section B):  S_r1 = max(a_{d,r1}, T0 + t_{0,r1}),  S_{l+1} = max(a, S_l + h_l + t_{l,l+1}).
Departure T0: 0 when the instance has no duration limit (exactly the specified model). With a duration limit
(documented Cordeau-benchmark extension) T0 is the latest feasible departure (backward pass), which minimises
the duration of a feasible route.
"""
from __future__ import annotations

import math

import numpy as np

TOL = 1e-6  # absolute tolerance on time / load inequalities


def route_eval(inst, d: int, seq: list[int]) -> dict:
    C, T = inst.C, inst.Tt
    if not seq:
        return dict(dist=0.0, load=0.0, late=0.0, ret_late=0.0, dur_excess=0.0, start=[], depart=0.0, ret=0.0, duration=0.0)
    dist = C[0, seq[0]] + sum(C[seq[k], seq[k + 1]] for k in range(len(seq) - 1)) + C[seq[-1], 0]
    load = float(sum(inst.q[c] for c in seq))
    dep = 0.0
    if math.isfinite(inst.dur[d]):
        latest_next, nxt = inst.H[d], 0
        for c in reversed(seq):
            latest_next = min(inst.b[d, c], latest_next - inst.h[c] - T[c, nxt])
            nxt = c
        dep = max(0.0, latest_next - T[0, seq[0]])
    t, prev, late, start = dep, 0, 0.0, []
    for c in seq:
        S = max(inst.a[d, c], t + T[prev, c])
        late += max(0.0, S - inst.b[d, c])
        start.append(S)
        t, prev = S + inst.h[c], c
    ret = t + T[prev, 0]
    if math.isfinite(inst.dur[d]):
        # if the latest-departure schedule is late anywhere, fall back to departure 0 (earliest schedule)
        if late > TOL:
            t, prev, late, start, dep = 0.0, 0, 0.0, [], 0.0
            for c in seq:
                S = max(inst.a[d, c], t + T[prev, c])
                late += max(0.0, S - inst.b[d, c]); start.append(S); t, prev = S + inst.h[c], c
            ret = t + T[prev, 0]
    duration = ret - dep
    return dict(dist=float(dist), load=load, late=float(late), ret_late=max(0.0, ret - inst.H[d]),
                dur_excess=max(0.0, duration - inst.dur[d]) if math.isfinite(inst.dur[d]) else 0.0,
                start=start, depart=dep, ret=ret, duration=duration)


def evaluate(inst, patterns: dict, routes: dict) -> dict:
    """patterns: {i: tuple(days)}; routes: {d: [[customers], ...]} (at most M non-empty routes per day)."""
    errs = []
    cost = 0.0
    viol = dict(load=0.0, late=0.0, ret_late=0.0, dur_excess=0.0, fleet=0, coverage=0, pattern=0, duplicate=0)
    seen = {}
    for d in range(inst.D):
        rts = [r for r in routes.get(d, []) if r]
        if len(rts) > inst.M:
            viol["fleet"] += len(rts) - inst.M
            errs.append(f"day {d}: {len(rts)} routes > M={inst.M}")
        for r in rts:
            for c in r:
                if not (1 <= c <= inst.n):
                    errs.append(f"invalid customer {c}")
                    continue
                if (d, c) in seen:
                    viol["duplicate"] += 1
                    errs.append(f"customer {c} twice on day {d}")
                seen[(d, c)] = True
            ev = route_eval(inst, d, r)
            cost += ev["dist"]
            lo = max(0.0, ev["load"] - inst.Q)
            viol["load"] += lo
            viol["late"] += ev["late"]
            viol["ret_late"] += ev["ret_late"]
            viol["dur_excess"] += ev["dur_excess"]
            if lo > TOL: errs.append(f"day {d}: load {ev['load']} > Q {inst.Q}")
            if ev["late"] > TOL: errs.append(f"day {d}: late service {ev['late']:.4f}")
            if ev["ret_late"] > TOL: errs.append(f"day {d}: late return {ev['ret_late']:.4f}")
            if ev["dur_excess"] > TOL: errs.append(f"day {d}: duration excess {ev['dur_excess']:.4f}")
    for i in range(1, inst.n + 1):
        days = tuple(sorted(d for d in range(inst.D) if (d, i) in seen))
        if days not in [tuple(sorted(p)) for p in inst.patterns[i]]:
            viol["pattern"] += 1
            errs.append(f"customer {i}: visit days {days} not an allowed pattern")
        sel = patterns.get(i)
        if sel is not None and tuple(sorted(sel)) != days:
            viol["coverage"] += 1
            errs.append(f"customer {i}: selected pattern {sel} != visit days {days}")
    feasible = not errs
    return dict(feasible=feasible, cost=cost, violations=viol, errors=errs[:30], n_errors=len(errs), tolerance=TOL)


def solution_json(inst, patterns, routes, extra=None) -> dict:
    """Same schema as the Algorithm-1 solution files (validatable by algo1_gats/tools/validate_solution.py)."""
    ev = evaluate(inst, patterns, routes)
    days = []
    for d in range(inst.D):
        rr = []
        for r in routes.get(d, []):
            if not r:
                continue
            e = route_eval(inst, d, r)
            rr.append(dict(customers=[int(c) for c in r], distance=e["dist"], load=e["load"], departure=e["depart"],
                           service_start=[float(s) for s in e["start"]], ret=e["ret"], duration=e["duration"]))
        days.append(dict(day=d + 1, routes=rr))
    out = dict(schema_version="pvrptw-solution/1", instance=inst.name, instance_sha256=inst.sha256,
               day_numbering="1-based, day 1 = left-most bit of pattern code", distance_convention="euclidean_double",
               objective_distance=ev["cost"] if ev["feasible"] else None, objective_distance_raw=ev["cost"],
               selected_patterns={str(i): [int(x) + 1 for x in sorted(p)] for i, p in patterns.items()},
               validator=dict(feasible=ev["feasible"], violations=ev["violations"], errors=ev["errors"], tolerance=ev["tolerance"]),
               days=days)
    if extra:
        out.update(extra)
    return out
