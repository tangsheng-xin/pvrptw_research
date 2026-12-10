"""Decoding continuous candidates into discrete PVRPTW solutions, bounded repair, travel improvement, and the
discrete baselines (randomized-pattern construction; discrete multistart with route and pattern changes).

Decoder (spec section B):
  1. select ONE complete allowed pattern per customer (argmax_k x_ik) - daily visit masses are never rounded
     independently;
  2. for each day, assign exactly its selected customers to unique (vehicle, position) slots by a maximum-weight
     assignment on P[d] (scipy linear_sum_assignment) -> guaranteed coverage;
  3. compact occupied positions (order by position index) and evaluate schedules exactly (validate.route_eval).
Repair: bounded remove/reinsert of customers on violating routes (any route of the same day, including unused
vehicles), complete-pattern changes when a day cannot absorb a customer, then feasibility-preserving travel
improvement (relocate, swap, 2-opt). The best exactly-feasible solution is kept separately by the caller.
"""
from __future__ import annotations

import math
import random
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from .validate import TOL, evaluate, route_eval


def decode(inst, snap) -> tuple[dict, dict]:
    x, P = snap["x"], snap["P"]
    pat = {}
    for i in range(1, inst.n + 1):
        k = int(np.argmax(x[i - 1, :len(inst.patterns[i])]))
        pat[i] = tuple(inst.patterns[i][k])
    routes = {}
    M, L = inst.M, inst.n
    for d in range(inst.D):
        cust = [i for i in range(1, inst.n + 1) if d in pat[i]]
        rts = [[] for _ in range(M)]
        if cust:
            W = P[d].reshape(M * L, inst.n)[:, [c - 1 for c in cust]].T  # rows customers, cols slots
            r, c = linear_sum_assignment(W, maximize=True)
            slots = sorted(zip(c, [cust[k] for k in r]))
            for s, cu in slots:
                rts[s // L].append(cu)  # slot order = position order -> compaction
        routes[d] = rts
    return pat, routes


# ---------------------------------------------------------------- route utilities
def route_cost_ok(inst, d, r):
    ev = route_eval(inst, d, r)
    ok = ev["load"] <= inst.Q + TOL and ev["late"] <= TOL and ev["ret_late"] <= TOL and ev["dur_excess"] <= TOL
    return ev["dist"], ok, ev


def violation_score(inst, d, r):
    ev = route_eval(inst, d, r)
    return max(0.0, ev["load"] - inst.Q) + ev["late"] + ev["ret_late"] + ev["dur_excess"]


def best_feasible_insertion(inst, d, rts, c, counter):
    best = None
    for m, r in enumerate(rts):
        if not r and any(not rr for rr in rts[:m]):
            continue  # one empty vehicle is enough
        base = route_eval(inst, d, r)["dist"] if r else 0.0
        for pos in range(len(r) + 1):
            nr = r[:pos] + [c] + r[pos:]
            counter[0] += 1
            dist, ok, _ = route_cost_ok(inst, d, nr)
            if ok and (best is None or dist - base < best[0]):
                best = (dist - base, m, pos)
    return best


def reorder_route(inst, d, r):
    """Bounded re-ordering of one route: keep the order (decoded positions) or sort by window start / end /
    midpoint, whichever has the smallest (violation, distance). Coverage is unchanged."""
    if len(r) < 2:
        return r
    cands = [list(r), sorted(r, key=lambda c: inst.a[d, c]), sorted(r, key=lambda c: inst.b[d, c]),
             sorted(r, key=lambda c: inst.a[d, c] + inst.b[d, c])]
    return min(cands, key=lambda x: (violation_score(inst, d, x), route_eval(inst, d, x)["dist"]))


def ejection_insertion(inst, d, rts, c, counter, max_evals=20000):
    """Depth-1 ejection: insert c by removing one customer w from some route and re-inserting w elsewhere on the
    same day; both placements must be feasible. Returns the cheapest (delta, new_routes) or None."""
    best = None
    start = counter[0]
    base = sum(route_eval(inst, d, r)["dist"] for r in rts if r)
    for m, r in enumerate(rts):
        for k in range(len(r)):
            if counter[0] - start > max_evals:
                return best
            w = r[k]
            r_wo = r[:k] + r[k + 1:]
            trial = [list(x) for x in rts]
            trial[m] = r_wo
            ins_c = best_feasible_insertion(inst, d, trial, c, counter)
            if not ins_c:
                continue
            trial[ins_c[1]].insert(ins_c[2], c)
            ins_w = best_feasible_insertion(inst, d, trial, w, counter)
            if not ins_w:
                continue
            trial[ins_w[1]].insert(ins_w[2], w)
            cost = sum(route_eval(inst, d, x)["dist"] for x in trial if x) - base
            if best is None or cost < best[0]:
                best = (cost, trial)
    return best


def violation_descent(inst, d, rts, counter, max_passes=8, max_evals=60000):
    """Bounded relocation descent on one day minimising total violation (all customers stay on day d)."""
    V = lambda r: violation_score(inst, d, r) if r else 0.0  # noqa: E731
    vals = [V(r) for r in rts]
    start = counter[0]
    moves = 0
    for _ in range(max_passes):
        if sum(vals) <= TOL or counter[0] - start > max_evals:
            break
        improved = False
        for m1 in range(len(rts)):
            if vals[m1] <= TOL:
                continue
            k = 0
            while k < len(rts[m1]) and counter[0] - start <= max_evals:
                c = rts[m1][k]
                r1 = rts[m1][:k] + rts[m1][k + 1:]
                v1 = V(r1)
                best = None
                for m2 in range(len(rts)):
                    base = r1 if m2 == m1 else rts[m2]
                    for pos in range(len(base) + 1):
                        nr = base[:pos] + [c] + base[pos:]
                        counter[0] += 1
                        v2 = V(nr)
                        gain = (vals[m1] - v2) if m2 == m1 else (vals[m1] + vals[m2] - v1 - v2)
                        if gain > 1e-9 and (best is None or gain > best[0]):
                            best = (gain, m2, nr)
                if best:
                    g, m2, nr = best
                    if m2 == m1:
                        rts[m1] = nr
                    else:
                        rts[m1], rts[m2] = r1, nr
                        vals[m2] = V(nr)
                    vals[m1] = V(rts[m1])
                    moves += 1
                    improved = True
                    if vals[m1] <= TOL:
                        break
                else:
                    k += 1
        if not improved:
            break
    return moves


def repair(inst, pat, routes, rng: random.Random, max_rounds=None, deadline=None, pattern_changes=True):
    """Bounded feasibility repair + travel improvement. Returns (pat, routes, stats)."""
    pat = {i: tuple(p) for i, p in pat.items()}
    routes = {d: [list(r) for r in routes[d]] + [[] for _ in range(max(0, inst.M - len(routes[d])))] for d in range(inst.D)}
    counter = [0]
    stats = dict(removed=0, reinserted=0, pattern_changes=0, unplaced=0, improve_moves=0)
    max_rounds = max_rounds or 4 * inst.n
    unplaced = []
    stats["reordered_routes"] = 0
    stats["ejections"] = 0
    # 0) bounded re-ordering of each route by time windows (decoded position order may be time-infeasible)
    for d in range(inst.D):
        for m in range(inst.M):
            r = routes[d][m]
            if r and violation_score(inst, d, r) > TOL:
                nr = reorder_route(inst, d, r)
                if nr != r:
                    routes[d][m] = nr
                    stats["reordered_routes"] += 1
    # 0b) bounded violation-minimising relocation descent per day
    stats["descent_moves"] = 0
    for d in range(inst.D):
        if any(r and violation_score(inst, d, r) > TOL for r in routes[d]):
            stats["descent_moves"] += violation_descent(inst, d, routes[d], counter)
    # 1) feasibility: strip customers from violating routes until each route is feasible
    for d in range(inst.D):
        for m in range(inst.M):
            guard = 0
            while routes[d][m] and violation_score(inst, d, routes[d][m]) > TOL and guard < len(routes[d][m]) + 5:
                guard += 1
                r = routes[d][m]
                best = None
                for k in range(len(r)):
                    s = violation_score(inst, d, r[:k] + r[k + 1:])
                    if best is None or s < best[0]:
                        best = (s, k)
                c = r.pop(best[1])
                unplaced.append((d, c))
                stats["removed"] += 1
    # 2) reinsert at best feasible position on the same day; else change the customer's complete pattern
    rng.shuffle(unplaced)
    unplaced.sort(key=lambda dc: inst.b[dc[0], dc[1]] - inst.a[dc[0], dc[1]])  # tightest windows first
    rounds = 0
    while unplaced and rounds < max_rounds:
        if deadline and time.monotonic() > deadline:
            break
        rounds += 1
        d, c = unplaced.pop(0)
        ins = best_feasible_insertion(inst, d, routes[d], c, counter)
        if ins:
            routes[d][ins[1]].insert(ins[2], c)
            stats["reinserted"] += 1
            continue
        ej = ejection_insertion(inst, d, routes[d], c, counter)
        if ej:
            routes[d] = ej[1]
            stats["ejections"] += 1
            stats["reinserted"] += 1
            continue
        moved = False
        if pattern_changes and len(inst.patterns[c]) > 1:
            cur = set(pat[c])
            for p in sorted(inst.patterns[c], key=lambda p: len(set(p) ^ cur)):
                if tuple(p) == pat[c]:
                    continue
                trial = {dd: [list(r) for r in routes[dd]] for dd in range(inst.D)}
                for dd in cur:  # remove c from its current days (it may still sit on some of them)
                    for r in trial[dd]:
                        if c in r:
                            r.remove(c)
                ok = True
                for dd in p:
                    ins = best_feasible_insertion(inst, dd, trial[dd], c, counter)
                    if not ins:
                        ok = False
                        break
                    trial[dd][ins[1]].insert(ins[2], c)
                if ok:
                    routes = trial
                    unplaced = [(dd, cc) for dd, cc in unplaced if cc != c]
                    pat[c] = tuple(p)
                    stats["pattern_changes"] += 1
                    moved = True
                    break
        if not moved:
            stats["unplaced"] += 1
            # put it back where it costs least (solution stays infeasible; reported as such)
            best = None
            for m in range(inst.M):
                for pos in range(len(routes[d][m]) + 1):
                    nr = routes[d][m][:pos] + [c] + routes[d][m][pos:]
                    s = violation_score(inst, d, nr)
                    if best is None or s < best[0]:
                        best = (s, m, pos)
            routes[d][best[1]].insert(best[2], c)
    # 3) travel improvement (feasibility preserving), bounded
    improve(inst, routes, counter, deadline, stats)
    stats["evaluations"] = counter[0]
    return pat, {d: [r for r in routes[d] if r] for d in range(inst.D)}, stats


def improve(inst, routes, counter, deadline, stats, max_passes=20):
    for _ in range(max_passes):
        if deadline and time.monotonic() > deadline:
            return
        improved = False
        for d in range(inst.D):
            rts = routes[d]
            while len(rts) < inst.M:
                rts.append([])
            cost = [route_eval(inst, d, r)["dist"] if r else 0.0 for r in rts]
            feas = [route_cost_ok(inst, d, r)[1] if r else True for r in rts]
            for m1 in range(len(rts)):
                if not feas[m1]:
                    continue
                k = 0
                while k < len(rts[m1]):
                    c = rts[m1][k]
                    r1 = rts[m1][:k] + rts[m1][k + 1:]
                    c1, ok1, _ = route_cost_ok(inst, d, r1) if r1 else (0.0, True, None)
                    best = None
                    for m2 in range(len(rts)):
                        if not feas[m2]:
                            continue
                        base = rts[m2] if m2 != m1 else r1
                        bc = cost[m2] if m2 != m1 else c1
                        for pos in range(len(base) + 1):
                            nr = base[:pos] + [c] + base[pos:]
                            counter[0] += 1
                            dist, ok, _ = route_cost_ok(inst, d, nr)
                            gain = (cost[m1] + (cost[m2] if m2 != m1 else 0)) - (c1 + dist if m2 != m1 else dist)
                            if ok and ok1 and gain > 1e-7 and (best is None or gain > best[0]):
                                best = (gain, m2, pos)
                    if best:
                        g, m2, pos = best
                        if m2 == m1:
                            rts[m1] = r1[:pos] + [c] + r1[pos:]
                        else:
                            rts[m1] = r1
                            rts[m2] = rts[m2][:pos] + [c] + rts[m2][pos:]
                            cost[m2] = route_eval(inst, d, rts[m2])["dist"]
                        cost[m1] = route_eval(inst, d, rts[m1])["dist"] if rts[m1] else 0.0
                        stats["improve_moves"] += 1
                        improved = True
                    else:
                        k += 1
                # 2-opt within route
                r = rts[m1]
                for i in range(len(r) - 1):
                    for j in range(i + 1, len(r)):
                        nr = r[:i] + r[i:j + 1][::-1] + r[j + 1:]
                        counter[0] += 1
                        dist, ok, _ = route_cost_ok(inst, d, nr)
                        if ok and dist < cost[m1] - 1e-7:
                            rts[m1] = r = nr
                            cost[m1] = dist
                            stats["improve_moves"] += 1
                            improved = True
        if not improved:
            return


# ---------------------------------------------------------------- discrete baselines
def construct_random(inst, rng: random.Random):
    pat = {i: tuple(rng.choice(inst.patterns[i])) for i in range(1, inst.n + 1)}
    routes = {d: [[] for _ in range(inst.M)] for d in range(inst.D)}
    counter = [0]
    for d in range(inst.D):
        cust = [i for i in range(1, inst.n + 1) if d in pat[i]]
        rng.shuffle(cust)
        for c in cust:
            ins = best_feasible_insertion(inst, d, routes[d], c, counter)
            if ins:
                routes[d][ins[1]].insert(ins[2], c)
            else:  # least-violation position (repair will handle it)
                best = None
                for m in range(inst.M):
                    for pos in range(len(routes[d][m]) + 1):
                        s = violation_score(inst, d, routes[d][m][:pos] + [c] + routes[d][m][pos:])
                        if best is None or s < best[0]:
                            best = (s, m, pos)
                routes[d][best[1]].insert(best[2], c)
    return pat, routes


def pattern_local_search(inst, pat, routes, rng, deadline, stats):
    """Discrete multistart local search component: try complete-pattern changes for random customers."""
    counter = [0]
    cust = list(range(1, inst.n + 1))
    rng.shuffle(cust)
    cur = evaluate(inst, pat, routes)["cost"]
    for c in cust:
        if deadline and time.monotonic() > deadline:
            break
        if len(inst.patterns[c]) < 2:
            continue
        for p in inst.patterns[c]:
            if tuple(p) == pat[c]:
                continue
            trial = {d: [[x for x in r if x != c] for r in routes[d]] for d in range(inst.D)}
            ok = True
            for d in p:
                while len(trial[d]) < inst.M:
                    trial[d].append([])
                ins = best_feasible_insertion(inst, d, trial[d], c, counter)
                if not ins:
                    ok = False
                    break
                trial[d][ins[1]].insert(ins[2], c)
            if not ok:
                continue
            tp = dict(pat); tp[c] = tuple(p)
            ev = evaluate(inst, tp, trial)
            if ev["feasible"] and ev["cost"] < cur - 1e-7:
                pat, routes, cur = tp, trial, ev["cost"]
                stats["pattern_changes"] = stats.get("pattern_changes", 0) + 1
                break
    return pat, routes
