#!/usr/bin/env python3
"""Independent PVRPTW solution validator (stdlib only; shares no code with the C++ solver).

Usage:
    python3 -I validate_solution.py INSTANCE_FILE SOLUTION_JSON [--tol 1e-6] [--quiet]

Instance: Cordeau et al. format (type 5).  Solution: JSON with
    {"days": [{"day": 1, "routes": [{"customers": [..]}, ...]}, ...], "objective_distance": <float, optional>}
Days are 1-based; pattern codes use the file convention (day 1 = left-most bit).

Checks (original inequalities, tolerance --tol in time/load units):
  * every customer id valid, no customer twice on the same day;
  * the set of visit days of each customer equals one allowed pattern exactly;
  * at most m non-empty routes per day; route load <= Q;
  * service start in [e_i, l_i] with waiting allowed (earliest-start schedule); return to depot <= l_0;
  * minimum route duration (departure chosen as the LATEST feasible departure time, computed by a backward
    pass -- a different method from the solver's forward-slack formula) <= D;
  * recomputed total Euclidean distance (double precision) equals the reported objective.
Exit code 0 iff the solution is feasible and the reported objective (if present) matches.
"""
import json
import math
import sys


def read_instance(path):
    tok = open(path).read().split()
    p = 0

    def nxt():
        nonlocal p
        p += 1
        return tok[p - 1]

    typ, m, n, t = int(nxt()), int(nxt()), int(nxt()), int(nxt())
    if typ != 5:
        raise ValueError("not a PVRPTW instance")
    DQ = [(float(nxt()), float(nxt())) for _ in range(t)]
    nodes = []
    for k in range(n + 1):
        i = int(nxt())
        assert i == k, (i, k)
        x, y, d, q = float(nxt()), float(nxt()), float(nxt()), float(nxt())
        f, a = int(nxt()), int(nxt())
        combos = [int(nxt()) for _ in range(a)]
        e, l = float(nxt()), float(nxt())
        pats = set()
        for c in combos:
            days = frozenset(dd for dd in range(t) if (c >> (t - 1 - dd)) & 1)
            assert len(days) == f
            pats.add(days)
        nodes.append(dict(x=x, y=y, s=d, q=q, f=f, pats=pats, e=e, l=l))
    return dict(m=m, n=n, t=t, D=[a for a, _ in DQ], Q=[b for _, b in DQ], nodes=nodes)


def dist(I, i, j):
    a, b = I["nodes"][i], I["nodes"][j]
    return math.sqrt((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2)


def check_route(I, d, seq, tol):
    """Return (distance, load, errors, info) for one route of day d (0-based)."""
    N = I["nodes"]
    errs = []
    dd = sum(dist(I, a, b) for a, b in zip([0] + seq, seq + [0]))
    load = sum(N[u]["q"] for u in seq)
    if load > I["Q"][d] + tol:
        errs.append(f"load {load} > Q {I['Q'][d]}")
    # backward pass: latest feasible service start at each stop (no lateness allowed)
    latest = [0.0] * len(seq)
    nxt_latest = N[0]["l"]  # latest arrival at the depot
    nxt_node = 0
    for k in range(len(seq) - 1, -1, -1):
        u = seq[k]
        latest[k] = min(N[u]["l"], nxt_latest - N[u]["s"] - dist(I, u, nxt_node))
        nxt_latest, nxt_node = latest[k], u
    dep_latest = latest[0] - dist(I, 0, seq[0]) if seq else N[0]["e"]
    # forward earliest-start schedule from departure time e_0 (feasibility of time windows)
    time, prev = N[0]["e"], 0
    for u in seq:
        S = max(time + dist(I, prev, u), N[u]["e"])
        if S > N[u]["l"] + tol:
            errs.append(f"customer {u} late: start {S:.6f} > l {N[u]['l']}")
        time, prev = S + N[u]["s"], u
    ret0 = time + dist(I, prev, 0)
    if ret0 > N[0]["l"] + tol:
        errs.append(f"return {ret0:.6f} > depot close {N[0]['l']}")
    # minimum duration: depart at the latest feasible departure (>= e_0) and follow earliest starts
    dep = max(N[0]["e"], dep_latest) if seq else N[0]["e"]
    time, prev = dep, 0
    for u in seq:
        time = max(time + dist(I, prev, u), N[u]["e"]) + N[u]["s"]
        prev = u
    ret = time + dist(I, prev, 0)
    dur = ret - dep if seq else 0.0
    if dur > I["D"][d] + tol:
        errs.append(f"duration {dur:.6f} > D {I['D'][d]}")
    return dd, load, errs, dict(departure=dep, duration=dur)


def validate(I, sol, tol=1e-6):
    t, n, m = I["t"], I["n"], I["m"]
    errs = []
    days = sol["days"]
    if len(days) != t:
        errs.append(f"expected {t} days, got {len(days)}")
    visit = {i: set() for i in range(1, n + 1)}
    total = 0.0
    routes_used = 0
    for dobj in days:
        d = int(dobj["day"]) - 1
        if not (0 <= d < t):
            errs.append(f"invalid day {dobj['day']}")
            continue
        seen = set()
        used = 0
        for r in dobj["routes"]:
            seq = [int(c) for c in r["customers"]]
            if not seq:
                continue
            used += 1
            for u in seq:
                if not (1 <= u <= n):
                    errs.append(f"invalid customer id {u}")
                    continue
                if u in seen:
                    errs.append(f"customer {u} twice on day {d + 1}")
                seen.add(u)
                visit[u].add(d)
            if any(not (1 <= u <= n) for u in seq):
                continue
            dd, load, rerrs, _ = check_route(I, d, seq, tol)
            total += dd
            errs += [f"day {d + 1}: {e}" for e in rerrs]
        if used > m:
            errs.append(f"day {d + 1}: {used} routes > m={m}")
        routes_used += used
    for i in range(1, n + 1):
        if frozenset(visit[i]) not in I["nodes"][i]["pats"]:
            errs.append(f"customer {i}: visit days {sorted(x + 1 for x in visit[i])} not an allowed pattern")
    rep = sol.get("objective_distance")
    obj_ok = True
    if rep is not None and abs(rep - total) > 1e-6 * max(1.0, abs(total)):
        obj_ok = False
        errs.append(f"reported objective {rep} != recomputed {total}")
    return dict(schema_version="pvrptw-validation/1", feasible=not errs, objective_recomputed=total,
                objective_reported=rep, objective_matches=obj_ok, routes_used=routes_used,
                n_errors=len(errs), errors=errs[:50], tolerance=tol)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tol = 1e-6
    if "--tol" in sys.argv:
        tol = float(sys.argv[sys.argv.index("--tol") + 1])
        args = [a for a in args if a != str(sys.argv[sys.argv.index("--tol") + 1])]
    I = read_instance(args[0])
    sol = json.load(open(args[1]))
    res = validate(I, sol, tol)
    if "--quiet" not in sys.argv:
        print(json.dumps(res, indent=1))
    sys.exit(0 if res["feasible"] else 1)


if __name__ == "__main__":
    main()
