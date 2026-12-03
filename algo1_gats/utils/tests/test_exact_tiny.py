#!/usr/bin/env python3
"""Exact enumeration on tiny random PVRPTW instances, compared with the C++ solver.

For each tiny instance (n<=7 customers, t=3 days, m=2): enumerate every pattern assignment and, per day and
customer subset, every split into <= m ordered routes; feasibility and cost use validate_solution.py's
independent route checker. Then run `pvsolve solve` (method A, 1 worker, short limit, shared solver parameters)
and compare. Verification only: instances and solver outputs go to a temporary directory; a pass/fail report is
written to utils/tests/reports/exact_tiny.json (never to data/).
Usage: python3 -I utils/tests/test_exact_tiny.py [n_instances]
"""
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils import io, paths  # noqa: E402
from utils import validator as V  # noqa: E402


def make_instance(seed, n=6, t=3, m=2):
    rng = random.Random(seed)
    lines = [f"5 {m} {n} {t}"]
    D, Q = (400 if seed % 2 == 0 else 150), 30  # odd seeds: tight route-duration limit
    lines += [f"{D} {Q}"] * t
    lines.append("0 0 0 0 0 0 0 0 1000")
    for i in range(1, n + 1):
        x, y = rng.uniform(-40, 40), rng.uniform(-40, 40)
        f = rng.choice([1, 1, 2, 3]) if t >= 3 else 1
        allp = [c for c in range(1, 2 ** t) if bin(c).count("1") == f]
        pats = rng.sample(allp, k=min(len(allp), rng.choice([1, 2, 3])))
        e = rng.uniform(0, 150)
        l = e + rng.uniform(40, 200)
        q = rng.randint(3, 12)
        lines.append(f"{i} {x:.3f} {y:.3f} {rng.randint(2, 10)} {q} {f} {len(pats)} {' '.join(map(str, pats))} {e:.1f} {l:.1f}")
    return "\n".join(lines) + "\n"


def best_day_routing(I, d, subset):
    """Min-cost feasible routing of `subset` on day d with <= m routes; None if infeasible."""
    m = I["m"]
    best = None
    cust = list(subset)
    if not cust:
        return 0.0, []
    for perm in itertools.permutations(cust):
        k = len(perm)
        for cuts in range(0, min(m, k)):
            for pos in itertools.combinations(range(1, k), cuts):
                bounds = [0, *pos, k]
                routes = [list(perm[bounds[a]:bounds[a + 1]]) for a in range(len(bounds) - 1)]
                cost, ok = 0.0, True
                for r in routes:
                    dd, load, errs, _ = V.check_route(I, d, r, 1e-9)
                    if errs:
                        ok = False
                        break
                    cost += dd
                if ok and (best is None or cost < best[0] - 1e-12):
                    best = (cost, routes)
    return best


def exact(I):
    n, t = I["n"], I["t"]
    memo = {}
    best = None
    choices = [sorted(I["nodes"][i]["pats"], key=sorted) for i in range(1, n + 1)]
    for combo in itertools.product(*choices):
        total, plan = 0.0, []
        for d in range(t):
            sub = frozenset(i + 1 for i in range(n) if d in combo[i])
            key = (d, sub)
            if key not in memo:
                memo[key] = best_day_routing(I, d, sorted(sub))
            r = memo[key]
            if r is None:
                total = None
                break
            total += r[0]
            plan.append(r[1])
        if total is not None and (best is None or total < best[0] - 1e-12):
            best = (total, plan)
    return best


def main(k=None):
    binary = paths.SOLVER_BIN
    k = k if k is not None else (int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    tmp = tempfile.TemporaryDirectory(prefix="a1_exact_tiny_")
    out = tmp.name
    results = []
    for s in range(k):
        path = os.path.join(out, f"tiny_{s}.txt")
        open(path, "w").write(make_instance(1000 + s))
        I = V.read_instance(path)
        ex = exact(I)
        run_dir = os.path.join(out, f"run_{s}")
        subprocess.run([binary, "solve", "--instance", path, "--config", os.path.join(paths.SHARED_CONFIG_DIR, "a1_solver_base.json"), "--set", "method=A", "--set", "workers=1", "--set", "time_limit=3",
                        "--set", f"out_dir={run_dir}", "--set", f"run_id=tiny{s}", "--set", "bank_size=8", "--set", "n_seeds=4",
                        "--set", "snapshot_interval=100"], check=True, capture_output=True)
        summ = json.load(open(os.path.join(run_dir, "run_summary.json")))
        solver = summ["best_feasible"]["cost"]
        val = None
        if summ["best_feasible"]["found"]:
            val = V.validate(I, json.load(open(os.path.join(run_dir, "best_solution.json"))))["feasible"]
        exact_cost = ex[0] if ex else None
        match = (exact_cost is None and solver is None) or (exact_cost is not None and solver is not None and abs(exact_cost - solver) <= 1e-6 * max(1, exact_cost))
        results.append(dict(instance=f"tiny_{s}", seed=1000 + s, exact=exact_cost, solver=solver, solver_validated=val, match=match))
        print(results[-1])
    ok = all(r["match"] and r["solver_validated"] is not False for r in results)
    io.write_json(os.path.join(paths.TEST_REPORT_DIR, "exact_tiny.json"), dict(schema_version="exact-tiny/2", results=results, all_match=ok))
    tmp.cleanup()
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
