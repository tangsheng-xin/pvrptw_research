"""Stage 1 - algorithm validation: local correctness verification (CPU; MPS agreement when available).

Verification only: event logs of the tiny exact runs go to a temporary directory; the numerical verification
record is written to utils/tests/reports/stage1_report.json (never to data/).
Run: python -m pytest -q utils/tests/  (from algo2_difopt/, with the project venv interpreter)
"""
import itertools
import json
import math
import os
import random
import sys
import tempfile

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from algorithms.core.decode import decode, repair  # noqa: E402
from algorithms.core.model import Statics, hard_residuals, losses, project_capped_simplex, psi, s_eps, total_loss  # noqa: E402
from algorithms.core.optimizer import BASE_CONFIG, Batch, schedule_values  # noqa: E402
from algorithms.core.validate import evaluate, route_eval, solution_json  # noqa: E402
from algorithms.preprocessing.instance import load_cordeau, synthetic_planted  # noqa: E402
from utils import io, paths  # noqa: E402

TMP = tempfile.mkdtemp(prefix="a2_stage1_")
REPORT = os.path.join(paths.TEST_REPORT_DIR, "stage1_report.json")
RESULTS = {}


def record(k, v):
    RESULTS[k] = v
    os.makedirs(paths.TEST_REPORT_DIR, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(RESULTS, fh, indent=1, default=str)


VARIANTS = dict(
    basic=dict(seed=1, n=6, D=3, M=2),
    waiting=dict(seed=2, n=8, D=3, M=3, waiting=True),
    tight_capacity=dict(seed=3, n=8, D=2, M=2, tight_capacity=True),
    full_route=dict(seed=4, n=7, D=2, M=2, full_route=True),
    competing=dict(seed=5, n=10, D=4, M=3, competing=True),
    duration=dict(seed=6, n=8, D=3, M=2, duration_limit=400.0),
    smoke=dict(seed=7, n=20, D=4, M=3),
)


def planted_vars(inst, st, dtype=torch.float64):
    """Discrete prefix-occupied P from the planted routes, exact schedule T (departure 0), T0 = 0."""
    n, D, M = inst.n, inst.D, inst.M
    P = torch.zeros(1, D, M, n, n, dtype=dtype)
    T = torch.zeros(1, D, M, n, dtype=dtype)
    alpha = torch.zeros(1, n, st.K, dtype=dtype)
    for i in range(1, n + 1):
        k = [tuple(p) for p in inst.patterns[i]].index(tuple(inst.planted["patterns"][i]))
        alpha[0, i - 1, k] = 30.0
    for d in range(D):
        for m, r in enumerate(inst.planted["routes"][d]):
            t, prev = 0.0, 0
            for l, c in enumerate(r):
                P[0, d, m, l, c - 1] = 1.0
                S = max(inst.a[d, c], t + inst.Tt[prev, c])
                T[0, d, m, l] = S / st.time_scale
                t, prev = S + inst.h[c], c
    return dict(alpha=alpha, P=P, T=T, T0=torch.zeros(1, D, M, dtype=dtype))


# ------------------------------------------------------------------ projection
def test_projection_kkt():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(2000, 9, generator=g, dtype=torch.float64) * torch.rand(2000, 1, generator=g, dtype=torch.float64) * 3
    Y = project_capped_simplex(X)
    assert (Y >= -1e-12).all() and (Y.sum(-1) <= 1 + 1e-9).all()
    # variational inequality at all vertices of the polytope {0, e_1..e_n}: (x-y).(z-y) <= 0
    viol = 0.0
    for j in range(-1, X.shape[1]):
        Z = torch.zeros_like(Y)
        if j >= 0:
            Z[:, j] = 1
        viol = max(viol, float(((X - Y) * (Z - Y)).sum(-1).max()))
    assert viol <= 1e-9, viol
    assert torch.allclose(project_capped_simplex(Y), Y, atol=1e-12)  # idempotent
    inside = torch.rand(100, 9, dtype=torch.float64) / 20
    assert torch.allclose(project_capped_simplex(inside), inside)
    record("projection", dict(rows=2000, max_vi_violation=viol, ok=True))


# ------------------------------------------------------------------ smooth violation function
def test_smooth_function():
    z = torch.linspace(-50, 50, 2001, dtype=torch.float64)
    out = {}
    for eps in (1.0, 0.1, 0.01, 0.001):
        e = torch.tensor(eps, dtype=torch.float64)
        s = s_eps(z, e)
        assert torch.isfinite(s).all()
        err = float((s - z.clamp_min(0)).abs().max())
        assert err <= eps * math.log(2) + 1e-12  # sup error eps*log 2 at z = 0
        assert (s >= z.clamp_min(0) - 1e-12).all()
        # positive residual for finite negative z (checked at z = -5 eps; for z << -eps it underflows to 0 in float64)
        assert float(s_eps(torch.tensor(-5 * eps, dtype=torch.float64), e)) > 0
        out[eps] = err
    big = s_eps(torch.tensor([1e6, -1e6], dtype=torch.float64), torch.tensor(1e-3, dtype=torch.float64))
    assert torch.isfinite(big).all() and abs(float(big[0]) - 1e6) < 1e-6 and float(big[1]) >= 0
    record("smooth", dict(sup_error_by_eps=out, stable_extremes=True))


# ------------------------------------------------------------------ planted instances: travel equality, residuals
@pytest.mark.parametrize("name", list(VARIANTS))
def test_planted_discrete(name):
    inst = synthetic_planted(**VARIANTS[name])
    st = Statics(inst, torch.device("cpu"), torch.float64)
    V = planted_vars(inst, st)
    pat = {i: tuple(p) for i, p in inst.planted["patterns"].items()}
    ev = evaluate(inst, pat, inst.planted["routes"])
    assert ev["feasible"], ev["errors"]  # planted schedule is feasible by construction
    eps = torch.tensor([1e-4], dtype=torch.float64); tau = torch.tensor([1.0], dtype=torch.float64)
    t = losses(V, st, eps, tau)
    travel = float(t["travel"][0]) * st.cost_scale
    assert abs(travel - ev["cost"]) <= 1e-8 * max(1, ev["cost"]), (travel, ev["cost"])  # discrete travel equality
    hr = hard_residuals(V, st)
    assert float(hr["cap_excess"][0]) <= 1e-9 and float(hr["prefix_violation"][0]) <= 1e-12
    assert float(hr["window_violation_time"][0]) <= 1e-6 and float(hr["route_fractionality"][0]) <= 1e-12
    assert float(t["link"][0]) <= 1e-12
    # smooth penalties of a feasible point are small but generally NOT zero
    smooth = {k: float(t[k][0]) for k in ("cap", "prefix", "time", "window", "ret")}
    record(f"planted_{name}", dict(exact_cost=ev["cost"], model_travel=travel, smooth_terms_at_feasible_point=smooth,
                                   hard_residuals={k: float(v[0]) for k, v in hr.items()}, unused_vehicles=sum(1 for d in inst.planted["routes"] for r in inst.planted["routes"][d] if not r)))


def test_infeasible_example():
    inst = synthetic_planted(8, n=6, D=2, M=2, infeasible=True)
    pat = {i: tuple(p) for i, p in inst.planted["patterns"].items()}
    ev = evaluate(inst, pat, inst.planted["routes"])
    assert not ev["feasible"]
    rp, rr, st = repair(inst, pat, inst.planted["routes"], random.Random(0))
    assert not evaluate(inst, rp, rr)["feasible"]  # unreachable window: no repair can fix it
    record("infeasible_example", dict(rejected=True, repair_unplaced=st["unplaced"]))


# ------------------------------------------------------------------ gradients
def test_gradcheck():
    inst = synthetic_planted(11, n=4, D=2, M=2, duration_limit=300.0)
    st = Statics(inst, torch.device("cpu"), torch.float64)
    g = torch.Generator().manual_seed(1)
    alpha = torch.randn(1, inst.n, st.K, dtype=torch.float64, generator=g, requires_grad=True)
    P = project_capped_simplex(torch.rand(1, inst.D, inst.M, inst.n, inst.n, dtype=torch.float64, generator=g) * 0.4).requires_grad_(True)
    T = (torch.rand(1, inst.D, inst.M, inst.n, dtype=torch.float64, generator=g) * 0.5).requires_grad_(True)
    T0 = (torch.rand(1, inst.D, inst.M, dtype=torch.float64, generator=g) * 0.1).requires_grad_(True)
    lam = torch.rand(1, 9, dtype=torch.float64, generator=g) + 0.5
    eps = torch.tensor([0.05], dtype=torch.float64); tau = torch.tensor([0.7], dtype=torch.float64)

    def f(a, p, tt, t0):
        return total_loss(losses(dict(alpha=a, P=p, T=tt, T0=t0), st, eps, tau), lam).sum()

    assert torch.autograd.gradcheck(f, (alpha, P, T, T0), eps=1e-6, atol=1e-5, rtol=1e-4)
    record("gradcheck", dict(ok=True, dtype="float64"))


# ------------------------------------------------------------------ decoding coverage
def test_decoding_coverage():
    inst = synthetic_planted(12, n=12, D=3, M=3)
    rng = np.random.default_rng(0)
    for trial in range(20):
        x = rng.random((inst.n, max(len(p) for p in inst.patterns[1:])))
        P = rng.random((inst.D, inst.M, inst.n, inst.n))
        pat, routes = decode(inst, dict(x=x, P=P, T=None))
        for i in range(1, inst.n + 1):
            assert tuple(pat[i]) in [tuple(p) for p in inst.patterns[i]]
            for d in range(inst.D):
                cnt = sum(r.count(i) for r in routes[d])
                assert cnt == (1 if d in pat[i] else 0)
        assert all(len(routes[d]) <= inst.M for d in routes)
    record("decoding_coverage", dict(trials=20, ok=True))


# ------------------------------------------------------------------ one-day reduction and fixed-pattern decomposition
def test_one_day_reduction():
    inst = synthetic_planted(13, n=7, D=1, M=2, competing=False)
    st = Statics(inst, torch.device("cpu"), torch.float64)
    g = torch.Generator().manual_seed(2)
    P = project_capped_simplex(torch.rand(1, 1, inst.M, inst.n, inst.n, dtype=torch.float64, generator=g) * 0.3)
    V = dict(alpha=torch.randn(1, inst.n, st.K, dtype=torch.float64, generator=g), P=P,
             T=torch.rand(1, 1, inst.M, inst.n, dtype=torch.float64, generator=g), T0=torch.zeros(1, 1, inst.M, dtype=torch.float64))
    t = losses(V, st, torch.tensor([0.05], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64))
    assert torch.allclose(t["_y"], torch.ones_like(t["_y"]))          # every customer visited on the single day
    assert abs(float(t["pdisc"][0])) <= 1e-12                          # single pattern -> no pattern fractionality
    cov = ((P.sum(dim=(2, 3)) - 1.0) ** 2).sum()
    assert abs(float(t["link"][0] - cov)) <= 1e-12                     # link == VRPTW coverage residual
    record("one_day_reduction", dict(ok=True))


def test_fixed_pattern_decomposition():
    inst = synthetic_planted(14, n=8, D=3, M=2, competing=False)
    st = Statics(inst, torch.device("cpu"), torch.float64)
    g = torch.Generator().manual_seed(3)
    P = project_capped_simplex(torch.rand(1, inst.D, inst.M, inst.n, inst.n, dtype=torch.float64, generator=g) * 0.3)
    base = dict(alpha=torch.zeros(1, inst.n, st.K, dtype=torch.float64), P=P,
                T=torch.rand(1, inst.D, inst.M, inst.n, dtype=torch.float64, generator=g) * 0.6, T0=torch.zeros(1, inst.D, inst.M, dtype=torch.float64))
    eps = torch.tensor([0.02], dtype=torch.float64); tau = torch.tensor([1.0], dtype=torch.float64)
    full = losses(base, st, eps, tau)
    acc = {k: 0.0 for k in ("travel", "cap", "prefix", "time", "window", "ret", "rdisc")}
    for d in range(inst.D):
        Pd = torch.zeros_like(P); Pd[:, d] = P[:, d]
        td = losses(dict(base, P=Pd), st, eps, tau)
        for k in acc:
            acc[k] += float(td[k][0])
    # per-day additivity: term(P) = sum_d term(P_d only) - (D-1) * term(P = 0)   (smooth terms have a constant
    # residual at zero occupancy, e.g. psi(0) = (eps ln 2)^2, which the identity accounts for)
    t0 = losses(dict(base, P=torch.zeros_like(P)), st, eps, tau)
    for k in acc:
        dec = acc[k] - (inst.D - 1) * float(t0[k][0])
        assert abs(dec - float(full[k][0])) <= 1e-9 * max(1, abs(dec)), (k, dec, float(full[k][0]))
    record("fixed_pattern_decomposition", dict(ok=True, terms=list(acc)))


# ------------------------------------------------------------------ CPU / MPS agreement
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_cpu_mps_agreement():
    inst = synthetic_planted(15, n=10, D=3, M=2, duration_limit=500.0)
    res = {}
    for dev in ("cpu", "mps"):
        b = Batch(inst, 2, torch.device(dev), torch.float32)
        for s in range(2):
            cfg = dict(BASE_CONFIG); cfg["_label"] = "agree"
            b.admit(s, f"t{s}", cfg, "random_diffuse", 100 + s)
        for v in b.vars.values():
            v.requires_grad_(True)
        t = b.loss_terms()
        from algorithms.core.model import total_loss as TL
        L = TL(t, b.lam).sum()
        L.backward()
        res[dev] = (float(L.detach().cpu()), {k: v.grad.detach().cpu().clone() for k, v in b.vars.items()})
    rel = abs(res["cpu"][0] - res["mps"][0]) / max(1e-9, abs(res["cpu"][0]))
    gmax = max(float((res["cpu"][1][k] - res["mps"][1][k]).abs().max() / (res["cpu"][1][k].abs().max() + 1e-12)) for k in res["cpu"][1])
    assert rel < 1e-4 and gmax < 1e-3, (rel, gmax)
    record("cpu_mps_agreement", dict(loss_rel_diff=rel, grad_max_rel_diff=gmax))


# ------------------------------------------------------------------ tiny exact enumeration vs optimiser+decoder+repair
def brute_force(inst):
    best = None
    memo = {}
    for combo in itertools.product(*[inst.patterns[i] for i in range(1, inst.n + 1)]):
        tot, plan = 0.0, {}
        for d in range(inst.D):
            sub = tuple(i + 1 for i in range(inst.n) if d in combo[i])
            if (d, sub) not in memo:
                bb = None
                for perm in itertools.permutations(sub):
                    k = len(perm)
                    for cuts in range(0, min(inst.M, max(1, k))):
                        for pos in itertools.combinations(range(1, k), cuts):
                            bnd = [0, *pos, k]
                            rts = [list(perm[bnd[a]:bnd[a + 1]]) for a in range(len(bnd) - 1)]
                            ev = evaluate(inst, {}, {d: rts}) if False else None
                            c, ok = 0.0, True
                            for r in rts:
                                e = route_eval(inst, d, r)
                                if e["load"] > inst.Q + 1e-6 or e["late"] > 1e-6 or e["ret_late"] > 1e-6 or e["dur_excess"] > 1e-6:
                                    ok = False
                                    break
                                c += e["dist"]
                            if ok and (bb is None or c < bb[0]):
                                bb = (c, rts)
                    if k == 0:
                        bb = (0.0, [])
                memo[(d, sub)] = bb
            if memo[(d, sub)] is None:
                tot = None
                break
            tot += memo[(d, sub)][0]
        if tot is not None and (best is None or tot < best):
            best = tot
    return best


def test_tiny_exact():
    from algorithms.core.scheduler import Scheduler, Trial
    from utils.io import Events
    import time
    out = []
    for seed in (21, 22, 23):
        inst = synthetic_planted(seed, n=6, D=2, M=2)
        opt = brute_force(inst)
        ev = Events(os.path.join(TMP, f"tiny_{seed}_events.jsonl"))
        sch = Scheduler({"t": inst}, torch.device("cpu"), ev, stage_deadline=time.monotonic() + 60, reserve_s=5, cpu_workers=2, max_batch=4, init_concurrency=4)
        trials = []
        for fam in ("random_diffuse", "random_concentrated", "geographic", "capacity_balanced"):
            cfg = dict(BASE_CONFIG); cfg.update(steps=400, decode_every=50, _label="tiny")
            trials.append(Trial(trial_id=f"tiny{seed}_{fam}", instance_key="t", cfg=cfg, family=fam, seed=seed, max_steps=400, max_seconds=30, out_dir=TMP))
        sch.run_group(trials)
        sch.close(); ev.close()
        best = min([t.best_cost for t in sch.done if t.best_cost is not None], default=None)
        out.append(dict(seed=seed, exact_opt=opt, best_found=best, gap_pct=None if (best is None or not opt) else 100 * (best - opt) / opt))
        assert best is not None, "no feasible solution found on a tiny planted instance"
        assert best >= opt - 1e-6  # never better than the proven optimum
    record("tiny_exact", out)


# ------------------------------------------------------------------ configuration / data consistency
def test_solver_base_matches_algorithm_defaults():
    base = io.strip_comments(io.read_json(os.path.join(paths.SHARED_CONFIG_DIR, "a2_solver_base.json")))
    assert base == BASE_CONFIG, {k: (base.get(k), BASE_CONFIG.get(k)) for k in set(base) | set(BASE_CONFIG) if base.get(k) != BASE_CONFIG.get(k)}
    record("solver_base_matches_defaults", dict(ok=True, keys=len(base)))


def test_benchmark_instances_parse():
    man = io.read_json(paths.DATASET_MANIFEST)
    out = {}
    for d in man["datasets"]:
        key = d["instance"]
        inst = load_cordeau(paths.instance_file(key))
        assert inst.sha256 == d["sha256"] and inst.n == d["n"] and inst.D == d["t"] and inst.M == d["m"], key
        out[key] = dict(n=inst.n, days=inst.D, vehicles=inst.M)
    record("benchmark_instances_parse", dict(instances=len(out), ok=True))
