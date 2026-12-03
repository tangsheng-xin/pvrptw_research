#!/usr/bin/env python3
"""Dataset preprocessing: reader of the Cordeau et al. (2001) PVRPTW format (type 5) and instance statistics.

Format (benchmarks/README.md): header `type m n t`, then t lines `D Q`, then per node
`i x y d q f a <a pattern codes> e l`; pattern codes are decimal values of a t-bit string, day 1 = left-most bit.
The C++ solver has its own reader (algorithms/solver/instance.hpp); this Python reader is used by the
independent validator (utils/validator.py), the test utilities and the instance table generator.

Usage: python3 -I algorithms/preprocessing/cordeau.py FILE [FILE ...]   -> prints statistics as JSON lines
"""
import hashlib
import json
import os
import sys


def read_instance(path):
    with open(path) as f:
        tok = f.read().split()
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


def instance_stats(path):
    """Size / structure statistics used to rank instances (e.g. 'large dataset' in the worker selection)."""
    I = read_instance(path)
    cust = I["nodes"][1:]
    tw = [c["l"] - c["e"] for c in cust]
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return dict(
        file=os.path.basename(path), sha256=sha, n=I["n"], m=I["m"], t=I["t"], D=I["D"][0], Q=I["Q"][0],
        total_visits=sum(c["f"] for c in cust), total_demand=sum(c["q"] * c["f"] for c in cust),
        mean_tw_width=round(sum(tw) / len(tw), 2),
        flexible_customers=sum(1 for c in cust if len(c["pats"]) > 1),
    )


if __name__ == "__main__":
    for fp in sys.argv[1:]:
        print(json.dumps(instance_stats(fp)))
