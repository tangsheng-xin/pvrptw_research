"""Expansion of a resolved configuration into blocks of runs (the experimental design).

Blocks are (replicate, instance) pairs in replicate-major order, so that a truncated experiment keeps its
instance balance; inside a block every (method, workers, variant) combination appears once, in an order
shuffled with the configuration's run_order_seed. All runs of a block share the seed bank and the RNG seed
(paired design): seed = replicate id, bank_seed = replicate id or the fixed value of `bank_seed`.
"""
import random

from . import config as C


def fmt_num(x):
    return f"{x:g}"


def run_id(inst, rep, method, w, T, variant, multi_variant):
    rid = f"{inst}_r{rep}_{method}_W{w}_T{fmt_num(T)}"
    return rid + (f"_{variant}" if multi_variant else "")


def expand(rcfg):
    rnd = random.Random(rcfg["run_order_seed"])
    variants = rcfg["variants"]
    multi = len(variants) > 1
    blocks = []
    for rep in rcfg["replicates"]:
        bank_seed = rep if rcfg["bank_seed"] == "replicate" else int(rcfg["bank_seed"])
        for inst in rcfg["instances"]:
            runs = []
            for m in rcfg["methods"]:
                for v in variants:
                    if v.get("methods") and m not in v["methods"]:
                        continue
                    for w in rcfg["workers"]:
                        T = C.time_limit(rcfg, w)
                        overrides = dict(rcfg["_solver_overrides_flat"])
                        overrides.update(v["_overrides_flat"])
                        runs.append(dict(run_id=run_id(inst, rep, m, w, T, v["label"], multi), block_id=f"{inst}_r{rep}",
                                         instance=inst, method=m, workers=w, time_limit_s=T, worker_seconds=w * T,
                                         replicate=rep, seed=rep, bank_seed=bank_seed, variant=v["label"],
                                         variant_is_default=bool(v.get("default")), solver_overrides=overrides))
            rnd.shuffle(runs)
            if runs:
                blocks.append(dict(block_id=f"{inst}_r{rep}", instance=inst, replicate=rep, bank_seed=bank_seed, runs=runs))
    ids = [r["run_id"] for b in blocks for r in b["runs"]]
    if len(ids) != len(set(ids)):
        raise C.ConfigError("duplicate run ids in the expanded design")
    return blocks


def banks_needed(blocks):
    return sorted({(b["instance"], b["bank_seed"]) for b in blocks})


def estimate(rcfg, blocks):
    runs = [r for b in blocks for r in b["runs"]]
    est_runs = sum(r["time_limit_s"] + rcfg["est_overhead_s"] for r in runs)
    est_banks = rcfg["est_bank_s"] * len(banks_needed(blocks))
    return dict(blocks=len(blocks), runs=len(runs), est_runs_s=est_runs, est_banks_s=est_banks, est_total_s=est_runs + est_banks,
                est_total_h=(est_runs + est_banks) / 3600, budget_s=rcfg["budget_s"], reserve_s=rcfg["reserve_s"])
