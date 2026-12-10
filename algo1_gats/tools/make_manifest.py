#!/usr/bin/env python3
"""Generate the predeclared production manifest (balanced, blocked, seeded-randomized order)."""
import json, random, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
refs = json.load(open(os.path.join(ROOT, "..", "data", "references", "pvrptw_references.json")))["instances"]
def inst(k):
    r = refs[k]
    return dict(path=f"../data/instances/cordeau2001_pvrptw/{k}.txt", reference_value=r["reference_value"] if r["directly_comparable"] else None,
                reference_category=r["reference_category"] if r["directly_comparable"] else "none")
def manifest(cid, final, main_reps, scale_inst, scale_reps, T, T_cpu, time_scale=1.0):
    rnd = random.Random(20261201)
    blocks = []
    T = T * time_scale; T_cpu = T_cpu * time_scale
    for rep in range(1, main_reps + 1):            # replicate-major so truncation keeps instance balance
        for k in final:
            runs = [dict(run_id=f"main_{k}_r{rep}_{m}_W10", instance=k, method=m, workers=10, seed=rep, bank_seed=rep, time_limit=T) for m in "ABCD"]
            rnd.shuffle(runs)
            blocks.append(dict(block_id=f"main_{k}_r{rep}", kind="main_fixed_wall", runs=runs))
    for rep in range(1, scale_reps + 1):
        for k in scale_inst:
            runs = [dict(run_id=f"scale_{k}_r{rep}_{m}_W{w}", instance=k, method=m, workers=w, seed=rep, bank_seed=rep, time_limit=T) for m in "AD" for w in (1, 4)]
            rnd.shuffle(runs)
            blocks.append(dict(block_id=f"scale_{k}_r{rep}", kind="scaling_fixed_wall", runs=runs))
    for rep in range(1, scale_reps + 1):
        for k in scale_inst:
            runs = [dict(run_id=f"cpu_{k}_r{rep}_{m}_W10_T{int(T_cpu)}", instance=k, method=m, workers=10, seed=rep, bank_seed=rep, time_limit=T_cpu) for m in "AD"]
            rnd.shuffle(runs)
            blocks.append(dict(block_id=f"cpu_{k}_r{rep}", kind="fixed_cpu_budget", runs=runs))
    for rep in range(1, scale_reps + 1):
        for k in scale_inst:
            blocks.append(dict(block_id=f"abl_{k}_r{rep}", kind="ablation_xinit", runs=[dict(run_id=f"abl_{k}_r{rep}_E_W10", instance=k, method="E", workers=10, seed=rep, bank_seed=rep, time_limit=T)]))
    banks = sorted({(r["instance"], r["bank_seed"]) for b in blocks for r in b["runs"]})
    return dict(campaign_id=cid, budget_s=21600, planned_s=19800, reserve_s=600, est_overhead_s=5, est_bank_s=5, watchdog_margin_s=30,
                binary="build/pvsolve", base_config="configs/base.json", common_sets={},
                instances={k: inst(k) for k in sorted({r["instance"] for b in blocks for r in b["runs"]})},
                banks=[dict(instance=k, bank_seed=s) for k, s in banks], blocks=blocks,
                design=dict(final_instances=final, tuning_instances_excluded=["pr03", "pr09", "pr13", "pr08(dev)"],
                            main=f"W=10, T={T}s, methods A-D, {main_reps} paired replicates (shared bank+seed per block)",
                            scaling=f"W in (1,4) + W=10 from main, methods A,D, instances {scale_inst}, {scale_reps} reps",
                            fixed_cpu=f"aggregate worker CPU ~ 4x{T}s: W=4,T={T}s (scaling runs) vs W=10,T={T_cpu}s", ablation="E = crossover at initialisation only, then independent TS",
                            order="blocks: main (replicate-major), scaling, cpu-budget, ablation; run order randomized within block (seed 20261201)",
                            stop_policy="block-level: start a block only if its whole estimate fits before deadline - reserve"))
if __name__ == "__main__":
    which = sys.argv[1]
    if which == "production":
        m = manifest("prod_A1_20261201", ["pr02", "pr04", "pr10", "pr14", "pr16"], 4, ["pr04", "pr14"], 3, 120, 48)
    else:  # tiny orchestration test
        m = manifest("dry_test", ["pr02"], 1, ["pr02"], 1, 4, 2)
        m["blocks"] = m["blocks"][:2]; m["budget_s"] = 600; m["reserve_s"] = 10
    json.dump(m, open(sys.argv[2], "w"), indent=1)
    tot = sum(r["time_limit"] + m["est_overhead_s"] for b in m["blocks"] for r in b["runs"])
    print(len(m["blocks"]), "blocks", sum(len(b["runs"]) for b in m["blocks"]), "runs", round(tot / 3600, 3), "h estimated")
