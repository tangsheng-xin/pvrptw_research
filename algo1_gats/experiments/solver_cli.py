"""Invocation of the compiled solver (build/pvsolve): command lines for seed banks and runs, instance info.

Commands are run with cwd = algo1_gats/ and use paths relative to it, so no absolute (user-specific) path is
written into the experimental data.
"""
import json
import os
import subprocess

from utils import io, paths


def rel(p):
    return os.path.relpath(p, paths.ALGO_ROOT)


def solver_bin():
    return os.path.join(".", rel(paths.SOLVER_BIN))


def instance_file(rcfg, inst):
    return os.path.join(rcfg["_instance_dir"], rcfg["_instances"][inst]["file"])


def bank_cmd(rcfg, inst, bank_seed, out_path):
    args = [solver_bin(), "bank", "--instance", rel(instance_file(rcfg, inst)), "--config", rel(rcfg["_solver_base_path"]),
            "--set", f"bank_seed={bank_seed}", "--out", rel(out_path)]
    for k, v in rcfg["_solver_overrides_flat"].items():
        args += ["--set", f"{k}={io.solver_value(v)}"]
    return args


def solve_cmd(rcfg, run, run_dir, bank_path, deadline_unix):
    """Solver base (--config) + experiment/variant overrides + run identity, all as explicit --set values."""
    args = [solver_bin(), "solve", "--instance", rel(instance_file(rcfg, run["instance"])), "--config", rel(rcfg["_solver_base_path"])]
    sets = dict(run["solver_overrides"])
    info = rcfg["_instances"][run["instance"]]
    sets.update(method=run["method"], workers=run["workers"], seed=run["seed"], bank_seed=run["bank_seed"],
                time_limit=f"{run['time_limit_s']:g}", out_dir=rel(run_dir), run_id=run["run_id"], campaign_id=rcfg["experiment_id"],
                deadline_unix=f"{deadline_unix:.3f}", bank_file=rel(bank_path))
    if info.get("reference_value") is not None:
        sets["reference_value"] = info["reference_value"]
        sets["reference_category"] = info["reference_category"]
    for k, v in sets.items():
        args += ["--set", f"{k}={io.solver_value(v)}"]
    return args


def run_in_root(args, **kw):
    return subprocess.run(args, cwd=paths.ALGO_ROOT, **kw)


def instance_info(path):
    p = run_in_root([solver_bin(), "info", "--instance", rel(path)], capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def source_revision():
    p = run_in_root([solver_bin(), "env"], capture_output=True, text=True, check=True)
    return json.loads(p.stdout)["source_revision"]
