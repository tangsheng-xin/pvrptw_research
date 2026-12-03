"""Loading and resolving experiment configuration files (configs/<experiment_id>.json).

No parameter values live here: every value comes from the configuration files. This module only checks that
the required keys exist, merges the shared solver parameters with the experiment's overrides, attaches the
instance table, and resolves cross-experiment references such as
    "workers": {"from_analysis": "a1_analysis_worker_selection", "key": "selected_workers"}.
"""
import copy
import os

from utils import io, paths

RUN_IDENTITY_KEYS = {"method", "workers", "time_limit", "seed", "bank_seed", "bank_file", "out_dir", "run_id", "campaign_id",
                     "deadline_unix", "reference_value", "reference_category"}

REQUIRED = {
    "calibration": ["experiment_id", "kind", "title", "question", "solver_base", "instance_table", "instances", "methods", "workers",
                    "time_limit_s", "worker_seconds_budget", "replicates", "bank_seed", "variants", "solver_overrides",
                    "run_order_seed", "budget_s", "reserve_s", "watchdog_margin_s", "est_overhead_s", "est_bank_s",
                    "trajectory_checkpoints_s", "analysis"],
    "analysis": ["experiment_id", "kind", "title", "question", "instance_table", "sources", "methods", "workers", "metric",
                 "instance_size_keys", "tie_break"],
}
REQUIRED["experiment"] = REQUIRED["calibration"]
METHODS = {"A", "B", "C", "D"}


class ConfigError(ValueError):
    pass


def load(experiment_id_or_path):
    """Raw configuration (comments removed) + its path and sha256."""
    path = paths.config_path(experiment_id_or_path)
    raw = io.read_json(path)
    cfg = io.strip_comments(raw)
    stem = paths.experiment_id_from_path(path)
    if cfg.get("experiment_id") != stem:
        raise ConfigError(f"{path}: experiment_id '{cfg.get('experiment_id')}' must equal the file name '{stem}'")
    kind = cfg.get("kind")
    if kind not in REQUIRED:
        raise ConfigError(f"{path}: unknown kind {kind!r}")
    missing = [k for k in REQUIRED[kind] if k not in cfg]
    if missing:
        raise ConfigError(f"{path}: missing keys {missing}")
    cfg["_path"] = path
    cfg["_sha256"] = io.sha256_file(path)
    return cfg


def _load_shared(rel):
    p = os.path.join(paths.CONFIG_DIR, rel)
    return p, io.read_json(p)


def solver_overrides_flat(overrides):
    """Nested or dotted overrides -> flat {'ts.task_iters': 1500}; run identity keys are rejected."""
    flat = io.flatten(io.strip_comments(overrides or {}))
    bad = sorted(set(flat) & RUN_IDENTITY_KEYS)
    if bad:
        raise ConfigError(f"run identity keys may not be overridden in configs: {bad}")
    return flat


def resolve_workers(spec):
    """List of worker counts; a {'from_analysis': id, 'key': k} reference is read from that analysis' decision file."""
    if isinstance(spec, list):
        return [int(w) for w in spec], None
    if isinstance(spec, dict) and "from_analysis" in spec:
        src = spec["from_analysis"]
        dec_path = paths.data_file(src, "decision", "json")
        if not os.path.exists(dec_path):
            raise ConfigError(f"workers come from '{src}', but {os.path.relpath(dec_path, paths.ALGO_ROOT)} does not exist yet "
                              f"(run that analysis first)")
        dec = io.read_json(dec_path)
        val = dec[spec.get("key", "selected_workers")]
        prov = dict(from_analysis=src, key=spec.get("key", "selected_workers"), decision_file=os.path.relpath(dec_path, paths.ALGO_ROOT),
                    decision_sha256=io.sha256_file(dec_path), value=val)
        return ([int(val)] if not isinstance(val, list) else [int(v) for v in val]), prov
    raise ConfigError(f"invalid workers specification {spec!r}")


def resolve(cfg):
    """Fully resolved configuration used by the experiment workflow (also written to <id>__design.json)."""
    r = copy.deepcopy(cfg)
    table_path, table = _load_shared(cfg["instance_table"])
    unknown = [i for i in cfg["instances"] if i not in table["instances"]] if "instances" in cfg else []
    if unknown:
        raise ConfigError(f"unknown instances {unknown}")
    r["_instance_table_sha256"] = io.sha256_file(table_path)
    r["_instance_dir"] = os.path.normpath(os.path.join(paths.ALGO_ROOT, table["instance_dir"]))
    if cfg["kind"] == "analysis":
        r["_instances_all"] = table["instances"]
        r["workers"] = [int(w) for w in cfg["workers"]]
        return r
    r["_instances"] = {k: table["instances"][k] for k in cfg["instances"]}
    bad_m = [m for m in cfg["methods"] if m not in METHODS]
    if bad_m:
        raise ConfigError(f"unknown methods {bad_m} (allowed: A, B, C, D)")
    base_path, base = _load_shared(cfg["solver_base"])
    base_flat = io.flatten(io.strip_comments(base))
    bad = sorted(set(base_flat) & RUN_IDENTITY_KEYS)
    if bad:
        raise ConfigError(f"{base_path}: run identity keys {bad} must not be in the solver base")
    r["_solver_base_path"] = base_path
    r["_solver_base_sha256"] = io.sha256_file(base_path)
    r["_solver_base_flat"] = base_flat
    r["_solver_overrides_flat"] = solver_overrides_flat(cfg["solver_overrides"])
    for k in r["_solver_overrides_flat"]:
        if k not in base_flat:
            raise ConfigError(f"solver override '{k}' is not a key of the solver base (typo?)")
    for v in cfg["variants"]:
        v["_overrides_flat"] = solver_overrides_flat(v.get("solver_overrides"))
        for k in v["_overrides_flat"]:
            if k not in base_flat:
                raise ConfigError(f"variant {v['label']}: override '{k}' is not a key of the solver base")
    r["variants"] = cfg["variants"]
    r["workers"], r["_workers_provenance"] = resolve_workers(cfg["workers"])
    if (cfg["time_limit_s"] is None) == (cfg["worker_seconds_budget"] is None):
        raise ConfigError("exactly one of time_limit_s and worker_seconds_budget must be set (the other null)")
    return r


def time_limit(rcfg, workers):
    """Time limit of a run: fixed time_limit_s, or worker_seconds_budget / workers."""
    if rcfg["time_limit_s"] is not None:
        return float(rcfg["time_limit_s"])
    return float(rcfg["worker_seconds_budget"]) / workers
