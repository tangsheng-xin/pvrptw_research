"""Loading experiment configuration files (configs/<experiment_id>.json) for Algorithm 2.

Checks the required keys, strips comment keys (starting with '_'), and merges the shared solver parameters
(configs/shared/a2_solver_base.json) with the experiment's 'solver_overrides'. No parameter values live here.
"""
import os

from utils import io, paths

REQUIRED = {
    "experiment": ["experiment_id", "kind", "title", "question", "solver_base", "solver_overrides", "device", "stage_deadline_h",
                   "dev_instances", "heldout_instances", "aux_heldout", "tuning_family", "seeds_tuning", "seeds_final",
                   "max_seconds_per_trial", "sweep", "caps_min", "isolation_cap_min", "combination_min_remaining_s",
                   "hard_deadline_margin_s", "baseline_default_budget_s", "baseline_deadline_margin_s", "reserve_s", "cpu_workers",
                   "decode_queue", "max_batch", "init_concurrency", "repair_seconds", "pilot_batch_sizes", "pilot_steps",
                   "trajectory_fracs"],
    "gpu_experiment": ["experiment_id", "kind", "title", "question", "solver_base", "solver_overrides", "frozen_config_from", "device",
                       "stage_deadline_h", "instances", "seeds", "init_families", "max_seconds_per_trial", "reserve_s",
                       "hard_deadline_margin_s", "cpu_workers", "decode_queue", "max_batch", "init_concurrency", "repair_seconds",
                       "pilot_batch_sizes", "pilot_steps", "trajectory_fracs", "platform"],
}
PLATFORM_REQUIRED = ["provider", "api_host", "gpu_spec_uuid", "req_gpu_amount", "image_uuid", "cuda_v_from", "data_center_list",
                     "expand_system_disk_by_gb", "instance_name_prefix", "remote_dir", "python_setup", "python_version",
                     "python_executable", "pip_index_url", "torch_index_url", "use_network_turbo", "max_rental_hours",
                     "boot_timeout_min", "ssh_timeout_min", "setup_timeout_min", "download_reserve_min", "power_off_timeout_min",
                     "status_poll_s", "job_poll_s", "remote_watchdog", "release_after_download"]


class ConfigError(ValueError):
    pass


def load(experiment_id_or_path):
    path = paths.config_path(experiment_id_or_path)
    cfg = io.strip_comments(io.read_json(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    if cfg.get("experiment_id") != stem:
        raise ConfigError(f"{path}: experiment_id must equal the file name '{stem}'")
    if cfg.get("kind") not in REQUIRED:
        raise ConfigError(f"{path}: unknown kind {cfg.get('kind')!r}")
    missing = [k for k in REQUIRED[cfg["kind"]] if k not in cfg]
    if missing:
        raise ConfigError(f"{path}: missing keys {missing}")
    if cfg["kind"] == "gpu_experiment":
        missing = [k for k in PLATFORM_REQUIRED if k not in cfg["platform"]]
        if missing:
            raise ConfigError(f"{path}: missing platform keys {missing}")
        P = cfg["platform"]
        if P["provider"] != "autodl":
            raise ConfigError(f"{path}: only platform.provider 'autodl' is implemented")
        if P["python_setup"] not in ("create", "existing"):
            raise ConfigError(f"{path}: platform.python_setup must be 'create' or 'existing'")
        if not str(P["remote_dir"]).startswith("/"):
            raise ConfigError(f"{path}: platform.remote_dir must be an absolute POSIX path on the GPU machine")
        if not (0 < P["max_rental_hours"] <= 48):
            raise ConfigError(f"{path}: platform.max_rental_hours must be in (0, 48]")
    base_path = os.path.join(paths.CONFIG_DIR, cfg["solver_base"])
    base = io.strip_comments(io.read_json(base_path))
    unknown = [k for k in cfg["solver_overrides"] if k not in base]
    unknown += [k for k in cfg.get("sweep", {}) if k not in base]
    if unknown:
        raise ConfigError(f"{path}: solver keys {unknown} are not in {cfg['solver_base']}")
    solver = dict(base)
    solver.update(cfg["solver_overrides"])
    cfg["_solver"] = solver
    cfg["_path"] = path
    cfg["_sha256"] = io.sha256_file(path)
    cfg["_solver_base_sha256"] = io.sha256_file(base_path)
    return cfg
