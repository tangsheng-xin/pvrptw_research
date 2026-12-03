#!/usr/bin/env python3
"""Run one Algorithm-2 experiment from its configuration file.

  python experiments/run_experiment.py a2_stage2 [--fresh]        # Stage 2 on this computer (CPU / CUDA / MPS)
  python experiments/run_experiment.py a2_stage3 [--fresh]        # Stage 3: rents an AutoDL GPU, runs, downloads, powers off
  python experiments/run_experiment.py a2_stage3 --dry-run        # Stage 3: print the planned API calls (no network)
  python experiments/run_experiment.py a2_stage3 --recover [--power-on]   # download + power off an interrupted Stage-3 instance
  (--on-gpu-host [--deadline-s S] is used internally on the rented GPU machine.)

Use the project's virtual environment interpreter: ../.venv/bin/python (macOS/Linux) or ..\\.venv\\Scripts\\python.exe
(Windows). Stage 3 reads AUTODL_TOKEN / AUTODL_AUTHORISE_SPENDING from algo2_difopt/.env.
Results: data/<id>/<id>__*  (file schemas: data/README.md).
"""
import argparse
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")  # unsupported MPS ops must raise, never silently fall back
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import config  # noqa: E402
from utils import dotenv  # noqa: E402


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # Windows consoles/pipes may not be UTF-8 (AutoDL messages can be Chinese)
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--fresh", action="store_true", help="discard this experiment's data first")
    ap.add_argument("--dry-run", action="store_true", help="Stage 3: show the planned API calls only")
    ap.add_argument("--recover", action="store_true", help="Stage 3: download data of a recorded instance and power it off")
    ap.add_argument("--power-on", action="store_true", help="with --recover: power a stopped instance on to download its data")
    ap.add_argument("--on-gpu-host", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--deadline-s", type=float, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    if cfg["kind"] == "gpu_experiment":
        if a.on_gpu_host:
            from experiments import stage3
            return stage3.run(cfg, deadline_s=a.deadline_s)
        dotenv.load()  # no-op if run_all.py already loaded it; values from the shell win
        from experiments import stage3_remote
        return stage3_remote.run(cfg, fresh=a.fresh, dry_run=a.dry_run, recover=a.recover, power_on=a.power_on)
    from experiments import stage2
    return stage2.run(cfg, a.fresh)


if __name__ == "__main__":
    main()
