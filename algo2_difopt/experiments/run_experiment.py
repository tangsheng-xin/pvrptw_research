#!/usr/bin/env python3
"""Run one Algorithm-2 experiment from its configuration file.

  ../.venv/bin/python experiments/run_experiment.py a2_stage2 [--fresh]    # Stage 2 (published small instances)
  ../.venv/bin/python experiments/run_experiment.py a2_stage3              # Stage 3 dry-run plan (no cloud calls)

Results: data/<id>/<id>__*  (file schemas: data/README.md).
"""
import argparse
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")  # unsupported MPS ops must raise, never silently fall back
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import config  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    if cfg["kind"] == "plan":
        from experiments import stage3_plan
        return stage3_plan.run(cfg, a.fresh)
    from experiments import stage2
    return stage2.run(cfg, a.fresh)


if __name__ == "__main__":
    main()
