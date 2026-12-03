#!/usr/bin/env python3
"""Run one Algorithm-1 experiment from its configuration file.

  python3 -I experiments/run_experiment.py a1_exp_worker_scaling            # run / resume, export, summarize
  python3 -I experiments/run_experiment.py a1_exp_worker_scaling --plan     # print the design estimate only
  python3 -I experiments/run_experiment.py a1_exp_worker_scaling --fresh    # delete data/<id>/ first
  python3 -I experiments/run_experiment.py a1_exp_worker_scaling --export   # re-export / re-summarize only
  python3 -I experiments/run_experiment.py a1_analysis_worker_selection     # analysis configurations

The argument is an experiment id (configs/<id>.json) or a path to a configuration file.
Results: data/<id>/<id>__*.  Requires the solver binary (make all).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import analysis, config, design, export, runner, select_workers  # noqa: E402
from utils import io, paths  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--export", action="store_true", help="only re-export and re-summarize existing data")
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    rcfg = config.resolve(cfg)
    if cfg["kind"] == "analysis":
        return select_workers.run(cfg, rcfg)
    if not os.path.exists(paths.SOLVER_BIN):
        raise SystemExit("solver binary missing: run `make all` in algo1_gats/")
    blocks = design.expand(rcfg)
    if a.plan:
        print(json.dumps(dict(experiment_id=cfg["experiment_id"], workers=rcfg["workers"], **design.estimate(rcfg, blocks)), indent=1))
        return None
    if a.export:
        doc = io.read_json(paths.data_file(cfg["experiment_id"], "design", "json"))
    else:
        doc = runner.run(cfg, rcfg, fresh=a.fresh)
    rows, traj = export.export(rcfg, doc)
    rows = io.read_csv(paths.data_file(cfg["experiment_id"], "runs", "csv"))
    traj = io.read_csv(paths.data_file(cfg["experiment_id"], "trajectory", "csv"))
    s = analysis.summarize(rcfg, doc, rows, traj)
    analysis.print_summary(s)
    return s


if __name__ == "__main__":
    main()
