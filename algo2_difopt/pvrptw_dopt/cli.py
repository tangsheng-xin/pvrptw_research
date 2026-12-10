"""Command-line interface.

  python -m pvrptw_dopt.cli smoke       --out runs/smoke             # CPU smoke test, no cloud account
  python -m pvrptw_dopt.cli pilot       --out runs/pilot --instance pr01
  python -m pvrptw_dopt.cli stage2      --config configs/stage2.json --out runs/stage2
  python -m pvrptw_dopt.cli stage3-plan --config configs/stage3.json --out runs/stage3_plan   # AutoDL dry run
  python -m pvrptw_dopt.cli manifest    --out runs/stage2 --stage 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")  # unsupported MPS ops must raise, never silently fall back

import torch  # noqa: E402

from . import artifacts as A  # noqa: E402
from .autodl import dry_run_plan  # noqa: E402
from .experiment import ROOT, Stage2, device_pilot, load_instances, pick_device  # noqa: E402
from .instance import synthetic_planted  # noqa: E402
from .optimizer import BASE_CONFIG  # noqa: E402
from .scheduler import Scheduler, Trial  # noqa: E402

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_manifest(out, stage, extra=None):
    m = dict(schema_version="a2-manifest/1", stage=stage, created_wall=time.time(), source_revision=A.source_revision(os.path.join(PKG, "pvrptw_dopt")),
             environment=A.env_info(str(pick_device("auto"))), base_config=BASE_CONFIG,
             dataset_manifest=json.load(open(os.path.join(ROOT, "data", "manifest.json"))),
             references=json.load(open(os.path.join(ROOT, "data", "references", "pvrptw_references.json")))["source"],
             normalization=dict(travel="L_travel / cost_scale, cost_scale = mean depot distance", time="time / time_scale, time_scale = max_d H_d",
                                capacity="(W - Q)/Q", aggregates="sums over index sets (as specified); per-candidate losses summed over the batch"),
             nondeterminism="MPS/CUDA reductions may be non-deterministic; scipy assignment and Python repair are deterministic given seeds")
    if extra:
        m.update(extra)
    A.atomic_json(os.path.join(out, "manifest.json"), m)


def smoke(out):
    os.makedirs(out, exist_ok=True)
    dev = torch.device("cpu")
    inst = synthetic_planted(3, n=8, D=3, M=2)
    instances = {"synth": inst}
    ev = A.Events(os.path.join(out, "events.jsonl"))
    sch = Scheduler(instances, dev, ev, stage_deadline=time.monotonic() + 120, reserve_s=10, cpu_workers=2, max_batch=4, init_concurrency=2)
    trials = []
    for fam in ("random_diffuse", "geographic"):
        cfg = dict(BASE_CONFIG); cfg.update(steps=300, decode_every=50, _label="smoke")
        trials.append(Trial(trial_id=f"smoke_{fam}", instance_key="synth", cfg=cfg, family=fam, seed=1, max_steps=300, max_seconds=60, out_dir=out))
    sch.run_group(trials)
    sch.close()
    rows = [A.trial_row(t, 0, "smoke", "cpu", "synth") for t in sch.done]
    A.write_csv(os.path.join(out, "runs.csv"), rows, A.RUN_FIELDS)
    ev.close()
    for r in rows:
        print(r["trial_id"], r["status"], r["feasible_found"], r["best_cost"])
    write_manifest(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "pilot", "stage2", "stage3-plan", "manifest"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--config")
    ap.add_argument("--instance", default="pr01")
    ap.add_argument("--stage", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "smoke":
        smoke(a.out)
    elif a.cmd == "pilot":
        inst = load_instances([a.instance])[a.instance]
        ev = A.Events(os.path.join(a.out, "events.jsonl"))
        devs = [torch.device("cpu")] + ([torch.device("mps")] if torch.backends.mps.is_available() else []) + ([torch.device("cuda")] if torch.cuda.is_available() else [])
        res = device_pilot(inst, devs, [1, 4, 8, 16, 32, 64], events=ev)
        A.atomic_json(os.path.join(a.out, f"device_pilot_{a.instance}.json"), res)
        ev.close()
    elif a.cmd == "stage2":
        s = Stage2(a.config, a.out)
        write_manifest(a.out, 2, dict(stage_config=s.C, stage_start_wall=s.wall0))
        s.run()
        write_manifest(a.out, 2, dict(stage_config=s.C, stage_start_wall=s.wall0, stage_end_wall=time.time()))
    elif a.cmd == "stage3-plan":
        cfg = json.load(open(a.config))
        A.atomic_json(os.path.join(a.out, "autodl_dry_run_plan.json"), dry_run_plan(cfg))
        from .autodl import AutoDLClient
        log = open(os.path.join(a.out, "autodl_dry_run_calls.jsonl"), "w")
        c = AutoDLClient(dry_run=True, log=lambda s: log.write(s + "\n"))
        c.list()
        try:
            c.create(dict(gpu_spec_uuid="<VERIFY: e.g. 5090-p>", image_uuid="<VERIFY current CUDA/PyTorch image>", cuda_v_from=128,
                          gpu_num=1, instance_name="pvrptw-stage3"), max_price_per_hour=cfg.get("assumed_price_cny_per_hour") or 0,
                     max_hours=cfg["max_rental_hours"], authorised_by_user=False)
        except PermissionError as e:
            log.write(json.dumps(dict(refused=str(e))) + "\n")
        log.close()
        print(open(os.path.join(a.out, "autodl_dry_run_plan.json")).read())
    elif a.cmd == "manifest":
        write_manifest(a.out, a.stage)


if __name__ == "__main__":
    main()
