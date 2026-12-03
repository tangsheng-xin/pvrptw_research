"""CPU smoke test of the full trial pipeline (optimiser -> scheduler -> decode/repair -> validation) on a planted
synthetic instance, no cloud account. Verification only: outputs go to a temporary directory."""
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from algorithms.core.optimizer import BASE_CONFIG  # noqa: E402
from algorithms.core.scheduler import Scheduler, Trial  # noqa: E402
from algorithms.core.validate import evaluate  # noqa: E402
from algorithms.preprocessing.instance import synthetic_planted  # noqa: E402
from utils.io import Events  # noqa: E402


def test_smoke_cpu():
    with tempfile.TemporaryDirectory(prefix="a2_smoke_", ignore_cleanup_errors=True) as out:
        inst = synthetic_planted(3, n=8, D=3, M=2)
        ev = Events(os.path.join(out, "events.jsonl"))
        sch = Scheduler({"synth": inst}, torch.device("cpu"), ev, stage_deadline=time.monotonic() + 120, reserve_s=10, cpu_workers=2,
                        max_batch=4, init_concurrency=2)
        trials = []
        for fam in ("random_diffuse", "geographic"):
            cfg = dict(BASE_CONFIG)
            cfg.update(steps=300, decode_every=50, _label="smoke")
            trials.append(Trial(trial_id=f"smoke_{fam}", instance_key="synth", cfg=cfg, family=fam, seed=1, max_steps=300, max_seconds=60,
                                out_dir=out))
        sch.run_group(trials)
        sch.close()
        ev.close()
        assert len(sch.done) == 2
        for tr in sch.done:
            assert tr.best_cost is not None, tr.trial_id
            sol = tr.best_solution
            assert tr.status in ("completed", "deadline_checkpointed"), tr.status
            assert sol["validator"]["feasible"]
            pat = {int(k): tuple(x - 1 for x in v) for k, v in sol["selected_patterns"].items()}
            routes = {d["day"] - 1: [r["customers"] for r in d["routes"]] for d in sol["days"]}
            ev = evaluate(inst, pat, routes)  # independent re-evaluation of the stored solution
            assert ev["feasible"] and abs(ev["cost"] - tr.best_cost) <= 1e-6 * max(1.0, tr.best_cost)
