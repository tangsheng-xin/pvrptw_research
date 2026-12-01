#!/usr/bin/env python3
"""Stage-2 wrapper: records the stage start FIRST (the 4-hour limit includes setup and the device pilot),
runs the device/batching pilot, chooses the device by measured throughput, then runs the Stage-2 driver.
Usage: ../.venv/bin/python run_stage2.py configs/stage2.json runs/stage2
"""
import json
import os
import subprocess
import sys
import time

cfg_path, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
sf = os.path.join(out, "STAGE_START_WALL")
if os.path.exists(sf):          # resuming / continuing: the stage clock never resets
    start = float(open(sf).read())
else:
    start = time.time()
    open(sf, "w").write(repr(start))
C = json.load(open(cfg_path))
C["stage_start_wall"] = start
py = sys.executable
env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0")
pilot_dir = os.path.join(out, "pilot")
subprocess.run([py, "-m", "pvrptw_dopt.cli", "pilot", "--out", pilot_dir, "--instance", C["dev_instances"][0]], check=True, env=env,
               cwd=os.path.dirname(os.path.abspath(__file__)))
res = json.load(open(os.path.join(pilot_dir, f"device_pilot_{C['dev_instances'][0]}.json")))
ok = [r for r in res if r.get("ok") and r["batch"] <= C["max_batch"]]
best = max(ok, key=lambda r: r["candidate_steps_per_s"])
dev_choice = dict(chosen=best["device"], at_batch=best["batch"], candidate_steps_per_s=best["candidate_steps_per_s"],
                  rule="device with the highest measured candidate-steps/s at any batch <= max_batch", pilot=res)
C["device"] = best["device"]
C["device_choice"] = dev_choice
json.dump(C, open(os.path.join(out, "stage2_resolved_config.json"), "w"), indent=1)
print("device choice:", {k: v for k, v in dev_choice.items() if k != "pilot"}, flush=True)
subprocess.run([py, "-m", "pvrptw_dopt.cli", "stage2", "--config", os.path.join(out, "stage2_resolved_config.json"), "--out", out],
               check=True, env=env, cwd=os.path.dirname(os.path.abspath(__file__)))
st = json.load(open(os.path.join(out, "stage_status.json")))
print("stage elapsed (incl. pilot): %.1f s; within 4 h: %s" % (time.time() - start, st["within_limit"]))
