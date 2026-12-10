"""Stage-3 planning (rented GPU, AutoDL): DRY RUN only. Writes the concrete plan and the API calls that WOULD be
sent (tokens redacted, nothing billable, no network access) to data/<id>/<id>__plan.json and
<id>__dry_run_calls.jsonl. Executing Stage 3 needs the user's AutoDL account, token and spending authorisation.
"""
import json

from utils import io, paths
from utils.gpu_platform import AutoDLClient, dry_run_plan


def run(cfg, fresh=False):
    exp = cfg["experiment_id"]
    plan = dry_run_plan(cfg)
    plan["config"] = {k: v for k, v in cfg.items() if not k.startswith("_")}
    io.atomic_json(paths.data_file(exp, "plan", "json"), plan)
    calls = []
    c = AutoDLClient(dry_run=True, log=lambda s: calls.append(json.loads(s)))
    c.list()
    try:
        c.create(dict(gpu_spec_uuid="<VERIFY: e.g. 5090-p>", image_uuid="<VERIFY current CUDA/PyTorch image>", cuda_v_from=128,
                      gpu_num=1, instance_name="pvrptw-stage3"), max_price_per_hour=cfg.get("assumed_price_cny_per_hour") or 0,
                 max_hours=cfg["max_rental_hours"], authorised_by_user=False)
    except PermissionError as e:
        calls.append(dict(refused=str(e)))
    io.write_jsonl(paths.data_file(exp, "dry_run_calls", "jsonl"), calls)
    print(json.dumps(plan, indent=1))
    return plan
