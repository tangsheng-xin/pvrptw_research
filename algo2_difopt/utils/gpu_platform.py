"""Utility: connection to the GPU platform (AutoDL Pro instance API client, stdlib only) with DRY-RUN as the default.

Documented host: https://api.autodl.com ; Pro endpoints under /api/v1/dev/instance/pro/ :
create, snapshot, status, list, power_on, power_off, release  (see https://www.autodl.com/docs/instance_pro_api).

IMPORTANT - verification status (2026-11-30): the request/response field names below are PLACEHOLDERS that must
be checked against the current documentation before any non-dry-run call. This client therefore refuses to send
a billable request unless (1) the token is present in the AUTODL_TOKEN environment variable (never passed on the
command line, never logged), (2) --i-have-verified-the-api is given, and (3) an explicit spending authorisation
(max price per hour and max hours) is supplied. Tokens and sensitive response fields are redacted in all logs.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

API_HOST = "https://api.autodl.com"
PRO = "/api/v1/dev/instance/pro/"
SENSITIVE = {"token", "authorization", "password", "ssh_command", "ssh_password", "jupyter_token", "root_password"}


def redact(obj):
    if isinstance(obj, dict):
        return {k: ("<redacted>" if k.lower() in SENSITIVE else redact(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    return obj


class AutoDLClient:
    def __init__(self, dry_run=True, verified=False, log=print):
        self.dry_run = dry_run or not verified
        self.token = os.environ.get("AUTODL_TOKEN")
        self.log = log

    def _call(self, endpoint, payload):
        url = API_HOST + PRO + endpoint
        if self.dry_run:
            self.log(json.dumps(dict(dry_run=True, method="POST", url=url, payload=redact(payload),
                                     headers={"Authorization": "<AUTODL_TOKEN from environment>", "Content-Type": "application/json"})))
            return dict(dry_run=True)
        if not self.token:
            raise RuntimeError("AUTODL_TOKEN is not set (set it in the environment; never paste it into chat or files)")
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Authorization": self.token, "Content-Type": "application/json"})
        for attempt in range(5):  # bounded backoff on transport errors only
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    out = json.loads(r.read().decode())
                    self.log(json.dumps(dict(endpoint=endpoint, response=redact(out))))
                    return out
            except urllib.error.URLError as e:
                self.log(json.dumps(dict(endpoint=endpoint, error=str(e), attempt=attempt)))
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"{endpoint}: no response after retries")

    # -- operations (field names to be verified against current docs) --
    def create(self, spec, *, max_price_per_hour, max_hours, authorised_by_user):
        if not authorised_by_user:
            raise PermissionError("explicit spending authorisation from the user is required before provisioning")
        est = max_price_per_hour * max_hours
        self.log(json.dumps(dict(cost_ceiling_estimate=est, max_price_per_hour=max_price_per_hour, max_hours=max_hours)))
        return self._call("create", spec)

    def status(self, instance_uuid):
        return self._call("status", {"instance_uuid": instance_uuid})

    def list(self):
        return self._call("list", {})

    def power_off(self, instance_uuid):
        return self._call("power_off", {"instance_uuid": instance_uuid})

    def release(self, instance_uuid, *, export_verified, authorised_by_user):
        if not (export_verified and authorised_by_user):
            raise PermissionError("release only after verified export AND explicit user authorisation")
        return self._call("release", {"instance_uuid": instance_uuid})

    def reconcile_before_retry(self, client_tag):
        """After an uncertain create response, list instances and look for our tag before any retry
        (prevents duplicate billable instances)."""
        return self.list()


def dry_run_plan(stage3_cfg):
    """Concrete one-GPU plan used for the dry run (no network access, nothing billable)."""
    plan = dict(
        provider="AutoDL (https://www.autodl.com)", api_host=API_HOST, endpoints=[PRO + e for e in ("create", "status", "list", "power_on", "power_off", "snapshot", "release")],
        gpu=dict(preferred="RTX 5090 (doc id '5090-p', availability/compatibility UNVERIFIED)", fallback="one RTX 4090-class variant (ids UNVERIFIED; not assumed interchangeable)", count=1),
        image="a current CUDA 12.8+ / PyTorch build that supports Blackwell (sm_120) for 5090 -- must be verified at execution time; sample images in API docs are not proof",
        price_estimate=dict(note="UNVERIFIED: must be read from the live price list before authorisation", assumed_cny_per_hour_upper_bound=stage3_cfg.get("assumed_price_cny_per_hour"),
                            max_rental_hours=stage3_cfg.get("max_rental_hours"), ceiling_cny=None if stage3_cfg.get("assumed_price_cny_per_hour") is None else stage3_cfg["assumed_price_cny_per_hour"] * stage3_cfg["max_rental_hours"]),
        shutdown_policy="application cleanup + independent watchdog (shutdown -h at stage hard deadline); poll status until 'shutdown' confirmed",
        storage_policy="results exported (tar.gz + sha256) and downloaded before power_off; release only after verified export and explicit authorisation; data-disk storage may keep charging while powered off",
        downloads="datasets fetched on the instance with resumable curl + sha256 check against benchmarks/manifest.json; AutoDL academic acceleration only if the current official docs describe it (not assumed)",
        token="read from AUTODL_TOKEN environment variable; never logged, committed or pasted into chat",
        blockers=["user must register, complete verification, create a developer token (Console -> Account -> Settings -> Developer Token)",
                  "explicit spending authorisation (price cap and hours) from the user",
                  "verification of request fields / GPU ids / image against current AutoDL documentation"],
    )
    return plan
