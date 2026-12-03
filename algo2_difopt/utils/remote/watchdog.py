"""Spending watchdog that runs ON the rented GPU machine (stdlib only, Python >= 3.6).

If the local computer that orchestrates Stage 3 dies (crash, sleep, lost network), nobody would power the instance
off. This watchdog sleeps until the rental cap (max_rental_hours after creation) and then calls the AutoDL
power_off API for its own instance. It stops silently when the disarm file appears (written by the local
workflow before it powers the instance off itself). It needs the developer token, which the workflow uploads to a
file readable only by root; the workflow deletes that file before power off. The token is never printed.

    python3 watchdog.py WATCHDOG_JSON
WATCHDOG_JSON: {"api_host", "instance_uuid", "seconds", "token_file", "disarm_file"}
"""
import json
import os
import sys
import time
import urllib.request


def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + msg, flush=True)


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        cfg = json.load(f)
    deadline = time.time() + float(cfg["seconds"])
    poll = float(cfg.get("poll_s", 30.0))
    log("armed: power_off in %.0f s unless disarmed" % float(cfg["seconds"]))
    while time.time() < deadline:
        if os.path.exists(cfg["disarm_file"]):
            log("disarmed by the local workflow")
            return 0
        if not os.path.exists(cfg["token_file"]):
            log("token file removed by the local workflow: exiting")
            return 0
        time.sleep(min(poll, max(1.0, deadline - time.time())))
    if os.path.exists(cfg["disarm_file"]):
        log("disarmed by the local workflow")
        return 0
    with open(cfg["token_file"], encoding="utf-8") as f:
        token = f.read().strip()
    body = json.dumps({"instance_uuid": cfg["instance_uuid"]}).encode("utf-8")
    url = cfg["api_host"].rstrip("/") + "/api/v1/dev/instance/pro/power_off"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, data=body, method="POST",
                                         headers={"Authorization": token, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read().decode("utf-8") or "{}")
            log("rental cap reached: power_off requested, code=%r msg=%r" % (out.get("code"), out.get("msg")))
            return 0
        except Exception as e:  # noqa: BLE001
            log("power_off attempt %d failed: %s" % (attempt + 1, type(e).__name__))
            time.sleep(10 * (attempt + 1))
    return 1


if __name__ == "__main__":
    sys.exit(main())
