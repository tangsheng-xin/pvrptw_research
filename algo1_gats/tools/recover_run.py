#!/usr/bin/env python3
"""Recover what is known about a run from its append-only events.jsonl (e.g. after a crash or SIGKILL).

Tolerates a truncated final line. Prints a JSON recovery record:
  best incumbent cost (+ discovery time), last event time, counts, whether run_end was reached.
Usage: python3 -I recover_run.py RUN_DIR
"""
import json
import os
import sys


def recover(run_dir):
    path = os.path.join(run_dir, "events.jsonl")
    good, bad = [], 0
    if os.path.exists(path):
        with open(path, "rb") as f:
            for raw in f:
                try:
                    good.append(json.loads(raw.decode("utf-8")))
                except Exception:
                    bad += 1
    inc = [e for e in good if e.get("ev") == "incumbent"]
    imp = [e for e in good if e.get("ev") == "improvement"]
    best = min(inc, key=lambda e: e["cost"]) if inc else None
    best_rep = min((e["cost"] for e in imp), default=None)
    return dict(
        schema_version="pvrptw-recovery/1", run_dir=run_dir, events_parsed=len(good), lines_unparseable=bad,
        reached_run_end=any(e.get("ev") == "run_end" for e in good),
        summary_exists=os.path.exists(os.path.join(run_dir, "run_summary.json")),
        best_incumbent_cost=best["cost"] if best else None,
        best_incumbent_discovery_t=best["discovery_t"] if best else None,
        best_reported_cost=best_rep,
        last_event_t=good[-1]["t"] if good else None,
        tasks_dispatched=sum(1 for e in good if e.get("ev") == "task_dispatch"),
        task_results=sum(1 for e in good if e.get("ev") == "task_result"),
    )


if __name__ == "__main__":
    print(json.dumps(recover(sys.argv[1]), indent=1))
