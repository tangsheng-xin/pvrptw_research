"""Reading / writing of configuration files and experimental results: append-only JSONL event logs, atomic JSON,
JSONL and CSV writers, configuration-comment stripping, checksums."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import threading
import time


def _clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        try:
            return _clean(o.item())
        except Exception:  # noqa: BLE001
            return str(o)
    return o


class Events:
    """Append-only JSONL; t = seconds since stage start (time.monotonic), wall = UNIX time."""

    def __init__(self, path, t0=None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f = open(path, "a", buffering=1, encoding="utf-8", newline="\n")
        self.t0 = t0 if t0 is not None else time.monotonic()
        self.lock = threading.Lock()
        self.closed = False

    def log(self, ev, **kw):
        if self.closed:
            return
        rec = dict(ev=ev, t=time.monotonic() - self.t0, wall=time.time())
        rec.update({k: v for k, v in kw.items() if k not in ("ev", "t", "wall")})  # reserved keys are never overwritten
        with self.lock:
            self.f.write(json.dumps(_clean(rec), separators=(",", ":")) + "\n")

    def close(self):
        if not self.closed:
            self.f.flush()
            os.fsync(self.f.fileno())
            self.f.close()
            self.closed = True


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_clean(obj), f, indent=1)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def write_jsonl(path, records):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(_clean(r), separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def strip_comments(obj):
    """Remove keys starting with '_' (comments) from a configuration object, recursively."""
    if isinstance(obj, dict):
        return {k: strip_comments(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [strip_comments(v) for v in obj]
    return obj


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    os.replace(tmp, path)
