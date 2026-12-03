"""Reading / writing of configuration files and experimental results (JSON, JSONL, CSV), all writes atomic."""
import csv
import hashlib
import json
import math
import os


def _clean(o):
    """JSON-safe copy: non-finite floats -> null."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, obj, indent=1):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_clean(obj), f, indent=indent)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_jsonl(path, records):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(_clean(r), separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def read_jsonl(path, tolerate_truncation=True):
    out = []
    with open(path, "rb") as f:
        for raw in f:
            try:
                out.append(json.loads(raw.decode("utf-8")))
            except Exception:  # noqa: BLE001
                if not tolerate_truncation:
                    raise
    return out


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if not math.isfinite(v) else repr(v)
    return v


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in fields})
    os.replace(tmp, path)


def read_csv(path, numeric=True):
    """Rows as dicts; with numeric=True, values that parse as numbers become float/int and '' becomes None."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not numeric:
        return rows
    for r in rows:
        for k, v in r.items():
            r[k] = parse_scalar(v)
    return rows


def parse_scalar(v):
    if v is None or v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        x = int(v)
        return x
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def strip_comments(obj):
    """Remove keys starting with '_' (comments) from a configuration object, recursively."""
    if isinstance(obj, dict):
        return {k: strip_comments(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [strip_comments(v) for v in obj]
    return obj


def flatten(obj, prefix=""):
    """{'ts': {'task_iters': 1}} -> {'ts.task_iters': 1} (the solver's key convention)."""
    out = {}
    for k, v in obj.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def solver_value(v):
    """Value as passed to the solver with --set key=value (lists -> comma separated, bools -> true/false)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return ",".join(solver_value(x) for x in v)
    if v is None:
        return "nan"
    return f"{v}"
