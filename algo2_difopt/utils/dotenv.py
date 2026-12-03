"""Minimal reader for the local secrets file algo2_difopt/.env (stdlib only, works on Windows and POSIX).

Format: one KEY=VALUE per line; blank lines and lines starting with '#' are ignored; an optional 'export ' prefix
and matching single/double quotes around the value are removed. Values already present in the process
environment win over the file (so a token can also be supplied by the shell). The file itself is never printed.

The template algo2_difopt/.env.example is versioned; algo2_difopt/.env is ignored by git (.gitignore).
"""
from __future__ import annotations

import os
import shutil

ALGO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_FILE = os.path.join(ALGO_ROOT, ".env")
ENV_TEMPLATE = os.path.join(ALGO_ROOT, ".env.example")


def parse(text: str) -> dict:
    out = {}
    for raw in text.splitlines():
        line = raw.strip().lstrip("\ufeff")  # tolerate a UTF-8 BOM written by Windows editors
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:  # inline comment after an unquoted value
            val = val.split(" #", 1)[0].rstrip()
        if key:
            out[key] = val
    return out


def ensure_env_file(path: str = ENV_FILE, template: str = ENV_TEMPLATE) -> bool:
    """Create .env from .env.example if it does not exist yet. Returns True if a new file was created."""
    if os.path.exists(path) or not os.path.exists(template):
        return False
    shutil.copyfile(template, path)
    return True


def load(path: str = ENV_FILE, override: bool = False) -> list:
    """Load KEY=VALUE pairs into os.environ. Returns the list of keys that were set (values are never returned)."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        pairs = parse(f.read())
    set_keys = []
    for k, v in pairs.items():
        if override or not os.environ.get(k):
            if v != "":
                os.environ[k] = v
                set_keys.append(k)
    return set_keys


def truthy(value) -> bool:
    return str(value or "").strip().lower() in ("1", "yes", "true", "y", "on")
