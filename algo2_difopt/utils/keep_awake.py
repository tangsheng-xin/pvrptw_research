"""Utility: keep the local computer awake while it orchestrates a rented GPU (a sleeping laptop cannot download the
results or power the instance off). Windows: SetThreadExecutionState; macOS: caffeinate; elsewhere: no-op."""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys


@contextlib.contextmanager
def keep_awake(log=None):
    log = log or (lambda rec: None)
    proc = None
    if os.name == "nt":
        try:
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            log(dict(keep_awake="windows SetThreadExecutionState"))
        except Exception as e:  # noqa: BLE001
            log(dict(keep_awake="unavailable", error=str(e)))
    elif sys.platform == "darwin":
        try:
            proc = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
            log(dict(keep_awake="caffeinate"))
        except Exception as e:  # noqa: BLE001
            log(dict(keep_awake="unavailable", error=str(e)))
    try:
        yield
    finally:
        if os.name == "nt":
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:  # noqa: BLE001
                pass
        if proc is not None:
            proc.terminate()
