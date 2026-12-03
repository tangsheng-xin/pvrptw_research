"""Machine / software environment and source revision recorded with experiments and test reports
(macOS, Linux and Windows)."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys


def _cmd(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001 - tool missing on this platform
        return None


def cpu_info():
    """CPU name and memory in bytes, best effort per platform (None when unknown)."""
    name, mem = None, None
    if sys.platform == "darwin":
        name, mem = _cmd(["sysctl", "-n", "machdep.cpu.brand_string"]), _cmd(["sysctl", "-n", "hw.memsize"])
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                name = next((ln.split(":", 1)[1].strip() for ln in f if ln.lower().startswith("model name")), None)
            with open("/proc/meminfo", encoding="utf-8", errors="replace") as f:
                kb = next((int(ln.split()[1]) for ln in f if ln.startswith("MemTotal:")), None)
                mem = str(kb * 1024) if kb else None
        except OSError:
            pass
    elif os.name == "nt":
        name = platform.processor() or None
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                mem = str(st.ullTotalPhys)
        except Exception:  # noqa: BLE001
            pass
    return name or platform.processor() or None, mem


def env_info(device_str):
    import numpy as np
    import scipy
    import torch
    info = dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(), torch=torch.__version__,
                numpy=np.__version__, scipy=scipy.__version__, device=device_str,
                mps_available=bool(torch.backends.mps.is_available()), cuda_available=bool(torch.cuda.is_available()),
                mps_fallback_env=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "unset (fallback disabled -> unsupported ops raise)"),
                torch_threads=torch.get_num_threads(), cpu_count=os.cpu_count())
    info["cpu"], info["memsize"] = cpu_info()
    if torch.cuda.is_available():
        try:
            info["cuda_device"] = torch.cuda.get_device_name(0)
            info["cuda_build"] = torch.version.cuda
        except Exception:  # noqa: BLE001
            pass
    return info


def source_revision(*roots):
    """Hash of all .py files below the given roots (algorithm + experiment code). Line endings are normalised to LF
    so that a Windows checkout (CRLF) gives the same revision as macOS/Linux."""
    h = hashlib.sha256()
    for root in roots:
        for dp, dns, fs in os.walk(root):
            dns.sort()
            for f in sorted(fs):
                if f.endswith(".py"):
                    rel = os.path.relpath(os.path.join(dp, f), root).replace(os.sep, "/")
                    with open(os.path.join(dp, f), "rb") as fh:
                        h.update(rel.encode() + b"\0" + fh.read().replace(b"\r\n", b"\n"))
    return "py-src-sha256:" + h.hexdigest()[:16]
