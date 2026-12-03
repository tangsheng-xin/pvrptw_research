"""Machine / software environment and source revision recorded with experiments and test reports."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys


def env_info(device_str):
    import numpy as np
    import scipy
    import torch
    info = dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(), torch=torch.__version__,
                numpy=np.__version__, scipy=scipy.__version__, device=device_str,
                mps_available=bool(torch.backends.mps.is_available()), cuda_available=bool(torch.cuda.is_available()),
                mps_fallback_env=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "unset (fallback disabled -> unsupported ops raise)"),
                torch_threads=torch.get_num_threads())
    try:
        info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        info["memsize"] = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return info


def source_revision(*roots):
    """Hash of all .py files below the given roots (algorithm + experiment code)."""
    h = hashlib.sha256()
    for root in roots:
        for dp, _, fs in sorted(os.walk(root)):
            for f in sorted(fs):
                if f.endswith(".py"):
                    with open(os.path.join(dp, f), "rb") as fh:
                        h.update(fh.read())
    return "py-src-sha256:" + h.hexdigest()[:16]
