"""Machine / toolchain description recorded with every experiment (ledger) and test report."""
import os
import platform
import subprocess
import sys

from . import paths


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def physical_cores():
    """Number of physical CPU cores (macOS sysctl, Linux fallback via os.cpu_count)."""
    v = _sh(["sysctl", "-n", "hw.physicalcpu"])
    try:
        return int(v)
    except ValueError:
        return os.cpu_count()


def environment():
    return dict(
        platform=platform.platform(), machine=platform.machine(), python=sys.version.split()[0],
        cpu_brand=_sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        physical_cpu=_sh(["sysctl", "-n", "hw.physicalcpu"]), logical_cpu=_sh(["sysctl", "-n", "hw.logicalcpu"]),
        perf_cores=_sh(["sysctl", "-n", "hw.perflevel0.physicalcpu"]), eff_cores=_sh(["sysctl", "-n", "hw.perflevel1.physicalcpu"]),
        memsize_bytes=_sh(["sysctl", "-n", "hw.memsize"]), os_version=_sh(["sw_vers", "-productVersion"]),
        compiler=_sh(["clang++", "--version"]).split("\n")[0],
        solver_env=_sh([paths.SOLVER_BIN, "env"]) if os.path.exists(paths.SOLVER_BIN) else None,
    )


def load_average():
    try:
        return list(os.getloadavg())
    except OSError:
        return None
