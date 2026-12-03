#!/usr/bin/env bash
# Prepares the Python environment for Algorithm 2 on the rented GPU machine (Linux). Run by job.sh.
#   bash setup_env.sh REMOTE_DIR PYTHON_VERSION PIP_INDEX_URL TORCH_INDEX_URL USE_NETWORK_TURBO REQUIRE_CUDA
# (use "-" for an empty URL). Creates REMOTE_DIR/env with conda (AutoDL images ship Miniconda in
# /root/miniconda3) -- falling back to conda-forge, then to a venv of a system Python >= 3.10 -- installs
# algo2_difopt/requirements.txt and checks that PyTorch sees the GPU. Every step is logged to stdout.
set -eo pipefail
REMOTE_DIR="$1"; PYVER="$2"; PIP_INDEX="$3"; TORCH_INDEX="$4"; TURBO="$5"; REQUIRE_CUDA="$6"
[ "$PIP_INDEX" = "-" ] && PIP_INDEX=""
[ "$TORCH_INDEX" = "-" ] && TORCH_INDEX=""
ENV="$REMOTE_DIR/env"
REQ="$REMOTE_DIR/pvrptw_research/algo2_difopt/requirements.txt"
echo "== setup start $(date -u +%FT%TZ) on $(hostname)"
nvidia-smi || echo "nvidia-smi not available"
df -h "$REMOTE_DIR" || true
if [ "$TURBO" = "1" ] && [ -f /etc/network_turbo ]; then
  # AutoDL academic acceleration (documented for github / huggingface); only used when enabled in the config
  source /etc/network_turbo
  echo "network_turbo enabled"
fi

if [ ! -x "$ENV/bin/python" ]; then
  CONDA=""
  for c in /root/miniconda3/bin/conda "$(command -v conda || true)"; do
    if [ -n "$c" ] && [ -x "$c" ]; then CONDA="$c"; break; fi
  done
  if [ -n "$CONDA" ]; then
    echo "== conda: $CONDA ($("$CONDA" --version))"
    "$CONDA" create -y -p "$ENV" "python=$PYVER" pip \
      || "$CONDA" create -y -p "$ENV" --override-channels -c conda-forge "python=$PYVER" pip \
      || true
  fi
  if [ ! -x "$ENV/bin/python" ]; then
    for py in "python$PYVER" python3; do
      if command -v "$py" >/dev/null 2>&1 && "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
        echo "== venv from $(command -v "$py")"
        "$py" -m venv "$ENV" && break
      fi
    done
  fi
fi
if [ ! -x "$ENV/bin/python" ]; then
  echo "ERROR: could not create a Python >= 3.10 environment (no working conda, no system Python >= 3.10)"
  exit 2
fi
echo "== python: $("$ENV/bin/python" --version)"

PIP=("$ENV/bin/python" -m pip install --no-input --progress-bar off)
if [ -n "$PIP_INDEX" ]; then PIP+=(--index-url "$PIP_INDEX"); fi
"${PIP[@]}" --upgrade pip
if [ -n "$TORCH_INDEX" ]; then
  "$ENV/bin/python" -m pip install --no-input --progress-bar off --index-url "$TORCH_INDEX" torch
fi
"${PIP[@]}" -r "$REQ"

"$ENV/bin/python" - "$REQUIRE_CUDA" <<'PYEOF'
import json, sys, time
import torch
info = dict(torch=torch.__version__, cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available())
if info["cuda_available"]:
    info.update(device=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                arch_list=torch.cuda.get_arch_list())
    a = torch.randn(2048, 2048, device="cuda")
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(10):
        b = a @ a
    torch.cuda.synchronize()
    info["matmul_ok"] = bool(torch.isfinite(b).all().item())
    info["matmul_10x2048_s"] = round(time.time() - t0, 4)
print("CUDA_CHECK " + json.dumps(info))
if sys.argv[1] == "1" and not (info["cuda_available"] and info.get("matmul_ok")):
    print("ERROR: PyTorch cannot use the GPU (check image / cuda_v_from / torch build for this GPU)")
    sys.exit(3)
PYEOF
echo "== setup done $(date -u +%FT%TZ)"
