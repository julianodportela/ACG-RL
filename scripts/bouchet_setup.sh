#!/bin/bash
# Source from the repository root before a run. Scratch may be purged at any time.
set -euo pipefail
# Inherited notebook/module paths can shadow the managed environment's packages.
unset PYTHONPATH
export ACG_SCRATCH="${ACG_SCRATCH:-/nfs/roberts/scratch/pi_ref4/$USER/acg-rl}"
export UV_PROJECT_ENVIRONMENT="$ACG_SCRATCH/venv"
export UV_CACHE_DIR="$ACG_SCRATCH/cache/uv"
export UV_PYTHON_INSTALL_DIR="$ACG_SCRATCH/python"
export PIP_CACHE_DIR="$ACG_SCRATCH/cache/pip"
export HF_HOME="$ACG_SCRATCH/cache/huggingface"
export TORCH_HOME="$ACG_SCRATCH/cache/torch"
export TRITON_CACHE_DIR="$ACG_SCRATCH/cache/triton"
export CUDA_CACHE_PATH="$ACG_SCRATCH/cache/cuda"
export XDG_CACHE_HOME="$ACG_SCRATCH/cache"
export TMPDIR="$ACG_SCRATCH/tmp"
export UV_CONCURRENT_DOWNLOADS=1
export UV_CONCURRENT_INSTALLS=1
export TOKENIZERS_PARALLELISM=false
export ACG_MODEL_REVISION="${ACG_MODEL_REVISION:-70d244cc86ccca08cf5af4e1e306ecf908b1ad5e}"
mkdir -p "$ACG_SCRATCH" "$TMPDIR" "$CUDA_CACHE_PATH"
if [[ ! -x "$ACG_SCRATCH/bootstrap/bin/uv" ]]; then
    "${ACG_PYTHON:-/usr/bin/python3.11}" -m venv "$ACG_SCRATCH/bootstrap"
    "$ACG_SCRATCH/bootstrap/bin/python" -m pip install uv
fi
if [[ -z "${ACG_PYTHON:-}" ]]; then
    # The cluster's system Python lacks Python.h, which Triton needs even for
    # eager inference. A managed runtime includes matching development headers.
    "$ACG_SCRATCH/bootstrap/bin/uv" python install --no-bin 3.11.11
    ACG_PYTHON="$("$ACG_SCRATCH/bootstrap/bin/uv" python find --managed-python 3.11.11)"
fi
acg_extras=(--extra dev --extra model)
if [[ "${ACG_INSTALL_TRAIN:-0}" == "1" ]]; then
    acg_extras+=(--extra train)
fi
"$ACG_SCRATCH/bootstrap/bin/uv" sync --locked "${acg_extras[@]}" \
    --python "$ACG_PYTHON"
"$UV_PROJECT_ENVIRONMENT/bin/python" - <<'PY'
import sysconfig
from pathlib import Path

headers = Path(sysconfig.get_path("include")) / "Python.h"
if not headers.is_file():
    raise SystemExit(f"Missing Python development headers: {headers}")
PY
# snapshot_download verifies the pinned snapshot and fetches missing files on every
# startup. Merely checking for a directory would miss a partially purged snapshot.
"$UV_PROJECT_ENVIRONMENT/bin/python" - <<'PY'
import os
from huggingface_hub import snapshot_download

print(snapshot_download(
    "Qwen/Qwen3-1.7B",
    revision=os.environ["ACG_MODEL_REVISION"],
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
    max_workers=2,
))
PY
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
