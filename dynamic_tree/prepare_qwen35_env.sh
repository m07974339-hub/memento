#!/usr/bin/env bash
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/colligo/miniconda3/bin/conda}"
ENV_PREFIX="${ENV_PREFIX:-/home/colligo/miniconda3/envs/qwen35-sglang-py310}"
SGLANG_SPEC="${SGLANG_SPEC:-sglang}"
CUDNN_SPEC="${CUDNN_SPEC:-nvidia-cudnn-cu12==9.16.0.29}"

if [[ ! -x "${CONDA_BIN}" ]]; then
  echo "Conda binary not found: ${CONDA_BIN}" >&2
  exit 1
fi

if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
  echo "Creating Conda env at ${ENV_PREFIX}"
  CONDA_NO_PLUGINS=true "${CONDA_BIN}" create --solver=classic -p "${ENV_PREFIX}" python=3.10 pip -y
fi

echo "Installing ${SGLANG_SPEC} into ${ENV_PREFIX}"
"${ENV_PREFIX}/bin/python" -m pip install --upgrade pip
"${ENV_PREFIX}/bin/python" -m pip install "${SGLANG_SPEC}"
"${ENV_PREFIX}/bin/python" -m pip install "${CUDNN_SPEC}"

echo "Verifying sglang import"
"${ENV_PREFIX}/bin/python" - <<'PY'
import sglang

print("sglang", sglang.__version__)
PY
