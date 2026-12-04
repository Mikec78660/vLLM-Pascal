#!/usr/bin/env bash
#
# build-pascal.sh — build the vLLM-Pascal wheel for the Pascal (sm_60/61) fleet.
#
# Portable: works from any clone of this repo, on any machine that has the two
# external prerequisites (see below). No hardcoded /opt paths.
#
# EXTERNAL PREREQUISITES (not in this repo — see README "Build from a fresh clone"):
#   1. CUDA 12.9 toolkit        -> CUDA_HOME (default /usr/local/cuda)
#   2. Custom torch wheel        -> torch-2.13.0a0+gitcf30153-cp313 (sm_60/61 build)
#      + its nvidia_*_cu12 deps. Kept as a wheel bundle (see README for location).
#      A plain PyPI torch will NOT do: it is not built for sm_60/61.
#
# USAGE:
#   ./build-pascal.sh                          # defaults below
#   VENV=/path/to/venv WHEELS=/path/to/wheels ./build-pascal.sh
#
#   VENV     python venv with uv/pip + the custom torch already installed
#   WHEELS   dir holding the custom torch wheel + nvidia_*_cu12 wheels (for
#            a fresh env: this script installs torch from here)
#   MAX_JOBS default = nproc
#
set -euo pipefail

# --- locate the repo root from this script's own path (no /opt assumptions) ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"
cd "$REPO_ROOT"

# --- configuration (override via environment) ---
VENV="${VENV:-$REPO_ROOT/.venv-pascal}"
WHEELS="${WHEELS:-$REPO_ROOT/wheels}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
MAX_JOBS="${MAX_JOBS:-$(nproc)}"
PY="${VENV}/bin/python"

export CUDA_HOME
export TORCH_CUDA_ARCH_LIST="6.0;6.1"      # Pascal only
export VLLM_SKIP_SM70_BUNDLES=1            # skip SM70-only bundles (FA-V100, flash_qla, tcmalloc)
export VLLM_REQUIRE_RUST_FRONTEND=0
export CMAKE_BUILD_TYPE=Release
export MAX_JOBS
export NVCC_THREADS=1                       # user rule: max parallel jobs, single nvcc thread
export PATH="${VENV}/bin:$PATH"

# torch's C++ libs (libnvshmem_host.so.3, etc.) live under the venv's nvidia/*/lib
# dirs and are NOT on the default loader path. Point the loader at them so the
# torch import + build work without a host-wide ld.so.conf.d entry.
NV_LIBS="$(ls -d "${VENV}"/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':' | sed 's/:$//')"
if [ -n "$NV_LIBS" ]; then export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi

echo "[build] repo      : $REPO_ROOT"
echo "[build] commit    : $(git log --oneline -1 2>/dev/null || echo 'no-git')"
echo "[build] venv      : $VENV"
echo "[build] torch     : $("$PY" -c 'import torch;print(torch.__version__)' 2>/dev/null || echo 'NOT INSTALLED')"
echo "[build] arch      : $TORCH_CUDA_ARCH_LIST  jobs=$MAX_JOBS  cuda=$CUDA_HOME"

# --- sanity: torch must be the custom Pascal build (sm_60/61) ---
if [ ! -x "$PY" ]; then
  echo "[build] ERROR: venv not found at $VENV" >&2
  echo "        Create it and install the custom torch wheel first (see README)." >&2
  exit 1
fi
"$PY" - <<'PYEOF'
import torch
arch = torch.cuda.get_arch_list()
print(f"[build] torch {torch.__version__} arch_list: {arch}")
if not any(a.startswith("sm_6") for a in arch):
    import sys
    print("[build] ERROR: this torch has no sm_60/sm_61 kernels. Use the custom "
          "torch-2.13.0a0+gitcf30153 wheel (see README), not a PyPI torch.", file=sys.stderr)
    raise SystemExit(1)
PYEOF

# --- build the wheel ---
# --- ensure the Python build deps setup.py imports are present in the venv ---
# (a fresh venv from step 2 has only torch + nvidia_*; setup.py also imports
#  packaging, setuptools, setuptools_rust at module load, even with
#  VLLM_REQUIRE_RUST_FRONTEND=0). Install them so the script is self-contained.
"$PY" -m pip install --quiet packaging setuptools setuptools_rust setuptools_scm 2>/dev/null || \
  uv pip install --python "$PY" packaging setuptools setuptools_rust setuptools_scm

mkdir -p dist
echo "[build] start $(date)"
"$PY" setup.py bdist_wheel 2>&1 | tail -30
rc=${PIPESTATUS[0]}
echo "[build] done $(date) exit=$rc"
ls -la dist/*.whl 2>/dev/null || true
exit $rc
