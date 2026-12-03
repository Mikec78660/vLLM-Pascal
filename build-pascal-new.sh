#!/usr/bin/env bash
# Build 1cat-vllm Pascal wheel on vllm-dev.lan (Debian 12, 32c/32GB)
# ABI target: vllm.lan (Debian trixie, CPython 3.13.5, torch 2.10.0+cu124)
set -o pipefail
cd /opt/1Cat-vLLM || exit 1
export PATH=/opt/vllm-build-env/bin:$PATH   # venv cmake (>=3.26) before system 3.25
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST="6.0;6.1"
export VLLM_SKIP_SM70_BUNDLES=1
export VLLM_REQUIRE_RUST_FRONTEND=0
export CMAKE_BUILD_TYPE=Release
export MAX_JOBS=16     # 32 cores / 32GB: 16 + NVCC_THREADS=1
export NVCC_THREADS=1
echo "[build] start $(date) arch=$TORCH_CUDA_ARCH_LIST jobs=$MAX_JOBS commit=$(git log --oneline -1)"
/opt/vllm-build-env/bin/python setup.py bdist_wheel 2>&1
rc=$?
echo "[build] done $(date) exit=$rc"
ls -la dist/ 2>/dev/null
exit $rc
