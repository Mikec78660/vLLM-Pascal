#!/usr/bin/env bash
# Build 1cat-vllm Pascal wheel on llm-dev.lan (pve-g CT 104, Debian 13, 38c/88GB)
# ABI target: Pascal fleet (py3.13, torch 2.13.0a0+gitcf30153 custom sm_60/61)
set -o pipefail
cd /opt/1Cat-vLLM || exit 1
export PATH=/opt/vllm-build-env/bin:$PATH   # venv tools before system
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST="6.0;6.1"
export VLLM_SKIP_SM70_BUNDLES=1
export VLLM_REQUIRE_RUST_FRONTEND=0
export CMAKE_BUILD_TYPE=Release
export MAX_JOBS=38     # 38 cores / 88GB: max threads, NVCC_THREADS=1 (user rule)
export NVCC_THREADS=1
mkdir -p /opt/tmp /opt/wheels-out
echo "[build] start $(date) arch=$TORCH_CUDA_ARCH_LIST jobs=$MAX_JOBS commit=$(git log --oneline -1)"
/opt/vllm-build-env/bin/python setup.py bdist_wheel 2>&1
rc=$?
echo "[build] done $(date) exit=$rc"
ls -la dist/ 2>/dev/null
exit $rc
