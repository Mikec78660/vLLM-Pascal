# vLLM-Pascal

> **Upstream:** [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM.git) — a vLLM
> engineering fork built for **Tesla V100 / SM70** (TurboMind-derived SM70 kernels,
> V100 FlashAttention path, long-context runtime defaults, AWQ on Volta).
>
> **This fork** — vLLM-Pascal, a sibling of that project — makes the same class of
> models run on **Pascal GPUs (CC 6.x): Tesla P40 (6.1) and P100 (6.0)**. Pascal has
> no tensor cores for FP16/BF16, no FP8, no native INT8 tensor ops, and its Triton
> codegen path rejects `fp8e4nv` outright. Every kernel in this fork's decode path
> was measured on real P40/P100 hardware, and the numbers below are what the
> hardware actually does.

vLLM-Pascal is a branch of the 1Cat-vLLM repo. It adds CC 6.0/6.1 to the build
(`TORCH_CUDA_ARCH_LIST="6.0;6.1"`), skips the SM70-only kernel bundles, and patches
the kernel/config gaps that otherwise make vLLM unusable or ~5× slow on Pascal.
All Qwen3.5/3.8 checkpoints tested here are hybrid GDN linear-attention models
(48 of 64 layers GDN, 16 full attention) — the hardest case for a kernel stack.

## What the fork changes (Pascal-relevant patches, newest first)

| Patch | What it does | Why |
|---|---|---|
| `[PASCAL]` Q8_0 lm_head decode route (`vocab_parallel_embedding.py`, env `VLLM_PASCAL_Q8_LM_HEAD=1` + `VLLM_PASCAL_FP32_LM_HEAD=1`) | Packs the lm_head weight shard to GGUF Q8_0 at first apply (62,080 rows → 337.7 MB/rank at TP4) and routes decode/verify logits through the fork's DP4A kernels: `ggml_mul_mat_vec_a8` at M=1, `ggml_mul_mat_a8` (MMQ) at M>1. Greedy output token-identical to the fp32 path | The 27B vocab (152k, 62k rows/rank at TP4) lm_head is the biggest single decode kernel on Pascal — fp16 cuBLAS re-streams fp16 weights every step. Q8_0 halves the bytes and DP4A sidesteps the missing int8 tensor cores: **35.5 → 25.1 ms/token** (−29%) on 4×P40 |
| `[PASCAL]` FP32 lm_head cast (`vocab_parallel_embedding.py`, env `VLLM_PASCAL_FP32_LM_HEAD=1`) | Casts the lm_head shard to fp32 at load; fp32 `F.linear` at decode, logits cast back to fp16 | Pure cuBLAS kernel-selection win: fp16 `M=1` GEMM picks a bad tile on sm_61, fp32 picks `gemv2T` → **48.4 → 35.5 ms/token** on the Qwen3.8-FP8 checkpoint. Also the prerequisite for the Q8 route above |
| `[PASCAL]` fast CUDA GEMV now fires for symmetric CT int4 (`triton_w4a16.py`): synthesizes the packed constant-zero tensor so the split-K CUDA GEMV runs | Symmetric CT int4 (RedHatAI `*-INT4`) has no zero-point tensor; the GEMV gate required one, so decode fell to the slow Triton tl.dot GEMM. Now `apply_weights` builds the constant-zero tensor (8 packed nibbles = `0x88888888`, uint4b8 bias=8, reinterpreted as signed int32 so `torch.full` doesn't overflow — the kernel reads a signed int and masks `&0xF`, so sign-extension never corrupts the nibble). Identical dequant to the Triton `ZP_BIAS` path, output unchanged, decode ~2x faster | RedHatAI/Qwen3.8-27B-INT4 decode ~3.0 t/s; this is the actual fix (the Exllama-vs-TritonW4A16 kernel-class swap alone changed nothing) || `[PASCAL]` WNA16 int4 kernel priority (CC<70): prefer TritonW4A16 over Exllama by default  | On CUDA Pascal (P100=6.0/P40=6.1) with `--linear-backend auto`, `choose_mp_linear_kernel` reorders `TritonW4A16LinearKernel` ahead of `ExllamaLinearKernel`. No-op on SM70+, on ROCm, or when an explicit `--linear-backend` is set.  | Marlin int4 needs SM70, so on Pascal only Exllama+TritonW4A16 can run, and Exllama is listed first. actorder:static CT checkpoints (e.g. RedHatAI `*INT4`, g128) pass Exllama's `can_implement`, so auto picked Exllama - a GEMV ~2x SLOWER on CC6.x than TritonW4A16 (swap from AWQ-INT4 halved decode). actorder:group (AWQ) already fell through to TritonW4A16 because Exllama rejects g_idx. The reorder makes the fast kernel the default so a model swap can no longer silently regress decode speed. Launch scripts still pass `--linear-backend triton` as belt-and-suspenders. See `references/w4a16-kernel-dispatch-pascal.md`. |
| `kv_cache_dtype fp8 → int8_per_token_head` alias  | On CC < 70, `--kv-cache-dtype fp8` is remapped to `int8_per_token_head` | Triton on SM6.x cannot compile `fp8e4nv`; the int8 per-token-head path uses the same 1 byte/token, has better precision (7-bit mantissa), and is fully supported by the TRITON_ATTN backend. Your harness keeps passing `fp8`; the fork quietly does the right thing. |
| CT W8A8-FP8 load-time dequant fallback  | `compressed-tensors` per-channel FP8 (e.g. RedHatAI `*-FP8-dynamic`) dequants to FP16 at load on CC < 70; decode runs cuBLAS FP16 | Upstream scheme hard-gates `min_capability 89` (cutlass scaled_mm, SM89 kernels). Pascal: materialize weights once, never touch FP8 at runtime. |
| Triton W4A16 prefill block-cliff fix  | M>64 prefill now uses (32,32,32) blocks on SM6.x | Upstream (128,128,32) picks spill registers on Pascal → ~37 GF/s. A 151-token prompt went from **734 ms → 13 ms** (55×). |
| W4A16 split-K CUDA GEMV (`w4a16_gemv.cu`) | Custom decode GEMV: each thread owns 8 output columns, dequants each packed int32 nibble **once**, FMAs into all M≤4 accumulator rows; int4 weights stay resident | Pascal has no tensor cores: the stock Triton path re-dequantizes weight tiles per activation row (~10× wasted ALU). 1.69 → 0.24 ms per GEMM at M=1 (213 GB/s, near P40 GDDR5 roofline). |
| NCCL all_gather via pynccl | Routes TP `all_gather` through `ncclAllGather` (SHM transport on this box) instead of the gloo CPU fallback | The source-built torch has `USE_NCCL=0`; without this, every TP step round-trips GPU→host→gloo→host→GPU. |
| Qwen3.5 MTP support (`qwen3_5_mtp.py` + spec config wiring) | Native MTP head as speculative draft model; `--speculative-config '{"method":"mtp",...}'` | Upstream rewires `qwen3_5` to `qwen3_5_mtp` only in specific paths; this fork wires the named `mtp` method for Pascal. |
| DFlash2-as-V1 bridge  | Checkpoint-format bridge so parallel-draft checkpoints load | The *decoding* (non-causal attention) is hard-blocked on Pascal — FlexAttention path dies on hybrid GDN block sizes. Format-only support. |
| CMake: `CUDA_SUPPORTED_ARCHS "6.0;6.1;..."` (two branches) + `VLLM_SKIP_SM70_BUNDLES=1` | Build for Pascal, don't build SM70-only bundles (FA-V100, flash_qla, tcmalloc) | The upstream V100 branch's bundles are SM70-only and waste the build. |

Also in this fork: FP8 blockwise ([128,128]) dequant fallback, Exllama WNA16
routing for int8 checkpoints, CUDA-graph-safe partial-buffer caching, tool-call
parser `qwen3_xml` for Qwen3.x instruct models.

Provenance note: the same patches also exist on the preserved experimental
v1.3.0-merged line (tag `legacy/a561ea8a1-preconsolidate`); this branch
carries them as hand-tuned files, not that commit history.




## Build from a fresh clone

Everything needed to build is in this repo **except two external prerequisites**,
both of which are documented here so a fresh machine can build without any
"migrated" state:

1. **CUDA 12.9 toolkit** (`nvcc`, at `$CUDA_HOME`, default `/usr/local/cuda`).
2. **The custom PyTorch wheel** `torch-2.13.0a0+gitcf30153` (cp313, built for
   `sm_60/sm_61`). A stock PyPI torch is **not** built for Pascal (no sm_60/61
   kernels) and will not work. This is the one artifact that lives outside the
   repo (it is a binary build of a third-party project, not our source). It is
   attached to the
   [v1.3.1-pascal-cu129 release](https://github.com/Mikec78660/vLLM-Pascal/releases/tag/v1.3.1-pascal-cu129).
   If you build torch yourself instead, it must be compiled with
   `-Dtorch_CUDA_ARCH_LIST=6.0;6.1`. The `nvidia_*_cu12` companion wheels are
   standard NVIDIA releases and install from PyPI.

The wheel is built with `setup.py bdist_wheel` (CMake + nvcc) and the runtime is a
`requirements/runtime_pascal.txt` install. No `/opt` paths, no server-specific
state — the build script derives the repo root from its own location.

### 0. Prerequisites

- Linux x86_64, Python **3.13**, a GPU with Pascal (CC 6.0/6.1) drivers.
- Build toolchain: **CMake**, a **C++ compiler** (g++), **ninja**, and **git**.
  On Debian/Ubuntu:
  ```bash
  sudo apt-get install -y cmake g++ gcc ninja-build git
  ```
- CUDA 12.9 toolkit. On Debian/Ubuntu:
  ```bash
  # add the NVIDIA cuda repo for your distro, then:
  sudo apt-get install -y cuda-toolkit-12-9
  echo /usr/local/cuda/lib64 | sudo tee /etc/ld.so.conf.d/cuda.conf && sudo ldconfig
  nvcc --version   # confirm 12.9
  ```

### 1. Clone

```bash
git clone https://github.com/Mikec78660/vLLM-Pascal.git
cd vLLM-Pascal
```

### 2. Create the venv and install the custom torch wheel

```bash
# install uv (if not present):  pip install uv   (or: curl -LsSf https://astral.sh/uv/install.sh | sh)
uv venv --python 3.13 .venv-pascal

# fetch the custom Pascal torch wheel from the release
REL=https://github.com/Mikec78660/vLLM-Pascal/releases/download/v1.3.1-pascal-cu129
curl -L -o /tmp/torch-pascal.whl \
  "$REL/torch-2.13.0a0%2Bgitcf30153-cp313-cp313-linux_x86_64.whl"

# install it (rename to a valid wheel filename first — uv validates the name)
cp /tmp/torch-pascal.whl /tmp/torch-2.13.0a0+gitcf30153-cp313-cp313-linux_x86_64.whl
uv pip install --python .venv-pascal/bin/python \
    /tmp/torch-2.13.0a0+gitcf30153-cp313-cp313-linux_x86_64.whl

# torch's C++ libs (libnvshmem_host.so.3 etc.) come from these nvidia_*_cu12
# wheels — the torch wheel alone does NOT pull them, and `import torch` fails
# without them. They are standard NVIDIA releases (PyPI).
uv pip install --python .venv-pascal/bin/python \
    nvidia-nvshmem-cu12 nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12 \
    nvidia-curand-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-nccl-cu12 \
    nvidia-nvjitlink-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12 \
    nvidia-cuda-cupti-cu12 nvidia-cufile-cu12

# sanity: torch must import and report sm_60/sm_61
NV_LIBS="$(ls -d .venv-pascal/lib/python3.13/site-packages/nvidia/*/lib | tr '
' ':' | sed 's/:$//')"
LD_LIBRARY_PATH="$NV_LIBS" .venv-pascal/bin/python -c \
    "import torch; print(torch.__version__, torch.cuda.get_arch_list())"
```


### 2b. Fix the CUDA 12.9 / glibc 2.41 header clash (Debian 13 / trixie only)

On glibc 2.41 (Debian 13), `nvcc` 12.9 fails to compile anything that pulls in
`<math.h>`: glibc's `bits/mathcalls.h` declares `cospi`/`sinpi`/`tanpi` with
`noexcept(true)` via `__MATHCALL_VEC`, which clashes with CUDA's own
`crt/math_functions.h` declarations (incompatible exception specifications).
CMake's compiler-id probe dies with:

```
/usr/include/.../bits/mathcalls.h(79): error: exception specification is
incompatible with that of previous function "cospi" ...
```

Neutralize the three glibc redeclarations (CUDA already declares them). One-time,
reversible — a backup is kept:

```bash
H=/usr/include/x86_64-linux-gnu/bits/mathcalls.h
cp -n "$H" "$H.orig-cuda129"
sed -i -E 's|^__MATHCALL_VEC \((cospi|sinpi|tanpi),, \(_Mdouble_ __x\));|/* neutralized: CUDA129-glibc241 clash */|' "$H"
# verify a trivial .cu now compiles:
printf '#include <math.h>\n__global__ void k(){float x=sinf(1.0f);}\n' > /tmp/t.cu
nvcc -arch=sm_61 -c /tmp/t.cu -o /tmp/t.o && echo "header clash fixed"
```

(Older glibc / other distros do not hit this — skip the step if `nvcc` already
compiles a trivial `.cu`.)

### 3. Build the wheel

```bash
./build-pascal.sh                 # uses ./wheels + ./.venv-pascal by default
# or with explicit overrides:
VENV=/abs/path/venv WHEELS=/abs/path/wheels MAX_JOBS=38 ./build-pascal.sh
```

Output: `dist/1cat_vllm-<ver>+cu129-cp313-cp313-linux_x86_64.whl`.

### 4. Install the built wheel + runtime deps (to serve)

```bash
uv pip install --python .venv-pascal/bin/python dist/1cat_vllm-*.whl
uv pip install --python .venv-pascal/bin/python -r requirements/runtime_pascal.txt

# GOTCHA 1 — runtime_pascal.txt pulls a stock PyPI torch (e.g. 2.10.0+cu128)
# which OVERRIDES the custom Pascal torch you installed in step 2, and the
# vLLM C++ extension then fails to import (undefined torch::Library symbol).
# Re-pin the custom torch wheel AFTER the runtime deps:
uv pip install --python .venv-pascal/bin/python --force-reinstall --no-deps \
    /tmp/torch-2.13.0a0+gitcf30153-cp313-cp313-linux_x86_64.whl

# GOTCHA 2 — PyPI torchvision is built against a different torch/CUDA and its
# C++ ops (torchvision::nms) are missing at runtime. Use the cu129 build:
uv pip install --python .venv-pascal/bin/python --no-deps --reinstall \
    --index-url https://download.pytorch.org/whl/cu129 torchvision==0.28.0+cu129
```

Verify the install before serving:

```bash
NV_LIBS="$(ls -d .venv-pascal/lib/python3.13/site-packages/nvidia/*/lib | tr '
' ':' | sed 's/:$//')"
LD_LIBRARY_PATH="$NV_LIBS" .venv-pascal/bin/python -c "import vllm._C; print('vllm._C OK')"
```


### 5. Serve (load a model)

There is no launch script — the engine is started with a single `vllm serve`
command line. Tweak the flags directly (that's the point: no file to edit).

First, two things every Pascal invocation needs:

```bash
# (a) torch's C++ libs (e.g. libnvshmem_host.so.3) live under the venv's
#     nvidia/*/lib dirs and are NOT on the default loader path.
VENV=$PWD/.venv-pascal
export LD_LIBRARY_PATH="$(ls -d $VENV/lib/python*/site-packages/nvidia/*/lib | tr '\n' ':' | sed 's/:$//')$LD_LIBRARY_PATH"

# (b) Pascal fleet env vars (REQUIRED)
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # default runtime order != PCI order on LXC
export NCCL_CUMEM_HOST_ENABLE=0       # required on the P4 fleet
```

**Minimal — single GPU, just load and serve a model:**

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve /path/to/model \
  --max-model-len 4096
```

**Tensor-parallel (2 GPUs), the common Pascal shape:**

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve /path/to/model \
  --tensor-parallel-size 2 \
  --max-model-len 4096 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.88
```

> `--max-model-len` / `--gpu-memory-utilization` / `--max-num-seqs` scale with
> model size and GPU VRAM. The measured per-model KV pools and recommended values
> are in the **Test system** and **Results** sections below. On 8 GB cards keep
> `--max-num-seqs` low (16) — the default 256 OOMs the sampler warmup.

## Test system

### Current primary: `pve-g.lan` → LXC CT 101 `vllm-dev` (all 2026-11 numbers)

| | |
|---|---|
| Host | Proxmox, **AMD EPYC 7352** (24c/48t), 251 GiB RAM |
| Container | LXC CT 101 `vllm-dev`, Debian 13, **32 vCPU / 64 GiB**, 73 GiB root FS |
| GPUs | **2× Tesla P4** (8 GB, CC 6.1, idx 0–1) + **6× Tesla P40** (24 GB GDDR5 ~250 GB/s theoretical / ~196 GB/s effective, CC 6.1, idx 2–7), all passed through |
| PCIe | All links negotiate **Gen1 (2.5 GT/s)**; GPU 41:00.0 at x16, others x8 (downgraded). TP collectives run via NCCL SHM/P2P, so decode stays GPU-bandwidth-bound — a PIX-only group (GPUs 4–7) measured **neutral** vs 2–5 (25.16 vs 25.12 ms/tok) |
| Driver | **580.159.04** — CT userspace MUST match the host kernel module or NVML dies with `Driver/library version mismatch` |
| Runtime | Python 3.13, uv venv `/opt/vllm-build-env` (no pip inside — use `/usr/local/bin/uv pip --python ...`), **torch 2.13.0a0+git cu129 Pascal build** (`sm_60/sm_61`), vLLM 1.3.1.dev0 |
| Deps gotchas | `torchvision==0.28.0+cu129` (cu129 index; torch 2.13 pairs with 0.28); **no torchaudio** (no cu129 build — import check kills boot); conda-forge libstdc++ 15 (`libstdc++.so.6.0.34`) in `/opt/vllm-build-env/lib` + `ld.so.conf.d` entry (system GLIBCXX is too old for the wheels) |
| Models | ZFS volume mounted read-only at `/mnt/AI2` (`pct set 101 -mp1 data:subvol-100-disk-1,mp=/mnt/AI2,ro=1`) |
| Env | `CUDA_DEVICE_ORDER=PCI_BUS_ID` REQUIRED (default order ≠ PCI order on this LXC); `TRITON_CACHE_DIR=/root/.triton-cache` (fresh TP shape = 5–15 min cold JIT, steady-state numbers hold either way) |

Mixed P4/P40 fleet: P4 TP=2 cannot hold 27B-FP8 (14.2 GiB/rank needed, 8 GB card)
— it only runs the 9B int4 (7.8 GiB/rank); P4→P40 in one TP group is net-negative
(slowest card sets the step rate). **P40 groups only: TP=2 idx 2,3 / TP=4 idx 2,3,4,5.**

### Legacy: `llama.lan` (source of the 2026-09 numbers further below)

Debian 13 (trixie) LXC on a Proxmox host:

| | |
|---|---|
| CPU | AMD EPYC 3151 — 4 cores / 8 threads, 1.2–2.7 GHz, 16 MiB L3 |
| Disk | **28 GB root FS** (too small for the 8 GB venv) + **1 TB data disk** at `/mnt/AI` → the runtime lives at **`/mnt/AI/1Cat-vLLM`** (one path, no aliases, no second copies) |
| RAM | 24 GiB (LXC cgroup), + 8 GiB swap; 16 GiB tmpfs `/tmp` for venv/caches |
| GPUs | **5× Tesla P40** (24 GB GDDR5, ~196 GB/s, CC 6.1, idx 0–4) + **2× Tesla P100-PCIE** (16 GB HBM2, ~732 GB/s, CC 6.0, idx 5,6) |
| PCIe | **Gen1 (2.5 GT/s)**. Slots are x16 but negotiate **x1** in this chassis → ~250 MB/s per GPU. Model loads are PCIe-bound (a 13 GB dequantized 9B takes ~52 s); TP collectives run over shared memory (NCCL SHM transport, P2P enabled between the P40s), and decode is GPU-bandwidth-bound, so the x1 link does **not** limit tok/s — only load time. |
| GPU topology | All 7 cards share one PCIe switch (PIX), single NUMA node |
| Driver / runtime | NVIDIA driver 550.x (host passthrough), Python 3.13, uv venv, **Debian `nvidia-cuda-toolkit` 12.4** for the cu12 runtime libs, + **one** `ld.so.conf.d` entry exposing the venv's pip `nvidia_cufile` (torch NEEDs `libcufile.so.0`; the toolkit doesn't ship it). No `/usr/local/cuda`, no `nvcc` — Triton 3.6.0 ships its own `ptxas`; the source-built torch cu124 wheel resolves the **system** cu12 libs via its RUNPATH. |

## Models tested

| Model (checkpoint) | Quant | Size | Notes |
|---|---|---|---|
| `Qwen3.5-9B-FP8-dynamic` | compressed-tensors, per-channel FP8 (e4m3) | 14 GB | RedHatAI. On Pascal → FP16-materialized fallback (26 GB resident). No MTP head in this checkpoint. |
| `Qwen3.5-9B-w4a16` | compressed-tensors WNA16 int4, **symmetric** | 11 GB | RedHatAI. 232 modules stay BF16 (GDN/vision/embeddings); symmetric ⇒ the asymmetric GEMV gate doesn't fire, Exllama kernel serves it. |
| `Qwen3.8-27B-AWQ-INT4` | AWQ int4, asymmetric | 20 GB | The GEMV showcase: near-total quant coverage, int4-resident weights. |
| `Qwen3.8-27B-FP8` | blockwise [128,128] FP8 | 29 GB | On Pascal → FP16-materialized. Has native MTP head. |
| `Qwen3.8-27B-INT8-W8A16-MTP` | compressed-tensors group-128 symmetric int8 | 30 GB | True weight-only W8A16; BF16 kept for vision/lm_head/MTP head. Served by the Exllama WNA16 kernel (no custom kernel needed). |

All launches: `--dtype float16`, CUDA graphs (`--compilation-config
'{"mode":0,"cudagraph_mode":"FULL"}'` — the GDN backend downgrades to
FULL_DECODE_ONLY, i.e. decode is graphed, prefill eager), `--enable-auto-tool-choice
--tool-call-parser qwen3_xml`, `NCCL_P2P_DISABLE=0`. KV cache dtype `fp16` unless
stated. **Never pass `--enforce-eager`** — eager re-dispatches ~128 kernels per
decode token through Python and burns 4 CPU cores; with graphs worker CPU is ~0%.

## Benchmark method

- Canonical client: 250-token generation, temp 0, `ignore_eos`, **1 warmup request
  first** (absorbs first-call Triton JIT + DVFS ramp — P40s idle at P8 state and
  ramp ~1 s after load; un-warmed numbers can read 30% low), token counts from
  `usage.completion_tokens` (MTP streams multiple tokens per SSE chunk — chunk
  counts are wrong).
- Decode t/s per stream = tokens/wall; aggregate = sum over N parallel streams.
- Prefill = time-to-first-token over a 2048-token prompt, t/s = prompt_tokens/TTFT.
- KV pool = the engine's own `GPU KV cache size` log line (trust it; the graph
  memory-profiling accounting shifts effective budget between boots).
- **First pass on a fresh Triton cache is a warm-up, not a measurement.** With a
  cold cache the first requests trigger in-situ kernel JIT (visible as `Triton
  kernel JIT compilation during inference` warnings inside the bench window) and
  the numbers come out 1.5–3× low. All measured numbers below are from warm-cache
  runs; contaminated first-pass values are kept only as a warning, not data.
- **One server at a time.** Two vLLM servers benchmarking concurrently on this box
  interfere through the shared CPU (8 threads) and the shared PCIe/SHM path; all
  tables below are sequential.

## Results

### Qwen3.8-27B-FP8 — current matrix (pve-g CT 101, 2026-11-12, this fork)

Checkpoint `/mnt/AI2/FP8` (`Qwen3_5ForConditionalGeneration`, blockwise FP8,
native MTP head). Server flags: `--dtype float16 --quantization fp8
--max-model-len 16384 --max-num-seqs 4 --gpu-memory-utilization 0.92
--compilation-config '{"mode":0,"cudagraph_mode":"FULL"}'` (GDN downgrades to
FULL_DECODE_ONLY) `--speculative-config '{"method":"mtp",
 num_speculative_tokens":2,"enforce_eager":true,"use_local_argmax_reduction":true}'`
+ `VLLM_PASCAL_FP32_LM_HEAD=1 VLLM_PASCAL_Q8_LM_HEAD=1`. One server at a time,
warm Triton cache, 1 unmeasured warmup request, then N concurrent streams of
250 tokens (temp 0, `ignore_eos`, `enable_thinking:false`), tokens from `usage`.

| TP (P40 idx) | sessions | aggregate t/s | per session | TTFT (s) | KV pool |
|---|---|---|---|---|---|
| **2** (2,3) | 1 | 23.47 | 23.47 | 0.54 | 33,314 tok (2.03× @ 16k) |
| 2 | 2 | 25.16 | 12.58 | 0.5–3.7 | " |
| 2 | 4 | 39.79 | 9.95 | 2.1 | " |
| **4** (2,3,4,5) | 1 | **37.61** | **37.61** | 0.30 | 495,889 tok (30.3× @ 16k) |
| 4 | 2 | 45.79 | 22.89 | 0.3–1.7 | " |
| 4 | 4 | **64.93** | 16.23 | 0.3–1.2 | " |

TP=2 puts 17.77 GiB of FP16-materialized weights on each card — only ~1.6 GiB
survives for KV, hence the 33k-token pool; TP=4 halves per-card weights (8.58
GiB) and the KV pool grows **15×**. TP=4 is the production shape; TP=2 is a
capacity-limited fallback (2 concurrent 16k sessions at best).

**Re-verified on CT 105 (192.168.0.221), 2026-12-04 — TP=2, 2xP40 (idx 2,3),
int8 KV + `--limit-mm-per-prompt`:** single-stream **25.15 t/s**, 4-concurrent
**32.61 t/s aggregate** (KV pool 115,507 tokens at util 0.92). Same config as
the matrix above plus two flags that are now required on this arch:

| flag | why |
|---|---|
| `--limit-mm-per-prompt '{"image":0,"video":0}'` | **Required to start.** Qwen3.8-27B is `Qwen3_5ForConditionalGeneration` (multimodal); without this, engine init **deadlocks** in the vision-encoder profile run ("Encoder cache ... profiled with 1 image items") — workers go idle, then `RuntimeError: cancelled` / "Engine core initialization failed". Both `vllm serve` and offline `LLM()` hang this way. Setting image/video to 0 skips the profile and the server starts cleanly. Text-only serving needs it. |
| `--kv-cache-dtype fp8` | On Pascal the fork aliases `fp8` KV to `int8_per_token_head` (halves KV bytes, grows the pool). Default is fp16 KV; set it explicitly. |

Full launch line (the one that works, 2xP40):
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3 \
VLLM_PASCAL_FP32_LM_HEAD=1 VLLM_PASCAL_Q8_LM_HEAD=1 NCCL_CUMEM_HOST_ENABLE=0 \
vllm serve /path/to/Qwen3.8-27B-FP8 \
  --tensor-parallel-size 2 --dtype float16 --quantization fp8 \
  --kv-cache-dtype fp8 --max-model-len 16384 --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"enforce_eager":true,"use_local_argmax_reduction":true}' \
  --limit-mm-per-prompt '{"image":0,"video":0}'
```
(On a mixed P4/P40 box select the P40s by `memory.total ~ /24576/`, not a
hardcoded index; always `CUDA_DEVICE_ORDER=PCI_BUS_ID`.)

Decode-speed ladder, single stream, 4×P40 (offline engine, 64/256-token steady
state, same engine flags):

| config | ms/token | t/s |
|---|---|---|
| stock (fp16 lm_head, cuBLAS) | 48.4 | 20.7 |
| + `VLLM_PASCAL_FP32_LM_HEAD` | 35.5 | 28.2 |
| + `VLLM_PASCAL_Q8_LM_HEAD` (**this fork**) | **25.07** | **39.9** |

(256-token run reproduces 25.07 exactly — genuine steady state; the server
matrix above reads 37.6 t/s single-stream because of ~0.3 s scheduling + SSE
overhead per request. The older llama.lan 8.70 t/s number was pre-patch on a
Gen1 x1 PCIe box and without the lm_head routes.)

**Prefill throughput, single request** (same servers/flags, 2026-11-12;
`max_tokens=1`, best of 2 after one unmeasured warmup per length, warm Triton
cache; prompt = repeated-sentence block cut to the token count reported by
`usage`. Cross-checked with streamed first-chunk TTFT on a fresh TP4 server —
5728 tok → 43.8 s, identical to wall; the engine's own "Avg prompt throughput"
log over-reports because it credits the whole prompt to the completion window):

| prompt tok | TP=2 TTFT (s) | TP=2 t/s | TP=4 TTFT (s) | TP=4 t/s |
|---|---|---|---|---|
| 875   | 12.05  | 72.6 | 6.10  | 143.5 |
| 1,728 | 24.45  | 70.7 | 12.48 | 138.5 |
| 3,435 | 54.92  | 62.5 | 26.79 | 128.2 |
| 6,848 | 117.63 | 58.2 | 57.54 | 119.0 |

Prefill runs **eager** (GDN downgrades CUDA graphs to decode-only) on the
Triton/FLA chunked-GDN kernel; the drop with length is the full-attention
layers' quadratic term. TP=4 nearly doubles the prefill rate over TP=2 —
allreduce is a small share of compute-bound prefill, unlike decode where it
and weight bandwidth dominate. On Gen1 PCIe links a 4k prompt still costs
~27 s of TTFT, which is the practical argument for the MTP/decode-side focus
of this fork rather than long-prompt serving on Pascal.

Kernel census at 25 ms/tok (node-level nsys, 4 ranks): graphed Q8 FFN ~10.9 +
graph elementwise ~4.1 + graph allreduce ~2.1 + eager MTP draft ~6.6 + GDN
recurrent ~0.8 — GPU ~95% busy; the remaining floor is P40 GDDR5 bandwidth on
the FFN passes, not host or launch overhead.

### Qwen3.8-27B-FP8 (legacy, llama.lan TP=4 P40s 2026-09, +MTP k=2, graphs)

| conc | decode t/s (agg) | per stream |
|---|---|---|
| x1 | 8.70 | 8.70 |
| x2 | 12.51 | 6.3 |
| x4 | 19.04 | 4.8 |

(warm cache; earlier same-flags runs: x1 7.41–7.57, x4 ~16.4–17.6 — the spread
is the MTP acceptance variance between boots, not a config difference)

Aggregate saturates ~16–19 t/s; the 3rd session is near-free, the 4th adds
little; more sessions queue. FP8 on Pascal buys **footprint, not speed**: the
dequant fallback leaves FP16 weights (2 bytes/weight) so the decode ceiling is the
weight-streaming floor (~12 t/s best-case single). KV pool: 336,855 tokens @
util 0.92 (10.3× @ 32k; earlier boots: 290k @ 0.85, 422k @ 0.92). MTP k=2
acceptance ~80% (position 1 ~0.82) — a real but modest win on this checkpoint;
`max_num_scheduled_tokens` auto-sets to 2048.

*(superseded by the pve-g matrix above: the lm_head routes + FULL-graph decode
took single-stream from 8.7 to 37.6 t/s)*

### Qwen3.5-9B-FP8-dynamic (→ FP16 materialized) — the P40 x2 / x4 matrix (legacy llama.lan)

P40s 0,1 (TP=2), ctx 32768, KV fp16, graphs — full sweep, warm cache:

| conc | decode t/s (agg) | per stream |
|---|---|---|
| x1 | 23.35 | 23.35 |
| x2 | 17.65 | 8.8 |
| x4 | 32.38 | 8.1 |
| x8 | 49.14 | 6.1 |
| x16 | **63.34** | 4.0 |

KV pool 651,884 tokens (19.9× @ 32k); prefill 213.7 t/s (2.4k prompt); weights
8.91 GiB/card. Aggregate climbs past x8: at TP=2 per-card weight bytes are half
the single-card case and GDDR5 streaming stays the binding limit until ~x16.
TP=1 (single P40, GPU 4): x1 15.24 / x4 22.98 / x8 43.05, KV pool only 59,578
(1.82× @ 32k) — the dequantized 17.7 GiB leaves little VRAM; fine for a few
sessions, not a production shape. TP=4: x1 28.78 / x4 41.44 / x16 61.9, pool
1,860,825 (56.8× @ 32k) — same ceiling as TP=2 (weight streaming), just more KV.

Context-size effect, P40 pair (TP=2): **decode speed does not depend on ctx size**
(the hybrid GDN state is fixed per sequence; only 16/64 layers scale with tokens).
What ctx size changes is **capacity**: at 262k ctx the fp16-KV pool is
730,333 tokens (2.79× @ 262k) while decode stays 23.37 t/s (x1) / 32.07 (x4) —
identical to the 32k numbers above. ctx costs nothing at decode, everything at
prefill and capacity.

### Qwen3.5-9B on P100s (idx 5,6, TP=2) — P40 vs P100

Same checkpoint, same flags, ctx 32768, KV fp16, graphs, warm cache:

| conc | P40 x2 (0,1) | P100 x2 (5,6) | delta |
|---|---|---|---|
| x1 | 23.35 t/s | 27.88 t/s | +19% |
| x2 | 17.65 t/s | 20.23 t/s | +14% |
| x4 | 32.38 t/s | 36.91 t/s | +14% |

KV pool on the 16 GB P100 pair @ 32k: 141,001 tokens (4.3×) vs 651,884 on the
24 GB P40 pair.

Why the P100's ~3.7× bandwidth advantage only buys 15–22%: at TP=2 every decode
step pays an NCCL allreduce; on the P40s weight streaming dominates so the
collective is a small fraction of step time, on the P100s weights stream so fast
that the fixed per-step sync cost becomes the binding limit (Amdahl on the
collective). KV pool on the 16 GB P100 pair @ 32k: 226,397 tokens (6.9×); @ 8k:
122–197k depending on boot.

### Qwen3.5-9B-w4a16 (TP=2 P40s)

This fork (prod wheel):

| conc | x1 | x2 | x4 | x8 |
|---|---|---|---|---|
| decode t/s (agg) | 11.2 | 13.9 | 18.1 | 19.5 |

Prefill 27.7 t/s (2.4k prompt). KV pool 909,560 (27.8× @ 32k), weights
5.25 GiB/card.

The symmetric checkpoint is **slower than its own FP8→FP16 sibling** (11.2 vs
23.4 at x1): no qzeros ⇒ the custom GEMV's asymmetric gate fails, and 232
BF16-retained modules mean int4 saves less bandwidth than expected while dequant
ALU stays on the batch-1 critical path. INT4 only wins with near-total quant
coverage (see 27B AWQ below).

### Qwen3.8-27B-AWQ-INT4 (TP=2 P40s, +MTP k=2)

| | before GEMV fix | with W4A16 GEMV (this fork) | llama.cpp Q4_0+MTP (same 2 cards) |
|---|---|---|---|
| x1 | 4.08 t/s | **13.2 t/s** | 13.6–13.7 t/s |

The 4.08 was the engine, not the cards: eager dispatch + the stock Triton
dequant-ALU GEMM. With the split-K CUDA GEMV (7× per-GEMM at M=1) and graphs,
vLLM meets llama.cpp on the same hardware. The prefill block-cliff fix
(48322deed) is what makes AWQ *prefill* usable at all (151-tok prompt:
734 ms → 13 ms).

(The experimental v1.3.0-merged wheel routed this checkpoint to
`TritonW4A16LinearKernel` at 11.23 x1; that wheel is not in this branch —
see the dead-ends note below for what that gap actually was.)

### Qwen3.8-27B-INT8-W8A16 (TP=4 P40s, ctx 32768)

| config | x1 | x2 | x4 | x8 |
|---|---|---|---|---|
| eager (no MTP) | 15.28 | 22.95 | 29.21 | 29.27 |
| **graphs (no MTP) — production (this wheel)** | **16.67** | — | **30.94** | 27.51 |
| graphs + MTP k=2 | 7.92 | 9.88 | 9.21 | — |

KV pool 769,683 tokens (23.5× @ 32k), weights 7.49 GiB/card, prefill 11.2 t/s
(2.4k prompt).

- int8 weights = half the bytes of the FP16-materialized FP8 build ⇒ **+24% x1 /
  +11% x8** — exactly the halved-bandwidth prediction. Served by the stock Exllama
  WNA16 kernel (no custom kernel needed).
- MTP is a **loss** on this checkpoint even with graphs: acceptance 63–65% (K=2),
  and the GDN draft loop can't be graphed so decode reverts to eager. K=1 gives
  no meaningful single-stream gain. **Run it with no MTP.**
- KV pool **815,559 tokens (24.9× @ 32k)** — int8 weights leave enormous VRAM for
  KV. x32 aggregate ≈ 29.3 (identical to x8: the server saturates past 4 streams).
- Coherence verified: Asimov's three laws of robotics recited exactly.

### FP8 KV alias on Pascal (this fork's signature feature)

`--kv-cache-dtype fp8` on CC 6.x would normally die in the Triton compiler
(`type fp8e4nv not supported in this architecture`). The fork remaps it to
`int8_per_token_head` at config validation (one log line, no harness changes):

| 9B FP8-dynamic TP=2 P40s, ctx 262144, util 0.95 | KV pool | @ 262k |
|---|---|---|
| `fp16` KV | 730,333 tokens | 2.79× |
| `fp8` (aliased → int8 per-token-head) | **1,425,408 tokens** | **5.44×** |

Decode is identical across both (x1 23.37 vs 23.49, x4 32.07 vs 30.26) — the
alias costs nothing at decode and roughly doubles 262k-session capacity.
Verified identical pool between `--kv-cache-dtype fp8` and
`--kv-cache-dtype int8_per_token_head` (byte-identical config path), and a
41k-token coherence test passed on the aliased server.

## Dead ends (do not retry; full write-ups in the skill)

- **(2026-11, Qwen3.8-FP8 on pve-g CT 101) Drafter CUDA graphs.** `enforce_eager:false`
  for the MTP proposer is a **no-op**: effective mode FULL_DECODE_ONLY has
  `mixed_mode()==NONE`, so the drafter's PIECEWISE keys are never armed. Force-arming
  them (env `VLLM_PASCAL_DRAFT_GRAPH=1`, in-tree) **regresses** 25.1 → 26.2 ms/tok.
  Run the drafter eager.
- **(2026-11) `cudagraph_mode:"FULL_AND_PIECEWISE"`**: 45.3 ms/tok — the GDN
  downgrade path strips the target's FULL decode graphs. Keep `"FULL"`.
- **(2026-11) Q8 vec-kernel routing for small-M verify (`VLLM_PASCAL_Q80_VEC_SMALL_M=1`):**
  48.7 ms/tok — `ggml_mul_mat_vec_a8` re-reads the full weight block per draft vector
  at M=2..4 (M× traffic). MMQ tiled stays for M>1. (M=1 correctly uses the vec kernel.)
- **(2026-11) MTP k=1 / k=3:** 37.0 / 33.5 vs 25.1 ms/tok at k=2. **Prefix caching:**
  no gain (hybrid-GDN 'align' mamba cache re-prefills anyway). **PIX-only GPU group**
  (idx 4–7 vs 2–5): neutral (25.16 vs 25.12) — decode is bandwidth-bound, not
  collective-bound. **Tied-head Q8 for the draft lm_head:** the draft's tied
  `embed_tokens` uses a different quant path; the patched `apply` route never fires.
- `--dtype float32`: OOM at profile on P100s (144 MiB alloc on 15.9 GiB); on P40s
  it boots then dies on first request — `ChunkGatedDeltaRuleFunction does not
  support float32`. **fp16 is the only working dtype on CC 6.x.**
- **The "2.7× Exllama-v2 regression" was a benchmark-harness artifact, not a
  kernel regression.** The experimental v1.3.0-merged wheel (dev388) showed
  27B-INT8 at 6.18 vs 16.67 and 9B-W4A16 at 7.95 vs 11.2 x1. A controlled 2×2
  A/B matrix (prod vs test venv × `language_model_only` on/off, identical
  flags, same GPU pair, warm cache) showed the gap came from the comparison
  runs using different serving configs (`language_model_only=True` +
  `max_num_seqs=4` in prod vs none + `max_num_seqs=8` in the test harness),
  not from kernels — `exllama.py` is **byte-identical** (same sha256) across
  the pre-merge, merged, and prod trees. The merged wheel was therefore not
  kept; this branch *is* the working prod tree. The merged line is preserved
  as tag `legacy/a561ea8a1-preconsolidate` for reference.
- FP8-dynamic and plain-fp16
  checkpoints are unaffected (they don't touch the WNA16 path).
- INT8-direct byte-resident GEMV (`w8a16_gemv_v8`): kernel proven bit-exact
  offline and per-call, but server integration degenerates decode deterministically
  at the first ~2 linears of each step (a second consumer reads the weight bytes).
  Blocked, fully characterized.
- DFlash2 parallel drafting: hard-blocked (non-causal attention only exists in
  FlexAttention, which dies on hybrid GDN block sizes).
- W16A16 split-K GEMV for the FP8 dequant path: unvalidated; FP8 TP=4 stays at the
  cuBLAS-FP16 floor (~12 t/s ceiling single).
- P100 fp8e4nv KV: same Triton rejection as P40 — the alias is the answer for both.

## Clone & build

### Prerequisites (build machine — any 28-core/27 GB x86 box, no GPU needed)

- Ubuntu 24.04 / Debian 13, gcc 12.2+, `apt install cuda-toolkit-12.4` (compiler
  only; `CUDA_HOME=/usr/local/cuda`), uv, git.
- Python 3.13.

### Step 0 — torch from source (one-time; ~1 h on 28 cores)

**If you already have the wheel, skip this step.** The source-built wheel
`torch-2.10.0-cp313-cp313-linux_x86_64.whl` (cu124, archs 6.0;6.1, NCCL
included, built 2026-08-22) lives at
`llama-cpp-dev.lan:/opt/torch-2.10.0-nccl.whl` — just copy it to
`/opt/torch-src/pytorch/dist/` to match the Step 1 layout. Rebuild from
source only if you need a different arch list or NCCL config.

vLLM pins `torch==2.10.0`; the PyPI wheel is cu128 and won't run on our
550-series driver, so we build torch once with cu124 + Pascal archs:

```bash
git clone -b v2.10.0 --depth 1 https://github.com/pytorch/pytorch /opt/torch-src/pytorch
uv venv --python 3.13 /opt/torch-build-env
# the FULL pyproject [build-system] requires list — missing `packaging` is a
# SILENT total killer (gen_torch_version CMake step dies every attempt):
uv pip install --python /opt/torch-build-env/bin/python \
    cmake ninja "packaging>=24.2" "setuptools>=77.0.3,<81.0.0" \
    "setuptools-scm>=8.0" wheel jinja2 requests "typing-extensions>=4.10.0" six
cd /opt/torch-src/pytorch
# build WITH NCCL (the old recipe used USE_NCCL=0 — that is the root of the
# vLLM gloo-fallback CPU burn):
CMAKE_BUILD_PARALLEL_LEVEL=8 NVCC_THREADS=1 \
TORCH_CUDA_ARCH_LIST="6.0;6.1" \
PYTORCH_BUILD_VERSION=2.10.0 \
python setup.py bdist_wheel
# → dist/torch-2.10.0-cp313-*.whl (355 MB). OOM-aware retry: halve
# CMAKE_BUILD_PARALLEL_LEVEL on code=137; the build tree is resumable.
```

### Step 1 — build the vLLM-Pascal wheel

```bash
# ONE canonical runtime path. On llama.lan it MUST be /mnt/AI/1Cat-vLLM:
# the root FS is 28 GB (venv is 8 GB) and /mnt/AI is the 1 TB data disk.
# A fresh LXC with a normal root disk may use /opt/1Cat-vLLM instead.
# Pick ONE and never create a second copy or alias of it.
export RT=/mnt/AI/1Cat-vLLM
git clone -b pascal-dev https://github.com/Mikec78660/vLLM-Pascal $RT
cd $RT   # branch pascal-dev: the working, consolidated code
uv venv --python 3.13 /opt/vllm-build-env
uv pip install --python /opt/vllm-build-env/bin/python \
    cmake ninja "packaging>=24.2" "setuptools>=77.0.3,<81.0.0" \
    "setuptools-scm>=8.0" "setuptools-rust>=1.9.0" wheel jinja2 regex protobuf build
# the custom torch wheel (satisfies the fork's torch==2.10.0 pin) + build-time deps:
uv pip install --python /opt/vllm-build-env/bin/python --no-deps \
    /opt/torch-src/pytorch/dist/torch-2.10.0-cp313-*.whl
uv pip install --python /opt/vllm-build-env/bin/python \
    numpy sympy networkx filelock typing-extensions fsspec

export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST="6.0;6.1"      # P100 + P40 — the whole point
export VLLM_SKIP_SM70_BUNDLES=1            # don't build SM70-only bundles
export VLLM_REQUIRE_RUST_FRONTEND=0
export CMAKE_BUILD_TYPE=Release
# PITFALL (2026-09-01): cmake version. `setup.py` calls cmake via PATH; this box's
# /usr/bin/cmake is 3.25.1 but CMakeLists requires >= 3.26 (bumped in the upstream
# consolidation) -> fails at configure with "CMake 3.26 or higher is required".
# The venv ships 4.4.3 at /opt/vllm-build-env/bin/cmake — prepend the venv bin to
# PATH so the build picks THAT one, or the build dies before compiling a single TU:
export PATH=/opt/vllm-build-env/bin:$PATH
MAX_JOBS=8 NVCC_THREADS=1 \
/opt/vllm-build-env/bin/python setup.py bdist_wheel
# OOM (27 GB box): on code=137 halve MAX_JOBS (floor 2), NVCC_THREADS=1.
# → dist/1cat_vllm-1.3.1.dev0+cu124-cp313-cp313-linux_x86_64.whl
# (the version is pinned to a stable `1.3.1.dev0` in setup.py — every rebuild of
#  this branch yields the SAME wheel name; provenance is the git commit, not
#  the version. Verify it is Pascal-only: cuobjdump the .so, expect sm_60/sm_61
#  only, zero sm_70/sm_52.)
```

Key compile facts: `setup.py` imports torch at module top ⇒ `--no-build-isolation`
(or the venv approach above) is mandatory; `VLLM_SKIP_SM70_BUNDLES=1` wraps the
unconditional SM70 bundle steps; CMake's `CUDA_SUPPORTED_ARCHS` is patched in
**two** if-branches (CUDA-12 path + fallback); the wheel embeds only sm_60/61
(verify: `python -c "import vllm._C"` + `strings vllm/_C.abi3.so | grep -c sm_7` → 0).

### Step 2 — deploy on the GPU host

A fresh LXC needs **two things it won't have by default**: the NVIDIA
**driver** (550.x — free with the GPU passthrough) and the **CUDA 12.4
runtime libs**. The runtime libs are the catch. The source-built torch wheel
bundles **no** nvidia `.so` and its METADATA declares **no** nvidia deps —
`libtorch_cuda.so` has `RUNPATH $ORIGIN:/usr/local/cuda/lib64` plus
`NEEDED libcublas.so.12` / `libcufft.so.11` / `libcurand.so.10` /
`libcusparse.so.12` / `libnvJitLink.so.12`, so it resolves those from the
**system** ld path. On llama.lan that is the Debian `nvidia-cuda-toolkit
12.4` package. Install the matching runtime libs on any fresh LXC (driver
550.x caps at CUDA 12.4, so use the 12.4 series):

    apt-get install -y nvidia-cuda-toolkit   # 12.4: libcublas12 libcublaslt12 \
                                             # libcufft11 libcurand10 \
                                             # libcusparse12 libcusolver11 \
                                             # libnvjitlink12
    # verify torch can resolve them — every line must resolve, none "not found":
    ldd $RT/venv/lib/python3.13/site-packages/torch/lib/libtorch_cuda.so \
      | grep -E 'libcublas.so.12|libcufft.so.11|libcurand.so.10|libcusparse.so.12|libnvJitLink.so.12'

**Lean-LXC note:** the metapackage above pulls 331 packages (~7.9 GB of dev
headers, docs, nsight, gcc plugins). On a single-purpose LXC with a small
root FS that is pure bloat — the individual runtime packages are sufficient.
Full no-bloat recipe (system pip, no venv) in **Step 2b**, verified on
vLLM.lan 2026-09-11.

No `nvcc` / `/usr/local/cuda` is needed at runtime: Triton 3.6.0 ships its
own `ptxas` and the wheel is prebuilt.

Then build the venv. **Everything is `--no-deps`** — a bare install lets the
resolver pull the PyPI cu128 torch build and clobbers the hand-built Pascal
wheel:

    uv venv --python 3.13 $RT/venv
    V=$RT/venv/bin/python
    # 1. the vLLM-Pascal wheel you built in Step 1:
    uv pip install --python $V --no-deps \
        /path/to/1cat_vllm-1.3.1.dev0+cu124-cp313-cp313-linux_x86_64.whl
    # 2. the source-built torch wheel from Step 0:
    uv pip install --python $V --no-deps \
        /path/to/torch-2.10.0-cp313-cp313-linux_x86_64.whl
    # 3. the curated runtime deps — committed in this repo (the exact set the
    #    known-good venv was built from; all py3-none/cp313 wheels, no compile):
    uv pip install --python $V --no-deps -r requirements/runtime_pascal.txt
    # (for a BYTE-IDENTICAL venv: use the exact-version freeze instead —
    #  uv pip install --python $V --no-deps -r requirements/runtime_pascal_freeze.txt
    #  torch + the vLLM wheel come from the local wheels in Step 0/1, not PyPI)
    # 4. torchvision is REQUIRED for the Qwen VL model files: the registry
    #    inspects the arch in a subprocess that imports
    #    image_processing_qwen2_vl -> torchvision.transforms at module import.
    #    Missing it dies at boot ("Error in inspecting model architecture"):
    uv pip install --python $V --no-deps torchvision==0.25.0
    # 5. (optional) NIXL KV-cache-transfer connector — needed only if you run
    #    disaggregated prefill/decode with `--kv-transfer-config` NixlConnector.
    #    Install `nixl` (the connector backend) + the cu12 backend. Do NOT use
    #    the bare `nixl` meta alone: it hard-depends on BOTH nixl-cu12 and
    #    nixl-cu13, dragging a second cu13 torch + the whole cu13 nvidia stack
    #    (~1.5 GB of dead weight on a 550.x-driver / cu12.4 Pascal box). With --no-deps
    #    the resolver is bypassed, so install only the two cu12 pieces. The
    #    backend auto-selects nixl_cu12 (torch 12.4); NIXL bundles its own UCX
    #    (no separate ucx-py needed).
    uv pip install --python $V --no-deps nixl==1.4.0 nixl-cu12==1.4.0

Add **exactly one** `ld.so.conf.d` entry — for cufile, and only cufile.
torch 2.10 also `NEEDED`s `libcufile.so.0` (GPUDirect Storage), which the
Debian CUDA 12.4 toolkit does **not** ship; it comes from the venv's pip
`nvidia_cufile` package. Without this one entry `import torch` fails with
`ImportError: libcufile.so.0: cannot open shared object file`:

    printf '%s/venv/lib/python3.13/site-packages/nvidia/cufile/lib\n' $RT \
        > /etc/ld.so.conf.d/1cat-vllm-cufile.conf
    ldconfig

Do **not** add entries for the venv's other `nvidia/*/lib` dirs. torch uses
the **system** cu12 libs (above), not the cu13 `nvidia-*` pip packages that
the runtime deps pull in transitively (humming-kernels, flashinfer,
quack-kernels, tilelang). Those cu13 packages are present but are not the
active cuBLAS/cuDNN path — confs pointing at them are dead weight. The live
llama.lan runtime has exactly the one cufile conf and nothing else.

    # smoke test (verified against the dev0/dev5 wheels):
    $RT/venv/bin/python -c "
    import torch, vllm
    from vllm.benchmarks.lib.utils import default_vllm_config
    from vllm.platforms import current_platform
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm.v1.attention.backend import AttentionType
    print(vllm.__version__, torch.version.cuda,
          current_platform.get_device_capability())
    with default_vllm_config():
        cfg = AttentionSelectorConfig(head_size=128, dtype=torch.float16,
            kv_cache_dtype='float16', block_size=16, use_mla=False, has_sink=False,
            use_sparse=False, use_mm_prefix=False, use_per_head_quant_scales=False,
            attn_type=AttentionType.DECODER, use_non_causal=False,
            use_batch_invariant=False, use_kv_connector=False)
        print(current_platform.get_attn_backend_cls(None, cfg, num_heads=24))
    "   # expect TRITON_ATTN on Pascal

### Step 2b — deploy on a lean LXC (system pip, no venv, no bloat)

Verified 2026-09-11 on vLLM.lan (Debian 13 LXC, 25 GB root FS, 5x P40 + 2x
P4 passthrough). Use this instead of the venv flow when the target is a
single-purpose LXC: **no virtualenv, system `pip --break-system-packages`,
minimal apt footprint** (~1 GB of runtime libs, not 7.9 GB of dev metapackage).

Prereqs: host GPU passthrough + driver libs in the container (`nvidia-smi`
works), Python 3.13. That's it. No `/usr/local/cuda`, no `nvcc`.

    # 1. the two local wheels from the build machine (Step 0/1), NOT from PyPI:
    scp /opt/1Cat-vLLM/dist/1cat_vllm-1.3.1.dev0+cu124-cp313-cp313-linux_x86_64.whl \
        /opt/torch-2.10.0-nccl.whl  root@<target>:/tmp/
    ssh root@<target> '
      # 2. runtime CUDA 12.4 libs — the individual packages, NOT
      #    nvidia-cuda-toolkit (331 pkgs / 7.9 GB of dev junk).
      #    Same libs the metapackage comment lists, plus libnccl2
      #    (the source torch wheel bundles NO libnccl) and libcudart12:
      apt-get install -y libcublas12 libcublaslt12 libcufft11 libcurand10 \
        libcusparse12 libcusolver11 libcudart12 libcupti12 libnvjitlink12 \
        libnccl2
      # 3. install the vLLM wheel WITH deps (runtime_pascal set from PyPI):
      pip3 install --break-system-packages --no-cache-dir \
        /tmp/1cat_vllm-1.3.1.dev0+cu124-cp313-cp313-linux_x86_64.whl
      # 4. the source torch wheel, --no-deps (a bare install lets the
      #    resolver pull the PyPI cu128 torch build and clobbers the
      #    hand-built Pascal wheel):
      pip3 install --break-system-packages --no-deps --no-cache-dir \
        /tmp/torch-2.10.0-nccl.whl
      # 5. torchvision is REQUIRED (same reason as Step 2, item 4): the
      #    registry inspects the arch in a subprocess that imports
      #    image_processing_qwen2_vl -> torchvision.transforms at module
      #    import. Missing it dies at boot with
      #    "Model architectures [...] failed to be inspected" — a
      #    confusing error; the wheel supports the arch fine.
      #    (With system pip, step 3 already pulls torchvision==0.25.0 as a
      #    dep — it imports fine next to the cu124 torch; do NOT uninstall.)
    '

**PITFALL (the one that fills the disk):** `pip install` of the vLLM wheel
with deps pulls the PyPI `nvidia-*-cu12` packages (cublas, cudnn, cutlass,
cusparselt, nccl, nvshmem, cuda-python, ...) — ~2 GB of libs that are NOT
what torch uses at runtime (the source wheel's RUNPATH resolves the
**system** apt libs). If root space is tight, after the wheel install run
`pip3 uninstall -y --break-system-packages nvidia-cudnn-cu12
nvidia-cudnn-frontend nvidia-cutlass-dsl nvidia-cutlass-dsl-libs-base
nvidia-cusparselt-cu12 nvidia-nvshmem-cu12 nvidia-cublas-cu12
nvidia-cuda-cccl-cu12 nvidia-cuda-cupti-cu12 nvidia-cuda-nvcc-cu12
nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cufft-cu12
nvidia-curand-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12
nvidia-nvjitlink-cu12 nvidia-nvtx-cu12 nvidia-nccl-cu12`
— everything still works on the system apt libs. Keep `nvidia-cufile-cu12`
(needed for the ld.so.conf entry below) and anything else `ldd
.../torch/lib/libtorch_cuda.so | grep "not found"` says is missing (expect
zero).

**PITFALL (dpkg breakage):** if the container was ever given the NVIDIA
`.run` driver installer, `/usr/bin/nvidia-installer` makes the apt
`nvidia-installer-cleanup` postinst fail in noninteractive mode (exit 30),
aborting every subsequent `apt-get install` with "Sub-process
/usr/bin/dpkg returned an error code (1)". Fix: `rm -f
/usr/bin/nvidia-installer /usr/bin/nvidia-uninstall` then
`dpkg --configure -a`. The driver's `libcuda`/`nvidia-smi` are untouched —
they come from the host kernel module + the userland driver package, not
from the installer CLI.

**PITFALL (stale GPU memory after a kill):** see Operational notes — kill
by process group from the **host**; an orphaned `VLLM::EngineCore`
reparents to systemd and keeps holding VRAM with no visible container
process.

Then the same single `ld.so.conf.d` entry as Step 2 (adjust the path for
system site-packages):

    printf '/usr/local/lib/python3.13/dist-packages/nvidia/cufile/lib\n' \
        > /etc/ld.so.conf.d/1cat-vllm-cufile.conf
    ldconfig

Then the same `ldd ... libtorch_cuda.so | grep "not found"` check (expect
zero) and the same smoke test as Step 2 (expect
`TRITON_ATTN` / `TritonAttentionBackend`).

Resulting footprint on a 25 GB root FS: OS ~1 GB, driver userland ~1.5 GB,
apt cu12 runtime libs ~1 GB, torch wheel ~1.2 GB, vLLM wheel + pip deps
~2.5 GB. Total ~8-11 GB. Model weights live on the data disk (`/mnt/AI`),
never on root.


### Step 3 — serve (canonical launch)

```bash
# CUDA_DEVICE_ORDER=PCI_BUS_ID is REQUIRED on this LXC: the default CUDA device
# ordering is NOT PCI-bus order, so without it CUDA_VISIBLE_DEVICES=0,1 selects
# the wrong physical GPUs.
# TRITON_CACHE_DIR pins the JIT cache. It is LOCAL — a fresh LXC starts
# cold (first boot ~5-15 min of Triton JIT + CUDA-graph capture) and is fast
# after that. Pin it to a durable path (not /tmp): /root/.triton-cache. The
# benchmark numbers in this doc are steady-state, so they hold cold or warm.

CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=0,1 \
TRITON_CACHE_DIR=/root/.triton-cache \
$RT/venv/bin/vllm serve /AI/models/Qwen3.8-27B-INT8-W8A16-MTP \
  --served-model-name qwen3.8-27b-int8 \
  --quantization compressed-tensors \
  --tensor-parallel-size 2 \
  --dtype float16 \
  --max-model-len 32768 --max-num-seqs 8 \
  --kv-cache-dtype int8_per_token_head \
  --gpu-memory-utilization 0.92 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL"}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --host 0.0.0.0 --port 8905
# NOTE: Pascal (sm_60/61) has NO FP8, so the KV cache is int8_per_token_head
# (per-token-head scales; ~2x KV pool vs fp16). Fork builds with the fp8 alias (this build)
# also accept `fp8` as an alias for int8_per_token_head, but the older dev2
# build does NOT have that alias — pass int8_per_token_head explicitly so this
# block works on any build of the fork. Do NOT pass --enforce-eager.
```

Canonical launch for **Qwen3.8-27B-FP8 on pve-g CT 101** (measured 37.6 t/s
single-stream, 64.9 t/s @ 4 sessions — 2026-11-12):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=2,3,4,5 \
LD_LIBRARY_PATH=/opt/vllm-build-env/lib \
TRITON_CACHE_DIR=/root/.triton-cache \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
VLLM_PASCAL_FP32_LM_HEAD=1 \
VLLM_PASCAL_Q8_LM_HEAD=1 \
/opt/vllm-build-env/bin/vllm serve /mnt/AI2/FP8 \
  --tensor-parallel-size 4 \
  --dtype float16 --quantization fp8 \
  --max-model-len 16384 --max-num-seqs 4 \
  --gpu-memory-utilization 0.92 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"enforce_eager":true,"use_local_argmax_reduction":true}' \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --reasoning-parser qwen3 \
  --host 0.0.0.0 --port 8000
# The Qwen3.8 chat template INJECTS reasoning instructions when
# `enable_thinking` is undefined -> the switch above is REQUIRED for clean
# non-thinking output on /v1/chat/completions (a client can re-enable it per
# request via chat_template_kwargs). /v1/completions applies no template.
# First request per boot runs ~+1 s while the Q8_0 lm_head packs lazily
# (337 MB/rank); log line: "Pascal Q8 lm_head packed: rows=62080".
```

Launchers for the tested configs live in `benchmarks/pascal/`
(`launch-fp8-mtp.sh`, `launch-awq-mtp.sh`, `launch-awq-mtp-cg.sh`).

## Operational notes (learned the hard way)

- **Cold boot is slow, not broken.** Fresh Triton cache + CUDA-graph capture =
  ~5–15 min on this 8-thread LXC (27B: `init engine ... took 808 s`). During
  that window the EngineCore logs `No available shared memory broadcast block
  found in 60 seconds` every minute and workers sit at 0% GPU — a **normal**
  phase. Do not kill the server for it; the port binds after "startup complete".
- **Kill by process group, never by parent PID.** The `vllm serve` parent and the
  `VLLM::EngineCore`/worker tree are separate; killing only the parent orphans the
  engine (it keeps loading, holds all the VRAM, and its port never comes up).
  **The orphan survives on the HOST**: in an LXC it reparents to the container's
  `systemd` (host PID space), so `ps` inside the container shows nothing while
  `nvidia-smi` still shows the VRAM held by a `[Not Found]` PID. Find it on the
  host (`nvidia-smi --query-compute-apps=pid,process_name --format=csv`, then
  `ps -p <pid> -o comm` on the host) and kill its **process group**:
  `kill -TERM -$(ps -p <pid> -o pgid=)`.
- **Stale `/dev/shm/psm_*`** from killed servers starve the next boot's broadcast
  pool — `rm -f /dev/shm/psm_*` only when the box is otherwise clean.
- **Never benchmark two servers at once** on this box (shared CPU + PCIe/SHM).
- **DVFS:** idle P40s sit at P8 (~1.2 GHz/715 MHz); the first bench after boot can
  read ~12% low. Warmup requests absorb this.
- Tool calls: the fork has **no plain `qwen` parser**; Qwen3.x instruct =
  `--tool-call-parser qwen3_xml` (with `hermes` you get HTTP 200 but the raw
  markup in `content` and empty `tool_calls` — a structurally wrong answer).

## Branches

| branch | state |
|---|---|
| `pascal-dev` | **build/deploy branch** — the consolidated working code (pre-upstream-merge Pascal fork + 12 hand-tuned kernel files + 5 custom GEMV kernels as committed `.so` + vendored `triton_kernels` + fp8→int8 KV alias + the CMake arch-whitelist / W8A8-fallback fixes). Clone **this** to build. This is what runs in prod. |
| `pascal` | **frozen** at f9d2ec4ba — the pre-consolidation prod tree, kept for reference only. Do not build from it. |

The experimental v1.3.0 upstream merge (which added the Exllama-v2 kernel set and
399 SM70 files) is **not** in this branch. Its tip is preserved as tag
`legacy/a561ea8a1-preconsolidate` if you ever want to diff against it.

Upstream: `origin` → 1CatAI/1Cat-vLLM (read-only for us; push 403).
This repo is a fork of it.

## NIXL KV-transfer pair (Qwen3.5-9B-w4a16, 4x P40)

Working 2026-08-31: two NixlConnector engines (`kv_role=kv_both`), each
TP=2 on a P40 pair, 16k context, `int8_per_token_head` 8-bit KV cache.
Launch: `bash scripts/vllm-nixl-launch.sh`.

Three non-obvious requirements (full rationale in the script header):

1. **`VLLM_SSM_CONV_STATE_LAYOUT=DS`** — GDN (Qwen3.5 Mamba-conv) +
   NixlConnector asserts this at worker init; the 3-read conv transfer
   needs dim-first layout. Default `SD` = instant `AssertionError`.
2. **`--compilation-config '{"mode":0,"cudagraph_mode":"FULL"}'`** — no
   Dynamo; torch 2.10 hard-raises on the GDN layernorm Triton launch
   (`_cuda_getCurrentRawStream` returns int) when the default `-O2`
   VLLM_COMPILE mode traces it. GDN auto-downgrades to FULL_DECODE_ONLY.
3. **Distinct `VLLM_NIXL_SIDE_CHANNEL_PORT` per engine** (5600/5601) —
   both engines are `data_parallel_index 0`; the default port collides.

Model is **w4a16** (ExllamaLinearKernel, 5.25 GiB/P40 at TP=2), not
FP8-dynamic (17.73 GiB fp16-materialized) — the latter + 1 GB NIXL buffer
+ KV cache exceeds 24 GB. Observed per-P40 at TP=2: weights 5.25 GiB +
graphs 0.63 GiB + int8 KV 14.2 GiB (1.5M tokens) + NIXL 1 GB ~= 21-22.5 GiB.

