# NVIDIA SM90 Qwen4-35B-A3B Persistent Monokernel (`--monokernel`)

A pure CuTe-DSL (`cutlass.cute`, zero `nvcc` required) multi-layer persistent decode and MTP-verify monokernel for `Qwen4-35B-A3B` on NVIDIA SM90 (Hopper H20 / H100 / H200), supporting **single-GPU (`TP=1`)** and **multi-GPU NVLink P2P (`TP=2, 4, 8`)** inside vLLM's FULL CUDA Graph.

## Architecture

Collapses the **30 Gated DeltaNet (GDN) layers**, **40 MoE blocks (256 routed experts top-8 + sigmoid-gated shared expert)**, **81 HyperConnection modules**, and (for `TP > 1`) **70 cross-GPU AllReduces** into **11 persistent SM90 launches** (`2 CTAs/SM × 512 threads`), keeping Embedding, PLE, and the 10 QSA sparse-attention layers in stock vLLM inside the same FULL CUDA graph:

```
[0,1,2 | QSA3_attn_hc] -> QSA3 -> [QSA3_moe | 4,5,6 | QSA7_attn_hc] -> ... -> [QSA39_moe | final_mix]
```

### Key Innovations
1. **Zero-Reset Monotonic Acquire/Release Grid Barrier (`mono/sync.py`)**:
   - CUDA-graph-safe 64-bit monotonic `atom.add.acq_rel.gpu` barrier (`1.40 µs/barrier` across 156 H20 CTAs) with a hardware `%globaltimer` deadline guard so a kernel bug can never hang a GPU.
2. **In-Kernel SM90 NVLink P2P One-Shot AllReduce Fused into HC (`mono/p2p.py`, `mono/stages/hc.py`)**:
   - Uses dedicated 256 KB symmetric `cudaMalloc` + CUDA IPC buffers (4-slot ring, mathematically race-free without extra release barriers) and system-scope `st.release.sys.global.u64` / `ld.acquire.sys.global.u64` (`4.46 µs/AllReduce` measured across 70 consecutive CUDA-graph AllReduces on 2× H20 NV18).
   - Eliminates 70 external AllReduce kernel launches per token by reading peer partial sums directly over NVLink inside `stage_hc_combine_norm`.
3. **Hybrid `M == 1` Streaming GEMV + `M >= 2` 128-bit Permuted-K Tensor Core MMA (`mono/stages/{hc,gdn,moe}.py`)**:
   - `M == 1`: 32-thread contiguous-row streaming GEMV (`512B/warp` bursts via `ld.global.nc.L1::no_allocate.v4.u32`) for zero HBM3 row-buffer misses.
   - `M >= 2`: 128-bit coalesced `ld_global_v4_nc` + permuted-K `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (zero shuffles, zero SMEM transpose, constant compute latency across `M = 2..8`, ~2.6 TB/s on H20).
4. **Zero Extra Expert Memory**:
   - Reads vLLM's FusedMoE `w13_weight` and `w2_weight` strictly in-place (0 GB additional GPU RAM), and fuses FP32 `moe_acc` directly into the next `stage_hc_combine_norm` (deleting 40 `acc_to_bf16` passes + 40 grid barriers).

## Verification & Benchmarks (NVIDIA H20 SM90, NV18 NVSwitch, 40L Qwen4-35B-A3B BF16)

- **Unit & Parity Tests**: `pytest tests/kernels/test_qwen4_sm90_monokernel.py` — **19/19 passed** (layout, split plan, HC `M=1,4,8`, MoE `TP=1,2,4,8` `M=1,4`, GDN decode + MTP3 `TP=1,2,4,8`).
- **2× H20 NV18 P2P AllReduce (70× in CUDA Graph)**: **`4.46 µs/AllReduce`**, `max_err = 1e-6`, `sync_err = 0`.
- **End-to-End 40-Layer Parity**: **100% bit-exact 32-token greedy match** vs stock vLLM across `c = 1, 2, 4` for both `TP=1` and `TP=2`, with `VLLM_GPU_SYNC_CHECK=error` clean.

| Mode | Concurrency | Stock Pure Decode TPOT | **SM90 `--monokernel` TPOT** | Delta | Kernels / Step (`c=1`) |
|---|---|---:|---:|---:|---|
| **TP=1 (1× H20)** | `c=1` | `4.097 ms/tok` (244.1 tok/s) | **`3.983 ms/tok`** (**251.1 tok/s**) | **-2.8%** (GPU kernels **-18.3%**, `4.75 -> 3.89 ms`) | `1,010` -> **`~125` (8× fewer)** |
| **TP=1 (1× H20)** | `c=2` | `5.331 ms/tok` (375.2 tok/s) | **`5.088 ms/tok`** (**393.1 tok/s**) | **-4.6%** | — |
| **TP=2 (2× H20 NV18)** | `c=1` | `3.700 ms/tok` (270.3 tok/s) | **`3.490 ms/tok`** (**286.5 tok/s**) | **-5.7%** (70 AllReduces fused in-kernel) | `~1,090` -> **`~135` (8× fewer)** |
| **TP=2 (2× H20 NV18)** | `c=2` | `4.206 ms/tok` (475.5 tok/s) | **`4.046 ms/tok`** (**494.3 tok/s**) | **-3.8%** | — |

## Usage

```bash
vllm serve <qwen4-35b-a3b-model> --tensor-parallel-size 2 --monokernel
```
