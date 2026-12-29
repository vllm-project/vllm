# NVIDIA SM90 Qwen4-35B-A3B Persistent Monokernel (`--monokernel`)

A pure CuTe-DSL (`cutlass.cute`, zero `nvcc` required) multi-layer persistent decode and MTP-verify monokernel for `Qwen4-35B-A3B` on NVIDIA SM90 (Hopper H20 / H100 / H200), supporting **BF16** and **FP8 (per-tensor/expert & block-128×128)** across **single-GPU (`TP=1`)** and **multi-GPU NVLink P2P (`TP=2, 4, 8`)** inside vLLM's FULL CUDA Graph.

## Architecture

Collapses the **30 Gated DeltaNet (GDN) layers**, **40 MoE blocks (256 routed experts top-8 + sigmoid-gated shared expert)**, **81 HyperConnection modules**, and (for `TP > 1`) **70 cross-GPU AllReduces** into **11 persistent SM90 launches** (`2 CTAs/SM × 512 threads`), keeping Embedding, PLE, and the 10 QSA sparse-attention layers in stock vLLM inside the same FULL CUDA graph:

```
[0,1,2 | QSA3_attn_hc] -> QSA3 -> [QSA3_moe | 4,5,6 | QSA7_attn_hc] -> ... -> [QSA39_moe | final_mix]
```

### Key Innovations
1. **Zero-Reset Monotonic Acquire/Release Grid Barrier (`mono/sync.py`)**:
   - CUDA-graph-safe 64-bit monotonic `atom.add.acq_rel.gpu` barrier (`1.40 µs/barrier` across 156 H20 CTAs) with a hardware `%globaltimer` deadline guard so a kernel bug can never hang a GPU.
2. **In-Kernel SM90 NVLink P2P One-Shot AllReduce Fused into HC (`mono/p2p.py`, `mono/stages/hc.py`)**:
   - Dedicated 256 KB symmetric `cudaMalloc` + CUDA IPC buffers (4-slot ring, race-free without extra release barriers) and system-scope `st.release.sys.global.u64` / `ld.acquire.sys.global.u64` (`4.46 µs/AllReduce` measured across 70 consecutive CUDA-graph AllReduces on 2× H20 NV18).
   - Eliminates 70 external AllReduce kernel launches per token by reading peer partial sums directly over NVLink inside `stage_hc_combine_norm`.
3. **In-Register SM90 FP8 W8A16 Dequant (`mono/sync.py`, `mono/stages/gdn.py`, `mono/stages/moe_fp8.py`)**:
   - Reads vLLM's FP8 (`float8_e4m3fn`) GDN and MoE weights strictly in-place (zero extra weight copies; ~34 GiB total for 40L Qwen4-35B-A3B, zero-copy view for column-major `[K, N]` per-tensor linears).
   - Supports both **per-tensor/expert FP8** (`--quantization fp8_per_tensor` / serialized `fp8`) and **block-128×128 FP8** (`--quantization fp8_per_block` / serialized block `fp8`) via SM90 hardware `cvt.rn.f16x2.e4m3x2` with 16-FP8/thread 128-bit streaming loads (`thr_per_row <= 32` for MoE FC2 across all `TP=1/2/4/8` → zero SMEM, zero `sync_threads()`).
   - Eliminates stock FP8's dynamic activation-quantization kernel launches and skinny W8A8 overhead, reversing the stock FP8 decode regression on H20.
4. **Hybrid Streaming GEMV + Active-Token-Aware MoE + Permuted-K Tensor Core MMA (`mono/stages/{hc,gdn,moe,moe_fp8}.py`)**:
   - `M == 1` and MoE `n_act <= 2`: 512B/warp contiguous-row streaming GEMV (`ld.global.nc.L1::no_allocate.v4.u32`) for peak HBM3 burst efficiency (+23%–27% faster on `M=4/8` sparse routing).
   - `M >= 2` (`n_act >= 3`, GDN/HC): 128-bit permuted-K `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (zero shuffles, zero SMEM transpose).
5. **Zero Extra Expert Memory**:
   - Reads vLLM's FusedMoE `w13_weight` and `w2_weight` strictly in-place (0 GB additional GPU RAM), and fuses FP32 `moe_acc` directly into the next `stage_hc_combine_norm` (deleting 40 `acc_to_bf16` passes + 40 grid barriers).

## Verification & Benchmarks (NVIDIA H20 SM90, NV18 NVSwitch, 40L Qwen4-35B-A3B)

- **Unit & Parity Tests**: `pytest tests/kernels/test_qwen4_sm90_monokernel.py` — **37/37 passed** (layout, split plan, HC `M=1,4,8`, BF16 + FP8 per-tensor + FP8 block-128 MoE `TP=1,2,4,8` `M=1,4`, BF16 + FP8 GDN decode + MTP3 `TP=1,2,4,8`).
- **2× H20 NV18 P2P AllReduce (70× in CUDA Graph)**: **`4.46 µs/AllReduce`**, `max_err = 1e-6`, `sync_err = 0`.
- **End-to-End 40-Layer Parity** (`load_format="dummy"`, FULL CUDA Graph, `VLLM_GPU_SYNC_CHECK=error` clean): **100% bit-exact 32-token greedy match** vs stock vLLM across:
  - BF16 decode: `TP=1`, `TP=2` (`c=1, 2, 4`)
  - BF16 + MTP3 (`num_speculative_tokens=3`): `TP=1`, `TP=2` (`c=1, 2`)
  - FP8 (`fp8_per_tensor` & `fp8_per_block`): `TP=1`, `TP=2`, **`TP=4` (4× H20 NVLink P2P)** (`c=1, 2, 4`)
  - FP8 + MTP3: `TP=1` (`c=1, 2`)

| Precision / Mode | Concurrency | Stock Pure Decode TPOT | **SM90 `--monokernel` TPOT** | Delta | Kernels / Step (`c=1`) |
|---|---|---:|---:|---:|---|
| **FP8 (`fp8_per_tensor`) TP=1** | `c=1` | `5.593 ms/tok` (178.8 tok/s) | **`3.588 ms/tok`** (**278.7 tok/s**) | **-35.8% (1.56×)** (GPU kernels **-39.0%**, beats stock BF16!) | `1,480` -> **`238` (6.2× fewer)** |
| **FP8 (`fp8_per_tensor`) TP=1** | `c=2` | `6.507 ms/tok` (307.3 tok/s) | **`4.505 ms/tok`** (**444.0 tok/s**) | **-30.8% (1.44×)** | — |
| **FP8 (`fp8_per_tensor`) TP=2*** | `c=1` | `7.319 ms/tok` (136.6 tok/s) | **`6.025 ms/tok`** (**166.0 tok/s**) | **-17.7% (1.21×)** (70 AllReduces fused) | — |
| **FP8 (`fp8_per_tensor`) TP=2*** | `c=2` | `9.181 ms/tok` (217.8 tok/s) | **`7.620 ms/tok`** (**262.5 tok/s**) | **-17.0% (1.20×)** | — |
| **BF16 TP=1 (1× H20)** | `c=1` | `4.097 ms/tok` (244.1 tok/s) | **`3.983 ms/tok`** (**251.1 tok/s**) | **-2.8%** (GPU kernels **-18.3%**, `4.75 -> 3.89 ms`) | `1,010` -> **`~125` (8× fewer)** |
| **BF16 TP=1 (1× H20)** | `c=2` | `5.331 ms/tok` (375.2 tok/s) | **`5.088 ms/tok`** (**393.1 tok/s**) | **-4.6%** | — |
| **BF16 TP=2 (2× H20 NV18)** | `c=1` | `3.700 ms/tok` (270.3 tok/s) | **`3.490 ms/tok`** (**286.5 tok/s**) | **-5.7%** (70 AllReduces fused in-kernel) | `~1,090` -> **`~135` (8× fewer)** |
| **BF16 TP=2 (2× H20 NV18)** | `c=2` | `4.206 ms/tok` (475.5 tok/s) | **`4.046 ms/tok`** (**494.3 tok/s**) | **-3.8%** | — |

*\*TP=2 FP8 measured back-to-back on shared-tenant H20s (~30% background GPU load); TP=4 FP8 (4× H20 NVLink P2P) also verified 100% bit-exact (`c=1, 2, 4`, `19.129 -> 6.177 ms/tok` under shared-host contention).*

## Usage

```bash
# BF16 TP=2
vllm serve <qwen4-35b-a3b-model> --tensor-parallel-size 2 --monokernel

# FP8 (per-tensor or block-128x128) TP=1/2/4/8 (+ optional MTP3)
vllm serve <qwen4-35b-a3b-model> --quantization fp8_per_tensor --tensor-parallel-size 2 --monokernel
vllm serve <qwen4-35b-a3b-model> --quantization fp8_per_block --tensor-parallel-size 4 --monokernel \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```
