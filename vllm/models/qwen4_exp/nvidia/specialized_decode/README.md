# NVIDIA SM90 Qwen4-35B-A3B Persistent Monokernel (`--monokernel`)

A pure CuTe-DSL (`cutlass.cute`, zero `nvcc` required) multi-layer persistent decode, MTP-verify, and **MTP-draft** monokernel for `Qwen4-35B-A3B` on NVIDIA SM90 (Hopper H20 / H100 / H200), supporting **BF16** and **FP8 (per-tensor/expert & block-128×128)** across **single-GPU (`TP=1`)** and **multi-GPU NVLink P2P (`TP=2, 4, 8`)** inside vLLM's FULL CUDA Graph.

## Architecture

- **Target Model (`SM90MonoDecode`)**: Collapses all **30 Gated DeltaNet (GDN) layers**, **40 MoE blocks (256 routed experts top-8 + sigmoid-gated shared expert)**, **81 HyperConnection modules**, all **10 QSA `qkv_proj` (+ fused indexer Q/K) + `o_proj` projections**, and (for `TP > 1`) **all 80/80 cross-GPU AllReduces** into **11 persistent SM90 launches** (`2 CTAs/SM × 512 threads`), leaving only Embedding, PLE, and the 10 QSA indexer + sparse-attention cores (`forward_core_only`) in stock vLLM inside the same FULL CUDA graph:

```
[0,1,2 | QSA3_hc+qkv] -> QSA3_core -> [QSA3_o+P2P+moe | 4,5,6 | QSA7_hc+qkv] -> ... -> [QSA39_o+P2P+moe | final_mix]
```

- **MTP Draft Model (`SM90MonoMTP`)**: Collapses each `Qwen4ExpMultiTokenPredictor` draft step (`attn_hc` unit-combine + `qsa.qkv_proj` → stock `QSA_core` → `qsa.o_proj` + `mlp_hc` + `MoE` + `hyper_connection_mixer`, plus both draft NVLink P2P AllReduces) into **2 persistent SM90 launches per draft step** (fusing **82/82 AllReduces** across target + draft on `TP=2/4/8`).

### Key Innovations
1. **Zero-Reset Monotonic Acquire/Release Grid Barrier (`mono/sync.py`)**:
   - CUDA-graph-safe 64-bit monotonic `atom.add.acq_rel.gpu` barrier (`1.40 µs/barrier` across 156 H20 CTAs) with a hardware `%globaltimer` deadline guard so a kernel bug can never hang a GPU.
2. **In-Kernel SM90 NVLink P2P One-Shot AllReduce Fused into HC (`mono/p2p.py`, `mono/stages/hc.py`)**:
   - Dedicated 524 KB symmetric `cudaMalloc` + CUDA IPC buffers (4-slot ring × 128 KB for up to `MAX_T=16`, race-free without extra release barriers) and system-scope `st.release.sys.global.u64` / `ld.acquire.sys.global.u64` (`4.46 µs/AllReduce` measured across 70 consecutive CUDA-graph AllReduces on 2× H20 NV18).
   - Eliminates **all 80/80 target AllReduces** (30 GDN + 40 MoE + 10 QSA `o_proj`) and **both MTP draft AllReduces** per step by reading peer partial sums directly over NVLink inside `stage_hc_combine_norm`.
3. **In-Register SM90 FP8 W8A16 Dequant (`mono/sync.py`, `mono/stages/{gdn,moe_fp8,qsa_proj}.py`)**:
   - Reads vLLM's FP8 (`float8_e4m3fn`) GDN, QSA (`qkv_proj` + `o_proj`), and MoE weights strictly in-place (zero extra weight copies; ~34 GiB total for 40L Qwen4-35B-A3B, zero-copy view for column-major `[K, N]` per-tensor linears).
   - Supports both **per-tensor/expert FP8** (`--quantization fp8_per_tensor` / serialized `fp8`) and **block-128×128 FP8** (`--quantization fp8_per_block` / serialized block `fp8`) via SM90 hardware `cvt.rn.f16x2.e4m3x2` with 16-FP8/thread 128-bit streaming loads (`thr_per_row <= 32` for MoE FC2 across all `TP=1/2/4/8` → zero SMEM, zero `sync_threads()`).
   - Eliminates stock FP8's dynamic activation-quantization kernel launches and skinny W8A8 overhead, reversing the stock FP8 decode regression on H20.
4. **Fused QSA Projections (`mono/stages/qsa_proj.py`, `qsa.py:forward_core_only`)**:
   - Fuses all 10 QSA `qkv_proj` (+ fused indexer Q/K, `[9856/5248/3200/2176, 2048]` across `TP=1/2/4/8`) into the trailing `attn_hc` launch (`14.6 µs/layer` in FP8 `M=4`), and reuses `stage_gdn_out_proj` (`[2048, 4096/TP]`) for `qsa.o_proj` at the start of the next launch to fuse the final 10/80 NVLink P2P AllReduces.
5. **Hybrid 2-Row/Warp Zero-Sync GEMV + Active-Token-Aware MoE + Permuted-K Tensor Core MMA + Adaptive `MAX_T=16` (`mono/stages/{hc,gdn,moe,moe_fp8,qsa_proj}.py`)**:
   - `M == 1` (`HC` `up_gate_mix`, `MoE FC1` BF16/FP8, `GDN in_proj` BF16/FP8, `QSA qkv_proj` BF16/FP8, BF16 MoE `n_act <= 4`): **2-row/warp (1-warp-per-gate/up-pair) zero-SMEM, zero-`sync_threads()` 512B/warp streaming GEMV** (`ld.global.nc.L1::no_allocate.v4.u32`), doubling memory-level parallelism and halving L1 activation loads (`MoE FC1`: `19.47 -> 8.77 µs` **2.22×**, `GDN in_proj`: `13.98 -> 11.61 µs` **1.20×**, `QSA qkv_proj`: `16.56 -> 8.85 µs` **1.87×**; `-0.577 ms` across 40L, single idle-H20 `M=1` FP8 persistent launch `0.302 -> 0.238 ms` **-21.2%**).
   - FP8 MoE `n_act >= 2` and BF16 MoE `n_act >= 5` (plus `M >= 2` GDN/HC/QSA): 128-bit permuted-K `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (dequantizes FP8 weights once per tile for all active tokens, flat-lining `M=2/4/8` MoE at `~51 µs/layer` vs `104–142 µs` scalar; single `M=4` FP8 launch `0.829 -> 0.300 ms` **2.76×**), with dual-N-tile weight reuse supporting up to `MAX_T = 16` (`c=16` decode / `c=4` MTP3).
   - **Pareto-Optimal Runtime Dispatch**: Automatically dispatches up to `M <= 8` on `TP <= 2` (seamlessly handing off larger batches to stock cuBLAS/W8A8 so `c >= 16` never regresses) and up to `M <= 16` on `TP >= 4` where 80+ fused NVLink P2P AllReduces dominate.
6. **Zero Extra Expert Memory & Fast Startup JIT (`mono/kernel.py`, `mono/runner.py`, `runtime.py`)**:
   - Reads vLLM's FusedMoE `w13_weight` and `w2_weight` strictly in-place (0 GB additional GPU RAM), and fuses FP32 `moe_acc` directly into the next `stage_hc_combine_norm` (deleting 40 `acc_to_bf16` passes + 40 grid barriers).
   - Compile-time `has_gdn: bool` dead-code elimination omits the GDN stage from non-GDN launches (Target Launch 10 & MTP Draft Launches 1/2), and a process-wide `_COMPILE_CACHE` with canonicalized non-GDN `LaunchKey` shares compiled binaries between `SM90MonoDecode` and `SM90MonoMTP` — cutting CUDA Graph capture time by **-53%** in FP8 Decode (`70s -> 33s`, `init engine` `134.3s -> 77.1s` **-43%**) and **-67%** in FP8 + MTP3 (`113s -> 37s`, `init engine` `236.9s -> 89.1s` **-62%**).

## Verification & Benchmarks (NVIDIA H20 SM90, NV18 NVSwitch, 40L Qwen4-35B-A3B)

- **Unit & Parity Tests**: `pytest tests/kernels/test_qwen4_sm90_monokernel.py` — **58/58 passed** (layout, split plan, HC `M=1,4,8,16`, BF16 + FP8 per-tensor + FP8 block-128 MoE `TP=1,2,4,8` `M=1,4,16`, BF16 + FP8 GDN decode + MTP3 `TP=1,2,4,8` up to `4×4=16`, BF16 + FP8 QSA `qkv_proj` `M=1,4,16` `qkv_dim=9856,5248,3200,2176`).
- **2× H20 NV18 P2P AllReduce (70× in CUDA Graph)**: **`4.46 µs/AllReduce`**, `max_err = 1e-6`, `sync_err = 0`.
- **End-to-End 40-Layer Parity** (`load_format="dummy"`, FULL CUDA Graph, `VLLM_GPU_SYNC_CHECK=error` clean): **100% bit-exact 32-token greedy match** vs stock vLLM across:
  - BF16 decode: `TP=1`, `TP=2` (`c=1, 2, 4`)
  - BF16 + MTP3 (`num_speculative_tokens=3`, fused target + fused `SM90MonoMTP` draft): `TP=1`, `TP=2` (`c=1, 2`, 82/82 P2P AllReduces fused)
  - FP8 (`fp8_per_tensor` & `fp8_per_block`, fused QSA proj): `TP=1`, `TP=2`, **`TP=4` (4× H20 NVLink P2P)** (`c=1, 2, 4`)
  - FP8 + MTP3 (fused target + fused `SM90MonoMTP` draft): `TP=1`, `TP=2` (`c=1, 2`, 82/82 P2P AllReduces fused)
  - Long-context (`ctx=2048`) Agent FP8 decode (`c=1, 4, 8, 16`: `928/928` tokens exact) and FP8 + MTP3 (`c=1, 2, 4`: `224/224` tokens exact)

### Roofline Note
Single-GPU BF16 `c=1` reads ~5.54 GB of weights/token and is largely HBM3-bandwidth-bound on H20 (`-2.8%` E2E / `-18.3%` GPU kernel time despite 8× fewer launches). Cross-layer persistent fusion shines brightest in the regimes typical of low-latency Agent serving: **FP8 decode (`-38.8%`)**, **FP8 + MTP3 (`-26.5%`)**, and **multi-GPU TP + MTP3 (`-19.7%` even in BF16 with 82/82 P2P AllReduces fused)**.

| Precision / Mode | Concurrency | Stock Pure Decode TPOT | **SM90 `--monokernel` TPOT** | Delta | Kernels / Step (`c=1`) |
|---|---|---:|---:|---:|---|
| **FP8 (`fp8_per_tensor`) TP=1** | `c=1` | `5.663 ms/tok` (176.6 tok/s) | **`3.464 ms/tok`** (**288.7 tok/s**, best `3.352 ms`) | **-38.8% (1.63×)** (40L mono `2.739 ms`, beats stock BF16!) | `1,480` -> **`199` (7.4× fewer)** |
| **FP8 (`fp8_per_tensor`) TP=1** | `c=2` | `6.542 ms/tok` (305.7 tok/s) | **`4.600 ms/tok`** (**434.7 tok/s**) | **-29.7% (1.42×)** | — |
| **FP8 (`fp8_per_tensor`) TP=1** | `c=4` | `7.843 ms/tok` (510.0 tok/s) | **`5.900 ms/tok`** (**677.9 tok/s**) | **-24.8% (1.33×)** | — |
| **FP8 (`fp8_per_tensor`) + MTP3 TP=1** | `c=1` (`M=4` + 3× draft) | `9.507 ms/step` | **`6.983 ms/step`** | **-26.5% (1.36×)** (target + 3× draft fused!) | `1,640` -> **`303` (5.4× fewer)** |
| **FP8 (`fp8_per_tensor`) + MTP3 TP=1** | `c=2` (`M=8` + 3× draft) | `12.153 ms/step` | **`9.552 ms/step`** | **-21.4% (1.27×)** | — |
| **BF16 + MTP3 TP=2 (2× H20 NV18)** | `c=1` (`M=4` + 3× draft) | `11.815 ms/step` | **`9.487 ms/step`** | **-19.7% (1.25×)** (82/82 AllReduces fused!) | — |
| **BF16 + MTP3 TP=2 (2× H20 NV18)** | `c=2` (`M=8` + 3× draft) | `13.976 ms/step` | **`11.565 ms/step`** | **-17.3% (1.21×)** | — |
| **FP8 (`fp8_per_tensor`) TP=2*** | `c=1` | `7.319 ms/tok` (136.6 tok/s) | **`6.025 ms/tok`** (**166.0 tok/s**) | **-17.7% (1.21×)** (80/80 AllReduces fused) | — |
| **BF16 TP=1 (1× H20)** | `c=1` | `4.097 ms/tok` (244.1 tok/s) | **`3.983 ms/tok`** (**251.1 tok/s**) | **-2.8%** (GPU kernels **-18.3%**) | `1,010` -> **`~125` (8× fewer)** |
| **BF16 TP=2 (2× H20 NV18)** | `c=1` | `3.700 ms/tok` (270.3 tok/s) | **`3.490 ms/tok`** (**286.5 tok/s**) | **-5.7%** (80/80 AllReduces fused) | `~1,090` -> **`~135` (8× fewer)** |

*\*TP=2 FP8 measured back-to-back on shared-tenant H20s (~30% background GPU load); TP=4 FP8 (4× H20 NVLink P2P) also verified 100% bit-exact (`c=1, 2, 4`, `19.129 -> 6.177 ms/tok` under shared-host contention). MTP3 step times use `load_format="dummy"` (1 accepted token/step); in real serving with ~3 accepted tokens/step, `6.983 ms/step` corresponds to ~`2.33 ms/tok` effective TPOT.*

## Usage

```bash
# BF16 TP=2
vllm serve <qwen4-35b-a3b-model> --tensor-parallel-size 2 --monokernel

# FP8 (per-tensor or block-128x128) TP=1/2/4/8 (+ optional MTP3 with fused draft)
vllm serve <qwen4-35b-a3b-model> --quantization fp8_per_tensor --tensor-parallel-size 2 --monokernel
vllm serve <qwen4-35b-a3b-model> --quantization fp8_per_block --tensor-parallel-size 4 --monokernel \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```
