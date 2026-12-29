# NVIDIA SM90 Qwen4-35B-A3B Persistent Monokernel (`--monokernel`)

A pure CuTe-DSL (`cutlass.cute`, zero `nvcc` required) multi-layer persistent decode, MTP-verify, and **MTP-draft** monokernel for `Qwen4-35B-A3B` on NVIDIA SM90 (Hopper H20 / H100 / H200), supporting **BF16** and **FP8 (per-tensor/expert & block-128×128)** across **single-GPU (`TP=1`)** and **multi-GPU NVLink P2P (`TP=2, 4, 8`)** inside vLLM's FULL CUDA Graph.

## Architecture

- **Target Model (`SM90MonoDecode`)**: Collapses all **30 Gated DeltaNet (GDN) layers**, **40 MoE blocks (256 routed experts top-8 + sigmoid-gated shared expert)**, **81 HyperConnection modules**, all **10 QSA `qkv_proj` (+ fused indexer Q/K) + `o_proj` projections**, **fused `Final HC Combine + Final GemmaRMSNorm + Final HC Mix + LM Head` (`M == 1`, `3.72–3.75 TB/s` across `TP=1/2/4/8`, BF16 & FP8)**, and (for `TP > 1`) **all 80/80 cross-GPU AllReduces** into **11 persistent SM90 launches** (`2 CTAs/SM × 512 threads`), leaving only Embedding, PLE, and the 10 QSA indexer + sparse-attention cores (`forward_core_only`) in stock vLLM inside the same FULL CUDA graph:

```
[0,1,2 | QSA3_hc+qkv] -> QSA3_core -> [QSA3_o+P2P+moe | 4,5,6 | QSA7_hc+qkv] -> ... -> [QSA39_o+P2P+moe | final_hc+norm+mix+lm_head]
```

- **MTP Draft Model (`SM90MonoMTP`)**: Collapses each `Qwen4ExpMultiTokenPredictor` draft step (`fused_pre_fc_norms_split` + `fc_embedding`/`fc_hidden` + NVLink P2P AllGather + `attn_hc` unit-combine + `qsa.qkv_proj` → stock `QSA_core` → `qsa.o_proj` + `mlp_hc` + `MoE` + `final_hc+norm+mix+lm_head` + optional **in-kernel Local/NVLink-P2P Argmax**, plus both draft NVLink P2P AllReduces) into **2 persistent SM90 launches per draft step** (eliminating standalone `pre_fc_norms`, `fc_embedding`/`fc_hidden` FP8 GEMM/quant, draft `LM Head`, `greedy_argmax` Triton kernels, and **all** NCCL collectives during autoregressive MTP draft steps on `TP=2/4/8`).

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
5. **Fused Tail LM Head + MTP Pre-FC + In-Kernel Local/P2P Argmax (`mono/stages/{lm_head,mtp_pre}.py`, `mtp.py:get_top_tokens`)**:
   - **Fused Target & Draft LM Head (`M == 1`)**: Fuses `Final HC Combine + Final GemmaRMSNorm + Final HC Mix + LM Head` (`256-thr/row`, `16-row/CTA`, `3.72–3.75 TB/s` matching/beating cuBLAS across `TP=1/2/4/8`, BF16 & FP8) into Target Launch 10 (bypassing `index_select`) and MTP Launch 2.
   - **Fused MTP Pre-FC Prelude (`M = 1..16`)**: Fuses `fused_pre_fc_norms_split + fc_embedding + fc_hidden` (BF16 & FP8 per-tensor/block-128, zero-sync 2-row/warp GEMV at `M=1` and Tensor Core MMA at `M>=2`, plus NVLink P2P AllGather of both column-parallel shards on `TP=2/4/8`) directly into MTP Launch 1.
   - **In-Kernel LM Head + Local/NVLink-P2P Argmax (`Qwen4ExpMTP.get_top_tokens`)**: When `use_local_argmax_reduction=True`, computes block-local + grid-level argmax in registers without writing 496 KB logits, then exchanges only 8 bytes `(max_val, global_idx)` per rank over NVLink P2P on `TP=2/4/8` (single shared `.o` binary across all TP ranks via packed `vocab_meta`), cutting `FP8 + MTP3` `c=1` GPU kernel count down to **`278` kernels/step** (**82.7%** of GPU time inside `qwen4_sm90_mono_kernel`).
6. **Hybrid 2-Row/Warp Zero-Sync GEMV + Active-Token-Aware Dequant-Once MoE + Permuted-K Tensor Core MMA + Adaptive `MAX_T=16` (`mono/stages/{hc,gdn,moe,moe_fp8,qsa_proj}.py`)**:
   - `M == 1` (`HC` 4-stream prefetched `up_gate_mix`, `GDN in_proj` & `out_proj` / `QSA o_proj` across all `TP=1/2/4/8`, `QSA qkv_proj`, `MoE FC1` & `FC2`, plus zero-sync `M=1` parallel warp `TopK`): **1–2 row/warp zero-SMEM, zero-`sync_threads()` 512B/warp streaming GEMVs** (`ld.global.nc.L1::no_allocate.v4.u32`), doubling memory-level parallelism and halving L1 activation loads (`MoE FC1`: `19.47 -> 8.77 µs` **2.22×**, `GDN in_proj`: `13.98 -> 11.61 µs` **1.20×**, `QSA qkv_proj`: `16.56 -> 8.85 µs` **1.87×**; `-0.577 ms` across 40L, single idle-H20 `M=1` FP8 persistent launch `0.302 -> 0.238 ms` **-21.2%**).
   - `M >= 2` (`n_act <= 4` in both FP8 and BF16 MoE FC1/FC2 — covering **>85–94% of routed experts** and the shared expert at `M=2/4`): **1-warp-per-row zero-SMEM, zero-`sync_threads()` 512B/warp dequant-once GEMV** (converts E4M3FN -> BF16x2 losslessly once per tile for all active tokens, **~3× faster per expert** than strided MMA at `M=4`: `33.06 µs` FC1 + `22.82 µs` FC2 for **32 unique active experts**, and dead-code-eliminates MMA for `num_tokens <= 4`).
   - `n_act >= 5` MoE (and `M >= 2` GDN/HC/QSA): 128-bit permuted-K `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, with dual-N-tile weight reuse supporting up to `MAX_T = 16` (`c=16` decode / `c=4` MTP3).
   - `GDN recurrent_norm`: algebraically folds `q_scale`/`k_scale` and overlaps `ba` decay/beta computation with `q`/`k` loading, slashing intra-CTA `sync_threads()` from `7 -> 3` per decode step (`28 -> 15` per MTP3 4-token verify).
   - **Pareto-Optimal Runtime Dispatch**: Automatically dispatches up to `M <= 8` on `TP <= 2` (seamlessly handing off larger batches to stock cuBLAS/W8A8 so `c >= 16` never regresses) and up to `M <= 16` on `TP >= 4` where 80+ fused NVLink P2P AllReduces dominate.
7. **Zero Extra Expert Memory & Persistent On-Disk Binary Cache (`mono/kernel.py`, `mono/runner.py`, `runtime.py`)**:
   - Reads vLLM's FusedMoE `w13_weight` and `w2_weight` strictly in-place (0 GB additional GPU RAM), and fuses FP32 `moe_acc` directly into the next `stage_hc_combine_norm` (deleting 40 `acc_to_bf16` passes + 40 grid barriers).
   - Compile-time `has_gdn: bool` dead-code elimination + process-wide `_COMPILE_CACHE` sharing + **atomic source-hashed on-disk CuTe-DSL `.o` binary cache** (`dump_to_object` + `cute.runtime.load_module` under `$VLLM_CACHE_ROOT/qwen4_sm90_mono/`, ~2.9 MB total for 20 variants, CUDA-graph-safe and multi-rank TP-safe): slashes 40L `FP8 + MTP3` CUDA Graph capture from **`113s -> 47s` (cold) -> `7s` (warm restart, 16× faster; all 11 decode graphs in `0.17s`)**, and full `init engine` from **`236.9s -> 33.9s` (`7.0×` faster)**!

## Verification & Benchmarks (NVIDIA H20 SM90, NV18 NVSwitch, 40L Qwen4-35B-A3B)

- **Unit & Parity Tests**: `pytest tests/kernels/test_qwen4_sm90_monokernel.py` — **77/77 passed** (layout, split plan, HC `M=1,4,8,16`, BF16 + FP8 per-tensor + FP8 block-128 MoE `TP=1,2,4,8` `M=1,4,16`, BF16 + FP8 GDN decode + MTP3 `TP=1,2,4,8` up to `4×4=16`, BF16 + FP8 QSA `qkv_proj` `M=1,4,16` `qkv_dim=9856,5248,3200,2176`, BF16 + FP8 per-tensor/block-128 `LM Head` & `LM Head + Argmax` with non-zero `vocab_start` and tail vocab padding, BF16 + FP8 `MTP pre-FC` `M=1,4` `TP=1,2,4,8`, plus on-disk binary cache + CUDA Graph replay roundtrip).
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
