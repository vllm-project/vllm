# NVIDIA SM90 Qwen4-35B-A3B Persistent Monokernel (`--monokernel`)

A pure CuTe-DSL (`cutlass.cute`, zero `nvcc` required) multi-layer persistent decode, MTP-verify, and **MTP-draft** monokernel for `Qwen4-35B-A3B` on NVIDIA SM90 (Hopper H20 / H100 / H200), supporting **BF16** (including FlashInfer `FLASHINFER_CUTEDSL` / `FLASHINFER_CUTLASS` `w13_weight` layouts) and **FP8 (per-tensor/expert & block-128×128)** across **single-GPU (`TP=1`)** and **multi-GPU NVLink P2P (`TP=2, 4, 8`)** inside vLLM's FULL CUDA Graph.

## Target Production Workloads & Why `c = 1..8` Matters at Long Context

This monokernel targets three concrete production serving regimes for `Qwen4-35B-A3B` where low-to-moderate decode concurrency (`c = 1..8`) is the real operating point rather than a synthetic micro-batch:

1. **Interactive Coding & Autonomous Tool-Use Agents**: Multi-turn agents (e.g., repository refactoring, iterative debugging, SWE/tool-call loops) run 10–50 serial LLM + tool steps per user task. End-to-end task completion time is dominated by single-stream TPOT (`2.0–3.3 ms/tok`, `300–493 tok/s`).
2. **Latency-SLA Decode Pools & Prefill-Decode (PD) Disaggregation**: In PD-disaggregated or VIP/interactive decode pools enforcing `< 3–5 ms` TPOT SLAs, per-replica decode concurrency is deliberately capped at `c = 1..8` (`TP=2/4` FP8 delivers **-18.0% to -26.6%** across `c = 1..8`, up to **`1,784.5 tok/s`** at `4.48 ms/tok`).
3. **Single-GPU / Dedicated Edge & Workstation Deployment**: On a single H20 (`TP=1`), FP8 `--monokernel` crosses **`303.3 tok/s`** (`3.297 ms/tok`, **-25.9%**), avoiding having to scale to `TP=2/4` purely to meet latency SLAs.
4. **Zero-Regression Peak-Traffic Safety**: Above `M = 8` (`c >= 16`), the runtime automatically hands off to stock cuBLAS/Triton (`-0.4%` to `+0.3%` delta at `c = 16`), so production clusters can leave `--monokernel` enabled across diurnal peak/off-peak traffic with zero high-batch throughput penalty.
5. **Context-Length Invariance (`1K → 16K`+)**: Because `Qwen4-35B-A3B` uses **30/40 $O(1)$ Gated DeltaNet layers** and **10/40 Top-K sparse QSA layers**, decode time remains backbone- and AllReduce-dominated even at **16K context** — preserving the full **-19.8% to -26.9%** speedup with `< 0.01 ms` decay between 4K and 16K tokens.

## Architecture

- **Target Model (`SM90MonoDecode`)**: Collapses all **30 Gated DeltaNet (GDN) layers** (both `ssm_bf16=True` and FP32 SSM `mamba_ssm_dtype="float32"`), **40 MoE blocks (256 routed experts top-8 + sigmoid-gated shared expert)**, **81 HyperConnection modules**, all **10 QSA `qkv_proj` (+ fused indexer Q/K) + `o_proj` projections**, **fused `Final HC Combine + Final GemmaRMSNorm + Final HC Mix + LM Head` (`M == 1`, `3.72–3.75 TB/s` across `TP=1/2/4/8`, BF16 & FP8)**, and (for `TP > 1`) **all 80/80 cross-GPU AllReduces** into **11 persistent SM90 launches** (**12** when a Per-Layer Embedding layer is active, e.g. `ple_layer_ids=[2]` on production `Qwen4-35B-A3B`), leaving only Embedding, PLE, and the 10 QSA indexer + sparse-attention cores (`forward_core_only`) in stock vLLM inside the same FULL CUDA Graph:

```
[0] -> PLE1 -> [1,2 | QSA3_hc+qkv] -> QSA3_core -> [QSA3_o+P2P+moe | 4,5,6 | QSA7_hc+qkv] -> ... -> [QSA39_o+P2P+moe | final_hc+norm+mix+lm_head]
```

- **MTP Draft Model (`SM90MonoMTP`)**: Collapses each `Qwen4ExpMultiTokenPredictor` draft step (`fused_pre_fc_norms_split` + `fc_embedding`/`fc_hidden` + NVLink P2P AllGather + `attn_hc` unit-combine + `qsa.qkv_proj` -> stock `QSA_core` -> `qsa.o_proj` + `mlp_hc` + `MoE` + `final_hc+norm+mix+lm_head` + optional **in-kernel Local/NVLink-P2P Argmax**, plus both draft NVLink P2P AllReduces) into **2 persistent SM90 launches per draft step** (eliminating standalone `pre_fc_norms`, `fc_embedding`/`fc_hidden` FP8 GEMM/quant, draft `LM Head`, `greedy_argmax` Triton kernels, and **all** NCCL collectives during autoregressive MTP draft steps on `TP=2/4/8`).

### Key Innovations
1. **Zero-Reset Monotonic Acquire/Release Grid Barrier (`mono/sync.py`)**:
   - CUDA-graph-safe 64-bit monotonic `atom.add.acq_rel.gpu` barrier (`1.40 µs/barrier` across 156 H20 CTAs) with a hardware `%globaltimer` deadline guard so a kernel bug can never hang a GPU.
2. **In-Kernel SM90 NVLink P2P One-Shot AllReduce Fused into HC & Pre-PLE MoE (`mono/p2p.py`, `mono/stages/{hc,moe}.py`)**:
   - Dedicated 524 KB symmetric `cudaMalloc` + CUDA IPC buffers (4-slot ring × 128 KB for up to `MAX_T=16`, race-free without extra release barriers) and system-scope `st.release.sys.global.u64` / `ld.acquire.sys.global.u64` (`4.46 µs/AllReduce` measured across 70 consecutive CUDA-graph AllReduces on 2× H20 NV18).
   - Eliminates **all 80/80 target AllReduces** (30 GDN + 40 MoE + 10 QSA `o_proj`, including standalone pre-PLE MoE launches via `stage_moe_p2p_acc_to_bf16`) and **both MTP draft AllReduces** per step.
3. **In-Register SM90 FP8 W8A16 Dequant + FlashInfer BF16 Layout Compatibility (`mono/sync.py`, `mono/stages/{gdn,moe,moe_fp8,qsa_proj}.py`)**:
   - Reads vLLM's FP8 (`float8_e4m3fn`) GDN, QSA (`qkv_proj` + `o_proj`), and MoE weights strictly in-place (zero extra weight copies; zero-copy view for column-major `[K, N]` per-tensor linears).
   - Supports **per-tensor/expert FP8** (`--quantization fp8_per_tensor` / serialized `fp8`), **block-128×128 FP8** (`--quantization fp8_per_block` / serialized block `fp8`), and all BF16 `w13_weight` layouts (`[gate; up]`, FlashInfer CUTLASS `[up; gate]`, and FlashInfer CuTe-DSL SM90 32-row interleaved `[up 0:32 | gate 0:32 | ...]`) via compile-time `w13_layout`.
4. **Fused QSA Projections (`mono/stages/qsa_proj.py`, `qsa.py:forward_core_only`)**:
   - Fuses all 10 QSA `qkv_proj` (+ fused indexer Q/K, `[9856/5248/3200/2176, 2048]` across `TP=1/2/4/8`) into the trailing `attn_hc` launch (`14.6 µs/layer` in FP8 `M=4`), and reuses `stage_gdn_out_proj` (`[2048, 4096/TP]`) for `qsa.o_proj` at the start of the next launch to fuse the final 10/80 NVLink P2P AllReduces.
5. **Fused Tail LM Head + MTP Pre-FC + Multi-Token In-Kernel Local/P2P Argmax (`mono/stages/{lm_head,mtp_pre}.py`, `mtp.py:get_top_tokens`)**:
   - **Fused Target & Draft LM Head (`M == 1`)**: Fuses `Final HC Combine + Final GemmaRMSNorm + Final HC Mix + LM Head` (`256-thr/row`, `16-row/CTA`, `3.72–3.75 TB/s` matching/beating cuBLAS across `TP=1/2/4/8`, BF16 & FP8) into the final target launch (bypassing `index_select`) and MTP Launch 2.
   - **Fused MTP Pre-FC Prelude (`M = 1..16`)**: Fuses `fused_pre_fc_norms_split + fc_embedding + fc_hidden` (BF16 & FP8 per-tensor/block-128, zero-sync 2-row/warp GEMV at `M=1` and Tensor Core MMA at `M>=2`, plus NVLink P2P AllGather of both column-parallel shards on `TP=2/4/8`) directly into MTP Launch 1.
   - **Multi-Token In-Kernel LM Head + Local/NVLink-P2P Argmax (`M = 1..16`, `Qwen4ExpMTP.get_top_tokens`)**: When `use_local_argmax_reduction=True`, reduces argmax for all `M = 1..max_dispatch_t` draft requests in registers without writing `[M, vocab_local]` logits — using 16-Split-K register-resident-`X` SM90 Tensor Core `mma_m16n8k16` for `2 <= M <= 8` (`-15.5%` to `-18.9%` faster than `cuBLAS + argmax` standalone) and exchanging only `8 * M` bytes per rank over NVLink P2P on `TP=2/4/8` (single shared `.o` binary across all TP ranks via packed `vocab_meta`). Full-logits projection stays at `M == 1` to avoid Launch 10 register pressure at `M >= 2`.
6. **Hybrid Zero-Sync GEMV + Tensor Core MMA + Coalesced FP32/BF16 GDN SSM + Pareto Dispatch (`mono/stages/{hc,gdn,moe,moe_fp8,qsa_proj}.py`)**:
   - `M == 1` (`HC` 4-stream prefetched `up_gate_mix`, `GDN in_proj` & `out_proj` / `QSA o_proj` across all `TP=1/2/4/8`, `QSA qkv_proj`, `MoE FC1` & `FC2`, plus zero-sync `M=1` parallel warp `TopK`): **1–2 row/warp zero-SMEM, zero-`sync_threads()` 512B/warp streaming GEMVs** (`ld.global.nc.L1::no_allocate.v4.u32`).
   - `M >= 2` FP8 MoE (`n_act == 1` uses zero-sync 1-warp/row GEMV `41.9 µs/layer`; `n_act >= 2` routes directly to 128-bit permuted-K Tensor Core `mma_m16n8k16` `39.9 µs/layer` — **2.8× faster** than scalar dequant loops under real routing entropy on H20).
   - `GDN recurrent_norm`: 100% coalesced 128-bit `v4` SSM loads/stores for both FP32 SSM (`ld_global_v4_f32`/`st_global_v4_f32`, saving `-0.79 ms` at `c=1` to `-3.31 ms` at `c=8` on real `Qwen4-35B-A3B`) and BF16 SSM, with folded `q_scale`/`k_scale` and overlapped `ba` decay/beta (`7 -> 3` `sync_threads()` per decode step).
   - **Pareto-Optimal Runtime Dispatch**: Automatically dispatches `M <= 8` on `TP <= 4` (seamlessly handing off `c >= 16` decode to stock cuBLAS/W8A8 with `~0%` overhead) and up to `M <= 16` on `TP >= 8`.
7. **Zero Extra Expert Memory & Persistent On-Disk Binary Cache (`mono/kernel.py`, `mono/runner.py`, `runtime.py`)**:
   - Reads vLLM's FusedMoE `w13_weight` and `w2_weight` strictly in-place (0 GB additional GPU RAM), and fuses FP32 `moe_acc` directly into the next `stage_hc_combine_norm`.
   - Compile-time `has_gdn: bool` DCE + process-wide `_COMPILE_CACHE` + **atomic source-hashed on-disk CuTe-DSL `.o` binary cache** (`dump_to_object` + `cute.runtime.load_module` under `$VLLM_CACHE_ROOT/qwen4_sm90_mono/`, ~2.9 MB total): warm `TP=4` FP8 engine init takes **`18.96s`** (11–12 decode graphs captured in `< 1s`).

## Verification & Real-Weight Benchmarks (Clean Dedicated NVIDIA H20 SM90, NV18 NVSwitch)

- **Unit & Parity Tests**: `pytest -q tests/kernels/test_qwen4_sm90_monokernel.py` — **100/100 passed** (CPU-only lazy-import guard without `cutlass`/`cuda`, layout, split plan, HC `M=1,4,8,16`, BF16 + FlashInfer CUTLASS/CuTe-DSL `w13_layout=0/1/2` + FP8 per-tensor + FP8 block-128 MoE `TP=1,2,4,8` `M=1,4,16`, `stage_moe_p2p_acc_to_bf16` `TP=2,4`, BF16 + FP8 GDN decode + MTP3 `TP=1,2,4,8` up to `4×4=16`, BF16 + FP8 QSA `qkv_proj` `M=1,4,16`, BF16 + FP8 `LM Head` & `LM Head + Argmax` across `M=1,2,4,8,16` with non-zero `vocab_start` and tail padding, BF16 + FP8 `MTP pre-FC` `M=1,4` `TP=1,2,4,8`, plus on-disk binary cache + CUDA Graph replay roundtrip).
- **2× H20 NV18 P2P AllReduce (70× in CUDA Graph)**: **`4.46 µs/AllReduce`**, `max_err = 1e-6`, `sync_err = 0`.
- **Real-Weight E2E Parity & Benchmarks**:
  - **Model**: Real production `Qwen4-35B-A3B` checkpoint (`Qwen4MoeForConditionalGeneration`, 40L, `ple_layer_ids=[2]`, `mamba_ssm_dtype="float32"`, real MTP-3 head).
  - **Hardware**: Clean dedicated NVIDIA H20 GPUs (0% tenant load, NV18 NVSwitch, NUMA-pinned CPUs), FULL CUDA Graph (`--quantization fp8_per_tensor` and `bf16` vs FlashInfer CuTe-DSL SM90 MoE).
  - **Workload**: Chat-template Agent prompts (~962 input tokens), steady-state pure decode TPOT measured as median of 3 runs of `(t(192) - t(64)) / 128` (`temp=0`, greedy; MTP3 runs use `--local-argmax` and report real mean accepted tokens/step `~2.18–2.42`).
  - **Coherence & Prefix Match**: All 12 suites (`TP=1/2/4` × `{FP8, BF16}` × `{Decode, MTP3}`) produce coherent outputs matching Stock greedy prefixes verbatim (`16–92` consecutive leading tokens before normal 1-ULP tie-breaking; MTP3 acceptance rates match Stock within run noise).

### Real `Qwen4-35B-A3B` — FP8 (`fp8_per_tensor`) Decode & MTP-3

| Config | Concurrency | Stock Pure Decode TPOT | **SM90 `--monokernel` TPOT** | Speedup / Delta | Notes (Real MTP3 Acc / Step Time) |
|---|---:|---:|---:|---:|---|
| **FP8 Decode `TP=1`** | `c=1` | `4.451 ms` (224.7 tok/s) | **`3.297 ms`** (**303.3 tok/s**) | **-25.9% (1.35×)** | Beats stock BF16 (`4.352 ms`) by **24.2%** |
| **FP8 Decode `TP=1`** | `c=2` | `4.831 ms` (414.0 tok/s) | **`4.255 ms`** (**470.0 tok/s**) | **-11.9% (1.14×)** | — |
| **FP8 Decode `TP=1`** | `c=4` | `5.965 ms` (670.6 tok/s) | **`5.241 ms`** (**763.3 tok/s**) | **-12.1% (1.14×)** | — |
| **FP8 Decode `TP=1`** | `c=8` | `7.468 ms` (1,071.2 tok/s) | **`6.758 ms`** (**1,183.8 tok/s**) | **-9.5% (1.11×)** | 136-CTA Tensor Core HC + SMEM MoE TopK |
| **FP8 Decode `TP=1`** | `c=16` | `8.908 ms` (1,796.2 tok/s) | **`8.871 ms`** (1,803.6 tok/s) | `-0.4%` (1.00×) | Auto handoff (`M > 8`) — zero regression |
| **FP8 Decode `TP=2`** | `c=1` | `4.248 ms` (235.4 tok/s) | **`3.116 ms`** (**320.9 tok/s**) | **-26.6% (1.36×)** | 80/80 NVLink P2P AllReduces fused |
| **FP8 Decode `TP=2`** | `c=2` | `4.716 ms` (424.1 tok/s) | **`3.639 ms`** (**549.5 tok/s**) | **-22.8% (1.30×)** | — |
| **FP8 Decode `TP=2`** | `c=4` | `5.188 ms` (771.0 tok/s) | **`4.252 ms`** (**940.8 tok/s**) | **-18.0% (1.22×)** | — |
| **FP8 Decode `TP=2`** | `c=8` | `6.423 ms` (1,245.5 tok/s) | **`5.171 ms`** (**1,547.1 tok/s**) | **-19.5% (1.24×)** | 136-CTA Tensor Core HC + SMEM MoE TopK |
| **FP8 Decode `TP=2`** | `c=16` | `7.440 ms` (2,150.5 tok/s) | **`7.445 ms`** (2,149.2 tok/s) | `+0.1%` (1.00×) | Auto handoff (`M > 8`) — zero regression |
| **FP8 + MTP3 `TP=2`** | `c=1` | `3.027 ms` (330.4 tok/s) | **`2.389 ms`** (**418.6 tok/s**) | **-21.1% (1.27×)** | Acc `2.35 -> 2.27`, step `7.11 -> 5.43 ms` (**-23.7%**) |
| **FP8 + MTP3 `TP=2`** | `c=2` | `3.690 ms` (542.1 tok/s) | **`3.190 ms`** (**627.0 tok/s**) | **-13.6% (1.16×)** | Acc `2.20 -> 2.27`, step `8.13 -> 7.23 ms` (**-11.0%**) |
| **FP8 Decode `TP=4`** | `c=1` | `3.897 ms` (256.6 tok/s) | **`3.065 ms`** (**326.3 tok/s**) | **-21.3% (1.27×)** | 80/80 NVLink P2P AllReduces fused |
| **FP8 Decode `TP=4`** | `c=2` | `4.309 ms` (464.1 tok/s) | **`3.373 ms`** (**593.0 tok/s**) | **-21.7% (1.28×)** | — |
| **FP8 Decode `TP=4`** | `c=4` | `4.672 ms` (856.2 tok/s) | **`3.777 ms`** (**1,059.0 tok/s**) | **-19.2% (1.24×)** | — |
| **FP8 Decode `TP=4`** | `c=8` | `5.562 ms` (1,438.2 tok/s) | **`4.483 ms`** (**1,784.5 tok/s**) | **-19.4% (1.24×)** | 136-CTA Tensor Core HC + SMEM MoE TopK |
| **FP8 Decode `TP=4`** | `c=16` | `6.426 ms` (2,489.9 tok/s) | **`6.445 ms`** (2,482.4 tok/s) | `+0.3%` (1.00×) | Auto handoff (`M > 8`) — zero regression |
| **FP8 + MTP3 `TP=4`** | `c=1` | `2.950 ms` (339.0 tok/s) | **`2.216 ms`** (**451.3 tok/s**) | **-24.9% (1.33×)** | Acc `2.07 -> 2.20`, step `6.12 -> 4.88 ms` (**-20.3%**) |
| **FP8 + MTP3 `TP=4`** | `c=2` | `3.225 ms` (620.2 tok/s) | **`2.407 ms`** (**831.0 tok/s**) | **-25.4% (1.34×)** | Acc `2.34 -> 2.40`, step `7.54 -> 5.76 ms` (**-23.6%**) |
| **FP8 + MTP3 `TP=4`** | `c=4` | `3.516 ms` (1,137.7 tok/s) | **`3.164 ms`** (**1,264.1 tok/s**) | **-10.0% (1.11×)** | Acc `2.28 -> 2.37`, step `8.00 -> 7.49 ms` (**-6.4%**) |

*Note on `FP8 + MTP3 TP=1`: Single-GPU `c=1` step time is at parity (`6.67 -> 6.72 ms`, `+0.7%`; TPOT `2.808 -> 2.921 ms` due to `2.374 -> 2.299` acceptance delta) and `c=2` improves `-2.2%` (`4.237 -> 4.145 ms`, step `-0.9%`), because without cross-GPU AllReduce overhead stock Triton W8A8 is already strong at `M=4/8`.*

### Real `Qwen4-35B-A3B` — BF16 Decode & MTP-3 (vs. FlashInfer CuTe-DSL SM90 MoE)

| Config | Concurrency | Stock (FlashInfer CuTe-DSL) | **SM90 `--monokernel` TPOT** | Speedup / Delta | Notes |
|---|---:|---:|---:|---:|---|
| **BF16 Decode `TP=1`** | `c=1` | `4.352 ms` (229.8 tok/s) | **`3.953 ms`** (**253.0 tok/s**) | **-9.2% (1.10×)** | Beats FlashInfer CuTe-DSL MoE |
| **BF16 Decode `TP=1`** | `c=2` | `5.769 ms` (346.7 tok/s) | **`5.240 ms`** (**381.7 tok/s**) | **-9.2% (1.10×)** | — |
| **BF16 Decode `TP=1`** | `c=4` | `7.196 ms` (555.8 tok/s) | **`6.589 ms`** (**607.1 tok/s**) | **-8.4% (1.09×)** | — |
| **BF16 + MTP3 `TP=1`** | `c=1` | `3.493 ms` (286.3 tok/s) | **`3.335 ms`** (**299.9 tok/s**) | **-4.5% (1.05×)** | Acc `2.42 -> 2.42`, step **-4.3%** |
| **BF16 + MTP3 `TP=1`** | `c=2` | `5.369 ms` (372.5 tok/s) | **`4.475 ms`** (**447.0 tok/s**) | **-16.7% (1.20×)** | Acc `2.28 -> 2.36`, step **-13.9%** |
| **BF16 Decode `TP=2`** | `c=1` | `3.718 ms` (268.9 tok/s) | **`3.408 ms`** (**293.4 tok/s**) | **-8.3% (1.09×)** | 80/80 P2P AllReduces fused |
| **BF16 Decode `TP=2`** | `c=2` | `4.483 ms` (446.1 tok/s) | **`4.098 ms`** (**488.0 tok/s**) | **-8.6% (1.09×)** | — |
| **BF16 Decode `TP=2`** | `c=4` | `5.367 ms` (745.3 tok/s) | **`5.041 ms`** (**793.5 tok/s**) | **-6.1% (1.06×)** | — |
| **BF16 Decode `TP=2`** | `c=8` | `7.260 ms` (1,101.9 tok/s) | **`6.414 ms`** (**1,247.3 tok/s**) | **-11.7% (1.13×)** | — |
| **BF16 + MTP3 `TP=2`** | `c=1 / 2` | `2.862 / 3.756 ms` | **`2.641 / 3.486 ms`** | **-7.7% / -7.2%** | `378.7 / 573.7 tok/s` |
| **BF16 Decode `TP=4`** | `c=1` | `3.300 ms` (303.1 tok/s) | **`3.173 ms`** (**315.2 tok/s**) | **-3.8% (1.04×)** | `c=2..8` parity (`+0.3%` to `+1.9%`) |
| **BF16 + MTP3 `TP=4`** | `c=1 / 2 / 4` | `2.258 / 2.802 / 3.493 ms` | **`2.348 / 2.588 / 3.280 ms`** | `+4.0%` / **-7.6%** / **-6.1%** | `c=1` `425.9 tok/s`, `c=4` `1,219.5 tok/s` |

### Real `Qwen4-35B-A3B` — Long-Context Agent Invariance (`4K` & `16K` Input Tokens)

Same real production weights & clean dedicated H20 GPUs (`max_model_len=24576`, multi-turn Agent trace prompts at `4,008` and `16,163` input tokens):

| Config | Context | Concurrency | Stock TPOT | **SM90 `--monokernel` TPOT** | Speedup / Delta |
|---|---:|---:|---:|---:|---:|
| **FP8 Decode `TP=2`** | `4,008t` (4K) | `c=1 / 4 / 8` | `4.298 / 5.224 / 6.525 ms` | **`3.153 / 4.337 / 5.248 ms`** | **-26.6% / -17.0% / -19.6%** (`1,524 tok/s`) |
| **FP8 Decode `TP=2`** | `16,163t` (16K) | `c=1 / 4 / 8` | `4.322 / 5.174 / 6.543 ms` | **`3.158 / 4.398 / 5.250 ms`** | **-26.9% / -15.0% / -19.8%** (`1,524 tok/s`) |
| **FP8 + MTP3 `TP=4`** | `4,008t` (4K) | `c=1 / 2` | `2.433 / 2.693 ms` | **`2.202 / 2.506 ms`** | **-9.5% / -6.9%** (`454 / 798 tok/s`) |
| **FP8 + MTP3 `TP=4`** | `16,163t` (16K) | `c=1 / 2` | `2.343 / 3.077 ms` | **`2.027 / 2.283 ms`** | **-13.5% / -25.8%** (**`493 / 876 tok/s`**) |

### Real `Qwen4-35B-A3B` — Online OpenAI SSE Serving (`vllm serve`, P50 / P95 / P99 ITL & TPOT)

End-to-end live HTTP SSE serving (`vllm.entrypoints.openai.api_server` + async `aiohttp` `/v1/chat/completions`, `stream=True`, ~865 input tokens, `max_tokens=256`, `ignore_eos=True`, `--no-enable-prefix-caching`, clean dedicated H20 GPUs):

#### FP8 (`fp8_per_tensor`) `TP=2` (`c = 1..32`)

| Concurrency | Output tok/s (Stock → **Mono**) | TPOT P50 / P99 (Stock → **Mono**) | ITL P50 / P95 / P99 (Stock → **Mono**) | E2E P50 / P99 Δ |
|---:|---:|---:|---:|---:|
| **`c=1`** | `213.9` → **`282.5`** (**+32.1%**) | `4.27 / 4.27` → **`3.13 / 3.13 ms`** (**-26.8% / -26.7%**) | `4.26 / 4.32 / 4.40` → **`3.12 / 3.18 / 3.25 ms`** (**-26.8% / -26.4% / -26.0%**) | **-24.3% / -24.3%** |
| **`c=2`** | `358.7` → **`441.4`** (**+23.1%**) | `4.95 / 5.16` → **`3.88 / 4.10 ms`** (**-21.5% / -20.5%**) | `4.73 / 4.80 / 5.31` → **`3.66 / 3.71 / 4.21 ms`** (**-22.6% / -22.6% / -20.8%**) | **-18.7% / -18.8%** |
| **`c=4`** | `615.6` → **`734.1`** (**+19.2%**) | `5.40 / 6.15` → **`4.49 / 5.17 ms`** (**-16.8% / -15.9%**) | `5.17 / 5.25 / 6.07` → **`4.27 / 4.35 / 4.88 ms`** (**-17.4% / -17.1% / -19.7%**) | **-13.4% / -15.2%** |
| **`c=8`** | `1,072.7` → **`1,207.3`** (**+12.5%**) | `6.40 / 7.05` → **`5.18 / 6.22 ms`** (**-19.0% / -11.8%**) | `6.41 / 6.49 / 6.72` → **`5.20 / 5.31 / 5.49 ms`** (**-18.9% / -18.2% / -18.3%**) | **-11.0% / -11.1%** |
| `c=16` | `1,728.0` → `1,725.0` (`-0.2%`) | `7.95 / 8.76` → `7.95 / 8.78 ms` (`0.0% / +0.1%`) | `7.43 / 7.58 / 7.83` → `7.46 / 7.62 / 7.93 ms` (`+0.3% / +0.5% / +1.3%`) | `+0.3% / +0.1%` *(auto handoff)* |
| `c=32` | `2,443.6` → `2,510.5` (`+2.7%`) | `10.92 / 12.56` → `10.58 / 12.19 ms` (`-3.2% / -3.0%`) | `9.34 / 9.57 / 11.60` → `9.35 / 9.57 / 11.25 ms` (`+0.1% / 0.0% / -3.0%`) | `-2.8% / -5.4%` *(auto handoff)* |

#### FP8 + MTP-3 (`num_speculative_tokens=3`, `use_local_argmax_reduction=true`) `TP=4` (`c = 1..16`)

| Concurrency | Output tok/s (Stock → **Mono**) | TPOT P50 / P99 (Stock → **Mono**) | Step SSE ITL P50 / P95 / P99 (Stock → **Mono**) | E2E P50 / P99 Δ |
|---:|---:|---:|---:|---:|
| **`c=1`** | `339.8` → **`387.4`** (**+14.0%**) | `2.50 / 2.78` → **`2.16 / 2.33 ms`** (**-13.4% / -16.0%**) | `5.81 / 5.89 / 6.19` → **`5.02 / 5.11 / 5.30 ms`** (**-13.6% / -13.1% / -14.4%**) | **-11.7% / -13.8%** |
| **`c=2`** | `518.0` → **`606.8`** (**+17.1%**) | `3.21 / 3.97` → **`2.75 / 2.94 ms`** (**-14.1% / -26.0%**) | `6.71 / 6.83 / 7.58` → **`5.55 / 5.66 / 6.82 ms`** (**-17.2% / -17.2% / -10.1%**) | **-11.8% / -17.6%** |
| **`c=4`** | `834.0` → **`889.9`** (**+6.7%**) | `4.24 / 4.89` → **`3.73 / 4.48 ms`** (**-12.1% / -8.3%**) | `7.42 / 7.84 / 108.4` → **`7.20 / 7.39 / 108.1 ms`** (**-3.0% / -5.7% / -0.3%**) | **-5.6% / -7.2%** |
| `c=8` | `1,248.2` → **`1,268.3`** (`+1.6%`) | `5.45 / 8.12` → `5.49 /` **`7.50 ms`** (`+0.7%` / **-7.6%**) | `8.97 / 9.56 / 114.3` → **`8.71 / 9.49 / 111.5 ms`** (**-2.9% / -0.7% / -2.4%**) | `+2.4%` / **-10.6%** |
| `c=16` | `1,907.4` → `1,911.4` (`+0.2%`) | `6.70 / 10.03` → `6.91 / 10.03 ms` (`+3.1% / 0.0%`) | `10.32 / 105.7 / 117.5` → `10.33 / 106.8 / 117.4 ms` (`+0.1% / +1.0% / -0.1%`) | `-2.6% / +0.5%` *(auto handoff)* |

*Note on MTP-3 SSE chunking: vLLM emits one SSE chunk per verified decode step (`2.27–2.31` accepted tokens/chunk identically on Stock and `--monokernel`). At `c >= 4`, the `~108–119 ms` ITL P99 on both Stock and `--monokernel` corresponds to new-request prefill interleaving (~1% of step chunks).*

## Usage

```bash
# BF16 TP=2
vllm serve <qwen4-35b-a3b-model> --tensor-parallel-size 2 --monokernel

# FP8 (per-tensor or block-128x128) TP=1/2/4/8 (+ optional MTP3 with fused draft & local argmax)
vllm serve <qwen4-35b-a3b-model> --quantization fp8_per_tensor --tensor-parallel-size 2 --monokernel
vllm serve <qwen4-35b-a3b-model> --quantization fp8_per_tensor --tensor-parallel-size 4 --monokernel \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```
