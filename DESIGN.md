# One-Shot RoCE Collectives for Cross-Node DGX Spark (GB10) TP

Design notes for upstream vLLM PR targeting [vllm-project/vllm#72483](https://github.com/vllm-project/vllm/issues/72483).

## 1. Motivation

On multi-node DGX Spark (NVIDIA GB10, SM121 integrated GPU) clusters connected over
200GbE ConnectX-7 RoCEv2, small tensor-parallel collectives (4 KiB – 2 MiB) are
latency-bound in NCCL (52–80 µs at 4 KiB vs ~10–11 µs one-shot RoCE). Because GB10
has unified memory, the NIC can RDMA-write directly into pinned host memory that the
GPU kernel reads in place—eliminating GPUDirect RDMA requirements and cutting decode
TPOT by 3–7% end-to-end.

## 2. Selection Logic & Integration

- **Opt-in env flag (off by default):** `VLLM_ALLREDUCE_USE_ROCE_ONESHOT=1` (added to `vllm/envs.py`).
  When off (`0`, default), `CudaCommunicator` never imports `roce_oneshot_all_reduce` or FlashInfer.
- **TP-only scope:** Enabled only for `unique_name.split(':')[0] == 'tp'` with `world_size > 1`.
  Kept completely separate from intra-node `CustomAllreduce` (`ca_comm`) and `FlashInferPcieIpcAllReduce`.
- **Dispatch order in `CudaCommunicator`:**
    - `all_reduce`: runs after single-node/NVLink backends (`fi_pcie_ipc_ar_comm`, `fi_ar_comm`, `ca_comm`, all of which are disabled on cross-node GB10) and **before** `all_reduce_batch_invariant` and `pynccl_comm`.
    - `all_gather`: runs when `not self._all_gather_via_symm_mem` and `should_all_gather(input_, dim=dim)`.
    - `reduce_scatter`: runs when `should_reduce_scatter(input_, dim=dim)` (only if the active runtime exposes shard-only `reduce_scatter`; otherwise falls back to NCCL).
- **Batch invariance (`VLLM_BATCH_INVARIANT=1`):** Fixed rank-order (`r = 0..N-1`) FP32 accumulation is 0-ULP bit-identical across ranks and CUDA graph replays, so `use_roce_oneshot_allreduce` remains eligible when `VLLM_BATCH_INVARIANT=1`.

## 3. World-Size-Aware Cutoffs

TP=2 and TP=3 measured on a 3-node ASUS GX10 (GB10) switchless ConnectX-7 200GbE
triangle against tuned NCCL 2.32.3 (CUDA graph replay; see validation results below). Earlier
issue #72483 measurements used eager timing and a different NCCL baseline.

| World Size | Default Cutoff (`ROCE_ONESHOT_ALL_REDUCE_MAX_SIZES`) | Measured Crossover vs Tuned NCCL |
| ---: | ---: | --- |
| TP=2 | `1 MiB` (1,048,576 B) | Beats NCCL through 1 MiB (1.02× at 1 MiB, 0.94× at 2 MiB, 0.90× at 4 MiB) |
| TP=3 | `512 KiB` (524,288 B) | Beats NCCL through 512 KiB (1.11× at 512 KiB, 0.80× at 1 MiB, 0.75× at 2 MiB) |
| TP=4 | `512 KiB` (524,288 B) | Not re-measured; capped at the TP=3 value (was 1 MiB) |
| TP=5..7 | `512 KiB` | Conservative intermediate default |
| TP=8 | `384 KiB` (393,216 B) | Matches `@emretoktas-openzeka` TP=8 crossover (~384–400 KiB) |
| TP=9..16 | `256 KiB` | Conservative large-world default |

Overrides: `VLLM_ROCE_ALLREDUCE_MAX_BYTES` and `VLLM_ROCE_ALLGATHER_MAX_BYTES` (rounded down to 16-byte pack alignment; `0` disables).

## 4. Fallback Matrix (Clean Fallback to NCCL)

| Condition | Behavior |
| --- | --- |
| `VLLM_ALLREDUCE_USE_ROCE_ONESHOT=0` (default) | Complete no-op; no FlashInfer import, no `dlopen` |
| Non-CUDA platform or elastic EP enabled | Disabled at init; NCCL used |
| Non-SM12x GPU or discrete SM120 (`is_integrated=False`, e.g. RTX PRO 6000) | Disabled at init (all-rank vote); NCCL used |
| Single-node or co-located ranks (`unique_hosts < world_size`) | Disabled at init; intra-node backends / NCCL used |
| Missing `libibverbs.so.1` or no active RDMA HCA with valid GID | Disabled at init (all-rank vote); NCCL used |
| Missing optional `flashinfer` or unsupported `API_VERSION` | Disabled at init (all-rank vote); NCCL used |
| Runtime init failure or runtime `poisoned()` | Falls back to NCCL with warning |
| Unsupported dtype (`all_reduce`/`reduce_scatter` require `bf16`/`fp16`/`fp32`), non-contiguous, empty, non-16B-aligned, or `nbytes > cutoff` | Per-call fallback to NCCL |
| `reduce_scatter` when runtime lacks shard-only RS (e.g. FlashInfer 0.7.6.post1) | Per-call fallback to NCCL (never full-buffer AR + slice) |

## 5. `libibverbs` Dependency & Optional FlashInfer Runtime

- **vLLM side:** Zero build-time dependency on `libibverbs-dev`. `probe_libibverbs()` dynamically loads `libibverbs.so.1` via `ctypes.CDLL` and verifies `ibv_get_device_list` / `ibv_free_device_list` before importing FlashInfer.
- **FlashInfer side (known gap to note in PR):** FlashInfer 0.7.6.post1's `b12x/comm/roce/_roce_proxy.c` currently `#include <infiniband/verbs.h>` and JIT-compiles with `gcc -libverbs` on first use. A follow-up PR to FlashInfer can replace that header dependency with the clean-room LP64 `dlopen` ABI shim (`ibverbs_abi.h` from `vllm-spark-tp` v0.4.0).
- **Shard-only ReduceScatter:** `RoceOneshotCommunicator.should_reduce_scatter` / `reduce_scatter` is wired for shard-only RS (writing only each peer's shard, avoiding the N× wire penalty of full-buffer RS). Because FlashInfer 0.7.6.post1 only exposes `all_reduce` and `all_gather`, RS cleanly falls back to NCCL until FlashInfer adds shard-only RS.

## 6. CUDA Graph Plan

- `GroupCoordinator.graph_capture()` in `vllm/distributed/parallel_state.py` enters `roce_oneshot_comm.capture()` alongside `ca_comm.capture()` and `fi_pcie_ipc_ar_comm.capture()`.
- Inside `capture()`, FlashInfer's `b12x.comm.roce` drops cross-stream ordering events and requires all collectives in the capture to run on one stream, with launchers prepared ahead of capture via `_ensure_plan()`.

## 7. Multi-Node Validation Plan (Phase 2 — Requires Cluster Time)

Script: `benchmarks/roce_oneshot_multinode_test.py` (not run during Phase 1).

1. **Correctness vs NCCL** at TP=2 and TP=3 (`bf16`/`fp16`/`fp32`, `all_reduce` + `all_gather`): numerical match vs FP32 reference + `0-ULP` SHA-256 bit-identity across ranks.
2. **CUDA Graph capture & replay** at TP=2 and TP=3: verify graph capture succeeds and replay outputs stay `0-ULP` identical.
3. **Latency sweep** from 4 KiB to 8 MiB (TP=2 and TP=3) to confirm default cutoffs (`1 MiB` TP=2, `512 KiB` TP=3).
4. **End-to-end `vllm bench serve`** on `Qwen/Qwen3-8B-FP8` (`512` in / `128` out, concurrency 1/2/4/8) with greedy (`temperature=0, seed=0`) character-for-character parity vs NCCL.
5. **Fallback verification:** flag off (`VLLM_ALLREDUCE_USE_ROCE_ONESHOT=0`), invalid HCA (`B12X_ROCE_HCA=nonexistent0`), and above-cutoff tensor sizes.
