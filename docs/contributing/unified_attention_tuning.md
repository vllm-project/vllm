# Offline unified-attention tuning

The Triton attention backend can load device-specific launch configurations
generated offline. This follows the fused MoE workflow: benchmark synthetic inputs
derived from a model configuration, save the selected settings as JSON, and use
the saved settings during inference. Model weights are not needed for tuning.

The tuner supports Intel XPU and NVIDIA CUDA devices. These paths require
validation on the target hardware before deploying newly generated profiles.
Other attention backends and ROCm's existing launch heuristics are unaffected.

## Generate configurations

Run from the repository root:

```bash
python benchmarks/kernels/tune_unified_attention.py \
  --device xpu:0 --model Qwen/Qwen3-4B --tp-size 1 \
  --block-size 32 --tune --save-dir ./attention_configs
```

For NVIDIA, use `--device cuda:0`. The tensor-descriptor default follows serving:
enabled on XPU and disabled on CUDA. `VLLM_TRITON_USE_TD=0` or `1` overrides it;
tune the same mode used for serving. The script uses the installed PyTorch,
Triton, and vLLM stack.

The default workload set contains six decode batches, two prefills, one mixed
decode/prefill batch, and one short verification batch. Use `--batch-size`,
`--query-len`, and `--kv-len` for uniform ranges. Alternatively, provide variable
length batches with `--workloads workloads.json`:

```json
[
  [[1, 8192], [1, 4096]],
  [[4, 8192], [4, 4096]],
  [[1, 8192], [256, 4096]]
]
```

Each pair is `[query_tokens, total_kv_tokens]` for one sequence. The file replaces
the batch and length ranges. Model properties still come from `--model`.
`--sliding-window 0 256` overrides the model's windows; zero means full attention.
Match serving's KV block size, dtype, tensor-parallel size, and tensor layouts.
`--num-blocks 2048 32768` repeats each workload with those KV-cache pool sizes.
Without it, the pool is sized from each batch's KV lengths. This sets cache
capacity independently of per-sequence KV lengths.
`--seq-threshold-3d` can match serving's graph-capture-adjusted split-K threshold;
the default is `128 // per_gpu_kv_heads`.

The search uses the complete query-head group associated with each KV head. It
tunes `BLOCK_M`, `TILE_SIZE`, `num_warps`, and `num_stages`, plus `grf_mode` on XPU.
On BMG, the search excludes estimated accumulator sizes above 8 KiB per hardware
thread and uses only 256 GRFs for 3D attention. The 2D search retains default and
256 GRFs. These restrictions do not change the runtime fallback heuristics.

Timing uses graph replay with shuffled candidate order. The defaults are
`--num-rounds 3 --warmup-ms 10 --rep-ms 50`; reducing them makes tuning faster but
can make the selected winner less reliable. This script uses warm-cache timing.
Keep the timing protocol consistent when comparing tuning results.

## Load and benchmark configurations

Set the existing `VLLM_TUNED_CONFIG_FOLDER` variable before starting vLLM:

```bash
VLLM_TUNED_CONFIG_FOLDER=./attention_configs vllm serve Qwen/Qwen3-4B \
  --attention-config '{"backend":"TRITON_ATTN"}'
```

Without `--tune`, the same script benchmarks the saved configurations:

```bash
python benchmarks/kernels/tune_unified_attention.py \
  --device xpu:0 --model Qwen/Qwen3-4B --tp-size 1 \
  --block-size 32 --save-dir ./attention_configs
```

Runtime prefers the custom folder and otherwise checks the packaged
`vllm/v1/attention/ops/configs/unified_attention/` directory. Parsed profiles and
missing-file results are cached; repeated attention calls do not reread JSON.
Restart serving after replacing profiles. The tuner clears its loader cache when
switching to saved-config benchmarking.

For a heuristic baseline in a benchmark harness, run attention inside
`with override_config(None):` using the config module's context manager.
This bypasses saved profiles while still recording the workload key. Calls
outside the context use normal config lookup.

Device, dtypes, head dimensions, KV block size, tensor-descriptor mode, softcap,
and sliding window must match. Within a profile, 2D/3D and query/KV length buckets
match exactly, followed by the nearest sequence count and nearest query work.
Unsupported features or layouts, missing regimes, and explicit null entries use
the existing launch heuristics. This change does not bundle device profiles.

JSON profiles let configuration updates be reviewed and regenerated without
editing the kernel's arithmetic or adding device-specific selection branches.
Profile coverage and serving performance still need validation on workloads
outside the tuning set, including model-level correctness checks.
