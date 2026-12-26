# Unified Attention Tuning Configurations

<!-- --8<-- [start:offline-tuning] -->

The `TRITON_ATTN` backend can load device-specific launch configurations generated
by offline tuning. The attention wrapper selects a saved configuration for a
compatible workload and otherwise uses its existing heuristics. Profile loading
is cached. Files in `VLLM_TUNED_CONFIG_FOLDER` take precedence over packaged
profiles for matching workloads.

Generate configurations from the repository root with vLLM installed:

```bash
python benchmarks/kernels/tune_unified_attention.py \
    --model Qwen/Qwen3-4B --tp-size 1 --block-size 64 \
    --tune --save-dir ./attention-configs
```

The tuner reads the model configuration without downloading model weights and
benchmarks synthetic attention inputs. By default, it covers decode, prefill,
mixed batches, and speculative decoding verification. Use `--batch-size`,
`--query-len`, and `--kv-len` for uniform workloads, or `--workloads` for JSON
batches of `[query_length, kv_length]` pairs, where KV length includes the query.
For example, `[[[1, 8192], [256, 4096]], [[4, 8192], [4, 8192]]]` describes two
batches. Use `--help` for timing, device, sliding-window, and cache-pool options.
Omit `--tune` to benchmark configurations in `--save-dir`.

Use the generated profiles when serving:

```bash
VLLM_TUNED_CONFIG_FOLDER=./attention-configs \
    vllm serve Qwen/Qwen3-4B --attention-backend TRITON_ATTN --block-size 64
```

Tune on the target device and software stack, matching serving's dtype, KV block
size, tensor layout, and tensor-descriptor mode. `VLLM_TRITON_USE_TD=0` selects
pointer loads; `1` selects tensor descriptors. The default is tensor descriptors
on XPU and pointer loads on CUDA/HIP. Validate generated profiles before use.

<!-- --8<-- [end:offline-tuning] -->
