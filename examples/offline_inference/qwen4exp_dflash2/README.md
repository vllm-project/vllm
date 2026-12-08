# Serve Qwen4Exp with DFlash2 tree verification

This example uses the regular vLLM OpenAI-compatible server to run the Qwen3.8-Flash-Next target with its eight-query DFlash2 drafter. The target checks one complete tree at a time. Set `temperature=0` on requests. The example targets a single NVIDIA RTX PRO 6000 Blackwell Server Edition with prefix caching disabled. Both reference configurations keep the packed PLE n-gram table in pinned host memory (`EngramConfig(cpu_offload=True)`). The PLE K/V projection weights and computation reside on the GPU.

The calibrated vocabulary design draws on Stecasta’s context-aware sparse
head work. The DFlash private vocabulary-head loader incorporates the change
proposed by Ekintel. This checkout includes the serving paths needed by the
example. [Original sparse head](https://github.com/vllm-project/vllm/pull/59740),
[sparse-head RFC](https://github.com/vllm-project/vllm/issues/67220),
[DFlash loader](https://github.com/vllm-project/vllm/pull/65236).

## Verified behavior

On one RTX PRO 6000 Blackwell Server Edition, eight configurations of the
installed vLLM build at `2695b06959` completed two greedy chat requests each.
This covered target-only, tree verification at V8/V16/V32/V64, both draft body
precisions, all four head choices and all four tree builders. A separate run
generated both SPH4 factor files from 440 public prompts. The new r128 served
with an NVFP4 draft body, strict fused V8 tree and the optional PLE K/V
projection together. A single request trace contained four fused tree builds
and three PLE K/V projections.

Generated token IDs can differ from target-only. One of 14 speculative chat
completions in the eight-configuration check matched all 96 target-only tokens.
On identical prefixes, guarded and frozen V8 made identical decisions and
produced the same top-20 target logits at all 192 emitted positions in their
replays. In the English sample the target-only argmax was tied. In the Chinese
sample the leading two tokens exchanged rank. Score differences were visible on
the first tree root, before any accepted tree path could update the cache.
The [validation guide](VALIDATION_zh.md) reports the scores and configurations.

The paired full-service test delivered **138.87 → 355.19 output tok/s (2.56×)**
for target-only versus frozen V8 with the newly fitted r128 and NVFP4 draft
body at concurrency one. All four runs scored 49/50 on the same held-out
GSM8K questions. The 50 final numeric answers agreed across configurations.
The validation guide specifies the public prompts, order and sampling settings.

## Get started

Set `WORK` to a writable directory with space for the Python runtime, build products, caches and at least 100 GiB of model files. Run from the repository root. The target checkpoint includes the hybrid model manifest and the BF16 vocabulary head used to derive candidate weights.

```bash
EXAMPLE=examples/offline_inference/qwen4exp_dflash2
export HF_HOME="$WORK/huggingface" UV_CACHE_DIR="$WORK/uv-cache" XDG_CACHE_HOME="$WORK/cache"
bash "$EXAMPLE/prepare_runtime.sh" "$WORK/env"
source "$WORK/env/bin/activate"
export CUDA_HOME="$WORK/env/cuda_home" PATH="$WORK/env/cuda_home/bin:$PATH"
hf download local-inference-lab/Qwen3.8-Flash-Next-NVFP4 --revision 6c01ac378d22f6652c9f392c87700496eca8e5dc --local-dir "$WORK/target"
hf download incoai/Qwen3.8-Flash-Next-DFlash2 --revision a22a1744e85c17364dcc54a6a420af7135d4c7f6 --local-dir "$WORK/draft"
ARGS=(--model "$WORK/target" --drafter "$WORK/draft")
python "$EXAMPLE/full_stack.py" check "${ARGS[@]}" --head nvfp4 --width 8 --tree frozen
python "$EXAMPLE/full_stack.py" serve "${ARGS[@]}" --head nvfp4 --width 8 --tree frozen --cache "$WORK/cache"
```

The service listens on port 8114 by default. Send requests to `/v1/chat/completions` with `model="q38"`. The full NVFP4 vocabulary head can run immediately after installation and download. To generate calibrated SPH4 factors, stop the foreground server to release its GPU memory, then run the following commands in the active environment with the same checkpoints. The calibration tool also accepts your own UTF-8 prompt JSONL.

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" -r "$EXAMPLE/reference/calibration.txt"
python "$EXAMPLE/draft/calibration_prompts.py" --output "$WORK/prompts.jsonl"
python "$EXAMPLE/draft/prepare_sph4.py" collect --target "$WORK/target" --draft "$WORK/draft" --prompts "$WORK/prompts.jsonl" --dump-dir "$WORK/hidden"
python "$EXAMPLE/draft/prepare_sph4.py" fit --target "$WORK/target" --dump-dir "$WORK/hidden" --rank 128 --static 32768 --output "$WORK/sph4-r128.safetensors"
python "$EXAMPLE/full_stack.py" smoke "${ARGS[@]}" --body nvfp4 --head sph4-r128 --factor "$WORK/sph4-r128.safetensors" --width 8 --tree device --port 8115 --output "$WORK/smoke-v8" --cache "$WORK/cache"
```

## Choose a configuration

| Option | Effect |
| --- | --- |
| `--body bf16` or `nvfp4` | Select BF16 or online NVFP4 W4A16 for the draft linear layers. |
| `--head bf16` or `nvfp4` | Use the shared full head or a private quantized copy. The target computes verification logits with its own head. |
| `--head sph4-r128` or `sph4-r256` | Select arbitrary calibrated static vocabulary IDs and a low-rank dynamic shortlist. Generate a factor file of the matching rank. |
| `--width 8`, `16`, `32`, `64` | Set the target row budget including the root. The reference configurations use seven draft positions after the anchor. V8 uses six candidates per parent and the other profiles use four. |
| `--tree frozen` | Use the two Triton tree operations at any supported width. |
| `--tree fused` | Run strict V8/KC6 build and select in one CTA for a single request on SM120. Other batch sizes use the two-operation reference. |
| `--tree device` | Use a guarded native proposer with device-side repair at V8 or V16. |
| `--tree native` | Select the native proposer for the configured width. V32 and V64 use host-checked proposals. |
| `--target-only` | Run a target-only greedy control with the same target, tokenizer and prompt format. |

`check` prints the effective vLLM command and asset hashes. Add `--verify-weights` to rehash the complete checkpoint. `smoke` sends real chat requests, records input and output token IDs, checks the CUDA graph width and accepted draft counters, and captures the tree kernel names. Preserve the independent target-only output when comparing greedy results. The history of a different checkout or a microbenchmark cannot establish a speedup for a new service configuration.

The [validation guide](VALIDATION_zh.md), [calibration guide](draft/README_zh.md), and [native DDTree build guide](../../../tools/q38_ddtree/README.md) give full settings and toolchain details.

### Optional layer-1 PLE projection

On RTX PRO 6000 Blackwell Server Edition, add `--ple-kv-v8` to a V8
`check`, `smoke` or `serve` command to enable the BF16 K/V projection
for one request in the target's first PLE layer (layer index 1). The runtime
builder compiles its CUDA source along with the other SM120 kernels. The flag
defaults to off. The service allocates a 62.5 MiB packed copy of the live
replicated weight, refreshing it after loads and weight updates. It retains
the ordinary projection for prefill, mixed batches, other tree widths, LoRA,
weight offloading, batch-invariant execution and unsupported devices.
`smoke` checks for `q38_ple_kv_v8` device launches in the measured trace.

FlashInfer normally compiles missing GDN prefill specializations on first use. For a CPU-built cache, run the following commands with the installed environment active. Keep the same workspace when serving. The check reloads all required shapes with FlashInfer JIT disabled.

```bash
export FLASHINFER_WORKSPACE_BASE="$WORK/flashinfer"
python "$EXAMPLE/prepare_gdn_cache.py" --workspace "$FLASHINFER_WORKSPACE_BASE"
python "$EXAMPLE/prepare_gdn_cache.py" --workspace "$FLASHINFER_WORKSPACE_BASE" --check-only
export FLASHINFER_DISABLE_JIT=1
```
