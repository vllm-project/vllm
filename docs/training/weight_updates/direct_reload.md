# Direct Weight Reload

Direct reload updates a running model's weights in place. It is the default
(`VLLM_RELOAD_MODE=auto`), with or without `--weight-transfer-config`:
weight-transfer updates and disk `reload_weights` calls both reload directly.
Each update must cover the model's own checkpoint weights. With
`--weight-transfer-config '{"allow_partial_updates": true}'`, an update may
leave out whole linear and MoE layers (e.g. the frozen base weights of merged
LoRA training): they keep their runtime weights and skip post-load processing.
A layer must be sent whole or not at all, together with any layer it shares a
parameter with, and padded weights must still be resent; otherwise the update
raises. Level-2 sleep discards all weights, so it cannot be used between
partial updates.
A configuration
direct reload refuses (see [Known Limitations](#known-limitations)) reloads
layerwise instead (see [Layerwise (Re)loading](layerwise.md)) with a log
saying why.
`VLLM_RELOAD_MODE=direct` raises an error for those refusals instead, except
where noted; `VLLM_RELOAD_MODE=layerwise` turns direct reload off.

The [Support Matrix](#support-matrix) lists what is supported, in progress
and refused. To make a model, layer, quant method or kernel reload-safe, see
[Reload-Safe Weights](../../contributing/model/weight_reload.md).

## How It Works

- **Cold start** records each tensor's checkpoint layout after loading.
- **Begin** views every tensor back to its checkpoint layout, in its existing
  storage.
- **Load**: the model's weight loaders write the new checkpoint tensors, as at
  cold start, through `reload_weights` or a checkpoint-format
  [weight transfer](README.md) backend.
- **Finish** reruns the cold-start post-load processing.

No layer is buffered and no tensor changes address, so captured CUDA graphs
stay valid. A draft-only update can omit embeddings and output weights shared
from the target. It must still send every checkpoint weight the drafter owns,
except weights explicitly preserved during sleep.

The [sharded](engines/sharded.md) backends (`sharded_rdt` and `sharded_nixl`)
require direct reload: they write each worker's slices straight into the tensors the load plan
names. With `VLLM_RELOAD_MODE=layerwise`, or a configuration direct reload
refuses, the server refuses to start or the engine init fails.

## Support Matrix

Any model whose layers, quant methods and kernels follow the
[reload contract](../../contributing/model/weight_reload.md) is expected to
reload directly; if one doesn't, please
[open a bug report](https://github.com/vllm-project/vllm/issues/new?template=400-bug-report.yml)
with the model, quantization, `VLLM_RELOAD_MODE`, and the refit test output
or error. The families below have
passed the refit test: they reloaded new weights, in chunks, into an engine
with captured CUDA graphs, and every tensor matched a fresh start on those
weights with no tensor moved. A model not listed is untested, not
unsupported; to test yours, see
[How to Test](../../contributing/model/weight_reload.md#how-to-test).

✅︎ in the Load plan column means the family also reloads correctly through a
[load plan](../../contributing/model/weight_reload.md#load-plans). ✅︎ in the CI
column means the family is tested in CI by
[test_reload_refit.py](../../../tests/model_executor/model_loader/test_reload_refit.py).

### Supported

| Architecture | Models | Example HF Models | Load plan | CI |
| ------------ | ------ | ----------------- | --------- | -- |
| `BeamForCausalLM` | Beam | `reflection/Beam-1.0-501B-A23B-NVFP4`, etc. | ✅︎ | |
| `DeepseekV3ForCausalLM` | DeepSeek-V3 | `deepseek-ai/DeepSeek-V3`, etc. | ✅︎ | ✅︎ |
| `DeepseekV32ForCausalLM` | DeepSeek-V3.2 | `deepseek-ai/DeepSeek-V3.2`, etc. | [#69074](https://github.com/vllm-project/vllm/pull/69074) | |
| `DeepseekV4ForCausalLM`, `DeepseekV41ForCausalLM` | DeepSeek-V4, DeepSeek-V4.1 | `deepseek-ai/DeepSeek-V4-Pro`, `deepseek-ai/DeepSeek-V4.1-Flash`, etc. | ✅︎ | |
| `ErgoForCausalLM` | Ergo | `Amazon-FMR/Ergo-bf16`, etc. | ✅︎ | |
| `GlmMoeDsaForCausalLM` | GLM-5, GLM-5.3 | `nvidia/GLM-5.3-NVFP4`, etc. | [#69074](https://github.com/vllm-project/vllm/pull/69074) | |
| `Glm5NextForCausalLM`, `Glm5NextForConditionalGeneration` | GLM-5.3-Flash | `zai-org/GLM-5.3-Flash` | [#69074](https://github.com/vllm-project/vllm/pull/69074) | |
| `GptOssForCausalLM` | GPT-OSS | `openai/gpt-oss-20b`, `openai/gpt-oss-120b` | ✅︎ | ✅︎ |
| `InklingForCausalLM`, `InklingForConditionalGeneration` | Inkling | `thinkingmachines/Inkling-NVFP4` | ✅︎ | |
| `KimiK3ForConditionalGeneration` | Kimi-K3 | `moonshotai/Kimi-K3` | | |
| `MuseSparkForConditionalGeneration` | Muse Spark | `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`, etc. | ✅︎ | |
| `NemotronHForCausalLM` | Nemotron-H | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, etc. | ✅︎ | ✅︎ |
| `Qwen3ForCausalLM` | Qwen3 | `Qwen/Qwen3-0.6B`, etc. | ✅︎ | ✅︎ |
| `Qwen3MoeForCausalLM` | Qwen3-MoE | `Qwen/Qwen3-30B-A3B-FP8`, etc. | ✅︎ | ✅︎ |
| `Qwen3_5ForCausalLM`, `Qwen3_5ForConditionalGeneration`, `Qwen3_5MoeForCausalLM`, `Qwen3_5MoeForConditionalGeneration` | Qwen3.5, Qwen3.8 | `Qwen/Qwen3.8-27B`, `Inferact/Qwen3.8-2.4T-A95B-NVFP4`, etc. | ✅︎ | |

A draft-only update is supported: with draft-model speculative decoding (DFlash), the drafter can be reloaded alone.

The refit CI cases cover BF16, FP8 (per-block and dynamic), W4A16,
NVFP4A16 and MXFP4 checkpoints; see the case list for the rest.

### In Progress

| Architecture | Models | Status |
| ------------ | ------ | ------ |
| `Inkling2ForConditionalGeneration`, `Inkling2LoopForConditionalGeneration` | Inkling 2 | Reloads directly; no refit test has run yet |
| `MiniMaxM3SparseForCausalLM`, `MiniMaxM3SparseForConditionalGeneration` | MiniMax-M3 | Values match after a reload, but NVFP4 TRT-LLM experts reallocate two kernel constants on every reload: [#72546](https://github.com/vllm-project/vllm/pull/72546) |
| `Mistral5ForCausalLM`, `Mistral5ForConditionalGeneration` | Mistral 5 NemoChonk Nano | Reloads directly from disk. A weight transfer must send each MXFP8 `weight` and its `qscale_weight` in the same chunk, otherwise the update raises. Updates that leave out weights are not detected |

### Known Limitations

Family support assumes the quantization methods, kernels and parallel
layouts that family was validated with. Other combinations are expected to
work, except those below. Direct reload refuses configurations it knows it
cannot handle, with the reason: `direct_reload_refusal`, `_module_refusal` and
`record_checkpoint_layout` (pre-processed weights) in
[reload/direct.py](../../../vllm/model_executor/model_loader/reload/direct.py),
and for load plans `check_plannable` in
[reload/plan.py](../../../vllm/model_executor/model_loader/reload/plan.py).
Under `auto`, a refused configuration falls back to layerwise reload and logs
`Direct reload does not support <reason>: weight updates reload layerwise.`

| Area | Configuration | Behavior | Tracking |
| ---- | ------------- | -------- | -------- |
| Feature | Weight offloading: `--cpu-offload-gb`, prefetch offloading, or any `offload_backend` other than `auto` | **Falls back** under `auto`; **refused at startup** under `direct` | |
| Quantization | `--quantization torchao` | **Falls back** under `auto`; **refused at startup** under `direct` | |
| Feature | Speculative `draft_lm_head_quantization` | **Falls back** under `auto`; **refused at startup** under `direct` | |
| Quantization | [Online quantization](#online-quantization) of a high-precision checkpoint | **Falls back** under `auto`; under `direct`, quantizes on load for the schemes listed there, **refused at model load** for the rest (gpt-oss included) | [#71471](https://github.com/vllm-project/vllm/pull/71471), [#70901](https://github.com/vllm-project/vllm/pull/70901) |
| Quantization | `--quantization humming`, and INC checkpoints' 2, 3, 5, 6 and 7-bit layers on CUDA | **Falls back** under `auto`; **refused at model load** under `direct` | [#72626](https://github.com/vllm-project/vllm/pull/72626) |
| Feature | `--load-format ipc_cache` (weights already in runtime layout) | **Falls back** in both modes | |
| Kernel | Humming kernels chosen inside other quant methods, when Humming is installed: on Hopper INT4 MoE, NVFP4 and MXFP4 weight-only linear and MoE (gpt-oss MXFP4 MoE excepted), MXFP8, and INT4 linear that Machete cannot run; on every CUDA GPU W8A16 FP8, MXFP6, and NVFP4 W4A16 linear with `VLLM_BATCH_INVARIANT=1`; `--linear-backend humming` / `--moe-backend humming` | **Reload raises** in finish (e.g. `KeyError: 'weight_scale_inv'`) | [#72626](https://github.com/vllm-project/vllm/pull/72626) |
| Kernel | NVFP4 TRT-LLM MoE experts (MiniMax-M3, Step-5) | Values are correct, but two kernel constants (`_gemm1_*_unfolded`) are reallocated on every reload | [#72546](https://github.com/vllm-project/vllm/pull/72546) |
| Parallelism | EPLB, after a rebalance | **Incorrect after reload**, silently: experts are written to their cold-start slots | [#71474](https://github.com/vllm-project/vllm/pull/71474) |
| Parallelism | EPLB with DeepGEMM MegaMoE experts | **Incorrect after reload**, silently, as above | [#71474](https://github.com/vllm-project/vllm/pull/71474) (refuses it) |
| Load plan | A rank that reloads layerwise, EPLB, or online quantization | **Refused at engine init** by the NCCL engine with `use_load_plan`, [sharded](engines/sharded.md) (`sharded_rdt`, `sharded_nixl`), `nccl_m2n` and `sparse_disk` | |
| Load plan | A name whose loader does more than view and copy | Sent through `load_weights` for that name, still a direct reload; see [Load Plans](../../contributing/model/weight_reload.md#load-plans) | |
| Load plan | Models whose sparse-attention indexer's `wk` and `weights_proj` share one storage: DeepSeek-V3.2, GLM-5.x (GLM-5.3-Flash included), HY-V4, dots3 | **Reload raises** at finish (completeness check) | [#69074](https://github.com/vllm-project/vllm/pull/69074) |
| Load plan | Kimi-K3 | **Incorrect after reload**, intermittently: generations diverged after 1 of 3 planned reloads although every compared tensor matched a fresh start; under investigation | |
| Feature | FP8 KV cache whose checkpoint `k_scale`/`v_scale` change between updates, on FlashInfer and FlashInfer MLA (bmm scales), or FULL-graph decode with host-only scales | **Incorrect after reload:** kernels keep the cold-start scales | [#68032](https://github.com/vllm-project/vllm/pull/68032), [#69050](https://github.com/vllm-project/vllm/pull/69050), [#69051](https://github.com/vllm-project/vllm/pull/69051) (deferred fixes) |

### Model and Kernel Refusals

Some layers refuse weight updates themselves.

| Configuration | Platform | What happens |
| - | - | - |
| Specialized decode (`decode_backend=latency_specialized`) of Kimi-K3, Mistral Large 4 and Qwen3.5; `--kernel-config.monokernel` of Muse Spark | AMD | Error at startup with `--weight-transfer-config` |
| Qwen3.5 specialized decode | XPU | Error at startup with `--weight-transfer-config` |
| MiniMax-M3 `--kernel-config.monokernel` (mono and specialized decode) | AMD | Error at startup with `--weight-transfer-config`. The DSpark drafter kernels alone are not checked and start |
| DeepSeek-V4.1 specialized decode (`decode_backend=latency_specialized`) | NVIDIA | Error at startup with `--weight-transfer-config` |
| Mistral 5 specialized decode | NVIDIA | `reload_weights` works. Off with `--weight-transfer-config` or `--enable-sleep-mode`; an error at startup when requested |
| Muse Spark and its DSpark draft, specialized decode | NVIDIA | Starts; every reload raises in post-load processing |
| FlashInfer MoE-EP backends (`flashinfer_moe_ep_cutedsl`, `flashinfer_moe_ep_mega_deep_gemm`) | NVIDIA | Unsupported with `--weight-transfer-config` (an error at startup when requested); on SM107 a reload also raises |
| b12x NVFP4 MoE with CSF-compressed scales | NVIDIA | Reload raises |
| MoonEP all2all with unquantized MoE | NVIDIA | Reload raises |
| Step5 MegaMoE (`--moe-backend deep_gemm_mega_moe`) | NVIDIA | Reload raises |
| Conch W4A16 linear whose output width is not a multiple of 64 | NVIDIA | Reload raises; use `--linear-backend triton` |
| Qwen4Exp Engram pool (`peer_group_size`) | All | Error at startup with `--weight-transfer-config`; disk `reload_weights` raises |
| Qwen4Exp PLE disk offload | NVIDIA, XPU | Reload raises |

## Online Quantization

With `VLLM_RELOAD_MODE=direct`, the
[online quantization](../../features/quantization/online.md) schemes below quantize
each high-precision tensor as it is loaded, into the layout of the matching
pre-quantized checkpoint; the trainer keeps sending BF16 weights under their
checkpoint names.

```bash
VLLM_RELOAD_MODE=direct vllm serve Qwen/Qwen3-30B-A3B --quantization fp8_per_block
```

| `--quantization` | Linear layers | MoE layers |
| - | - | - |
| `fp8_per_tensor`, `fp8_per_block`, `fp8_per_channel`, `mxfp8` | Supported | Supported |
| `mxfp4` (`--quantization-config.moe mxfp4`) | Refused | Supported |
| `nvfp4_per_token` | Stay BF16 | Supported |

Every other online configuration is an error at model load under
`VLLM_RELOAD_MODE=direct`: `mxfp4` and `mxfp4_hadamard32` linear layers,
`nvfp4_weight_only`, `int8_per_channel_weight_only`, `lut_b_moe`, a quantized
lm_head, activation overrides, `hadamard_size`, re-quantization of
checkpoint-quantized layers, gpt-oss models, and `fp8_per_block` linear layers
whose tensor-parallel shards are not multiples of 128. Under `auto`, every
online configuration reloads layerwise.

With NVFP4, the w1 and w3 (gate and up) weights of an expert share one global
scale, so both must arrive in the same update (between one
`start_weight_update` and `finish_weight_update`), in either order. The first
of the two is the only tensor direct reload holds: it waits until the second
arrives, and an update that delivers only one of them fails at finish.
