# Direct Weight Reload

Direct reload updates a running model's weights in place. It is the default
(`VLLM_RELOAD_MODE=auto`), with or without `--weight-transfer-config`:
weight-transfer updates and disk `reload_weights` calls both reload directly.
Each update must cover the model's own checkpoint weights. Anything listed
under [Refused Configurations](#refused-configurations) reloads layerwise
instead (see [Layerwise (Re)loading](layerwise.md)) with a log saying why.
`VLLM_RELOAD_MODE=direct` raises an error for those refusals instead, except
where noted; `VLLM_RELOAD_MODE=layerwise` turns direct reload off.

To make a model, layer, quant method or kernel reload-safe, see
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

The [sharded RDT](engines/sharded_rdt.md) backend requires direct
reload: it writes each worker's slices straight into the tensors the load plan
names. With `VLLM_RELOAD_MODE=layerwise`, or a configuration direct reload
refuses, the server refuses to start.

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

With NVFP4, the w1 and w3 (gate and up) weights of an expert share one global
scale, so both must arrive in the same update (between one
`start_weight_update` and `finish_weight_update`), in either order. The first
of the two is the only tensor direct reload holds: it waits until the second
arrives, and an update that delivers only one of them fails at finish.

## Refused Configurations

- Weight offloading, `torchao` quantization, and `draft_lm_head_quantization`.
- LoRA, in `auto` mode only.
- Online quantization. With `VLLM_RELOAD_MODE=direct` the schemes in the table
  above reload directly, except `mxfp4` and `mxfp4_hadamard32` linear layers,
  `int8_per_channel_weight_only`, `lut_b_moe`, a quantized lm_head, activation
  overrides, `hadamard_size`, re-quantization of checkpoint-quantized layers,
  gpt-oss models, and `fp8_per_block` linear layers whose tensor-parallel
  shards are not multiples of 128.
- Layers using Humming kernels.
- Pre-processed weights (weight cache), with a log even under
  `VLLM_RELOAD_MODE=direct`.

The NCCL weight transfer load plan (`use_load_plan`) and the `sharded_rdt`
weight transfer backend require direct reload and refuse online quantization.
