# Direct Weight Reload

Direct reload updates a running model's weights in place, and is the default
(`VLLM_RELOAD_MODE=auto`) with runtime weight updates (`--weight-transfer-config`):
their weight-transfer updates and disk `reload_weights` calls reload directly.
Each update must cover the model's own checkpoint weights. Anything listed under
[Refused Configurations](#refused-configurations) reloads layerwise instead
(see [Layerwise (Re)loading](layerwise.md)) with a log saying why.
`VLLM_RELOAD_MODE=direct` enables direct reload also without
`--weight-transfer-config` (disk `reload_weights`) and raises an error for
those refusals; `VLLM_RELOAD_MODE=layerwise` turns it off.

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

When direct reload applies, the
[online quantization](../../features/quantization/online.md) schemes below quantize
each high-precision tensor as it is loaded, into the layout of the matching
pre-quantized checkpoint; the trainer keeps sending BF16 weights under their
checkpoint names.

```bash
vllm serve Qwen/Qwen3-30B-A3B --quantization fp8_per_block \
    --weight-transfer-config '{"backend": "nccl"}'
```

| `--quantization` | Linear layers | MoE layers |
| - | - | - |
| `fp8_per_tensor`, `fp8_per_block`, `fp8_per_channel`, `mxfp8` | Supported | Supported |
| `mxfp4` (`--quantization-config.moe mxfp4`) | No (layerwise) | Supported |
| `nvfp4_per_token` | Stay BF16 | Supported |

`fp8_per_tensor` quantizes each shard of a merged layer (QKV, gate/up) as it
arrives, then requantizes the layer to one scale, so its values differ slightly
from the online method's single quantization of the merged weight. MXFP4 MoE
layers pick their kernel as an MXFP4 checkpoint does, so their activation
format can differ from the online method's.

With NVFP4, the w1 and w3 (gate and up) weights of an expert share one global
scale, so both must arrive in the same update (between one
`start_weight_update` and `finish_weight_update`), in either order. The first
of the two is the only tensor direct reload holds: it waits until the second
arrives, and an update that delivers only one of them fails at finish.

## Refused Configurations

- Weight offloading, `torchao` quantization, and `draft_lm_head_quantization`.
- LoRA, in `auto` mode only.
- Online quantization, unless the config lets every online layer quantize on
  load: `--weight-transfer-config` set, schemes from the table above for
  `--quantization` or the `linear`/`moe` specs, no `targets`, activation
  override or `hadamard_size`,
  a text-only model, and for `fp8_per_block` MLP and attention widths that
  split into whole 128 blocks per TP shard (a draft is checked against its
  target's widths). Also layerwise: EPLB, online
  quantization composed with a pre-quantized checkpoint, and model classes
  that load some layers around their weight loaders (gpt-oss, OpenAI Privacy
  Filter, Step3, K2 Horizon, Nemotron-Parse, Muse Spark, Inkling and MiMo-V2
  MTP drafts). A model the check misses still starts when a layer is left
  online, and its first weight update fails; a load around a quantizing loader
  fails at startup, since the model would serve unquantized values. Start
  either with `VLLM_RELOAD_MODE=layerwise`. `VLLM_RELOAD_MODE=direct` decides
  per layer (the listed classes keep the online methods) and refuses online
  layers.
- Layers using Humming kernels.
- Pre-processed weights (weight cache), with a log even under
  `VLLM_RELOAD_MODE=direct`.

The NCCL weight transfer load plan (`use_load_plan`) and the `sharded_rdt`
weight transfer backend require direct reload and refuse online quantization.
