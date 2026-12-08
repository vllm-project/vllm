# Direct Weight Reload

Direct reload updates a running model's weights in place. It is the default
(`VLLM_RELOAD_MODE=auto`), with or without `--weight-transfer-config`:
weight-transfer updates and disk `reload_weights` calls both reload directly.
Each update must cover the model's own checkpoint weights. Anything listed
under [Refused Configurations](#refused-configurations) reloads layerwise
instead (see [Layerwise (Re)loading](layerwise.md)) with a log saying why.
`VLLM_RELOAD_MODE=direct` raises an error for those refusals instead, except
where noted; `VLLM_RELOAD_MODE=layerwise` turns direct reload off.

The [Support Matrix](#support-matrix) lists what is tested, refused and
known to fail. To make a model, layer, quant method or kernel reload-safe, see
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
refuses, the server refuses to start or the engine init fails.

## Support Matrix

Any model whose layers, quant methods and kernels follow the
[reload contract](../../contributing/model/weight_reload.md) reloads directly.
The models below are the ones tested; a model not listed is untested, not
unsupported. Check your own with the
[Weight Checker](weight_checker.md).

### Tested in CI

The refit test (`tests/model_executor/model_loader/test_reload_refit.py`)
cold-starts on checkpoint A with CUDA graphs, then reloads B and A through a
weight-update session. After each reload every tensor equals a fresh start,
no tensor moved, and outputs match. Runs on B200.

| Model | Checkpoint | Parallelism | Notes | Runs |
| - | - | - | - | - |
| Qwen3-0.6B | BF16 | 1 GPU | | nightly |
| Qwen3-0.6B | FP8 block | 1 GPU | | per PR |
| Qwen3-0.6B | W4A16 (INT4, group 128) | 1 GPU | | nightly |
| DeepSeek-V3 (small debug config) | FP8 | 1 GPU | | per PR |
| DeepSeek-V3 (small debug config) | FP8 | TP2; TP2+EP; TP2+EP+EPLB; DP2+EP | EPLB: redundant experts, no rebalance | nightly |
| DeepSeek-V3 (small debug config) | BF16, NVFP4A16 | 1 GPU | | nightly |
| gpt-oss-20b | MXFP4 | 1 GPU | TRT-LLM MoE; also inside level 2 sleep | per PR |
| Nemotron-3-Nano-4B (Nemotron-H) | BF16 | 1 GPU | | per PR |
| Qwen3-30B-A3B | FP8 block | TP2+EP | | nightly |

Narrower checks, which compare tensor addresses rather than values:

| Model | Checkpoint | Check | Runs |
| - | - | - | - |
| Qwen3-30B-A3B | NVFP4 | Same-weight `reload_weights`, FlashInfer CuteDSL MoE (SM100) | per PR |
| Qwen3-4B + DFlash draft | BF16 | Draft-only weight update, direct and layerwise | per PR (NVIDIA and AMD) |

Per kernel, `test_direct_reload_keeps_kernel_tensor_addresses` in
`tests/quantization/test_keep_param_objects.py` reloads one layer and checks
addresses and values against a fresh start: MXFP4 MoE (TRT-LLM, Marlin),
NVFP4 MoE (CuteDSL, TRT-LLM, CUTLASS), FP8 MoE (static: CUTLASS, TRT-LLM;
block: TRT-LLM), W4A16 (Marlin, MoE and linear), INT8 W8A8 with zero points
(CUTLASS, Triton) and W4A8-FP8 (CUTLASS, SM90).

### Validated on Full Checkpoints

Not in CI. Checked by hand in November and December 2026 with the refit
test's checks: a same-weight and a different-weight full update into a
sleeping engine over packed NCCL, every tensor bit-equal to a fresh start, no
address moved. Parallelism is listed where it was recorded.

| Model | Checkpoint | Parallelism |
| - | - | - |
| GLM-5.3 | NVFP4 | TP4+EP |
| GLM-5.3-Flash | FP8 | not recorded |
| Inkling | NVFP4 | TP8+EP |
| Kimi-K3 | MXFP4 | TP16+EP |
| DeepSeek-V3.2 | FP8, NVFP4 | not recorded |
| Qwen3.8 | NVFP4 | TP16+EP |

For Kimi-K3 and Qwen3.8, reload peak memory was slightly above the test's
bound (one chunk plus twice the largest transformed parameter).

### Refused Configurations

Under `auto`, these reload layerwise and log
`Direct reload does not support <reason>: weight updates reload layerwise.`

| Configuration | `auto` | `direct` |
| - | - | - |
| Weight offloading: `--cpu-offload-gb`, prefetch offloading, or any `offload_backend` other than `auto` | Layerwise | Error at startup |
| `--quantization torchao` | Layerwise | Error at startup |
| Speculative `draft_lm_head_quantization` | Layerwise | Error at startup |
| LoRA | Layerwise | Not refused, not tested |
| [Online quantization](#online-quantization) of a high-precision checkpoint | Layerwise | Quantizes on load for the schemes in that table; error at model load for the rest |
| Humming quant methods: `--quantization humming`, and INC checkpoints' 2, 3, 5, 6 and 7-bit layers on CUDA | Layerwise | Error at model load |
| `--load-format ipc_cache` (weights already in runtime layout) | Layerwise | Layerwise, with the same log |

Load plans need direct reload: the NCCL backend with `use_load_plan`, and the
[sharded RDT](engines/sharded_rdt.md), `nccl_m2n` and `sparse_disk` backends
fail at engine init on every configuration above that reloads layerwise, and
also on EPLB and online quantization.

### Known Issues

Not refused on main, and wrong or failing.

| Configuration | Platform | What happens |
| - | - | - |
| Humming kernels picked by kernel selection, when Humming is installed. On Hopper (SM90), where Humming outranks Marlin: INT4 MoE, NVFP4 and MXFP4 weight-only linear and MoE (gpt-oss MXFP4 MoE excepted), MXFP8 linear and MoE, and INT4 linear that Machete cannot run. On every CUDA GPU: W8A16 FP8, MXFP6, and NVFP4 W4A16 linear with `VLLM_BATCH_INVARIANT=1`. Also `--linear-backend humming` / `--moe-backend humming` | NVIDIA | Post-load processing retires checkpoint parameters it reads again when it reruns: the reload fails in `finish` |
| EPLB, after a rebalance | All | Loaders map experts through the cold-start placement, not EPLB's current one: moved experts get the wrong weights, silently |
| Muse Spark with MegaMoE experts (`--moe-backend deep_gemm_mega_moe`) | NVIDIA | Expert repacking runs once and drops or rebinds the checkpoint tensors: the reload fails or the kernels keep reading the old experts |

### Model and Kernel Refusals

Some layers refuse weight updates themselves.

| Configuration | Platform | What happens |
| - | - | - |
| Specialized decode (`decode_backend=latency_specialized`) of Kimi-K3, Mistral Large 4 and Qwen3.5; `--kernel-config.monokernel` of Muse Spark | AMD; Qwen3.5 on XPU | Error at startup with `--weight-transfer-config` |
| MiniMax-M3 `--kernel-config.monokernel` (mono and specialized decode) | AMD | Decode kernels refused with `--weight-transfer-config`: error at startup, unless only the DSpark drafter kernels are selected and supported, which start without a check |
| DeepSeek-V4.1 specialized decode (`decode_backend=latency_specialized`) | NVIDIA | Error at startup with `--weight-transfer-config` |
| Muse Spark and its DSpark draft, specialized decode | NVIDIA | Starts; every reload raises in post-load processing |
| FlashInfer MoE-EP backends (`flashinfer_moe_ep_cutedsl`, `flashinfer_moe_ep_mega_deep_gemm`) | NVIDIA | Unsupported with `--weight-transfer-config` (an error at startup when requested); on SM107 a reload also raises |
| b12x NVFP4 MoE with CSF-compressed scales | NVIDIA | Reload raises |
| MoonEP all2all with unquantized MoE | NVIDIA | Reload raises |
| Step5 MegaMoE (`--moe-backend deep_gemm_mega_moe`) | NVIDIA | Reload raises |
| Qwen4Exp Engram pool (`peer_group_size`) | All | Error at startup with `--weight-transfer-config`; disk `reload_weights` raises |
| Qwen4Exp Engram disk offload | NVIDIA, XPU | Reload raises |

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
