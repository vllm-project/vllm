# Online Quantization

Online quantization lets you take a BF16/FP16 model and quantize its Linear
and MoE weights, and optionally its lm_head, to lower precision (such as FP8)
at load time, without needing a pre-quantized checkpoint or calibration data.
Weights are converted during model loading and activations are dynamically
scaled during each forward pass.

## Quick Start

Pass a scheme name to the `quantization` parameter:

```python
from vllm import LLM

# Per-tensor FP8 quantization (one scale per weight tensor)
llm = LLM("meta-llama/Llama-3.1-8B", quantization="fp8_per_tensor")

# Per-block FP8 quantization (128x128 block scaling for weights and 1x128 block scaling for activations)
llm = LLM("meta-llama/Llama-3.1-8B", quantization="fp8_per_block")

# MXFP8 quantization for weights and activations
llm = LLM("meta-llama/Llama-3.1-8B", quantization="mxfp8")

# MXFP4 weight; activation quantization depends on the `linear_backend` picked
llm = LLM("meta-llama/Llama-3.1-8B", quantization="mxfp4")

# MXFP4 MOE-only weight and activation quantization
llm = LLM(
    "Qwen/Qwen3.5-35B-A3B",
    quantization="mxfp4",
    quantization_config={"linear": {"activation": None, "weight": None}}
)
```

Or with the CLI:

```bash
vllm serve meta-llama/Llama-3.1-8B --quantization fp8_per_tensor
vllm serve meta-llama/Llama-3.1-8B --quantization fp8_per_block
vllm serve meta-llama/Llama-3.1-8B --quantization mxfp8
vllm serve meta-llama/Llama-3.1-8B --quantization mxfp4
vllm serve meta-llama/Llama-3.1-8B --quantization nvfp4_weight_only
vllm serve meta-llama/Llama-3.1-8B --quantization nvfp4_per_token

vllm serve Qwen/Qwen3.5-35B-A3B --quantization mxfp4 \
    --quantization-config '{"linear":{"activation":null,"weight":null}}'

vllm serve Qwen/Qwen3.6-35B-A3B --quantization lut_b_moe
```

!!! note
    `--cpu-offload-gb` does not offload the weights that online quantization
    creates: they stay in GPU memory. Only layers that are not quantized online
    are offloaded. When `--cpu-offload-gb` offloads the MoE experts
    (`--cpu-offload-params` empty or matching them), `nvfp4_per_token` and
    `nvfp4_per_token_moe` stage the full-precision experts on the CPU and move
    them to the GPU one expert at a time to quantize them.

## Supported Schemes

| Scheme | Weight recipe | Activation recipe | Notes |
| ------ | ------------- | ------------------ | ----- |
| `fp8_per_tensor` | fp8_e4m3 data, fp32 per-tensor scale | fp8_e4m3 data, fp32 per-tensor scale | On some GPUs (Ada, Hopper) linear activations use per-token scaling for better performance |
| `fp8_per_block` | fp8_e4m3 data, fp32 per-128x128-block scale | fp8_e4m3 data, fp32 per-1x128-block scale | |
| `mxfp8` | fp8_e4m3 data, e8m0 per-1x32-block scale | fp8_e4m3 data, e8m0 per-1x32-block scale | Requires SM 100+ (Blackwell or newer) for w8a8, other GPUs use a w8a16 fallback |
| `mxfp4` | fp4_e2m1 data, e8m0 per-1x32-block scale ([OCP MX specs](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)) | - linear: fp4_e2m1 data, e8m0 per-1x32-block scale in some backends, or BF16. <br> - MOE: fp4_e2m1 data, e8m0 per-1x32-block scale. | Linear MXFP4 backend is auto-selected per platform, not enforcing activation dtype. Some use BF16 activation. Use `--linear-backend` to pin one (e.g. `--linear-backend flashinfer`). |
| `lut_b_moe` | MoE only: 3-bit indices into an E4M3 codebook per 8x64 tile, with an e8m0 scale per 1x32 block | MoE only: fp8_e4m3 data, e8m0 per-1x32-block scale | Native on Rubin (SM 10.7) via the tensor core LUT decode. Other GPUs emulate the same numerics for accuracy checks with dequantized weights. Dense layers stay unquantized. |
| `mxfp4_hadamard32` | `mxfp4`, with the weight rotated along its input dimension by a 32-wide block Hadamard matrix before quantization | `mxfp4`, with activations rotated by the same matrix before quantization | Linear only. The rotation is orthogonal, so the GEMM is unchanged up to quantization error, which it shrinks by spreading outliers across each 32-element block. The activation rotation runs in PyTorch before the selected MXFP4 linear backend. |
| `nvfp4_per_token` | fp4_e2m1 data, fp8_e4m3 per-1x16-block scale, fp32 global scale per weight matrix (per expert for MoE) | fp4_e2m1 data, fp8_e4m3 per-1x16-block scale, dynamic fp32 global scale per token (per routed row at the MoE FC2) | Native on Blackwell (MoE: SM 10.x only). Elsewhere linear layers are emulated, which is slow; MoE layers are emulated on ROCm and raise an error on other GPUs. Linear layers do not support `VLLM_BATCH_INVARIANT=1` on Blackwell. Pin the linear backend with `--kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a4":"flashinfer_cutlass"}}'`. |
| `nvfp4_per_token_moe` | `nvfp4_per_token` | `nvfp4_per_token` | MoE only; dense layers stay unquantized. Use it on ROCm to avoid the emulated linear layers, or with `VLLM_BATCH_INVARIANT=1`. |
| `nvfp4_weight_only` | fp4_e2m1 data, fp8_e4m3 per-1x16-block scale, fp32 per-tensor global scale | None (activations stay in the model dtype) | Linear only; MoE stays unquantized. The W4A16 linear backend is auto-selected per platform (e.g. FlashInfer CuTe-DSL on SM 10.0/10.3, Marlin on SM 12.x); pin one with `--kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a16":"marlin"}}'`. Also accepted as `quantization` in `--speculative-config` to quantize a BF16 drafter at load time. |

## ROCm Gemma 4 GELU + FP8 fusion

On ROCm, Gemma 4 MLPs can fuse tanh-GELU × Mul with dynamic per-token FP8 activation quantization for `down_proj` when using per-channel FP8 weight scales. The optimized path requires BF16 inputs, AITER, and a compatible per-token consumer. Enable the activation and quantization custom ops explicitly:

```bash
VLLM_ROCM_USE_AITER=1 vllm serve google/gemma-4-E4B \
    --quantization fp8_per_channel \
    --compilation-config '{"custom_ops":["none","+gelu_and_mul","+quant_fp8"]}'
```

The AITER FP8-linear defaults already enable `+quant_fp8`, but `+gelu_and_mul` remains opt-in. Unsupported activation or consumer combinations use the unfused path.

## RL Weight Updates with Direct Reload

Online-quantized models accept in-place weight updates (`reload_weights`, RL
weight sync): the trainer sends BF16 weights under their checkpoint names.
With the `VLLM_RELOAD_MODE` environment variable set to `direct`, each tensor
is quantized as it is loaded;
`fp8_per_tensor`, `fp8_per_block`, `fp8_per_channel` and `mxfp8` are supported
on linear and MoE layers, and `mxfp4` (`--quantization-config.moe mxfp4`)
and `nvfp4_per_token_moe` on MoE layers. See
[Direct Weight Reload](../../training/weight_updates/direct_reload.md#online-quantization)
for the refused schemes and the NVFP4 delivery rule.

## Advanced Configuration

For fine-grained control, use a `quantization_config` dictionary.

!!! info
    For an unquantized checkpoint, a `quantization_config` that quantizes weights
    (in `linear`, `moe`, `lm_head` or `targets`) selects online quantization without
    `--quantization online`. One that quantizes no weights (only activations or
    `ignore`) is rejected.

### Schema

```yaml
quantization_config:
  linear:
    weight: <name>      # see QUANT_KEY_NAMES in vllm/config/quantization.py
    activation: <name>
    hadamard_size: 32   # optional power of two, so far mxfp4 only: see `mxfp4_hadamard32`
  moe:
    weight: <name>
    activation: <name>
  lm_head:              # see "Quantizing the lm_head"
    weight: <name>
    activation: <name>
  draft_lm_head:        # the speculative-decoding drafter's copy of the lm_head
    weight: <name>
    activation: <name>
  ignore: [<layer-name-or-regex-or-fnmatch-pattern>, ...]
```

The spec fields (`linear`, `moe`, `lm_head` and `draft_lm_head`) accept a
full `{weight, activation}` dict, or a bare string. A string resolves first
against the `--quantization` shorthands (taking the matching layer-kind slot,
`linear` for the lm_head fields), then against `QUANT_KEY_NAMES` as a weight
name. Unset fields fall back to the `--quantization` shorthand's
defaults, or for already-quantized checkpoints to whatever the checkpoint
declares. An explicitly configured `activation: null` is not the same as an
omitted activation: it requests unquantized (BF16) activations instead of the
method's default.

On XPU, FP8 scaled-mm linear layers (both non-block and block) use W8A8 on Xe3p (native FP8) and default to W8A16 elsewhere; on XPUs without native FP8, setting `--linear-backend xpu` forces W8A8 and `--linear-backend xpu_woq` explicitly selects weight-only quantization (W8A16). Setting `--linear-backend torch` also forces W8A8 but runs the GEMM through `torch._scaled_mm` instead of the custom XPU kernel.

The CLI accepts the same shape as JSON or as dotted keys:

```bash
vllm serve <model> --quantization-config '{"moe":{"activation":"mxfp8"}}'
vllm serve <model> --quantization-config.moe.activation mxfp8
```

### Activation overrides

`quantization_config` lets you select an activation format independently of
the weight format. For online quantization, it can be used to override the
default activation quantization of MXFP4 layers. Online MXFP8 MoE layers accept
only `"activation": "mxfp8"`, their default, and online NVFP4 linear layers
`"nvfp4_per_token"` or `null`; other online weight formats reject an activation
override.

For example, to enable MXFP4 MoE weights along MXFP8 activations:

```bash
vllm serve Qwen/Qwen3.5-35B-A3B --quantization online \
    --quantization-config '{"moe":{"weight":"mxfp4","activation":"mxfp8"}}'
```

For pre-quantized models, the supported activation overrides are specific to each
weight quantization type; today this is for example available for MXFP4
MoE checkpoints where you can opt into e.g. FP8 activations:

```bash
vllm serve openai/gpt-oss-20b --quantization-config.moe.activation mxfp8
```

On ROCm gfx950, the AITER MegaMoE experts of DeepSeek-V4 and V4.1
(`--moe-backend aiter_mega_moe`) run MXFP8 activations by default; `mxfp4`
selects MXFP4 activations (A4W4) for the target model, and other values are
rejected at startup. A speculative draft (MTP or DSpark) keeps MXFP8:

```bash
vllm serve <deepseek-v4.1-model> --moe-backend aiter_mega_moe \
    --quantization-config.moe.activation mxfp4
```

Combine with `--moe-backend` to pin a specific kernel family.

For MXFP4 linear layers on RDNA3/RDNA3.5 (gfx11), `int8_per_group_32` selects
the W4A8 int8-dot GEMV for decode (batches of up to 8 tokens); larger batches
run weight-only. On W4A4 checkpoints this replaces the MXFP4 activation
quantization:

```bash
vllm serve <mxfp4-model> --quantization-config.linear.activation int8_per_group_32
```

For NVFP4 checkpoints, `null` runs W4A4 linear layers weight-only, and
`nvfp4_per_token` replaces their static activation scales with per-token ones:

```bash
vllm serve <nvfp4-model> --quantization-config '{"linear":{"activation":null}}'
vllm serve <nvfp4-model> --quantization-config.linear.activation nvfp4_per_token
```

Likewise, for int4 (GPTQ, AWQ, compressed-tensors WNA16) MoE checkpoints on
RDNA3/RDNA3.5 (gfx11), `int8_per_group_32` selects the `rdna3_int4_int8` MoE
backend, which decodes batches of up to 64 tokens with int8 activations;
larger batches run the Triton WNA16 kernels with 16-bit activations:

```bash
vllm serve <int4-moe-model> --quantization-config.moe.activation int8_per_group_32
```

### Re-quantizing layers to a different precision

An online target can re-quantize a checkpoint-quantized (prequantized) layer at load time.

vLLM uses the checkpoint method to load and dequantize the checkpoint weight, and then applies the online quantization method. This requires the checkpoint
method to implement weight dequantization, unsupported source and target
combinations raise an error.

Currently supported combinations are:

| Checkpoint layer | Online target | Requirements |
| ---------------- | ------------- | ------------ |
| Serialized ModelOpt MXFP8 linear | any online linear method | Target-specific hardware requirements |
| Serialized ModelOpt NVFP4 linear | any online linear method | Target-specific hardware requirements |
| Serialized compressed-tensors NVFP4 MoE | any online MoE method | Target-specific hardware requirements |
| Serialized ModelOpt NVFP4 MoE | any online MoE method | Target-specific hardware requirements |
| Serialized Quark NVFP4 MoE | any online MoE method | Target-specific hardware requirements |
| Serialized FP8 MoE with dynamic activation quantization (`fp8`, compressed-tensors, Quark; per-tensor, per-channel or block weight scales) | any online MoE method | Target-specific hardware requirements |
| Serialized MXFP4 MoE (`mxfp4` such as DeepSeek-V4.1-Flash or Kimi-K3, and compressed-tensors W4A8 MXFP4; not GPT-OSS) | any online MoE method | Target-specific hardware requirements |

For example, serialized ModelOpt MXFP8 linears can be converted to
per-channel-weight/per-token-activation FP8 at load time:

```bash
vllm serve MiniMaxAI/MiniMax-M3-MXFP8 \
  --linear-backend auto \
  --quantization-config.linear fp8_per_channel
```

Similarly, for example, NVFP4 MoE checkpoints can be re-quantized to any online MoE method,
for example compressed-tensors NVFP4 experts to online MXFP4:

```bash
vllm serve RedHatAI/Qwen3-30B-A3B-NVFP4 \
  --quantization-config '{"targets":{"*mlp.experts*":"mxfp4"}}'
```

For ModelOpt NVFP4 checkpoints, `--quantization mxfp4` retains the checkpoint
loader and, by default, converts eligible linear and MoE layers, including
attention projections and router gates. Use `targets` to select specific layers
instead, for example:

```bash
vllm serve ricursiveAI/Ripple-65B-Preview-NVFP4 \
  --quantization mxfp4 --quantization-config '{"targets":{"*mlp*":"mxfp4"}}'
```

Unconverted checkpoint-quantized layers require native support for their
checkpoint format. NVFP4-to-MXFP4 conversion can reduce accuracy; validate it
per model or consider MXFP8 for dense and attention linears.

For MoE experts stored with power-of-two (E8M0) scales, such as MXFP4, `fp8_per_block`
uses power-of-two block scales. MXFP4 converts exactly when its scales within each
128×128 block span at most 2^14 and the block's largest value is at least 1e-4.

The MoE weight `int4_per_group_32` (ROCm only) quantizes routed experts to
symmetric int4 with one scale per 32 input channels and BF16 activations. It
runs on AITER's a16wi4 kernels on gfx942 with `VLLM_ROCM_USE_AITER=1`, and on
Triton otherwise:

```bash
VLLM_ROCM_USE_AITER=1 vllm serve mistralai/Mistral-Large-4-1T-A52B \
  --tensor-parallel-size 4 --quantization-config.moe.weight int4_per_group_32
```

!!! info

    Re-quantization is available for both linear and MoE layers.

    Checkpoint-exclusion policy is not enforced by online quantization/re-quantization. Only exclusion through `--quantization-config.targets`/`--quantization-config.ignore` is enforced. 

### Online quantization on unquantized layers from partially-quantized checkpoints

Online quantization can be used on already quantized checkpoints independently of their original `quant_method` (`modelopt`, `compressed-tensors`, `quark`, etc.), for layers that are left unquantized in the original checkpoint.

The checkpoint `quant_method` remains responsible for its quantized layers, while the selected unquantized layers use the requested online method.

For example:

```bash
vllm serve amd/Qwen3.5-35B-A3B-MXFP4 \
  --quantization-config.linear mxfp8
```

adds MXFP8 quantization to the dense linear layers of a Quark checkpoint where only MOE experts are quantized.

Online quantization targets can also select specific layers left unquantized in an otherwise quantized checkpoint. For example, the Muse Spark Open ModelOpt NVFP4 checkpoint retains BF16 routed experts in layers 0 and 61. The following command quantizes those experts to NVFP4 at load time using per-token activation scales:

```bash
vllm serve meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
  --quantization-config '{"targets":{"*layers.0.feed_forward.experts*":"nvfp4_per_token","*layers.61.feed_forward.experts*":"nvfp4_per_token"}}'
```

This example requires a supported Blackwell GPU and the FlashInfer TRT-LLM backend. Targets must match only the BF16 experts; re-quantizing Muse Spark's existing NVFP4 experts is not supported.

Similarly, the Quark MXFP4 checkpoint of Muse Spark Open keeps the routed experts of layers 0 and 61 in BF16. On ROCm, this rounds them to OCP MXFP4 at load, so every MoE layer runs the same AITER W4A4 experts (an opt-in numerics change):

```bash
vllm serve amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
  --quantization-config '{"targets":{"*layers.0.feed_forward.experts*":"mxfp4","*layers.61.feed_forward.experts*":"mxfp4"}}'
```

!!! info
    `quantization_config.ignore` is an online-only exclusion: the original `quant_method` relies solely on its own ignore implementation and on the ignored layers specified in `config.json`.

### Quantizing the lm_head

The lm_head (`ParallelLMHead`) is neither a linear nor an MoE layer, but online
quantization can quantize an fp16/bf16 lm_head at load time. Decode reads the
whole lm_head every step, so on bandwidth-bound GPUs a full-precision head can
be one of the largest per-token costs, even when the checkpoint quantizes every
other linear layer.

Set `lm_head` to quantize every lm_head of the model, or use a
[`targets`](#fine-grained-per-layer-quantization-schemes) pattern that contains
its module name. `linear` and broad patterns such as `"re:.*"` do not select it.
Patterns match the full layer name: `"lm_head"` selects only a top-level head,
`"re:.*lm_head$"` also a nested one such as `language_model.lm_head` in
multimodal wrappers. Both accept these values:

| Value | Recipe | Notes |
| ----- | ------ | ----- |
| `{"weight": "fp8_per_channel_static", "activation": null}` | fp8_e4m3 data, per-output-channel scale, BF16 activations | `"fp8_per_channel"` (W8A8) is also accepted; other FP8 schemes are not. CUDA and XPU only, use `"fp8_per_channel"` on ROCm. |
| `"nvfp4_weight_only"` | NVFP4 data, BF16 activations | Runs on the platform's W4A16 linear kernel. `"nvfp4_per_token"` (W4A4) is also accepted. |
| `{"weight": "int4_per_group_32_asym"}` | uint4 data, one scale and zero point per 32 input channels, BF16 activations | lm_head only. Weight-only: `"activation"` may be omitted or `null`. Runs on the platform's mixed-precision (W4A16) linear kernel, e.g. `RDNAHybridW4A16LinearKernel` on gfx11/gfx12. |
| `{"weight": "int8_per_channel_static"}` | int8 data, per-output-channel scale, BF16 activations | lm_head only, weight-only like `int4_per_group_32_asym`. Twice its bytes, with logits much closer to the BF16 lm_head. Runs on the platform's mixed-precision (W8A16) linear kernel, e.g. `RDNAW8A16LinearKernel` on gfx11/gfx12. |
| `{"weight": "int8_per_group_32"}` | int8 data, one scale per 32 input channels, BF16 activations | lm_head only, weight-only. Closer to the BF16 lm_head than `int8_per_channel_static`, for 1/16 more bytes. Same kernels. |

```bash
# Quark int4 checkpoint whose lm_head (language_model.lm_head) is left in bf16
vllm serve amd/Qwen3.6-35B-A3B-Quark-UINT4-G128 \
    --quantization-config.lm_head int4_per_group_32_asym
```

- The checkpoint must leave the lm_head unquantized: online re-quantization of
  a checkpoint-quantized lm_head raises `NotImplementedError`.
- `targets` is mutually exclusive with `linear`, `moe` and `lm_head`; to also
  quantize the linear layers, add patterns for them to `targets`.
- Models and drafters that read `lm_head.weight` directly (Gemma4 MTP,
  DiffusionGemma, K2Horizon, DSpine, Inkling2 DSpark) or are converted to
  sequence classification raise an error.
- Models that build their lm_head without the quantization config (e.g.
  DeepSeek-V4, gpt-oss, Qwen3-Next) keep it unquantized; a warning reports it
  unless speculative decoding or pipeline parallelism is enabled.
- Speculative-decoding drafters that share the target's lm_head (most MTP,
  EAGLE, DSpark and DFlash drafters) use the quantized head. MTP drafters that
  build their own lm_head quantize it with the same value; other drafters keep
  their own lm_head unquantized.

!!! warning
    An lm_head tied to the input embeddings (e.g. small Qwen3 and Gemma models)
    keeps the embeddings' fp16/bf16 weight and adds the lm_head-only
    (`int4_per_group_32_asym`, `int8_per_channel_static` or `int8_per_group_32`)
    copy next to it. It reduces the weight bytes read per decode step, but
    increases memory instead of saving it; the extra size is logged at load.
    The other online methods reject a tied lm_head.

    A tied `int4_per_group_32_asym` lm_head is not updated by in-place weight
    reloading (`reload_weights`, RL weight sync): the head keeps the copy
    quantized at load while the embeddings take the new weights. Do not use it
    with weight updates.

#### Quantizing the drafter's lm_head

`draft_lm_head` gives a speculative-decoding drafter that shares the target's
lm_head (EAGLE, MTP and DeepSeek-V4/V4.1 DSpark, with Model Runner V2) a
quantized copy of it. The target keeps and verifies with its own head, so
outputs are unchanged; only the acceptance length can move. It accepts the same
values as `lm_head`, but copies an unquantized target lm_head, so it cannot be
combined with `lm_head`:

```bash
vllm serve Qwen/Qwen3.6-27B \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
    --quantization-config.draft_lm_head nvfp4_weight_only
```

The copy costs about one byte (FP8) or 0.56 bytes (NVFP4) per lm_head weight,
e.g. 0.6 or 0.35 GiB for a 248k x 2560 head. It counts as model weights, so
leave room for it with `--kv-cache-memory-bytes`. `draft_lm_head` sets
`draft_lm_head_quantization` in `--speculative-config`, which also takes
`"fp8"` for `fp8_per_channel` and `"nvfp4"` for `nvfp4_weight_only`; set only
one of them.

For draft heads, `int8` is shorthand for `int8_per_channel_static`. The registered
`online` configuration selects the implementation through `for_draft_lm_head`,
independently of the target checkpoint format. On CUDA devices without FP8
GEMMs, the default per-channel FP8 draft head uses weight-only W8A16.
An explicit activation setting takes precedence.

### Separate Schemes for Dense and MoE Layers

You can apply different quantization schemes to dense linear layers and MoE expert layers via the `linear` and `moe` fields. Each accepts either a full spec dict, or a bare string naming an online shorthand (e.g. `"fp8_per_block"`) or weight format (e.g. `"fp8_per_block_static"`); fields not set fall back to the shorthand defaults.

```python
from vllm import LLM

# Linear: per-block FP8; MoE: per-tensor FP8 (inherited from the shorthand)
llm = LLM(
    "ibm-granite/granite-3.0-1b-a400m-base",
    quantization="fp8_per_tensor",
    quantization_config={
        "linear": "fp8_per_block",
    },
)
```

Or,

```python
from vllm import LLM

# Linear: per-tensor FP8 (inherited); MoE: per-block FP8
llm = LLM(
    "ibm-granite/granite-3.0-1b-a400m-base",
    quantization="fp8_per_tensor",
    quantization_config={
        "moe": "fp8_per_block",
    },
)
```

### Excluding Layers from Quantization

Use the `ignore` parameter to skip specific layers. It accepts exact layer names, regex patterns (prefixed with `re:`), and patterns understood by [`fnmatch.fnmatch`](https://docs.python.org/3/library/fnmatch.html#fnmatch.fnmatch):

```python
from vllm import LLM

llm = LLM(
    "ibm-granite/granite-3.0-1b-a400m-base",
    quantization="fp8_per_tensor",
    quantization_config={
        "ignore": [
            # exact layer name
            "model.layers.1.self_attn.o_proj",
            # regex: skip all QKV projections
            "re:.*[qkv]_proj",
            # fnmatch: skip all MoE experts
            "*mlp.experts*",
        ],
    },
)
```

!!! note
    For fused layers (e.g., `qkv_proj` which fuses `q_proj`, `k_proj`, `v_proj`), patterns may match the fused name directly or all of its unfused shard names.

### Fine-Grained Per-Layer Quantization Schemes

Use the `targets` parameter to apply different online shorthands to different layers, instead of one scheme applied everywhere via `linear`/`moe`. Keys are exact layer names, regex patterns (prefixed with `re:`), or patterns understood by [`fnmatch.fnmatch`](https://docs.python.org/3/library/fnmatch.html#fnmatch.fnmatch); values are shorthand names (`fp8_per_tensor`, `fp8_per_block`, `fp8_per_channel`, `mxfp8`, `mxfp4`, `mxfp4_hadamard32`, `int8_per_channel_weight_only`, `nvfp4_per_token`, `nvfp4_per_token_moe`, `nvfp4_weight_only`) or a `{weight, activation}` spec, which allows overriding the activation quantization of a single layer.

Example:

```python
from vllm import LLM

llm = LLM(
    "Qwen/Qwen3.5-35B-A3B",
    quantization="online",
    quantization_config={
        "targets": {
            # exact layer name
            "model.layers.0.self_attn.o_proj": "fp8_per_tensor",
            # regex: quantize all QKV projections
            r"re:.*self_attn\.qkv_proj.*": "mxfp8",
            # fnmatch: quantize all MoE experts
            "*mlp.experts*": "mxfp4",
            # spec form: MXFP4 experts with BF16 (unquantized) activations
            "*shared_expert*": {"weight": "mxfp4", "activation": None},
        },
    },
)
```

Or with the CLI:

```bash
vllm serve Qwen/Qwen3.5-35B-A3B \
  --quantization online \
  --quantization-config '{"targets":{"model.layers.0.self_attn.o_proj":"fp8_per_tensor","re:.*self_attn\\.qkv_proj.*":"mxfp8","*mlp.experts*":"mxfp4"}}'
```

!!! info

    - `targets` is mutually exclusive with online `linear`, `moe` and `lm_head`: set one or the other, not both.
    - A layer that matches no `targets` pattern is left unchanged from its checkpoint dtype.
    - A layer name may not match both `targets` and `ignore`, raising an error.
    - A layer may not match more than one `targets` pattern, raising an error.
    - A `targets` pattern that matches no layer has no effect, and a warning
      lists it after the model is built. The check is skipped with pipeline
      parallelism or speculative decoding.
    - A pattern selects the lm_head (`ParallelLMHead`) only if its text contains
      the module name (`lm_head`), so `"re:.*"` and `"*"` do not; see
      [Quantizing the lm_head](#quantizing-the-lm_head).
    - `"activation": None` on `fp8_per_channel_static` is valid for any linear
      layer; MoE experts reject it.
    - fnmatch-style patterns are supported only by online quantization; they are
      not applied to Quark or compressed-tensors configurations.
