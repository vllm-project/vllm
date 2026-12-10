# NVIDIA Model Optimizer

The [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) is a library designed to optimize models for inference with NVIDIA GPUs. It includes tools for Post-Training Quantization (PTQ) and Quantization Aware Training (QAT) of Large Language Models (LLMs), Vision Language Models (VLMs), and diffusion models.

We recommend installing the library with:

```bash
pip install nvidia-modelopt
```

## Supported ModelOpt checkpoint formats

vLLM detects ModelOpt checkpoints via `hf_quant_config.json` and supports the
following `quantization.quant_algo` values:

- `FP8`: per-tensor weight scale (+ optional static activation scale).
- `FP8_PER_CHANNEL_PER_TOKEN`: per-channel weight scale and dynamic per-token activation quantization.
- `FP8_PB_WO` (ModelOpt may emit `fp8_pb_wo`): block-scaled FP8 weight-only (typically 128×128 blocks).
- `NVFP4`: ModelOpt NVFP4 checkpoints (use `quantization="modelopt_fp4"`).
- `W4A16_NVFP4`: weight-only ModelOpt NVFP4 checkpoints with 16-bit
  activations (use `quantization="modelopt_fp4"`).
- `MXFP8`: ModelOpt MXFP8 checkpoints (use `quantization="modelopt_mxfp8"`).
- `INT8_PB_WO`: block-scaled INT8 weight-only linear layers and MoE experts
  with 16-bit activations (use `quantization="modelopt_int8"`): a symmetric
  int8 `weight` and a `weight_scale` per `group_size` input elements (for
  example 16 or 32). `group_size` is required. vLLM serves these layers with
  its mixed-precision (WNA16) kernels, such as Marlin and Humming on NVIDIA and
  Triton on ROCm. MoE experts run on NVIDIA GPUs only, on the WNA16 MoE
  kernels (Marlin, Triton, or Humming with `--moe-backend humming`).
- `MIXED_PRECISION`: per-layer formats specified by `quantized_layers`
  (use `quantization="modelopt_mixed"`). Each layer may use any format above;
  `INT8_PB_WO` layers take their own `group_size`. `INT8_PB_WO` routed
  experts must use it for every expert and projection of their MoE layer, with
  one `group_size`. A token embedding marked `W4A16_NVFP4` stays packed and only
  the looked-up rows are dequantized; the model must build its embedding with
  the checkpoint prefix, as Nemotron-H does. Such an embedding cannot be tied to
  the LM head, so checkpoints that tie it are rejected.

- `PRQ1`, `PRQ2`, `PRQ3` (in `MIXED_PRECISION` layer entries): random-seed
  weight formats at about 1, 2 and 3 bits per weight. `weight` holds the seeds
  as uint8 bytes and `weight_scale` one signed E4M3 scale per `group_size`
  (128, 32 or 16) weights; FlashInfer B12X expands the seeds on the fly. See
  [PRQ checkpoints](#prq-checkpoints).
  Existing checkpoints that name these formats `NRV1`, `NRV2`, `NRV3` (the
  earlier name) also load: vLLM reads these names as `PRQ1`, `PRQ2`, `PRQ3`.

For per-tensor `FP8`, vLLM converts E4M3FN weights and scales to E4M3FNUZ
when required by the GPU, for example on AMD MI300.

### PRQ checkpoints

PRQ layers run on SM120/SM121 (GB10) GPUs with FlashInfer's B12X kernels. They
need a FlashInfer newer than 0.7.8 with the B12X PRQ API of
[flashinfer-ai/flashinfer#10683](https://github.com/flashinfer-ai/flashinfer/pull/10683)
(uint8 seed bytes, `weight_scale_2`); the pinned FlashInfer release does not have it yet, and
a model with PRQ layers then fails at load with an error that names the
missing API. A checkpoint with one recipe for all its quantized layers sets
`quant_algo` (`PRQ1`, `PRQ2` or `PRQ3`) and `group_size` at the top level of
its quantization config; every linear and routed-experts layer that
`exclude_modules` does not name uses it. A `MIXED_PRECISION`
layer entry looks like `{"quant_algo": "PRQ2", "group_size": 128}`. PRQ1
seeds decode with the `dual32` seed codebook; a `"seed_decode_codebook"` field,
if present, must name it.

The seeds are stored as their little-endian bytes (safetensors `U8`): a layer
with N outputs and K inputs stores `[N, K/8]` (PRQ1), `[N, K/4]` (PRQ2) or
`[N, 3K/8]` (PRQ3) bytes, which B12X takes as they are, and `[N, K/G]`
E4M3 scales. Dense PRQ layers need a K divisible by 64 and N divisible by 8,
and routed experts a hidden size divisible by 128.

When K is not a multiple of G, ModelOpt pads the rows to Kp = ceil(K/G)·G (the
shapes above with Kp in place of K; Kp must then be divisible by 64). Padded
rows are not supported yet: they need a FlashInfer change beyond
flashinfer-ai/flashinfer#10683 (B12X `pack_weight(in_features=...)` and padded
routed down projections), and vLLM refuses a padded layer at load until a
FlashInfer with that change is installed. A tensor-parallel split of a padded
K also fails at load.

Checkpoints that store the seeds as uint16 or
int32 fail at load. Re-pack them into a new folder; only the safetensors
headers change, and the tool checks that every seed byte is unchanged:

```bash
python -m vllm.model_executor.layers.quantization.utils.prq_repack SRC DST
```

Only direct group scales load: a layer whose
`"scale_kind"` is not `direct` (for example a ModelOpt AutoQuant export with
reciprocal scales and `weight_scale_2`) is rejected. Dense linear layers, shared experts and routed ReLU2 experts
are supported. PRQ1, PRQ2 and PRQ3 take group sizes 128,
32 and 16 on dense layers and routed experts; routed experts at 32 or 16, and
routed PRQ1/PRQ3 at any group, run prefill calls above 128 tokens only in the
B12X staged kernels (SM121, listed expert shapes), and a model without them
fails at load. For these routed ReLU2 formats (PRQ1, PRQ3, and PRQ2 with group_size 32 or 16) one
prefill call takes at most 131072 rows: an engine whose reachable call size
(`--max-num-batched-tokens`, capped by `max_num_seqs` x `max_model_len`) is
larger fails at load. Routed PRQ2 with group_size 128 has no such limit.

Decode tokens run with 16-bit activations and prefill tokens with NVFP4
activations on the same stored weights. With Model Runner V2 the GPU decides
the split: the runner counts the tokens of the leading decode and verification
requests on the device. A layer call with at most `max_num_seqs` x (1 + K)
rows runs all rows with 16-bit activations. A larger call runs all rows with
NVFP4 activations and the first `max_num_seqs` x (1 + K) rows with 16-bit
activations, and the rows below the count keep the 16-bit result, for every
attention backend and with speculative decoding. The runner gives the count
only to steps with prefill rows; decode-only steps run all rows with 16-bit
activations. Memory profiling runs the split path, so its buffers count in the
KV cache budget; with speculative drafting in extra slots it also runs one
target forward of the whole token budget. Without that count (other
runners, dummy runs, microbatches, context parallelism) the split comes from
the step's attention metadata: with backends that report it (FlashInfer, Mamba), mixed
prefill and decode steps keep it per token. With backends that report only the
longest query length, a step with prefill tokens runs all its rows with 16-bit
activations (decode rows never run with NVFP4), except when the engine
schedules a single request (`--max-num-seqs 1`), where such a step is pure
prefill and runs with NVFP4. With speculative decoding, only pure prefill
steps run with NVFP4 and every step with a decode or verification row runs
all its rows with 16-bit activations. A step is known to be pure prefill from
Mamba2 or GDN metadata whose builder got the acceptance or draft counts (its
split then counts every verification query as decode),
or from the longest query length with `--max-num-seqs 1`; other steps run with
16-bit activations. One exception remains: a decode request with no scheduled
drafts in the same step as a prompt chunk of 1 or exactly 1 + K tokens can run
with NVFP4 activations when no attention backend counts it as decode. This
works with `FULL_AND_PIECEWISE` and `FULL_DECODE_ONLY` CUDA graphs (PRQ layers
are piecewise splitting ops that write into preallocated outputs);
`cudagraph_mode=FULL`, breakable CUDA graphs and `VLLM_BATCH_INVARIANT=1` are
rejected. MoE layers with PRQ routed or shared experts run their shared
experts on the main CUDA stream. Nemotron-H's fused RMSNorm, gated
RMSNorm and ReLU2 producers hand a PRQ layer its NVFP4 prefill input together
with the 16-bit rows, so prefill skips a separate quantize pass. PRQ layers support tensor parallelism
only (no expert, data, pipeline or context parallelism) and no LoRA on PRQ routed
experts. LoRA on a PRQ linear with `VLLM_LORA_ENABLE_DUAL_STREAM=1` fails at
piecewise CUDA graph capture (`FULL_AND_PIECEWISE`, the default); keep
dual-stream LoRA off for such adapters, or use `FULL_DECODE_ONLY`. PRQ layers do not support weight reloading: a model with PRQ layers
fails at load with `--enable-sleep-mode` or a configured weight transfer
engine.

A PRQ projection may also carry `<module>.prefill_global`, one float32 value
G = A_w / 2688 (A_w: the projection's saved NVFP4 prefill range from ModelOpt
AutoQuant). It selects W2-s prefill scales: rows with NVFP4 activations use, for
each 16-weight block, the NVFP4 block scale of its group scale under G (B12X
`w2s_scale_table`); decode rows are unchanged. A layer gives it for every
projection (every routed expert's up and down projection, and every projection
of a fused dense layer, with one value per fused GEMM) or for none; a partial
set, a non-finite or a non-positive value fails at load. It needs a B12X build
with W2-s support (staged phases, unstaged dynamic tile and fused A4 loop).
Loaders that copy tensors without the layer's weight loader (for example
`--load-format sharded_state`) cannot load W2-s globals; such a load fails.

A PRQ projection may also carry `<module>.input_scale`, one float32 value with
the ModelOpt NVFP4 meaning: A_x / 2688, where A_x is the saved range of the
projection's input activations. Rows with NVFP4 activations then use the static
quantizer multiplier 1 / input_scale instead of 1. Routed experts give it for
every expert projection, with one value per layer projection: all experts of a
layer share one input quantization, so different values fail at load. The same
coverage rules as for `prefill_global` apply. Decode rows are unchanged. A
dense layer with a static input scale quantizes its own BF16 input (it takes no
producer-quantized NVFP4 input). Routed experts need a B12X build whose PRQ2Weights accepts static input scales;
on an older build they fail at load. Both optional tensors load through the
generic weight loaders; model loaders that look weights up in
`named_parameters()` only do not find these buffers.

A PRQ projection may also carry `<module>.weight_scale_2`, one float32 value
with the ModelOpt NVFP4 meaning: a per-tensor multiplier of the group scales
(weight = seed value x `weight_scale` x `weight_scale_2`). vLLM passes it to
B12X unchanged and does not fold it into the E4M3 group scales. Absent or all-1
values load as absent, so checkpoints without it keep their exact numerics.
Routed experts give one value per expert projection; the projections of one
fused GEMM (`q_proj`/`k_proj`/`v_proj`, `gate_proj`/`up_proj`, and an expert's
gate and up) must carry the same value, else the load fails (not supported
yet). Dense layers with both `weight_scale_2` and `prefill_global` also fail at
load. It needs a B12X build whose `pack_weight` and `PRQ2Weights` accept it.

On SM100/SM103 (B200, B300, GB200, GB300), PRQ1, PRQ2 and PRQ3 layers with
group size 128, 32 or 16 run on FlashInfer's CuTe DSL MoE kernels when the
installed FlashInfer has the format's quant modes and group size (else the
load fails and names the missing mode; PRQ1 codebook `dual32`). FlashInfer
takes the uint8 seed bytes as loaded, and `weight_scale_2` becomes its
per-expert alphas. Padded rows (K not a multiple of the group) are not
supported on SM100. Routed experts
must use ReLU2 and the `auto` or `flashinfer_cutedsl` MoE backend. Prefill
rows run with NVFP4 activations and decode rows with BF16 activations, with
the same GPU decode count as above, but the calls run inside the piecewise
CUDA graphs: every call that is not a FULL decode graph runs A4 on all rows
and A16 on the first rows of the bound, so a small pure-prefill batch runs A4
(not A16 as on B12X). W2-s prefill globals and static input scales are not
supported on SM100. PRQ shared experts (`up_proj`,
`down_proj` of a ReLU2 MLP) run as one 1-expert MoE call; other dense PRQ
layers are not supported on SM100. Besides tensor parallelism, routed
experts support expert parallelism (experts divisible by the EP size) and
data parallelism with expert parallelism (`--all2all-backend
allgather_reducescatter`; not with breakable CUDA graphs). LoRA on PRQ
shared experts is not supported.

ModelOpt NVFP4 (W4A4) routed experts on the `flashinfer_cutedsl` MoE backend
(SM100/SM103, one data-parallel rank) also run decode rows with BF16
activations, on the same NVFP4 weights. Set `VLLM_STRICT_QUANT_SCHEME=1` to
keep NVFP4 activations for all rows. Decode rows also stay NVFP4 with
speculative decoding, prefill context parallelism, `cudagraph_mode=FULL`,
breakable CUDA graphs, LoRA, EPLB or batch-invariant mode; the server log
names the reason.

For Qwen3-based DFlash and DSpark drafts, `quantized_layers` and exclusion lists
use the exported checkpoint's module names. vLLM maps these names to the draft's
module prefix and decoder layer indices before constructing quantized layers.

### Fused layers

vLLM runs some projections that checkpoints store separately as one GEMM, for
example `q_proj`, `k_proj` and `v_proj` as `qkv_proj`, or `gate_proj` and
`up_proj` as `gate_up_proj`. The shards of a fused layer must share a format.
Entries in `exclude_modules` that cover every shard, by exact name, wildcard
(for example `*.self_attn.[qkv]_proj`) or both, exclude the fused layer.
Covering only some shards of a quantized fused layer is not supported: exact
names raise an error, while wildcards leave the layer quantized, so NVFP4 fails
to load the unquantized shards and FP8 loads them with wrong values. An NVFP4
fused GEMM applies one global weight scale, the max of the shards'
`weight_scale_2`, so exporters must share the amax across the shards of a fused
layer. vLLM logs a warning when they differ (the layer names at debug level).

### Mamba2 `in_proj` slices

Nemotron-H checkpoints may store the Mamba2 `in_proj` fused, or as one
tensor per output slice: `mixer.z_proj`, `mixer.x_proj`, `mixer.B_proj`,
`mixer.C_proj` and `mixer.dt_proj`, whose rows stacked in this order form
`in_proj`. `out_proj` is unchanged. Each slice may have its own
`quantized_layers` entry or be excluded. vLLM groups slices with the same format
and runs each group as one GEMM: NVFP4 `z_proj` and `x_proj` with BF16 `B_proj`,
`C_proj` and `dt_proj` run as `z_x_proj` and `B_C_dt_proj`. The NVFP4 slices of a
group must share `weight_scale_2` (one amax across them); vLLM rejects
checkpoints where they differ. Per-slice checkpoints load unquantized or with
ModelOpt, and need a tensor parallel size that divides `n_groups`.

!!! note
    For NVFP4 checkpoints, vLLM selects a GEMM kernel automatically at load
    time from the backends available on the current platform (CUTLASS,
    FlashInfer, Marlin, and others). On GPUs without a supported native FP4
    GEMM kernel, vLLM falls back to weight-only (W4A16) execution via Marlin
    and logs a warning; this may reduce throughput for compute-heavy
    workloads. Use `--linear-backend` to override the automatic selection
    (this replaces the deprecated `VLLM_NVFP4_GEMM_BACKEND` environment
    variable). Values relevant to NVFP4 include `cutlass`,
    `flashinfer_cutlass`, `flashinfer_cutedsl`, `flashinfer_trtllm`,
    `flashinfer_cudnn`, and `marlin`; see `KernelConfig` on the
    [Engine Arguments](../../configuration/engine_args.md) page and shown by
    `vllm serve --help=KernelConfig`.

!!! note
    For models quantized to MXFP8 with BF16 activations on SM100-family GPUs,
    use `--linear-backend flashinfer_trtllm` to select FlashInfer's TensorRT-LLM
    GEMM backend.

For Muse Spark NVFP4 on NVIDIA, the prepared-input FlashInfer TRT-LLM path
skips CUDA-graph padding rows when routing runs outside the expert kernel.
The router writes expert IDs of `-1` and zero weights in its existing fused
kernel. This requires a padding mask matching the routed token layout;
other dispatch paths retain their backend-specific behavior.
Set `VLLM_MOE_SKIP_PADDING=0` before starting the engine to disable this
optimization for comparisons.

## Benchmarking with dummy weights

For performance experiments with random weights, use `--load-format dummy`.
FP8 weights get random codes across the FP8 range, as checkpoints use it, so
compute-bound steps draw realistic power (a narrow range runs faster than real
weights on power-capped GPUs).
ModelOpt NVFP4 MoE layers initialize positive quantization scales with matching
gate/up global scales, including for FlashInfer MegaMoE
(`--moe-backend flashinfer_moe_ep_cutedsl`). On SM107 GPUs, see
[FlashInfer MegaMoE on SM107](../../serving/expert_parallel_deployment.md#flashinfer-megamoe-on-sm107).
Muse Spark's NVIDIA `deep_gemm_mega_moe` backend also supports dummy loading:
it initializes valid NVFP4 scales and finalizes its expert weights and residual
constants before the first forward. Enable expert parallelism for this backend.
Dummy weights are for benchmarking, not model quality evaluation. Normal
checkpoint loading uses the checkpoint's scales.

## Quantizing HuggingFace Models with PTQ

You can quantize HuggingFace models using the example scripts provided in the Model Optimizer repository. The primary script for LLM PTQ is typically found within the `examples/llm_ptq` directory.

Below is an example showing how to quantize a model using modelopt's PTQ API:

??? code

    ```python
    import modelopt.torch.quantization as mtq
    from transformers import AutoModelForCausalLM

    # Load the model from HuggingFace
    model = AutoModelForCausalLM.from_pretrained("<path_or_model_id>")

    # Select the quantization config, for example, FP8
    config = mtq.FP8_DEFAULT_CFG

    # Define a forward loop function for calibration
    def forward_loop(model):
        for data in calib_set:
            model(data)

    # PTQ with in-place replacement of quantized modules
    model = mtq.quantize(model, config, forward_loop)
    ```

After the model is quantized, you can export it to a quantized checkpoint using the export API:

```python
import torch
from modelopt.torch.export import export_hf_checkpoint

with torch.inference_mode():
    export_hf_checkpoint(
        model,  # The quantized model.
        export_dir,  # The directory where the exported files will be stored.
    )
```

The quantized checkpoint can then be deployed with vLLM. As an example, the following code shows how to deploy `nvidia/Llama-3.1-8B-Instruct-FP8`, which is the FP8 quantized checkpoint derived from `meta-llama/Llama-3.1-8B-Instruct`, using vLLM:

??? code

    ```python
    from vllm import LLM, SamplingParams

    def main():
        model_id = "nvidia/Llama-3.1-8B-Instruct-FP8"

        # Ensure you specify quantization="modelopt" when loading the modelopt checkpoint
        llm = LLM(model=model_id, quantization="modelopt", trust_remote_code=True)

        sampling_params = SamplingParams(temperature=0.8, top_p=0.9)

        prompts = [
            "Hello, my name is",
            "The president of the United States is",
            "The capital of France is",
            "The future of AI is",
        ]

        outputs = llm.generate(prompts, sampling_params)

        for output in outputs:
            prompt = output.prompt
            generated_text = output.outputs[0].text
            print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")

    if __name__ == "__main__":
        main()
    ```

## Running the OpenAI-compatible server

To serve a local ModelOpt checkpoint via the OpenAI-compatible API:

```bash
vllm serve <path_to_exported_checkpoint> \
  --quantization modelopt \
  --host 0.0.0.0 --port 8000
```

## Testing (local checkpoints)

vLLM's ModelOpt unit tests are gated by local checkpoint paths and are skipped
by default in CI. To run the tests locally:

```bash
export VLLM_TEST_MODELOPT_FP8_PC_PT_MODEL_PATH=<path_to_fp8_pc_pt_checkpoint>
export VLLM_TEST_MODELOPT_FP8_PB_WO_MODEL_PATH=<path_to_fp8_pb_wo_checkpoint>
pytest -q tests/quantization/test_modelopt.py
```
