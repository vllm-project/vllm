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
- `W8A16_FP8`: per-tensor FP8 weight-only linear layers with 16-bit
  activations. vLLM selects a W8A16 kernel for these layers, also on GPUs with
  FP8 tensor cores: Humming where it is installed, otherwise FP8 Marlin.
  To select another kernel for these layers only, use
  `--kernel-config '{"linear_backend_per_quant":{"w8a16_fp8":"marlin"}}'`;
  `--linear-backend` sets the default backend for all linear layer types.
  MoE experts are not supported.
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
- `PRQ1`, `PRQ2`, and `PRQ3` are per-layer formats for `MIXED_PRECISION` on
  SM120/SM121. [ModelOpt exports these formats](https://github.com/NVIDIA/Model-Optimizer/pull/3809).
  Each input width per rank must divide evenly into groups of 16, 32, 64, 128,
  or 256 weights. G64, G256, and routed PRQ1/PRQ3 require
  [FlashInfer B12X native support](https://github.com/flashinfer-ai/flashinfer/pull/10844).
  PRQ quantizes weights only: dense layers and routed ReLU2 experts run with
  BF16 activations. Routed experts use the b12x MoE backend, which supports
  tensor parallelism without expert parallelism.

For per-tensor `FP8`, vLLM converts E4M3FN weights and scales to E4M3FNUZ
when required by the GPU, for example on AMD MI300.

For Qwen3-based DFlash and DSpark drafts, `quantized_layers` and exclusion lists
use the exported checkpoint's module names. vLLM maps these names to the draft's
module prefix and decoder layer indices before constructing quantized layers.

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

## NVFP4 checkpoints

NVFP4 checkpoints store weights as FP4 E2M1 values with FP8 E4M3 block scales
(16-element blocks) plus a per-tensor FP32 scale, and quantize activations to
FP4 at runtime (W4A4). Weights are roughly 3.5x smaller than BF16, and decode
throughput on bandwidth-bound hardware scales accordingly.

Which GPUs run the native FP4 path (see the NVFP4 kernel-selection note above
for how the fallback is chosen):

- **Blackwell-class GPUs** — SM100/SM103 data-center parts, and SM120/SM121
  consumer/workstation parts such as RTX PRO 6000 and DGX Spark — including
  FlashInfer CUTLASS fused-MoE kernels for MoE models.
- **Rubin (SM107)** — for expert-parallel MoE serving, see
  [FlashInfer MegaMoE on SM107](../../serving/expert_parallel_deployment.md#flashinfer-megamoe-on-sm107).
- Hopper and Ada fall back to Marlin kernels, or to Humming kernels, which
  vLLM prefers on Hopper: weights stay 4-bit but activations run in higher
  precision, so the speedup is smaller.

vLLM auto-detects the format from `hf_quant_config.json`
(`quant_algo: NVFP4`). ModelOpt NVFP4 export typically leaves MoE router gates
(`*.mlp.gate`) and `lm_head` unquantized via `exclude_modules`; vLLM honors
these exclusions when loading the checkpoint.

!!! note
    `NVFP4` names two different on-disk formats. ModelOpt exports carry
    `hf_quant_config.json` and load through `quantization="modelopt_fp4"`;
    llm-compressor exports of the same numeric scheme carry
    `quantization_config` inside `config.json` with
    `format: nvfp4-pack-quantized` and load through `compressed-tensors`
    instead. Check which config file the checkpoint ships before assuming a
    loader.

MoE checkpoints are served the same way as dense ones. For example, the
official NVFP4 checkpoint of the Qwen3-30B-A3B MoE model:

```bash
vllm serve nvidia/Qwen3-30B-A3B-NVFP4 --attention-backend flashinfer
```

The selected MoE/GEMM backends are logged at startup; on Blackwell you should
see an NVFP4 FlashInfer/CUTLASS backend rather than a Marlin fallback.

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

## Evaluating Accuracy

Quantized checkpoints should be validated against their source model before
deployment. Evaluate with `lm_eval` (for example on 250 samples of `gsm8k`):

!!! note
    Quantized models can be sensitive to the presence of the `bos` token. `lm_eval` does not add a `bos` token by default, so make sure to include the `add_bos_token=True` argument when running your evaluations.

```bash
MODEL=nvidia/Qwen3-30B-A3B-NVFP4
lm_eval \
  --model vllm \
  --model_args pretrained=$MODEL,quantization=modelopt_fp4,add_bos_token=True \
  --tasks gsm8k --num_fewshot 5 --batch_size auto --limit 250
```

!!! tip
    If the model will serve non-English traffic, evaluate in those languages as
    well, and consider representing them in the PTQ calibration set:
    calibration determines the activation scales, and English-only calibration
    data is the default in most pipelines. Mixed-language calibration has been
    shown to reduce quantization error for non-English languages
    (see [Calibrating Beyond English](https://arxiv.org/abs/2601.18306)).

!!! warning
    Multiple-choice / log-likelihood tasks alone can miss quantization damage
    that only appears in long generations. On one BF16-vs-4-bit pair of the
    same 7B model, a letter-scored multiple-choice exam moved -0.35 points
    (not significant) while instruction-following on generated output dropped
    -10.2 points (p < 0.001), because error accumulates across a long decode
    and single-token ranking cannot see it. Include at least one generative
    task (instruction following, long-form reasoning) in the acceptance
    criteria, and compare per-item against the source model rather than
    against published aggregates from a different harness.

## Testing (local checkpoints)

vLLM's ModelOpt unit tests are gated by local checkpoint paths and are skipped
by default in CI. To run the tests locally:

```bash
export VLLM_TEST_MODELOPT_FP8_PC_PT_MODEL_PATH=<path_to_fp8_pc_pt_checkpoint>
export VLLM_TEST_MODELOPT_FP8_PB_WO_MODEL_PATH=<path_to_fp8_pb_wo_checkpoint>
pytest -q tests/quantization/test_modelopt.py
```
