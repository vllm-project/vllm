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

## Qwen3.8-Flash-Next NVFP4 MoE megakernel

The `qwen4_mega_moe` MoE backend runs the routed experts of `nvidia/Qwen3.8-Flash-Next-NVFP4` (architecture `Qwen4ExpForConditionalGeneration`, or `Qwen4ExpForCausalLM`) on vLLM's CuTeDSL MoE megakernel, which dispatches the tokens, computes the NVFP4 experts and combines the outputs in one backend instead of the framework all-gather/reduce-scatter. It is the default (`--moe-backend auto`) for these models on DEP2, DEP4 and DEP8 with SM100/SM103 GPUs, for example:

```bash
vllm serve nvidia/Qwen3.8-Flash-Next-NVFP4 -dp 4 -tp 1 --enable-expert-parallel
```

`auto` picks it when all of these hold:

- Data parallel size 2, 4 or 8 with `--enable-expert-parallel`.
- All DP ranks started by one vLLM launch on one host (not external DP load balancing with `--data-parallel-rank`, the Ray DP backend, nor `distributed_executor_backend="external_launcher"`), unless the hosts share NVLink (GB200, GB300 or VR200 racks).
- Tensor, pipeline and prefill context parallel size 1.
- Routed experts with the model's MoE geometry (hidden size 2560, intermediate size 640, 512 experts, top-10) that run as stored in the ModelOpt NVFP4 checkpoint (W4A4, so no `--quantization-config` that requantizes them or overrides their activation quantization).
- bfloat16 activations.
- No LoRA, micro-batching (dual batch overlap or `--ubatch-size` > 1), elastic EP, CPU weight offloading (`--cpu-offload-gb` or `--offload-group-size`), `--checkpoint-prepare-on-startup`, `VLLM_BATCH_INVARIANT=1` or `VLLM_USE_LOCALITY_DOMAINS=1`.
- Linear expert placement and no redundant EPLB experts, whether set by `num_redundant_experts` or by an `initial_placement` plan in `--eplb-config`.
- `--all2all-backend` unset or `allgather_reducescatter`, and no `--all2all-timeout-seconds`.

Otherwise `auto` keeps the regular backend and logs the unmet requirements at info level. Any other `--moe-backend`, for example `flashinfer_cutedsl`, opts out. `--moe-backend qwen4_mega_moe` requests it explicitly; on a deployment it cannot run, startup fails with one error that lists every unmet requirement. Unlike `auto`, it also accepts external DP load balancing, the Ray DP backend and an external launcher, trusting that all ranks share one host.

The kernel also routes the tokens itself (softmax top-10 of the router logits). With `--enable-eplb`, fp32 router logits or another routing method, it takes vLLM's top-k routing instead. The backend binds the internal `passthrough` all2all value. The shared expert still runs outside the kernel, on a side stream at every batch size unless `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` is set, and its gate is applied in the hyper-connection kernels. An MTP draft (`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`) keeps the regular MoE backend with `allgather_reducescatter` communication.

The backend's workspace grows with `--max-num-batched-tokens`, and the KV cache gets smaller by the same amount: per GPU about 0.5 / 1.0 / 1.9 GiB on DEP2 / DEP4 / DEP8 with `--max-num-batched-tokens 16384`, and 2.0 / 3.9 / 7.7 GiB with 65536.

The output is not bitwise reproducible from run to run, even for the same batch, because the kernel adds up the expert outputs with bf16 atomics in a varying order. In our measurements of one MoE layer, 1000 runs of the same batch differed from the first run by up to about 5e-3 per output row (relative L2). For deterministic output, enable [batch invariance](../batch_invariance.md) (`VLLM_BATCH_INVARIANT=1`), which also keeps `auto` on another backend.

Process checkpoints (`/checkpoint/prepare`) are refused with this backend; use another `--moe-backend` to take them.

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
