# Batch Invariance

!!! note
    Batch invariance is currently in beta. Some features are still under active development.
    Track progress and planned improvements at <https://github.com/vllm-project/vllm/issues/27433>

This document shows how to enable batch invariance in vLLM. Batch invariance ensures that the output of a model is deterministic and independent of the batch size or the order of requests in a batch.

## Motivation

Batch invariance is crucial for several use cases:

- **Framework debugging**: Deterministic outputs make it easier to debug issues in the inference framework, as the same input will always produce the same output regardless of batching.
- **Model debugging**: Helps identify issues in model implementations by ensuring consistent behavior across different batch configurations.
- **Reinforcement Learning (RL)**: RL training often requires deterministic rollouts for reproducibility and stable training.
- **Large-scale inference systems**: Systems that use vLLM as a component benefit from deterministic behavior for testing, validation, and consistency guarantees.

## Hardware Requirements

Batch invariance is supported on the following platforms:

- NVIDIA GPUs with compute capability 8.0 or higher.
- AMD Instinct GPUs (gfx90a, gfx942, gfx950).
- Intel XPUs with Triton support.

### Attention Backend Selection for XPU

On XPU, Triton Attention backend is required for batch invariance.
Select this backend using Qwen/Qwen3-1.7B model as an example:

```python
llm = LLM(
    model="Qwen/Qwen3-1.7B",
    attention_config={"backend": "TRITON_ATTN"},
)
```

Or via the CLI:

```bash
VLLM_BATCH_INVARIANT=1 vllm serve Qwen/Qwen3-1.7B \
    --attention-config.backend TRITON_ATTN
```

## Enabling Batch Invariance

Batch invariance can be enabled by setting the `VLLM_BATCH_INVARIANT` environment variable to `1`:

```bash
export VLLM_BATCH_INVARIANT=1
```

### Online Inference (Server Mode)

To start a vLLM server with batch invariance enabled:

```bash
VLLM_BATCH_INVARIANT=1 vllm serve meta-llama/Llama-3.1-8B-Instruct
```

Then use the OpenAI-compatible client:

```python
from openai import OpenAI

client = OpenAI(
    api_key="EMPTY",
    base_url="http://localhost:8000/v1",
)

# These requests will produce deterministic outputs
# regardless of batch size or order
response = client.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",
    prompt="The future of AI is",
    max_tokens=100,
    temperature=0.7,
    seed=42,
)

print(response.choices[0].text)
```

### Offline Inference

For offline batch inference with batch invariance:

```python
import os
os.environ["VLLM_BATCH_INVARIANT"] = "1"

from vllm import LLM, SamplingParams

prompts = [
    "The future of AI is",
    "Machine learning enables",
    "Deep learning models can",
]

sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.95,
    max_tokens=100,
    seed=42,
)

llm = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    tensor_parallel_size=1,
)

# Outputs will be deterministic regardless of batch size
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}")
    print(f"Generated: {generated_text!r}\n")
```

## Tested Models

Batch invariance has been tested and verified on the following models:

- **DeepSeek series**: `deepseek-ai/DeepSeek-V3`, `deepseek-ai/DeepSeek-V3-0324`, `deepseek-ai/DeepSeek-R1`, `deepseek-ai/DeepSeek-V3.1`
- **Qwen3 (Dense)**: `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-4B-AWQ`, `Qwen/Qwen3-8B-AWQ`
- **Qwen3 (MoE)**: `Qwen/Qwen3-30B-A3B`, `Qwen/Qwen3-30B-A3B-Thinking-2507-FP8`
- **Qwen3-VL (Vision-Language)**: `Qwen/Qwen3-VL-2B-Instruct`, `Qwen/Qwen3-VL-4B-Instruct` (single image and video inputs)
- **Qwen2.5**: `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-14B-Instruct`, `Qwen/Qwen2.5-32B-Instruct`, `Qwen/Qwen2.5-Coder-7B-Instruct`
- **Llama 3**: Llama3.1 and 3.2 series, `meta-llama/Llama-3.2-1B-Instruct`, `meta-llama/Llama-3.2-3B-Instruct` for example
- **GPT-OSS**: `openai/gpt-oss-20b`, `openai/gpt-oss-120b`
- **Mistral**: `mistralai/Mistral-7B-v0.3`
- **GLM-4 series**: `zai-org/glm-4-9b-chat`
- **Phi series**: `microsoft/Phi-3.5-mini-instruct`, `microsoft/phi-4`
- **Granite 3.1 (MoE)**: `ibm-granite/granite-3.1-1b-a400m-instruct`, `ibm-granite/granite-3.1-3b-a800m-instruct`
- **Granite 3.1 (Dense)**: `ibm-granite/granite-3.1-2b-instruct`, `ibm-granite/granite-3.1-8b-instruct`
- **EXAONE 4.0 series**: `LGAI-EXAONE/EXAONE-4.0-1.2B`, `LGAI-EXAONE/EXAONE-4.0.1-32B`, `LGAI-EXAONE/EXAONE-4.0-32B`
- **OLMo 2**: `allenai/OLMo-2-0425-1B-Instruct`
- **ERNIE 4.5**: `baidu/ERNIE-4.5-0.3B-PT`
- **SmolLM2**: `HuggingFaceTB/SmolLM2-1.7B-Instruct`
- **Gemma 2**: `google/gemma-2-2b-it`
- **PLaMo3**: `pfnet/plamo-3-nict-2b-base`
- **Granite MoE SWA**: `ibm-granite/granite-swash-3b-a600m` (MoE + sliding-window attention; FLASH_ATTN and TRITON_ATTN backends; FLEX_ATTENTION and decode-vs-prefill test excluded due to per-layer SWA KV window differences)
- **Granite SWA**: `ibm-granite/granite-swash-2b` (sliding-window attention; FLASH_ATTN and TRITON_ATTN backends)
- **LFM2 (MoE)**: `LiquidAI/LFM2-8B-A1B`

Other models may also work, but these have been explicitly validated. If you encounter issues with a specific model, please report them on the [GitHub issue tracker](https://github.com/vllm-project/vllm/issues/new/choose).

## Implementation Details

When batch invariance is enabled, vLLM:

1. Uses deterministic kernel implementations for attention and other operations
2. Ensures consistent numerical behavior across different batch sizes
3. Disables certain optimizations that may introduce non-determinism
4. Under tensor parallelism, keeps custom all-reduce on with a fixed reduction order (both custom kernels sum the ranks in the same order, and large inputs are reduced in fixed-size chunks), disables FlashInfer, AITER and QuickReduce all-reduce, and disables fused all-reduce + RMSNorm on Hopper (`fuse_allreduce_rms=False`)
5. On Ada and Blackwell with tuned matmul table entries for the model's BF16 unquantized forward linear layers,
   runs without `torch.compile` using breakable CUDA graphs so tile configs follow the runtime batch size; set `VLLM_USE_BREAKABLE_CUDAGRAPH=0` to opt out.
6. Splits the LoRA shrink reduction into 8 fixed K chunks that are summed in a fixed order instead of with atomics
7. Uses separate shrink and expand kernels for MoE LoRA, keeping the reduction and output-rounding path independent of batch size.
8. On CUDA, prefers a batch-invariant mixed-precision linear kernel (Humming) for weight-only quantized layers; when none is available, compressed-tensors WNA16 layers unpack the weight and use the batch-invariant matmul

For multimodal vision attention, `VLLM_BATCH_INVARIANT=1` disables Split-KV when
the `FLASH_ATTN` encoder backend uses FlashAttention 3 on Hopper. On B200,
the FlashAttention version selector uses FlashAttention 2 in this mode.

!!! warning
    Batch invariance under tensor parallelism is not yet supported for all-reduces whose size isn't a multiple of 16 bytes, for example a hidden size that isn't a multiple of 8 in fp16/bf16. Such tensors can switch between NCCL and custom all-reduce depending on batch size. All validated models meet this requirement.

!!! note
    Enabling batch invariance may impact performance compared to the default non-deterministic mode. This trade-off is intentional to guarantee reproducibility.

### Hopper native dispatch

With `VLLM_BATCH_INVARIANT=1`, Hopper (SM90) uses native cuBLASLt
dispatch for contiguous-weight, aligned, bias-free BF16 linear and LM-head
projections with at least 128 outputs (making non-contiguous activations
contiguous so a layer does not switch kernel families). The workspace and
PyTorch settings disable split-K. Narrow projections (with fewer than 128
outputs, such as small routers) retain the batch-invariant matmul because
cuBLAS can switch to GEMV for a single input row.

The engine retains its configured TorchInductor compilation and CUDA graph
mode; fused all-reduce + RMSNorm is forced off (`fuse_allreduce_rms=False`) on
Hopper (`SM90`). TorchInductor uses deterministic candidate selection. The
shipped H200 unquantized expert table for Qwen3-30B-A3B (`E=128, N=768`) can
select its tiles at runtime with one K partition.

### Fixed-stride FA3 split-KV (`prefill == decode`)

On Hopper (`SM90`), set `--deterministic-attention-split-stride 512` (or `1024`,
`2048`) with `VLLM_BATCH_INVARIANT=1` to partition KV blocks into fixed
`ceil_div(stride, kBlockN)` spans across both prefill and decode. The default
keeps single-pass (`num_splits=1`) attention. When sequence lengths do not
exceed the stride, execution stays unsplit (`num_splits=1`); when they exceed
the stride, both prefill and decode use identical fixed KV split boundaries
and a bit-exact single-valid-split combine pass-through (`-0.0f`), making
prefill, chunked prefill, prefix-cached continuation, decode, and preemption
recomputation bitwise identical. Full CUDA graphs capture paired unsplit
(`kv_len <= stride`) and fixed-split (`kv_len > stride`) graph sets.

This option requires a decoder-only BF16 model with causal full FA3
attention, head size 128 or 256, KV pages of 16, 32, 64, or 128 tokens, and at
most 992 padded requests (when `--max-num-seqs` is omitted, vLLM caps the
default to 992). It supports tensor parallelism. It requires the updated FA3
extension and does not support speculative decoding, KV transfer, fast prefill,
pipeline, context or data parallelism, or dual-batch overlap.

When full CUDA graphs are enabled and `max_model_len > stride`, the worker
preallocates FP32 partial-output and log-sum-exp scratch buffers sized to the
CUDA graph capture token budget (`max_cudagraph_capture_size` or `max_num_seqs`)
rather than `max_num_batched_tokens` (for example, `< 0.1 GiB` peak memory
overhead on `Qwen/Qwen3-8B` and `Qwen/Qwen3-30B-A3B` at `max_model_len=16384`).
Larger eager prefills fall back to transient FA3 workspace allocation.

## Future Improvements

The batch invariance feature is under active development. Planned improvements include:

- Support for additional GPU architectures
- Expanded model coverage
- Performance optimizations
- Additional testing and validation

For the latest status and to contribute ideas, see the [tracking issue](https://github.com/vllm-project/vllm/issues/27433).
