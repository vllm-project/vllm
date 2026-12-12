# XPU - Intel® GPUs

## Validated Hardware

| Hardware |
| -------- |
| [Intel® Arc™ Pro B-Series Graphics](https://www.intel.com/content/www/us/en/products/docs/discrete-gpus/arc/workstations/b-series/overview.html) |

## Deploy from a vLLM Recipe

Browse [vLLM Recipes for Intel Arc Pro B70](https://recipes.vllm.ai/browse?hw=arc_pro_b70)
to find published model configurations, or open a model's recipe directly,
for example [Llama-3.1-8B-Instruct on B70](https://recipes.vllm.ai/meta-llama/Llama-3.1-8B-Instruct?hardware=arc_pro_b70).
The Recipes catalog and the supported-model tables below serve different
purposes: a model listed here does not necessarily have a published B70 recipe.

For one-step serving with an XPU container that includes the Recipes tool, see
[Serve with vLLM Recipes](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/#serve-with-vllm-recipes).
The tool selects the published configuration, checks visible XPU devices,
and starts `vllm serve`. It can also generate optional GPU-aware sweeps for
parallel layout, concurrency, and scheduler settings. See the
[Recipes tool documentation](https://github.com/vllm-project/vllm/blob/main/tools/recipes/README.md) for details.

## Recommended Models

### Text-only Language Models

Note: Online FP8 = [Online Quantization](https://docs.vllm.ai/en/latest/features/quantization/online/) to FP8.

| Model                                           | Architecture                                     | Dtype                 |
| ----------------------------------------------- | ------------------------------------------------ | --------------------- |
| openai/gpt-oss-20b                              | GPTForCausalLM                                   | MXFP4                 |
| openai/gpt-oss-120b                             | GPTForCausalLM                                   | MXFP4                 |
| deepseek-ai/DeepSeek-R1-Distill-Llama-8B        | LlamaForCausalLM                                 | BF16/Online FP8       |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-14B        | QwenForCausalLM                                  | BF16/Online FP8       |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-32B        | QwenForCausalLM                                  | BF16/Online FP8       |
| deepseek-ai/DeepSeek-R1-Distill-Llama-70B       | LlamaForCausalLM                                 | BF16/Online FP8       |
| Qwen/Qwen2.5-72B-Instruct                       | Qwen2ForCausalLM                                 | BF16/Online FP8       |
| Qwen/Qwen3-14B                                  | Qwen3ForCausalLM                                 | BF16/Online FP8       |
| Qwen/Qwen3-32B                                  | Qwen3ForCausalLM                                 | BF16/Online FP8       |
| Qwen/Qwen3-30B-A3B                              | Qwen3ForCausalLM                                 | BF16/Online FP8       |
| Qwen/Qwen3-30B-A3B-FP8                          | Qwen3ForCausalLM                                 | FP8                   |
| Qwen/Qwen3-30B-A3B-GPTQ-Int4                    | Qwen3ForCausalLM                                 | Int4                  |
| Qwen/Qwen3-coder-30B-A3B-Instruct               | Qwen3ForCausalLM                                 | BF16/Online FP8       |
| Qwen/Qwen3-Next-80B-A3B-Instruct                | Qwen3NextForCausalLM                             | BF16/Online FP8       |
| Qwen/Qwen3-Next-80B-A3B-Thinking                | Qwen3NextForCausalLM                             | BF16/Online FP8       |
| Qwen/QwQ-32B                                    | QwenForCausalLM                                  | BF16/Online FP8       |
| deepseek-ai/DeepSeek-V2-Lite                    | DeepSeekForCausalLM                              | BF16/Online FP8       |
| deepseek-ai/DeepSeek-V4-Flash                   | DeepseekV4ForCausalLM                            | BF16/Online FP8       |
| meta-llama/Llama-3.1-8B-Instruct                | LlamaForCausalLM                                 | BF16/Online FP8       |
| microsoft/Phi-3.5-mini-instruct                 | Phi3ForCausalLM                                  | BF16/Online FP8       |
| THUDM/GLM-4-9B-chat                             | GLMForCausalLM                                   | BF16/Online FP8       |
| THUDM/CodeGeex4-All-9B                          | CodeGeexForCausalLM                              | BF16/Online FP8       |
| chuhac/TeleChat2-35B                            | LlamaForCausalLM (TeleChat2 based on Llama arch) | BF16/Online FP8       |
| 01-ai/Yi1.5-34B-Chat                            | YiForCausalLM                                    | BF16/Online FP8       |
| deepseek-ai/DeepSeek-Coder-33B-base             | DeepSeekCoderForCausalLM                         | BF16/Online FP8       |
| meta-llama/Llama-2-13b-chat-hf                  | LlamaForCausalLM                                 | FP16/Online FP8       |
| Qwen/Qwen1.5-14B-Chat                           | QwenForCausalLM                                  | BF16/Online FP8       |
| Qwen/Qwen1.5-32B-Chat                           | QwenForCausalLM                                  | BF16/Online FP8       |
| RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic | LlamaForCausalLM                                 | FP8                   |

### Multimodal Language Models

| Model                         | Architecture                         | Dtype           |
| ----------------------------- | ------------------------------------ | --------------- |
| OpenGVLab/InternVL3_5-8B      | InternVLForConditionalGeneration     | BF16/Online FP8 |
| OpenGVLab/InternVL3_5-14B     | InternVLForConditionalGeneration     | BF16/Online FP8 |
| OpenGVLab/InternVL3_5-30B-A3B | InternVLForConditionalGeneration     | BF16/Online FP8 |
| OpenGVLab/InternVL3_5-38B     | InternVLForConditionalGeneration     | BF16/Online FP8 |
| meta-models/Muse-Glimmer-30B  | MuseGlimmerForConditionalGeneration  | BF16/Online FP8 |
| Qwen/Qwen2-VL-7B-Instruct     | Qwen2VLForConditionalGeneration      | BF16/Online FP8 |
| Qwen/Qwen2.5-VL-72B-Instruct  | Qwen2VLForConditionalGeneration      | BF16/Online FP8 |
| Qwen/Qwen2.5-VL-32B-Instruct  | Qwen2VLForConditionalGeneration      | BF16/Online FP8 |
| Qwen/Qwen3-VL-32B-Instruct    | Qwen3VLForConditionalGeneration      | BF16/Online FP8 |
| Qwen/Qwen3.5-35B-A3B          | Qwen3_5MoeForConditionalGeneration   | BF16/Online FP8 |
| Qwen/Qwen4-35B-A3B-FP8        | Qwen4MoeForConditionalGeneration     | FP8             |
| google/gemma-3-27b-it         | Gemma3ForConditionalGeneration       | BF16/Online FP8 |
| google/gemma-4-31B-it         | Gemma4ForConditionalGeneration       | BF16/Online FP8 |
| google/gemma-4-26B-A4B-it     | Gemma4ForConditionalGeneration       | BF16/Online FP8 |
| THUDM/GLM-4v-9B               | GLM4vForConditionalGeneration        | BF16/Online FP8 |
| openbmb/MiniCPM-V-4           | MiniCPMVForConditionalGeneration     | BF16/Online FP8 |

Qwen3.5 models on XPU use eager execution. MoE decode fusion is opt-in; see the
[configuration and supported deployments](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen3_5/xpu/specialized_decode/README.md).

Qwen4 on XPU is tested with the FP8 checkpoint on 4x Arc Pro B60 (`--tensor-parallel-size 4`)
and 2x Arc Pro B70 (`--tensor-parallel-size 2`), with a BF16 (`--kv-cache-dtype auto` or
`bfloat16`), FP8 (`fp8`) or NVFP4 (`nvfp4`) KV cache.

### Embedding and Reranker Language Models

| Model                   | Architecture                   | Dtype           |
| ----------------------- | ------------------------------ | --------------- |
| Qwen/Qwen3-Embedding-8B | Qwen3ForTextEmbedding          | BF16/Online FP8 |
| Qwen/Qwen3-Reranker-8B  | Qwen3ForSequenceClassification | BF16/Online FP8 |

## Experimental Models

### Reflection Beam 1.0

`BeamForCausalLM` runs on XPU with the official checkpoints
`reflection/Beam-1.0-501B-A23B` (BF16), `reflection/Beam-1.0-501B-A23B-FP8`
(compressed-tensors FP8) and `reflection/Beam-1.0-501B-A23B-NVFP4` (ModelOpt
NVFP4 routed experts), and with the DFlash2 drafter
`reflection/Beam-1.0-501B-A23B-DFlash2`. The `modelopt_fp4` quantization that
the generated quantization tables list for XPU covers Beam's routed experts
only: other ModelOpt NVFP4 MoE layers raise unless `--moe-backend` names a
backend, and ModelOpt NVFP4 linear layers raise.

```bash
vllm serve reflection/Beam-1.0-501B-A23B-FP8 \
    --tensor-parallel-size 8 \
    --speculative-config '{"method": "dflash", "model": "reflection/Beam-1.0-501B-A23B-DFlash2", "num_speculative_tokens": 7}'
```

- None of the checkpoints fits in the memory of an 8-card Intel® Arc™ Pro
  B-Series system yet, so no full model has run on XPU.
- The NVFP4 experts run a W4A16 Triton kernel: the activations stay BF16 instead
  of the checkpoint's NVFP4. This is an activation quantization fallback, which
  `VLLM_STRICT_QUANT_SCHEME=1` forbids. LoRA is not supported with NVFP4.
- The full-model accuracy and the DFlash2 acceptance rate on XPU are not
  validated yet.
