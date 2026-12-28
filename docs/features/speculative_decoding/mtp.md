# MTP (Multi-Token Prediction)

MTP is a speculative decoding method where the target model includes native
multi-token prediction capability. Unlike draft-model-based methods, you do not
need to provide a separate draft model.

MTP is useful when:

- Your model natively supports MTP.
- You want model-based speculative decoding with minimal extra configuration.

## Gemma 4 Assistant Models

Gemma 4 assistant checkpoints use vLLM's Gemma 4 MTP path. They are not generic
draft models, even though they are passed through the `model` field in
`--speculative-config`.

Use `"method": "mtp"` when serving Gemma 4 with an assistant checkpoint:

```bash
vllm serve google/gemma-4-E2B-it \
    --tensor-parallel-size 1 \
    --max-model-len 8192 \
    --speculative-config '{"method":"mtp","model":"gg-hf-am/gemma-4-E2B-it-assistant","num_speculative_tokens":1}'
```

The E2B, E4B, 12B, 26B-A4B, and 31B Gemma 4 IT assistant checkpoints are supported.
Tower-based variants use `model_type: gemma4_assistant` and the encoder-free
Gemma 4 Unified variant (12B) uses `model_type: gemma4_unified_assistant`.
vLLM maps both to `Gemma4MTPModel` internally and wires the assistant layers
to share KV cache with the target model.

If an older vLLM release logs `SpeculativeConfig(method='draft_model', ...)`
for a Gemma 4 assistant checkpoint, that release is treating the assistant as a
generic draft model and may fail during initialization for multimodal Gemma 4
targets. Upgrade to a version with Gemma 4 MTP support instead.

## Offline Example

```python
from vllm import LLM, SamplingParams

prompts = ["The future of AI is"]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

llm = LLM(
    model="XiaomiMiMo/MiMo-7B-Base",
    tensor_parallel_size=1,
    speculative_config={
        "method": "mtp",
        "num_speculative_tokens": 1,
    },
)
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

## Online Example

```bash
vllm serve XiaomiMiMo/MiMo-7B-Base \
    --tensor-parallel-size 1 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

## Notes

- MTP only works for model families that support MTP in vLLM.
- `num_speculative_tokens` controls speculative depth. A small value like `1`
  is a good default to start with.
- If your model does not support MTP, use another method such as EAGLE or draft
  model speculation.
- When the MTP head shares the target's unquantized lm_head (most MTP models),
  `--quantization-config.draft_lm_head fp8_per_channel` (or `nvfp4_weight_only`)
  gives the drafter a quantized copy of that head without changing outputs. It
  helps most on bandwidth-bound GPUs with a large vocabulary; see
  [Quantizing the drafter's lm_head](../quantization/online.md#quantizing-the-drafters-lm_head)
  for its memory cost.

## Choosing a cache layout for GDN with ReplaySSM

For a single GPU with prefix caching, one MTP draft token and an explicit
`kv_cache_memory_bytes` budget, you can let vLLM choose the block size and
the number of GDN state groups at startup. Leave the block size and
`VLLM_KV_CACHE_LAYOUT` unset. The backend must support `BLNHC`.

For example, if eight requests each have 256 prompt tokens and typically
generate 48 tokens, add the following to your `LLM` arguments:

```python
additional_config = {
    "auto_replayssm": True,
    "replayssm_load": [[256, 48, 8]],
}
```

Each sample contains the prompt length, generated length and number of
outstanding requests. Supply up to 256 samples. Repeated samples carry
more weight. The planner estimates how many batches each layout needs
and keeps the default on ties. This estimate ignores prefix sharing and
kernel timings. A layout that avoids preemptions can still run slower.

To use observed requests, omit `replayssm_load`. The first run uses the
default layout. On clean shutdown the scheduler saves up to 256 samples
under `VLLM_CACHE_ROOT`. Each sample uses the peak number of outstanding
requests since the queue was last empty. The next startup reads the file.
Set `replayssm_profile_dir` to a separate directory for each service to
avoid overwriting another instance's history. The layout stays fixed
until restart. With only `gpu_memory_utilization`, vLLM keeps the default
because the memory profile runs after layout selection.
