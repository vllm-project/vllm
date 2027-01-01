# Custom Logits Processors

This directory contains examples demonstrating how to use custom logits processors with vLLM's offline inference API. Logits processors allow you to modify the model's output distribution before sampling, enabling controlled generation behaviors like token masking, constrained decoding, and custom sampling strategies.

## Scripts

### `dry.py` — DRY repetition penalty

Implements the DRY (Don't Repeat Yourself) repetition penalty, ported from llama.cpp, as `DryState`, a custom logits processor. Requests turn it on through `SamplingParams.extra_args`, for example `{"dry_multiplier": 0.8}`. The example sends one prompt twice in one batch, once without DRY and once with it, and prints both outputs. `tests/v1/sample/test_dry.py` imports the processor from this file.

```bash
python examples/features/logits_processor/dry.py
```

### `utf8.py` — UTF-8 validity across token boundaries

Register `UTF8LogitsProcessor` with `LLM` and set `SamplingParams(extra_args={"utf8": True})` for each request that needs it. The example runs the same prompt with the processor off and on.

```bash
python examples/features/logits_processor/utf8.py
python examples/features/logits_processor/utf8.py --spec-decode
```

Use a Hugging Face ByteLevel BPE tokenizer with all 256 byte tokens and no byte fallback, such as Qwen2.5. The processor allows EOS only between characters and reserves enough tokens to finish the last character before `max_tokens`. For example, after bytes `E7 AE`, the byte `B1` completes 箱. A token containing the entire character would be invalid there.

The script prints the original bytes because the displayed text can hide an incomplete suffix. The mask can change which character is sampled at the cap. A literal U+FFFD is valid UTF-8.

The example skips requests with structured outputs, token allowlists, bad words, non-finite logit biases, thinking budgets, stop strings or non-special stop IDs. Use it without other token masks or forced tokens. External interruption can still leave a partial character.

## Key Concepts

- **Batch-level processing**: vLLM processes logits at the batch level for efficiency; see the [custom logits processors guide](../../../docs/features/custom_logitsprocs.md) for the interface.
- **`SamplingParams.extra_args`**: Use this to pass custom keyword arguments to your logits processor on a per-request basis (e.g., `target_token`).

## Further Reading

- [vLLM Sampling Parameters](https://docs.vllm.ai/en/latest/api/inference_params.html#sampling-parameters)
- [vLLM LLM API](https://docs.vllm.ai/en/latest/api/offline_inference/llm.html)
