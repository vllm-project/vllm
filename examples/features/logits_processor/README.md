# Custom Logits Processors

This directory contains examples demonstrating how to use custom logits processors with vLLM's offline inference API. Logits processors allow you to modify the model's output distribution before sampling, enabling controlled generation behaviors like token masking, constrained decoding, and custom sampling strategies.

## Scripts

### `dry.py` — DRY repetition penalty

Implements the DRY (Don't Repeat Yourself) repetition penalty, ported from llama.cpp, as `DryState`, a custom logits processor. Requests turn it on through `SamplingParams.extra_args`, for example `{"dry_multiplier": 0.8}`. The example sends one prompt twice in one batch, once without DRY and once with it, and prints both outputs. `tests/v1/sample/test_dry.py` imports the processor from this file.

```bash
python examples/features/logits_processor/dry.py
```

### `ban_after_trigger.py` — stateful processor under speculative decoding

Implements `BanAfterTriggerLogitsProcessor`, which bans a set of tokens once a request has generated its trigger token. Requests turn it on through `SamplingParams.extra_args`, for example `{"trigger_token": 4, "banned_token_ids": [5, 20]}`. It keeps per-request state from committed tokens only and handles the draft rows of speculative decoding, recycled slots and resumption after preemption. It refuses batch-sharded sampling. The script picks the trigger and banned tokens from a greedy run without the processor, runs again with it, and exits with status 1 if a banned token follows the trigger, or if the check would be vacuous (no trigger generated, or no draft tokens under speculative decoding). `tests/v1/sample/test_ban_after_trigger.py` imports the processor from this file.

```bash
python examples/features/logits_processor/ban_after_trigger.py
python examples/features/logits_processor/ban_after_trigger.py \
    --speculative-config '{"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 4, "prompt_lookup_min": 2}'
```

## Key Concepts

- **Batch-level processing**: vLLM processes logits at the batch level for efficiency; see the [custom logits processors guide](../../../docs/features/custom_logitsprocs.md) for the interface.
- **`SamplingParams.extra_args`**: Use this to pass custom keyword arguments to your logits processor on a per-request basis (e.g., `target_token`).

## Further Reading

- [vLLM Sampling Parameters](https://docs.vllm.ai/en/latest/api/inference_params.html#sampling-parameters)
- [vLLM LLM API](https://docs.vllm.ai/en/latest/api/offline_inference/llm.html)
