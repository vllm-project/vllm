# Qwen3 RDNA Dense Specialized Decode

Current scope of the Qwen3 RDNA dense specialized decode path:

- model architecture:
    - Qwen3 1.7B shape
    - `hidden_size=2048`
    - `intermediate_size=6144`
    - `num_hidden_layers=28`
    - `num_attention_heads=16`
    - `num_key_value_heads=8`
    - `head_dim=128`
    - `qk_norm=True`
    - `hidden_act="silu"`
- device:
    - ROCm
    - `gfx1151`
- parallelism:
    - `TP=1`
    - `PP=1`
    - `DP=1`
    - no context parallel decode/prefill split
- precision:
    - BF16 model weights
    - BF16 activations
    - BF16 KV cache
- decode routing:
    - single request
    - single decode token
    - eager-only
    - async scheduling disabled

## Enablement

The path is model-owned and opt-in through the existing vLLM monokernel switch:

- `kernel_config.monokernel=True`

When monokernel is disabled, Qwen3 runs the stock path.

## Supported cache contract

The current specialized path is qualified only for the ROCm paged BF16 cache
layout already used by the stock ROCm attention backend.

Python-side cache binding rejects unsupported or mixed layouts before native
bind.

## Fallback and refusal

- monokernel disabled:
    - stock vLLM
- monokernel enabled but deployment unsupported:
    - explicit initialization error
- monokernel enabled, deployment supported, step unsupported:
    - stock execution for that decode request
    - once a decode request falls back on stock, the remaining decode steps of
      that request stay on stock until the next prefill resets the path
- native setup failure after specialized routing:
    - explicit error

## Current limitations

- eager-only
- no async scheduling
- no prefix caching
- no KV transfer/rebinding
- no KV or weight offloading
- no quantization
- no LoRA
- no speculative decoding
- no expert parallelism
- no graph-mode qualification yet
- native backend integration is ROCm-only and currently exposes a small
  handle-based `_rocm_C` operator surface for create/bind/launch/status

## Validation status

Current validation artifacts for this follow-up work are maintained outside the
production source diff under:

- `reports/pr70237_validation/`

That report set is the source of truth for:

- numerical investigation
- KV-cache interoperability findings
- synchronization findings
- current performance evidence
