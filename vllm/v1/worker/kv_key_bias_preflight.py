# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup check: a large layer-0 key bias under a quantized KV cache.

Some models carry a large bias on the key projection of their first attention
layer: the Qwen2 and Qwen2.5 families and their fine-tuned and distilled
derivatives. Under a quantized KV cache these models can answer retrieval
prompts at chance or worse. The engine still reports success. This holds for
`int4_per_token_head` (scaled per token and head), `nvfp4` (per block of 16
values) and `fp8` at its default scales.

Why: the bias adds the same offset to every cached key of that layer. That
offset, not the signal, sets the rounding step. For int4 and `nvfp4` the step
follows the scale, for `fp8` the floating-point exponent. So the signal rounds
away. The rotated query then reads noise.

Leaving the first layer unquantized (`--kv-cache-dtype-skip-layers 0`)
recovers most or, with `nvfp4`, part of the accuracy on Qwen2.5-7B and
Qwen2.5-1.5B. It does not on Qwen2.5-0.5B. That model answered 160 of 300
unquantized, 0 under `int4_per_token_head` and 5 with the first layer left
unquantized. On an RTX 5090 the setting cost the two larger models 2.1 to 2.6
percent of the quantized option's throughput.
On ROCm it can cost more (see the KV-cache quantization docs). With an FP8
cache on FlashAttention 3 that setting currently crashes for some models
(#65821).

What this check reads: the largest absolute key-bias entry on the slowest
rotating eighth of the rotary pairs of the first attention layer. Those dims
rotate least with position, so they carry the bias into every key almost
unchanged. Thirteen checkpoints have this statistic next to a retrieval count
under `int4_per_token_head`. Six collapsed (91.5 to 354), four held (7.75 to
27.4). StableLM-2-1.6B (36) answered 40 against 263 unquantized; its zephyr
fine-tune (36) held, 191 against 242. A Qwen2-7B fine-tune (46.25) kept 91 of
213. No surveyed checkpoint reads above 27.4 and below 34.5; the threshold is 30.
The check also warns on held models: the zephyr tune and four Qwen2.5-3B tunes (91.5).
A warning costs a verification run; a missed collapse, wrong answers.

The check only warns. It changes no behaviour. It is skipped when the cache
is not quantized, when layer 0 is already in the skip list, or when the first
attention layer has no key bias. It is also skipped when that layer's
attention op resolved an unquantized cache, as a skipped layer type does.
Encoder-only and encoder attention ops keep no KV cache and are passed over.
Under `int8_per_token_head` it warns above 432 (`KEY_BIAS_WARN_THRESHOLDS`).
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

KEY_BIAS_WARN_THRESHOLD: float = 30.0
"""The warning fires above this slowest-band |key bias|.

Measured: collapsed 91.5 to 354, the four below 30 held, StableLM-2-1.6B
lost most at 36 (module docstring). A constant, as the check only warns.
"""

KEY_BIAS_WARN_THRESHOLDS: dict[str, float] = {"int8_per_token_head": 432.0}
"""Cache dtypes whose threshold is not `KEY_BIAS_WARN_THRESHOLD`.

`int8_per_token_head` rounds each head in steps of its largest value / 127,
so it tolerates a larger bias. Qwen2.5-1.5B-Instruct (316) kept 97.0% of
retrieval answers under it. A CPU simulation scaled that model's layer-0
key bias: int8 kept 52 of 60 answers at 474 and 26 of 60 at 553 (60 of 60
unquantized). Qwen2-Math-1.5B and its Instruct model (512) kept 21 and 28
of 60 in the same simulation. Qwen2-1.5B-Instruct kept 60 of 60 as released
(432) and 44 of 60 with its bias scaled to 470. So the check warns above 432.
Nothing was measured between 432 and 470. At 395 the scaled
Qwen2.5-1.5B-Instruct kept 18 of 20 (20 of 20 unquantized).

Both thresholds (30 and 432) come from measurements. Measure again if a
dtype's rounding changes.
"""


def slowest_band_key_bias(
    k_bias: torch.Tensor,
    head_dim: int,
    rotary_dim: int | None = None,
    is_neox_style: bool = True,
) -> float:
    """Largest |bias| on the slowest-rotating eighth of the rotary pairs.

    `k_bias` is the key projection's bias for this rank, with shape
    `[num_kv_heads * head_dim]`.

    Rotary pairs are numbered by frequency: pair 0 rotates fastest and the
    last pair slowest. The slowest eighth is the last `rotary_dim // 16`
    pairs. Which two dims form a pair depends on the layout:

    - NeoX style: dim `d` pairs with `d + rotary_dim // 2`.
    - GPT-J style (interleaved): pair `j` is dims `2j` and `2j + 1`.

    Dims beyond `rotary_dim` (partial rotary) are not rotated and are not
    read.
    """
    if head_dim <= 0 or k_bias.numel() % head_dim != 0:
        raise ValueError(
            f"key bias of {k_bias.numel()} entries is not a whole number of "
            f"heads of head_dim {head_dim}"
        )
    rot = rotary_dim or head_dim
    rot = min(rot, head_dim)
    half = rot // 2
    band = max(half // 8, 1)
    pairs = range(half - band, half)
    if is_neox_style:
        dims = [d for p in pairs for d in (p, p + half)]
    else:
        dims = [d for p in pairs for d in (2 * p, 2 * p + 1)]
    heads = k_bias.detach().to(torch.float32).reshape(-1, head_dim)
    return float(heads[:, dims].abs().max().item())


def _qkv_split_sizes(
    module: torch.nn.Module, qkv: torch.nn.Module | None
) -> tuple[int | None, int | None]:
    """This rank's `(q_size, kv_size)` for an attention module's QKV split.

    Native vLLM attention stores both on the module. The Transformers backend's Hugging
    Face attention has neither; its QKV fuser leaves a `QKVParallelLinear` whose
    per-rank `num_heads`, `num_kv_heads` and `head_size` give them. That fallback needs
    `is_causal = True` (Hugging Face decoder attention), so vision encoders such as
    SigLIP are skipped. Returns `(None, None)` if neither source has both sizes.
    """
    q_size = getattr(module, "q_size", None)
    kv_size = getattr(module, "kv_size", None)
    if isinstance(q_size, int) and isinstance(kv_size, int):
        return q_size, kv_size
    if getattr(module, "is_causal", None) is not True:
        return None, None
    num_heads = getattr(qkv, "num_heads", None)
    num_kv_heads = getattr(qkv, "num_kv_heads", None)
    head_size = getattr(qkv, "head_size", None)
    if (
        isinstance(num_heads, int)
        and isinstance(num_kv_heads, int)
        and isinstance(head_size, int)
    ):
        return num_heads * head_size, num_kv_heads * head_size
    return None, None


def _hf_rotate_half_is_neox(module: torch.nn.Module) -> bool | None:
    """True if the modeling file's `rotate_half` is NeoX, False if it pairs
    other dims (e.g. Helium), None if the file has no usable `rotate_half`.

    `rotate_half` is not a documented Transformers interface: a modeling file
    that renames it gives None, and the walk then ends at its decoder attention
    without a warning.
    """
    import sys

    try:
        modeling = sys.modules[type(module).__module__]
        out = modeling.rotate_half(torch.arange(4.0)).tolist()
    except Exception:
        return None
    return out == [-2.0, -3.0, 0.0, 1.0]


def _attention_op_cache_dtype(module: torch.nn.Module) -> str | None:
    """The KV cache dtype the first vLLM attention op under `module` resolved,
    after `--kv-cache-dtype-skip-layers` (by index or by layer type). None
    without an op or when its dtype is not a string."""
    for child in module.children():
        if isinstance(getattr(child, "layer_name", None), str):
            dtype = getattr(child, "kv_cache_dtype", None)
            return dtype if isinstance(dtype, str) else None
    return None


def _attention_layer_index(module: torch.nn.Module) -> int | None:
    """The layer index in the name of vLLM's attention op under `module`.

    `--kv-cache-dtype-skip-layers` matches this index. None without an op;
    -1 when the name holds no single index."""
    from vllm.model_executor.models.utils import extract_layer_index

    for child in module.children():
        name = getattr(child, "layer_name", None)
        if isinstance(name, str):
            try:
                return extract_layer_index(name)
            except (AssertionError, ValueError):
                return -1  # unknown: not shown to be layer 0
    return None


def _first_attention_key_bias(
    model: torch.nn.Module,
) -> tuple[torch.Tensor, int, int | None, bool] | None:
    """The first attention layer's key bias and its head geometry, or None.

    Walks the module tree in registration order. Stops at the first module
    that has a `head_dim` and a key bias, in one of two forms:

    - a fused `qkv_proj`; the K slice is `bias[q_size : q_size + kv_size]`,
      with the sizes from `_qkv_split_sizes`;
    - a separate `k_proj`.

    The returned bias is the K slice this rank holds. Modules without a key
    bias (for example a `k_norm` design such as Qwen3) are passed over, so
    the result is None for such models.
    Encoder attention (an `MMEncoderAttention` child, `is_causal = False`, or
    no rotary at all without `is_causal = True`) is passed over. So is a
    module whose attention op keeps no KV cache (encoder-only or encoder
    attention). The first
    other module with a key bias decides. If its rotary layout is unknown
    (interleaved Hugging Face), the walk ends with None. So does partial
    rotary without an int `rotary_ndims`. So does a key bias that is not
    whole heads. That is a fused bias shorter than `q_size + kv_size`, or a
    `k_proj` bias whose length is not a multiple of `head_dim`. So is a
    fused bias without split sizes.
    """
    from vllm.model_executor.layers.attention import MMEncoderAttention
    from vllm.model_executor.layers.rotary_embedding.phi3_long_rope_scaled_rope import (
        Phi3LongRoPEScaledRotaryEmbedding,
    )
    from vllm.v1.attention.backend import AttentionType

    # as in Attention.get_kv_cache_config: these ops keep no KV cache
    no_kv_cache = (AttentionType.ENCODER_ONLY, AttentionType.ENCODER)
    for module in model.modules():
        head_dim = getattr(module, "head_dim", None)
        if not isinstance(head_dim, int) or head_dim <= 0:
            continue
        if any(isinstance(c, MMEncoderAttention) for c in module.children()):
            continue  # a multimodal encoder, e.g. Llama 4's vision tower
        if any(getattr(c, "attn_type", None) in no_kv_cache for c in module.children()):
            continue  # e.g. EncoderOnlyAttention (Llama with is_causal=False)
        if getattr(module, "is_causal", None) is False:
            continue  # Hugging Face encoder attention, e.g. SigLIP
        rotary = getattr(module, "rotary_emb", None)
        # Phi-3 long RoPE has no is_neox_style and accepts only NeoX. Any other
        # rotary_emb without it is not vLLM's: read it from the modeling file.
        is_phi3 = isinstance(rotary, Phi3LongRoPEScaledRotaryEmbedding)
        hf = rotary is None or not (is_phi3 or hasattr(rotary, "is_neox_style"))
        rope = getattr(getattr(module, "config", None), "rope_parameters", None)
        factor = rope.get("partial_rotary_factor", 1) if isinstance(rope, dict) else 1
        partial = isinstance(factor, (int, float)) and factor < 1
        rotary_dim = None if hf else getattr(rotary, "rotary_dim", None)
        if hf and partial:
            # Hugging Face NeoX partial rotary (StableLM, Phi); GLM has none
            rotary_dim = getattr(module, "rotary_ndims", None)
        if hf:
            is_neox = _hf_rotate_half_is_neox(module)
        elif is_phi3:
            is_neox = True
        else:
            assert rotary is not None  # hf is False only with a rotary_emb
            is_neox = bool(rotary.is_neox_style)
        qkv = getattr(module, "qkv_proj", None)
        bias = getattr(qkv, "bias", None) if qkv is not None else None
        q_size, kv_size = _qkv_split_sizes(module, qkv)
        k_bias: torch.Tensor | None = None
        if (
            isinstance(bias, torch.Tensor)
            and isinstance(q_size, int)
            and isinstance(kv_size, int)
        ):
            if bias.numel() >= q_size + kv_size:  # else too short: not read
                k_bias = bias[q_size : q_size + kv_size]
        else:
            k_proj = getattr(module, "k_proj", None)
            k_bias = getattr(k_proj, "bias", None) if k_proj is not None else None
            if not isinstance(k_bias, torch.Tensor):
                if not isinstance(bias, torch.Tensor):
                    continue  # no key bias, e.g. a k_norm design such as Qwen3
                k_bias = None  # a fused key bias without split sizes: not read
        if hf and is_neox is None:
            if getattr(module, "is_causal", None) is True:
                return None  # a decoder attention whose rotary layout is unknown
            continue  # no rotary at all, e.g. a SigLIP-style vision tower
        if hf and not is_neox:
            return None  # Hugging Face interleaved (Helium)
        if hf and partial and not isinstance(rotary_dim, int):
            return None  # partial rotary of unknown width (GLM)
        if k_bias is None or k_bias.numel() % head_dim:
            return None  # not whole heads; a later layer is not read
        if _attention_op_cache_dtype(module) == "auto":
            return None  # its cache is not quantized, e.g. a skipped layer type
        if _attention_layer_index(module) not in (None, 0):
            return None  # the first attention is not layer 0 (e.g. a hybrid model)
        return k_bias, head_dim, rotary_dim, bool(is_neox)
    return None


def _layer_zero_skipped(skip_layers: Iterable[str]) -> bool:
    return any(str(s).strip() == "0" for s in skip_layers)


def check_key_bias_under_quantized_kv(
    model: torch.nn.Module,
    kv_cache_dtype: str,
    kv_cache_dtype_skip_layers: Iterable[str] = (),
    threshold: float | None = None,
) -> float | None:
    """Warn once when a quantized KV cache meets a large layer-0 key bias.

    The check applies when the cache dtype is a quantized one, layer 0 is not
    in the skip list, and the first attention layer has a key bias. It then
    reads the slowest-band statistic and warns if it exceeds `threshold`
    (by default the dtype's entry in `KEY_BIAS_WARN_THRESHOLDS`, otherwise
    `KEY_BIAS_WARN_THRESHOLD`).

    Returns the statistic that was read, or None when the check did not
    apply, so callers and tests can see what the model measured.
    """
    if kv_cache_dtype in ("auto", "bfloat16", "float16", "half", "float32"):
        return None
    if threshold is None:
        threshold = KEY_BIAS_WARN_THRESHOLDS.get(
            kv_cache_dtype, KEY_BIAS_WARN_THRESHOLD
        )
    if _layer_zero_skipped(kv_cache_dtype_skip_layers):
        return None
    # a multimodal model's vision tower can be registered before its language
    # model; read layer 0 of the language model itself
    get_lm = getattr(model, "get_language_model", None)
    try:
        language_model = get_lm() if callable(get_lm) else None
    except NotImplementedError:  # e.g. a pooling model without one
        language_model = None
    if isinstance(language_model, torch.nn.Module):
        # the Transformers backend's wrapper shares the multimodal model's
        # submodules (the same _modules); walk its text `model` then
        shared = language_model._modules is model._modules
        text_model = getattr(language_model, "model", None) if shared else None
        is_text = isinstance(text_model, torch.nn.Module)
        model = text_model if is_text else language_model
    found = _first_attention_key_bias(model)
    if found is None:
        return None
    k_bias, head_dim, rotary_dim, is_neox = found
    try:
        stat = slowest_band_key_bias(k_bias, head_dim, rotary_dim, is_neox)
    except ValueError as exc:
        logger.debug("key-bias preflight skipped: %s", exc)
        return None
    if stat > threshold:
        logger.warning_once(
            "The first attention layer has a key bias of %.1f on its slowest "
            "rotary band (threshold %.0f). Models with such a bias (the Qwen2 "
            "and Qwen2.5 families, their derivatives, StableLM-2) can lose most "
            "of their accuracy under kv_cache_dtype=%s: the bias dominates "
            "the quantization of every cached key in that layer. Keeping layer 0 "
            "unquantized recovers most or, with nvfp4, part of it on some of "
            "them (on an RTX 5090 it cost two Qwen2.5 models 2.1 to 2.6 percent of "
            "throughput with int4_per_token_head; on other hardware it can cost "
            "more), but Qwen2.5-0.5B stayed near 0 with int4_per_token_head: "
            "try --kv-cache-dtype-skip-layers 0 (with an "
            "FP8 cache on FlashAttention 3 this currently crashes for some "
            "models, see vllm-project/vllm#65821). Either way, verify your "
            "workload against the unquantized cache before serving, and leave "
            "the KV cache unquantized if the accuracy is not restored.",
            stat,
            threshold,
            kv_cache_dtype,
            scope="global",  # tensor parallel: rank 0's own K heads only
        )
    else:
        logger.debug(
            "key-bias preflight: slowest-band |key bias| %.1f under "
            "kv_cache_dtype=%s (threshold %.0f)",
            stat,
            kv_cache_dtype,
            threshold,
        )
    return stat
