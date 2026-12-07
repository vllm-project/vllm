# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy

import torch
import torch.nn as nn

from vllm.config import CacheConfig, ParallelConfig, VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.kv_cache_interface import get_kv_quant_mode
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    _should_share,
    get_target_lm_head,
    maybe_share_target_embed,
)

logger = init_logger(__name__)


def resolve_dflash_kv_cache_dtype(vllm_config: VllmConfig) -> str | None:
    """Resolve KV cache dtype for a DFlash/DFlash2 drafter.

    Explicit ``speculative_config.kv_cache_dtype`` always wins. Otherwise
    target NVFP4 formats (``nvfp4``, ``nvfp4_4over6``) fall back to ``"auto"``
    (draft model dtype) because FlashAttention/TritonAttention reject NVFP4 and
    FlashInfer rejects non-causal NVFP4 attention.
    """
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    if speculative_config.kv_cache_dtype is not None:
        return speculative_config.kv_cache_dtype
    target_cache_dtype = getattr(vllm_config.cache_config, "cache_dtype", None)
    if (
        target_cache_dtype is not None
        and get_kv_quant_mode(target_cache_dtype).is_nvfp4
    ):
        return "auto"
    return target_cache_dtype


def _draft_cache_config(vllm_config: VllmConfig) -> CacheConfig:
    cache_config = vllm_config.cache_config
    target_cache_dtype = getattr(cache_config, "cache_dtype", None)
    draft_cache_dtype = resolve_dflash_kv_cache_dtype(vllm_config)
    if draft_cache_dtype is None or draft_cache_dtype == target_cache_dtype:
        return cache_config
    if vllm_config.speculative_config.kv_cache_dtype is None:
        logger.info_once(
            "DFlash drafter does not inherit target NVFP4 KV cache (%s); "
            "falling back to kv_cache_dtype=%r.",
            target_cache_dtype,
            draft_cache_dtype,
        )
    # Shallow copy instead of replace(): replace() rebuilds CacheConfig and
    # drops init=False state such as kv_cache_layout and
    # user_specified_block_size.
    draft_cache_config = copy.copy(cache_config)
    draft_cache_config.cache_dtype = draft_cache_dtype
    return draft_cache_config


def with_draft_dtype(vllm_config: VllmConfig, dtype: torch.dtype) -> VllmConfig:
    """A shallow copy of `vllm_config` whose model_config reports `dtype`.

    The draft also reads target facts (layer count, vocab size) from this
    model_config, so only its dtype is swapped."""
    if vllm_config.model_config.dtype == dtype:
        return vllm_config
    model_config = copy.copy(vllm_config.model_config)
    model_config.dtype = dtype
    vllm_config = copy.copy(vllm_config)
    vllm_config.model_config = model_config
    return vllm_config


def draft_parallel_config(
    parallel_config: ParallelConfig, draft_tensor_parallel_size: int
) -> ParallelConfig:
    """The target's parallel config at the draft's TP size: at
    `draft_tensor_parallel_size=1` the draft is replicated on every TP rank.

    The target's `dbo_schedule` describes the target's topology: under pure TP
    it is `all-reduce-overlap` (filled in even with DBO off), which
    `ParallelConfig` rejects below TP 2, so a draft at another TP size
    re-resolves it. The draft forward is never microbatched.
    """
    if draft_tensor_parallel_size == parallel_config.tensor_parallel_size:
        return parallel_config
    return replace(
        parallel_config,
        tensor_parallel_size=draft_tensor_parallel_size,
        dbo_schedule=None,
    )


def load_dflash_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.models.qwen3_dflash import (
        dflash_has_any_non_causal,
    )

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    # Select an attention backend that supports the drafter's attention: mixing
    # a non-causal layer onto a causal-only backend would fail.
    draft_vllm_config = replace(
        vllm_config,
        parallel_config=draft_parallel_config(
            vllm_config.parallel_config,
            speculative_config.draft_tensor_parallel_size
            or vllm_config.parallel_config.tensor_parallel_size,
        ),
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=speculative_config.attention_backend,
        ),
        cache_config=_draft_cache_config(vllm_config),
        load_config=get_draft_load_config(vllm_config),
    )
    draft_vllm_config = speculative_config.apply_draft_eplb_overrides(draft_vllm_config)
    # Build the draft's weights and KV cache in its own dtype (see
    # DFlashSpeculatorConfig.resolve_draft_dtype); a no-op when it matches the
    # target's.
    draft_vllm_config = with_draft_dtype(draft_vllm_config, draft_model_config.dtype)
    with set_model_tag("dflash_head"):
        dflash_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    # MuseGlimmerForCausalLM marks its inner MuseGlimmerModel as the language
    # model, so get_language_model() already returns the inner module and has
    # no .model of its own.
    target_inner = getattr(target_language_model, "model", target_language_model)
    draft_inner = dflash_model.model

    maybe_share_target_embed(dflash_model, draft_inner, target_inner)

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(dflash_model, "lm_head", None)
    if (
        target_lm_head is not None
        and not getattr(dflash_model.config, "has_own_lm_head", False)
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        if draft_lm_head is not None:
            del dflash_model.lm_head
        dflash_model.lm_head = target_lm_head
        # The shared head keeps the target's head dtype when the draft runs in
        # its own dtype; DFlashSpeculator.to_head_dtype casts its input.
        for module in dflash_model.modules():
            if isinstance(module, LogitsProcessor):
                module.head_dtype = vllm_config.model_config.head_dtype

    return dflash_model
