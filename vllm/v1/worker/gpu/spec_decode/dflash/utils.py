# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy

import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace, set_current_vllm_config
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    get_target_lm_head,
    maybe_share_target_embed,
    share_target_lm_head,
)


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
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=speculative_config.attention_backend,
        ),
        cache_config=(
            replace(
                vllm_config.cache_config,
                cache_dtype=speculative_config.kv_cache_dtype,
            )
            if speculative_config.kv_cache_dtype is not None
            else vllm_config.cache_config
        ),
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
    kc = vllm_config.kernel_config
    prev_per_quant = kc.linear_backend_per_quant
    if (
        speculative_config.draft_lm_head_quantization is not None
        and current_platform.is_device_capability_family(120)
        and kc.linear_backend == "auto"
        and (prev_per_quant is None or "nvfp4_w4a16" not in prev_per_quant)
        and has_humming()
    ):
        merged = dict(prev_per_quant) if prev_per_quant is not None else {}
        merged["nvfp4_w4a16"] = "humming"
        kc.linear_backend_per_quant = merged
    try:
        with set_current_vllm_config(vllm_config):
            installed_head = share_target_lm_head(
                dflash_model,
                target_lm_head,
                speculative_config.draft_lm_head_quantization,
                can_share=not getattr(dflash_model.config, "has_own_lm_head", False),
            )
    finally:
        kc.linear_backend_per_quant = prev_per_quant

    if installed_head is not None:
        # The shared head keeps the target's head dtype when the draft runs in
        # its own dtype; DFlashSpeculator.to_head_dtype casts its input.
        for module in dflash_model.modules():
            if isinstance(module, LogitsProcessor):
                module.head_dtype = vllm_config.model_config.head_dtype

    return dflash_model
