# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from copy import copy
from pathlib import Path
from struct import error as StructError

import torch.nn as nn
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from vllm.config import SpeculativeConfig, VllmConfig, replace
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.transformers_utils.config import get_safetensors_params_metadata
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    _should_share,
    get_target_lm_head,
    maybe_share_target_embed,
)


def _infer_dflash2_vocab_sharing(
    spec: SpeculativeConfig, load_format: str
) -> SpeculativeConfig:
    draft = spec.draft_model_config
    config = draft.hf_config
    if "DFlash2DraftModel" not in draft.architectures or load_format not in (
        "auto",
        "hf",
        "safetensors",
    ):
        return spec

    from vllm.model_executor.models.qwen3_dflash import dflash_vocab_module_ownership

    unknown = [
        module
        for module in ("embed_tokens", "lm_head")
        if dflash_vocab_module_ownership(config, module) is None
    ]
    if not unknown:
        return spec

    try:
        # Use the index when present: local shards can be in subdirectories.
        index = (
            get_hf_file_to_dict(SAFE_WEIGHTS_INDEX_NAME, draft.model, draft.revision)
            if (Path(draft.model) / SAFE_WEIGHTS_INDEX_NAME).is_file()
            else None
        )
        metadata = (
            index["weight_map"]
            if index is not None
            else get_safetensors_params_metadata(draft.model, revision=draft.revision)
        )
    except (KeyError, OSError, StructError, ValueError):
        return spec
    if not metadata or not metadata.keys() - {"__metadata__"}:
        return spec
    shared = {
        f"has_own_{module}": False
        for module in unknown
        if not any(module in name.split(".") for name in metadata)
    }
    if not shared:
        return spec

    # Keep the inferred flags local to this load.
    config = copy(config)
    config.dflash_config = {**config.dflash_config, **shared}
    draft = copy(draft)
    draft.hf_config = config
    spec = copy(spec)
    spec.draft_model_config = draft
    return spec


def load_dflash_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.models.qwen3_dflash import (
        dflash_has_any_non_causal,
        dflash_vocab_module_ownership,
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
    draft_spec = _infer_dflash2_vocab_sharing(
        speculative_config, draft_vllm_config.load_config.load_format
    )
    draft_vllm_config.speculative_config = draft_spec
    with set_model_tag("dflash_head"):
        dflash_model = get_model(
            vllm_config=draft_vllm_config,
            model_config=draft_spec.draft_model_config,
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
        and dflash_vocab_module_ownership(dflash_model.config, "lm_head") is not True
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        if draft_lm_head is not None:
            del dflash_model.lm_head
        dflash_model.lm_head = target_lm_head

    return dflash_model
