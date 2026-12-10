# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any, cast

import torch
import torch.nn as nn

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.model_executor.layers.attention import Attention, CrossAttention
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.interface import ModelState


def init_model_state(
    vllm_config: VllmConfig,
    model: nn.Module,
    encoder_cache: EncoderCache | None,
    device: torch.device,
) -> ModelState:
    """Core's state for the model's kind, dispatching to the hooks a `Model`
    (or the `Model` its wrapper returns from `get_language_model()`) overrides."""
    from vllm.models.model import Model, language_model_of

    outer = model if isinstance(model, Model) else None
    language_model = language_model_of(model)
    inner = (
        language_model
        if isinstance(language_model, Model) and language_model is not model
        else None
    )
    cls = resolve_model_state_cls(vllm_config, model)
    if outer is not None or inner is not None:
        from vllm.v1.worker.gpu.model_states.dispatch import dispatching

        cls = dispatching(
            cls, type(outer) if outer else None, type(inner) if inner else None
        )

    # Reject enable_prompt_embeds for states that would silently ignore it; a
    # model's own value is known once bound.
    prompt_embeds = vllm_config.model_config.enable_prompt_embeds
    if prompt_embeds and not cls.supports_prompt_embeds:
        raise ValueError(f"--enable-prompt-embeds not supported with {cls.__name__}.")
    state = cls(vllm_config, model, encoder_cache, device)
    if outer is not None or inner is not None:
        cast(Any, state).bind(outer, inner)
        if prompt_embeds and not state.supports_prompt_embeds:
            raise ValueError(
                f"--enable-prompt-embeds not supported with {cls.__name__}."
            )
    return state


def resolve_model_state_cls(
    vllm_config: VllmConfig, model: nn.Module
) -> type[ModelState]:
    # Cross-attention encoder-decoder models (Whisper, CohereASR, NemotronParse, ...)
    if any(isinstance(m, CrossAttention) for m in model.modules()):
        from vllm.v1.worker.gpu.model_states.encoder_decoder import (
            EncoderDecoderModelState,
        )

        return EncoderDecoderModelState

    # Encoder-only attention is non-causal and needs no KV cache.
    if any(
        layer.attn_type == AttentionType.ENCODER_ONLY
        for layer in get_layers_from_vllm_config(vllm_config, Attention).values()
    ):
        from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState

        return EncoderOnlyModelState

    if vllm_config.model_config.is_hybrid or vllm_config.model_config.is_attention_free:
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

        return MambaHybridModelState

    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    return DefaultModelState
