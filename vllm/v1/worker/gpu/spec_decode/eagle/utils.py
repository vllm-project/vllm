# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy

import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.config.quantization import QuantSpec
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.layers.quantization.online.lm_head import (
    quantized_lm_head_copy,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.utils.mem_utils import device_memory_info


def _should_share(eagle: nn.Module, flag: str, draft, target) -> bool:
    """Share unless the draft declares its own copy that differs from the target.

    A draft that declares its own copy but has no top-level one (e.g. MTP
    heads stored per layer) keeps it.
    """
    if not getattr(eagle, flag, False):
        return True
    if draft is None or target is None:
        return False
    # A quantized layer registers packed weights (`weight_packed`, `qweight`,
    # ...) instead of `weight`, or stores it in 8 bits or fewer, so the two
    # copies cannot be compared. Keep the draft's own copy rather than assuming
    # it matches the target.
    w = getattr(draft, "weight", None)
    target_w = getattr(target, "weight", None)
    if not isinstance(w, torch.Tensor) or not isinstance(target_w, torch.Tensor):
        return False
    if w.element_size() < 2 or target_w.element_size() < 2:
        return False
    # torch.equal on GPU allocates a bool mask the size of the input.
    # Use the faster GPU path when there is plenty of headroom;
    # otherwise compare on CPU.
    if w.is_cuda and device_memory_info(w.device)[0] < w.numel() * 2:
        return torch.equal(w.cpu(), target_w.cpu())
    return torch.equal(w, target_w)


def share_target_lm_head(
    draft_model: nn.Module,
    target_lm_head: nn.Module | None,
    quantization: QuantSpec | None,
    can_share: bool = True,
) -> nn.Module | None:
    """Install the target lm_head, or its quantized copy, on a drafter that
    shares it. Returns the installed head, or None if the drafter keeps its own.
    """
    if quantization is not None and getattr(
        draft_model, "quantizes_own_lm_head", False
    ):
        # The drafter built its own lm_head with this quantization.
        return None
    draft_lm_head = getattr(draft_model, "lm_head", None)
    if not (
        can_share
        and target_lm_head is not None
        and _should_share(draft_model, "has_own_lm_head", draft_lm_head, target_lm_head)
    ):
        if quantization is not None:
            raise ValueError(
                "draft_lm_head_quantization needs a drafter that shares the "
                "target lm_head."
            )
        return None
    head = target_lm_head
    if quantization is not None:
        head = quantized_lm_head_copy(target_lm_head, quantization)
    if draft_lm_head is not None:
        del draft_model.lm_head
    draft_model.lm_head = head
    return head


def get_target_lm_head(target_model: nn.Module, target_language_model: nn.Module):
    """The target's lm_head — from get_language_model() for
    *ForConditionalGeneration targets, else the top-level module."""
    return getattr(target_language_model, "lm_head", None) or getattr(
        target_model, "lm_head", None
    )


def _is_rebased(embed: nn.Module | None) -> bool:
    """Whether the Transformers backend rebased this `nn.Embedding` subclass on
    `VocabParallelEmbedding`, keeping a `forward` which may scale or normalize."""
    return isinstance(embed, VocabParallelEmbedding) and isinstance(embed, nn.Embedding)


def share_embedding_table(
    target_embed: nn.Module, draft_embed: nn.Module | None = None
) -> nn.Module:
    """The embedding to share with a drafter.

    A rebased embedding may scale (Gemma 4) or normalize (Muse Glimmer) its rows. Their
    native versions do that outside of `embed_tokens`, so native drafters expect a plain
    lookup. A drafter on the Transformers backend shares the module itself: Inkling's
    MTP layers need the normalized rows (see `backbone_embed_norm` in the native one).
    """
    if not _is_rebased(target_embed) or _is_rebased(draft_embed):
        return target_embed

    shared = copy.copy(target_embed)
    shared.__class__ = VocabParallelEmbedding
    # Both share one parameter dict, which a layerwise reload of the drafter would empty
    shared._skip_layerwise_reload = True
    return shared


def maybe_share_target_embed(
    draft_model: nn.Module, draft_inner: nn.Module, target_inner: nn.Module
) -> None:
    """Share the target input embedding with the drafter when needed."""
    target_embed = getattr(target_inner, "embed_tokens", None) or getattr(
        target_inner, "embedding", None
    )
    if isinstance(target_embed, PPMissingLayer):
        target_embed = None
    # The drafter does not use the target's LoRA adapter.
    if isinstance(target_embed, BaseLayerWithLoRA):
        target_embed = target_embed.base_layer
    draft_embed = getattr(draft_inner, "embed_tokens", None)

    if target_embed is None:
        if hasattr(draft_inner, "embed_tokens") and not getattr(
            draft_model, "has_own_embed_tokens", False
        ):
            raise RuntimeError(
                f"{type(draft_model).__name__} needs the target input embedding, "
                "but it is unavailable on this PP stage"
            )
        return

    if _should_share(draft_model, "has_own_embed_tokens", draft_embed, target_embed):
        if draft_embed is not None:
            del draft_inner.embed_tokens
        draft_inner.embed_tokens = share_embedding_table(target_embed, draft_embed)


def load_eagle_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    from vllm.compilation.backends import set_model_tag

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    vllm_config = speculative_config.apply_draft_overrides(vllm_config)
    draft_load_config = get_draft_load_config(vllm_config)
    if draft_load_config is not vllm_config.load_config:
        vllm_config = replace(vllm_config, load_config=draft_load_config)
    with set_model_tag("eagle_head"):
        eagle_model = get_model(
            vllm_config=vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_inner = target_language_model.model
    draft_inner = eagle_model.model

    maybe_share_target_embed(eagle_model, draft_inner, target_inner)

    draft_head = share_target_lm_head(
        eagle_model,
        get_target_lm_head(target_model, target_language_model),
        speculative_config.draft_lm_head_quantization,
    )
    if draft_head is not None:
        # MTP layers route logits through layer.shared_head.head, not
        # eagle_model.lm_head, so the per-layer copies need fixing up too.
        layers = getattr(draft_inner, "layers", None)
        if layers is not None:
            items = layers.values() if isinstance(layers, nn.ModuleDict) else layers
            for layer in items:
                sh = getattr(layer, "shared_head", None)
                if sh is not None and hasattr(sh, "head"):
                    del sh.head
                    sh.head = draft_head

    # MTP shares topk_indices_buffer with the target model. We update
    # every module in the draft that holds a buffer reference so that
    # the per-layer indexer and sparse-attention backends all point to
    # the target's buffer.
    if hasattr(target_inner, "topk_indices_buffer"):
        target_buffer = target_inner.topk_indices_buffer
        if target_buffer is not None:
            for _, module in draft_inner.named_modules():
                if hasattr(module, "topk_indices_buffer"):
                    module.topk_indices_buffer = target_buffer

    if speculative_config.method == "mtp":
        configure_mtp_draft = getattr(
            target_language_model, "configure_mtp_draft", None
        )
        if configure_mtp_draft is not None:
            configure_mtp_draft(eagle_model)

    return eagle_model
