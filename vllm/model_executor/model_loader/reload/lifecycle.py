# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Begin, complete or abort a checkpoint-format weight update in the mode
selected at model load."""

from collections.abc import Generator
from contextlib import contextmanager

import torch

from vllm.config import ModelConfig

from .direct import (
    abort_direct_reload,
    begin_direct_reload,
    finish_direct_reload,
    reloads_directly,
)
from .layerwise import (
    abort_layerwise_reload,
    finalize_layerwise_reload,
    initialize_layerwise_reload,
)
from .staging import check_not_staging

__all__ = [
    "abort_reload",
    "finish_reload",
    "maybe_rewrap_lora",
    "maybe_unwrap_lora",
    "start_reload",
    "unwrapped_lora",
    "weight_update_active",
]


_weight_update_active = False


def weight_update_active() -> bool:
    """Whether a weight update is running, when one `load_weights` call may hold
    only part of the checkpoint. Process-wide, so a module nested in the model
    passed to `start_reload` sees it too."""
    return _weight_update_active


def maybe_unwrap_lora(model: torch.nn.Module) -> None:
    """Put LoRA-wrapped layers back in place, so the update sees the module
    tree, and the parameter names, that cold start loaded."""
    from vllm.lora.layers import BaseLayerWithLoRA

    if "_lora_wrapped" in model.__dict__:  # an unfinished update unwrapped it
        return
    wrapped = [
        (parent, name, child)
        for parent in model.modules()
        for name, child in parent._modules.items()
        if isinstance(child, BaseLayerWithLoRA)
    ]
    for parent, name, wrapper in wrapped:
        parent._modules[name] = wrapper.base_layer
    model._lora_wrapped = wrapped


def maybe_rewrap_lora(model: torch.nn.Module) -> None:
    for parent, name, wrapper in model.__dict__.pop("_lora_wrapped", ()):
        parent._modules[name] = wrapper


@contextmanager
def unwrapped_lora(model: torch.nn.Module) -> Generator[None, None, None]:
    maybe_unwrap_lora(model)
    try:
        yield
    finally:
        maybe_rewrap_lora(model)


def start_reload(model: torch.nn.Module) -> None:
    """Begin a weight update in the configured mode."""
    global _weight_update_active
    check_not_staging("start_reload")
    maybe_unwrap_lora(model)
    if reloads_directly(model):
        begin_direct_reload(model)
    else:
        initialize_layerwise_reload(model)
    _weight_update_active = True


def finish_reload(
    model: torch.nn.Module,
    model_config: ModelConfig,
    device: torch.device,
    allow_partial: bool = False,
) -> None:
    """Complete the weight update `start_reload` began."""
    global _weight_update_active
    _weight_update_active = False
    if reloads_directly(model):
        finish_direct_reload(model, model_config, device, allow_partial)
    else:
        finalize_layerwise_reload(model, model_config)
    maybe_rewrap_lora(model)


def abort_reload(model: torch.nn.Module) -> None:
    """Undo a weight update `start_reload` began that will not finish.

    Layerwise reload restores layers still loading. Direct reload keeps any
    writes already made. A full resend brings all weights to the same version.
    """
    global _weight_update_active
    _weight_update_active = False
    if reloads_directly(model):
        abort_direct_reload(model)
    else:
        abort_layerwise_reload(model)
    maybe_rewrap_lora(model)
