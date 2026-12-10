# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Begin and complete a checkpoint-format weight update in the reload mode
the model's cold start fixed."""

import torch

from vllm.config import ModelConfig

from .direct import begin_direct_reload, finish_direct_reload, reloads_directly
from .layerwise import finalize_layerwise_reload, initialize_layerwise_reload

__all__ = [
    "check_reload_supported",
    "finish_reload",
    "start_reload",
    "weight_update_active",
    "weight_update_reason",
]


_weight_update_active = False


def weight_update_active() -> bool:
    """Whether a weight update is running, when one `load_weights` call may hold
    only part of the checkpoint. Process-wide, so a module nested in the model
    passed to `start_reload` sees it too."""
    return _weight_update_active


def weight_update_reason(config) -> str | None:
    """The engine feature that updates weights after load (weight transfer,
    sleep mode), or None. Quant methods that refuse weight reloads
    (`check_weight_reload`) refuse these features at load."""
    if getattr(config, "weight_transfer_config", None) is not None:
        return "weight transfer"
    # Sleep level 2 discards the weights, and the reload after wake-up is not
    # supported. Sleep mode is engine-wide: a draft model's own ModelConfig
    # does not carry the target's flag, so check every model.
    spec = getattr(config, "speculative_config", None)
    models = (
        getattr(config, "model_config", None),
        getattr(spec, "target_model_config", None),
        getattr(spec, "draft_model_config", None),
    )
    if any(getattr(m, "enable_sleep_mode", False) for m in models):
        return "sleep mode"
    return None


def check_reload_supported(model: torch.nn.Module) -> None:
    """Refuse a weight update before it writes anything when a quant method
    cannot follow one (`check_weight_reload` raises)."""
    for module in model.modules():
        # The quant method, and the NVFP4 dense hybrid kernel of a linear layer
        # (any NVFP4 quant method can select it).
        for owner in (
            getattr(module, "quant_method", None),
            getattr(module, "nvfp4_hybrid_kernel", None),
        ):
            check = getattr(owner, "check_weight_reload", None)
            if check is not None:
                check()


def start_reload(model: torch.nn.Module) -> None:
    """Begin a weight update in the configured mode."""
    global _weight_update_active
    check_reload_supported(model)
    if reloads_directly(model):
        begin_direct_reload(model)
    else:
        initialize_layerwise_reload(model)
    _weight_update_active = True


def finish_reload(
    model: torch.nn.Module, model_config: ModelConfig, device: torch.device
) -> None:
    """Complete the weight update `start_reload` began."""
    global _weight_update_active
    _weight_update_active = False
    if reloads_directly(model):
        finish_direct_reload(model, model_config, device)
    else:
        finalize_layerwise_reload(model, model_config)
