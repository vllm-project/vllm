# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gates zentorch CPU linear dispatch on platform/op availability."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

__all__ = [
    "has_zentorch_op",
    "is_zentorch_moe_config_supported",
    "is_zentorch_moe_supported",
    "zentorch_layer_is_reloading",
    "zentorch_weight_prepack_enabled",
    "_ZENTORCH_MOE_ACTIVATIONS",
]

logger = init_logger(__name__)


_ZENTORCH_MOE_ACTIVATIONS = frozenset({"gelu", "gelu_tanh", "silu", "swigluoai"})


def _moe_activation_to_str(activation: object) -> str:
    """Normalize activation to a lowercase string (enum-safe)."""
    if hasattr(activation, "value"):
        return str(activation.value).lower()
    return str(activation).lower()


def has_zentorch_op(op_names: list[str]) -> bool:
    """Return `True` when running on Zen CPU with all named ops registered."""
    if not op_names:
        raise ValueError("has_zentorch_op requires at least one op name")
    if not current_platform.is_zen_cpu():
        return False
    ns = getattr(torch.ops, "zentorch", None)
    if ns is None:
        return False
    return all(hasattr(ns, op_name) for op_name in op_names)


def zentorch_weight_prepack_enabled(op_names: list[str]) -> bool:
    """Return `True` when a quantized weight is prepacked at load time.

    Uses the knob of the bf16 Zen prepack, `VLLM_ZENTORCH_WEIGHT_PREPACK`
    (default on), and needs every op in `op_names`. Off under direct reload: it
    writes the checkpoint back into the weight's storage and reruns
    `process_weights_after_loading`, which would leave the layer unpacked.
    """
    if not envs.VLLM_ZENTORCH_WEIGHT_PREPACK:
        return False
    if not has_zentorch_op(op_names):
        return False

    from vllm.model_executor.model_loader.reload.direct import direct_reload_enabled

    if direct_reload_enabled():
        logger.info_once(
            "[zen_cpu] Direct weight reload is enabled: skipping the zentorch "
            "load-time weight prepack."
        )
        return False
    return True


def zentorch_layer_is_reloading(layer: torch.nn.Module) -> bool:
    """Return `True` while layerwise reload copies into the layer's saved tensors.

    A prepacked weight has more storage than its shape shows, so that copy
    would fill only the leading `[N, K]` part and leave the rest stale.
    """
    from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO

    info = LAYERWISE_INFO.get(layer)
    return info is not None and info.kernel_tensors is not None


def is_zentorch_moe_config_supported(moe_config: FusedMoEConfig) -> bool:
    if not has_zentorch_op(["zentorch_fused_moe"]):
        return False
    if not moe_config.is_act_and_mul:
        return False
    act = _moe_activation_to_str(moe_config.activation)
    return act in _ZENTORCH_MOE_ACTIVATIONS


def is_zentorch_moe_supported(layer: torch.nn.Module) -> bool:
    if not has_zentorch_op(["zentorch_fused_moe"]):
        logging.debug(
            "Skipping zentorch fused-MoE: not a Zen CPU or "
            "zentorch not loaded; using default MoE."
        )
        return False
    moe_config = getattr(layer, "moe_config", None)
    if moe_config is not None and not moe_config.is_act_and_mul:
        logging.debug(
            "Skipping zentorch fused-MoE: layer is not a gated "
            "(act-and-mul, e.g. SwiGLU) MLP, the only structure supported."
        )
        return False
    activation = getattr(layer, "activation", None)
    if activation is None:
        logging.debug(
            "Skipping zentorch fused-MoE: layer has no 'activation' "
            "attribute, so the activation can't be verified."
        )
        return False
    act = str(getattr(activation, "value", activation)).lower()
    if act not in _ZENTORCH_MOE_ACTIVATIONS:
        logging.debug(
            "Skipping zentorch fused-MoE: activation %r unsupported (supported: %s).",
            act,
            _ZENTORCH_MOE_ACTIVATIONS,
        )
        return False
    return True
