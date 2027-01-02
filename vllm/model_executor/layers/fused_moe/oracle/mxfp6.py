# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from enum import Enum

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.config.quantization import user_activation_override
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.oracle.base import MoEKernelOracle
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp6E2M3Static,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)


class Mxfp6MoeBackend(Enum):
    HUMMING = "HUMMING"
    NONE = "NONE"


def backend_to_kernel_cls(
    backend: Mxfp6MoeBackend,
) -> list[type[mk.FusedMoEExperts]]:
    if backend == Mxfp6MoeBackend.HUMMING:
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            humming_moe_experts,
        )

        return humming_moe_experts()
    raise ValueError(f"Unknown MXFP6 MoE backend: {backend}")


class Mxfp6MoEKernelOracle(MoEKernelOracle[Mxfp6MoeBackend]):
    """Packed MXFP6 E2M3 weights with group-32 E8M0 scales."""

    name = "Mxfp6"
    placeholder_backend = Mxfp6MoeBackend.NONE

    def backend_to_kernel_cls(
        self, backend: Mxfp6MoeBackend
    ) -> list[type[mk.FusedMoEExperts]]:
        return backend_to_kernel_cls(backend)


def select_mxfp6_moe_backend(
    config: FusedMoEConfig,
    activation_key: QuantKey | None,
) -> tuple[Mxfp6MoeBackend, type[mk.FusedMoEExperts], QuantKey | None]:
    """Select a backend and the activation key to use for weight conversion."""
    source = Mxfp6MoEKernelOracle.maybe_skip_for_requantization_source()
    if source is not None:
        return source[0], source[1], None

    if config.moe_backend not in ("auto", "humming"):
        raise ValueError(
            f"MXFP6 MoE runs only on Humming, got moe_backend={config.moe_backend!r}."
        )
    override, override_is_set = user_activation_override(
        "moe", get_current_vllm_config_or_none()
    )
    if override_is_set:
        activation_key = override
    if activation_key not in (None, kMxfp8Dynamic):
        raise ValueError(
            f"MXFP6 MoE supports 16-bit or MXFP8 activations, got {activation_key}."
        )
    # Humming's MXFP8 activations (E8M0 scales) need SM100+.
    if activation_key is not None and not current_platform.has_device_capability(100):
        if override_is_set or envs.VLLM_STRICT_QUANT_SCHEME:
            raise ValueError("MXFP6 MoE with MXFP8 activations requires SM100+.")
        logger.warning_once(
            "MXFP6 MoE runs MXFP8 activations as 16-bit below SM100. Set "
            "VLLM_STRICT_QUANT_SCHEME=1 to forbid this fallback."
        )
        activation_key = None

    oracle = Mxfp6MoEKernelOracle(config, kMxfp6E2M3Static, activation_key)
    experts_cls, _ = oracle.try_backend(Mxfp6MoeBackend.HUMMING)
    if experts_cls is None:
        raise ValueError(
            "MXFP6 MoE requires Humming (CUDA SM75+ with humming installed)."
        )
    return Mxfp6MoeBackend.HUMMING, experts_cls, activation_key
