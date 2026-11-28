# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed expert slots of a MoE layer in tiers of different memory.

With `--cpu-offload-per-expert`, `--cpu-offload-gb` is spent on routed expert
slots instead of whole parameters: each MoE layer keeps its first `num_fast`
local slots in its own parameters and the others in a slower memory, such as
pinned host memory read through UVA. A platform that implements this returns
an `ExpertSlotTiers` per layer from `Platform.get_expert_slot_tiers`; its
experts then hand EPLB the slots as `TieredExpertWeight`s, and EPLB places the
experts across the tiers.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config.offload import OffloadConfig

logger = init_logger(__name__)


class ExpertSlotTiers(ABC):
    """One MoE layer's local expert slots across tiers. The layer's parameters
    are created for the first `num_fast` slots only."""

    num_fast: int

    @abstractmethod
    def attach(self, layer: torch.nn.Module) -> None:
        """After `create_weights`: storage for the slots past `num_fast`."""

    @abstractmethod
    def route(
        self, param: torch.nn.Parameter, slot: int
    ) -> tuple[torch.nn.Parameter, int]:
        """The (parameter, row) the loader writes local slot `slot` into."""

    @abstractmethod
    def finalize(self, layer: torch.nn.Module, moe_kernel: Any) -> None:
        """After the quant method built `moe_kernel`: settle the slow slots and
        wire the experts kernel to them."""


def _uva_enabled() -> bool:
    """The decision `UVAOffloader` takes: host views are available and not
    disabled with VLLM_WEIGHT_OFFLOADING_DISABLE_UVA."""
    import vllm.envs as envs
    from vllm.utils.platform_utils import is_uva_available

    return is_uva_available() and not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA


def selects_expert_tiers(offload_config: "OffloadConfig") -> bool:
    """True when the offload settings put expert slots in tiers.

    Raises ValueError when they ask for it while UVA is disabled or
    unavailable: slow slots are only ever read through host views, there is no
    copy fallback as in `UVAOffloader`.
    """
    uva = offload_config.uva
    selected = (
        uva.cpu_offload_per_expert
        and current_platform.supports_expert_slot_tiers()
        and offload_config.offload_backend in ("auto", "uva")
        and offload_config.prefetch.offload_group_size == 0
        and uva.cpu_offload_gb > 0
    )
    if selected and not _uva_enabled():
        raise ValueError(
            "--cpu-offload-per-expert reads the slow expert slots from pinned "
            "host memory through UVA, which is disabled "
            "(VLLM_WEIGHT_OFFLOADING_DISABLE_UVA) or unavailable on this "
            "platform. Drop it to offload parameters in module order."
        )
    if uva.cpu_offload_per_expert and not current_platform.supports_expert_slot_tiers():
        logger.warning_once(
            "--cpu-offload-per-expert is not supported on this platform; "
            "offloading parameters in module order"
        )
    return bool(selected)


def tier_offload_config() -> "OffloadConfig | None":
    """The offload settings when they put expert slots in tiers. VllmConfig
    has checked that EPLB is on (`_validate_eplb_world`)."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None or not selects_expert_tiers(config.offload_config):
        return None
    return config.offload_config


def maybe_expert_slot_tiers(
    layer_name: str,
    moe_config: Any,
    expert_map_manager: Any,
    quant_method: Any,
    moe_quant_params: dict[str, Any],
) -> ExpertSlotTiers | None:
    """The platform's tiers for this layer, or None (the flag is off, or the
    platform keeps this layer's experts in device memory)."""
    config = tier_offload_config()
    if config is None:
        return None
    return current_platform.get_expert_slot_tiers(
        layer_name,
        moe_config,
        expert_map_manager,
        quant_method,
        moe_quant_params,
        config,
    )
