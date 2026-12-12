# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from collections.abc import Awaitable, Callable
from typing import Literal

from vllm import envs
from vllm.config import LoRAConfig, ParallelConfig
from vllm.exceptions import VLLMValidationError
from vllm.lora.request import LoRARequest


def validate_dp_lora_request(request: LoRARequest) -> None:
    if request.lora_slot_index is None or request.load_inplace:
        raise VLLMValidationError(
            "Data-parallel LoRA requires lora_slot_index and forbids load_inplace."
        )


class DPLoRALoader:
    def __init__(self, max_loras: int):
        self._max_loras = max_loras
        self._slots: dict[int, int] = {}
        self._lock = asyncio.Lock()
        self._load_failed = False

    def _validate_slot(self, lora_id: int, slot: int) -> None:
        if not 0 <= slot < self._max_loras:
            raise VLLMValidationError(
                f"lora_slot_index must be in [0, {self._max_loras})."
            )
        if lora_id in self._slots:
            raise VLLMValidationError(f"LoRA {lora_id} is loaded in another slot.")
        if slot in self._slots.values():
            raise VLLMValidationError(f"LoRA slot {slot} is occupied.")

    async def ensure_loaded(
        self, request: LoRARequest, load: Callable[[LoRARequest], Awaitable[bool]]
    ) -> None:
        validate_dp_lora_request(request)
        lora_id, slot = request.lora_int_id, request.lora_slot_index
        assert slot is not None
        if self._slots.get(lora_id) == slot:
            return
        async with self._lock:
            if self._slots.get(lora_id) == slot:
                return
            if self._load_failed:
                raise RuntimeError(
                    "A previous LoRA load may have left DP ranks out of sync. "
                    "Restart the engine before loading another adapter."
                )
            self._validate_slot(lora_id, slot)
            # A failed or cancelled RPC can still install weights on some ranks.
            self._load_failed = True
            if not await load(request):
                raise RuntimeError(
                    f"Failed to load LoRA {lora_id} on all DP ranks. "
                    "Restart the engine before loading another adapter."
                )
            self._slots[lora_id] = slot
            self._load_failed = False


def resolve_dp_lora_mode(
    lora_config: LoRAConfig | None, parallel_config: ParallelConfig
) -> Literal["static"] | None:
    """Select cross-DP LoRA coordination, if needed."""
    if (
        lora_config is None
        or parallel_config.data_parallel_size == 1
        or parallel_config.is_moe_model is False
    ):
        return None
    if (
        parallel_config.data_parallel_is_spmd
        or parallel_config.local_engines_only
        or parallel_config.distributed_executor_backend == "external_launcher"
    ):
        raise ValueError(
            "Data-parallel LoRA requires internal load balancing. External/hybrid "
            "load balancing and offline SPMD are not supported."
        )
    if envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
        raise ValueError(
            "Data-parallel LoRA requires VLLM_ALLOW_RUNTIME_LORA_UPDATING=0. "
            "Dynamic MoE DP LoRA is not supported."
        )
    if lora_config.max_cpu_loras != lora_config.max_loras:
        raise ValueError(
            "Static data-parallel LoRA requires max_cpu_loras == max_loras."
        )
    return "static"
