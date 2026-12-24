# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from typing import TYPE_CHECKING, Literal

from vllm import envs
from vllm.config import LoRAConfig, ParallelConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.lora.request import LoRARequest

if TYPE_CHECKING:
    from vllm.v1.engine.core_client import AsyncMPClient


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
    if parallel_config.local_engines_only:
        raise ValueError(
            "Data-parallel LoRA requires internal load balancing. External/hybrid "
            "load balancing is not supported."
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


class DPLoRAManager:
    """Frontend coordination of LoRA registration and removal."""

    def __init__(self, client: "AsyncMPClient") -> None:
        self._client = client

    async def add_lora(self, request: LoRARequest) -> bool:
        return await self._client.add_lora_async(request)

    async def remove_lora(self, lora_id: int) -> bool:
        return await self._client.remove_lora_async(lora_id)

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        pass


class StaticDPLoRAManager(DPLoRAManager):
    """Keep adapter slots identical and resident across DP ranks."""

    def __init__(self, client: "AsyncMPClient", capacity: int) -> None:
        super().__init__(client)
        self._capacity = capacity
        self._adapters: dict[int, tuple[str, str, bool]] = {}
        self._load_failed = False
        self._lock = asyncio.Lock()

    @staticmethod
    def _identity(request: LoRARequest) -> tuple[str, str, bool]:
        return request.lora_name, request.lora_path, request.is_3d_lora_weight

    async def add_lora(self, request: LoRARequest) -> bool:
        await self.ensure_loaded(request)
        return True

    async def remove_lora(self, lora_id: int) -> bool:
        raise VLLMValidationError(
            "Data-parallel LoRA adapters cannot be unloaded. Restart the "
            "engine to release adapter slots."
        )

    async def ensure_loaded(self, request: LoRARequest | None) -> None:
        if request is None:
            return
        if request.load_inplace:
            raise VLLMValidationError(
                "Data-parallel LoRA does not support load_inplace."
            )
        adapter_id = request.lora_int_id
        identity = self._identity(request)
        if self._adapters.get(adapter_id) == identity:
            return
        # Finish loading even if the caller is cancelled so state stays accurate.
        await asyncio.shield(self._load(request, identity))

    async def _load(
        self, request: LoRARequest, identity: tuple[str, str, bool]
    ) -> None:
        adapter_id = request.lora_int_id
        async with self._lock:
            if adapter_id in self._adapters:
                if self._adapters[adapter_id] != identity:
                    raise VLLMValidationError(
                        f"Data-parallel LoRA adapter ID {adapter_id} is already in use."
                    )
                return
            if self._load_failed:
                raise VLLMValidationError(
                    "A previous LoRA load may have left DP ranks out of sync. "
                    "Restart the engine before loading another adapter."
                )
            if len(self._adapters) >= self._capacity:
                raise VLLMValidationError(
                    "Data-parallel LoRA GPU slots are full "
                    f"(max_loras={self._capacity})."
                )
            self._load_failed = True
            try:
                if not await self._client.add_lora_async(request):
                    raise RuntimeError("add_lora returned False")
            except Exception as e:
                ranks = await self._client.call_utility_all_async("list_loras")
                if any(adapter_id in loras for loras in ranks):
                    raise
                self._load_failed = False
                raise VLLMValidationError(
                    f"Failed to load LoRA adapter {request.lora_name!r}: {e}"
                ) from e
            self._adapters[adapter_id] = identity
            self._load_failed = False


def create_dp_lora_manager(
    vllm_config: VllmConfig, client: "AsyncMPClient"
) -> DPLoRAManager:
    lora_config = vllm_config.lora_config
    if (
        lora_config is not None
        and resolve_dp_lora_mode(lora_config, vllm_config.parallel_config) == "static"
    ):
        return StaticDPLoRAManager(client, lora_config.max_loras)
    return DPLoRAManager(client)
