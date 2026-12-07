# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from vllm.lora.layers import LoRAMapping, LoRAMappingType
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import WorkerLoRAManager
from vllm.multimodal.encoder_sharding import use_encoder_shard_callback
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.v1.worker.gpu.lora_utils import LoraState
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

_LoRAItem = tuple[int, MultiModalFeatureSpec]


@dataclass
class EncoderLoRA:
    """Tower/connector LoRA for the items `EncoderRunner` encodes this step."""

    model: Any
    lora_manager: WorkerLoRAManager
    requests: set[LoRARequest]
    # Aligned with the `mm_kwargs` returned by `EncoderRunner.prepare_mm_inputs`.
    items: list[_LoRAItem]

    @contextmanager
    def batch(self, item_indices: Sequence[int]) -> Iterator[None]:
        """Map one encoder call; DP-sharded encoders narrow it to local items."""
        batch = [self.items[i] for i in item_indices]
        self._apply(batch)
        with use_encoder_shard_callback(
            lambda local: self._apply([batch[i] for i in local])
        ):
            yield

    def _apply(self, items: Sequence[_LoRAItem]) -> None:
        if not items:
            return

        prompt_mapping: list[int] = []
        tower_mapping: list[int] = []
        connector_mapping: list[int] = []
        mm_mapping = (
            self.model.get_mm_mapping()
            if hasattr(self.model, "get_mm_mapping")
            else None
        )
        has_connector = mm_mapping is not None and bool(mm_mapping.connector)
        for lora_id, feature in items:
            tower_tokens, connector_tokens = self.model.get_mm_lora_token_counts(
                modality=feature.modality,
                mm_kwargs=feature.data,
                num_mm_embeds=feature.mm_position.get_num_embeds(),
            )
            prompt_mapping.append(lora_id)
            tower_mapping.extend([lora_id] * tower_tokens)
            if connector_tokens is None:
                has_connector = False
            else:
                connector_mapping.extend([lora_id] * connector_tokens)

        mappings = [(tower_mapping, LoRAMappingType.TOWER)]
        if has_connector:
            mappings.append((connector_mapping, LoRAMappingType.CONNECTOR))
        for index_mapping, mapping_type in mappings:
            self.lora_manager.set_active_adapters(
                self.requests,
                LoRAMapping(
                    tuple(index_mapping),
                    tuple(prompt_mapping),
                    is_prefill=True,
                    type=mapping_type,
                ),
            )


_encoder_lora: ContextVar[EncoderLoRA | None] = ContextVar("encoder_lora", default=None)


def get_encoder_lora() -> EncoderLoRA | None:
    return _encoder_lora.get()


@contextmanager
def prepare_mm_loras(
    model: Any,
    lora_manager: WorkerLoRAManager,
    encoder_cache: EncoderCache | None,
    req_id_to_index: dict[str, int],
    lora_state: LoraState,
    scheduled_encoder_inputs: dict[str, list[int]],
) -> Iterator[None]:
    if (
        not scheduled_encoder_inputs
        or encoder_cache is None
        or not lora_manager.supports_tower_connector_lora()
    ):
        yield
        return

    lora_ids: dict[str, int] = {}
    requests: set[LoRARequest] = set()
    for req_id in scheduled_encoder_inputs:
        req_idx = req_id_to_index.get(req_id)
        lora_ids[req_id] = 0 if req_idx is None else int(lora_state.lora_ids[req_idx])
        if lora_ids[req_id] > 0 and (request := lora_state.lora_requests.get(req_id)):
            requests.add(request)

    # Same items, in the same order, as EncoderRunner.prepare_mm_inputs encodes.
    items = [
        (lora_ids[req_id], feature)
        for req_id, feature in encoder_cache.iter_pending_inputs(
            scheduled_encoder_inputs
        )
        if feature.modality != "prompt_embeds"
    ]
    token = _encoder_lora.set(EncoderLoRA(model, lora_manager, requests, items))
    try:
        yield
    finally:
        _encoder_lora.reset(token)
