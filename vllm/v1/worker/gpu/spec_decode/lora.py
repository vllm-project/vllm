# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoRA adapters for speculative decoding draft models."""

import copy
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.lora.lora_model import LoRAModel
from vllm.lora.request import LoRARequest
from vllm.lora.utils import is_in_target_modules
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
from vllm.model_executor.models import supports_lora
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.lora_utils import (
    LoraState,
    get_lora_capture_cases,
    get_num_active_loras_for_dispatch,
)
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin


def to_draft_lora_request(lora_request: LoRARequest | None) -> LoRARequest | None:
    """The request that loads `lora_request`'s draft adapter, under the id of
    the target adapter it is paired with. None if it has no draft adapter."""
    if lora_request is None or not lora_request.draft_lora_path:
        return None
    return LoRARequest(
        lora_name=lora_request.lora_name,
        lora_int_id=lora_request.lora_int_id,
        lora_path=lora_request.draft_lora_path,
        load_inplace=lora_request.load_inplace,
    )


def to_target_lora_request(lora_request: LoRARequest | None) -> LoRARequest | None:
    """`lora_request` if it has an adapter for the target model, else None."""
    if lora_request is None or not lora_request.lora_path:
        return None
    return lora_request


class DraftWorkerLoRAManager(LRUCacheWorkerLoRAManager):
    """LoRA manager of a draft model. `adapter_modules`, if given, restricts
    adapters to the modules that run once per draft token."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        embedding_modules: dict[str, str],
        adapter_modules: Iterable[str] | None,
    ):
        super().__init__(vllm_config, device, embedding_modules)
        self.adapter_modules = (
            frozenset(adapter_modules) if adapter_modules is not None else None
        )

    def _adapter_module_names(self) -> set[str]:
        manager = self._adapter_manager
        names = set(manager.modules) - set(manager.packed_modules)
        for packed_names in manager.packed_modules.values():
            names.update(packed_names)
        return {
            name for name in names if name.rsplit(".", 1)[-1] in self.adapter_modules
        }

    def _load_adapter(self, lora_request: LoRARequest) -> LoRAModel:
        lora = super()._load_adapter(lora_request)
        if self.adapter_modules is None:
            return lora
        supported = self._adapter_module_names()
        loras = {}
        unsupported = []
        for name, weights in lora.loras.items():
            # Draft checkpoints name modules without the `model.` prefix.
            if name not in supported and f"model.{name}" in supported:
                name = f"model.{name}"
                weights.module_name = name
            if name not in supported:
                unsupported.append(name)
            loras[name] = weights
        if unsupported:
            raise ValueError(
                f"Draft LoRA adapter '{lora_request.lora_name}' targets modules "
                f"the draft model cannot adapt: {sorted(unsupported)}. Supported "
                f"modules: {sorted(self.adapter_modules)}."
            )
        lora.loras = loras
        return lora


class DraftLoRA(LoRAModelRunnerMixin):
    """Runs LoRA adapters on a draft model the way the model runner does on
    the target: an LRU adapter cache, per-request selection and LoRA-specialized
    CUDA graphs. A request drafts with the draft adapter of its LoRA adapter."""

    def __init__(
        self,
        model: nn.Module,
        vllm_config: VllmConfig,
        device: torch.device,
        adapter_modules: Iterable[str] | None,
    ):
        lora_config = vllm_config.lora_config
        speculative_config = vllm_config.speculative_config
        assert lora_config is not None and speculative_config is not None
        if not supports_lora(model):
            raise ValueError(
                f"enable_draft_lora is not supported by {type(model).__name__}."
            )
        target_modules = lora_config.target_modules
        if adapter_modules is not None:
            target_modules = adapter_modules = [
                module
                for module in adapter_modules
                if is_in_target_modules(
                    module,
                    target_modules,
                    getattr(model, "packed_modules_mapping", None),
                )
            ]
            if not adapter_modules:
                raise ValueError(
                    "enable_draft_lora is set, but lora_target_modules="
                    f"{lora_config.target_modules} leaves no draft module to adapt."
                )
        elif target_modules is not None:
            # Embeddings and lm_head do not follow the draft token rows.
            target_modules = [
                module
                for module in target_modules
                if module not in model.embedding_modules
            ]

        draft_vllm_config = copy.copy(vllm_config)
        draft_vllm_config.model_config = speculative_config.draft_model_config
        # A draft prefill can add one row per request to the target's batch.
        scheduler_config = copy.copy(vllm_config.scheduler_config)
        scheduler_config.max_num_batched_tokens += scheduler_config.max_num_seqs
        draft_vllm_config.scheduler_config = scheduler_config
        draft_vllm_config.lora_config = replace(
            lora_config,
            target_modules=target_modules,
            enable_embedding_modules=False,
            enable_tower_connector_lora=False,
            default_mm_loras=None,
        )
        self.lora_config = draft_vllm_config.lora_config
        self.lora_manager = DraftWorkerLoRAManager(
            draft_vllm_config, device, model.embedding_modules, adapter_modules
        )
        self.lora_manager.create_lora_manager(model, draft_vllm_config)
        if not self.lora_manager._adapter_manager.modules:
            raise ValueError(
                f"{type(model).__name__} has no draft LoRA modules for "
                f"lora_target_modules={target_modules}."
            )

        self.lora_state = LoraState(vllm_config.scheduler_config.max_num_seqs)
        self.lora_capture_cases = get_lora_capture_cases(
            self.lora_config, vllm_config.compilation_config
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        # A resumed request may no longer have a draft adapter.
        self.lora_state.remove_request(new_req_data.req_id)
        self.lora_state.add_request(
            new_req_data.req_id,
            req_index,
            to_draft_lora_request(new_req_data.lora_request),
        )

    def remove_requests(self, req_ids: Iterable[str]) -> None:
        for req_id in req_ids:
            self.lora_state.remove_request(req_id)

    def add_lora(self, lora_request: LoRARequest) -> bool:
        draft_request = to_draft_lora_request(lora_request)
        if draft_request is None:
            # An in-place reload can drop the draft adapter.
            self.lora_manager.remove_adapter(lora_request.lora_int_id)
            return False
        return self.lora_manager.add_adapter(draft_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self.lora_manager.remove_adapter(lora_id)

    def pin_lora(self, lora_id: int) -> bool:
        if lora_id not in self.lora_manager.list_adapters():
            return False
        return self.lora_manager.pin_adapter(lora_id)

    def set_active_loras(
        self,
        input_batch: InputBatch,
        num_reqs: int,
        num_tokens_per_req: int | np.ndarray,
        dummy_run: bool,
    ) -> int:
        """Activate the draft adapters of a batch whose requests run
        `num_tokens_per_req` rows of the next draft forward.

        Returns:
            The number of active LoRAs, for CUDA graph dispatch.

        """
        num_tokens = np.broadcast_to(num_tokens_per_req, num_reqs)
        if dummy_run:
            self._set_active_loras((0,) * num_reqs, (0,) * int(num_tokens.sum()), set())
            return 0
        req_ids = input_batch.req_ids
        self._set_active_loras(
            *self.lora_state.make_lora_inputs(
                req_ids,
                input_batch.idx_mapping_np,
                num_tokens,
                np.ones(num_reqs, dtype=np.int32),
            )
        )
        return get_num_active_loras_for_dispatch(
            self.lora_config, self.lora_state, req_ids, dummy_run
        )
