# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Literal

import torch

from vllm.config import VllmConfig
from vllm.config.lora import LoRAConfig
from vllm.exceptions import LoRAAdapterNotFoundError
from vllm.logger import init_logger
from vllm.lora.load_event import (
    MAX_PENDING_LOAD_TIMINGS as MAX_PENDING_LOAD_TIMINGS,
)
from vllm.lora.load_event import (
    LoRALoadEvent,
    LoRALoadTiming,
    LoRATransition,
)
from vllm.lora.lora_model import LoRAModel
from vllm.lora.model_manager import (
    LoRALoadedState,
    LoRAModelManager,
    LRUCacheLoRAModelManager,
    create_lora_manager,
)
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.request import LoRARequest, _TensorLoRARequest
from vllm.lora.utils import get_adapter_absolute_path
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

logger = init_logger(__name__)


class WorkerLoRAManager:
    """WorkerLoRAManager that manages LoRA models on the worker side.

    Every request, the requested LoRAs will be loaded (unless they are already
    loaded), and every other LoRA will be unloaded."""

    _manager_cls: type[LoRAModelManager] = LoRAModelManager

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        embedding_modules: dict[str, str],
        lora_model_cls: type[LoRAModel] = LoRAModel,
    ):
        self._lora_model_cls = lora_model_cls
        self.embedding_modules = embedding_modules
        self._cached_dummy_lora: None | Literal[False] | LoRAModel = False
        self.max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self.max_num_batched_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.vocab_size = vllm_config.model_config.get_vocab_size()
        lora_config = vllm_config.lora_config
        if lora_config is None:
            raise ValueError("LoRA config must be set for WorkerLoRAManager.")
        self.lora_config: LoRAConfig = lora_config

        # Use get_text_config() in case of multimodal models
        text_config = vllm_config.model_config.hf_config.get_text_config()

        # For encoder-decoder models (e.g., Whisper), use max_target_positions
        # instead of max_position_embeddings
        # TODO: Generalize max_position_embeddings handling for
        # out-of-tree (OOT) encoder-decoder models
        if vllm_config.model_config.is_encoder_decoder:
            self.max_position_embeddings = getattr(
                text_config, "max_target_positions", None
            )
        else:
            self.max_position_embeddings = getattr(
                text_config, "max_position_embeddings", None
            )
        self.device = device
        self._load_timings: deque[LoRALoadTiming] = deque(
            maxlen=MAX_PENDING_LOAD_TIMINGS
        )
        self._last_loaded_state: LoRALoadedState | None = None
        # Lazily initialized by create_lora_manager.
        self._adapter_manager: LoRAModelManager

    @contextmanager
    def dummy_lora_cache(self):
        """Use this context manager to reuse the dummy lora model
        to avoid creating it repeatedly."""
        self._cached_dummy_lora = None
        yield
        self._cached_dummy_lora = False

    @property
    def is_enabled(self) -> bool:
        return True

    def create_lora_manager(
        self,
        model: torch.nn.Module,
        vllm_config: VllmConfig,
    ) -> Any:
        if vllm_config is None:
            raise ValueError("vllm_config must be provided to create a LoRA manager.")
        lora_manager = create_lora_manager(
            model,
            max_num_seqs=self.max_num_seqs,
            max_num_batched_tokens=self.max_num_batched_tokens,
            vocab_size=self.vocab_size,
            lora_config=self.lora_config,
            device=self.device,
            lora_manager_cls=self._manager_cls,
            vllm_config=vllm_config,
        )
        self._adapter_manager = lora_manager
        return lora_manager.model

    def _load_adapter(self, lora_request: LoRARequest) -> LoRAModel:
        try:
            supported_lora_modules = self._adapter_manager.supported_lora_modules
            packed_modules_mapping = self._adapter_manager.packed_modules_mapping
            expected_lora_lst: list[str] = []
            for module in supported_lora_modules:
                if module in packed_modules_mapping:
                    expected_lora_lst.extend(packed_modules_mapping[module])
                else:
                    expected_lora_lst.append(module)
                if module == "experts":
                    expected_lora_lst.append(module)
            expected_lora_modules = set(expected_lora_lst)
            if isinstance(lora_request, _TensorLoRARequest):
                logger.warning_once(
                    "Loading LoRA from tensors is a private, worker-local interface "
                    "for internal framework integration and may change without "
                    "notice. "
                    "The caller must synchronize updates and invalidate stale "
                    "KV caches."
                )
                assert lora_request._peft_config is not None
                peft_helper = PEFTHelper.from_dict(
                    {
                        **lora_request._peft_config,
                        "vllm_max_position_embeddings": self.max_position_embeddings,
                    }
                )
            else:
                lora_path = get_adapter_absolute_path(lora_request.lora_path)
                peft_helper = PEFTHelper.from_local_dir(
                    lora_path, self.max_position_embeddings
                )

            # Validates the LoRA configuration against requirements before
            # loading weights, throwing an exception if validation fails.
            peft_helper.validate_legal(self.lora_config)

            # For some models like Qwen2VL, we need to use hf_to_vllm_mapper to ensure
            # correct loading of lora weights. We only need to know about renames for
            # this, so we use get_rename_mapper() to ignore stacking and deletions.
            model = self._adapter_manager.model
            hf_to_vllm_mapper = getattr(model, "hf_to_vllm_mapper", None)
            if hf_to_vllm_mapper is not None:
                hf_to_vllm_mapper = hf_to_vllm_mapper.get_rename_mapper()

            # Get model-defined prefixes to skip during LoRA loading.
            lora_skip_prefixes = getattr(model, "lora_skip_prefixes", None)

            if isinstance(lora_request, _TensorLoRARequest):
                assert lora_request._lora_tensors is not None
                lora = self._lora_model_cls.from_lora_tensors(
                    lora_model_id=lora_request.lora_int_id,
                    tensors=lora_request._lora_tensors,
                    peft_helper=peft_helper,
                    device="cpu",
                    dtype=self.lora_config.lora_dtype,
                    model_vocab_size=self.vocab_size,
                    weights_mapper=hf_to_vllm_mapper,
                    skip_prefixes=lora_skip_prefixes,
                    expected_lora_modules=expected_lora_modules,
                    moe_ep_spec=self._adapter_manager.moe_ep_load_spec,
                    unsupported_lora_modules=self._adapter_manager.unsupported_lora_modules,
                )
            else:
                lora = self._lora_model_cls.from_local_checkpoint(
                    lora_path,
                    expected_lora_modules,
                    peft_helper=peft_helper,
                    lora_model_id=lora_request.lora_int_id,
                    device="cpu",
                    dtype=self.lora_config.lora_dtype,
                    model_vocab_size=self.vocab_size,
                    weights_mapper=hf_to_vllm_mapper,
                    skip_prefixes=lora_skip_prefixes,
                    moe_ep_spec=self._adapter_manager.moe_ep_load_spec,
                    unsupported_lora_modules=self._adapter_manager.unsupported_lora_modules,
                )
            # Stamp the on-disk MoE layout onto the loaded model so the
            # adapter manager can route 3D-format checkpoints through the
            # 3D->2D conversion when running under the universal 2D wrapper.
            lora.is_3d_lora_weight = lora_request.is_3d_lora_weight
            self._adapter_manager._validate_moe_lora_format(lora)

            # Validate classification-head weights.
            self._adapter_manager._validate_classification_head_lora(lora)
            self._adapter_manager.warn_disabled_embedding_modules(lora)

        except FileNotFoundError as e:
            # FileNotFoundError should be raised if both
            # - No adapter found to download from huggingface (or in
            #       offline mode)
            # - No local adapter files found at `lora_request.lora_path`
            # For NotFoundError
            raise LoRAAdapterNotFoundError(
                lora_request.lora_name, lora_request.lora_path
            ) from e
        except Exception as e:
            raise e

        lora.name = lora_request.lora_name
        return lora

    def add_dummy_lora(self, lora_request: LoRARequest, rank: int) -> bool:
        if lora_request.lora_int_id in self.list_adapters():
            return False
        if isinstance(self._cached_dummy_lora, LoRAModel):
            dummy_lora = self._cached_dummy_lora.clone(lora_request.lora_int_id)
        else:
            dummy_lora = self._adapter_manager.create_dummy_lora(
                lora_request.lora_int_id, rank, self.embedding_modules
            )
            if self._cached_dummy_lora is None:
                self._cached_dummy_lora = dummy_lora
        return self._adapter_manager.add_adapter(dummy_lora)

    def get_dummy_lora_warmup_rank(self, default_rank: int) -> int:
        return self._adapter_manager.get_dummy_lora_warmup_rank(default_rank)

    def pin_adapter(self, adapter_id: int) -> bool:
        return self._adapter_manager.pin_adapter(adapter_id)

    def set_active_adapters(self, requests: set[Any], mapping: Any | None) -> None:
        self._apply_adapters(requests)
        if mapping is not None:
            self._adapter_manager.set_adapter_mapping(mapping)

    def supports_tower_connector_lora(self) -> bool:
        return (
            self._adapter_manager.supports_mm
            and self._adapter_manager.supports_tower_connector_lora
        )

    def _apply_adapters(self, adapter_requests: set[Any]) -> None:
        existing_adapters = self.list_adapters()
        models_map = {
            adapter_request.adapter_id: adapter_request
            for adapter_request in adapter_requests
            if adapter_request
        }
        if len(models_map) > self._adapter_manager.adapter_slots:
            raise RuntimeError(
                f"Number of requested models ({len(models_map)}) is greater "
                "than the number of GPU model slots "
                f"({self._adapter_manager.adapter_slots})."
            )
        requested_ids = set(models_map)
        for adapter_id in existing_adapters - requested_ids:
            self.remove_adapter(adapter_id)
        for adapter_id in requested_ids - existing_adapters:
            self.add_adapter(models_map[adapter_id])

    def add_adapter(self, adapter_request: Any) -> bool:
        if adapter_request.adapter_id in self.list_adapters():
            return False
        # One-time per adapter
        with gpu_sync_allowed():
            loaded_adapter = self._timed_load_adapter(adapter_request)
            loaded = self._adapter_manager.add_adapter(loaded_adapter)
            self._timed_activate_adapter(
                adapter_request.lora_int_id, adapter_request.lora_name
            )
        return loaded

    def _timed_load_adapter(self, lora_request: LoRARequest) -> LoRAModel:
        start = time.perf_counter()
        lora = self._load_adapter(lora_request)
        self._record_load_timing(lora_request.lora_name, "load", start)
        return lora

    def _timed_activate_adapter(self, adapter_id: int, adapter_name: str) -> None:
        start = time.perf_counter()
        if self._adapter_manager.activate_adapter(adapter_id):
            self._record_load_timing(adapter_name, "activate", start)

    def _record_load_timing(
        self, adapter_name: str, transition: LoRATransition, start: float
    ) -> None:
        self._load_timings.append(
            LoRALoadTiming(
                adapter_name=adapter_name,
                transition=transition,
                seconds=time.perf_counter() - start,
            )
        )

    def drain_load_timings(self) -> list[LoRALoadTiming]:
        """Adapter transitions measured since the last drain, oldest first."""
        timings = list(self._load_timings)
        self._load_timings.clear()
        return timings

    def remove_adapter(self, adapter_id: int) -> bool:
        return self._adapter_manager.remove_adapter(adapter_id)

    def remove_all_adapters(self):
        self._adapter_manager.remove_all_adapters()

    def list_adapters(self) -> set[int]:
        return set(self._adapter_manager.list_adapters())

    def take_load_event(self) -> LoRALoadEvent | None:
        """Snapshot the adapter caches if they changed or a transition was
        timed since the last take. Adapters added without a name (dummy
        LoRAs) are named by their int id."""
        state = self._adapter_manager.get_loaded_state()
        load_times = self.drain_load_timings()
        if state == self._last_loaded_state and not load_times:
            return None
        self._last_loaded_state = state
        adapters = self._adapter_manager.list_adapters()

        def names(ids: set[int]) -> list[str]:
            return sorted({adapters[i].name for i in ids})

        return LoRALoadEvent(
            gpu_adapters=names(state.active_ids),
            cpu_adapters=names(state.registered_ids),
            pinned_adapters=names(state.pinned_ids),
            ranks={adapters[i].name: adapters[i].rank for i in state.registered_ids},
            load_times=load_times,
        )


class LRUCacheWorkerLoRAManager(WorkerLoRAManager):
    """WorkerLoRAManager that manages LoRA models on the worker side.

    Uses an LRU Cache. Every request, the requested LoRAs will be loaded
    (unless they are already loaded) and least recently used LoRAs will
    be unloaded if the cache is above capacity."""

    _manager_cls: type[LRUCacheLoRAModelManager] = LRUCacheLoRAModelManager

    def create_lora_manager(
        self,
        model: torch.nn.Module,
        vllm_config: VllmConfig,
    ) -> Any:
        if vllm_config is None:
            raise ValueError("vllm_config must be provided to create a LoRA manager.")
        lora_manager = create_lora_manager(
            model,
            lora_manager_cls=self._manager_cls,
            max_num_seqs=self.max_num_seqs,
            vocab_size=self.vocab_size,
            lora_config=self.lora_config,
            device=self.device,
            max_num_batched_tokens=self.max_num_batched_tokens,
            vllm_config=vllm_config,
        )
        self._adapter_manager = lora_manager
        return lora_manager.model

    def _apply_adapters(self, lora_requests: set[LoRARequest]) -> None:
        loras_map = {
            lora_request.lora_int_id: lora_request
            for lora_request in lora_requests
            if lora_request
        }
        if len(loras_map) > self._adapter_manager.lora_slots:
            raise RuntimeError(
                f"Number of requested LoRAs ({len(loras_map)}) is greater "
                "than the number of GPU LoRA slots "
                f"({self._adapter_manager.lora_slots})."
            )
        for lora_id in sorted(loras_map):
            self.add_adapter(loras_map[lora_id])

    def pin_adapter(self, adapter_id: int) -> bool:
        state = self._adapter_manager.get_loaded_state()
        if adapter_id in state.registered_ids and adapter_id not in state.active_ids:
            self._timed_activate_adapter(
                adapter_id, self._adapter_manager.list_adapters()[adapter_id].name
            )
        return super().pin_adapter(adapter_id)

    def add_adapter(self, lora_request: LoRARequest) -> bool:
        # Note that this method is not thread-safe. It may be invoked multiple
        # times for the same adapter when using multiple API servers.
        # This is ok because it's currently only called from
        # the single-threaded core engine loop.

        with gpu_sync_allowed():
            if (
                lora_request.lora_int_id not in self.list_adapters()
                or lora_request.load_inplace
            ):
                # Load the new adapter first to ensure it is actually valid, before
                # evicting any existing adapters.
                # This may cause the # of loaded lora adapters to very temporarily
                # exceed `--max-cpu-loras`.
                lora = self._timed_load_adapter(lora_request)

                # Remove the existing adapter if it exists
                # Use case for LoRA inplace
                self._adapter_manager.remove_adapter(lora.id)

                # Loading succeeded, now check if we will exceed cache capacity and
                # evict if the oldest adapter if so
                if len(self._adapter_manager) + 1 > self._adapter_manager.capacity:
                    assert isinstance(self._adapter_manager, LRUCacheLoRAModelManager)
                    self._adapter_manager.remove_oldest_adapter()
                # Then add the new adapter to the cache
                loaded = self._adapter_manager.add_adapter(lora)
            else:
                # If the lora is already loaded, just touch it to
                # update its position in the caches
                loaded = (
                    self._adapter_manager.get_adapter(lora_request.lora_int_id)
                    is not None
                )
            self._timed_activate_adapter(
                lora_request.lora_int_id, lora_request.lora_name
            )
        return loaded
