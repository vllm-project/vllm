# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LayerwiseOffloadConnector: Top-level V1 KVConnector."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from .config import LayerwiseOffloadConfig
from .metadata import LayerwiseOffloadMetadata
from .scheduler import LayerwiseOffloadScheduler
from .worker import LayerwiseOffloadWorker

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

_BUILDER_QUALNAME = (
    "vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload."
    "builder.LayerwiseKVCacheConfigBuilder"
)


class LayerwiseOffloadConnector(KVConnectorBase_V1, SupportsHMA):
    """Layerwise HBM `B`-room slot folding & decoupled Host DDR cache connector."""

    _cache_hit_source = CacheHitSource.HOST

    @property
    def supports_split_kv_write_hook(self) -> bool:
        return True

    @property
    def supports_indexer_kv_hooks(self) -> bool:
        return True

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    @property
    def supports_transfer_polling(self) -> bool:
        return bool(
            self.config.has_nixl_dram_export_sibling or self._nixl_dram_export_bound
        )

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: KVTransferConfig) -> bool:
        del kv_transfer_config
        return False

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        del extra_config
        return True

    @classmethod
    def requires_split_kv_write_ops(cls, extra_config: dict[str, Any]) -> bool:
        del extra_config
        return True

    @classmethod
    def get_kv_cache_config_builder_cls(cls, vllm_config: VllmConfig) -> str | None:
        if LayerwiseOffloadConfig.from_vllm_config(vllm_config).any_layerwise_reuse:
            return _BUILDER_QUALNAME
        return None

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self.config = LayerwiseOffloadConfig.from_vllm_config(vllm_config)
        self._nixl_dram_export_bound: bool = bool(
            self.config.has_nixl_dram_export_sibling
        )
        self.scheduler_manager: LayerwiseOffloadScheduler | None = None
        self.worker_handler: LayerwiseOffloadWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.scheduler_manager = LayerwiseOffloadScheduler(
                vllm_config, kv_cache_config, self.config
            )
        elif role == KVConnectorRole.WORKER:
            self.worker_handler = LayerwiseOffloadWorker(
                vllm_config, kv_cache_config, self.config
            )

    def bind_nixl_dram_export_peer(self) -> None:
        self._nixl_dram_export_bound = True
        if self.scheduler_manager is not None:
            self.scheduler_manager.validate_nixl_dram_export()
        if self.worker_handler is not None:
            self.worker_handler.validate_nixl_dram_export()

    @property
    def num_ddr_blocks(self) -> int:
        if self.worker_handler is not None:
            return self.worker_handler.num_ddr_blocks
        if self.scheduler_manager is not None:
            return self.scheduler_manager.num_ddr_blocks
        raise RuntimeError("LayerwiseOffloadConnector has no active handler.")

    @property
    def num_export_blocks(self) -> int:
        if self.worker_handler is not None:
            return self.worker_handler.num_export_blocks
        if self.scheduler_manager is not None:
            return self.scheduler_manager.num_export_blocks
        raise RuntimeError("LayerwiseOffloadConnector has no active handler.")

    def get_dram_export_kv_caches(self) -> dict[str, torch.Tensor]:
        if self.worker_handler is None:
            raise RuntimeError("get_dram_export_kv_caches requires WORKER role.")
        return self.worker_handler.get_dram_export_kv_caches()

    def prepare_dram_export_blocks(
        self,
        request: Request,
        gpu_block_ids: tuple[list[int], ...],
    ) -> tuple[list[int], ...] | None:
        if self.scheduler_manager is None:
            return None
        return self.scheduler_manager.prepare_dram_export_blocks(request, gpu_block_ids)

    def release_dram_export_lease(self, req_id: str) -> None:
        if self.scheduler_manager is not None:
            self.scheduler_manager.release_dram_export_lease(req_id)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self.worker_handler is not None:
            self.worker_handler.register_kv_caches(kv_caches)

    def unregister_kv_caches(self) -> None:
        if self.worker_handler is not None:
            self.worker_handler.unregister_kv_caches()

    def restore_kv_caches(self) -> None:
        if self.worker_handler is not None:
            self.worker_handler.restore_kv_caches()

    def suspend_for_retained_peer_registration(self) -> None:
        if self.worker_handler is not None:
            self.worker_handler.suspend_for_retained_peer_registration()

    def clear_retained_peer_registration(self) -> None:
        if self.worker_handler is not None:
            self.worker_handler.clear_retained_peer_registration()

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        if self.worker_handler is not None:
            assert isinstance(connector_metadata, LayerwiseOffloadMetadata)
            self.worker_handler.bind_connector_metadata(connector_metadata)

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        del kv_connector_metadata
        if self.worker_handler is not None:
            self.worker_handler.handle_preemptions()

    def clear_connector_metadata(self) -> None:
        super().clear_connector_metadata()
        if self.worker_handler is not None:
            self.worker_handler.clear_connector_metadata()

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        if self.worker_handler is not None:
            self.worker_handler.start_load_kv(forward_context, **kwargs)

    def wait_for_layer_write(self, layer_name: str) -> None:
        if self.worker_handler is not None:
            self.worker_handler.wait_for_layer_write(layer_name)

    def save_kv_layer_write(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        if self.worker_handler is not None:
            self.worker_handler.save_kv_layer_write(
                layer_name, kv_layer, attn_metadata, **kwargs
            )

    def on_indexer_topk_ready(
        self,
        indexer_layer_name: str,
        topk_indices: torch.Tensor,
        attn_metadata: AttentionMetadata | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if self.worker_handler is not None:
            self.worker_handler.on_indexer_topk_ready(
                indexer_layer_name, topk_indices, attn_metadata, **kwargs
            )

    def wait_for_layer_load(self, layer_name: str) -> None:
        if self.worker_handler is not None:
            self.worker_handler.wait_for_layer_load(layer_name)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        if self.worker_handler is not None:
            self.worker_handler.save_kv_layer(
                layer_name, kv_layer, attn_metadata, **kwargs
            )

    def wait_for_save(self) -> None:
        if self.worker_handler is not None:
            self.worker_handler.wait_for_save()

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        del finished_req_ids
        return KVConnectorTransferResults()

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        if self.worker_handler is not None:
            return self.worker_handler.build_connector_worker_meta()
        return None

    def shutdown(self) -> None:
        if self.worker_handler is not None:
            self.worker_handler.shutdown()

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        if self.scheduler_manager is not None:
            self.scheduler_manager.bind_kv_cache_manager(kv_cache_manager)

    def on_new_request(self, request: Request) -> None:
        if self.scheduler_manager is not None:
            self.scheduler_manager.on_new_request(request)

    def may_load_async(self, request: Request) -> bool:
        del request
        return False

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
        return 0, False

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        if self.scheduler_manager is not None:
            self.scheduler_manager.update_state_after_alloc(
                request, blocks, num_external_tokens
            )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.build_connector_meta(scheduler_output)
        return LayerwiseOffloadMetadata()

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        if self.scheduler_manager is not None:
            self.scheduler_manager.update_connector_output(connector_output)

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        del block_ids
        if self.scheduler_manager is not None:
            return self.scheduler_manager.request_finished(request)
        return False, None

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        del block_ids
        if self.scheduler_manager is not None:
            return self.scheduler_manager.request_finished(request)
        return False, None

    def has_pending_block_frees(self) -> bool:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.has_pending_block_frees()
        return False

    def has_pending_push_work(self) -> bool:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.has_pending_push_work()
        return False

    def reset_cache(self) -> bool:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.reset_cache()
        return True
