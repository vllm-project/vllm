# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PrefillOffloadConnector: Unified Disaggregated Prefill layerwise reuse, sparse load
& hybrid confluence (`PR-3`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from .base_scheduler import BasePrefillOffloadScheduler
from .base_worker import BasePrefillOffloadWorker
from .config import PrefillOffloadConfig
from .hybrid_confluence import (
    HybridConfluenceSchedulerMixin,
    HybridConfluenceWorkerMixin,
)
from .metadata import PrefillOffloadMetadata, PrefillOffloadWorkerMetadata
from .pd_ddr_bridge import DDRLayerRegionDescriptor, RequestDDRExport

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

_LAYERWISE_BUILDER_QUALNAME = (
    "vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload."
    "layerwise_builder.LayerwiseKVCacheConfigBuilder"
)


class PrefillOffloadScheduler(
    HybridConfluenceSchedulerMixin, BasePrefillOffloadScheduler
):
    """Unified scheduler state machine combining LayerReuse, SparseLoad, and
    RouteSelector (`PR-3`).
    """


class PrefillOffloadWorker(HybridConfluenceWorkerMixin, BasePrefillOffloadWorker):
    """Unified worker engine combining LayerReuse, SparseLoad, and HybridConfluence
    (`PR-3`).
    """


class PrefillOffloadConnector(KVConnectorBase_V1, SupportsHMA):
    """Unified layerwise host-DDR offload, `B`-room slot reuse & sparse load connector
    (`PR-3`).

    Supports multi-group HMA architectures (`Main`, `Indexer`, `SlidingWindow`),
    `B`-room layerwise HBM slot reuse across `Main` (`B_main`), `Indexer`
    (`B_idx`), and `SlidingWindow`/`CircularBuffer` (`B_swa`) groups (`PR-1`),
    on-demand Top-K sparse H2D loading (`enable_sparse_load=True`, `PR-2`),
    heterogeneous early/late-bus mixed-batch routing (`RouteSelector`, `PR-3`),
    zero-copy P-DDR -> D-GPU external PD bridging (`enable_pd_ddr_bridge=True`),
    raw-byte GPU/CPU transfers across Hopper (H), Blackwell (B), and Rubin (R),
    and partial boundary page merging under unaligned Chunked Prefill with zero
    `vllm/v1/core/` modifications.
    """

    _cache_hit_source = CacheHitSource.HOST
    supports_split_kv_write_hook = True

    @property
    def requires_kv_delivery(self) -> bool:
        return self.config.keep_tail_for_pd_handoff or self.config.enable_pd_ddr_bridge

    @classmethod
    def get_kv_cache_config_builder_cls(cls, vllm_config: VllmConfig) -> str | None:
        """Select `LayerwiseKVCacheConfigBuilder` when any role enables `B`-room
        reuse.
        """
        cfg = PrefillOffloadConfig.from_vllm_config(vllm_config)
        if cfg.any_layerwise_reuse:
            return _LAYERWISE_BUILDER_QUALNAME
        return None

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: Any) -> bool:
        del kv_transfer_config
        return False

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        del extra_config
        return True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self.config = PrefillOffloadConfig.from_vllm_config(vllm_config)
        self.scheduler_manager: PrefillOffloadScheduler | None = None
        self.worker_handler: PrefillOffloadWorker | None = None

        if role == KVConnectorRole.SCHEDULER:
            self.scheduler_manager = PrefillOffloadScheduler(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                config=self.config,
            )
        elif role == KVConnectorRole.WORKER:
            self.worker_handler = PrefillOffloadWorker(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                config=self.config,
            )

    # ==============================
    # Worker-side methods
    # ==============================

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self.worker_handler is not None:
            self.worker_handler.register_kv_caches(kv_caches)

    def unregister_kv_caches(self) -> None:
        if self.worker_handler is not None:
            self.worker_handler.unregister_kv_caches()

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        if self.worker_handler is not None:
            assert isinstance(connector_metadata, PrefillOffloadMetadata)
            self.worker_handler.bind_connector_metadata(connector_metadata)

    def clear_connector_metadata(self) -> None:
        super().clear_connector_metadata()
        if self.worker_handler is not None:
            self.worker_handler.clear_connector_metadata()

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        if self.worker_handler is not None:
            self.worker_handler.start_load_kv(forward_context, **kwargs)

    def wait_for_layer_write(
        self, layer_name: str, *, fallback_to_load: bool = False
    ) -> None:
        del fallback_to_load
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
        attn_metadata: AttentionMetadata | None = None,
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

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        if self.worker_handler is None:
            return None
        by_worker = self.worker_handler.drain_completed_pd_sends_by_worker()
        if not by_worker:
            return None
        return PrefillOffloadWorkerMetadata(completed_pd_sends_by_worker=by_worker)

    def export_ddr_layer_regions(self) -> dict[str, DDRLayerRegionDescriptor]:
        if self.worker_handler is not None:
            return self.worker_handler.export_ddr_layer_regions()
        return {}

    def mark_pd_send_completed(
        self, req_id: str, *, covers_tp_group: bool | None = None
    ) -> None:
        if self.worker_handler is not None:
            self.worker_handler.mark_pd_send_completed(
                req_id, covers_tp_group=covers_tp_group
            )

    def shutdown(self) -> None:
        if self.worker_handler is not None:
            self.worker_handler.shutdown()
        if self.scheduler_manager is not None:
            self.scheduler_manager.pd_bridge.release_all()

    # ==============================
    # Scheduler-side methods
    # ==============================

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        if self.scheduler_manager is not None:
            self.scheduler_manager.bind_kv_cache_manager(kv_cache_manager)

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        if self.scheduler_manager is not None:
            self.scheduler_manager.bind_gpu_block_pool(gpu_block_pool)

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.get_loaded_kv_cache_group_ids()
        return super().get_loaded_kv_cache_group_ids(request)  # type: ignore[arg-type]

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
        return 0, False

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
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
        return PrefillOffloadMetadata()

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        if self.scheduler_manager is not None:
            self.scheduler_manager.update_connector_output(connector_output)

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.request_finished(request, block_ids)
        return False, None

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.request_finished_all_groups(
                request, block_ids
            )
        return False, None

    def complete_pd_transfer(self, req_id: str) -> bool:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.complete_pd_transfer(req_id)
        return False

    def get_held_pd_export(self, req_id: str) -> RequestDDRExport | None:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.pd_bridge.get_held_export(req_id)
        return None

    def reset_cache(self) -> bool | None:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.reset_cache()
        return None


__all__ = [
    "PrefillOffloadConnector",
    "PrefillOffloadScheduler",
    "PrefillOffloadWorker",
]
