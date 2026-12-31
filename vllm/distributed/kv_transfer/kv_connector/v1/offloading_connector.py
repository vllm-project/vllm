# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable
from functools import cached_property
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.kv_transfer import KVCacheAccess, KVTransferConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorTransferResults,
    KVLoadRange,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
    get_offloading_group_ids,
    validate_extra_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
    OffloadPromMetrics,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.forward_context import ForwardContext
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request


class OffloadingConnector(KVConnectorBase_V1, SupportsHMA):
    @cached_property
    def _bounding_group_ids(self) -> tuple[int, ...]:
        """Prefix-cacheable groups this connector does not offload.

        Never offer tokens for a range some group cannot cover: past such a
        group's own cached prefix its KV would be left unwritten.
        """
        offloaded = set(get_offloading_group_ids(self._kv_cache_config))
        return tuple(
            group_id
            for group_id, group in enumerate(self._kv_cache_config.kv_cache_groups)
            if group.prefix_cacheable and group_id not in offloaded
        )

    @property
    def scheduler(self) -> OffloadingConnectorScheduler:
        assert self.connector_scheduler is not None
        return self.connector_scheduler

    @property
    def requires_kv_delivery(self) -> bool:
        # Runs as kv_both, but is a best-effort cache: a dropped save is just a
        # future cache miss, so opt out of the producer-role default.
        return False

    @property
    def supports_transfer_polling(self) -> bool:
        return True

    @property
    def has_unordered_loads(self) -> bool:
        # Loads wait for the compute stream before writing to the device.
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(vllm_config, role, kv_cache_config)

        offloading_config = build_offloading_config(vllm_config, kv_cache_config)
        self._canonical_layout = offloading_config.canonical_layout
        validate_extra_config(offloading_config)
        spec = OffloadingSpecFactory.create_spec(offloading_config)

        self.connector_scheduler: OffloadingConnectorScheduler | None = None
        self.connector_worker: OffloadingConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = OffloadingConnectorScheduler(
                spec, vllm_config, kv_cache_config
            )
            self.retained_hit_group_ids = self._retained_attention_groups()
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = OffloadingConnectorWorker(
                spec, vllm_config, kv_cache_config
            )

    def _retained_attention_groups(self) -> tuple[int, ...]:
        # With one full-attention group and aligned recurrent states, a
        # divergent shared prefix ends exactly at the GPU attention hit.
        config = self.scheduler.config
        groups = config.kv_group_configs
        if (
            len(groups) < 2
            or len(groups) != len(self._kv_cache_config.kv_cache_groups)
            or config.blocks_per_chunk != 1
            or config.supports_partial_tail
            or any(g.tokens_per_block != config.tokens_per_hash for g in groups)
        ):
            return ()
        attention = [g for g in groups if not g.requires_cow_source]
        if len(attention) != 1 or attention[0].manager_cls is not FullAttentionManager:
            return ()
        return (attention[0].group_idx,)

    def shutdown(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
        if self.connector_scheduler is not None:
            self.connector_scheduler.shutdown()

    def register_kv_caches(self, kv_caches: KVCacheViews):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata):
        assert self.connector_worker is not None
        assert isinstance(kv_connector_metadata, OffloadingConnectorMetadata)
        self.connector_worker.handle_preemptions(kv_connector_metadata)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, OffloadingConnectorMetadata)
        self.connector_worker.start_kv_transfers(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        pass

    def wait_for_save(self):
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, OffloadingConnectorMetadata)
        # Defer store jobs to the next step's start_kv_transfers.
        self.connector_worker.prepare_store_kv(self._connector_metadata)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        return self.connector_worker.get_finished(finished_req_ids)

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        results = super().get_transfer_results(finished_req_ids)
        assert self.connector_worker is not None
        results.failed_recving = self.connector_worker.take_failed_recving()
        return results

    def get_block_ids_with_load_errors(self) -> set[int]:
        if self.connector_worker is None:
            return set()
        return self.connector_worker.get_block_ids_with_load_errors()

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        if self.connector_worker is not None:
            return self.connector_worker.build_connector_worker_meta()
        return None

    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request,
            num_computed_tokens,
            max_num_new_tokens=self._max_loadable_tokens(request, num_computed_tokens),
            commit_readable_hits=self._commit_readable_hits(),
        )

    def _commit_readable_hits(self) -> bool:
        """Whether to commit a hit that is readable now. Without block
        reclaim, `prepare_load` pins it when its GPU blocks are allocated."""
        manager = self._kv_cache_manager
        return manager is None or manager.reclaim_blocks is not None

    def _max_loadable_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> int | None:
        """How far past `num_computed_tokens` a load may reach, if bounded.

        Bounded by the deepest prefix the groups this connector does not
        offload already hold, since nothing refills them beyond it.
        """
        if not self._bounding_group_ids:
            return None
        assert self._kv_cache_manager is not None
        per_group_hits = self._kv_cache_manager.get_num_cached_tokens_per_group(request)
        bound = min(per_group_hits[group_id] for group_id in self._bounding_group_ids)
        return max(0, bound - num_computed_tokens)

    def get_external_cache_hit_sources(
        self,
        request: "Request",
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_external_cache_hit_sources(
            request, num_external_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    @cached_property
    def supports_load_range(self) -> bool:
        if self.connector_scheduler is None:
            return False
        groups = self.scheduler.config.kv_group_configs
        offloaded = {g.group_idx for g in groups}
        return (
            any(g.manager_cls is FullAttentionManager for g in groups)
            and all(
                g.manager_cls
                in (FullAttentionManager, SlidingWindowManager, MambaManager)
                for g in groups
            )
            and all(
                i in offloaded or not issubclass(g.manager_cls, FullAttentionManager)
                for i, g in enumerate(self._kv_cache_config.kv_cache_groups)
            )
        )

    def get_loadable_window_group_ids(
        self, request: Request, end_token: int
    ) -> tuple[int, ...]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_loadable_window_group_ids(
            request, end_token
        )

    def update_state_after_alloc_for_range(
        self, request: Request, blocks: KVCacheBlocks, load_range: KVLoadRange
    ) -> None:
        # The worker can skip blocks within a chunk, so scheduler block
        # alignment suffices even with multiple GPU blocks per chunk.
        assert self.supports_load_range
        self.scheduler.update_state_after_alloc(
            request,
            blocks,
            load_range.num_tokens,
            load_range=load_range,
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def has_pending_push_work(self) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.has_pending_push_work()

    def update_connector_output(self, connector_output: KVConnectorOutput):
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def take_events(self) -> Iterable[KVCacheEvent]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_events()

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        extra_config = kv_transfer_config.kv_connector_extra_config
        spec_cls = OffloadingSpecFactory.get_spec_cls(extra_config)
        return KVCacheAccess[spec_cls.kv_cache_access(extra_config).name]

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        if vllm_config.attention_config.hisparse_config is not None:
            # Match HiSparseConnector. Offload copies whole blocks, which works
            # with either block-outermost layout.
            return "BLHNC" if vllm_config.model_config.use_mla else "BLNHC"
        return "LBHNC"

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        self._kv_cache_manager = kv_cache_manager
        if self.connector_scheduler is not None:
            # Only the top-level connector selects groups for retention.
            retained = self.retained_hit_group_ids
            self.connector_scheduler.reuse_attention = bool(
                retained and retained == kv_cache_manager.retained_hit_group_ids
            )
            self.connector_scheduler.bind_core_block_ids(kv_cache_manager.get_block_ids)

            def cached_block_ids(
                block_hash: BlockHash, group_ids: list[int]
            ) -> list[int] | None:
                if not group_ids:
                    return None
                block_ids: list[int] = []
                for group_id in group_ids:
                    block_id = kv_cache_manager.get_cached_block_id(
                        block_hash, group_id
                    )
                    if block_id is None or kv_cache_manager.is_block_unmaterialized(
                        block_id
                    ):
                        return None
                    block_ids.append(block_id)
                return block_ids

            self.connector_scheduler.bind_cached_block_ids(cached_block_ids)

    def reset_cache(self) -> bool | None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.reset_cache()
        return True

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.get_stats()
        return None

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return (
            OffloadingConnectorStats(data=data)
            if data is not None
            else OffloadingConnectorStats()
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return OffloadPromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )
