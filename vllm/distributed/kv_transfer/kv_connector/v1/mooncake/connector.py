# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Facade entrypoints for Mooncake P2P KV connectors (push and pull)."""

import os
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

import torch

from vllm.config import KVTransferConfig, VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    reject_mixed_dcp_sizes,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.base_worker import (
    MooncakeBaseWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    _validate_layerwise_config,
    only_restores_canonical_kv,
    resolve_connector_config,
    supports_sleep_mode,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    MooncakeConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.pull_worker import (
    MooncakePullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.push_worker import (
    MooncakeConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.scheduler import (
    MooncakeConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.stats import (
    MooncakeKVConnectorStats,
    MooncakePromMetrics,
)
from vllm.distributed.parallel_state import get_pcp_group
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheViews
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

WorkerT = TypeVar("WorkerT", bound=MooncakeBaseWorker)


class MooncakeBaseConnector(KVConnectorBase_V1, SupportsHMA, Generic[WorkerT]):
    """Connector API shared by the Mooncake push and pull connectors.

    Both modes drive the same scheduler; each supplies the worker for its
    transfer direction.
    """

    _cache_hit_source = CacheHitSource.P2P
    _supports_layerwise: ClassVar[bool] = False
    _supports_pcp: ClassVar[bool] = False
    _enable_far: ClassVar[bool] = True

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        return KVCacheAccess.REGISTERS

    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config: KVTransferConfig) -> bool:
        return only_restores_canonical_kv(kv_transfer_config)

    @property
    def supports_transfer_polling(self) -> bool:
        return not self.connector_config.layerwise

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return self._pulls_mamba_state

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        assert vllm_config.kv_transfer_config is not None
        reject_mixed_dcp_sizes(vllm_config)
        self.connector_config = resolve_connector_config(vllm_config.kv_transfer_config)
        if self.connector_config.layerwise:
            if not self._supports_layerwise:
                raise ValueError(
                    f"{type(self).__name__} does not support transfer_mode='layerwise'."
                )
            _validate_layerwise_config(vllm_config, role, kv_cache_config)
        parallel = vllm_config.parallel_config
        if parallel.prefill_context_parallel_size > 1:
            if not self._supports_pcp:
                raise ValueError(
                    f"{type(self).__name__} does not support PCP "
                    "(prefill_context_parallel_size > 1)."
                )
            if parallel.decode_context_parallel_size != 1:
                raise ValueError("Mooncake PCP requires complete KV replicas (DCP=1).")
            if role == KVConnectorRole.WORKER:
                transfer = vllm_config.kv_transfer_config
                assert transfer is not None
                transfer.engine_id = get_pcp_group().broadcast_object(
                    transfer.engine_id, src=0
                )
        super().__init__(vllm_config, role, kv_cache_config)

        assert vllm_config.kv_transfer_config.engine_id is not None
        self.engine_id: EngineId = vllm_config.kv_transfer_config.engine_id
        self._pulls_mamba_state = (
            vllm_config.kv_transfer_config.kv_role == "kv_consumer"
            and any(
                issubclass(group.manager_cls, MambaManager)
                for group in kv_cache_config.transfer_groups
            )
        )

        self.connector_scheduler: MooncakeConnectorScheduler | None = None
        self.connector_worker: WorkerT | None = None
        if role == KVConnectorRole.SCHEDULER:
            assert kv_cache_config is not None, (
                "kv_cache_config is required for SCHEDULER role"
            )
            self.connector_scheduler = MooncakeConnectorScheduler(
                vllm_config,
                self.engine_id,
                kv_cache_config,
                connector_config=self.connector_config,
                enable_far=self._enable_far,
            )

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig):
        if vllm_config.model_config is None:
            logger.warning_once(
                "Unable to detect current VLLM config. "
                "Fallback to default kv cache layout."
            )
            return None
        if vllm_config.model_config.use_mla:
            return None
        logger.info_once(
            "%s setting KV cache layout to LBHNC "
            "for heterogeneous TP-safe KV transfer.",
            cls.__name__,
        )
        return "LBHNC"

    ############################################################
    # Scheduler Side Methods
    ############################################################

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        return self._kv_cache_config.transfer_group_ids

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        if self.connector_scheduler is not None:
            self.connector_scheduler.bind_kv_cache_manager(kv_cache_manager)

    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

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

    ############################################################
    # Worker Side Methods
    ############################################################
    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: KVTransferConfig) -> bool:
        return supports_sleep_mode(kv_transfer_config, os.environ)

    def register_kv_caches(self, kv_caches: KVCacheViews):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def unregister_kv_caches(self) -> None:
        assert self.connector_worker is not None
        self.connector_worker.unregister_kv_caches()

    def restore_kv_caches(self) -> None:
        assert self.connector_worker is not None
        self.connector_worker.restore_kv_caches()

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        assert self.connector_worker is not None
        return self.connector_worker.get_finished()

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        return self.connector_worker.get_transfer_results()

    def get_block_ids_with_load_errors(self) -> set[int]:
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, MooncakeConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        assert self.connector_worker is not None
        self.connector_worker.save_kv_layer(layer_name)

    def can_preempt(self, request_id: str) -> bool:
        return self.connector_scheduler is None or self.connector_scheduler.can_preempt(
            request_id
        )

    def shutdown(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.shutdown()

    def wait_for_save(self) -> None:
        assert self.connector_worker is not None
        metadata = self._connector_metadata
        assert metadata is None or isinstance(metadata, MooncakeConnectorMetadata)
        self.connector_worker.wait_for_save(metadata)

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return MooncakeKVConnectorStats(data=data or {})

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return MooncakePromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )


class MooncakeConnector(MooncakeBaseConnector[MooncakeConnectorWorker]):
    """Push-based (WRITE) Mooncake KV transfer connector."""

    _supports_layerwise: ClassVar[bool] = True
    _supports_pcp: ClassVar[bool] = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        if role == KVConnectorRole.WORKER:
            self.connector_worker = MooncakeConnectorWorker(
                vllm_config,
                self.engine_id,
                kv_cache_config,
                connector_config=self.connector_config,
            )


class MooncakePullConnector(MooncakeBaseConnector[MooncakePullConnectorWorker]):
    """Pull-based (READ) Mooncake KV transfer connector."""

    _enable_far: ClassVar[bool] = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        if role == KVConnectorRole.WORKER:
            self.connector_worker = MooncakePullConnectorWorker(
                vllm_config,
                self.engine_id,
                kv_cache_config,
                connector_config=self.connector_config,
            )
