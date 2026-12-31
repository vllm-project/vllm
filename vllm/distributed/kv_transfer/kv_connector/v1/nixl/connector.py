# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL connector facades.

This module hosts the thin facade classes that vLLM's KV-connector layer
instantiates. Almost all the real work lives in the per-mode scheduler
and worker classes; the connector classes here only forward calls.

* `NixlBaseConnector` – common logic shared by pull and push.
* `NixlPullConnector` – pull-based (READ) KV transfer.
* `NixlPushConnector` – push-based (WRITE) KV transfer.
* `NixlConnector` – backward-compatible alias for `NixlPullConnector`.
"""

from typing import TYPE_CHECKING, Any

import torch

from vllm.config import KVTransferConfig, VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    reject_mixed_dcp_sizes,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    CopyBlocksOp,
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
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
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.auto_scheduler import (
    NixlAutoConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.auto_worker import (
    NixlAutoConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
    NixlPullConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler import (
    NixlPushConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    NixlPushConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import (
    NixlKVConnectorStats,
    NixlPromMetrics,
)
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        NixlBaseConnectorScheduler,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews
    from vllm.v1.request import Request

logger = init_logger(__name__)


class NixlBaseConnector(KVConnectorBase_V1, SupportsHMA):
    """Base connector with common logic shared by pull and push modes."""

    _cache_hit_source = CacheHitSource.P2P

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        # With a CPU kv_buffer_device, NIXL registers host staging buffers.
        if kv_transfer_config.kv_buffer_device == "cpu":
            return KVCacheAccess.IN_PROCESS
        # Peers within a host map it through UCX cuda_ipc.
        return KVCacheAccess.REGISTERS | KVCacheAccess.EXPORTS_FABRIC

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return True

    @property
    def supports_transfer_polling(self) -> bool:
        return True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        assert vllm_config.kv_transfer_config is not None
        assert vllm_config.kv_transfer_config.engine_id is not None

        if vllm_config.kv_transfer_config.kv_role == "kv_both":
            logger.warning_once(
                "Using kv_role='kv_both' with NixlConnector is deprecated "
                "and will be removed in a future release. Please set "
                "kv_role='kv_producer' for prefill instances and "
                "kv_role='kv_consumer' for decode instances. "
            )

        reject_mixed_dcp_sizes(vllm_config)
        parallel_config = vllm_config.parallel_config
        pcp_size = parallel_config.prefill_context_parallel_size
        kv_role = vllm_config.kv_transfer_config.kv_role
        if pcp_size > 1 and kv_role in ("kv_consumer", "kv_both"):
            raise NotImplementedError(
                "NixlConnector PCP currently supports kv_producer only. "
                "Consumers and kv_both require "
                "prefill_context_parallel_size=1."
            )
        dcp_size = parallel_config.decode_context_parallel_size
        if (
            pcp_size > 1
            and dcp_size > 1
            and (parallel_config.tensor_parallel_size != 1 or dcp_size != pcp_size)
        ):
            raise NotImplementedError(
                "NixlConnector PCP+DCP requires TP1 with DCP spanning "
                "the full PCP group."
            )
        # TODO: Support PCP with bidirectional KV transfer by tracking separate
        # send and receive completion counts.
        if pcp_size > 1 and vllm_config.kv_transfer_config.get_from_extra_config(
            "bidirectional_kv_xfer", False
        ):
            raise NotImplementedError(
                "NixlConnector PCP producers do not support bidirectional KV transfer."
            )

        if parallel_config.pipeline_parallel_size > 1:
            if kv_role != "kv_producer":
                raise NotImplementedError(
                    "NIXL connectors support pipeline_parallel_size > 1 only for "
                    "kv_producer. Use pipeline_parallel_size=1 for kv_consumer "
                    "or kv_both."
                )
            if vllm_config.kv_transfer_config.get_from_extra_config(
                "bidirectional_kv_xfer", False
            ):
                raise NotImplementedError(
                    "NIXL connectors do not support bidirectional KV transfer with PP. "
                    "Set pipeline_parallel_size=1 or disable bidirectional_kv_xfer."
                )

        self.kv_cache_config = kv_cache_config
        self.kv_transfer_config = vllm_config.kv_transfer_config
        # Subclasses must set self.connector_scheduler and self.connector_worker
        self.connector_scheduler: NixlBaseConnectorScheduler | None = None
        self.connector_worker: NixlBaseConnectorWorker | None = None

    @property
    def engine_id(self) -> EngineId:
        # Read from the config, which a checkpoint restore updates.
        engine_id = self.kv_transfer_config.engine_id
        assert engine_id is not None
        return engine_id

    ############################################################
    # Class Methods
    ############################################################
    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: KVTransferConfig) -> bool:
        # Push producers keep the decoder's KV cache registration across its sleep.
        return False

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig):
        if vllm_config.model_config is None:
            logger.warning_once(
                "Unable to detect current VLLM config. "
                "Fallback to default kv cache layout."
            )
            return None
        use_mla = vllm_config.model_config.use_mla
        if use_mla:
            # return None when we have mla
            # as the layout should not matter in that case,
            # which fallback to the default behavior.
            return None
        logger.info_once(
            "NixlConnector setting KV cache layout to LBHNC for "
            "better xfer performance."
        )
        return "LBHNC"

    ############################################################
    # Scheduler Side Methods
    ############################################################

    @property
    def has_unordered_loads(self) -> bool:
        # A bidirectional producer also pulls KV from D.
        return super().has_unordered_loads or bool(
            self._kv_transfer_config.get_from_extra_config(
                "bidirectional_kv_xfer", False
            )
        )

    def get_finished_count(self) -> int | None:
        return None

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        return self._kv_cache_config.transfer_group_ids

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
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

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        """Set handshake metadata keyed by (pp_rank, tp_rank) so the side
        channel can serve every PP stage's agent metadata.

        Args:
            metadata (dict): the handshake metadata to set.

        """
        assert self.connector_scheduler is not None
        self.connector_scheduler.set_xfer_handshake_metadata(metadata)

    ############################################################
    # Worker Side Methods
    ############################################################
    def register_kv_caches(self, kv_caches: "KVCacheViews"):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp):
        assert self.connector_worker is not None
        self.connector_worker.set_host_xfer_buffer_ops(copy_operation)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Get the finished recving and sending requests."""
        assert self.connector_worker is not None
        return self.connector_worker.get_finished()

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        # Replicated-KV PCP: D sees and reads from rank 0 only. Ranks > 0 report
        # each request as sent at once, and the aggregation over all world_size
        # workers needs those reports, so pass them through.
        return self.connector_worker.get_transfer_results()

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Get block IDs that failed to load via NIXL."""
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return (
            NixlKVConnectorStats(data=data)
            if data is not None
            else NixlKVConnectorStats()
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return NixlPromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """NixlConnector does not do layerwise saving."""
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> None:
        """NixlConnector does not save explicitly."""
        pass

    def wait_for_save(self):
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        if self.connector_worker.use_host_buffer and self.connector_worker.copy_blocks:
            self.connector_worker.save_kv_to_host(self._connector_metadata)

    def has_pending_push_work(self) -> bool:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.has_pending_push_work()
        return False

    def shutdown(self):
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
        if self.connector_scheduler is not None:
            self.connector_scheduler.shutdown()

    def checkpoint_prepare(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.checkpoint_prepare()
        if self.connector_scheduler is not None:
            self.connector_scheduler.checkpoint_prepare()

    def checkpoint_restore(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.checkpoint_restore()
        if self.connector_scheduler is not None:
            self.connector_scheduler.checkpoint_restore()

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        """Get the KVConnector handshake metadata for this connector.
        This metadata is used for out-of-band connector handshake
        between P/D workers.

        Returns:
            KVConnectorHandshakeMetadata: the handshake metadata.
            None if no handshake metadata is available.

        """
        assert self.connector_worker is not None
        if (
            self.kv_transfer_config.kv_role == "kv_producer"
            and self.connector_worker.pcp_rank > 0
            and not self.connector_worker.pcp_dcp_sharded
        ):
            return None
        return self.connector_worker.xfer_handshake_metadata


class NixlPullConnector(NixlBaseConnector):
    """Pull-based (READ) NIXL KV transfer connector."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = NixlPullConnectorScheduler(
                vllm_config, self.engine_id, kv_cache_config
            )
            self.connector_worker = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = NixlPullConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config
            )

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: KVTransferConfig) -> bool:
        # Sleep mode is only validated with the UCX backend.
        return kv_transfer_config.get_from_extra_config("backends", ["UCX"]) == ["UCX"]

    @classmethod
    def supports_checkpoint(cls, vllm_config: VllmConfig) -> bool:
        # UCX state from before the capture breaks the restore, so the agent
        # must be created at restore.
        return vllm_config.model_config.checkpoint_prepare_on_startup

    def unregister_kv_caches(self) -> None:
        assert self.connector_worker is not None
        self.connector_worker.unregister_kv_caches()

    def restore_kv_caches(self) -> None:
        assert self.connector_worker is not None
        self.connector_worker.restore_kv_caches()

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self.connector_worker, NixlPullConnectorWorker)
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)


class NixlPushConnector(NixlBaseConnector):
    """Push-based (WRITE) NIXL KV transfer connector."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        self.connector_scheduler: NixlPushConnectorScheduler | None = None
        self.connector_worker: NixlPushConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = NixlPushConnectorScheduler(
                vllm_config, self.engine_id, kv_cache_config
            )
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = NixlPushConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config
            )
        else:
            raise ValueError(f"Unsupported KVConnectorRole: {role}")

    def can_preempt(self, request_id: str) -> bool:
        return (
            self.connector_scheduler is None
            or self.connector_scheduler.far.can_preempt(request_id)
        )

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        """Drive push processing on the worker.

        The worker enqueues registrations / finished blocks for the
        background `nixl-push-writer` thread; armed blocks are handed over
        in `wait_for_save`. The writer issues the WRITE transfers and polls
        NIXL notifs without further engine-thread involvement.
        """
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)

    def wait_for_save(self):
        super().wait_for_save()
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.wait_for_save(self._connector_metadata)


class NixlAutoConnector(NixlBaseConnector):
    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        parallel_config = vllm_config.parallel_config
        if parallel_config.decode_context_parallel_size > 1:
            raise NotImplementedError(
                "NixlAutoConnector does not support decode_context_parallel_size > 1."
            )
        if parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "NixlAutoConnector does not support pipeline_parallel_size > 1."
            )
        self.connector_scheduler: NixlAutoConnectorScheduler | None = None
        self.connector_worker: NixlAutoConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = NixlAutoConnectorScheduler(
                vllm_config, self.engine_id, kv_cache_config
            )
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = NixlAutoConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config
            )
        else:
            raise ValueError(f"Unsupported KVConnectorRole: {role}")

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)


# Backward compatibility: NixlConnector is the pull-based connector.
NixlConnector = NixlPullConnector


__all__ = [
    "NixlAutoConnector",
    "NixlBaseConnector",
    "NixlConnector",
    "NixlPullConnector",
    "NixlPushConnector",
]
