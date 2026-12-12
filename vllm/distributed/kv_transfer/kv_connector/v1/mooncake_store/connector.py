# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""MooncakeStoreConnector - KV cache connector using MooncakeDistributedStore.

Unlike MooncakeConnector which does direct P2P transfer, this connector
uses MooncakeDistributedStore as a shared KV cache pool. Both producer
and consumer instances read/write KV to/from the store independently,
enabling prefix caching via hash-based deduplication.
"""

import os
from collections import Counter
from collections.abc import Iterable, Sequence
from contextlib import AbstractContextManager
from typing import Any

import torch

from vllm.config import KVTransferConfig, VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_events import (
    BlockStored,
    KVCacheEvent,
    KVConnectorKVEvents,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.distributed.mooncake_store import MooncakeStoreConfig
from vllm.forward_context import ForwardContext
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from .data import MooncakeStoreConnectorMetadata
from .metrics import MooncakeStoreConnectorStats, MooncakeStorePromMetrics
from .scheduler import MooncakeStoreScheduler
from .worker import MooncakeStoreWorker, _extra_config_flag


class MooncakeStoreKVEvents(KVConnectorKVEvents):
    """KV event aggregation for MooncakeStoreConnector."""

    def __init__(
        self,
        num_workers: int,
        group_tp_replication_factors: Sequence[int] = (1,),
    ) -> None:
        if num_workers <= 0:
            raise ValueError("num_workers must be greater than zero.")
        if any(factor <= 0 for factor in group_tp_replication_factors):
            raise ValueError("TP replication factors must be greater than zero.")
        self._event_counter: Counter[KVCacheEvent] = Counter()
        self._num_workers = num_workers
        self._group_tp_replication_factors = tuple(group_tp_replication_factors)

    def add_events(self, events: list[KVCacheEvent]) -> None:
        if not isinstance(events, list):
            raise TypeError("events must be a list of KVCacheEvent.")
        self._event_counter.update(events)

    def _replication_factor(self, event: KVCacheEvent) -> int:
        if not isinstance(event, BlockStored) or event.group_idx is None:
            return 1
        return self._group_tp_replication_factors[event.group_idx]

    def _is_common_event(self, event: KVCacheEvent, count: int) -> bool:
        return count * self._replication_factor(event) >= self._num_workers

    def aggregate(self) -> "MooncakeStoreKVEvents":
        common_events = self.pop_common_events()
        self._event_counter.clear()
        self._event_counter.update(common_events)
        self._num_workers = 1
        return self

    def pop_common_events(self) -> list[KVCacheEvent]:
        common_events = [
            event
            for event, count in self._event_counter.items()
            if self._is_common_event(event, count)
        ]
        for event in common_events:
            del self._event_counter[event]
        return common_events

    def has_events(self) -> bool:
        return bool(self._event_counter)

    def increment_workers(self, count: int = 1) -> None:
        if count <= 0:
            raise ValueError("count must be positive.")
        self._num_workers += count

    def get_all_events(self) -> list[KVCacheEvent]:
        return list(self._event_counter.elements())

    def get_number_of_workers(self) -> int:
        return self._num_workers

    def clear_events(self) -> None:
        self._event_counter.clear()
        self._num_workers = 1

    def __repr__(self) -> str:
        return f"<MooncakeStoreKVEvents events={self.get_all_events()}>"


class MooncakeStoreConnector(KVConnectorBase_V1, SupportsHMA):
    """KV connector using MooncakeDistributedStore as shared KV pool."""

    # Bare connectors built with __new__ in tests read these defaults.
    _load_at_bind: bool = False
    _loads_issued_for: MooncakeStoreConnectorMetadata | None = None

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        # Registers the device KV cache with an RDMA engine.
        return KVCacheAccess.REGISTERS

    @property
    def supports_transfer_polling(self) -> bool:
        return True

    @property
    def wants_settled_allocation(self) -> bool:
        # Early loads write a new load's blocks while the previous step may
        # still be in flight.
        scheduler = getattr(self, "connector_scheduler", None)
        return scheduler is not None and scheduler.wants_settled_allocation is True

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: KVTransferConfig) -> bool:
        extra_config = kv_transfer_config.kv_connector_extra_config
        if extra_config.get("reuse_pd_transfer_engine") is True:
            # The store holds no device regions on a borrowed engine; whether the
            # engine itself can sleep is validated by MooncakeConnector.
            return True
        config = MooncakeStoreConfig.load_from_config()
        if (
            config.protocol != "rdma"
            or not (config.device_name or config.device_name_per_gpu)
            or os.getenv("MC_MS_AUTO_DISC", "0") != "0"
            or any(v in os.environ for v in ("MC_USE_TENT", "MC_USE_TEV1"))
        ):
            raise ValueError(
                "MooncakeStoreConnector sleep requires protocol='rdma', "
                "device_name or device_name_per_gpu set, MC_MS_AUTO_DISC=0 "
                "or unset, and MC_USE_TENT/MC_USE_TEV1 unset. "
                "Sleep with NVLink Fabric is not supported yet."
            )
        return True

    @staticmethod
    def _validate_kv_cache_config(
        vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
    ) -> None:
        from vllm.v1.core.single_type_kv_cache_manager import (
            CrossAttentionManager,
            MambaManager,
        )

        unsupported: list[str] = []
        store_group_ids = kv_cache_config.prefix_cacheable_group_ids
        if not store_group_ids:
            raise ValueError(
                "MooncakeStore requires at least one prefix-cacheable KV cache group"
            )
        for group_id in store_group_ids:
            config = kv_cache_config.kv_cache_groups[group_id].manager_config
            if issubclass(config.manager_cls, CrossAttentionManager):
                unsupported.append(f"group {group_id}: cross-attention")
            params = config.params
            if (
                isinstance(params, MambaManager.Params)
                and not params.enable_prefix_caching
            ):
                unsupported.append(f"group {group_id}: Mamba without prefix caching")
        pcp = vllm_config.parallel_config.prefill_context_parallel_size
        if len(store_group_ids) > 1 and pcp > 1:
            unsupported.append(f"PCP > 1 (pcp={pcp}) with hybrid attention")
        if unsupported:
            raise ValueError(
                "MooncakeStoreConnector does not support: " + "; ".join(unsupported)
            )

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,  # type: ignore[arg-type]
        )
        assert vllm_config.kv_transfer_config is not None
        assert kv_cache_config is not None, "kv_cache_config is required"
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        save_decode_cache = extra_config.get("save_decode_cache", False)
        # Capacity-only: contributes its segment to the store pool but transfers
        # no KV, so the KV-cache-shape invariants below cannot be reached.
        self._capacity_only = (
            self.kv_role == "kv_consumer"
            and not extra_config.get("enable_lookup", True)
            and not save_decode_cache
        )
        if not self._capacity_only:
            self._validate_kv_cache_config(vllm_config, kv_cache_config)
        self._kv_cache_config = kv_cache_config
        self._kv_cache_events: MooncakeStoreKVEvents | None = None

        self.connector_scheduler: MooncakeStoreScheduler | None = None
        self.connector_worker: MooncakeStoreWorker | None = None
        # Worker side (`load_at_bind`): the bound metadata whose loads were
        # issued at bind.
        self._load_at_bind = _extra_config_flag(extra_config, "load_at_bind")
        self._loads_issued_for: MooncakeStoreConnectorMetadata | None = None

        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = MooncakeStoreScheduler(
                vllm_config, kv_cache_config
            )
        else:
            self.connector_worker = MooncakeStoreWorker(vllm_config, kv_cache_config)

    def shutdown(self):
        """Release connector resources on teardown.

        Closes the worker's MooncakeDistributedStore handle. A TransferEngine
        the store created is released with that handle. An engine borrowed from
        MooncakeConnector stays owned by that connector. Invoked from the
        engine's explicit shutdown path and as a backstop from `__del__`;
        a no-op on the scheduler role, which holds no store handle.
        """
        worker = getattr(self, "connector_worker", None)
        if worker is not None:
            worker.close()

    def __del__(self):
        self.shutdown()

    # ============================================================
    # Scheduler-side methods
    # ============================================================

    def on_request_arrival(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_request_arrival(request)

    def on_new_request(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def on_request_arrival_handled(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_request_arrival_handled(request)

    def peek_external_hit(self, request: Request) -> int | None:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.peek_external_hit(request)

    def lookup_in_flight(self, request: Request) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.lookup_in_flight(request)

    def load_lands_before_step(self, request: Request) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.load_lands_before_step(request)

    def confirm_load_before_step(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.confirm_load_before_step(request)

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.bind_gpu_block_pool(gpu_block_pool)

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        assert self.connector_scheduler is not None
        # Slot-packed groups' block IDs index their own pools, and early loads
        # ask each group's pool whether a block was freed recently.
        self.connector_scheduler.bind_group_block_pools(
            [
                manager.block_pool
                for manager in kv_cache_manager.coordinator.single_type_managers
            ]
        )

    def has_pending_push_work(self) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.has_pending_push_work()

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        assert self.connector_worker is not None
        return self.connector_worker.build_connector_worker_meta()

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        if self.connector_scheduler is not None:
            self.connector_scheduler.client.discard(request.request_id)
        # An in-flight store job holds its own reference on the blocks it reads,
        # so a finishing request never has to defer freeing them.
        assert self.connector_scheduler is not None
        self.connector_scheduler.register_finished_lookahead_save(request, block_ids)
        return False, None

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.register_finished_partial_tail(
            request, block_ids, partial_tail_offloads
        )

    def reset_cache(self) -> bool | None:
        """Reset the external Mooncake store on prefix-cache reset.

        Drains the worker send queue, then runs `remove_all` on the
        Mooncake master. Caller must first pause generation (e.g.
        `pause_generation`) so no new puts are enqueued during drain.

        Returns True on ack, False on failure, None for the worker role.
        """
        if self.role == KVConnectorRole.SCHEDULER:
            assert self.connector_scheduler is not None
            # Clear local references to keys we're about to wipe.
            self.connector_scheduler.load_specs.clear()
            self._kv_cache_events = None
            return self.connector_scheduler.reset_store()
        return None

    def update_connector_output(self, connector_output: KVConnectorOutput):
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

        kv_cache_events = connector_output.kv_cache_events
        if not kv_cache_events or not isinstance(
            kv_cache_events, MooncakeStoreKVEvents
        ):
            return

        if self._kv_cache_events is None:
            self._kv_cache_events = kv_cache_events
        else:
            self._kv_cache_events.add_events(kv_cache_events.get_all_events())

    def take_events(self) -> Iterable[KVCacheEvent]:
        if self._kv_cache_events is not None:
            events = self._kv_cache_events.pop_common_events()
            if not self._kv_cache_events.has_events():
                self._kv_cache_events = None
            yield from events

    # ============================================================
    # Worker-side methods
    # ============================================================

    def get_mem_pool_context(self) -> AbstractContextManager | None:
        """Return a context manager for the custom MemPool, or None.

        Called by the Worker before `initialize_kv_cache` so that KV
        cache is allocated from the Mooncake-managed pool when
        `custom_mem_pool` is set in `kv_connector_extra_config`.
        """
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_mem_pool_context()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def unregister_kv_caches(self) -> None:
        assert self.connector_worker is not None
        self.connector_worker.unregister_kv_caches()

    def restore_kv_caches(self) -> None:
        assert self.connector_worker is not None
        self.connector_worker.restore_kv_caches()

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        """Bind the step's metadata; with `load_at_bind`, issue its async
        loads right away.

        The model runner binds right before it launches the step's forward;
        start_load_kv() is called after that launch on steps without
        synchronous loads. Issuing here starts the loads about one step
        earlier. The worker orders them after all GPU work queued so far
        (MooncakeStoreWorker.start_load_kv).

        The RDMA write can now overlap this step's whole forward (before, only
        its tail). That relies on the invariant stock deferred frees rely on:
        a block freed in this step's schedule() and handed to a loading
        request in the same step is not read by this step's forward.
        """
        super().bind_connector_metadata(connector_metadata)
        if self.connector_worker is None or not self._load_at_bind:
            return
        assert isinstance(connector_metadata, MooncakeStoreConnectorMetadata)
        if connector_metadata is self._loads_issued_for:
            # Re-bound for the same step: its loads are already queued.
            return
        self.connector_worker.start_load_kv(connector_metadata)
        self._loads_issued_for = connector_metadata

    def clear_connector_metadata(self) -> None:
        super().clear_connector_metadata()
        self._loads_issued_for = None

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, MooncakeStoreConnectorMetadata)
        if metadata is not self._loads_issued_for:
            self.connector_worker.start_load_kv(metadata)
            self._loads_issued_for = metadata

    def wait_for_layer_load(self, layer_name: str) -> None:
        # No layerwise support - no-op
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        # No layerwise support - no-op
        return

    def wait_for_save(self):
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, MooncakeStoreConnectorMetadata)
        self.connector_worker.wait_for_save(metadata)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, MooncakeStoreConnectorMetadata)
        return self.connector_worker.get_finished(finished_req_ids, metadata)

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        # Polls between steps have no metadata.
        metadata = self._connector_metadata
        assert metadata is None or isinstance(metadata, MooncakeStoreConnectorMetadata)
        return self.connector_worker.get_transfer_results(finished_req_ids, metadata)

    def get_block_ids_with_load_errors(self) -> set[int]:
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    def get_kv_connector_kv_cache_events(
        self,
    ) -> MooncakeStoreKVEvents | None:
        assert self.connector_worker is not None
        if (
            not self.connector_worker.enable_kv_events
            or self.connector_worker.kv_send_thread is None
        ):
            return None
        events = self.connector_worker.get_kv_events()
        # Empty containers still count this worker toward the poll's quorum.
        kv_events = MooncakeStoreKVEvents(
            num_workers=1,
            group_tp_replication_factors=(
                self.connector_worker.group_tp_replication_factors
            ),
        )
        kv_events.add_events(events)
        return kv_events

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return (
            MooncakeStoreConnectorStats(data=data)
            if data is not None
            else MooncakeStoreConnectorStats()
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return MooncakeStorePromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )
