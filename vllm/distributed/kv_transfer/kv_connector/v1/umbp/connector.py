# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-facing shared UMBP connector."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from vllm.config import KVTransferConfig, VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_events import KVCacheEvent, KVConnectorKVEvents
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    KVLoadRange,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    PromMetric,
    PromMetricT,
)
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput

from .data import (
    BlockIdentityCodec,
    KVLayoutDescriptor,
    KVLayoutPlanner,
    RankTopology,
    UMBPConnectorMetadata,
    UMBPConnectorWorkerMetadata,
    UMBPHandshakeMetadata,
    UMBPNamespace,
    tp_replicated_group_ids,
    tp_replicated_layers,
)
from .runtime import UMBPRuntimeConfig, UMBPRuntimeFactory
from .scheduler import UMBPStoreConnectorScheduler
from .stats import UMBPStoreConnectorStats, UMBPStorePromMetrics
from .worker import UMBPStoreConnectorWorker

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


class UMBPStoreKVEvents(KVConnectorKVEvents):
    """Ordered, deduplicated UMBP events ready for publication."""

    def __init__(self, events: list[KVCacheEvent] | None = None) -> None:
        self._events = list(dict.fromkeys(events or ()))
        self._num_workers = 1

    def add_events(self, events: list[KVCacheEvent]) -> None:
        """Merge duplicate worker reports within one engine step."""
        seen = set(self._events)
        for event in events:
            if event in seen:
                continue
            seen.add(event)
            self._events.append(event)

    def append_events(self, events: Iterable[KVCacheEvent]) -> None:
        """Append events from a later step while preserving repetitions."""
        self._events.extend(events)

    def aggregate(self) -> UMBPStoreKVEvents:
        self._num_workers = 1
        return self

    def pop_common_events(self) -> list[KVCacheEvent]:
        events = self._events
        self._events = []
        return events

    def has_events(self) -> bool:
        return bool(self._events)

    def increment_workers(self, count: int = 1) -> None:
        if count <= 0:
            raise ValueError("count must be positive")
        self._num_workers += count

    def get_all_events(self) -> list[KVCacheEvent]:
        return list(self._events)

    def get_number_of_workers(self) -> int:
        return self._num_workers

    def clear_events(self) -> None:
        self._events.clear()
        self._num_workers = 1


def _reject_stage_missing_groups(kv_cache_config: KVCacheConfig) -> None:
    """Reject missing groups that participate in UMBP's prefix objects."""
    missing = [
        group_id
        for group_id in kv_cache_config.prefix_cacheable_group_ids
        if not kv_cache_config.kv_cache_groups[group_id].layer_names
    ]
    if missing:
        raise NotImplementedError(
            "UMBP with pipeline parallelism needs every transferable, "
            "prefix-cacheable KV cache group on every stage, but this stage "
            f"holds no layers of cache groups {missing}"
        )


def _gather_pp_stage_namespaces(local: UMBPNamespace) -> list[str]:
    """All-gather the namespace each pipeline stage derived, in stage order."""
    from vllm.distributed.parallel_state import get_pp_group

    pp_group = get_pp_group()
    gathered: list[str | None] = [None] * pp_group.world_size
    dist.all_gather_object(gathered, local.value, group=pp_group.cpu_group)
    return [str(value) for value in gathered]


def _warn_if_pp_stages_span_nodes() -> None:
    """Warn when pipeline stages run on several nodes; collective over PP."""
    from vllm.distributed.parallel_state import get_pp_group, in_the_same_node_as

    pp_group = get_pp_group()
    same_node = in_the_same_node_as(pp_group.cpu_group, source_rank=0)
    if pp_group.is_first_rank and not all(same_node):
        logger.warning(
            "UMBP: pipeline stages run on several nodes. Each node's "
            "standalone server holds only the blocks of the stages on that "
            "node and the scheduler queries its own node's server, so stored "
            "prefixes are never hit; keep each pipeline-parallel engine on "
            "one node."
        )


class UMBPStoreConnector(KVConnectorBase_V1, SupportsHMA):
    """vLLM connector lifecycle shared by every UMBP runtime mode."""

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        # Registers the device KV cache with an RDMA engine.
        return KVCacheAccess.REGISTERS

    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config: KVTransferConfig) -> bool:
        # Objects are whole blocks this cache layout stored. The derived
        # namespace fingerprints every per-layer spec, and engines whose other
        # connectors may load foreign bytes derive a separate one (see
        # UMBPNamespace). An explicit key_namespace skips both, so it may hold
        # foreign bytes.
        extra = kv_transfer_config.kv_connector_extra_config
        return extra.get("key_namespace", "auto") == "auto"

    @classmethod
    def requests_sliding_window_replay(
        cls, kv_transfer_config: KVTransferConfig
    ) -> bool:
        # Opt-in: store only compressed KV (e.g. DeepSeek-V4's C4/C128 latents
        # and indexer) and rebuild the SWA cache and compressor states, which
        # would otherwise be many tiny objects, by recomputing the hit's last
        # window. The rebuilt window state is approximate, so off by default.
        extra = kv_transfer_config.kv_connector_extra_config
        return bool(extra.get("rebuild_sliding_window", False))

    @property
    def supports_transfer_polling(self) -> bool:
        return True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        topology = RankTopology.from_vllm_config(vllm_config)
        runtime_config = UMBPRuntimeConfig.from_vllm(
            vllm_config
        ).resolve_for_rank_count(topology.rank_count)
        if topology.pp_size > 1 and runtime_config.mode != "standalone":
            raise NotImplementedError(
                f"{runtime_config.mode} UMBP does not support pipeline "
                "parallelism; use mode='standalone'"
            )
        runtime = UMBPRuntimeFactory.build(runtime_config)
        self._runtime = runtime
        self._topology = topology
        # TP-replicated KV (e.g. MLA latents) is identical on every TP rank;
        # a node-shared pool keeps one copy instead of tp_size copies.
        self._dedup_tp_replicated = getattr(
            runtime, "shares_pool_across_ranks", False
        ) and bool(runtime_config.options.get("dedup_tp_replicated_kv", True))
        self._replicated_groups: frozenset[int] = frozenset()
        self._replicated_parts: tuple[tuple[int, int], ...] = ()
        self._store_submitted = False
        self._kv_cache_events: UMBPStoreKVEvents | None = None
        self._namespace: UMBPNamespace | None = None
        self.connector_scheduler: UMBPStoreConnectorScheduler | None = None
        self.connector_worker: UMBPStoreConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = UMBPStoreConnectorScheduler(
                vllm_config, kv_cache_config, None, None, topology
            )
            namespace = UMBPNamespace.configured(vllm_config)
            if namespace is not None:
                self._bind_scheduler_namespace(namespace)
        else:
            part_layers: dict[str, int] = {}
            if self._dedup_tp_replicated:
                self._replicated_groups = tp_replicated_group_ids(
                    kv_cache_config, topology
                )
                num_groups = len(kv_cache_config.kv_cache_groups)
                for group_id, layers in tp_replicated_layers(
                    kv_cache_config, topology
                ).items():
                    if group_id in self._replicated_groups:
                        continue
                    part = num_groups + group_id
                    self._replicated_parts += ((group_id, part),)
                    part_layers.update(dict.fromkeys(layers, part))
                self._replicated_groups |= {part for _, part in self._replicated_parts}
            self._namespace = UMBPNamespace.from_vllm_config(
                vllm_config, kv_cache_config, part_layers
            )
            if topology.pp_size > 1:
                if UMBPNamespace.configured(vllm_config) is None:
                    # Every stage must report, and key objects by, the same
                    # namespace; collective across the PP group.
                    self._namespace = UMBPNamespace.for_pipeline(
                        _gather_pp_stage_namespaces(self._namespace)
                    )
                _warn_if_pp_stages_span_nodes()
                # After the collectives, so that no stage is left waiting in them.
                _reject_stage_missing_groups(kv_cache_config)
            layout = KVLayoutPlanner.from_kv_cache_config(kv_cache_config, part_layers)
            self.connector_worker = UMBPStoreConnectorWorker(
                runtime.create_worker_handle(
                    self._namespace.value, topology, layout.describe(topology)
                ),
                layout,
                codec=self._codec(self._namespace),
                report_failed_requests=len(kv_cache_config.kv_cache_groups) > 1,
                enable_kv_cache_events=bool(
                    vllm_config.kv_events_config
                    and vllm_config.kv_events_config.enable_kv_cache_events
                ),
            )

    def _codec(self, namespace: UMBPNamespace) -> BlockIdentityCodec:
        topology = self._topology
        return BlockIdentityCodec(
            namespace=namespace,
            tp_rank=topology.tp_rank,
            pp_rank=topology.pp_rank,
            pcp_rank=topology.pcp_rank,
            dcp_rank=topology.dcp_rank,
            replicated_groups=self._replicated_groups,
            replicated_parts=self._replicated_parts,
        )

    def _bind_scheduler_namespace(self, namespace: UMBPNamespace) -> None:
        assert self.connector_scheduler is not None
        self._namespace = namespace
        # Only workers see per-layer specs, so only they plan byte ranges.
        layout = KVLayoutDescriptor(regions=(), topology=self._topology)
        self.connector_scheduler.bind_namespace(
            self._runtime.create_scheduler_handle(
                namespace.value, self._topology, layout
            ),
            self._codec(namespace),
        )

    def get_handshake_metadata(self) -> UMBPHandshakeMetadata | None:
        if self.connector_worker is None or self._namespace is None:
            return None
        return UMBPHandshakeMetadata(
            self._namespace.value,
            tuple(sorted(self._replicated_groups)),
            self._replicated_parts,
        )

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        # Every PP stage reports the shared namespace (see for_pipeline), and
        # only the reported values matter, not the rank they are keyed by.
        self.set_xfer_handshake_metadata(dict(enumerate(metadata.values())))

    def set_xfer_handshake_metadata(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        if self.connector_scheduler is None:
            return
        reports = [
            report
            for report in metadata.values()
            if isinstance(report, UMBPHandshakeMetadata)
        ]
        # Only workers see per-layer specs, so the scheduler adopts their
        # replicated groups even when the namespace is configured.
        replicated = {
            (report.replicated_groups, report.replicated_parts) for report in reports
        }
        if len(replicated) > 1:
            raise ValueError(
                "UMBP workers must report the same replicated groups, got "
                f"{sorted(replicated)}"
            )
        groups, self._replicated_parts = replicated.pop() if replicated else ((), ())
        self._replicated_groups = frozenset(groups)
        if self._namespace is not None:
            if self.connector_scheduler.codec is not None:
                self.connector_scheduler.codec = self._codec(self._namespace)
            return
        # Not every rank reports (PCP without DCP), so require agreement
        # rather than one report per rank.
        namespaces = {report.namespace for report in reports}
        if len(namespaces) != 1:
            raise ValueError(
                "UMBP workers must report exactly one namespace, got "
                f"{sorted(namespaces)}"
            )
        self._bind_scheduler_namespace(UMBPNamespace(namespaces.pop()))

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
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
    ) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    @property
    def supports_load_range(self) -> bool:
        sched = self.connector_scheduler
        return sched is not None and sched.supports_load_range

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        sched = self.connector_scheduler
        return sched is not None and sched.completes_divergent_hits

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        sched = self.connector_scheduler
        if sched is None:
            return super().get_loaded_kv_cache_group_ids(request)
        return sched.loaded_group_ids(request)

    def update_state_after_alloc_for_range(
        self, request: Request, blocks: KVCacheBlocks, load_range: KVLoadRange
    ) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_state_after_alloc_for_range(
            request, blocks, load_range
        )

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        self._kv_cache_manager = kv_cache_manager
        assert self.connector_scheduler is not None
        self.connector_scheduler.bind_kv_cache_manager(kv_cache_manager)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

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

    def update_connector_output(self, connector_output: Any) -> None:
        assert self.connector_scheduler is not None
        events = connector_output.kv_cache_events
        if isinstance(events, UMBPStoreKVEvents):
            worker_events = events.get_all_events()
            invalidate = getattr(self.connector_scheduler, "invalidate_kv_events", None)
            if invalidate is not None:
                invalidate(worker_events)
            if self._kv_cache_events is None:
                self._kv_cache_events = events
            else:
                self._kv_cache_events.append_events(worker_events)
        self.connector_scheduler.update_connector_output(connector_output)
        scheduler_events = self.connector_scheduler.take_events()
        if scheduler_events:
            if self._kv_cache_events is None:
                self._kv_cache_events = UMBPStoreKVEvents(scheduler_events)
            else:
                self._kv_cache_events.append_events(scheduler_events)

    def take_events(self) -> Iterable[KVCacheEvent]:
        if self._kv_cache_events is None:
            return
        yield from self._kv_cache_events.pop_common_events()
        if not self._kv_cache_events.has_events():
            self._kv_cache_events = None

    def has_pending_push_work(self) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.has_pending_push_work()

    def reset_cache(self) -> bool | None:
        if self.connector_scheduler is None:
            return None
        return self.connector_scheduler.reset_store()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        self._store_submitted = False

    def clear_connector_metadata(self) -> None:
        # No-forward steps skip the model runner's wait_for_save hook.
        if self.connector_worker is not None and self.has_connector_metadata():
            self.wait_for_save()
        super().clear_connector_metadata()

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        assert self.connector_worker is not None
        assert isinstance(kv_connector_metadata, UMBPConnectorMetadata)
        self.connector_worker.handle_preemptions(kv_connector_metadata)

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        del kwargs
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UMBPConnectorMetadata)
        self.connector_worker.start_load_kv(forward_context, metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        assert self.connector_worker is not None
        self.connector_worker.wait_for_layer_load(layer_name)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        # Stores are submitted once per step, from wait_for_save.
        return

    def wait_for_save(self) -> None:
        if self._store_submitted:
            return
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UMBPConnectorMetadata)
        self.connector_worker.enqueue_stores(metadata)
        self.connector_worker.wait_for_save()
        self._store_submitted = True

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        assert self.connector_worker is not None
        return self.connector_worker.get_finished(finished_req_ids)

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        finished_sending, finished_recving = self.connector_worker.get_finished(
            finished_req_ids
        )
        return KVConnectorTransferResults(
            finished_sending=set(finished_sending or ()),
            finished_recving=set(finished_recving or ()),
            failed_recving=self.connector_worker.get_failed_recving(),
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    def build_connector_worker_meta(self) -> UMBPConnectorWorkerMetadata:
        assert self.connector_worker is not None
        return self.connector_worker.build_connector_worker_meta()

    def get_kv_connector_stats(self) -> UMBPStoreConnectorStats | None:
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> UMBPStoreConnectorStats | None:
        return UMBPStoreConnectorStats(data=data or {})

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> UMBPStorePromMetrics:
        return UMBPStorePromMetrics(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
        )

    def get_kv_connector_kv_cache_events(self) -> UMBPStoreKVEvents | None:
        assert self.connector_worker is not None
        events = self.connector_worker.get_kv_events()
        if not self.connector_worker.enable_kv_cache_events:
            return None
        # An empty container still counts this worker toward the quorum.
        return UMBPStoreKVEvents(events)

    def shutdown(self) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.close()
        if self.connector_worker is not None:
            self.connector_worker.close()
