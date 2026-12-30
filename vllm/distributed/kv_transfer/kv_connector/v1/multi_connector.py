# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from math import lcm
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch

from vllm.config import VllmConfig
from vllm.config.kv_transfer import KVCacheAccess, KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBaseType
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    CopyBlocksOp,
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    KVConnectorWorkerMetadata,
    KVLoadRange,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import (
    KVConnectorOutput,
    KVLoadAttestation,
    KVLoadFailureReport,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews
    from vllm.v1.request import Request

logger = init_logger(__name__)

_K = TypeVar("_K")


@dataclass(frozen=True)
class ConnectorLoad:
    connector_index: int
    load_range: KVLoadRange
    use_range_api: bool


@dataclass(frozen=True)
class RequestLoadPlan:
    assignments: tuple[ConnectorLoad, ...]
    is_async: bool
    fallback_index: int
    load_modes: tuple[bool, ...]
    loaded_group_ids: tuple[int, ...] = ()

    @property
    def num_tokens(self) -> int:
        return sum(a.load_range.num_tokens for a in self.assignments)

    @property
    def connector_indices(self) -> tuple[int, ...]:
        return tuple(a.connector_index for a in self.assignments)


@dataclass
class AsyncLoadProgress:
    unfinished_connector_indices: set[int]
    has_error: bool = False
    request_finished: bool = False
    # The transfer generations echoed by the children that already finished
    # this range load; retained across polls until the last child completes.
    generation_votes: list[int | None] = field(default_factory=list)


@dataclass
class MultiKVConnectorMetadata(KVConnectorMetadata):
    metadata: tuple[KVConnectorMetadata, ...]
    extra_async_saves: dict[str, int] | None = None
    pending_async_loads: dict[str, tuple[int, ...]] | None = None


@dataclass
class MultiKVConnectorWorkerMetadata(KVConnectorWorkerMetadata):
    metadata: tuple[KVConnectorWorkerMetadata | None, ...]

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        assert isinstance(other, MultiKVConnectorWorkerMetadata)

        assert len(self.metadata) == len(other.metadata)
        metadata_list = []
        for metadata1, metadata2 in zip(self.metadata, other.metadata):
            if metadata1 is None:
                metadata_list.append(metadata2)
            elif metadata2 is None:
                metadata_list.append(metadata1)
            else:
                metadata_list.append(metadata1.aggregate(metadata2))

        return MultiKVConnectorWorkerMetadata(metadata=tuple(metadata_list))


@dataclass
class MultiKVConnectorHandshakeMetadata(KVConnectorHandshakeMetadata):
    """One worker's handshake metadata, an entry per sub-connector."""

    metadata: tuple[KVConnectorHandshakeMetadata | None, ...]


@dataclass
class MultiKVConnectorStats(KVConnectorStats):
    """Maintain a dict of KVConnectorStats objects, one for each connector.
    This is used to aggregate the stats from all connectors separately.
    """

    def to_dict(self) -> dict[str, Any]:
        return {
            connector_id: stats.to_dict() for connector_id, stats in self.data.items()
        }

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        for connector_id, stats in other.data.items():
            if connector_id not in self.data:
                self[connector_id] = stats
            else:
                assert isinstance(stats, type(self.data[connector_id]))
                self[connector_id] = self[connector_id].aggregate(stats)
        return self

    def reset(self):
        for stats in self.data.values():
            stats.reset()

    def reduce(self) -> dict[str, Any]:
        # TODO (NickLucche) Adjust for logging on separate lines
        return {
            connector_id: stats.reduce() for connector_id, stats in self.data.items()
        }

    def is_empty(self) -> bool:
        return all(stats.is_empty() for stats in self.data.values())

    def __getitem__(self, connector_id: str) -> KVConnectorStats:
        return self.data[connector_id]

    def __setitem__(self, connector_id: str, stats: KVConnectorStats):
        self.data[connector_id] = stats


class MultiKVConnectorPromMetrics(KVConnectorPromMetrics):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
        prom_metrics: dict[str, KVConnectorPromMetrics],
    ):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        self._prom_metrics = prom_metrics

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0):
        for connector_id, stats_data in transfer_stats_data.items():
            prom_metrics = self._prom_metrics.get(connector_id)
            if prom_metrics is not None:
                prom_metrics.observe(stats_data, engine_idx)


class MultiConnector(KVConnectorBase_V1, SupportsHMA):
    """A wrapper for using multiple KVConnectors at the same time.

    The default logic is:
    - Load KV from the first connector that advertises available tokens.
    - Save to all connectors.

    With `load_policy=range_aware`, ordered connectors may load contiguous,
    non-overlapping ranges of the same prefix.
    """

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        """MultiConnector requires PIECEWISE CUDA graph mode if any of its
        child connectors require it.
        """
        connectors_config = extra_config.get("connectors", [])
        for conn_config in connectors_config:
            temp_ktc = KVTransferConfig(**conn_config)
            connector_cls = KVConnectorFactory.get_connector_class(temp_ktc)
            child_extra_config = conn_config.get("kv_connector_extra_config", {})
            if connector_cls.requires_piecewise_for_cudagraph(child_extra_config):
                return True
        return False

    @classmethod
    def all_children_support_hma(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        """Return True only if every configured child connector supports HMA."""
        connectors_config = kv_transfer_config.kv_connector_extra_config.get(
            "connectors", []
        )
        if not connectors_config:
            return False
        for conn_config in connectors_config:
            child_config = KVTransferConfig(
                **{"engine_id": kv_transfer_config.engine_id, **conn_config}
            )
            if not KVConnectorFactory.supports_hma_config(child_config):
                return False
        return True

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(
            vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config
        )

        assert vllm_config.kv_transfer_config is not None
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        load_policy = extra_config.get("load_policy")
        if load_policy not in (None, "range_aware"):
            raise ValueError(f"Unknown MultiConnector load_policy: {load_policy!r}")

        self._connectors: list[KVConnectorBase_V1] = []
        self._ktc_kv_transfer_config = []
        for connector_cls, temp_config in self._get_connector_classes_and_configs(
            vllm_config
        ):
            self._connectors.append(connector_cls(temp_config, role, kv_cache_config))
            self._ktc_kv_transfer_config.append(temp_config.kv_transfer_config)

        self._range_load = load_policy == "range_aware"
        self._scheduler_block_size = None
        if self._range_load:
            self._scheduler_block_size, _ = resolve_kv_cache_block_sizes(
                kv_cache_config, vllm_config
            )
        self._all_support_hma = MultiConnector.all_children_support_hma(
            vllm_config.kv_transfer_config
        )
        assert (
            vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            or self._all_support_hma
        ), "HMA should not be enabled unless all sub-connectors support it"

        # A mapping from request id to the index of the connector chosen to
        # load the request from (if any).
        self._requests_to_connector: dict[str, int] = {}
        self._load_plans: dict[str, RequestLoadPlan] = {}
        self._async_load_connectors_to_send: dict[str, tuple[int, ...]] = {}
        self._async_load_progress: dict[str, AsyncLoadProgress] = {}
        # Range-load children are notified of the attempt identity only once
        # update_state_after_alloc resolves the final prefix plan; the
        # generation captured at admission is held here until then.
        self._pending_attempt_generations: dict[str, int] = {}

        # Keeps track of *additional* remaining async saves (beyond 1) to be
        # finished per request. Propagated from scheduler to worker side via
        # the connector metadata.
        self._extra_async_saves: dict[str, int] = {}

    @property
    def sub_connectors(self) -> list[KVConnectorBase_V1]:
        return list(self._connectors)

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return bool(self._connectors) and all(
            c.supports_divergent_local_hybrid_hits for c in self._connectors
        )

    @property
    def supports_transfer_polling(self) -> bool:
        return bool(self._connectors) and all(
            c.supports_transfer_polling for c in self._connectors
        )

    @property
    def supports_attempt_terminal_identity(self) -> bool:
        """A MultiConnector can echo the attempt generation on terminal
        receives only when every child that may serve a load can."""
        return bool(self._connectors) and all(
            getattr(c, "supports_attempt_terminal_identity", False) is True
            for c in self._connectors
        )

    @classmethod
    def supports_lookahead_block_hashes(
        cls, kv_transfer_config: "KVTransferConfig"
    ) -> bool:
        connectors_config = kv_transfer_config.kv_connector_extra_config.get(
            "connectors", []
        )
        if not connectors_config:
            return False
        for conn_config in connectors_config:
            child_config = KVTransferConfig(
                **{"engine_id": kv_transfer_config.engine_id, **conn_config}
            )
            connector_cls = KVConnectorFactory.get_connector_class(child_config)
            if not connector_cls.supports_lookahead_block_hashes(child_config):
                return False
        return True

    @staticmethod
    def _build_child_config(
        parent: "KVTransferConfig", child: dict[str, Any]
    ) -> "KVTransferConfig":
        cfg: dict[str, Any] = {"engine_id": parent.engine_id, **child}
        if parent.kv_connector_extra_config.get("load_policy") == "range_aware":
            # Another child's range may complete this child's prefix hit,
            # including the windows at its end.
            cfg["kv_connector_extra_config"] = {
                **child.get("kv_connector_extra_config", {}),
                "range_aware_load": True,
            }
        return KVTransferConfig(**cfg)

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: "KVTransferConfig") -> KVCacheAccess:
        access = KVCacheAccess.IN_PROCESS
        for conn_config in kv_transfer_config.kv_connector_extra_config.get(
            "connectors", []
        ):
            child_config = cls._build_child_config(kv_transfer_config, conn_config)
            access |= KVConnectorFactory.kv_cache_access(child_config)
        return access

    @property
    def requires_kv_delivery(self) -> bool:
        return any(c.requires_kv_delivery for c in self._connectors)

    @property
    def has_unordered_loads(self) -> bool:
        return any(c.has_unordered_loads for c in self._connectors)

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        children = [
            cls._build_child_config(kv_transfer_config, c)
            for c in kv_transfer_config.kv_connector_extra_config.get("connectors", [])
        ]
        return bool(children) and all(
            KVConnectorFactory.get_connector_class(c).supports_sleep_mode(c)
            for c in children
        )

    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        children = [
            cls._build_child_config(kv_transfer_config, c)
            for c in kv_transfer_config.kv_connector_extra_config.get("connectors", [])
        ]
        return bool(children) and all(
            KVConnectorFactory.get_connector_class(c).only_restores_canonical_kv(c)
            for c in children
        )

    @classmethod
    def supports_replayssm(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        children = [
            cls._build_child_config(kv_transfer_config, c)
            for c in kv_transfer_config.kv_connector_extra_config.get("connectors", [])
        ]
        return bool(children) and all(
            KVConnectorFactory.get_connector_class(c).supports_replayssm(c)
            for c in children
        )

    @classmethod
    def requests_sliding_window_replay(
        cls, kv_transfer_config: "KVTransferConfig"
    ) -> bool:
        children = [
            cls._build_child_config(kv_transfer_config, c)
            for c in kv_transfer_config.kv_connector_extra_config.get("connectors", [])
        ]
        return bool(children) and all(
            KVConnectorFactory.get_connector_class(c).requests_sliding_window_replay(c)
            for c in children
        )

    @classmethod
    def _get_connector_classes_and_configs(
        cls, vllm_config: "VllmConfig"
    ) -> list[tuple[type[KVConnectorBaseType], "VllmConfig"]]:
        assert vllm_config.kv_transfer_config is not None
        ktcs = vllm_config.kv_transfer_config.kv_connector_extra_config.get(
            "connectors"
        )
        assert ktcs is not None
        ret: list[tuple[type[KVConnectorBaseType], VllmConfig]] = []
        for ktc in ktcs:
            temp_config = copy.copy(vllm_config)
            temp_config.kv_transfer_config = cls._build_child_config(
                vllm_config.kv_transfer_config, ktc
            )
            ret.append(
                (
                    KVConnectorFactory.get_connector_class(
                        temp_config.kv_transfer_config
                    ),
                    temp_config,
                )
            )
        return ret

    def register_kv_caches(self, kv_caches: "KVCacheViews"):
        for c in self._connectors:
            c.register_kv_caches(kv_caches)

    def unregister_kv_caches(self) -> None:
        for c in self._connectors:
            c.unregister_kv_caches()

    def restore_kv_caches(self) -> None:
        for c in self._connectors:
            c.restore_kv_caches()

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        for connector in self._connectors:
            connector.bind_kv_cache_manager(kv_cache_manager)

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        for c in self._connectors:
            c.bind_gpu_block_pool(gpu_block_pool)

    # We must override the base class method here because we need to bind
    # the metadata to each connector in the order of the connectors in the
    # MultiKVConnectorMetadata.
    #
    # Note: Call the base class method to ensure metadata is also set on the
    # MultiConnector instance itself; otherwise, `has_connector_metadata()` will
    # always return False.
    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        assert isinstance(connector_metadata, MultiKVConnectorMetadata)
        if connector_metadata.extra_async_saves:
            self._extra_async_saves.update(connector_metadata.extra_async_saves)
        if self._range_load and connector_metadata.pending_async_loads:
            self._async_load_progress.update(
                {
                    req_id: AsyncLoadProgress(set(connector_ids))
                    for req_id, connector_ids in (
                        connector_metadata.pending_async_loads.items()
                    )
                }
            )
        for c, cm in zip(self._connectors, connector_metadata.metadata):
            c.bind_connector_metadata(cm)
        super().bind_connector_metadata(connector_metadata)

    def clear_connector_metadata(self) -> None:
        for c in self._connectors:
            c.clear_connector_metadata()
        super().clear_connector_metadata()

    def shutdown(self):
        exception: Exception | None = None
        for c in self._connectors:
            try:
                c.shutdown()
            except Exception as e:
                logger.exception(
                    "Exception during connector %s shutdown.", c.__class__.__name__
                )
                exception = e
        if exception:
            raise exception

    # ==============================
    # Worker-side methods
    # ==============================
    def get_mem_pool_context(self) -> AbstractContextManager | None:
        """Forward a custom KV cache memory pool from a child connector.

        KV cache is allocated once and can only live in one pool, so at
        most one child may provide a context.
        """
        found: list[tuple[str, AbstractContextManager]] = []
        for connector in self._connectors:
            if (ctx := connector.get_mem_pool_context()) is not None:
                found.append((type(connector).__name__, ctx))

        if len(found) > 1:
            names = [name for name, _ in found]
            raise ValueError(
                f"Multiple connectors provide a KV cache memory pool {names}; "
                "KV cache is allocated once and can only live in one pool. "
                "Configure custom_mem_pool on at most one connector."
            )
        return found[0][1] if found else None

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        for c in self._connectors:
            c.start_load_kv(forward_context, **kwargs)

    def finish_forward(self) -> None:
        for c in self._connectors:
            c.finish_forward()

    def reset_capture_state(self) -> None:
        for c in self._connectors:
            c.reset_capture_state()

    def on_kv_cache_ready(self) -> None:
        for c in self._connectors:
            c.on_kv_cache_ready()

    def wait_for_layer_load(self, layer_name: str) -> None:
        for c in self._connectors:
            c.wait_for_layer_load(layer_name)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> None:
        for c in self._connectors:
            c.save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)

    def wait_for_save(self):
        for c in self._connectors:
            c.wait_for_save()

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        results = self.get_transfer_results(finished_req_ids)
        return (
            results.finished_sending or None,
            results.finished_recving or None,
        )

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        results = KVConnectorTransferResults()
        completed_loads: list[str] = []
        child_generation_votes: dict[str, list[int | None]] = {}

        def record_child_generation(req_id: str, child_results) -> None:
            child_generation_votes.setdefault(req_id, []).append(
                (child_results.finished_recving_generations or {}).get(req_id)
            )

        if self._range_load:
            for req_id in finished_req_ids:
                progress = self._async_load_progress.get(req_id)
                if progress is not None:
                    # Request cancellation does not stop in-flight KV writes.
                    progress.request_finished = True
                    if not progress.unfinished_connector_indices:
                        completed_loads.append(req_id)

        for i, c in enumerate(self._connectors):
            child_results = c.get_transfer_results(finished_req_ids)
            results.kv_checksums.update(child_results.kv_checksums)
            results.failed_sync_recving.update(child_results.failed_sync_recving)
            if not self._range_load:
                results.finished_recving.update(child_results.finished_recving)
                results.failed_recving.update(child_results.failed_recving)
                for req_id in child_results.finished_recving:
                    record_child_generation(req_id, child_results)
            else:
                for req_id in child_results.failed_recving:
                    progress = self._async_load_progress.get(req_id)
                    if (
                        progress is not None
                        and i in progress.unfinished_connector_indices
                    ):
                        progress.has_error = True
                for req_id in child_results.finished_recving:
                    progress = self._async_load_progress.get(req_id)
                    if progress is not None:
                        if i not in progress.unfinished_connector_indices:
                            continue
                        progress.unfinished_connector_indices.remove(i)
                        progress.generation_votes.append(
                            (child_results.finished_recving_generations or {}).get(
                                req_id
                            )
                        )
                        if progress.unfinished_connector_indices:
                            continue
                        if progress.has_error:
                            results.failed_recving.add(req_id)
                        if progress.request_finished:
                            completed_loads.append(req_id)
                        generation = self._terminal_generation_from_votes(
                            req_id, progress.generation_votes
                        )
                        if generation is not None:
                            results.finished_recving_generations[req_id] = generation
                    elif req_id in child_results.failed_recving:
                        results.failed_recving.add(req_id)
                        record_child_generation(req_id, child_results)
                    else:
                        record_child_generation(req_id, child_results)
                    results.finished_recving.add(req_id)
            # Aggregate finished sending request ids - only include
            # once we've drained the "extra" count (for cases where
            # more than one connector is async-saving the same request).
            for req_id in child_results.finished_sending:
                extra_pending = self._extra_async_saves.get(req_id)
                if extra_pending is None:
                    results.finished_sending.add(req_id)
                else:
                    assert extra_pending > 0
                    if extra_pending == 1:
                        del self._extra_async_saves[req_id]
                    else:
                        self._extra_async_saves[req_id] = extra_pending - 1
        for req_id, votes in child_generation_votes.items():
            if req_id not in results.finished_recving:
                continue
            generation = self._terminal_generation_from_votes(req_id, votes)
            if generation is not None:
                results.finished_recving_generations[req_id] = generation
        # Keep completed entries through this poll to suppress duplicate notices.
        for req_id in completed_loads:
            del self._async_load_progress[req_id]
        return results

    @staticmethod
    def _terminal_generation_from_votes(
        req_id: str, votes: list[int | None]
    ) -> int | None:
        """The attempt generation all contributing children agree on.

        All-legacy votes (every child reported no identity) return None
        without an error, preserving legacy behavior. A mix of identity-less
        and identified children, or two different identities, is ambiguous:
        log it and return None so the scheduler fails closed.
        """
        values = set(votes)
        if len(values) == 1:
            only = next(iter(values))
            if isinstance(only, int) and not isinstance(only, bool):
                return only
            if only is None:
                return None
        if votes:
            logger.error(
                "MultiConnector terminal receive for request %s has no "
                "unambiguous transfer-attempt identity across children "
                "(votes=%r); omitting the generation so the scheduler fails closed",
                req_id,
                votes,
            )
        return None

    def get_block_ids_with_load_errors(self) -> set[int]:
        agg_block_ids: set[int] = set()
        for c in self._connectors:
            agg_block_ids |= c.get_block_ids_with_load_errors()
        return agg_block_ids

    def note_transfer_attempt(
        self, request: "Request", transfer_generation: int
    ) -> None:
        """Forward the transfer identity to the child connector CHOSEN for
        this request's load.

        Selection happens in get_num_new_matched_tokens() (the first child
        advertising tokens records itself in _requests_to_connector);
        the scheduler calls this at admission, after selection and before
        update_state_after_alloc(). Only the chosen child is performing
        the external load, so only it may carry the attempt's identity:
        notifying the other children as though they were loading too
        would let them emit evidence for an attempt they never executed.

        A child that ignores the notification (the base no-op) produces
        identity-less evidence, which the scheduler's gates loudly reject
        under the repair policy -- fail-closed, never silent.
        """
        req_id = request.request_id
        if getattr(self, "_range_load", False):
            if req_id in self._load_plans:
                # The final prefix plan is resolved in update_state_after_alloc
                # (which may drop connectors); hold the identity until then.
                self._pending_attempt_generations[req_id] = transfer_generation
            return
        chosen = self._requests_to_connector.get(req_id)
        if chosen is None:
            # No child was selected for this request: no load attempt
            # exists to notify anyone about (the scheduler only calls this
            # for requests with external computed tokens, which imply a
            # selection; defensive no-op otherwise).
            return
        self._connectors[chosen].note_transfer_attempt(request, transfer_generation)

    def get_load_failure_reports(self) -> list[KVLoadFailureReport]:
        """Aggregate the children's structured load-failure reports.

        Only the chosen child reports for a request it is actually
        loading, but an unselected or misbehaving child's report is
        preserved rather than filtered here: attribution and identity
        are the scheduler's judgment, not the wrapper's. A child whose
        getter raises propagates: an exception here means the child's
        failure state is unknown, and reporting a partial or empty
        list would read as healthy evidence the scheduler cannot
        distinguish from "no failures".
        """
        evidence: list[KVLoadFailureReport] = []
        for c in self._connectors:
            evidence.extend(c.get_load_failure_reports())
        return evidence

    def get_load_attestations(self) -> list[KVLoadAttestation]:
        """Aggregate the children's positive per-rank attestations.

        Each TP rank's worker-side MultiConnector instance attests only
        for the children that actually loaded on that rank; concatenation
        preserves every statement (and every generation) unchanged, and
        the TP output aggregator stamps the authoritative source_rank.
        A child whose getter raises propagates: an exception here means
        its positive statement cannot be trusted as complete, and a
        partial list would look like complete evidence.
        """
        evidence: list[KVLoadAttestation] = []
        for c in self._connectors:
            evidence.extend(c.get_load_attestations())
        return evidence

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp):
        """Set xPU-specific copy ops for all sub-connectors."""
        for c in self._connectors:
            c.set_host_xfer_buffer_ops(copy_operation)

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata):
        """Handle preempted requests for all sub-connectors."""
        assert isinstance(kv_connector_metadata, MultiKVConnectorMetadata)
        for c, cm in zip(self._connectors, kv_connector_metadata.metadata):
            c.handle_preemptions(cm)

    def get_finished_count(self) -> int | None:
        child_counts = [
            connector.get_finished_count() for connector in self._connectors
        ]
        if any(count is None for count in child_counts):
            return None
        counts = {count for count in child_counts if count is not None}
        if len(counts) > 1:
            raise ValueError(
                "MultiConnector children returned incompatible finished counts: "
                f"{sorted(counts)}"
            )
        return next(iter(counts), None)

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        metadata_list: list[KVConnectorWorkerMetadata | None] | None = None
        for i, c in enumerate(self._connectors):
            kv_connector_worker_meta = c.build_connector_worker_meta()
            if metadata_list is None and kv_connector_worker_meta is not None:
                metadata_list = [None] * i
            if metadata_list is not None:
                metadata_list.append(kv_connector_worker_meta)
        if metadata_list is None:
            return None
        return MultiKVConnectorWorkerMetadata(metadata=tuple(metadata_list))

    # TODO: Add a generic implementation of 'get_kv_connector_kv_cache_events'
    # method for the MultiConnector. It should be able to get events from
    # multiple connectors, handling the case where only a subset of the
    # requested connectors implements the 'get_kv_connector_kv_cache_events'
    # WIP: https://github.com/vllm-project/vllm/pull/31811

    # ==============================
    # Scheduler-side methods
    # ==============================
    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        if self._range_load:
            return self._load_plans[request.request_id].loaded_group_ids
        else:
            connector_index = self._requests_to_connector[request.request_id]
        connector = self._connectors[connector_index]
        return connector.get_loaded_kv_cache_group_ids(request)

    def get_loaded_kv_cache_group_ids_for_prefix(
        self, request: "Request", end_token: int
    ) -> tuple[int, ...]:
        if not self._range_load:
            child = self._connectors[self._requests_to_connector[request.request_id]]
            return child.get_loaded_kv_cache_group_ids_for_prefix(request, end_token)
        return self._resolve_plan_for_prefix(request, end_token).loaded_group_ids

    def _resolve_plan_for_prefix(
        self, request: "Request", end_token: int
    ) -> RequestLoadPlan:
        plan = self._load_plans[request.request_id]
        start = plan.assignments[0].load_range.start_token
        if end_token != start + plan.num_tokens:
            assignments = tuple(
                replace(
                    a,
                    load_range=KVLoadRange(
                        a.load_range.start_token,
                        min(a.load_range.end_token, end_token),
                    ),
                )
                for a in plan.assignments
                if a.load_range.num_tokens and a.load_range.start_token < end_token
            )
            plan = replace(plan, assignments=assignments)
            plan = self._assign_windows(request, plan) or self._single_load_plan(
                request,
                plan.fallback_index,
                start,
                end_token,
                plan.load_modes,
                validate_windows=True,
            )
        return plan

    def _assign_windows(
        self, request: "Request", plan: RequestLoadPlan
    ) -> RequestLoadPlan | None:
        groups = self._kv_cache_config.kv_cache_groups
        full = {
            i
            for i, g in enumerate(groups)
            if issubclass(g.manager_cls, FullAttentionManager)
        }
        windows = set(range(len(groups))) - full
        # Like a window, a Mamba state or a ring buffer is restored whole at the
        # end of the prefix, so it needs a full-attention range to end.
        states = {
            i
            for i in windows
            if issubclass(groups[i].manager_cls, (MambaManager, CircularBufferManager))
        }
        if (states and not full) or any(
            not issubclass(groups[i].manager_cls, SlidingWindowManager)
            for i in windows - states
        ):
            return None
        if any(
            not full.issubset(
                self._connectors[a.connector_index].get_loaded_kv_cache_group_ids(
                    request
                )
            )
            or (windows and not a.use_range_api)
            for a in plan.assignments
        ):
            return None
        if not windows:
            return replace(plan, loaded_group_ids=tuple(sorted(full)))

        end = plan.assignments[0].load_range.start_token + plan.num_tokens
        assignments = {a.connector_index: a for a in plan.assignments}
        for i, child in enumerate(self._connectors):
            if not child.supports_load_range or plan.load_modes[i] != plan.is_async:
                continue
            owned = windows.intersection(
                child.get_loadable_window_group_ids(request, end)
            )
            if not owned:
                continue
            assignment = assignments.get(
                i, ConnectorLoad(i, KVLoadRange(end, end), True)
            )
            assignments[i] = replace(
                assignment,
                load_range=replace(
                    assignment.load_range,
                    window_group_ids=tuple(sorted(owned)),
                    window_end_token=end,
                ),
            )
            windows -= owned
            if not windows:
                return replace(
                    plan,
                    assignments=tuple(assignments.values()),
                    loaded_group_ids=tuple(range(len(groups))),
                )
        return None

    def _single_load_plan(
        self,
        request: "Request",
        index: int,
        start: int,
        end: int,
        load_modes: tuple[bool, ...],
        *,
        validate_windows: bool = False,
    ) -> RequestLoadPlan:
        child = self._connectors[index]
        loaded_groups = child.get_loaded_kv_cache_group_ids_for_prefix(request, end)
        if validate_windows:
            windows = child.get_loadable_window_group_ids(request, end)
            loaded_groups = tuple(
                group_id
                for group_id in loaded_groups
                if group_id in windows
                or not issubclass(
                    self._kv_cache_config.kv_cache_groups[group_id].manager_cls,
                    (SlidingWindowManager, MambaManager, CircularBufferManager),
                )
            )
        return RequestLoadPlan(
            assignments=(ConnectorLoad(index, KVLoadRange(start, end), False),),
            is_async=load_modes[index],
            fallback_index=index,
            load_modes=load_modes,
            loaded_group_ids=loaded_groups,
        )

    def _effective_load_range_alignment(self, connector: KVConnectorBase_V1) -> int:
        assert self._scheduler_block_size is not None
        connector_alignment = connector.load_range_alignment
        if connector_alignment is None:
            return self._scheduler_block_size
        if connector_alignment <= 0:
            raise ValueError(
                "Connector load_range_alignment must be positive, got "
                f"{connector_alignment} for {connector.__class__.__name__}"
            )
        return lcm(self._scheduler_block_size, connector_alignment)

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if not self._range_load:
            to_return = (0, False)
            for i, c in enumerate(self._connectors):
                toks, load_async = c.get_num_new_matched_tokens(
                    request, num_computed_tokens
                )
                if toks is None:
                    return (None, False)
                if to_return[0] == 0 and toks > 0:
                    self._requests_to_connector[request.request_id] = i
                    to_return = (toks, load_async)
            return to_return

        req_id = request.request_id
        self._load_plans.pop(req_id, None)
        raw_matches = [
            c.get_num_new_matched_tokens(request, num_computed_tokens)
            for c in self._connectors
        ]
        if any(toks is None for toks, _ in raw_matches):
            return (None, False)
        matches = [
            (toks, load_async) for toks, load_async in raw_matches if toks is not None
        ]

        covered = num_computed_tokens
        ranges: dict[int, KVLoadRange] = {}
        for i, ((toks, _), connector) in enumerate(zip(matches, self._connectors)):
            endpoint = num_computed_tokens + toks
            if endpoint <= covered or not connector.supports_load_range:
                continue
            alignment = self._effective_load_range_alignment(connector)
            if ranges:
                previous_connector = next(reversed(ranges))
                alignment = lcm(
                    alignment,
                    self._effective_load_range_alignment(
                        self._connectors[previous_connector]
                    ),
                )
                if covered % alignment:
                    aligned_covered = covered // alignment * alignment
                    previous_range = ranges[previous_connector]
                    if aligned_covered <= previous_range.start_token:
                        continue
                    ranges[previous_connector] = KVLoadRange(
                        previous_range.start_token,
                        aligned_covered,
                    )
                    covered = aligned_covered
            elif covered % alignment:
                continue
            ranges[i] = KVLoadRange(covered, endpoint)
            covered = endpoint

        if not ranges:
            return self._select_single_load(request, matches, num_computed_tokens)

        terminal_connector = next(reversed(ranges))

        if len(ranges) == 1 and all(
            issubclass(g.manager_cls, FullAttentionManager)
            for g in self._kv_cache_config.kv_cache_groups
        ):
            return self._select_single_load(request, matches, num_computed_tokens)

        async_loads = tuple(i for i in ranges if matches[i][1])
        if async_loads and len(async_loads) != len(ranges):
            # A range request has one scheduler-level completion state. Mixing
            # sync and async children can acknowledge tokens that a sync child
            # has not loaded in the step where the request is parked.
            return self._select_single_load(request, matches, num_computed_tokens)

        longest_single = max(matches, key=lambda match: match[0])
        if longest_single[0] > covered - num_computed_tokens:
            return self._select_single_load(request, matches, num_computed_tokens)

        prefix_plan = RequestLoadPlan(
            assignments=tuple(
                ConnectorLoad(i, load_range, True) for i, load_range in ranges.items()
            ),
            is_async=bool(async_loads),
            fallback_index=terminal_connector,
            load_modes=tuple(is_async for _, is_async in matches),
        )
        plan = self._assign_windows(request, prefix_plan)
        if plan is None:
            return self._select_single_load(request, matches, num_computed_tokens)
        self._load_plans[req_id] = plan
        return plan.num_tokens, plan.is_async

    def _select_single_load(
        self,
        request: "Request",
        matches: list[tuple[int, bool]],
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        """Fall back to the connector with the longest complete prefix."""
        chosen = max(range(len(matches)), key=lambda i: matches[i][0])
        toks, load_async = matches[chosen]
        if toks > 0:
            self._load_plans[request.request_id] = self._single_load_plan(
                request,
                chosen,
                num_computed_tokens,
                num_computed_tokens + toks,
                tuple(is_async for _, is_async in matches),
            )
        return (toks, load_async) if toks > 0 else (0, False)

    def get_external_cache_hit_sources(
        self,
        request: "Request",
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        if self._range_load and num_external_tokens:
            sources: dict[CacheHitSource, int] = {}
            for assignment in self._load_plans[request.request_id].assignments:
                if not assignment.load_range.num_tokens:
                    continue
                child = self._connectors[assignment.connector_index]
                for source, count in child.get_external_cache_hit_sources(
                    request, assignment.load_range.num_tokens
                ).items():
                    sources[source] = sources.get(source, 0) + count
            return sources
        chosen_connector = self._requests_to_connector.get(request.request_id)
        if chosen_connector is None:
            return super().get_external_cache_hit_sources(request, num_external_tokens)
        return self._connectors[chosen_connector].get_external_cache_hit_sources(
            request, num_external_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        req_id = request.request_id
        if self._range_load:
            generation = self._pending_attempt_generations.pop(req_id, None)
            if num_external_tokens > 0:
                start = self._load_plans[req_id].assignments[0].load_range.start_token
                plan = self._resolve_plan_for_prefix(
                    request, start + num_external_tokens
                )
                self._load_plans[req_id] = plan
                if plan.is_async:
                    self._async_load_connectors_to_send[req_id] = plan.connector_indices
                if generation is not None:
                    # Every child that actually loads part of the resolved
                    # range receives the attempt identity captured at
                    # admission; the children that load nothing are not
                    # notified.
                    for assignment in plan.assignments:
                        self._connectors[
                            assignment.connector_index
                        ].note_transfer_attempt(request, generation)
                assignments = {a.connector_index: a for a in plan.assignments}
            else:
                assignments = {}
            for i, c in enumerate(self._connectors):
                assignment = assignments.get(i)
                if assignment is None:
                    c.update_state_after_alloc(request, blocks, 0)
                elif assignment.use_range_api:
                    c.update_state_after_alloc_for_range(
                        request, blocks, assignment.load_range
                    )
                else:
                    c.update_state_after_alloc(
                        request, blocks, assignment.load_range.num_tokens
                    )
            return

        chosen_connector = self._requests_to_connector.get(req_id, -1)
        for i, c in enumerate(self._connectors):
            if i == chosen_connector:
                # Forward call to the chosen connector (if any).
                c.update_state_after_alloc(request, blocks, num_external_tokens)
            else:
                # Other connectors still receive the request's real blocks
                c.update_state_after_alloc(request, blocks, 0)

    def on_new_request(self, request: "Request") -> None:
        for c in self._connectors:
            c.on_new_request(request)

    def may_load_async(self, request: "Request") -> bool:
        return any(c.may_load_async(request) for c in self._connectors)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> MultiKVConnectorMetadata:
        metadata = MultiKVConnectorMetadata(
            metadata=tuple(
                c.build_connector_meta(scheduler_output) for c in self._connectors
            )
        )
        if self._extra_async_saves:
            metadata.extra_async_saves = self._extra_async_saves
            self._extra_async_saves = {}
        if self._range_load and self._async_load_connectors_to_send:
            metadata.pending_async_loads = self._async_load_connectors_to_send
            self._async_load_connectors_to_send = {}
        return metadata

    def update_connector_output(self, connector_output: KVConnectorOutput):
        multi_connector_worker_meta: MultiKVConnectorWorkerMetadata | None = None
        if connector_output.kv_connector_worker_meta is not None:
            assert isinstance(
                connector_output.kv_connector_worker_meta,
                MultiKVConnectorWorkerMetadata,
            )
            multi_connector_worker_meta = connector_output.kv_connector_worker_meta

        try:
            for i, c in enumerate(self._connectors):
                if multi_connector_worker_meta is not None:
                    # set the connector-specific worker metadata
                    connector_output.kv_connector_worker_meta = (
                        multi_connector_worker_meta.metadata[i]
                    )
                c.update_connector_output(connector_output)
        finally:
            # restore kv_connector_worker_meta
            connector_output.kv_connector_worker_meta = multi_connector_worker_meta

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        """Collect every sub-connector's handshake metadata, so that the
        scheduler side can give each one only its own."""
        metadata = tuple(c.get_handshake_metadata() for c in self._connectors)
        if all(m is None for m in metadata):
            return None
        return MultiKVConnectorHandshakeMetadata(metadata=metadata)

    def _sub_connector_handshake_metadata(
        self, metadata: dict[_K, KVConnectorHandshakeMetadata], index: int
    ) -> dict[_K, KVConnectorHandshakeMetadata]:
        """Return the entries of `metadata` that sub-connector `index` reported.

        If a subclass overrides `get_handshake_metadata` to report a single
        sub-connector's metadata (e.g. Dynamo's `PdConnector`), every
        sub-connector receives `metadata` unchanged.
        """
        selected: dict[_K, KVConnectorHandshakeMetadata] = {}
        for key, multi_metadata in metadata.items():
            if not isinstance(multi_metadata, MultiKVConnectorHandshakeMetadata):
                return metadata
            if (sub_metadata := multi_metadata.metadata[index]) is not None:
                selected[key] = sub_metadata
        return selected

    def set_xfer_handshake_metadata(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        for i, c in enumerate(self._connectors):
            c.set_xfer_handshake_metadata(
                self._sub_connector_handshake_metadata(metadata, i)
            )

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        for i, c in enumerate(self._connectors):
            c.set_xfer_handshake_metadata_pp_aware(
                self._sub_connector_handshake_metadata(metadata, i)
            )

    def _aggregate_request_finished(
        self,
        request: "Request",
        per_connector_fn: Callable[
            [KVConnectorBase_V1], tuple[bool, dict[str, Any] | None]
        ],
    ) -> tuple[bool, dict[str, Any] | None]:
        async_saves = 0
        kv_txfer_params = None
        for c in self._connectors:
            async_save, txfer_params = per_connector_fn(c)
            if async_save:
                async_saves += 1
            if txfer_params is not None:
                if kv_txfer_params is not None:
                    clashes = set(kv_txfer_params) & set(txfer_params)
                    if clashes:
                        raise RuntimeError(
                            "Key clash in kv_transfer_params from multiple "
                            f"connectors: {clashes}"
                        )
                    kv_txfer_params.update(txfer_params)
                else:
                    kv_txfer_params = txfer_params
        if async_saves > 1:
            self._extra_async_saves[request.request_id] = async_saves - 1

        self._requests_to_connector.pop(request.request_id, None)
        self._load_plans.pop(request.request_id, None)
        self._async_load_connectors_to_send.pop(request.request_id, None)
        self._pending_attempt_generations.pop(request.request_id, None)

        return async_saves > 0, kv_txfer_params

    def request_finished(
        self,
        request: "Request",
        blocks: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        return self._aggregate_request_finished(
            request,
            lambda c: c.request_finished(request, blocks),
        )

    def register_finished_partial_tail(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        accepted = [
            c.register_finished_partial_tail(request, block_ids, partial_tail_offloads)
            for c in self._connectors
        ]
        return any(accepted)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        if not self._all_support_hma:
            assert len(block_ids) == 1, (
                "HMA with multiple kv_cache_groups requires all "
                "sub-connectors to support HMA"
            )
            return self.request_finished(request, block_ids[0])

        return self._aggregate_request_finished(
            request,
            lambda c: cast(SupportsHMA, c).request_finished_all_groups(
                request, block_ids
            ),
        )

    def take_events(self) -> Iterable["KVCacheEvent"]:
        for c in self._connectors:
            yield from c.take_events()

    def has_pending_block_frees(self) -> bool:
        return any(c.has_pending_block_frees() for c in self._connectors)

    def can_preempt(self, request_id: str) -> bool:
        return all(c.can_preempt(request_id) for c in self._connectors)

    def has_pending_push_work(self) -> bool:
        return any(c.has_pending_push_work() for c in self._connectors)

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: "VllmConfig") -> str | None:
        """Get the required KV cache layout for this connector.

        Args:
            vllm_config (VllmConfig): the vllm config.

        Returns:
            str: the required KV cache layout. e.g. HND, or NHD.
            None if the connector does not require a specific layout.

        """
        assert vllm_config.kv_transfer_config is not None
        layouts: set[str] = set()
        for connector_cls, temp_config in cls._get_connector_classes_and_configs(
            vllm_config
        ):
            required_kvcache_layout = connector_cls.get_required_kvcache_layout(
                temp_config
            )
            if required_kvcache_layout is not None:
                layouts.add(required_kvcache_layout)

        if len(layouts) > 1:
            raise ValueError(
                f"KV cache layout mismatch: "
                f"found {len(layouts)} different layouts "
                f"({', '.join(layouts)})."
                f"All connectors must use the same layout."
            )
        return next(iter(layouts), None)

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        if data is None:
            return MultiKVConnectorStats()

        # data is a dict mapping connector name to their stats data.
        # The stats data can be either:
        # 1. Already-instantiated KVConnectorStats objects (same process)
        # 2. Serialized dicts (cross-process after serialization)
        # We need to reconstruct proper KVConnectorStats objects from dicts
        reconstructed_data = {}
        for connector_name, stats_value in data.items():
            # If already a KVConnectorStats object, use it directly
            if isinstance(stats_value, KVConnectorStats):
                reconstructed_data[connector_name] = stats_value
                continue

            # Otherwise, reconstruct from serialized dict
            # Get the connector class to reconstruct its stats
            connector_cls = KVConnectorFactory.get_connector_class_by_name(
                connector_name
            )

            # Use the connector's build_kv_connector_stats to reconstruct
            if reconstructed_stats := connector_cls.build_kv_connector_stats(
                data=stats_value
            ):
                reconstructed_data[connector_name] = reconstructed_stats

        return MultiKVConnectorStats(data=reconstructed_data)

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        # Group connector stats by connector type.
        stats_by_connector: MultiKVConnectorStats | None = None
        for c in self._connectors:
            stats = c.get_kv_connector_stats()
            if stats is None:
                continue
            if stats_by_connector is None:
                # Lazy init to allow optional return value.
                stats_by_connector = MultiKVConnectorStats()
            connector_id = c.__class__.__name__
            if connector_id in stats_by_connector.data:
                stats_by_connector[connector_id] = stats_by_connector[
                    connector_id
                ].aggregate(stats)
            else:
                stats_by_connector[connector_id] = stats
        return stats_by_connector

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: "VllmConfig",
        metric_types: dict[type["PromMetric"], type["PromMetricT"]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        prom_metrics: dict[str, KVConnectorPromMetrics] = {}
        seen_classes: set[type] = set()
        for connector_cls, temp_config in cls._get_connector_classes_and_configs(
            vllm_config
        ):
            if connector_cls in seen_classes:
                continue
            seen_classes.add(connector_cls)
            connector_prom = connector_cls.build_prom_metrics(
                temp_config, metric_types, labelnames, per_engine_labelvalues
            )
            if connector_prom is not None:
                prom_metrics[connector_cls.__name__] = connector_prom
        return MultiKVConnectorPromMetrics(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
            prom_metrics,
        )

    def reset_cache(self) -> bool:
        results = [c.reset_cache() is not False for c in self._connectors]
        return all(results)
