# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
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
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput

if TYPE_CHECKING:
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

_K = TypeVar("_K")


@dataclass
class MultiKVConnectorMetadata(KVConnectorMetadata):
    metadata: tuple[KVConnectorMetadata, ...]
    extra_async_saves: dict[str, int] | None = None
    # Stacked loads admitted this step: request id -> indices of the
    # connectors that each load a part of it (see ``stack_prefix_connector``).
    stacked_loads: dict[str, tuple[int, ...]] | None = None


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

    The current logic is:
    - Load KV from the first connector that advertises available tokens from
      get_num_new_matched_tokens(), based on the order in the config.
    - Save to all connectors.

    With `stack_prefix_connector` set to a connector index in
    `kv_connector_extra_config`, one request can load from two connectors:
    that connector loads the leading blocks it holds, and the first other
    connector with a match loads the rest of the prompt. On a P/D decode
    instance this lets a local store supply a prefix the instance saved
    earlier while the P/D connector transfers only the tail. Both loads run
    asynchronously; the request is ready when both have finished, and fails if
    either fails. The other connectors must support it
    (`supports_stacked_tail`), and the model must have one KV cache group.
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

        self._connectors: list[KVConnectorBase_V1] = []
        self._ktc_kv_transfer_config = []
        for connector_cls, temp_config in self._get_connector_classes_and_configs(
            vllm_config
        ):
            self._connectors.append(connector_cls(temp_config, role, kv_cache_config))
            self._ktc_kv_transfer_config.append(temp_config.kv_transfer_config)

        assert vllm_config.kv_transfer_config is not None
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

        # Keeps track of *additional* remaining async saves (beyond 1) to be
        # finished per request. Async loads come from a single connector, or
        # from two joined in `_join_stacked_loads`.
        # Propagated from scheduler to worker side via the connector metadata.
        self._extra_async_saves: dict[str, int] = {}

        self._stack_prefix = self._get_stack_prefix_connector(
            vllm_config, kv_cache_config
        )
        self._block_size = vllm_config.cache_config.block_size
        # Scheduler side: prefix tokens of a stacked match, until allocation.
        self._stack_match: dict[str, int] = {}
        # Scheduler side: (prefix connector, tail connector, prefix tokens) of
        # an allocated stacked load, until the request finishes.
        self._stack_admitted: dict[str, tuple[int, int, int]] = {}
        # Scheduler side: stacked loads allocated since the last metadata.
        self._stack_new: dict[str, tuple[int, ...]] = {}
        # Worker side: connectors whose part of a stacked load has not landed,
        # and requests with a failed part.
        self._stack_pending: dict[str, set[int]] = {}
        self._stack_failed: set[str] = set()

    def _get_stack_prefix_connector(
        self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
    ) -> int | None:
        assert vllm_config.kv_transfer_config is not None
        idx = vllm_config.kv_transfer_config.get_from_extra_config(
            "stack_prefix_connector", None
        )
        if idx is None:
            return None
        idx = int(idx)
        if len(self._connectors) < 2:
            raise ValueError("stack_prefix_connector needs at least two connectors")
        if not 0 <= idx < len(self._connectors):
            raise ValueError(f"stack_prefix_connector={idx} is not a connector index")
        # The split is counted in blocks of one size, and the tail connector
        # skips blocks of one group.
        groups = getattr(kv_cache_config, "kv_cache_groups", None) or ()
        if len(groups) > 1:
            raise ValueError(
                "stack_prefix_connector needs a model with one KV cache group, "
                f"got {len(groups)}"
            )
        for i, c in enumerate(self._connectors):
            if i != idx and not c.supports_stacked_tail:
                raise ValueError(
                    f"stack_prefix_connector: connector {i} "
                    f"({type(c).__name__}) cannot load only the tail after a "
                    "stacked prefix"
                )
        return idx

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
    def supports_stacked_tail(self) -> bool:
        # A nested MultiConnector would not pass the skip to its children.
        return False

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

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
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
        # Before the children see their metadata: a child reports a load
        # finished only for requests it has had metadata for.
        for req_id, parts in (connector_metadata.stacked_loads or {}).items():
            self._stack_pending[req_id] = set(parts)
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
        for idx, connector in enumerate(self._connectors):
            child_results = connector.get_transfer_results(finished_req_ids)
            if self._stack_pending:
                self._join_stacked_loads(idx, child_results, results)
            else:
                results.finished_recving.update(child_results.finished_recving)
                results.failed_recving.update(child_results.failed_recving)
            results.kv_checksums.update(child_results.kv_checksums)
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
        return results

    def _join_stacked_loads(
        self,
        idx: int,
        child_results: KVConnectorTransferResults,
        results: KVConnectorTransferResults,
    ) -> None:
        """Report a stacked load once its last part has landed, as failed if
        any part failed. Other loads pass through."""
        for req_id in child_results.finished_recving | child_results.failed_recving:
            failed = req_id in child_results.failed_recving
            pending = self._stack_pending.get(req_id)
            if pending is None:
                if req_id in child_results.finished_recving:
                    results.finished_recving.add(req_id)
                if failed:
                    results.failed_recving.add(req_id)
                continue
            pending.discard(idx)
            if failed:
                self._stack_failed.add(req_id)
            if pending:
                continue
            del self._stack_pending[req_id]
            results.finished_recving.add(req_id)
            if req_id in self._stack_failed:
                self._stack_failed.discard(req_id)
                results.failed_recving.add(req_id)

    def get_block_ids_with_load_errors(self) -> set[int]:
        agg_block_ids: set[int] = set()
        for c in self._connectors:
            agg_block_ids |= c.get_block_ids_with_load_errors()
        return agg_block_ids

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
        req_id = request.request_id
        connector = self._connectors[self._requests_to_connector[req_id]]
        groups = connector.get_loaded_kv_cache_group_ids(request)
        # Called both before and after allocation of a stacked load.
        if req_id in self._stack_match or req_id in self._stack_admitted:
            assert self._stack_prefix is not None
            prefix = self._connectors[self._stack_prefix]
            groups = tuple(
                sorted(set(groups).union(prefix.get_loaded_kv_cache_group_ids(request)))
            )
        return groups

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if self._stack_prefix is not None:
            return self._get_num_new_matched_tokens_stacked(
                request, num_computed_tokens
            )
        to_return = (0, False)
        for i, c in enumerate(self._connectors):
            toks, load_async = c.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
            # If there is a connector still looking up the matches,
            # we return None to indicate that we are not done yet.
            if toks is None:
                return (None, False)
            # The first connector that has new matched tokens will be assigned
            # to this request.
            if to_return[0] == 0 and toks > 0:
                self._requests_to_connector[request.request_id] = i
                to_return = (toks, load_async)
        return to_return

    def _first_match(
        self, request: "Request", num_computed_tokens: int, skip: int
    ) -> tuple[int | None, int | None, bool]:
        """The first connector other than `skip` with a match, as in the
        unstacked lookup: (index, tokens, load_async). Tokens is None while a
        connector is still looking up."""
        chosen, toks_out, async_out = None, 0, False
        for i, c in enumerate(self._connectors):
            if i == skip:
                continue
            toks, load_async = c.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
            if toks is None:
                return None, None, False
            if chosen is None and toks > 0:
                chosen, toks_out, async_out = i, toks, load_async
        return chosen, toks_out, async_out

    def _get_num_new_matched_tokens_stacked(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        req_id = request.request_id
        p = self._stack_prefix
        assert p is not None
        self._stack_match.pop(req_id, None)
        # Asked once per lookup: asking again could restart an asynchronous
        # lookup that then never settles.
        p_toks, p_async = self._connectors[p].get_num_new_matched_tokens(
            request, num_computed_tokens
        )
        if p_toks is None:
            return None, False
        # Stack only an asynchronous prefix load that ends on a block boundary,
        # where the tail connector can start. The request's kv_transfer_params
        # carry the prefix length to the tail connector.
        if (
            p_toks
            and p_async
            and (num_computed_tokens + p_toks) % self._block_size == 0
            and request.kv_transfer_params is not None
        ):
            tail, t_toks, t_async = self._first_match(
                request, num_computed_tokens + p_toks, skip=p
            )
            if t_toks is None:
                return None, False
            if tail is None:
                # Nothing after the prefix: the prefix connector loads alone.
                self._requests_to_connector[req_id] = p
                return p_toks, p_async
            if t_async:
                self._requests_to_connector[req_id] = tail
                self._stack_match[req_id] = p_toks
                return p_toks + t_toks, True
        # Not stacked: another connector's match first, else the prefix
        # connector's own, as without stacking.
        tail, t_toks, t_async = self._first_match(request, num_computed_tokens, skip=p)
        if t_toks is None:
            return None, False
        if tail is not None:
            self._requests_to_connector[req_id] = tail
            return t_toks, t_async
        if p_toks:
            self._requests_to_connector[req_id] = p
            return p_toks, p_async
        self._requests_to_connector.pop(req_id, None)
        return 0, False

    def get_external_cache_hit_sources(
        self,
        request: "Request",
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        stacked = self._stack_admitted.get(request.request_id)
        if stacked is not None:
            p, tail, p_toks = stacked
            sources: dict[CacheHitSource, int] = {}
            for idx, toks in ((p, p_toks), (tail, num_external_tokens - p_toks)):
                part = self._connectors[idx].get_external_cache_hit_sources(
                    request, toks
                )
                for source, count in part.items():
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
        chosen_connector = self._requests_to_connector.get(request.request_id, -1)
        p_toks = self._stack_match.pop(request.request_id, 0)
        if p_toks and 0 < num_external_tokens <= p_toks:
            # The scheduler cut the hit back into the prefix: the prefix
            # connector loads it alone.
            chosen_connector = self._stack_prefix
            assert chosen_connector is not None
            self._requests_to_connector[request.request_id] = chosen_connector
        elif p_toks and num_external_tokens > 0:
            p = self._stack_prefix
            assert p is not None
            self._stack_admitted[request.request_id] = (p, chosen_connector, p_toks)
            self._stack_new[request.request_id] = (p, chosen_connector)
            # Read by the tail connector: it must not load these blocks too.
            assert request.kv_transfer_params is not None
            request.kv_transfer_params["stack_prefix_blocks"] = (
                p_toks // self._block_size
            )
            for i, c in enumerate(self._connectors):
                if i == p:
                    c.update_state_after_alloc(request, blocks, p_toks)
                elif i == chosen_connector:
                    c.update_state_after_alloc(
                        request, blocks, num_external_tokens - p_toks
                    )
                else:
                    c.update_state_after_alloc(request, blocks, 0)
            return
        self._stack_admitted.pop(request.request_id, None)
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
        if self._stack_new:
            metadata.stacked_loads = self._stack_new
            self._stack_new = {}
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
        self._stack_match.pop(request.request_id, None)
        self._stack_admitted.pop(request.request_id, None)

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
