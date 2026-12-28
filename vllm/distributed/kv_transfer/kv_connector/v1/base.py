# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KVConnectorBase_V1 Class for Distributed KV Cache & Hidden State
communication in vLLM v1

The class provides the following primitives:
    Scheduler-side: runs in the scheduler, binds metadata, which
    is used by the worker-side to load/save KV cache.
        get_num_new_matched_tokens() - get number of new tokens
            that exist in the remote KV cache. Might be called multiple
            times for a given request and should be side-effect free.
        update_state_after_alloc() - update KVConnector state after
            temporary buffer alloc by the CacheManager.
        update_connector_output() - update KVConnector state after
            output is received from worker-side connectors.
        request_finished() - called once when a request is finished,
            with the computed kv cache blocks for the request.
            Returns whether KV cache should be freed now or if the
            connector now assumes responsibility for freeing the
            the blocks asynchronously. Also optionally returns KV
            transfer params.
        take_events() - returns new KV events that were collected
            by the connector since the last call.

    Worker-side: runs in each worker, loads/saves KV cache to/from
    the Connector based on the metadata.
        handle_preemptions() - called for handling preempted requests
            or request evicted blocks before they are overwritten

        start_load_kv() - starts loading all KVs (maybe async)
        wait_for_layer_load() - blocks until layer i load is done

        save_kv_layer() - starts saving KV for layer i (maybe async)
        wait_for_save() - submits saves and performs required synchronization

        get_transfer_results() - returns async send/receive completions and
            receive failures in one snapshot.
        build_connector_worker_meta() - builds metadata to be sent
            back to the scheduler-side connector
"""

import enum
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import torch

from vllm.config.kv_transfer import KVCacheAccess, KVLoadFailurePolicy
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_events import KVCacheEvent, KVConnectorKVEvents
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
        KVConnectorPromMetrics,
        KVConnectorStats,
        PromMetric,
        PromMetricT,
    )
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews
    from vllm.v1.request import Request

# s_tensor_list, d_tensor_list, s_indices, d_indices, direction
CopyBlocksOp = Callable[
    [
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        list[int],
        list[int],
        Literal["h2d", "d2h"],
    ],
    None,
]


@dataclass(frozen=True, slots=True)
class KVDelivery:
    """Scheduler-local confirmation of a required producer handoff.

    Bind poll to this admission and publication version. It must not block:
    return None while pending, True once readable, or False on failure.
    The absolute time.monotonic() deadline also bounds missing receipts.
    """

    deadline: float
    poll: Callable[[], bool | None]

    def check(self) -> bool | None:
        if not math.isfinite(self.deadline) or time.monotonic() >= self.deadline:
            return False
        try:
            result = self.poll()
        except Exception:
            logger.exception("KV delivery confirmation failed")
            return False
        if result is None:
            return None
        return result is True and time.monotonic() < self.deadline


@dataclass(frozen=True)
class KVLoadRange:
    """Half-open absolute token range assigned to one connector.

    A boundary shared by two sources is aligned for both connectors and the
    scheduler's KV block layout. Only a terminal range may end in a partial
    scheduler block.
    """

    start_token: int
    end_token: int
    window_group_ids: tuple[int, ...] = ()
    window_end_token: int | None = None

    @property
    def num_tokens(self) -> int:
        return self.end_token - self.start_token


logger = init_logger(__name__)


@dataclass(slots=True)
class KVConnectorTransferResults:
    """Asynchronous transfer completions from one worker snapshot.

    Failed receives also appear in `finished_recving` so the scheduler can
    release the request from its transfer wait state.
    """

    finished_sending: set[str] = field(default_factory=set)
    finished_recving: set[str] = field(default_factory=set)
    failed_recving: set[str] = field(default_factory=set)
    kv_checksums: dict[str, bytes] = field(default_factory=dict)
    """Producer KV checksums of loads, reported once on receipt (before or
    with the load's `finished_recving`), by connectors that carry them in
    their own messages (see `SchedulerOutput.kv_checksums_to_send`)."""
    # Requests whose synchronous load (load_kv_async=False) failed: the
    # forward pass ran on incomplete KV. Report a request in the same step
    # that loaded it; any worker may report it. The scheduler evicts every
    # block the load wrote, in every KV cache group, and recomputes the
    # request from scratch, without loading it again, or fails it, per
    # kv_load_failure_policy.
    failed_sync_recving: set[str] = field(default_factory=set)


class SupportsHMA(ABC):
    """The class that indicates the corresponding connector supports hybrid memory
    allocator (HMA).
    This is required to use the connector together with hybrid memory allocator.
    """

    @abstractmethod
    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Called exactly once when a request has finished for all kv cache groups,
        before its blocks are freed for each group.

        NOTE(Kuntai): This function is only supported by connectors that support HMA.

        The connector may assumes responsibility for freeing the blocks
        asynchronously by returning True.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.

        """
        raise NotImplementedError


def supports_hma(connector: Any) -> bool:
    if isinstance(connector, type):
        return issubclass(connector, SupportsHMA)
    else:
        return isinstance(connector, SupportsHMA)


class KVConnectorRole(enum.Enum):
    # Connector running in the scheduler process
    SCHEDULER = 0

    # Connector running in the worker process
    WORKER = 1


class KVConnectorHandshakeMetadata(ABC):  # noqa: B024
    """Metadata used for out of band connector handshake between
    P/D workers. This needs to serializable.
    """

    pass


class KVConnectorMetadata(ABC):  # noqa: B024
    """Abstract Metadata used to communicate
    Scheduler KVConnector -> Worker KVConnector.
    """

    pass


class KVConnectorWorkerMetadata(ABC):
    """Abstract Metadata used to communicate back
    Worker KVConnector -> Scheduler KVConnector.

    Each worker can output its own metadata.
    For a single engine step, all metadata objects returned by workers
    will be aggregated using the `aggregate` method below, before
    being passed to the Scheduler KVConnector.
    """

    @abstractmethod
    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "KVConnectorWorkerMetadata":
        """Aggregate metadata with another `KVConnectorWorkerMetadata` object."""
        pass


class KVConnectorBase_V1(ABC):
    """Base class for KV connectors."""

    # Source label for this connector's external hits. Subclasses must set
    # HOST/DISK/P2P or override get_external_cache_hit_sources().
    _cache_hit_source = CacheHitSource.EXTERNAL_UNSPECIFIED

    @property
    def supports_transfer_polling(self) -> bool:
        """Whether the worker may call `get_transfer_results()` and
        `get_block_ids_with_load_errors()` between steps, as often as every
        fraction of a millisecond and with no finished request IDs, to report
        finished transfers sooner, followed by `build_connector_worker_meta()`
        when they find any. These calls are made on the thread that runs the
        model, on its stream. Defaults to False.
        """
        return False

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        """Whether external hits can complete divergent local hybrid hits.

        A capable connector restores lagging recurrent state when the local
        full-attention group reaches a deeper boundary. Defaults to False.
        """
        return False

    @property
    def supports_per_group_prefix_lookup(self) -> bool:
        """Whether this connector combines per-group local prefix hits with
        external KV coverage via `get_num_new_matched_tokens_per_group` and
        writes only each group's missing suffix `[local_g, target)`.

        Note: single-group layouts (or layouts without per-group prefix
        allocation) call `get_num_new_matched_tokens` directly instead, so
        connectors enabling this property must implement both methods.

        Defaults to False.
        """
        return False

    def uses_per_group_local_hits(self, request: "Request") -> bool:
        """Whether the selected external load for `request` respects per-group
        local prefix hits rather than overwriting all groups from the scalar
        reconciled boundary.

        Called after `get_num_new_matched_tokens_per_group` returns a positive
        match. Composite connectors (e.g., `MultiConnector`) override this to
        report whether the winning child supports per-group loads.
        """
        return self.supports_per_group_prefix_lookup

    @classmethod
    def supports_lookahead_block_hashes(
        cls, kv_transfer_config: "KVTransferConfig"
    ) -> bool:
        """Whether the connector supports hash lookahead. If False, EAGLE/MTP
        acceptance may drop."""
        return True

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: "KVTransferConfig") -> KVCacheAccess:
        """How the connector's workers reach the device KV cache, as
        `KVCacheAccess` flags, which decide how the extensible KV cache
        allocates it, or whether it can be used: e.g. `REGISTERS` if they
        register it with a UCX or RDMA engine, which requires each segment to
        be backed by a single physical allocation. Defaults to `IN_PROCESS`.
        """
        return KVCacheAccess.IN_PROCESS

    @property
    def requires_kv_delivery(self) -> bool:
        """Whether this connector hands off KV that must be reliably delivered.

        If True, a request preempted while its hand-off is still pending is
        recomputed rather than allowed to finish and hand off blocks that the
        preemption already freed. Defaults to the producer role, since only a
        producer hands KV off when a request completes. Best-effort caches
        return False, as a dropped save is just a future cache miss.
        """
        return self._kv_transfer_config.is_kv_producer

    def get_kv_delivery(self, request: "Request") -> KVDelivery | None:
        """Optionally hold a successful terminal output before request_finished.

        Called once for reliable producers. The scheduler keeps the blocks and
        polls after update_connector_output, including on empty steps. On abort
        or failure request_finished must cancel outstanding work and may still
        delay block release. Never wait for a consumer that needs this response.
        """
        return None

    @property
    def requires_deferred_block_free(self) -> bool:
        """Whether blocks must wait for step completion even with one batch."""
        return False

    @property
    def has_unordered_loads(self) -> bool:
        """Whether this connector may load KV into blocks without ordering the
        writes after GPU work already enqueued on the compute stream.

        If True, blocks must not be reused until the steps that write them have
        completed, including the drafter. Defaults to the consumer role.
        """
        return self._kv_transfer_config.is_kv_consumer

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        """Whether the connector can follow the KV cache remap of sleep mode."""
        return True

    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        """Whether every KV block it loads is a whole block that vLLM's own
        cache writer produced for an identical KV cache layout.

        Attention backends may then keep fast paths that assume no foreign
        bytes (e.g. NaNs in unwritten slots) ever reach the KV cache.
        """
        return False

    @classmethod
    def requests_sliding_window_replay(
        cls, kv_transfer_config: "KVTransferConfig"
    ) -> bool:
        """Whether models that support SWA bounded replay should enable it.

        Such a model keeps its sliding-window state out of prefix caching and
        rebuilds it after a hit by recomputing the hit's last window, so the
        connector only needs to store the compressed, prefix-cacheable KV.
        """
        return False

    @classmethod
    def supports_checkpoint(cls, vllm_config: "VllmConfig") -> bool:
        """Whether a process checkpoint of the engine can be restored."""
        return False

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        logger.warning(
            "Initializing KVConnectorBase_V1. This API is experimental and "
            "subject to change in the future as we iterate the design."
        )
        self._connector_metadata: KVConnectorMetadata | None = None
        self._vllm_config = vllm_config
        if vllm_config.kv_transfer_config is not None:
            self._kv_transfer_config = vllm_config.kv_transfer_config
        else:
            raise ValueError("kv_transfer_config must be set for KVConnectorBase_V1")
        self._kv_cache_config = kv_cache_config
        self._kv_cache_manager: KVCacheManager | None = None
        self._role = role

    @property
    def role(self) -> KVConnectorRole:
        return self._role

    def checkpoint_prepare(self) -> None:
        """Release transports and peer state before a process checkpoint. The
        KV cache is already released."""
        return

    def checkpoint_restore(self) -> None:
        """Bring back what `checkpoint_prepare` released, under the new
        `kv_transfer_config.engine_id`."""
        return

    # ==============================
    # Worker-side methods
    # ==============================

    def get_mem_pool_context(self) -> AbstractContextManager | None:
        """Return a custom KV cache allocation context, if configured.

        Returning None uses the engine's default memory pool.
        """
        return None

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        """Set the connector metadata from the scheduler.

        This function should be called by the model runner every time
        before the model execution. The metadata will be used for runtime
        KV cache loading and saving.

        Args:
            connector_metadata (dict): the connector metadata.

        """
        self._connector_metadata = connector_metadata

    def clear_connector_metadata(self) -> None:
        """Clear the connector metadata.

        This function should be called by the model runner every time
        after the model execution.
        """
        self._connector_metadata = None

    def _get_connector_metadata(self) -> KVConnectorMetadata:
        """Get the connector metadata.

        This function should only be called inside the connector.

        Returns:
            ConnectorMetadata: the connector metadata.

        """
        # Should only be called while set to valid metadata.
        assert self._connector_metadata is not None
        return self._connector_metadata

    def has_connector_metadata(self) -> bool:
        """Check whether the connector metadata is currently set.

        Returns:
            bool: True if connector metadata exists, False otherwise.

        """
        return self._connector_metadata is not None

    def register_kv_caches(self, kv_caches: "KVCacheViews"):
        """Initialize with the KV caches. Useful for pre-registering the
        KV Caches in the KVConnector (e.g. for NIXL).

        Args:
            kv_caches: the per-layer cache views by layer name, with the
                memory they view (`memory`): what to register and where each
                layer's pages are in it.

        """
        return

    def on_kv_cache_ready(self) -> None:
        """Finish deferred registration after final KV sizing.

        Called on each worker before requests, after preceding device work.
        Normally follows warmup and capture. With VLLM_ELASTIC_EP_SCALE_UP_LAUNCH,
        it precedes deferred warmup/capture in warm_and_capture().
        Must return in bounded time: an unbounded wait blocks engine startup.
        No hook timeout or cancellation is provided. Exceptions fail startup;
        background tasks are not awaited. Not called on sleep/wake.
        """
        return

    def unregister_kv_caches(self) -> None:
        """Drop KV cache registrations before sleep. Transfers are already
        drained. Idempotent."""
        return

    def restore_kv_caches(self) -> None:
        """Redo `unregister_kv_caches` after wake-up. Idempotent."""
        return

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp):
        """Set the xPU-specific ops for copying KV between host and device.
        Needed when host buffer is used for kv transfer (e.g., in NixlConnector)
        """
        return

    # TODO(NickLucche): group model-runner lifecycle hooks in the interface.
    def finish_forward(self) -> None:
        """Notify the connector that the model no longer reads this step's KV."""
        return

    def reset_capture_state(self) -> None:
        """Reset worker state mutated while capturing CUDA graphs."""
        return

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata):
        """Handle preempted requests or evicted blocks BEFORE they are overwritten.

        The model runner calls this before updating request state, including
        steps with no scheduled tokens. Connectors with asynchronous saves must
        ensure their reads complete before page reuse.
        """
        return

    @abstractmethod
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        """Start loading the KV cache from the connector to vLLM's paged
        KV buffer. Loads required by the current forward start before it;
        independent asynchronous loads may start after it is submitted.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.

        """
        pass

    @abstractmethod
    def wait_for_layer_load(self, layer_name: str) -> None:
        """Block until the KV for a specific layer is loaded into vLLM's
        paged buffer. This is called from within attention layer to ensure
        async copying from start_load_kv is complete.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer

        """
        pass

    @abstractmethod
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        """Start saving a layer of KV cache from vLLM's paged buffer
        to the connector. This is called from within attention layer to
        enable async copying during execution.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.

        """
        pass

    @abstractmethod
    def wait_for_save(self):
        """Submit saves and perform required synchronization.

        Called once per step, including empty steps, after any target and draft
        forwards. Metadata remains bound during this call. Do nothing if there
        is no save work.

        Async saves must retain their source blocks until completion is reported
        to the scheduler. Otherwise, wait for saves to finish before returning.
        """
        pass

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Notifies worker-side connector ids of requests that have
        finished generating tokens on the worker.
        The scheduler process (via the Executors) will use this output
        to track which workers are done.

        Returns:
            ids of requests that have finished asynchronous transfer,
            tuple of (sending/saving ids, recving/loading ids). Report each
            completed send only once per worker. Normally these requests
            previously returned True from request_finished() and their ids were
            provided in this call or a prior one. A connector reporting sends
            earlier must defer their release in update_connector_output() until
            request_finished() and discard completions for requests whose blocks
            have already been freed.

        """
        return None, None

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        """Return completed sends, receives, and receive failures together."""
        finished_sending, finished_recving = self.get_finished(finished_req_ids)
        return KVConnectorTransferResults(
            finished_sending=set(finished_sending or ()),
            finished_recving=set(finished_recving or ()),
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Get the set of block IDs that failed to load.

        Returns:
            Set of block IDs that encountered load errors.
            Empty set if no load errors occurred.

        Notes:
            - Applies to both sync- and async-loading requests.
            - Async loading: failed blocks may be reported in any forward pass
              up to and including the pass where the request ID is returned by
              `get_transfer_results()`. Even if failures occur, the request
              must still be reported as finished receiving, and the failed
              block IDs must appear here no later than that same pass.
            - Sync loading: failed blocks should be reported in the forward
              pass in which they are detected.

        """
        return set()

    def shutdown(self):
        """Shutdown the connector. This is called when the worker process
        is shutting down to ensure that all the async operations are
        completed and the connector is cleaned up properly.
        """
        return None

    def get_kv_connector_stats(self) -> "KVConnectorStats | None":
        """Get the KV connector stats collected during the last interval."""
        return None

    def get_kv_connector_kv_cache_events(self) -> "KVConnectorKVEvents | None":
        """Get the KV connector kv cache events collected during the last interval.
        This function should be called by the model runner every time after the
        model execution and before cleanup.
        """
        return None

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        """Get the KVConnector handshake metadata for this connector.
        This metadata is used for out-of-band connector handshake
        between P/D workers.

        Returns:
            KVConnectorHandshakeMetadata: the handshake metadata.
            None if no handshake metadata is available.

        """
        return None

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        """Build the KVConnector worker metadata for this engine step.

        Returns:
            KVConnectorWorkerMetadata: the worker metadata.
            None if no worker metadata is available.

        """
        return None

    # ==============================
    # Scheduler-side methods
    # ==============================

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        """Bind the scheduler's cache manager after it has been constructed."""
        self._kv_cache_manager = kv_cache_manager
        self.bind_gpu_block_pool(kv_cache_manager.block_pool)

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        """Bind the GPU block pool to the connector for per-GPU block status tracking.
        For example, inc/dec ref counts, or iterate over the prefix cache blocks.

        Args:
            gpu_block_pool: the GPU block pool.

        """
        return

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        """KV cache groups restored by this connector's load for `request`.

        Called after `get_num_new_matched_tokens` returned a positive count.
        Defaults to the prefix-cacheable groups, all a hash-addressed store
        holds; a connector transferring the request's own blocks restores
        every transfer group.
        """
        return self._kv_cache_config.prefix_cacheable_group_ids

    def get_loaded_kv_cache_group_ids_for_prefix(
        self, request: "Request", end_token: int
    ) -> tuple[int, ...]:
        """Groups restored at the adopted endpoint, before block allocation."""
        return self.get_loaded_kv_cache_group_ids(request)

    def get_kv_load_failure_policy(
        self, request: "Request", end_token: int
    ) -> KVLoadFailurePolicy | None:
        """Override the failure policy for an admitted sync or async load.

        The scheduler queries before block allocation and
        `update_state_after_alloc`, and skips loads with zero external tokens.
        It may be called again if a step cannot allocate blocks.
        `MultiConnector` may short-circuit child queries. The policy covers all
        assigned groups, including any sliding windows. `end_token` is the
        highest exclusive token covered by this source, including any assigned
        sliding window endpoint.

        Return `"fail"` for a required handoff, `"recompute"` for a best-effort
        load, or `None` to inherit the instance policy. Do not consume load
        hints.
        """
        return None

    def get_max_recompute_tokens(self, request: "Request") -> int | None:
        """Maximum tokens the scheduler may compute locally for `request`, or
        `None` for no limit.

        Checked after external prefix lookup settles (not pending) and before
        block allocation, and again if a failed asynchronous KV load leaves a
        partial prefix. The scheduler compares `request.num_tokens -
        effective_computed_tokens` against this bound (accounting for local
        and external hits, any sliding-window replay rewind, and partial
        async-load failure truncation) and fails the request at admission when
        it is exceeded.

        Notes:
            Local and synchronous external hits always leave at least one token
            to compute for logits (and block alignment may leave a partial
            tail), while a full-prompt asynchronous P/D handoff has 0 tokens
            left to compute at admission (its single-token logit rewind runs
            after the transfer completes and does not re-trigger this check).
            Return `0` only for full-prompt async handoffs, `1` to allow
            last-token replay, or the tail size (e.g., `block_size`) when a
            partial tail block is recomputed locally. This hook may be called
            multiple times for a request (for example, on post-preemption
            re-entry or partial async load failure) and should be cheap and
            side-effect free.

        """
        return None

    def get_loadable_window_group_ids(
        self, request: "Request", end_token: int
    ) -> tuple[int, ...]:
        """Complete SWA windows, or Mamba / ring-buffer states, available at
        this endpoint for a range load.

        Resolve availability during prefix lookup, including window-only hits.
        Returning a group commits to restoring its whole window for the same
        request history, not just the overlap with the assigned prefix range.
        The default does not opt into independent window loading.
        """
        return ()

    @abstractmethod
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Get number of new tokens that can be loaded from the
        external KV cache beyond the num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            A tuple with the following elements:
                - An optional number of tokens that can be loaded from the
                  external KV cache beyond what is already computed.
                  If None, it means that the connector needs more time to
                  determine the number of matched tokens, and the scheduler
                  should query for this request again later.
                - `True` if external KV cache tokens will be loaded
                  asynchronously (between scheduler steps). Must be
                  'False' if the first element is 0.

        Notes:
            The connector should only consider the largest prefix of prompt-
            tokens for which KV cache is actually available at the time of the
            call. If the cache cannot be loaded for some tokens (e.g., due to
            connectivity issues or eviction), those tokens must not be taken
            into account.

        """
        pass

    def get_num_new_matched_tokens_per_group(
        self,
        request: "Request",
        num_computed_tokens: int,
        local_computed_tokens_by_group: tuple[int, ...],
    ) -> tuple[int | None, bool]:
        """Get number of new tokens beyond `num_computed_tokens` that can be
        loaded when combining `local_computed_tokens_by_group` with external
        KV coverage.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): block-aligned reconciled scalar local
                prefix hit across all cacheable KV cache groups.
            local_computed_tokens_by_group (tuple[int, ...]): block-aligned
                local prefix hit length per KV cache group (independent for
                downward-closed full-attention groups, reconciled for
                recurrent/windowed groups, 0 for non-cacheable groups).

        Returns:
            `(num_new_matched_tokens, load_kv_async)` using the same delta
            convention as `get_num_new_matched_tokens`. The proposal is an
            upper bound. For the adopted endpoint use the original base plus
            `num_external_tokens` passed to `update_state_after_alloc`.
            With `target = num_computed_tokens + num_external_tokens`:
            After `allocate_slots`, each group `g` retains its local prefix
            `[0, min(local_g, target))` and the connector MUST write ONLY
            `[min(local_g, target), target)` (never overwriting shared local
            prefix-cache blocks).

        """
        return self.get_num_new_matched_tokens(request, num_computed_tokens)

    def get_external_cache_hit_sources(
        self,
        request: "Request",
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        """Split `num_external_tokens` by the cache tier that supplied them.

        Called after `update_state_after_alloc`, so the load plan is
        known. Counts must sum to `num_external_tokens`; a mismatch is
        reported as `external_unspecified`. Only non-zero counts are
        included.

        Default: all tokens under `_cache_hit_source`.
        """
        if num_external_tokens == 0:
            return {}
        return {self._cache_hit_source: num_external_tokens}

    @abstractmethod
    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        """Update KVConnector state after block allocation.

        If get_num_new_matched_tokens previously returned True for a
        request, this function may be called twice for that same request -
        first when blocks are allocated for the connector tokens to be
        asynchronously loaded into, and second when any additional blocks
        are allocated, after the load/transfer is complete.

        Decide whether to load based on `num_external_tokens`, not on
        whether `blocks` is empty: `blocks` may be non-empty even when
        `num_external_tokens == 0` (e.g. a non-chosen sub-connector of
        MultiConnector still receives the request's real blocks).

        Args:
            request (Request): the request object.
            blocks (KVCacheBlocks): the blocks allocated for the request.
            num_external_tokens (int): the number of tokens to load from the
                external KV cache. 0 means nothing should be loaded.

        """
        pass

    @property
    def supports_load_range(self) -> bool:
        """Whether this connector accepts an explicitly assigned load range.

        MultiConnector only composes children whose lookup results agree on
        synchronous versus asynchronous loading; otherwise it uses one child.
        """
        return False

    @property
    def load_range_alignment(self) -> int | None:
        """Additional positive alignment for inter-source boundaries.

        MultiConnector combines this value with the scheduler block size and
        the neighboring connector's requirement. `None` adds no constraint.
        """
        return None

    def update_state_after_alloc_for_range(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        load_range: KVLoadRange,
    ) -> None:
        """Load an absolute token range into the request's allocated blocks.

        `blocks` is the request's complete allocated block table, not a view
        sliced to `load_range`. Implementations must locate each KV group's
        destination blocks from the absolute token offsets. The token range
        loads full-attention groups only. Restore only the SWA groups named in
        `window_group_ids`, each with its full window at `window_end_token`.
        An empty token range can carry a window-only load. A Mamba or
        ring-buffer group named in `window_group_ids` is restored as its state
        at `window_end_token`. The scheduler may shorten the lookup's prefix
        before assigning ranges. A later
        `update_state_after_alloc(request, blocks, 0)` is allowed and must
        remain a no-load operation. Load failures follow the
        `get_block_ids_with_load_errors` contract.
        """
        raise NotImplementedError

    @abstractmethod
    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        """Build the connector metadata for this step.

        This function should NOT modify fields in the scheduler_output.
        FIXME: one exception:
        synchronous READ connectors may remove attention blocks they fully
        overwrite this step from new_block_ids_to_zero. They must complete
        those loads before the blocks are used. If a load fails, they must fail
        the step, or add the removed blocks to new_block_ids_to_zero in the next
        step, before the scheduler recomputes into them or reuses them.
        Calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.

        """
        pass

    def on_new_request(self, request: "Request") -> None:
        """Called by the scheduler when a new request is added.

        Connectors can override this to inspect the request and perform
        bookkeeping. The default implementation is a no-op.
        """
        return

    def may_load_async(self, request: "Request") -> bool:
        """Whether `get_num_new_matched_tokens` may return
        `load_kv_async=True` for this request. With --max-num-inflight-kv-loads,
        such requests can start loading while the running batch is full.

        Called whenever the request enters the waiting queues, so must be cheap.
        A false positive holds back other async loads until a slot is free.
        Defaults to the P/D `do_remote_prefill` flag.
        """
        params = request.kv_transfer_params
        return bool(params and params.get("do_remote_prefill"))

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """Update KVConnector state from worker-side connectors output.

        Args:
            connector_output (KVConnectorOutput): the worker-side
                connectors output.

        """
        return

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Called exactly once when a request has finished, before its blocks are
        freed.

        The connector may assume responsibility for freeing the blocks
        asynchronously by returning True.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.

        """
        return False, None

    def register_finished_partial_tail(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        """Register finish-time partial-tail sources before block cleanup.

        Returns True when the connector accepts responsibility for the sources
        and the request's blocks must remain alive until `get_finished()`.
        """
        return False

    def take_events(self) -> Iterable["KVCacheEvent"]:
        """Take the KV cache events from the connector.

        Yields:
            New KV cache events since the last call.

        """
        return ()

    def should_defer_preemption(self) -> bool:
        """Whether to wait for another step before preempting for KV space."""
        return self.has_pending_block_frees()

    def has_pending_block_frees(self) -> bool:
        """Whether pending transfers can release blocks instead of preemption."""
        return False

    def can_preempt(self, request_id: str) -> bool:
        """Whether KV pressure or a prefix-cache reset may preempt this request."""
        return True

    def has_pending_push_work(self) -> bool:
        """Return True if the connector has push-mode work that requires
        the engine main loop to keep stepping (e.g. a P-side request whose
        KV blocks are waiting to be WRITTEN to a D node).

        Connectors that don't implement push-based KV transfer should
        leave this as False.
        """
        # TODO: replace with a more general connector hook for keeping the
        # scheduler alive (e.g. extend has_unfinished_requests).
        return False

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: "VllmConfig") -> str | None:
        """Get the required KV cache layout for this connector.

        Args:
            vllm_config (VllmConfig): the vllm config.

        Returns:
            str: the required KV cache layout. e.g. HND, or NHD.
            None if the connector does not require a specific layout.

        """
        if cls is KVConnectorBase_V1:
            raise TypeError(
                "get_required_kvcache_layout should not be called "
                "on the abstract base class"
            )
        return None

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        """Check if this connector requires PIECEWISE CUDA graph mode.

        Connectors that use asynchronous layer-by-layer operations
        (wait_for_layer_load/save_kv_layer) should override this method
        to return True when those operations are enabled. These operations
        cannot be captured in CUDA graphs and will be skipped during replay,
        causing data races. PIECEWISE mode allows Python code to execute
        between graph pieces, ensuring proper synchronization.

        Args:
            extra_config: The kv_connector_extra_config dict from
                KVTransferConfig.

        Returns:
            True if this connector requires PIECEWISE CUDA graph mode,
            False otherwise.

        """
        return False

    def get_finished_count(self) -> int | None:
        """Get the count of requests expected to complete send/receive operations
        via this connector. This method is used to initialize the
        KVOutputAggregator, overwriting the default world_size.

        Returns:
            int: expected sending or receiving completion count.

        """
        return None

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> "KVConnectorStats | None":
        """KVConnectorStats resolution method. This method allows dynamically
        registered connectors to return their own KVConnectorStats object,
        which can implement custom aggregation logic on the data dict.
        """
        return None

    def set_xfer_handshake_metadata(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        """Set the KV connector handshake metadata for this connector.

        Args:
            metadata (KVConnectorHandshakeMetadata): the handshake metadata to set.

        """
        return None

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        """Set handshake metadata keyed by (pp_rank, tp_rank).
        - Default implementation assumes pp_rank is always 0
        - PP-aware connectors override this to consume all PP producer shards.
        """
        if any(pp_rank != 0 for pp_rank, _ in metadata):
            raise ValueError(
                f"{type(self).__name__} received pp_rank > 0 handshake metadata "
                "but does not support PP-disaggregated KV transfer."
            )
        self.set_xfer_handshake_metadata(
            {tp_rank: meta for (_, tp_rank), meta in metadata.items()}
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: "VllmConfig",
        metric_types: dict[type["PromMetric"], type["PromMetricT"]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> "KVConnectorPromMetrics | None":
        """Create a KVConnectorPromMetrics subclass which should register
        per-connector Prometheus metrics and implement observe() to
        expose connector transfer stats via Prometheus.
        """
        return None

    def reset_cache(self) -> bool | None:
        """Reset the connector's internal cache.

        Returns:
            bool: True if the cache was successfully reset, False otherwise.

        """
        logger.debug(
            "Connector cache reset requested, but %s does not implement reset_cache().",
            type(self).__name__,
        )

        return None


def resolve_kv_load_failure_policy(
    connector: KVConnectorBase_V1, request: "Request", end_token: int
) -> KVLoadFailurePolicy | None:
    """Validate a connector's override before combining it with other sources."""
    policy = connector.get_kv_load_failure_policy(request, end_token)
    if policy not in (None, "fail", "recompute"):
        raise ValueError(
            f"{type(connector).__name__}.get_kv_load_failure_policy "
            f"returned invalid policy: {policy!r}"
        )
    return policy


def resolve_max_recompute_tokens(
    connector: KVConnectorBase_V1, request: "Request"
) -> int | None:
    """Resolve and validate a connector's per-request recompute limit."""
    limit = connector.get_max_recompute_tokens(request)
    if limit is None:
        return None
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(
            f"{type(connector).__name__}.get_max_recompute_tokens() must return "
            f"a non-negative int or None, got {limit!r}."
        )
    return limit
