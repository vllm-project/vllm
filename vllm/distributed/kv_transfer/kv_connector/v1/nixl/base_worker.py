# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base worker-side logic for the NIXL connector."""

import contextlib
import functools
import heapq
import itertools
import logging
import math
import os
import queue
import threading
import time
import uuid
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeGuard, cast

import msgspec
import numpy as np
import regex as re
import torch
import zmq

from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    EngineId,
    EngineTransferInfo,
    TransferTopology,
    get_current_attn_backends,
    get_current_attn_backends_and_specs,
    kv_postprocess_blksize_and_layout_on_receive,
    kv_postprocess_blksize_on_receive,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    CopyBlocksOp,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.kv_fingerprint import (
    DraftView,
    FingerprintGrid,
    KVFingerprintLog,
    LayerView,
    StateView,
    byte_pages,
    draft_fingerprint,
    fingerprint_dir,
    layer_views,
    state_fingerprint,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GET_META_MSG,
    LEASE_HEARTBEAT_MSG,
    LEASE_PIN_FLAG,
    LEASE_QUERY_MSG,
    LEASE_RELEASE_MSG,
    KVFingerprintReq,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    NixlHandshakePayload,
    ReqId,
    ReqMeta,
    TransferHandle,
    compute_nixl_compatibility_hash,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.page_zeroer import (
    PageZeroer,
    unwritten_blocks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import (
    NixlKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    TPMapping,
    _is_attention_spec,
    _is_ssm_spec,
    compute_tp_mapping,
    head_sharded_source_ranks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    _NIXL_SUPPORTED_DEVICE,
    get_representative_spec_type,
    zmq_ctx,
)
from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
    MambaConvSplitInfo,
    derive_mamba_conv_split,
)
from vllm.distributed.nixl_utils import (
    NixlWrapper,
    check_nixl_version,
    nixl_agent_config,
)
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_pcp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import make_zmq_path
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheLayout,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
    iter_layer_specs,
)
from vllm.v1.metrics import iterlog
from vllm.v1.worker.utils import select_common_block_size

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.dcp_pair_exchange import (
        DcpStagedExchanger,
        PairRegion,
    )
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

_SHARED_REGION_GROUP_ID = -1

# Re-handshake delay bounds for a pull peer whose local metadata keeps getting
# invalidated, eg due to a persistent RDMA fault.
_INVALID_PEER_MIN_BACKOFF_S = 1.0
_INVALID_PEER_MAX_BACKOFF_S = 60.0
# Interval of the per-worker "NIXL pull-retry summary" log line (logging only).
_PULL_RETRY_SUMMARY_S = 60.0
_MAX_HYBRID_BLOCK_SPLIT = 128


class NixlPeerConfigMismatch(RuntimeError):
    """A peer whose configuration needs a different KV mapping, e.g. another
    DCP interleave. Fatal: the handshake records it and the worker's main thread
    re-raises it, instead of failing requests into a silent recompute."""


def _is_pow2_ratio(ratio: int) -> bool:
    """Whether a D/P DCP ratio is a power of two of at least 2 (the ratios
    the staged DCP pair exchange serves)."""
    return ratio >= 2 and ratio & (ratio - 1) == 0


@dataclass
class _PullRetryStats:
    """Pull-mode retry counters of one worker (logging only; cumulative).

    Read by the serving health checks (xferwatch / pd_guard) from the periodic
    'NIXL pull-retry summary' line and the per-event 'NIXL pull-retry:' lines.
    """

    pulls: int = 0  # requests whose KV this worker pulled (first posts only)
    retried: int = 0  # pulls parked for a retry after a remote disconnect
    reconnects: int = 0  # parked pulls re-posted after the peer re-handshook
    gave_up: int = 0  # parked pulls failed: peer not back within the window
    latency_sum_s: float = 0.0  # parked -> re-posted, summed over reconnects
    latency_max_s: float = 0.0
    engines: Counter = field(default_factory=Counter)  # retries per remote engine
    logged: tuple = ()  # counters at the last summary line

    def key(self) -> tuple:
        return (self.pulls, self.retried, self.reconnects, self.gave_up)

    def summary(self) -> str:
        return (
            f"pulls={self.pulls} retried={self.retried} "
            f"reconnects={self.reconnects} gave_up={self.gave_up} "
            f"retry_latency_ms_sum={self.latency_sum_s * 1e3:.1f} "
            f"retry_latency_ms_max={self.latency_max_s * 1e3:.1f} "
            f"engines={dict(self.engines)}"
        )


@dataclass
class SubBlockPeer:
    """A prefiller whose per-rank block is ``sub_blocks`` times the local one
    (see ``_sub_block_remote_meta``)."""

    sub_blocks: int
    # Per-region page lengths and the block size it advertised.
    page_lens: list[int]
    block_size: int
    # Head-sharded draft: remote rank -> one dlist per local draft head, and
    # the per-region offsets of the remote dlists.
    draft_dst_handles: dict[int, list[int]] = field(default_factory=dict)
    draft_region_offsets: list[int] = field(default_factory=list)


def _describe_interleave(interleave: int | None) -> str:
    return "not advertised (older peer)" if interleave is None else str(interleave)


def _is_remote_disconnect(error: BaseException | None) -> bool:
    """Whether NIXL reported that the peer's connection is gone
    (``nixlRemoteDisconnectError``, NIXL_ERR_REMOTE_DISCONNECT). The peer's
    metadata stays loaded locally, but its endpoints are dead."""
    return error is not None and (
        type(error).__name__ == "nixlRemoteDisconnectError"
        or "NIXL_ERR_REMOTE_DISCONNECT" in str(error)
    )


def _region_sort_key(layer_name: str) -> tuple[tuple[int, int | str], ...]:
    """Sort transfer regions in model-layer order, then by cache name."""
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in re.split(r"(\d+)", layer_name)
    )


def _share_storage_and_block_stride(caches: list[torch.Tensor]) -> bool:
    """Return whether all views share storage and a block stride."""
    block_strides = {cache.stride(0) * cache.element_size() for cache in caches}
    storage_ptrs = {cache.untyped_storage().data_ptr() for cache in caches}
    return len(block_strides) == len(storage_ptrs) == 1


# Clock-offset error allowance for the lease fast path (handshake RTT / 2 plus
# drift); the slow path covers anything closer to the deadline.
_LEASE_CHECK_CLOCK_MARGIN_S = 5.0


def query_remote_leases(
    host: str, port: int, req_ids: list[str], timeout_s: float
) -> list[bool]:
    """Ask a P engine's side channel whether it still holds the blocks of
    ``req_ids`` (P request ids). Raises TimeoutError without an answer."""
    path = make_zmq_path("tcp", host, port)
    with zmq_ctx(zmq.REQ, path) as sock:
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, max(1, int(timeout_s * 1000)))
        sock.send(msgspec.msgpack.encode((LEASE_QUERY_MSG, req_ids)))
        try:
            reply = sock.recv()
        except zmq.Again as e:
            raise TimeoutError(f"no lease answer from {path}") from e
    held = msgspec.msgpack.decode(reply)
    if not isinstance(held, list) or len(held) != len(req_ids):
        raise ValueError(f"malformed lease answer from {path}: {held!r}")
    return [h is True for h in held]


def send_lease_pin(
    host: str, port: int, req_ids: list[str], timeout_s: float
) -> list[bool]:
    """Tell a P engine's side channel that the READs of ``req_ids`` (P request
    ids) are posted, so P keeps their leases until D releases the blocks."""
    path = make_zmq_path("tcp", host, port)
    with zmq_ctx(zmq.REQ, path) as sock:
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, max(1, int(timeout_s * 1000)))
        msg = (LEASE_HEARTBEAT_MSG, req_ids, LEASE_PIN_FLAG)
        sock.send(msgspec.msgpack.encode(msg))
        try:
            reply = sock.recv()
        except zmq.Again as e:
            raise TimeoutError(f"no pin answer from {path}") from e
    return [r is True for r in msgspec.msgpack.decode(reply)]


class _SerializedNixl:
    """Serializes every call into a NIXL agent wrapper with one lock.

    The agent is created with NIXL's default thread-sync mode (none) and
    getNotifs progresses the UCX workers, so a second thread polling
    notifications must not overlap any other agent call. Used only with
    VLLM_NIXL_EARLY_RELEASE=1, where the notification poller thread is the
    second caller; it also serializes the handshake initiator thread.
    """

    def __init__(self, wrapper: Any, lock: "threading.RLock"):
        object.__setattr__(self, "_wrapped", wrapper)
        object.__setattr__(self, "_lock", lock)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._wrapped, name)
        if not callable(attr):
            return attr
        lock = self._lock

        @functools.wraps(attr)
        def _locked(*args, **kwargs):
            with lock:
                return attr(*args, **kwargs)

        return _locked

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._wrapped, name, value)


def send_early_release(
    host: str, port: int, req_ids: list[str], t_notif: float, timeout_s: float
) -> list[bool]:
    """P worker -> its own P scheduler: every consumer finished reading these
    requests' blocks (see LEASE_RELEASE_MSG). Returns which were accepted;
    raises TimeoutError without an answer."""
    path = make_zmq_path("tcp", host, port)
    with zmq_ctx(zmq.REQ, path) as sock:
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, max(1, int(timeout_s * 1000)))
        sock.send(msgspec.msgpack.encode((LEASE_RELEASE_MSG, req_ids, t_notif)))
        try:
            reply = sock.recv()
        except zmq.Again as e:
            raise TimeoutError(f"no release answer from {path}") from e
    acc = msgspec.msgpack.decode(reply)
    if not isinstance(acc, list) or len(acc) != len(req_ids):
        raise ValueError(f"malformed release answer from {path}: {acc!r}")
    return [a is True for a in acc]


class _PairExchangeTimes:
    """GPU time of the DCP pair exchange per step, in ``VLLM_ITERLOG_DIR``.

    Writes ``nixl-pair-dcp<rank>-<host>-<pid>.jsonl`` with the iterlog writer
    (its ``H`` and ``A`` lines, a deque on the hot path): one ``X`` record per
    step with units. ``k`` counts those steps, ``t_host`` is ``perf_counter``
    before the exchange, and ``g_exchange`` the GPU milliseconds between events
    recorded around it (-1 when untimed). A record is written once its end
    event has completed, polled every step; nothing waits on the events.
    """

    FIELDS = {"X": "k t_host n_reqs n_units g_exchange"}
    RING = 64

    def __init__(
        self,
        dcp_rank: int,
        meta: dict[str, Any],
        new_event: Callable[[], Any] | None = None,
    ):
        if new_event is None:
            new_event = functools.partial(torch.cuda.Event, enable_timing=True)
        self._writer = iterlog._Writer(f"nixl-pair-dcp{dcp_rank}", self.FIELDS, meta)
        self._ring = [(new_event(), new_event()) for _ in range(self.RING)]
        self._pos = 0
        self._k = 0
        self._inflight: deque[tuple[list, tuple[Any, Any]]] = deque()
        self._current: tuple[float, tuple[Any, Any] | None] | None = None

    def begin(self) -> None:
        self.poll()
        events = None
        if len(self._inflight) < self.RING - 1:
            events = self._ring[self._pos]
            self._pos = (self._pos + 1) % self.RING
            events[0].record()
        self._current = (time.perf_counter(), events)

    def end(self, num_reqs: int, num_units: int) -> None:
        assert self._current is not None
        (t_host, events), self._current = self._current, None
        record = [self._k, t_host, num_reqs, num_units]
        self._k += 1
        if events is None:
            self._writer.put(("X", *record, -1.0))
            return
        events[1].record()
        self._inflight.append((record, events))

    def poll(self) -> None:
        """Write the records whose exchange has completed on the GPU."""
        inflight = self._inflight
        while inflight and inflight[0][1][1].query():
            record, (start, end) = inflight.popleft()
            self._writer.put(("X", *record, start.elapsed_time(end)))


class NixlBaseConnectorWorker:
    """Base implementation of Worker side methods shared by pull and push."""

    # Transfer mode included in the NIXL compatibility hash so that a push
    # (WRITE) connector and a pull (READ) connector never handshake together.
    # Overridden by NixlPushConnectorWorker.
    _TRANSFER_MODE: str = "pull"
    # Early release (VLLM_NIXL_EARLY_RELEASE); real values are set in
    # __init__. Class defaults keep workers built without __init__ (tests) on
    # the step path with a no-op lock.
    _early_release: bool = False
    _early_thread: "threading.Thread | None" = None
    _send_lock: Any = contextlib.nullcontext()
    _emul_pd: bool = False

    # Layer-name routing is supported only by NixlPushConnector for HMA or
    # packed KV caches under PP.
    _supports_pp_hma = False

    # Failed pull peers that reported a remote disconnect: invalidated without
    # the local metadata probe (see _cleanup_remote_engines). Immutable and
    # rebound on update, so the class default is never shared mutable state.
    _disconnected_remote_engines: frozenset[EngineId] = frozenset()

    # Set by register_kv_caches. The class default keeps workers that never
    # register caches (and the zeroing bookkeeping behind it) inert.
    _page_zeroer: PageZeroer | None = None

    # Pull cap (from the KV transfer config) and disconnect retry (always on in
    # pull mode), both set in __init__. The class defaults keep workers built
    # without __init__ (unit tests) on the uncapped, no-retry path; the retry
    # bookkeeping is touched only with retry on.
    _pull_max_blocks_per_xfer: int = 0
    _pull_retry_disconnect: bool = False
    _pull_retry_stats: "_PullRetryStats | None" = None
    _pull_retry_summary_at: float = 0.0
    _pull_retry_window_s: float = 10.0

    # DCP pair exchange opt-in (see _is_dcp_pair_peer), and the first peer
    # mismatch a handshake found (see _raise_peer_config_mismatch).
    _dcp_pair_exchange: bool = False
    _peer_config_mismatch: NixlPeerConfigMismatch | None = None
    # Pair mode: the exchanger register_kv_caches builds and the transfer group
    # it rewrites, the last metadata whose exchanges ran, and the event recorded
    # after each step's exchanges with that step's metadata (see
    # finalize_loaded_kv).
    _pair_exchanger: "DcpStagedExchanger | None" = None
    _pair_group: int | None = None
    # Peer-copy exchanges (one host holds the DCP group): they run on this side
    # stream, and the next step's forward waits for them on the device.
    _pair_side: "torch.cuda.Stream | None" = None
    _pair_side_events: tuple[torch.cuda.Event, ...] = ()
    _pair_consumed: NixlConnectorMetadata | None = None
    # (metadata, event, blocks the exchange rewrites) per exchanging step.
    _pair_events: tuple[
        tuple[NixlConnectorMetadata, torch.cuda.Event, frozenset[int]], ...
    ] = ()
    # Pair mode with VLLM_ITERLOG_DIR: each step's exchange GPU time.
    _pair_times: _PairExchangeTimes | None = None

    # Total KV heads of a non-MLA draft under an MLA target (see
    # _resolve_head_sharded_draft_kv_heads), its regions and transfer groups
    # (set by register_kv_caches), and the groups that DCP does not shard: the
    # drafter runs at DCP 1, so every DCP rank holds every token of its heads.
    # Under DCP their blocks pair by position from the end, read from the rank
    # owning the heads; they are never pair-exchanged.
    _head_sharded_draft_kv_heads: int | None = None
    _head_sharded_draft_regions: set[int] | frozenset[int] = frozenset()
    _head_sharded_draft_groups: set[int] | frozenset[int] = frozenset()
    _dcp_replicated_draft_groups: frozenset[int] = frozenset()
    # Regions and transfer groups packed as slots of the pool blocks
    # (KVCacheGroupSpec.blocks_per_pool_block > 1, e.g. K3.1's release GQA
    # draft at the 128-token prefix-match unit). Their blocks have the group's
    # own token count, independent of the pool block, so a sub-block peer's
    # larger pool block does not split them (see _sub_block_remote_meta).
    _slot_region_indices: frozenset[int] = frozenset()
    _slot_groups: frozenset[int] = frozenset()

    # KV fingerprints (VLLM_NIXL_KV_FINGERPRINT, see kv_fingerprint.py): this
    # rank's log, whose side is P on a producer and D in pair mode, and its
    # fingerprinted layers per KV cache group. Set by register_kv_caches.
    _fingerprint_log: KVFingerprintLog | None = None
    _fingerprint_views: tuple[tuple[int, tuple[LayerView, ...]], ...] = ()
    # Per KV cache group: KDA state pages and head-sharded GQA drafter pages.
    _fingerprint_states: tuple[tuple[int, tuple[StateView, ...]], ...] = ()
    _fingerprint_drafts: tuple[tuple[int, tuple[DraftView, ...]], ...] = ()
    # P: requests whose send this rank was told about, so whose fingerprint is
    # written, and requests D read before that, whose send is held back.
    _fingerprint_decided: set[ReqId]
    _fingerprint_held: set[ReqId]
    # DSA-DP (vllm/v1/core/dsa_dp_regions.py): transfer groups held in per-card
    # regions, of which this card backs only its own.
    _dsa_dp_groups: tuple[int, ...] = ()
    # Set in __init__ (see there); read-only defaults for workers built without
    # it (tests).
    _remote_block_split: Mapping[EngineId, tuple[int, bool]] = MappingProxyType({})
    # Remote engines whose regions split into different unit counts (e.g. a
    # packed draft group with a smaller block than the target's): units per
    # remote block of each region / of each transfer group. Absent when every
    # region splits like ``_remote_block_split``.
    _remote_region_split: Mapping[EngineId, tuple[int, ...]] = MappingProxyType({})
    _remote_group_split: Mapping[EngineId, tuple[int, ...]] = MappingProxyType({})
    _remote_region_chunks: Mapping[EngineId, tuple[int, ...]] = MappingProxyType({})

    def _compute_desc_ids(
        self,
        block_ids: BlockIds,
        dst_num_blocks: int,
        block_size_ratio: float | None,
        physical_blocks_per_logical: int,
        region_num_blocks: list[int] | None = None,
        region_group_ids: list[int] | None = None,
        uses_region_group_mapping: bool | None = None,
        region_chunks: tuple[int, ...] | None = None,
    ) -> np.ndarray:
        """Compute NIXL descriptor IDs for given block IDs.

        ``region_chunks`` gives the descriptors per block of each region (see
        ``_remote_region_chunks``); a block's chunks have consecutive ids."""
        num_ssm_regions = 0
        if self._has_mamba:
            assert self._conv_decomp is not None
            # NIXL regions per SSM layer = conv sub-projections + 1 SSM temporal
            # (Mamba2/GDN: 3+1=4; Mamba1: 1+1=2).
            ssm_regions_per_layer = len(self._conv_decomp.local_conv_offsets) + 1
            # Count only the regions that actually hold SSM state; must match
            # the descriptors emitted by _build_mamba_local.
            num_ssm_regions = (
                len(self._ssm_region_indices or self.block_len_per_layer)
                * ssm_regions_per_layer
            )

        num_blocks = dst_num_blocks
        if block_size_ratio is not None:
            num_blocks = int(num_blocks * block_size_ratio)
        use_layer_name_routing = bool(self._transfer_layer_group_ids)
        num_desc_regions = (
            len(self._transfer_layer_group_ids)
            if use_layer_name_routing
            else self.num_regions or len(self.block_len_per_layer)
        )
        if region_num_blocks is None:
            region_num_blocks = [num_blocks] * num_desc_regions
        elif block_size_ratio is not None:
            region_num_blocks = [
                int(count * block_size_ratio) for count in region_num_blocks
            ]
        if region_num_blocks and not use_layer_name_routing:
            num_desc_regions = len(region_num_blocks)
        assert len(region_num_blocks) == num_desc_regions
        region_offsets = np.cumsum([0, *region_num_blocks[:-1]])
        num_fa_descs = sum(region_num_blocks)
        if region_chunks is not None:
            assert num_ssm_regions and not use_layer_name_routing, (
                "Chunked region descriptors are only built for hybrid SSM models"
            )
            assert len(region_chunks) == num_desc_regions
            num_fa_descs = sum(
                n * c for n, c in zip(region_num_blocks, region_chunks, strict=True)
            )

        if use_layer_name_routing:
            # Descriptors in layer order, using each layer's KV-cache group.
            return np.concatenate(
                [
                    np.asarray(block_ids[g], dtype=np.int32) + region_offsets[k]
                    for k, g in enumerate(self._transfer_layer_group_ids)
                ]
            )

        # All-attention fast path.
        if num_ssm_regions == 0:
            if region_group_ids is None:
                region_group_ids = self.region_group_ids
                if uses_region_group_mapping is None:
                    uses_region_group_mapping = self._uses_region_group_mapping
            if not region_group_ids and num_desc_regions == 1:
                region_group_ids = [0]
            assert len(region_group_ids) == num_desc_regions
            if uses_region_group_mapping is None:
                uses_region_group_mapping = len(set(region_group_ids)) > 1
            region_group_ids_array = np.asarray(region_group_ids, dtype=np.int32)
            # NOTE (NickLucche) With HMA, every kv group has the same number of layers
            # and layers from different groups share the same kv tensor.
            # eg block_ids=[[1, 2], [3]]->blocks [1, 2] need to be
            # read across all regions, same for [3], but group0-group1 blocks will
            # always differ (different areas). Therefore we can just flatten the
            # block_ids and compute the descs ids for all groups at once.
            if not uses_region_group_mapping:
                block_arr = np.concatenate(
                    [np.asarray(group, dtype=np.int32) for group in block_ids]
                )[None, :]
                return (region_offsets[:, None] + block_arr).ravel()
            desc_ids = []
            for group_id, group in enumerate(block_ids):
                if not group:
                    continue
                region_ids = np.flatnonzero(
                    (region_group_ids_array == group_id)
                    | (region_group_ids_array == _SHARED_REGION_GROUP_ID)
                )[:, None]
                assert region_ids.size > 0
                group_blocks = np.asarray(group, dtype=np.int32)[None, :]
                desc_ids.append((region_offsets[region_ids] + group_blocks).ravel())
            if not desc_ids:
                return np.array([], dtype=np.int64)
            return np.concatenate(desc_ids)

        # Compute desc ids per group using the right stride: FA descs have
        # num_blocks entries per region (kernel granularity, expanded by
        # block_size_ratio for heterogeneous block sizes; a group packed as
        # slots of the pool blocks has one per slot), SSM descs have
        # logical_blocks entries per region (no kernel splitting, and never
        # ratio-expanded since state blocks are indivisible).
        logical_blocks = dst_num_blocks // physical_blocks_per_logical
        fa_region_offsets = region_offsets.astype(np.int32)
        all_descs: list[np.ndarray] = []
        for i, group in enumerate(block_ids):
            group_arr = np.asarray(group, dtype=np.int32)
            spec_type = self._group_spec_types[i]
            # Hybrid regions are keyed by base address, so some hold only
            # another group's layers (e.g. KDA-only or scratch-only tensors).
            # Reading them for this group would only re-read aliased bytes.
            group_regions = (
                self._group_region_indices[i] if self._group_region_indices else None
            )
            if _is_attention_spec(spec_type):
                fa_region_ids = (
                    np.arange(self.num_regions, dtype=np.int32)
                    if group_regions is None
                    else np.asarray(group_regions, dtype=np.int32)
                )[:, None]
                if region_chunks is None:
                    all_descs.append(
                        (fa_region_offsets[fa_region_ids] + group_arr[None, :]).ravel()
                    )
                else:
                    # Per-region block counts, each block ``region_chunks[r]``
                    # consecutive descriptors.
                    chunk_offsets = np.cumsum(
                        [
                            0,
                            *(
                                n * c
                                for n, c in zip(
                                    region_num_blocks[:-1], region_chunks[:-1]
                                )
                            ),
                        ]
                    )
                    for r in fa_region_ids.ravel():
                        c = region_chunks[r]
                        all_descs.append(
                            (
                                chunk_offsets[r]
                                + group_arr[:, None] * c
                                + np.arange(c, dtype=np.int64)[None, :]
                            ).ravel()
                        )
            elif _is_ssm_spec(spec_type):
                # NOTE (NickLucche) SSM and Attention block regions can
                # be exchanged arbitrarily by manager.  Therefore, descs
                # are laid out as:
                #   [descs_fa (all regions) | descs_ssm (all regions)].
                # num_fa_descs offset must be computed per-engine since
                # P and D can have different num_blocks (and thus
                # different FA desc counts).
                if i == self._ple_group_index:
                    ssm_region_ids = np.arange(
                        num_ssm_regions, num_ssm_regions + 1, dtype=np.int32
                    )
                elif group_regions is None:
                    ssm_region_ids = np.arange(num_ssm_regions, dtype=np.int32)
                else:
                    # Each SSM layer owns ssm_regions_per_layer consecutive
                    # descs, in _ssm_region_indices order.
                    ssm_slots = np.flatnonzero(
                        np.isin(self._ssm_region_indices, group_regions)
                    ).astype(np.int32)
                    ssm_region_ids = (
                        ssm_slots[:, None] * ssm_regions_per_layer
                        + np.arange(ssm_regions_per_layer, dtype=np.int32)
                    ).ravel()
                ssm_region_ids = ssm_region_ids[:, None]
                all_descs.append(
                    (
                        ssm_region_ids * logical_blocks
                        + group_arr[None, :]
                        + num_fa_descs
                    ).ravel()
                )
            else:
                raise ValueError(
                    f"Unknown spec type {self._group_spec_types[i]} at index {i}"
                )

        return np.concatenate(all_descs)

    def _build_local_splits_from_plan(
        self,
        plan: TPMapping,
        src_blocks_data: np.ndarray,
        num_fa_descs: int,
        block_size_ratio: int = 1,
        draft_plan: TPMapping | None = None,
    ) -> Iterator[np.ndarray]:
        """Build split handle data for P_TP > D_TP scenario.

        num_fa_descs is the boundary between FA and SSM descriptors.
        Split counts are derived from source_ranks_per_group lengths.
        FA uses rank_to_attention_slot for the slot offset;
        SSM uses the rank's positional index.
        Each Nx5 strided desc covers one region, so slicing it slices every block.
        Under an MLA target the only split FA regions are a head-sharded draft's,
        which ``draft_plan`` maps. With heterogeneous block sizes they arrive as
        [sub-block, head, token] and are permuted on receive.
        """
        fa_idx = next(
            i for i, t in enumerate(self._group_spec_types) if _is_attention_spec(t)
        )
        split_plan = draft_plan or plan
        fa_num_splits = len(split_plan.source_ranks_per_group[fa_idx])

        starts = self._strided_desc_starts(src_blocks_data)
        num_descs = int(src_blocks_data[:, 4].sum())
        has_ssm_descs = num_fa_descs < num_descs
        ssm_idx = next(
            (i for i, t in enumerate(self._group_spec_types) if _is_ssm_spec(t)),
            None,
        )
        ssm_num_splits = (
            len(plan.source_ranks_per_group[ssm_idx])
            if has_ssm_descs and ssm_idx is not None
            else 0
        )
        sharded_desc_end = num_descs - (
            self._logical_num_blocks if self._ple_region_index is not None else 0
        )
        assert num_fa_descs <= sharded_desc_end

        # REPLICATE (MLA) descs are read whole on every rank; SPLIT (full-attn)
        # descs take this rank's head slice. SSM descs before the PLE pages are
        # sharded by the rank's positional index; PLE pages are copied whole.
        is_fa = starts < num_fa_descs
        fa_replicated = self._fa_desc_replicated(
            starts[is_fa], num_fa_descs, block_size_ratio
        )
        assert (
            block_size_ratio == 1
            or fa_num_splits == 1
            or fa_replicated.all()
            or draft_plan is not None
        ), (
            "Head-sharded attention reads with P_TP > D_TP and heterogeneous "
            "block sizes are not supported"
        )
        fa_split = is_fa.copy()
        fa_split[is_fa] = ~fa_replicated
        ssm_split = ~is_fa & (starts < sharded_desc_end)

        for p_idx, p_rank in enumerate(plan.all_source_ranks):
            fa_slot = split_plan.rank_to_attention_slot.get(p_rank, 0)
            handle = src_blocks_data.copy()
            handle[fa_split, 1] //= fa_num_splits
            handle[fa_split, 0] += fa_slot * handle[fa_split, 1]
            if ssm_num_splits:
                handle[ssm_split, 1] //= ssm_num_splits
                handle[ssm_split, 0] += p_idx * handle[ssm_split, 1]
            yield handle

    def _needs_split_local_xfer_handles(self, tp_ratio: int, plan: TPMapping) -> bool:
        """Whether reads need per-source slices of the local KV region.

        Pure MLA attention is replicated across TP ranks and writes the whole
        local region. Multiple physical remote workers may still participate
        because DCP assigns them disjoint blocks, but that does not require
        splitting the local region. Hybrid MLA+SSM is different: its mapping
        contains multiple source ranks for the sharded SSM state.
        """
        return tp_ratio < 0 and (not self.use_mla or len(plan.all_source_ranks) > 1)

    def _fa_desc_replicated(
        self,
        desc_starts: np.ndarray,
        num_fa_descs: int,
        block_size_ratio: int = 1,
    ) -> np.ndarray:
        """Replicate flag per FA strided desc, given each one's flat block index.

        _build_fa_local emits regions in order, with
        ``region_num_blocks[i] * block_size_ratio`` blocks per region. A strided
        desc never spans regions, so the region owning its first block decides.
        """
        assert self.transfer_topo is not None
        n_regions = len(self.block_len_per_layer)
        if n_regions == 0 or self.num_regions == 0:
            return np.zeros(len(desc_starts), dtype=bool)
        region_indices = self._transfer_layer_region_indices or range(n_regions)
        region_ends = np.cumsum(
            [self.region_num_blocks[i] * block_size_ratio for i in region_indices]
        )
        assert region_ends[-1] == num_fa_descs, (
            f"FA region blocks {region_ends[-1]} != num_fa_descs {num_fa_descs}"
        )
        replicated = np.array([self._is_region_replicated(i) for i in region_indices])
        return replicated[np.searchsorted(region_ends, desc_starts, side="right")]

    def _is_region_replicated(self, region_idx: int) -> bool:
        """Whether region ``region_idx`` is transferred REPLICATE vs SPLIT.

        REPLICATE (MLA): identical on every rank, whole block read from one
        rank at offset 0, key-only. SPLIT (full-attn): head-sharded across TP.
        Defaults to SPLIT when the per-region map is unset (e.g. tests that set
        block_len_per_layer without register_kv_caches).
        """
        return region_idx < len(self._region_is_mla) and self._region_is_mla[region_idx]

    def _resolve_head_sharded_draft_kv_heads(self) -> int | None:
        """Total KV heads of a non-MLA draft under an MLA target, else None.

        Such a draft's KV is head-sharded while the target's is replicated."""
        if not self.use_mla or self._is_csa_linear:
            return None
        spec_config = self.vllm_config.speculative_config
        draft_config = spec_config.draft_model_config if spec_config else None
        if draft_config is None or draft_config.use_mla:
            return None
        return draft_config.get_total_num_kv_heads()

    def _is_draft_layer_name(self, name: str) -> bool:
        """Whether ``name`` is a layer of the speculative draft model."""
        if name.startswith("draft_model."):
            return True
        spec_config = self.vllm_config.speculative_config
        assert spec_config is not None and spec_config.draft_model_config is not None
        target_layers = self.model_config.get_total_num_hidden_layers()
        draft_layers = spec_config.draft_model_config.get_total_num_hidden_layers()
        # DFlash numbers draft layers after the target instead of prefixing them.
        match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
        return match is not None and (
            target_layers <= int(match.group(1)) < target_layers + draft_layers
        )

    def _get_head_sharded_draft_regions(self) -> set[int]:
        heads = self._head_sharded_draft_kv_heads
        if heads is None:
            return set()
        regions = set[int]()
        for i, name in enumerate(self.region_names):
            if self._is_region_replicated(i) or not self._is_draft_layer_name(name):
                continue
            spec = self._layer_specs[name]
            assert isinstance(spec, AttentionSpec) and spec.num_kv_heads <= heads, (
                f"Draft region {name!r} is inconsistent with {heads} total KV heads"
            )
            regions.add(i)
        return regions

    def _is_dcp_replicated_draft_layer(self, name: str, spec: KVCacheSpec) -> bool:
        """Whether layer ``name`` belongs to a head-sharded draft that DCP does
        not shard: a non-MLA drafter running at DCP 1 under an MLA target."""
        return (
            self._head_sharded_draft_kv_heads is not None
            and isinstance(spec, AttentionSpec)
            and not isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
            and not spec.dcp_sharded
            and self._is_draft_layer_name(name)
        )

    def _set_region_layers(self, region_layers: list[list[str]]) -> None:
        layer_names = [layer_name for region in region_layers for layer_name in region]
        assert len(layer_names) == len(set(layer_names)), (
            "A KV cache layer spans multiple NIXL regions"
        )
        self.region_members: list[list[str]] = region_layers
        if not self._requires_layer_name_routing():
            return
        group_by_layer = self.kv_cache_config.transfer_group_index_by_layer
        ungrouped = [name for name in layer_names if name not in group_by_layer]
        assert not ungrouped, f"KV cache layers outside any local group: {ungrouped}"
        self._transfer_layer_names = tuple(layer_names)
        self._transfer_layer_region_indices = tuple(
            region_idx
            for region_idx, region in enumerate(region_layers)
            for _ in region
        )
        self._transfer_layer_group_ids = tuple(
            group_by_layer[name] for name in layer_names
        )

    def _tracks_region_layers(self) -> bool:
        """Whether regions advertise their member layer names.

        Push workers do so for HMA and packed layouts, so a PP producer can
        match layers by name instead of by region index.
        """
        return (
            self._supports_pp_hma
            and (self._is_hma_required or self._has_packed_cache)
            and not self._has_mamba
        )

    def _requires_layer_name_routing(self) -> bool:
        """Whether PP push must match HMA/packed layers by name, not region index."""
        return self.pp_size > 1 and self._tracks_region_layers()

    def _align_remote_regions_by_layer(
        self, nixl_agent_meta: NixlAgentMetadata
    ) -> None:
        """Select remote regions for this PP stage in local layer order."""
        remote_region_layers = nixl_agent_meta.region_members
        # Region-index routing here would silently transfer stale KV.
        assert remote_region_layers, "Remote advertised no region_members"
        assert (
            len(nixl_agent_meta.kv_caches_base_addr)
            == len(nixl_agent_meta.block_lens)
            == len(nixl_agent_meta.block_strides)
            == len(remote_region_layers)
        ), "Remote region metadata lengths disagree"
        assert all(
            values is None or len(values) == len(remote_region_layers)
            for values in (
                nixl_agent_meta.region_num_blocks,
                nixl_agent_meta.region_group_ids,
                nixl_agent_meta.region_names,
                nixl_agent_meta.region_mem_types,
                nixl_agent_meta.region_dcp_sharded,
            )
        ), "Remote region metadata lengths disagree"

        remote_region_by_layer: dict[str, int] = {}
        for region_idx, layer_names in enumerate(remote_region_layers):
            for layer_name in layer_names:
                assert layer_name not in remote_region_by_layer, (
                    f"Remote advertised layer {layer_name!r} in multiple regions"
                )
                remote_region_by_layer[layer_name] = region_idx

        missing = [
            name
            for name in self._transfer_layer_names
            if name not in remote_region_by_layer
        ]
        assert not missing, f"Remote is missing locally owned layers: {missing}"

        packed_regions = {
            remote_region_by_layer[name]
            for name in nixl_agent_meta.packed_member_layouts
        }
        remote_regions = [
            remote_region_by_layer[name] for name in self._transfer_layer_names
        ]
        nixl_agent_meta.kv_caches_base_addr = [
            nixl_agent_meta.kv_caches_base_addr[i] for i in remote_regions
        ]
        nixl_agent_meta.block_lens = [
            nixl_agent_meta.block_lens[i] for i in remote_regions
        ]
        nixl_agent_meta.block_strides = [
            nixl_agent_meta.block_strides[i] for i in remote_regions
        ]
        if nixl_agent_meta.region_num_blocks is not None:
            nixl_agent_meta.region_num_blocks = [
                nixl_agent_meta.region_num_blocks[i] for i in remote_regions
            ]
        if nixl_agent_meta.region_group_ids is not None:
            nixl_agent_meta.region_group_ids = [
                nixl_agent_meta.region_group_ids[i] for i in remote_regions
            ]
        if nixl_agent_meta.region_mem_types is not None:
            nixl_agent_meta.region_mem_types = [
                nixl_agent_meta.region_mem_types[i] for i in remote_regions
            ]
        if nixl_agent_meta.region_dcp_sharded is not None:
            nixl_agent_meta.region_dcp_sharded = [
                nixl_agent_meta.region_dcp_sharded[i] for i in remote_regions
            ]
        if nixl_agent_meta.region_names is not None:
            nixl_agent_meta.region_names = list(self._transfer_layer_names)
        if nixl_agent_meta.packed_member_layouts:
            for i, layer_name in enumerate(self._transfer_layer_names):
                if remote_regions[i] not in packed_regions:
                    continue
                assert layer_name in nixl_agent_meta.packed_member_layouts, (
                    f"Remote packed layer {layer_name!r} has no layout"
                )
                offset, page_size = nixl_agent_meta.packed_member_layouts[layer_name]
                assert (
                    0 <= offset < offset + page_size <= nixl_agent_meta.block_lens[i]
                ), f"Remote packed layer {layer_name!r} escapes its block"
                local_region = self._transfer_layer_region_indices[i]
                assert page_size == self.block_len_per_layer[local_region], (
                    f"Packed MLA page sizes must match for layer {layer_name!r}"
                )
                nixl_agent_meta.kv_caches_base_addr[i] += offset
                nixl_agent_meta.block_lens[i] = page_size
            nixl_agent_meta.packed_member_layouts = {}
        # One layer per region keeps a second alignment pass a no-op.
        nixl_agent_meta.region_members = [[name] for name in self._transfer_layer_names]

    def _split_remote_packed_rows(self, nixl_agent_meta: NixlAgentMetadata) -> None:
        """Map the remote's whole-row region onto our per-layer regions.

        E.g. a BLHNC prefiller registers one region whose block is a full row
        holding every layer's page, while a HiSparse decoder registers one
        region per layer. Using the advertised `packed_member_layouts`, the
        remote row is rewritten in place as one virtual region per local layer:

            remote row b:  [ L0 page | L1 page | ... ]   base=B, stride=S
                             ^off0     ^off1

            remote metadata, before:  [(B, S, S)]               # (base, len, stride)
            remote metadata, after:   [(B + off0, page0, S),    # L0
                                       (B + off1, page1, S)]    # L1

        Remote regions outside the row (e.g. a separate indexer) pass through.
        """
        layouts = nixl_agent_meta.packed_member_layouts
        remote_names = nixl_agent_meta.region_names
        assert remote_names is not None, "Remote advertised no region_names"
        (row,) = [i for i, name in enumerate(remote_names) if name in layouts]
        if nixl_agent_meta.region_group_ids is not None and (
            nixl_agent_meta.region_group_ids[row] == _SHARED_REGION_GROUP_ID
        ):
            raise NotImplementedError(
                "Reading multi-group packed KV rows into per-layer regions is not "
                "supported; use the same KV cache layout on P and D."
            )
        remote_index = {name: i for i, name in enumerate(remote_names)}
        regions = [
            (row, *layouts[name])
            if name in layouts
            else (remote_index[name], 0, nixl_agent_meta.block_lens[remote_index[name]])
            for name in self.region_names
        ]
        nixl_agent_meta.kv_caches_base_addr = [
            nixl_agent_meta.kv_caches_base_addr[i] + offset for i, offset, _ in regions
        ]
        nixl_agent_meta.block_lens = [page_size for _, _, page_size in regions]
        nixl_agent_meta.block_strides = [
            nixl_agent_meta.block_strides[i] for i, _, _ in regions
        ]
        for attr in (
            "region_num_blocks",
            "region_group_ids",
            "region_mem_types",
            "region_dcp_sharded",
        ):
            values = getattr(nixl_agent_meta, attr)
            if values is not None:
                setattr(nixl_agent_meta, attr, [values[i] for i, _, _ in regions])
        nixl_agent_meta.region_names = list(self.region_names)
        nixl_agent_meta.packed_member_layouts = {}

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        nixl_wrapper_cls = NixlWrapper
        if nixl_wrapper_cls is None:
            logger.error("NIXL is not available")
            raise RuntimeError("NIXL is not available")
        # Descriptor lists are prepared in NIXL's strided (Nx5) form.
        check_nixl_version("1.5.0")
        logger.info("Initializing NIXL wrapper")
        logger.info("Initializing NIXL worker %s", engine_id)

        # Config.
        self.vllm_config = vllm_config

        if vllm_config.kv_transfer_config is None:
            raise ValueError("kv_transfer_config must be set for NixlConnector")
        self.kv_transfer_config = vllm_config.kv_transfer_config

        self.nixl_backends = vllm_config.kv_transfer_config.get_from_extra_config(
            "backends", ["UCX"]
        )
        kv_lease_duration: int = vllm_config.kv_transfer_config.get_from_extra_config(
            "kv_lease_duration", 30
        )
        # NOTE (NickLucche): For now we use a hardcoded value for a simpler interface.
        self._lease_extension = kv_lease_duration * 2 // 3

        self._bidirectional_kv_xfer_enabled: bool = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "bidirectional_kv_xfer", False
            )
        )

        self.kv_cache_config = kv_cache_config
        if kv_cache_config.dsa_dp_region_blocks > 0:
            from vllm.models.kimi_k3.nvidia.ops import dsa_dp

            self._dsa_dp_groups = dsa_dp.transfer_group_ids(kv_cache_config)
        transfer_block_sizes = [
            group.kv_cache_spec.block_size
            for group in kv_cache_config.transfer_groups
            if get_representative_spec_type(group.kv_cache_spec)
            not in (MambaSpec, CircularBufferSpec)
        ]
        self.block_size = (
            math.lcm(*transfer_block_sizes)
            if transfer_block_sizes
            else cast(int, vllm_config.cache_config.block_size)
        )
        # Per-layer specs, unwrapping UniformTypeKVCacheSpecs group wrappers.
        self._layer_specs: dict[str, KVCacheSpec] = {}
        for group in kv_cache_config.transfer_groups:
            group_spec = group.kv_cache_spec
            if isinstance(group_spec, UniformTypeKVCacheSpecs):
                self._layer_specs.update(group_spec.kv_cache_specs)
            else:
                self._layer_specs.update(dict.fromkeys(group.layer_names, group_spec))
        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not isinstance(spec, FullAttentionSpec)
                for spec in self._layer_specs.values()
            )
        )

        # ---- Model state (derived from model config) ----
        mamba_ssm_size = (0, 0)
        # Conv state sub-projection decomposition (None when no Mamba).
        # The transfer requires DS (dim, state_len) conv layout so that
        # conv sub-projections are contiguous in memory.
        self._conv_decomp: MambaConvSplitInfo | None = None
        self._mamba_state_geometry: tuple[int, list[list[int]], list[str]] | None = None
        self._has_mamba = any(
            isinstance(spec, MambaSpec) for spec in self._layer_specs.values()
        )
        self._is_csa_linear = any(
            get_representative_spec_type(group.kv_cache_spec) is CircularBufferSpec
            for group in kv_cache_config.kv_cache_groups
        )
        self._ple_group_index: int | None = None
        if self._is_csa_linear:
            ple_groups = [
                (index, group)
                for index, group in enumerate(kv_cache_config.kv_cache_groups)
                if group.layer_names
                and all(
                    isinstance(spec, MambaSpec) and spec.tp_replicated
                    for spec in iter_layer_specs(group.kv_cache_spec)
                )
            ]
            if len(ple_groups) > 1 or any(
                len(group.layer_names) != 1 for _, group in ple_groups
            ):
                raise ValueError(
                    "CSA-linear NIXL requires at most one PLE cache owner."
                )
            self._ple_group_index = ple_groups[0][0] if ple_groups else None

        if self._has_mamba:
            assert self._is_hma_required
            from vllm.model_executor.layers.mamba.mamba_utils import (
                is_conv_state_dim_first,
            )

            assert is_conv_state_dim_first(), (
                "3-read Mamba conv transfer requires DS conv state layout. "
                "Set VLLM_SSM_CONV_STATE_LAYOUT=DS"
            )
            mamba_spec = next(
                spec
                for spec in self._layer_specs.values()
                if isinstance(spec, MambaSpec)
                and (not self._is_csa_linear or not spec.tp_replicated)
            )
            self._conv_decomp = derive_mamba_conv_split(
                mamba_spec,
                vllm_config.parallel_config.tensor_parallel_size,
            )
            mamba_ssm_size = self._conv_decomp.ssm_sizes
            self._mamba_state_geometry = (
                vllm_config.parallel_config.tensor_parallel_size,
                [list(shape) for shape in mamba_spec.shapes],
                [str(dtype) for dtype in mamba_spec.dtypes],
            )
        self._mamba_ssm_size = mamba_ssm_size

        # Agent.
        non_ucx_backends = [b for b in self.nixl_backends if b != "UCX"]
        # Configure NIXL num_threads to avoid UAR exhaustion on Mellanox NICs.
        # Each UCX thread allocates UARs (doorbell pages) via DevX, and
        # excessive NIXL UAR usage can exhaust NIC UAR space. This can cause
        # components like NVSHMEM (used by DeepEP kernels) to fail during RDMA
        # initialization with "mlx5dv_devx_alloc_uar" errors.
        # Ref: https://network.nvidia.com/files/doc-2020/ethernet-adapters-programming-manual.pdf#page=63
        num_threads = vllm_config.kv_transfer_config.get_from_extra_config(
            "num_threads", 4
        )
        # Multi-NIC nodes: UCX reads UCX_NET_DEVICES when the agent's UCX backend
        # is created, so pin each rank to the NICs local to its GPU here.
        self._select_ucx_net_devices(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "ucx_net_devices_by_gpu", None
            )
        )
        self._set_ucx_env_defaults()
        if nixl_agent_config is None:
            config = None
        else:
            # Enable telemetry by default for NIXL 0.7.1 and above.
            config = (
                nixl_agent_config(backends=self.nixl_backends, capture_telemetry=True)
                if len(non_ucx_backends) > 0
                else nixl_agent_config(num_threads=num_threads, capture_telemetry=True)
            )

        # Extra UCX backend init params, e.g. {"ucx_error_handling_mode": "none"}.
        params = self.kv_transfer_config.get_from_extra_config("ucx_backend_params", {})
        ucx_backend_params = {k: str(v) for k, v in params.items()}
        sleep_mode = vllm_config.model_config.enable_sleep_mode and config is not None
        # With UCX params, create every backend here, in the configured order.
        explicit_backends = (config is not None and not sleep_mode) and (
            bool(ucx_backend_params) and "UCX" in self.nixl_backends
        )
        if sleep_mode or explicit_backends:
            config = nixl_agent_config(backends=[], capture_telemetry=True)
        self.nixl_wrapper = nixl_wrapper_cls(str(uuid.uuid4()), config)
        # Early release (VLLM_NIXL_EARLY_RELEASE=1): a poller thread drains the
        # NIXL notifications off the step loop, so every agent call goes
        # through one lock (_SerializedNixl). The engine must run one worker
        # (the scheduler frees on one report), and P's sends are pull READs.
        self._early_release = (
            os.environ.get("VLLM_NIXL_EARLY_RELEASE", "0") == "1"
            and self._TRANSFER_MODE == "pull"
            and vllm_config.parallel_config.world_size == 1
        )
        self._early_poll_s = (
            float(os.environ.get("VLLM_NIXL_EARLY_RELEASE_POLL_MS", "10")) / 1e3
        )
        self._nixl_lock = threading.RLock()
        # Guards the send-side bookkeeping (_reqs_to_send, _reqs_to_process,
        # consumer counts) between the main thread and the poller.
        self._send_lock = threading.RLock()
        # Releases the scheduler did not accept (or could not be told about):
        # reported on the regular finished_sending path by the main thread.
        self._early_fallback: set[ReqId] = set()
        self._early_thread: threading.Thread | None = None
        self._early_stop = threading.Event()
        # Bench only (VLLM_NIXL_EMUL_PD=1): a prefill with no decode emulates
        # D's READ-done notifications. A send registered by start_load_kv gets
        # one notification at P finish + r, r ~ lognormal (median
        # VLLM_NIXL_EMUL_READ_MED_MS, sigma VLLM_NIXL_EMUL_READ_SIGMA) plus a
        # rare tail (VLLM_NIXL_EMUL_TAIL_P of U(0.4, 1.0) s), the measured
        # served finish -> read-done shape. Delivered through the same notif
        # path (step path or the early-release poller) as real ones.
        self._emul_pd = os.environ.get("VLLM_NIXL_EMUL_PD", "0") == "1"
        self._emul_heap: list[tuple[float, str]] = []
        self._emul_seen: set[ReqId] = set()
        self._emul_rng = np.random.default_rng(
            int(os.environ.get("VLLM_NIXL_EMUL_SEED", "0")) or None
        )
        self._emul_stats = [0, 0.0, 0.0, time.monotonic()]  # n, sum r, sum late
        if self._emul_pd:
            logger.warning(
                "NIXL EMULATED P/D reads (bench only): no decode reads these "
                "blocks; notifications are synthesized."
            )
        if self._early_release:
            self.nixl_wrapper = _SerializedNixl(self.nixl_wrapper, self._nixl_lock)
            logger.info(
                "NIXL early release ON: notifications polled every %.1f ms off "
                "the step loop; agent calls serialized.",
                self._early_poll_s * 1e3,
            )
        elif os.environ.get("VLLM_NIXL_EARLY_RELEASE", "0") == "1":
            logger.warning(
                "NIXL early release requested but OFF (transfer mode %s, engine "
                "world size %d; needs pull and 1).",
                self._TRANSFER_MODE,
                vllm_config.parallel_config.world_size,
            )
        if sleep_mode:
            # Keep slept pages unpinned, for this agent only; UCX_* env vars win.
            self.nixl_wrapper.create_backend(
                "UCX",
                {
                    "num_threads": str(num_threads),
                    "engine_config": "RCACHE_ENABLE=n,TLS=^cuda_ipc",
                    **ucx_backend_params,
                },
            )
        elif explicit_backends:
            for backend in self.nixl_backends:
                nixl_params: dict[str, str] = {}
                if backend == "UCX":
                    if not non_ucx_backends:
                        nixl_params["num_threads"] = str(num_threads)
                    nixl_params.update(ucx_backend_params)
                self.nixl_wrapper.create_backend(backend, nixl_params)
        # Map of engine_id -> {(pp_rank, tp_rank): agent_name, ...}.
        # non-PP remote uses pp_rank 0, i.e. (0, tp_rank).
        self._remote_agents: dict[EngineId, dict[tuple[int, int], str]] = defaultdict(
            dict
        )
        # Failed reads need a local metadata probe; invalid peers wait for drain.
        self._failed_remote_engines: set[EngineId] = set()
        self._invalid_remote_engines: set[EngineId] = set()
        # Invalid engine -> (backoff, earliest release time). Kept across release
        # so that repeat invalidations back off.
        self._invalid_engine_backoff: dict[EngineId, tuple[float, float]] = {}
        # Map of engine_id -> clock offset.
        self._engine_clock_offset: dict[EngineId, float] = {}
        # Successful handshakes per engine. A pull retry waits for a handshake
        # newer than the one whose endpoints failed (or for the release).
        self._engine_generation: dict[EngineId, int] = {}

        # Pull mode: cap on local kernel blocks per NIXL read. A larger read is
        # split into several transfers whose P-side notification is deferred
        # until all of them finish (0 = one transfer per remote rank).
        self._pull_max_blocks_per_xfer: int = int(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "pull_max_blocks_per_xfer", 0
            )
        )
        # Pull mode: re-post a request's reads once after its peer reported a
        # remote disconnect (re-handshaking first), instead of failing it and
        # recomputing the whole prompt on this instance. Reads then defer their
        # P-side notification until the request completes, so P keeps its blocks
        # (pinned by the posted reads, see _handle_lease_pins) until the retry
        # is done; the lease check still gates any read that ends late.
        self._pull_retry_disconnect: bool = self._TRANSFER_MODE == "pull"
        # A pending retry that cannot re-post within half the KV lease fails as
        # before (recompute or abort per kv_load_failure_policy).
        self._pull_retry_window_s: float = kv_lease_duration / 2
        # Decoder opt-in: pull at DCP interleave 1 from peers with half this
        # DCP size, partner ranks swapping half-blocks after the reads. Kept
        # raw so that a truthy non-boolean fails the startup checks.
        self._dcp_pair_exchange = vllm_config.kv_transfer_config.get_from_extra_config(
            "dcp_pair_exchange", False
        )
        if self._dcp_pair_exchange and self.kv_transfer_config.is_kv_producer:
            # Its scheduler ignores the flag too, so it emits no pair units.
            logger.warning(
                "NIXL dcp_pair_exchange is a decoder (kv_consumer) option: this "
                "%s instance ignores it and builds no pair exchanger.",
                self.kv_transfer_config.kv_role,
            )
            self._dcp_pair_exchange = False
        # Requests whose read failed with a remote disconnect (retry candidates)
        # -> the generation of the peer's handshake whose endpoints failed.
        self._disconnect_failed_reqs: dict[ReqId, int] = {}
        # Requests that already used their retry.
        self._pull_retry_attempted: set[ReqId] = set()
        # Request -> (scheduled at, engine generation at the failure).
        self._pull_retry_pending: dict[ReqId, tuple[float, int]] = {}
        # Logging only: retry counters, summarized every _PULL_RETRY_SUMMARY_S.
        self._pull_retry_stats = _PullRetryStats()
        self._pull_retry_summary_at = time.perf_counter()

        # Metadata.
        self.engine_id: EngineId = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.world_size = get_tensor_model_parallel_world_size()
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0

        # TP1 PCP+DCP owns distinct KV shards; replicated PCP uses rank zero.
        self.pcp_dcp_sharded = self.pcp_size > 1 and self.dcp_size > 1
        self.transfer_tp_size = (
            self.pcp_size if self.pcp_dcp_sharded else self.world_size
        )
        self.transfer_tp_rank = self.pcp_rank if self.pcp_dcp_sharded else self.tp_rank

        # MLA is either fully replicated or fully sharded across transfer ranks.
        self.dcp_rank = self.transfer_tp_rank % self.dcp_size

        self.num_blocks = kv_cache_config.num_blocks
        self.enable_permute_local_kv = False
        self.enable_heterogeneous_attn_post_process = False

        # KV Caches and nixl tracking data.
        self.device_type = current_platform.device_type
        self.kv_buffer_device: str = vllm_config.kv_transfer_config.kv_buffer_device
        if self.device_type not in _NIXL_SUPPORTED_DEVICE:
            raise RuntimeError(f"{self.device_type} is not supported.")
        elif self.kv_buffer_device not in _NIXL_SUPPORTED_DEVICE[self.device_type]:
            raise RuntimeError(
                f"{self.device_type} with {self.kv_buffer_device} kv_buffer "
                "is not supported."
            )
        self.device_kv_caches: dict[str, torch.Tensor] = {}
        # Group -> attention blocks a pull leaves unwritten (see page_zeroer),
        # gathered over one start_load_kv.
        self._unwritten_batch: dict[int, list[int]] = {}
        # Requests whose zeroing was queued in the current step.
        self._fresh_zeroed_reqs: set[str] = set()

        # cpu kv buffer for xfer
        # used when device memory can not be registered under nixl
        self.host_xfer_buffers: dict[str, torch.Tensor] = {}
        if self.device_type == "cpu":
            self.use_host_buffer = False
        else:
            self.use_host_buffer = self.kv_buffer_device == "cpu"

        # reserve different cores for start_load_kv() from model_forward()
        if self.device_type == "cpu":
            numa_core_list = current_platform.discover_numa_topology()
            # setup one last core in each numa for kv transfer.
            rsv_cores_for_kv = [
                max(each_numa_core_list) for each_numa_core_list in numa_core_list
            ]

            if rsv_cores_for_kv:
                if not hasattr(os, "sched_setaffinity"):
                    raise NotImplementedError(
                        "os.sched_setaffinity is not available on this platform"
                    )
                os.sched_setaffinity(0, rsv_cores_for_kv)

        # support for oot platform which can't register nixl memory
        # type based on kv_buffer_device
        nixl_memory_type = current_platform.get_nixl_memory_type()
        if nixl_memory_type is None:
            if self.kv_buffer_device in ["cuda", "xpu"]:
                nixl_memory_type = "VRAM"
            elif self.kv_buffer_device == "cpu":
                nixl_memory_type = "DRAM"
        if nixl_memory_type is None:
            raise RuntimeError(
                f"{self.device_type} with {self.kv_buffer_device} kv_buffer "
                "is not supported."
            )
        self.nixl_memory_type = nixl_memory_type

        # Note: host xfer buffer ops when use_host_buffer is True
        self.copy_blocks: CopyBlocksOp | None = None

        # Map of engine_id -> kv_caches_base_addr. For TP case, each local
        self.device_id: int = 0
        # Current rank may pull from multiple remote TP workers.
        # EngineId, dict[int, list[int]] -> engine_id, tp_rank, base_addr_for_layer
        self.kv_caches_base_addr = defaultdict[EngineId, dict[int, list[int]]](dict)

        # Number of NIXL regions. Currently one region per cache
        # (so 1 per layer for MLA, otherwise 2 per layer)
        self.num_regions = 0
        self.region_mem_types: list[str] = []
        self.region_group_ids: list[int] = []
        self._uses_region_group_mapping = False
        self.region_names: list[str] = []
        self.region_num_blocks: list[int] = []
        self._mixed_mem_types = False
        # True on TP ranks that share a HiSparse host pool with TP rank 0 and
        # leave its NIXL registration and DRAM reads to rank 0.
        self._skip_dram_xfer = False
        self._desc_is_dram_by_block_size: dict[int, np.ndarray] = {}
        self._desc_pos_by_block_size: dict[int, np.ndarray] = {}
        self._dram_src_handles_by_block_size: dict[int, int | None] = {}

        # PP>1 (push mode): this worker holds a contiguous layer slice and
        # transfers into the matching sub-range of a PP=1 remote's regions.
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self._remote_region_offset = 0
        if self.pp_size > 1:
            if self._is_hma_required and not self._supports_pp_hma:
                raise NotImplementedError(
                    "NixlConnector (pull) does not support pipeline_parallel_size "
                    "> 1 with hybrid KV cache layouts (HMA); use NixlPushConnector "
                    "for PP + HMA."
                )
            # PP push routes HMA (hybrid) attention layouts by layer name;
            # Mamba/SSM hybrids are not yet supported under PP.
            if self._has_mamba:
                raise NotImplementedError(
                    "NixlPushConnector does not support pipeline_parallel_size > 1 "
                    "with Mamba/SSM hybrid KV cache layouts yet."
                )
            # Decode-side PP is unsupported (completions counted per consumer rank).
            if vllm_config.kv_transfer_config.kv_role == "kv_consumer":
                raise NotImplementedError(
                    "NixlPushConnector consumer (decode) does not support "
                    "pipeline_parallel_size > 1."
                )
        # Keep heartbeat handshakes to a PP-sharded producer notif-only.
        self._hb_handshake_notif_only = False

        # nixl_prepped_dlist_handle.
        self.src_xfer_handles_by_block_size: dict[int, int] = {}
        # Local descriptor arrays per remote block size (block_size_ratio>1),
        # kept for building per-tp-ratio splits at the same granularity.
        self.src_blocks_data_by_block_size: dict[int, np.ndarray] = {}
        # Populated dynamically during handshake based on remote configuration.
        # Per-source split handles, keyed by (tp_ratio, remote_block_size).
        self.src_xfer_handles_by_tp_ratio: dict[tuple[int, int], list[int]] = {}
        self._dram_src_handles_by_tp_ratio: dict[tuple[int, int], list[int | None]] = {}
        # Remote engines whose blocks _split_remote_blocks cut into smaller
        # transfer units: engine_id -> (units per remote block, padded rows).
        self._remote_block_split = {}
        self._remote_region_split = {}
        self._remote_group_split = {}
        # Descriptors per block of each region for a remote engine, when some
        # region needs several (head-sharded draft pages cut into units), and
        # the local handles laid out the same way, by chunks.
        self._remote_region_chunks = {}
        self._chunked_src_handles: dict[tuple[int, ...], int] = {}
        # Map of engine_id -> {tp_rank: nixl_prepped_dlist_handle (int)}.
        self.dst_xfer_side_handles = defaultdict[EngineId, dict[int, int]](dict)
        # Sub-block peers (DCP pair mode, remote per-rank block = X x local):
        # their attention blocks are read as X sub-blocks each (see
        # _sub_block_remote_meta); the scheduler expands the block ids.
        self._sub_block_peers: dict[EngineId, SubBlockPeer] = {}
        # Local per-head dlists of the head-sharded draft regions, prepared at
        # the first sub-block peer's handshake, and their per-region offsets.
        self._draft_head_src_handles: list[int] = []
        self._draft_head_region_offsets: list[int] = []

        # Map of engine_id -> num_blocks. All ranks in the same deployment will
        # have the same number of blocks.
        self.dst_num_blocks: dict[EngineId, int] = {}
        self.dst_region_num_blocks: dict[EngineId, list[int]] = {}
        self.dst_region_group_ids: dict[EngineId, list[int]] = {}
        self.dst_uses_region_group_mapping: dict[EngineId, bool] = {}
        self.dst_region_mem_types: dict[EngineId, list[str]] = {}
        self._registered_descs: list[Any] = []
        self._kv_unregistered = False

        # In progress transfers.
        # [req_id -> list[handle]]
        self._recving_metadata: dict[ReqId, ReqMeta] = {}
        self._recving_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        # [req_id -> [first start, last end]] of its done transfers (NIXL
        # telemetry clock, us), for the request-level transfer time stat.
        self._xfer_span_us: dict[ReqId, list[float]] = {}
        # Track the expiration time of requests that are waiting to be sent.
        self._reqs_to_send: dict[ReqId, float] = {}
        # Replicated-KV PCP ranks > 0 never transfer; requests they are asked
        # to send are reported finished immediately (see get_finished).
        self._replicated_pcp_done_sending: set[ReqId] = set()
        # Set of requests that have been part of a batch, regardless of status.
        self._reqs_to_process: set[ReqId] = set()

        # Invalid blocks from failed NIXL operations (thread-safe queue of block ids)
        self._invalid_block_ids: queue.Queue[set[int]] = queue.Queue()
        # requests that skipped transfer (handshake or transfer failures)
        # Uses Queue for thread-safe cross-thread coordination with the
        # background handshake thread, matching the _ready_requests pattern.
        self._failed_recv_reqs: queue.Queue[ReqId] = queue.Queue()
        self._recv_failures: set[ReqId] = set()
        self._pending_recv_notifs: dict[ReqId, list[tuple[str, bytes]]] = {}
        # P->D pull lease check (see _gate_on_remote_lease).
        self._lease_check_enabled = bool(
            self.kv_transfer_config.get_from_extra_config("kv_lease_check", True)
        )
        self._lease_check_timeout_s = float(
            self.kv_transfer_config.get_from_extra_config(
                "kv_lease_check_timeout_s", 30.0
            )
        )
        self._lease_checks: dict[ReqId, tuple[Future[bool], float]] = {}
        self._lease_check_executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="vllm-nixl-lease-check"
        )
        # P side: how long a pull pin keeps a lease without D's notification.
        self._lease_pin_s = float(
            self.kv_transfer_config.get_from_extra_config("kv_lease_pin_s", 600.0)
        )

        # Handshake metadata of this worker for NIXL transfers.
        self.xfer_handshake_metadata: NixlHandshakePayload | None = None
        # Background thread for initializing new NIXL handshakes.
        self._handshake_initiation_executor = ThreadPoolExecutor(
            # NIXL is not guaranteed to be thread-safe, limit 1 worker.
            max_workers=1,
            thread_name_prefix="vllm-nixl-handshake-initiator",
        )
        self._ready_requests = queue.Queue[tuple[ReqId, ReqMeta]]()
        self._handshake_futures: dict[
            EngineId, Future[tuple[dict[tuple[int, int], str], float]]
        ] = {}
        # Protects _handshake_futures and _remote_agents.
        self._handshake_lock = threading.RLock()

        # TTL-based eviction of stale remote engine state.
        self._engine_last_active: dict[EngineId, float] = {}
        self._engine_ttl: float = vllm_config.kv_transfer_config.get_from_extra_config(
            "engine_ttl", 3600.0
        )
        # Map of pull peer (host, port) -> engine_id currently serving it.
        self._engine_by_address: dict[tuple[str, int], EngineId] = {}

        self.model_config = vllm_config.model_config

        self.use_mla = self.model_config.use_mla

        # Get the attention backend from the first layer
        # NOTE (NickLucche) models with multiple backends are not supported yet
        self.attn_backends = get_current_attn_backends(vllm_config)
        self.backend_name = self.attn_backends[0].get_name()

        self.kv_cache_layout = (
            vllm_config.cache_config.get_resolved_kv_cache_layout().name
        )
        self.host_buffer_kv_cache_layout = self.kv_cache_layout
        logger.info(
            "Detected attention backend(s) %s",
            [backend.get_name() for backend in self.attn_backends],
        )
        logger.info("Detected kv cache layout %s", self.kv_cache_layout)

        # lazy initialized in register_kv_caches
        self.compat_hash: str | None = None
        self.transfer_topo: TransferTopology | None = None

        # With heterogeneous TP (or DCP), P must wait for all assigned D
        # workers to finish reading before safely freeing the blocks.
        self.consumer_notification_counts_by_req = defaultdict[ReqId, int](int)
        self.expected_consumer_notifications_by_req: dict[ReqId, int] = {}
        self.xfer_stats = NixlKVConnectorStats()

        self._physical_blocks_per_logical_kv_block = 1
        self._sync_block_size_with_kernel()

        # Unwrap UniformTypeKVCacheSpecs to get the representative spec type
        self._group_spec_types = tuple(
            get_representative_spec_type(g.kv_cache_spec)
            for g in self.kv_cache_config.transfer_groups
        )
        # Per-region MLA flag, 1:1 with block_len_per_layer. True -> REPLICATE
        # (MLA), False -> SPLIT (head-sharded full-attn). Mixed only for models
        # combining both (e.g. GQA main + MLA Eagle-3 draft).
        self._region_is_mla = list[bool]()
        # Per region, whether DCP shards its token positions (advertised).
        self._region_dcp_sharded = list[bool]()
        self._head_sharded_draft_regions = set[int]()
        # Transfer groups holding only head-sharded draft regions.
        self._head_sharded_draft_groups = set[int]()
        self._ssm_region_indices = list[int]()
        # Per transfer group, the regions holding its layers (None: all). Tracked
        # explicitly because aliased layers share a region keyed by address, so
        # e.g. a scratch page lands in the region of the page it overlays.
        self._group_region_indices = list[list[int] | None]()
        self._ple_region_index: int | None = None
        # Page length of the PLE short-conv state; its region may be shared with
        # pages of a different (smaller) size, so it cannot use the region's.
        self._ple_block_len: int | None = None

        # Enable different block lengths for different layers *only* when MLA is used.
        # This is not used for SSM layers, which use the counterpart `mamba_ssm_size`.
        self.block_len_per_layer = list[int]()

        # Per-region block stride in bytes. Taken from the registered tensor's
        # stride(0) so it stays correct under layouts that interleave layers
        # within a block (BLHNC/BHLNC), where stride > block_len.
        self.block_stride_per_layer = list[int]()

        # Block-outermost layouts (BLHNC/BHLNC) pack every layer's page into one
        # block row of a shared allocation.
        self._has_packed_cache = KVCacheLayout[self.kv_cache_layout].is_block_outermost
        # Region layer membership is populated for HMA and packed layouts.
        self.region_members = []
        self._packed_member_layouts: dict[str, tuple[int, int]] = {}
        # Local layer order, set by ``_set_region_layers`` only when
        # routing by layer name. Empty means region-index routing.
        self._transfer_layer_names = tuple[str, ...]()
        self._transfer_layer_region_indices = tuple[int, ...]()
        self._transfer_layer_group_ids = tuple[int, ...]()
        # Per-engine TP mappings. Generated during handshake.
        self.tp_mappings: dict[EngineId, TPMapping] = {}
        # GQA draft under an MLA target: its SPLIT regions use a draft TP mapping.
        self._head_sharded_draft_kv_heads = self._resolve_head_sharded_draft_kv_heads()
        self.draft_tp_mappings: dict[EngineId, TPMapping] = {}

        self.enforce_compat_hash = self.kv_transfer_config.get_from_extra_config(
            "enforce_handshake_compat", True
        )
        if self._dcp_pair_exchange:
            self._validate_dcp_pair_exchange_config()

    def _validate_dcp_pair_exchange_config(self) -> None:
        """Startup checks for the decoder side of the DCP pair exchange."""
        interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        problems = []
        if self._dcp_pair_exchange is not True:
            problems.append(
                f"the flag must be a JSON boolean, got {self._dcp_pair_exchange!r}"
            )
        if interleave != 1:
            problems.append(
                f"cp_kv_cache_interleave_size is {interleave}; pass "
                "--cp-kv-cache-interleave-size 1 explicitly"
            )
        if (self.dcp_size, self.pcp_size, self.pp_size) != (self.world_size, 1, 1):
            problems.append(
                f"DCP must equal TP with PCP 1 and PP 1 (TP {self.world_size}, "
                f"DCP {self.dcp_size}, PCP {self.pcp_size}, PP {self.pp_size})"
            )
        if not self.vllm_config.use_v2_model_runner:
            problems.append("the V2 model runner is required")
        if self._TRANSFER_MODE != "pull":
            problems.append("NixlPullConnector is required")
        if self.use_host_buffer or self.vllm_config.model_config.enable_sleep_mode:
            problems.append("host transfer buffers and sleep mode are unsupported")
        if self._physical_blocks_per_logical_kv_block != 1:
            problems.append(
                "the kernel block must equal the KV cache block ("
                f"{self._physical_blocks_per_logical_kv_block} kernel blocks per block)"
            )
        config = self.kv_cache_config
        if config.transfer_group_ids != tuple(range(len(config.kv_cache_groups))):
            problems.append("every KV cache group must be a transfer group")
        # A head-sharded draft at DCP 1 holds every token on every rank: it is
        # pulled whole from the rank owning its heads, not pair-exchanged.
        replicated = [
            name
            for name, spec in self._layer_specs.items()
            if isinstance(spec, AttentionSpec)
            and not spec.dcp_sharded
            and not self._is_dcp_replicated_draft_layer(name, spec)
        ]
        if replicated:
            problems.append(
                "every attention layer but a head-sharded draft's must be "
                f"DCP-sharded ({len(replicated)} are not, e.g. {replicated[0]})"
            )
        if problems:
            raise ValueError("NIXL dcp_pair_exchange: " + "; ".join(problems) + ".")

    def _validate_remote_parallel_config(
        self, agent_metadata: NixlAgentMetadata
    ) -> None:
        local_pcp_size = self.pcp_size
        local_dcp_size = self.dcp_size
        remote_pcp_size = agent_metadata.pcp_size
        remote_dcp_size = agent_metadata.dcp_size
        if remote_pcp_size > 1 and remote_dcp_size not in (1, remote_pcp_size):
            raise NotImplementedError(
                "Remote NixlConnector PCP+DCP does not span the full PCP group. "
                f"Remote PCP/DCP={remote_pcp_size}/{remote_dcp_size}."
            )
        if (local_pcp_size > 1 and local_dcp_size == 1 and remote_dcp_size > 1) or (
            remote_pcp_size > 1 and remote_dcp_size == 1 and local_dcp_size > 1
        ):
            raise NotImplementedError(
                "Replicated PCP cannot be paired with a DCP-sharded NIXL peer. "
                f"Local PCP/DCP={local_pcp_size}/{local_dcp_size}; "
                f"remote PCP/DCP={remote_pcp_size}/{remote_dcp_size}."
            )
        # A side with DCP 1 never resolves its interleave, nor depends on it.
        local_interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        remote_interleave = agent_metadata.cp_kv_cache_interleave_size
        if (
            local_dcp_size > 1
            and remote_dcp_size > 1
            and remote_interleave != local_interleave
        ):
            raise NixlPeerConfigMismatch(
                "NIXL DCP peers must use the same cp_kv_cache_interleave_size, "
                "as it determines how tokens are laid out in transferred blocks. "
                f"Local: DCP {local_dcp_size}, interleave {local_interleave}; "
                f"remote engine {agent_metadata.engine_id}: DCP {remote_dcp_size}, "
                f"interleave {_describe_interleave(remote_interleave)}. Set the "
                "same --cp-kv-cache-interleave-size on both instances."
            )

    def _sync_block_size_with_kernel(self) -> None:
        backends, specs = get_current_attn_backends_and_specs(
            self.vllm_config, self.kv_cache_config, self.attn_backends
        )
        kernel_block_size = select_common_block_size(self.block_size, backends, specs)
        # Number of blocks not accounting for kernel block mismatches
        self._logical_num_blocks = self.num_blocks
        if self.block_size != kernel_block_size:
            logger.info_once(
                "User-specified logical block size (%s) does not match"
                " physical kernel block size (%s). Using the latter.",
                self.block_size,
                kernel_block_size,
            )
            assert self.block_size > kernel_block_size
            self._physical_blocks_per_logical_kv_block = (
                self.block_size // kernel_block_size
            )
            self.block_size = kernel_block_size
            self.num_blocks *= self._physical_blocks_per_logical_kv_block

    def _validate_csa_linear_tp_layout(self, remote_tp_size: int) -> None:
        """Reject P/D pairs whose main-KV pages have different head layouts.

        A rank at TP < total KV heads holds several heads per page, while a
        rank at TP >= total KV heads holds exactly one (replicated beyond
        that). CSA-linear pages are shared tensors that transfer as whole
        block units, so endpoints on opposite sides of that boundary lay
        them out differently and cannot exchange them.
        """
        assert self.transfer_topo is not None
        total_kv_heads = self.transfer_topo.total_num_kv_heads
        if (self.world_size < total_kv_heads) != (remote_tp_size < total_kv_heads):
            raise ValueError(
                "CSA-linear NIXL requires both endpoints on the same side of "
                f"the KV-head sharding boundary ({total_kv_heads} KV heads): "
                f"got local TP {self.world_size}, remote TP {remote_tp_size}."
            )

    def _nixl_handshake(
        self,
        host: str,
        port: int,
        remote_tp_size: int,
        expected_engine_id: str,
        remote_dcp_size: int = 1,
        remote_pp_size: int = 1,
        notif_agents_only: bool = False,
    ) -> tuple[dict[tuple[int, int], str], float]:
        """Do a NIXL handshake with a remote instance."""
        if self._is_csa_linear:
            self._validate_csa_linear_tp_layout(remote_tp_size)

        # the first time we connect to a remote agent.
        # be careful, the handshake happens in a background thread.
        # it does not have an active cuda context until any cuda runtime
        # call is made. when UCX fails to find a valid cuda context, it will
        # disable any cuda ipc communication, essentially disabling any NVLink
        # communication.
        # when we are using device buffers, we need to set the device
        # explicitly to make sure the handshake background thread has a valid
        # cuda context.
        if not self.use_host_buffer:
            current_platform.set_device(self.device_id)

        # When target instance TP > local TP, we need to perform multiple
        # handshakes. Do it in a single background job for simplicity.
        # Regardless, only handshake with the remote TP rank(s) that current
        # local rank will read from. Note that With homogeneous TP,
        # this happens to be the same single rank_i.
        assert self.transfer_topo is not None
        p_remote_ranks = self.transfer_topo.handshake_target_ranks(
            remote_tp_size, remote_dcp_size
        )
        if self._head_sharded_draft_regions and self._head_sharded_draft_groups:
            # A head-sharded draft reads from its heads' owners, whatever the
            # target's DCP sources.
            assert self._head_sharded_draft_kv_heads is not None
            p_remote_ranks = sorted(
                set(p_remote_ranks)
                | set(
                    head_sharded_source_ranks(
                        self.transfer_topo,
                        remote_tp_size,
                        self._head_sharded_draft_kv_heads,
                    )
                )
            )
        remote_rank_to_agent_name: dict[tuple[int, int], str] = {}
        path = make_zmq_path("tcp", host, port)
        # Clock offset to the peer, estimated from the handshake round-trip.
        # Keep the lowest-RTT sample: hop cost is ~uniform across ranks, so a
        # higher RTT is just noise that skews the midpoint estimate.
        best_rtt = float("inf")
        best_offset: float | None = None

        with zmq_ctx(zmq.REQ, path) as sock:
            for remote_pp_rank, remote_rank in itertools.product(
                range(remote_pp_size), p_remote_ranks
            ):
                logger.debug(
                    "Querying metadata on path: %s at remote pp rank %s, tp rank %s",
                    path,
                    remote_pp_rank,
                    remote_rank,
                )

                # Send query for the request.
                msg = msgspec.msgpack.encode(
                    (GET_META_MSG, remote_pp_rank, remote_rank)
                )
                # Set receive timeout to 5 seconds to avoid hanging on dead server
                sock.setsockopt(zmq.RCVTIMEO, 5000)  # milliseconds
                start_time = time.perf_counter()
                sock.send(msg)
                reply_parts = sock.recv_multipart()
                recv_time = time.perf_counter()
                assert len(reply_parts) == 2
                handshake_bytes = reply_parts[0]

                remote_perf = msgspec.msgpack.decode(reply_parts[1])
                rtt = recv_time - start_time
                if rtt < best_rtt:
                    best_rtt = rtt
                    best_offset = remote_perf - (start_time + recv_time) / 2

                # Decode handshake payload to get compatibility hash
                handshake_decoder = msgspec.msgpack.Decoder(NixlHandshakePayload)
                try:
                    handshake_payload = handshake_decoder.decode(handshake_bytes)
                except (msgspec.DecodeError, msgspec.ValidationError) as e:
                    raise RuntimeError(
                        f"Failed to decode NixlHandshakePayload. This likely indicates "
                        f"an incompatibility between connector version. Error: {e}"
                    ) from e

                got_metadata_time = time.perf_counter()
                logger.debug(
                    "NIXL handshake: get metadata took: %s",
                    got_metadata_time - start_time,
                )

                # Check compatibility hash BEFORE decoding agent metadata
                assert self.compat_hash is not None
                if (
                    self.enforce_compat_hash
                    and handshake_payload.compatibility_hash != self.compat_hash
                ):
                    raise RuntimeError(
                        f"NIXL compatibility hash mismatch. "
                        f"Local: {self.compat_hash}, "
                        f"Remote: {handshake_payload.compatibility_hash}. "
                        f"Prefill and decode instances have incompatible "
                        f"configurations. This may be due to: different vLLM versions,"
                        f" models, dtypes, KV cache layouts, attention backends, etc. "
                        f"Both instances must use identical configurations."
                        f"Disable this check using "
                        f'--kv-transfer-config \'{{"kv_connector_extra_config": '
                        f'{{"enforce_handshake_compat": false}}}}\''
                    )

                logger.info(
                    "NIXL compatibility check passed (hash: %s)",
                    handshake_payload.compatibility_hash,
                )

                # Decode agent metadata
                metadata_decoder = msgspec.msgpack.Decoder(NixlAgentMetadata)
                try:
                    metadata = metadata_decoder.decode(
                        handshake_payload.agent_metadata_bytes
                    )
                except (msgspec.DecodeError, msgspec.ValidationError) as e:
                    # This should not happen if hash matched
                    raise RuntimeError(
                        f"Failed to decode NixlAgentMetadata. Error: {e}"
                    ) from e

                self._validate_remote_parallel_config(metadata)

                # Ensure engine id matches.
                if metadata.engine_id != expected_engine_id:
                    raise RuntimeError(
                        f"Remote NIXL agent engine ID mismatch. "
                        f"Expected {expected_engine_id},"
                        f"received {metadata.engine_id}."
                    )

                # Register Remote agent.
                if notif_agents_only:
                    remote_agent_name = self._add_notif_only_remote_agent(
                        metadata, remote_tp_size, metadata.dcp_size
                    )
                else:
                    remote_agent_name = self.add_remote_agent(
                        metadata, remote_rank, remote_tp_size, metadata.dcp_size
                    )
                setup_agent_time = time.perf_counter()
                logger.debug(
                    "NIXL handshake: add agent took: %s (notif_agents_only=%s)",
                    setup_agent_time - got_metadata_time,
                    notif_agents_only,
                )
                remote_ranks = (remote_pp_rank, remote_rank)
                remote_rank_to_agent_name[remote_ranks] = remote_agent_name

        assert best_offset is not None
        return remote_rank_to_agent_name, best_offset

    def _add_notif_only_remote_agent(
        self, metadata: NixlAgentMetadata, remote_tp_size: int, remote_dcp_size: int = 1
    ) -> str:
        """Load a remote agent for notifs only on the push-mode decode side.

        Skips descriptor setup but records engine info for block accounting.
        """
        assert self.transfer_topo is not None
        self.transfer_topo.register_remote_engine(
            metadata.engine_id,
            EngineTransferInfo(
                remote_tp_size=remote_tp_size,
                remote_block_size=metadata.block_size,
                remote_block_len=metadata.block_lens[0],
                remote_physical_blocks_per_logical=(
                    metadata.physical_blocks_per_logical_kv_block
                ),
                remote_dcp_size=remote_dcp_size,
            ),
        )
        return self.nixl_wrapper.add_remote_agent(metadata.agent_metadata)

    def initialize_host_xfer_buffer(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Initialize transfer buffer in CPU mem for accelerators
        NOT directly supported by NIXL (e.g., tpu)
        """
        xfer_buffers: dict[str, torch.Tensor] = {}
        try:
            for layer_name, kv_cache in kv_caches.items():
                kv_shape = kv_cache.shape
                kv_dtype = kv_cache.dtype
                permute_shape = False
                inv_order = (0, 2, 1, 3)
                if not self.use_mla:
                    assert kv_cache.ndim == 4

                    if self.kv_cache_layout == "LBNHC":
                        if self.kv_transfer_config.enable_permute_local_kv:
                            logger.info_once(
                                "'enable_permute_local_kv' flag is enabled while "
                                "device KV Layout is LBNHC. Init host buffer with"
                                " LBHNC to better support Decode/Prefill TP_ratio > 1."
                            )
                            # Since LBNHC will not support Decode/Prefill TP_ratio > 1,
                            # we can leverage host_buffer for permute.
                            self.host_buffer_kv_cache_layout = "LBHNC"
                        else:
                            # Packed KV layout is logical (B, H, N, 2*D). Allocate
                            # (B, N, H, 2*D) and view it as logical (B, H, N, 2*D)
                            # so raw NIXL transfers see NHD physical strides.
                            kv_shape = tuple(kv_shape[i] for i in inv_order)
                            permute_shape = True

                xfer_buffers[layer_name] = torch.empty(
                    kv_shape, dtype=kv_dtype, device="cpu"
                )
                if permute_shape:
                    xfer_buffers[layer_name] = xfer_buffers[layer_name].permute(
                        inv_order
                    )
        except MemoryError as e:
            logger.error("NIXLConnectorWorker gets %s.", e)
            raise

        self.host_xfer_buffers = xfer_buffers

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp):
        """Assign copy (d2h, h2d) operations when host buffer is used."""
        # Set a no-op if the host buffer is not cpu.
        if self.kv_buffer_device != "cpu":
            return
        # Set a no-op if self.device_type is 'cpu'.
        if self.device_type == "cpu":
            return
        assert self.use_host_buffer
        self.copy_blocks = copy_operation

    def _log_failure(
        self,
        failure_type: str,
        req_id: str | None,
        msg: str = "",
        error: BaseException | None = None,
        meta: ReqMeta | None = None,
        **extra_context,
    ):
        """Log transfer failure with structured context for easier debugging."""
        context: dict[str, Any] = {
            "failure_type": failure_type,
            "request_id": req_id,
            "engine_id": self.engine_id,
        }
        if meta is None and req_id is not None:
            # Try to get metadata from in progress transfers when not provided
            meta = self._recving_metadata.get(req_id)

        if meta and meta.remote:
            context.update(
                {
                    "remote_engine_id": meta.remote.engine_id,
                    "remote_request_id": meta.remote.request_id,
                    "remote_host": meta.remote.host,
                    "remote_port": meta.remote.port,
                    "num_local_blocks": sum(
                        len(group) for group in meta.local_block_ids
                    ),
                    "num_remote_blocks": sum(
                        len(group) for group in meta.remote.block_ids
                    ),
                    "local_block_ids_sample": meta.local_block_ids[0][:10]
                    if meta.local_block_ids
                    else [],
                }
            )

        context.update(extra_context)
        if msg:
            failure_type = f"{failure_type}. {msg}"

        logger.error(
            "NIXL transfer failure: %s | Context: %s",
            failure_type,
            context,
            exc_info=error is not None,
            stacklevel=2,
        )

    def _ensure_handshake(
        self,
        engine_id: EngineId,
        host: str,
        port: int,
        tp_size: int,
        dcp_size: int = 1,
        pp_size: int = 1,
        notif_agents_only: bool = False,
    ) -> Future[tuple[dict[tuple[int, int], str], float]] | None:
        """Ensure a handshake is in-flight (or already done) for *engine_id*.

        Returns the ``Future`` if a handshake is pending (or was just
        started), or ``None`` if the handshake already completed
        successfully.  Callers can attach per-request callbacks to the
        returned future.
        Failures to handshake are logged and the request is marked as failed.
        """
        self._evict_stale_engines()
        with self._handshake_lock:
            if engine_id in self._remote_agents:
                return None
            fut = self._handshake_futures.get(engine_id)
            if fut is not None:
                return fut
            fut = self._handshake_initiation_executor.submit(
                self._nixl_handshake,
                host,
                port,
                tp_size,
                engine_id,
                dcp_size,
                pp_size,
                notif_agents_only,
            )
            self._handshake_futures[engine_id] = fut

            def done_callback(
                f: Future[tuple[dict[tuple[int, int], str], float]],
                eid=engine_id,
            ):
                with self._handshake_lock:
                    del self._handshake_futures[eid]
                    try:
                        remote_agents, clock_offset = f.result()
                        self._remote_agents[eid] = remote_agents
                        if self._pull_retry_disconnect:
                            self._engine_generation[eid] = (
                                self._engine_generation.get(eid, 0) + 1
                            )
                        self._engine_clock_offset[eid] = clock_offset
                        self._engine_last_active[eid] = time.perf_counter()
                        self._track_remote_engine_replacement(eid, host, port)
                    except Exception as e:
                        if (
                            isinstance(e, NixlPeerConfigMismatch)
                            and self._peer_config_mismatch is None
                        ):
                            self._peer_config_mismatch = e
                        self._log_failure(
                            failure_type="handshake_setup_failed",
                            req_id=None,
                            error=e,
                            remote_engine_id=eid,
                        )
                        # Count once per handshake, regardless of waiting requests.
                        self.xfer_stats.record_failed_handshake()

            fut.add_done_callback(done_callback)
            return fut

    def _background_nixl_handshake(
        self, req_id: str, remote_engine_id: EngineId, meta: ReqMeta
    ):
        # Do NIXL handshake in background and add to _ready_requests when done.
        assert meta.remote is not None
        fut = self._ensure_handshake(
            remote_engine_id,
            meta.remote.host,
            meta.remote.port,
            meta.tp_size,
            meta.dcp_size,
            meta.pp_size,
        )
        if fut is None:
            # Already handshaked — only happens if caller does not pre-check.
            self._ready_requests.put((req_id, meta))
            return

        # Check handshake success before proceeding with request.
        def request_ready(f: Future[Any], entry=(req_id, meta)):
            try:
                f.result()
                self._ready_requests.put(entry)
            except NixlPeerConfigMismatch:
                # _ensure_handshake's callback records it (possibly after this
                # one runs); the main thread raises it instead of recomputing.
                pass
            except Exception as e:
                self._log_failure(
                    failure_type="handshake_failed",
                    req_id=req_id,
                    error=e,
                    meta=meta,
                )
                self._failed_recv_reqs.put(req_id)

        fut.add_done_callback(request_ready)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """Register the KV Cache data in nixl."""
        use_layer_name_routing = self._requires_layer_name_routing()
        route_packed_layers = self._has_packed_cache and use_layer_name_routing
        self.transfer_topo = TransferTopology(
            tp_rank=self.transfer_tp_rank,
            tp_size=self.transfer_tp_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=self.use_mla,
            total_num_kv_heads=1
            if self.use_mla
            else self.model_config.get_total_num_kv_heads(),
            attn_backends=self.attn_backends,
            dcp_size=self.dcp_size,
            # SSM States come in tuples (ssm, conv)
            tensor_shape=next(iter(kv_caches.values())).shape
            if not self._has_mamba
            else None,
            is_mamba=self._has_mamba,
        )
        backend_name = self.backend_name
        if self._supports_pp_hma and self._has_packed_cache:
            # PP can reorder the same backends across stages of a packed model.
            backend_name = ",".join(
                sorted({backend.get_name() for backend in self.attn_backends})
            )
        self.compat_hash = compute_nixl_compatibility_hash(
            self.vllm_config,
            backend_name,
            transfer_mode=self._TRANSFER_MODE,
        )

        if self._is_csa_linear and self.use_host_buffer:
            raise NotImplementedError(
                "NIXL host staging does not preserve CSA-linear shared tensors."
            )
        if self.use_host_buffer and any(
            group.blocks_per_pool_block > 1
            for group in self.kv_cache_config.transfer_groups
        ):
            # Host staging copies every block ID through every layer, so block
            # IDs must be unique across groups, which slot IDs are not.
            raise NotImplementedError(
                "NIXL host staging does not support KV cache groups packed as "
                "slots of the pool blocks."
            )

        if self.use_host_buffer:
            self.initialize_host_xfer_buffer(kv_caches=kv_caches)
            assert len(self.host_xfer_buffers) == len(kv_caches), (
                f"host_buffer: {len(self.host_xfer_buffers)}, "
                f"kv_caches: {len(kv_caches)}"
            )
            xfer_buffers = self.host_xfer_buffers
        else:
            xfer_buffers = kv_caches
            assert not self.host_xfer_buffers, (
                "host_xfer_buffer should not be initialized when "
                f"kv_buffer_device is {self.kv_buffer_device}"
            )

        logger.info(
            "Registering KV_Caches. use_mla: %s, kv_buffer_device: %s, "
            "use_host_buffer: %s",
            self.use_mla,
            self.kv_buffer_device,
            self.use_host_buffer,
        )

        registration_ranges: dict[tuple[int, str], tuple[int, int, int]] = {}
        region_mem_types: list[str] = []
        region_dcp_sharded: list[bool] = []
        seen_base_addresses: list[int] = []
        seen_region_keys: list[tuple[int, int, int]] = []
        # Per region, the blocks of its group one pool block holds.
        region_blocks_per_pool_block: list[int] = []
        self._ssm_region_indices = []
        region_groups: list[set[int]] = []
        self._ple_block_len = None
        self._ple_region_index = None

        # A shared packed row may transfer whole only if every page in it is
        # replicated across TP ranks: MLA without SSM state. Head-sharded
        # attention or SSM state (e.g. Qwen3.8-Flash-Next) must stay split.
        packed_storage = (
            _share_storage_and_block_stride(list(xfer_buffers.values()))
            and self.use_mla
            and not self._has_mamba
        )
        if route_packed_layers and any(
            not isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
            for spec in self._layer_specs.values()
        ):
            raise NotImplementedError("PP push with packed KV caches requires MLA")

        track_region_layers = self._tracks_region_layers()
        region_layers: list[list[str]] = []
        packed_member_layouts: dict[str, tuple[int, int]] = {}

        # K and V are packed into the content dim, so each attention layer is a
        # single NIXL region whose block transfers as one unit. Mamba layers instead
        # register separate conv/ssm sub-regions (see `_build_mamba_local`).
        # P and D may allocate equivalent transferable layers in different
        # cache-group orders. Keep their region lists aligned without putting
        # layers.10 before layers.2, which would break PP region slicing.
        layer_names = (
            xfer_buffers
            if self._is_csa_linear
            else sorted(
                xfer_buffers,
                key=_region_sort_key,
            )
        )
        for layer_name in layer_names:
            cache = xfer_buffers[layer_name]
            # NOTE (NickLucche) Hybrid SSM mamba/FA physical page_size may differ when
            # kernel requires a specific block size. This leads to SSM and FA layers
            # having different num_blocks.
            # `_physical_blocks_per_logical_kv_block` ratio is used to adjust for this.
            layer_spec = self._layer_specs.get(layer_name)
            if layer_spec is None:
                logger.debug(
                    "Skipping layer %s as no KVCache spec is present. "
                    "This is likely because the layer is sharing its KV cache",
                    layer_name,
                )
                continue
            group_index = self.kv_cache_config.transfer_group_index_by_layer[layer_name]
            # `layer_spec.page_size_bytes` only accounts for logical page_size, that is
            # the page_size assuming constant `self._logical_num_blocks`.
            physical_page_size = (
                layer_spec.page_size_bytes
                if isinstance(layer_spec, MambaSpec)
                else layer_spec.page_size_bytes
                // self._physical_blocks_per_logical_kv_block
            )
            group = self.kv_cache_config.transfer_groups[group_index]
            if group.host_resident:
                logical_num_blocks = self.kv_cache_config.hisparse_host_num_blocks
                assert logical_num_blocks is not None
            else:
                # A group packed as slots of the pool blocks has as many blocks
                # as slots, its block IDs being slot IDs (KVCacheTensor.num_blocks).
                logical_num_blocks = (
                    self.kv_cache_config.num_blocks * group.blocks_per_pool_block
                )
            group_id = group_index
            num_blocks = (
                logical_num_blocks
                if isinstance(layer_spec, MambaSpec)
                else logical_num_blocks * self._physical_blocks_per_logical_kv_block
            )
            is_mla_region = isinstance(
                layer_spec, (MLAAttentionSpec, SlidingWindowMLASpec)
            )
            logger.debug(
                "Registering layer %s with cache shape: %s", layer_name, cache.shape
            )
            storage = cache.untyped_storage()
            storage_addr = storage.data_ptr()
            is_host_resident = group.host_resident
            if cache.device.type == "cpu":
                mem_type = "DRAM"
                region_device_id = 0
            else:
                mem_type = self.nixl_memory_type
                region_device_id = max(cache.get_device(), 0)
                self.device_id = region_device_id
            if is_host_resident:
                registration_base = cache.data_ptr()
                registration_len = cache.nbytes
            else:
                registration_base = storage_addr
                registration_len = storage.nbytes()
            storage_key = (registration_base, mem_type)
            if storage_key not in registration_ranges:
                registration_ranges[storage_key] = (
                    registration_base,
                    registration_base + registration_len,
                    region_device_id,
                )

            if isinstance(layer_spec, MambaSpec):
                physical_ratio = self._physical_blocks_per_logical_kv_block
                block_len = physical_page_size // physical_ratio
                block_stride = physical_page_size
                if self._has_packed_cache and cache.ndim != 1:
                    # Packed blocks hold several layers' pages, so state views
                    # advance by the packed block stride.
                    block_stride = cache.stride(0) * cache.element_size()
                assert block_stride % physical_ratio == 0
                region_specs = [
                    (cache.data_ptr(), block_len, block_stride // physical_ratio)
                ]
            else:
                if cache.ndim == 1:
                    # Flat byte view: HMA tensors shared between layer types carry
                    # no block dimension, so stride(0) is 1 byte. Blocks abut, so
                    # the stride is the page size.
                    block_stride = physical_page_size
                else:
                    block_stride = cache.stride(0) * cache.element_size()
                # A connector that registers the backing as one memory region
                # may need its length rounded up to a page boundary. Such a tail
                # is shorter than one block, so it cannot make the storage
                # segmented.
                storage_is_block_major = (
                    0 <= registration_len - num_blocks * block_stride < block_stride
                )
                # A view with a contiguous page can own a strided region even
                # when sibling layers share the same backing allocation.
                page_contiguous = (
                    cache.ndim > 1
                    and cache[0].is_contiguous()
                    and cache[0].nbytes == physical_page_size
                )
                # Block-outermost MLA: one block row holds every layer's page.
                packed_mla = (
                    self._has_packed_cache
                    and not self._has_mamba
                    and packed_storage
                    and storage_is_block_major
                    and is_mla_region
                )
                if packed_mla and use_layer_name_routing:
                    # PP>1 prefill stage: register only this layer's page of each row.
                    region_specs = [
                        (cache.data_ptr(), physical_page_size, block_stride)
                    ]
                elif packed_mla and (self.pp_size == 1 or not page_contiguous):
                    # Register whole rows so a block is a single descriptor. Also,
                    # advertise where this layer's page sits so a remote with
                    # LB* can still address it (HiSparse).
                    storage_block_len = block_stride
                    region_specs = [
                        (registration_base, storage_block_len, storage_block_len)
                    ]
                    offset = cache.data_ptr() - storage_addr
                    assert offset >= 0 and offset + physical_page_size <= block_stride
                    packed_member_layouts[layer_name] = (offset, physical_page_size)
                elif storage_is_block_major and (
                    not page_contiguous
                    and ((packed_storage and is_mla_region) or not self._is_csa_linear)
                ):
                    # TODO(Lucas): handle TP slicing for packed_storage; for now
                    # restrict to MLA (DSv4) where kv is replicated.
                    # The complete storage row is one block stride. Dividing the
                    # registered length instead would fold the padding tail in.
                    storage_block_len = block_stride
                    region_specs = [
                        (registration_base, storage_block_len, storage_block_len)
                    ]
                elif storage_is_block_major:
                    region_specs = [
                        (cache.data_ptr(), physical_page_size, block_stride)
                    ]
                else:
                    segment_bytes = num_blocks * block_stride
                    # Include every dimension so head-major views retain one
                    # region per head. Round up to the last block to preserve
                    # padding past its payload (e.g. DSA latent + indexer rows).
                    view_bytes = cache.nbytes
                    if cache.ndim > 1:
                        view_span = (
                            sum(
                                (size - 1) * stride
                                for size, stride in zip(cache.shape, cache.stride())
                            )
                            + 1
                        ) * cache.element_size()
                        view_bytes = cdiv(view_span, block_stride) * block_stride
                    if view_bytes % segment_bytes != 0:
                        raise AssertionError(
                            "KV cache view cannot be partitioned into NIXL regions: "
                            f"layer={layer_name}, cache_nbytes={cache.nbytes}, "
                            f"num_blocks={num_blocks}, block_stride={block_stride}, "
                            f"physical_page_size={physical_page_size}, "
                            f"cache_shape={tuple(cache.shape)}, "
                            f"cache_stride={tuple(cache.stride())}"
                        )
                    num_segments = view_bytes // segment_bytes
                    region_block_len = (
                        block_stride if num_segments > 1 else physical_page_size
                    )
                    region_specs = [
                        (
                            cache.data_ptr() + segment_idx * segment_bytes,
                            region_block_len,
                            block_stride,
                        )
                        for segment_idx in range(num_segments)
                    ]

            is_dcp_sharded = (
                isinstance(layer_spec, AttentionSpec) and layer_spec.dcp_sharded
            )
            for base_addr, block_len, block_stride in region_specs:
                # Overlaid groups can page the same bytes with different page
                # sizes (DSv4.1 SWA, indexer and compressor caches), so views at
                # one address share a region only if their block_len matches.
                # Slots packed into the pool blocks start where other groups'
                # pages do, but never share their regions.
                # A packed PP producer keeps one region per layer.
                region_key = (base_addr, block_len, group.blocks_per_pool_block)
                if region_key in seen_region_keys and not route_packed_layers:
                    region_index = seen_region_keys.index(region_key)
                    assert region_mem_types[region_index] == mem_type
                    self._region_is_mla[region_index] |= is_mla_region
                    region_dcp_sharded[region_index] |= is_dcp_sharded
                    if is_mla_region:
                        self.block_len_per_layer[region_index] = block_len
                        self.block_stride_per_layer[region_index] = block_stride
                        self.region_num_blocks[region_index] = num_blocks
                    if self.region_group_ids[region_index] != group_id:
                        self.region_group_ids[region_index] = _SHARED_REGION_GROUP_ID
                    region_groups[region_index].add(group_id)
                else:
                    region_index = len(seen_base_addresses)
                    seen_base_addresses.append(base_addr)
                    seen_region_keys.append(region_key)
                    self.block_len_per_layer.append(block_len)
                    self.block_stride_per_layer.append(block_stride)
                    self.region_group_ids.append(group_id)
                    region_groups.append({group_id})
                    self.region_names.append(layer_name)
                    self.region_num_blocks.append(num_blocks)
                    region_blocks_per_pool_block.append(group.blocks_per_pool_block)
                    self._region_is_mla.append(is_mla_region)
                    region_dcp_sharded.append(is_dcp_sharded)
                    region_mem_types.append(mem_type)

                if track_region_layers:
                    if region_index == len(region_layers):
                        region_layers.append([layer_name])
                    else:
                        region_layers[region_index].append(layer_name)

                if isinstance(layer_spec, MambaSpec):
                    if layer_spec.tp_replicated:
                        assert self._is_csa_linear
                        assert self._ple_region_index in (None, region_index)
                        self._ple_region_index = region_index
                        self._ple_block_len = block_len
                    elif region_index not in self._ssm_region_indices:
                        self._ssm_region_indices.append(region_index)

            # When there's a mismatch between kbs<>bs, we rely on HMA to ensure
            # caches are either [NB, PS] or [NB*r, PS/r] where r is bs/kbs.
            if (
                self._physical_blocks_per_logical_kv_block == 1
                and cache.shape[0] < num_blocks
            ):
                raise AssertionError(
                    "KV cache tensor has too few "
                    f"blocks; layer={layer_name}, "
                    f"expected_num_blocks={num_blocks}, "
                    f"cache_shape={tuple(cache.shape)}, "
                    f"cache_stride={tuple(cache.stride())}, "
                    f"layer_spec={type(layer_spec).__name__}, "
                    f"backend={self.backend_name}, "
                    "all_backends="
                    f"{[backend.get_name() for backend in self.attn_backends]}, "
                    f"kv_cache_layout={self.kv_cache_layout}"
                )

        logger.debug(
            "Different block lengths collected: %s", set(self.block_len_per_layer)
        )
        assert (
            len(self.block_len_per_layer)
            == len(seen_base_addresses)
            == len(self._region_is_mla)
            == len(region_dcp_sharded)
            == len(self.block_stride_per_layer)
            == len(self.region_group_ids)
            == len(self.region_names)
            == len(self.region_num_blocks)
        )
        self._region_dcp_sharded = region_dcp_sharded
        self._slot_region_indices = frozenset(
            i for i, slots in enumerate(region_blocks_per_pool_block) if slots > 1
        )
        self._slot_groups = frozenset(
            g
            for g, group in enumerate(self.kv_cache_config.transfer_groups)
            if group.blocks_per_pool_block > 1
        )
        # Descriptor ids must be region-ordered, matching the remote side.
        self._group_region_indices = [
            [r for r, groups in enumerate(region_groups) if group_id in groups] or None
            for group_id in range(len(self.kv_cache_config.transfer_groups))
        ]
        self._head_sharded_draft_regions = self._get_head_sharded_draft_regions()
        self._head_sharded_draft_groups = {
            g
            for g, regions in enumerate(self._group_region_indices)
            if regions and set(regions) <= self._head_sharded_draft_regions
        }
        transfer_groups = self.kv_cache_config.transfer_groups
        self._dcp_replicated_draft_groups = frozenset(
            g
            for g in self._head_sharded_draft_groups
            if all(
                self._is_dcp_replicated_draft_layer(name, self._layer_specs[name])
                for name in transfer_groups[g].layer_names
            )
        )

        self.kv_caches_base_addr[self.engine_id][self.tp_rank] = seen_base_addresses
        self.num_regions = len(seen_base_addresses)
        self.region_mem_types = region_mem_types
        self._uses_region_group_mapping = len(set(self.region_group_ids)) > 1
        self._mixed_mem_types = len(set(region_mem_types)) > 1
        if self._has_mamba:
            self.region_num_blocks = [
                self.num_blocks * slots for slots in region_blocks_per_pool_block
            ]

        self._set_region_layers(region_layers)
        self._packed_member_layouts = packed_member_layouts

        if self.pp_size > 1 and not use_layer_name_routing:
            start_layer, end_layer = self.model_config.get_layers_start_end_indices(
                self.vllm_config.parallel_config
            )
            num_local_layers = end_layer - start_layer
            assert num_local_layers > 0 and self.num_regions % num_local_layers == 0
            regions_per_layer = self.num_regions // num_local_layers
            self._remote_region_offset = regions_per_layer * start_layer

        # Total local FA descriptors (boundary between FA and mamba descs).
        xfer_region_num_blocks = (
            [self.region_num_blocks[i] for i in self._transfer_layer_region_indices]
            if self._transfer_layer_region_indices
            else self.region_num_blocks
        )
        self.num_descs = sum(xfer_region_num_blocks)

        self._mixed_mem_types = len(set(region_mem_types)) > 1
        self._skip_dram_xfer = self._leaves_dram_xfer_to_rank0()
        if self._mixed_mem_types:
            assert self.use_mla and not self._has_mamba, (
                "Mixed-device KV registration is only supported for MLA "
                "models without Mamba layers."
            )
            if self._dcp_pair_exchange:
                raise ValueError(
                    "NIXL dcp_pair_exchange does not support mixed-memory KV caches."
                )
        for mem_type in sorted(set(region_mem_types)):
            if mem_type == "DRAM" and self._skip_dram_xfer:
                continue
            ranges_for_mem_type = [
                (start, end - start, device_id, "")
                for (_, cache_mem_type), (
                    start,
                    end,
                    device_id,
                ) in registration_ranges.items()
                if cache_mem_type == mem_type
            ]
            descs = self.nixl_wrapper.get_reg_descs(ranges_for_mem_type, mem_type)
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
            self._registered_descs.append(descs)

        self.device_kv_caches = kv_caches
        if self._TRANSFER_MODE == "pull":
            self._page_zeroer = self._build_page_zeroer()
        self.dst_num_blocks[self.engine_id] = self.num_blocks
        self.dst_region_num_blocks[self.engine_id] = xfer_region_num_blocks
        self.dst_region_group_ids[self.engine_id] = self.region_group_ids
        self.dst_uses_region_group_mapping[self.engine_id] = (
            self._uses_region_group_mapping
        )
        self.dst_region_mem_types[self.engine_id] = self.region_mem_types

        if self._has_mamba:
            logger.info(
                "Hybrid SSM registration: num_blocks=%s, "
                "logical_num_blocks=%s, ratio=%s, num_regions=%s, "
                "num_descs=%s, mamba_ssm_size=%s, block_len_per_layer=%s",
                self.num_blocks,
                self._logical_num_blocks,
                self._physical_blocks_per_logical_kv_block,
                self.num_regions,
                self.num_descs,
                self._mamba_ssm_size,
                set(self.block_len_per_layer),
            )

        # Register local/src descr for NIXL xfer.
        self.src_xfer_handles_by_block_size[self.block_size], self.src_blocks_data = (
            self.register_local_xfer_handler(self.block_size)
        )

        # After KV Caches registered, listen for new connections.
        agent_metadata = NixlAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=self.nixl_wrapper.get_agent_metadata(),
            device_id=self.device_id,
            kv_caches_base_addr=self.kv_caches_base_addr[self.engine_id][self.tp_rank],
            num_blocks=self.num_blocks,
            block_lens=self.block_len_per_layer,
            block_strides=self.block_stride_per_layer,
            kv_cache_layout=self.kv_cache_layout
            if not self.use_host_buffer
            else self.host_buffer_kv_cache_layout,
            block_size=self.block_size,
            ssm_sizes=self._mamba_ssm_size,
            ple_block_len=self._ple_block_len,
            attn_backend_name=self.backend_name,
            physical_blocks_per_logical_kv_block=(
                self._physical_blocks_per_logical_kv_block
            ),
            region_num_blocks=self.region_num_blocks,
            region_group_ids=self.region_group_ids,
            region_names=self.region_names,
            region_mem_types=self.region_mem_types,
            dcp_size=self.dcp_size,
            pcp_size=self.pcp_size,
            cp_kv_cache_interleave_size=int(
                self.vllm_config.parallel_config.cp_kv_cache_interleave_size
            ),
            region_members=self.region_members,
            packed_member_layouts=self._packed_member_layouts,
            mamba_state_geometry=self._mamba_state_geometry,
            region_dcp_sharded=self._region_dcp_sharded,
        )
        # Wrap metadata in payload with hash for defensive decoding
        assert self.compat_hash is not None
        encoder = msgspec.msgpack.Encoder()
        self.xfer_handshake_metadata = NixlHandshakePayload(
            compatibility_hash=self.compat_hash,
            agent_metadata_bytes=encoder.encode(agent_metadata),
        )
        if self._dcp_pair_exchange:
            self._build_dcp_pair_exchanger(kv_caches)
        self._init_kv_fingerprint(kv_caches)

    def _init_kv_fingerprint(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """With VLLM_NIXL_KV_FINGERPRINT on, open this rank's log: a pull
        producer logs the KV of each request a decoder pulls from it, a
        pair-mode decoder each pull's KV after its exchange."""
        out_dir = fingerprint_dir()
        if out_dir is None:
            return
        if self._pair_exchanger is not None:
            side, p_dcp_size = "D", self.dcp_size // 2
        elif self._TRANSFER_MODE == "pull" and self.kv_transfer_config.is_kv_producer:
            side, p_dcp_size = "P", self.dcp_size
        else:
            return
        draft = self._draft_layer_names()
        views = layer_views(
            kv_caches,
            self._layer_specs,
            self.vllm_config.compilation_config.static_forward_context,
            draft,
        )
        if not views:
            logger.warning(
                "NIXL KV fingerprint: no DCP-sharded attention layer to log."
            )
            return
        block_sizes = {self._layer_specs[view.name].block_size for view in views}
        if len(block_sizes) != 1:
            raise ValueError(
                f"NIXL KV fingerprint: layers of block sizes {sorted(block_sizes)}"
            )
        group_of = {
            name: g
            for g, group in enumerate(self.kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        by_group: dict[int, list[LayerView]] = defaultdict(list)
        for view in views:
            by_group[group_of[view.name]].append(view)
        self._fingerprint_views = tuple(
            (g, tuple(group_views)) for g, group_views in sorted(by_group.items())
        )
        grid = FingerprintGrid(p_dcp_size, 2 * p_dcp_size, block_sizes.pop())
        self._fingerprint_log = KVFingerprintLog(
            out_dir, side, self.dcp_rank, grid, self.engine_id
        )
        if side == "P":
            self._fingerprint_decided = set()
            self._fingerprint_held = set()
        states: dict[int, tuple[StateView, ...]] = {}
        drafts: dict[int, tuple[DraftView, ...]] = {}
        try:
            states, drafts = self._fingerprint_state_draft_views(kv_caches, group_of)
        except Exception:
            # Debug runs only: keep the DSA fingerprints; the comparator then
            # finds no state / draft fields.
            logger.exception("NIXL KV fingerprint: no KDA state / draft views.")
        self._fingerprint_states = tuple(sorted(states.items()))
        self._fingerprint_drafts = tuple(sorted(drafts.items()))
        logger.info(
            "NIXL KV fingerprint: %s DCP rank %d logs %d layers (%d of the "
            "drafter) of KV cache groups %s, %d KDA state layers of groups %s "
            "and %d head-sharded draft layers of groups %s to %s.",
            side,
            self.dcp_rank,
            len(views),
            sum(view.draft for view in views),
            sorted(by_group),
            sum(len(v) for v in states.values()),
            sorted(states),
            sum(len(v) for v in drafts.values()),
            sorted(drafts),
            self._fingerprint_log.path,
        )

    def _fingerprint_state_draft_views(
        self, kv_caches: dict[str, torch.Tensor], group_of: dict[str, int]
    ) -> tuple[dict[int, tuple[StateView, ...]], dict[int, tuple[DraftView, ...]]]:
        """The KDA state and head-sharded drafter pages of each KV cache group,
        through the NIXL regions the transfers read and write."""
        bases = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        states: dict[int, list[StateView]] = defaultdict(list)
        drafts: dict[int, list[DraftView]] = defaultdict(list)
        if self._has_mamba and self._conv_decomp is not None:
            conv_size, ssm_size = self._mamba_ssm_size
            segments = (*self._conv_decomp.local_conv_offsets, (conv_size, ssm_size))
            region_at = {bases[r]: r for r in self._ssm_region_indices}
            ratio = self._physical_blocks_per_logical_kv_block
            for g, group in enumerate(self.kv_cache_config.kv_cache_groups):
                for name in group.layer_names:
                    spec = self._layer_specs.get(name)
                    if not isinstance(spec, MambaSpec) or spec.tp_replicated:
                        continue
                    r = region_at.get(kv_caches[name].data_ptr())
                    if r is None:
                        raise ValueError(f"{name}: no NIXL SSM region at its cache")
                    pages = byte_pages(
                        kv_caches[name],
                        bases[r],
                        conv_size + ssm_size,
                        self.block_stride_per_layer[r] * ratio,
                        self._logical_num_blocks,
                    )
                    states[g].append(
                        StateView(
                            name, pages, tuple(segments), self.world_size, self.tp_rank
                        )
                    )
        heads = self._head_sharded_draft_kv_heads
        for r in sorted(self._head_sharded_draft_regions):
            assert heads is not None
            name = self.region_names[r]
            local_heads = heads // self.world_size
            # Tokens per registered page: the drafter layer's own block size
            # (a sliding-window drafter picks its own, e.g. 128 next to a
            # 16384-token hybrid attention block), split into physical pages as
            # the registration splits its page bytes. Not self.block_size,
            # which is the transfer groups' LCM.
            spec_block_size = self._layer_specs[name].block_size
            ratio = self._physical_blocks_per_logical_kv_block
            tokens, tokens_rest = divmod(spec_block_size, ratio)
            if tokens_rest or not tokens:
                raise ValueError(
                    f"{name}: drafter block of {spec_block_size} tokens is not "
                    f"{ratio} physical pages"
                )
            token_head, rest = divmod(self.block_len_per_layer[r], local_heads * tokens)
            if rest or token_head % 4:
                raise ValueError(
                    f"{name}: draft page {self.block_len_per_layer[r]} B is not "
                    f"{local_heads} heads x {tokens} tokens"
                )
            pages = byte_pages(
                kv_caches[name],
                bases[r],
                self.block_len_per_layer[r],
                self.block_stride_per_layer[r],
                self.region_num_blocks[r],
            ).view(-1, local_heads, tokens, token_head)
            window = getattr(self._layer_specs[name], "sliding_window", None)
            drafts[group_of[name]].append(
                DraftView(name, pages, self.tp_rank * local_heads, heads, window)
            )
        return (
            {g: tuple(v) for g, v in states.items()},
            {g: tuple(v) for g, v in drafts.items()},
        )

    def _draft_layer_names(self) -> set[str]:
        """The drafter's layers, as the model runner marks them: on their KV
        cache specs, or on the layers themselves."""
        layers = self.vllm_config.compilation_config.static_forward_context
        return {
            name
            for name, spec in self._layer_specs.items()
            if spec.is_draft or getattr(layers.get(name), "is_draft_layer", False)
        }

    def _build_dcp_pair_exchanger(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Check pair mode's geometry on the registered caches, then build the
        exchanger and run its warm-up round trip with the partner rank."""
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            dcp_pair_exchange,
        )

        group, regions = self._dcp_pair_regions(kv_caches)
        index_kernel_rows, index_value_bytes = self._dcp_pair_index_format(regions)
        chunk_units = self.kv_transfer_config.get_from_extra_config(
            "dcp_pair_exchange_chunk_units", 4
        )
        if type(chunk_units) is not int or chunk_units < 1:
            raise ValueError(
                "NIXL dcp_pair_exchange_chunk_units must be a positive integer, "
                f"got {chunk_units!r}."
            )
        device = kv_caches[regions[0].layer_name].device
        # One stage per partner stride: P DCP = half this DCP size takes one
        # stage, P DCP = DCP / R (R a power of two) log2(R) stages.
        exchanger = dcp_pair_exchange.build_dcp_staged_exchanger(
            regions,
            index_kernel_rows=index_kernel_rows,
            index_value_bytes=index_value_bytes,
            dcp_rank=self.dcp_rank,
            dcp_size=self.dcp_size,
            block_size=regions[0].spec.block_size,
            interleave=self.vllm_config.parallel_config.cp_kv_cache_interleave_size,
            device=device,
            chunk_units=chunk_units,
        )
        table = exchanger.table
        arrays = Counter((array.kind.value, array.width) for array in table.arrays)
        draft = self._draft_layer_names()
        # What a deployment exchanges, to check against the model: the regions
        # per transfer group and the drafter's pages among them.
        logger.info(
            "NIXL DCP pair exchange, DCP rank %d: %d NIXL regions (per transfer "
            "group, -1 shared: %s); %d drafter layers; group %d exchanges %d "
            "layer pages (%d of the drafter); row table: %d-row blocks %d B "
            "apart, arrays %s, %d B per unit half, %d units per NCCL round.",
            self.dcp_rank,
            self.num_regions,
            dict(sorted(Counter(self.region_group_ids).items())),
            len(draft),
            group,
            len(regions),
            sum(region.layer_name in draft for region in regions),
            table.block_size,
            table.block_stride,
            ", ".join(f"{n} x {kind} {width} B" for (kind, width), n in arrays.items()),
            table.half_bytes,
            chunk_units,
        )
        if self._dcp_replicated_draft_groups:
            logger.info(
                "NIXL draft at DCP 1 (%d KV heads), DCP rank %d: transfer groups "
                "%s are pulled whole from the rank owning this rank's heads, not "
                "pair-exchanged.",
                self._head_sharded_draft_kv_heads,
                self.dcp_rank,
                sorted(self._dcp_replicated_draft_groups),
            )
        # On every rank: checks the partner and logs the buffers and memory.
        exchanger.warm_up()
        try:
            dcp_cpu_group = get_dcp_group().cpu_group
        except AssertionError:
            dcp_cpu_group = None  # no DCP group (unit tests): NCCL inline
        if dcp_cpu_group is not None and dcp_pair_exchange.build_peer_copy_swap(
            exchanger, dcp_cpu_group
        ):
            self._pair_side = torch.cuda.Stream(device=device)
        elif dcp_cpu_group is not None:
            # K31_PAIR_SM_SWAP=1: inline SM peer swaps in place of NCCL (no side
            # stream; the exchange stays inline before the forward).
            # K31_PAIR_SM_GATHER=1: one inline SM peer gather per chunk in place
            # of the staged pair swaps (falls back to them if it cannot run).
            if dcp_pair_exchange.build_sm_peer_gather(exchanger, dcp_cpu_group) is None:
                dcp_pair_exchange.build_sm_peer_swap(exchanger, dcp_cpu_group)
        self._pair_exchanger = exchanger
        self._pair_group = group
        if iterlog.ITERLOG_DIR is not None and device.type == "cuda":
            self._pair_times = _PairExchangeTimes(
                self.dcp_rank,
                {
                    "dcp_rank": self.dcp_rank,
                    "partner": exchanger.layout.partner,
                    "half_bytes": table.half_bytes,
                    "chunk_units": chunk_units,
                },
            )

    def _dcp_pair_regions(
        self, kv_caches: dict[str, torch.Tensor]
    ) -> tuple[int, list["PairRegion"]]:
        """The one attention transfer group, which must be DCP-sharded, and its
        NIXL regions in region order. Each layer page must be a region of its
        own, so that the bytes a pull writes are the bytes its backend reads.
        A head-sharded draft's groups that DCP does not shard are pulled whole
        instead, so they are not exchanged."""
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            dcp_pair_exchange,
        )

        groups = self.kv_cache_config.transfer_groups
        attention = [
            g
            for g, t in enumerate(self._group_spec_types)
            if _is_attention_spec(t) and g not in self._dcp_replicated_draft_groups
        ]
        if len(attention) != 1 or not groups[attention[0]].kv_cache_spec.dcp_sharded:
            raise dcp_pair_exchange.NixlPairModeError(
                "DCP pair exchange needs exactly one attention transfer group, "
                f"DCP-sharded; got groups {attention}, DCP-sharded "
                f"{[groups[g].kv_cache_spec.dcp_sharded for g in attention]}"
            )
        group = attention[0]
        bases = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        region_of_page = {
            page: i
            for i, page in enumerate(
                zip(bases, self.block_len_per_layer, self.block_stride_per_layer)
            )
        }
        layer_of_region: dict[int, str] = {}
        for name in groups[group].layer_names:
            cache = kv_caches[name]
            region = region_of_page.get(
                (
                    cache.data_ptr(),
                    self._layer_specs[name].page_size_bytes,
                    cache.stride(0) * cache.element_size(),
                )
            )
            # One block per kernel block: the units' block ids are NIXL's.
            if (
                region is None
                or region in layer_of_region
                or self.region_group_ids[region] != group
                or self.region_num_blocks[region] != self.kv_cache_config.num_blocks
                or self.block_stride_per_layer[region]
                != cache.stride(0) * cache.element_size()
            ):
                raise dcp_pair_exchange.NixlPairModeError(
                    f"DCP pair exchange: the pages of layer {name} are not a NIXL "
                    "region of their own with its block stride and KV cache blocks"
                )
            layer_of_region[region] = name
        unmatched = [
            self.region_names[i]
            for i, g in enumerate(self.region_group_ids)
            if g == group and i not in layer_of_region
        ]
        if unmatched:
            raise dcp_pair_exchange.NixlPairModeError(
                f"DCP pair exchange: NIXL regions of transfer group {group} hold "
                f"no single layer page (e.g. {unmatched[0]})"
            )
        return group, [
            dcp_pair_exchange.PairRegion(
                name,
                self._layer_specs[name],
                bases[i],
                self.block_len_per_layer[i],
                self.block_stride_per_layer[i],
            )
            for i, name in sorted(layer_of_region.items())
        ]

    def _dcp_pair_index_format(self, regions: list["PairRegion"]) -> tuple[int, int]:
        """Rows per kernel page of the indexer caches, from the kernel block
        views bound to their layers, and the value bytes of an indexer row (the
        rest are its scales), from its width: index_head_dim fp8 values and a
        4-byte scale, or index_head_dim / 2 MXFP4 (E2M1) bytes and a UE8M0 byte
        per 32 values. Zeros without indexer caches."""
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            dcp_pair_exchange,
        )

        layers = self.vllm_config.compilation_config.static_forward_context
        kernel_rows, widths = set(), set()
        for region in regions:
            if getattr(region.spec, "cache_role", None) != SparseCacheRole.INDEXER:
                continue
            view = getattr(layers.get(region.layer_name), "kv_cache", None)
            # Kernel pages of rows: [..., rows, row bytes].
            if (
                not isinstance(view, torch.Tensor)
                or view.dim() < 2
                or view.data_ptr() != region.base_addr
                or view.shape[-1] * view.element_size()
                != region.spec.state_content_size_bytes
            ):
                raise dcp_pair_exchange.NixlPairModeError(
                    f"DCP pair exchange: indexer layer {region.layer_name} is not "
                    "bound to a view of its registered KV cache"
                )
            kernel_rows.add(view.shape[-2])
            widths.add(region.spec.state_content_size_bytes)
        if not kernel_rows:
            return 0, 0
        text_config = self.vllm_config.model_config.hf_text_config
        head_dim = getattr(
            getattr(text_config, "dsa_config", None), "index_head_dim", None
        )
        if len(kernel_rows) != 1 or len(widths) != 1 or not isinstance(head_dim, int):
            raise dcp_pair_exchange.NixlPairModeError(
                "DCP pair exchange: the indexer caches need one kernel page size "
                f"(got {sorted(kernel_rows)} rows), one row width (got "
                f"{sorted(widths)} bytes) and dsa_config.index_head_dim (got "
                f"{head_dim!r})"
            )
        width = widths.pop()
        values = {head_dim + 4: head_dim, head_dim // 2 + head_dim // 32: head_dim // 2}
        if width not in values:
            raise dcp_pair_exchange.NixlPairModeError(
                f"DCP pair exchange: {width}-byte indexer rows are neither fp8 "
                f"({head_dim} + 4 bytes) nor MXFP4 ({head_dim // 2} + "
                f"{head_dim // 32} bytes) rows of index_head_dim {head_dim}"
            )
        return kernel_rows.pop(), values[width]

    def _ple_page_len(self) -> int:
        """Transfer length of one PLE state page.

        The PLE page shares its region with the first page of other cache
        groups (block-outer layout), whose block_len may be smaller; the
        descriptors must cover the whole PLE page or part of the conv state
        never reaches the decode side."""
        assert self._ple_region_index is not None
        assert self._ple_block_len is not None, (
            "PLE region registered without its page length"
        )
        return self._ple_block_len

    def unregister_kv_caches(self) -> None:
        if self._kv_unregistered or not self._registered_descs:
            return
        self._release_local_xfer_handles()
        # Remote engines hold local handles too; they handshake again on demand.
        for engine_id in list(self._remote_agents):
            self._cleanup_remote_engine(engine_id, log_eviction=False)
        for descs in self._registered_descs:
            self.nixl_wrapper.deregister_memory(descs)
        self._kv_unregistered = True

    def restore_kv_caches(self) -> None:
        if not self._kv_unregistered:
            return
        for descs in self._registered_descs:
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
        self.src_xfer_handles_by_block_size[self.block_size], self.src_blocks_data = (
            self.register_local_xfer_handler(self.block_size)
        )
        # Peers load the new registration from the agent metadata.
        payload = self.xfer_handshake_metadata
        assert payload is not None
        agent_metadata = msgspec.msgpack.decode(
            payload.agent_metadata_bytes, type=NixlAgentMetadata
        )
        agent_metadata.agent_metadata = self.nixl_wrapper.get_agent_metadata()
        payload.agent_metadata_bytes = msgspec.msgpack.encode(agent_metadata)
        self._kv_unregistered = False

    def _build_mamba_local(self, base_addresses: list[int]) -> np.ndarray:
        """Build desc regions (conv sub-projections + ssm) per layer for
        local mamba blocks with DS conv layout, as Nx5 uint64 strided descs.

        A Mamba block interleaves conv and SSM state, which crucially differ in
        size, so the two are indexed as separate sub-regions. Attention blocks
        instead pack K and V into the content dim and transfer as a single unit.
        Reference diagram:
                            KVCacheTensor (Shared)
                               /       \\
                              /         \\
                             /           \\
        Attention (FlashInfer) View      Mamba View
                  |                          |
                  |                          |
           +-------------------+         +-------------------+
           | KVCacheTensor     |         | KVCacheTensor      |
           |                   |         |                    |
           |<----- page ------>|         |<----- page ------->|
           |       size        |         |       size         |
           |  Key 0  |  Val 0  |         |Conv 0  |   SSM 0   |
           |  Key 1  |  Val 1  |         |Conv 1  |   SSM 1   |
           |   ...   |   ...   |         |  ...   |    ...    |
           | Key N-2 | Val N-2 |         |Conv N-2|   SSM N-2 |
           | Key N-1 | Val N-1 |         |Conv N-1|   SSM N-1 |
           +-------------------+         +--------------------+
           |1st_split-2nd_split|         |1st_split-2nd_split |

        Mamba state blocks are indivisible (not token-extent data), so the
        descriptors always use the local page geometry regardless of any
        attention block-size ratio; their desc ids are likewise never
        ratio-expanded (see _compute_desc_ids).
        """
        assert base_addresses, "Local KV cache base addresses must not be empty."
        assert self._conv_decomp is not None
        conv_offsets = self._conv_decomp.local_conv_offsets
        conv_size, ssm_size = self._mamba_ssm_size
        num_blocks = self._logical_num_blocks
        physical_per_logical = self._physical_blocks_per_logical_kv_block
        device_id = self.device_id
        strided_descs: list[tuple[int, int, int, int, int]] = []

        region_indices = self._ssm_region_indices or range(len(base_addresses))
        for i in region_indices:
            base_addr = base_addresses[i]
            block_stride = self.block_stride_per_layer[i] * physical_per_logical
            for off, sz in conv_offsets:
                strided_descs.append(
                    (base_addr + off, sz, device_id, block_stride, num_blocks)
                )
            # SSM temporal state follows the conv state.
            strided_descs.append(
                (base_addr + conv_size, ssm_size, device_id, block_stride, num_blocks)
            )

        if (region_index := self._ple_region_index) is not None:
            block_len = self._ple_page_len() * physical_per_logical
            block_stride = (
                self.block_stride_per_layer[region_index] * physical_per_logical
            )
            base_addr = base_addresses[region_index]
            strided_descs.append(
                (base_addr, block_len, device_id, block_stride, num_blocks)
            )

        return self._pack_strided_descs(strided_descs)

    def _build_mamba_remote(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        tp_ratio: int,
        transfer_info: EngineTransferInfo,
    ) -> np.ndarray:
        """Build remote desc regions (conv sub-projections + ssm) per layer.
        For hetero-TP, each D rank reads only its sub-projection slice from
        the P rank. Returns Nx5 uint64 strided descs."""
        assert nixl_agent_meta.kv_caches_base_addr, (
            "Remote KV cache base addresses must not be empty."
        )
        assert self._conv_decomp is not None
        effective_ratio = max(tp_ratio, 1)
        # Mamba conv state is always TP-sharded, even when attention KV
        # is replicated (num_kv_heads < tp_size).
        local_offset = self.tp_rank % effective_ratio
        conv_size_remote = nixl_agent_meta.ssm_sizes[0]

        conv_offsets = self._conv_decomp.remote_conv_offsets(local_offset, tp_ratio)
        if tp_ratio >= 1:
            ssm_read_size = self._mamba_ssm_size[1]
        else:
            ssm_read_size = nixl_agent_meta.ssm_sizes[1]

        remote_physical_per_logical = transfer_info.remote_physical_blocks_per_logical
        num_blocks = nixl_agent_meta.num_blocks // remote_physical_per_logical
        device_id = nixl_agent_meta.device_id
        # Padded rows split by _split_remote_blocks keep their row stride.
        split, padded = self._remote_block_split.get(
            nixl_agent_meta.engine_id, (1, False)
        )
        stride_blocks = remote_physical_per_logical // (split if padded else 1)

        strided_descs: list[tuple[int, int, int, int, int]] = []
        # NOTE (ZhanqiuHu): use per-layer block_lens[i], not [0], in case
        # block lengths vary across layers (e.g. MLA).
        region_indices = self._ssm_region_indices or range(
            len(nixl_agent_meta.kv_caches_base_addr)
        )
        for i in region_indices:
            base_addr = nixl_agent_meta.kv_caches_base_addr[i]
            block_stride = nixl_agent_meta.block_strides[i] * stride_blocks
            for off, sz in conv_offsets:
                strided_descs.append(
                    (base_addr + off, sz, device_id, block_stride, num_blocks)
                )
            # SSM temporal state is also TP-sharded on the heads dimension.
            ssm_addr = base_addr + conv_size_remote + local_offset * ssm_read_size
            strided_descs.append(
                (ssm_addr, ssm_read_size, device_id, block_stride, num_blocks)
            )

        if (region_index := self._ple_region_index) is not None:
            local_block_len = (
                self._ple_page_len() * self._physical_blocks_per_logical_kv_block
            )
            # Same NIXL_CONNECTOR_VERSION on both sides, so the field is set.
            assert nixl_agent_meta.ple_block_len is not None
            remote_block_len = (
                nixl_agent_meta.ple_block_len * remote_physical_per_logical
            )
            if local_block_len != remote_block_len:
                raise ValueError(
                    "PLE pages require identical P/D geometry: "
                    f"local={local_block_len}, remote={remote_block_len}."
                )
            remote_block_stride = (
                nixl_agent_meta.block_strides[region_index]
                * remote_physical_per_logical
            )
            addr = nixl_agent_meta.kv_caches_base_addr[region_index]
            strided_descs.append(
                (addr, remote_block_len, device_id, remote_block_stride, num_blocks)
            )

        return self._pack_strided_descs(strided_descs)

    @staticmethod
    def _pack_strided_descs(
        strided_descs: list[tuple[int, int, int, int, int]],
    ) -> np.ndarray:
        """Pack (addr, len, dev_id, stride, count) rows into an Nx5 uint64 array.

        Each row describes `count` blocks of `len` bytes whose starts are
        `stride` bytes apart; NIXL >= 1.5 prepares this layout directly.
        """
        return np.array(strided_descs, dtype=np.uint64).reshape(-1, 5)

    @staticmethod
    def _block_strided_descs(
        base_addr: int,
        block_len: int,
        block_stride: int,
        num_blocks: int,
        block_size_ratio: int,
        device_id: int,
    ) -> np.ndarray:
        """Nx5 strided descs for `num_blocks` blocks, each split into
        `block_size_ratio` sub-blocks of `block_len` bytes.

        Evenly spaced sub-blocks collapse into one strided desc. In a padded
        block the sub-blocks abut only within the block, so each block gets
        its own.
        """
        if block_size_ratio == 1 or block_stride == block_size_ratio * block_len:
            stride = block_stride // block_size_ratio
            count = num_blocks * block_size_ratio
            return np.array(
                [[base_addr, block_len, device_id, stride, count]], dtype=np.uint64
            )
        strided_descs = np.empty((num_blocks, 5), dtype=np.uint64)
        strided_descs[:, 0] = (
            base_addr + np.arange(num_blocks, dtype=np.uint64) * block_stride
        )
        strided_descs[:, 1] = block_len
        strided_descs[:, 2] = device_id
        strided_descs[:, 3] = block_len
        strided_descs[:, 4] = block_size_ratio
        return strided_descs

    @staticmethod
    def _strided_desc_starts(strided_descs: np.ndarray) -> np.ndarray:
        """Flat block index of each strided desc's first block."""
        counts = strided_descs[:, 4]
        return np.cumsum(counts) - counts

    def _build_fa_local(
        self,
        base_addresses: list[int],
        block_size_ratio: int,
    ) -> np.ndarray:
        """Build local FA descriptors as Nx5 uint64 strided descs."""
        assert self.transfer_topo is not None
        assert base_addresses, "Local KV cache base addresses must not be empty."
        device_id = self.device_id
        region_indices = self._transfer_layer_region_indices or range(
            len(base_addresses)
        )
        parts = [
            self._block_strided_descs(
                base_addresses[i],
                self.block_len_per_layer[i] // block_size_ratio,
                self.block_stride_per_layer[i],
                self.region_num_blocks[i],
                block_size_ratio,
                device_id,
            )
            for i in region_indices
        ]
        return np.concatenate(parts)

    def _build_fa_remote(
        self,
        plan: TPMapping,
        nixl_agent_meta: NixlAgentMetadata,
        block_size_ratio: int,
    ) -> np.ndarray:
        """Build remote FA descriptors as Nx5 uint64 strided descs."""
        assert self.transfer_topo is not None
        assert nixl_agent_meta.kv_caches_base_addr, (
            "Remote KV cache base addresses must not be empty."
        )
        fa_group_idx = next(
            i for i, t in enumerate(self._group_spec_types) if _is_attention_spec(t)
        )
        region_num_blocks = nixl_agent_meta.region_num_blocks or [
            nixl_agent_meta.num_blocks
        ] * len(nixl_agent_meta.kv_caches_base_addr)
        device_id = nixl_agent_meta.device_id
        block_strides = nixl_agent_meta.block_strides
        strided_descs: list[tuple[int, int, int, int, int]] = []
        use_layer_name_routing = bool(self._transfer_layer_region_indices)
        peer = self._sub_block_peers.get(nixl_agent_meta.engine_id)
        sub_blocks = peer.sub_blocks if peer is not None else 1
        # KDA state and slot-packed regions are never split (_sub_block_remote_meta).
        whole_regions = (
            set(self._ssm_region_indices) | self._slot_region_indices
            if sub_blocks > 1
            else set()
        )
        for i, base_addr in enumerate(nixl_agent_meta.kv_caches_base_addr):
            local_region = (
                self._transfer_layer_region_indices[i] if use_layer_name_routing else i
            )
            if sub_blocks > 1 and local_region not in whole_regions:
                # Sub-block q of remote block b is the q-th local-block-sized
                # run of its page (flat id X b + q). A head-sharded draft's
                # descs here are never read: its heads are not contiguous in a
                # sub-block, so it is read through _draft_head_dlists. A
                # slot-packed draft keeps its whole blocks: its head slice is
                # contiguous, read below like an equal-block peer's.
                strided_descs.extend(
                    tuple(row)
                    for row in self._block_strided_descs(
                        base_addr,
                        self.block_len_per_layer[local_region],
                        block_strides[i],
                        region_num_blocks[i] // sub_blocks,
                        sub_blocks,
                        device_id,
                    ).tolist()
                )
                continue
            replicated = self._is_region_replicated(local_region)
            # Read our whole local region size from remote..
            local_block_len = self.block_len_per_layer[local_region]
            remote_kv_block_len = local_block_len // block_size_ratio
            if block_size_ratio > 1:
                # ..using remote kv_block_len as transfer unit
                local_block_len = remote_kv_block_len

            # REPLICATE reads the whole block once at offset 0; SPLIT gathers
            # its head slice from each source rank at a per-rank offset.
            if replicated:
                num_reads, rank_offset = 1, 0
            else:
                region_plan = (
                    self.draft_tp_mappings[nixl_agent_meta.engine_id]
                    if local_region in self._head_sharded_draft_regions
                    else plan
                )
                num_reads = len(region_plan.source_ranks_per_group[fa_group_idx])
                rank_offset = region_plan.rank_offset_factor * remote_kv_block_len
            local_block_len = local_block_len // num_reads

            addr = base_addr + rank_offset
            count = region_num_blocks[i]
            strided_descs.append(
                (addr, local_block_len, device_id, block_strides[i], count)
            )
        return self._pack_strided_descs(strided_descs)

    def _padded_split_chunks(self, tp_ratio: int) -> tuple[int, ...] | None:
        """Descriptors per block of each region when padded remote rows are cut
        into local-block units: a head-sharded draft page is head-major, so a
        unit of it is one range per local head; every other region (replicated
        MLA / indexer pages, SSM regions) is one range per unit."""
        heads = self._head_sharded_draft_kv_heads
        if not self._head_sharded_draft_regions or heads is None:
            return None
        assert self.transfer_topo is not None
        local_heads = max(1, heads // self.transfer_topo.tp_size)
        if local_heads == 1:
            return None
        if tp_ratio < 0:
            raise NotImplementedError(
                "Splitting padded remote rows of a head-sharded draft needs "
                "local TP >= remote TP"
            )
        return tuple(
            local_heads if i in self._head_sharded_draft_regions else 1
            for i in range(self.num_regions)
        )

    def _build_fa_remote_rows(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        split: int,
        chunks: tuple[int, ...] | None,
        region_splits: tuple[int, ...] | None = None,
    ) -> np.ndarray:
        """Remote FA descriptors of padded rows that _split_remote_blocks cut
        into ``split`` local-block units: unit ``j`` of row ``r`` starts at
        ``r * row_stride + j * unit_len``. A head-sharded draft page is
        head-major ``[heads, tokens, C]``: its unit is this rank's
        ``chunks[i]`` heads, each the unit's token range of one head.

        A region with ``region_splits[i] < split`` units per row (a smaller
        group block, see _split_remote_blocks) gets its real units first, unit
        ``j`` of row ``r`` at index ``r * region_splits[i] + j``, then padding up
        to ``split`` descriptors per row so every region has the same count."""
        meta = nixl_agent_meta
        region_num_blocks = meta.region_num_blocks or [meta.num_blocks] * len(
            meta.kv_caches_base_addr
        )
        device_id = meta.device_id
        parts = []
        for i, base_addr in enumerate(meta.kv_caches_base_addr):
            unit_len = meta.block_lens[i]
            row_stride = meta.block_strides[i]
            num_rows = region_num_blocks[i] // split
            c = chunks[i] if chunks is not None else 1
            s = region_splits[i] if region_splits is not None else split
            # Kernel ids past num_rows * s are never addressed: padding repeats
            # unit 0 of each row (same in-row range, explicit count-1 or
            # chunked rows, never a zero stride) to keep ``split`` per row.
            pad_rows = (
                np.arange(num_rows, dtype=np.uint64).repeat(split - s)
                if s < split
                else None
            )
            if i not in self._head_sharded_draft_regions:
                # MLA target pages are token-major and replicated; SSM regions'
                # attention descriptors are never addressed.
                if not self.use_mla:
                    raise NotImplementedError(
                        "Splitting padded remote rows of head-sharded target KV "
                        "is not supported"
                    )
                parts.append(
                    self._block_strided_descs(
                        base_addr, unit_len, row_stride, num_rows, s, device_id
                    )
                )
                if pad_rows is not None:
                    padding = np.empty((len(pad_rows), 5), dtype=np.uint64)
                    padding[:, 0] = base_addr + pad_rows * row_stride
                    padding[:, 1] = unit_len
                    padding[:, 2] = device_id
                    padding[:, 3] = unit_len
                    padding[:, 4] = 1
                    parts.append(padding)
                continue
            heads = self._head_sharded_draft_kv_heads
            assert heads is not None and self.transfer_topo is not None
            remote_heads = max(
                1,
                heads
                // self.transfer_topo.get_engine_info(meta.engine_id).remote_tp_size,
            )
            head_page = unit_len * s // remote_heads
            head_unit = head_page // s
            assert head_unit * c == self.block_len_per_layer[i], (
                f"Draft region {i}: remote head unit {head_unit} x {c} local heads "
                f"!= local block {self.block_len_per_layer[i]}"
            )
            first_head = self.draft_tp_mappings[meta.engine_id].rank_offset_factor * c
            rows = np.arange(num_rows, dtype=np.uint64).repeat(s)
            units = np.tile(np.arange(s, dtype=np.uint64), num_rows)
            descs = np.empty((num_rows * s, 5), dtype=np.uint64)
            descs[:, 0] = (
                base_addr
                + first_head * head_page
                + rows * row_stride
                + units * head_unit
            )
            descs[:, 1] = head_unit
            descs[:, 2] = device_id
            descs[:, 3] = head_page
            descs[:, 4] = c
            parts.append(descs)
            if pad_rows is not None:
                padding = np.empty((len(pad_rows), 5), dtype=np.uint64)
                padding[:, 0] = (
                    base_addr + first_head * head_page + pad_rows * row_stride
                )
                padding[:, 1] = head_unit
                padding[:, 2] = device_id
                padding[:, 3] = head_page
                padding[:, 4] = c
                parts.append(padding)
        return np.concatenate(parts)

    @staticmethod
    def _check_remote_rows_in_pages(
        strided_descs: np.ndarray,
        bases: list[int],
        row_strides: list[int],
        pages: list[int],
        num_rows: list[int],
        descs_per_region: list[int],
    ) -> None:
        """Raise unless every remote FA descriptor of padded rows lies inside
        its region's page of its row, ``[base + r * row_stride, + page)``
        (NIXL rejects ranges outside the peer's registered memory with
        NIXL_ERR_NOT_FOUND). Rows of ``strided_descs`` are (addr, len, dev,
        stride, count); a repeated row needs stride >= len."""
        d = np.asarray(strided_descs, dtype=np.uint64).reshape(-1, 5)
        bad = (d[:, 4] > 1) & (d[:, 3] < d[:, 1])
        if bad.any():
            raise RuntimeError(
                f"Remote descriptor rows with stride < length: {d[bad][:4].tolist()}"
            )
        counts = d[:, 4].astype(np.intp)
        starts = np.cumsum(counts) - counts
        flat = np.repeat(d[:, :2], counts, axis=0).astype(np.int64)
        offsets = np.arange(len(flat), dtype=np.int64) - np.repeat(starts, counts)
        flat[:, 0] += offsets * np.repeat(d[:, 3].astype(np.int64), counts)
        if len(flat) != sum(descs_per_region):
            raise RuntimeError(
                f"{len(flat)} remote descriptors, expected {sum(descs_per_region)} "
                f"({descs_per_region} per region)"
            )
        pos = 0
        for i, n in enumerate(descs_per_region):
            addr, length = flat[pos : pos + n, 0], flat[pos : pos + n, 1]
            pos += n
            off = addr - bases[i]
            row, in_row = np.divmod(off, row_strides[i])
            outside = (off < 0) | (row >= num_rows[i]) | (in_row + length > pages[i])
            if outside.any():
                k = int(np.flatnonzero(outside)[0])
                raise RuntimeError(
                    f"Remote region {i}: descriptor {k} [{int(addr[k]):#x}, +"
                    f"{int(length[k])}) is outside its row page (base "
                    f"{bases[i]:#x}, row stride {row_strides[i]}, page {pages[i]}, "
                    f"{num_rows[i]} rows)"
                )

    def _register_chunked_local_xfer_handler(self, chunks: tuple[int, ...]) -> int:
        """Local handle whose region ``i`` has ``chunks[i]`` descriptors per
        block (contiguous equal parts, e.g. the heads of a head-major draft
        page), then the Mamba descriptors; pairs with _build_fa_remote_rows."""
        assert not self._mixed_mem_types, "chunked local descs need one memory type"
        base_addresses = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        parts = [
            self._block_strided_descs(
                base_addresses[i],
                self.block_len_per_layer[i] // c,
                self.block_stride_per_layer[i],
                self.region_num_blocks[i],
                c,
                self.device_id,
            )
            for i, c in enumerate(chunks)
        ]
        if self._has_mamba:
            parts.append(self._build_mamba_local(base_addresses))
        return self.nixl_wrapper.prep_xfer_dlist(
            "NIXL_INIT_AGENT", np.concatenate(parts), mem_type=self.region_mem_types[0]
        )

    def register_local_xfer_handler(
        self,
        block_size: int,
    ) -> tuple[int, np.ndarray]:
        """Function used for register local xfer handler with local block_size or
        Remote block_size.

        When local block_size is same as remote block_size, we use local block_size
        to register local_xfer_handler during init.

        When remote block size is less than local block size, we need to use
        register another local_xfer_handler using remote block len to ensure
        data copy correctness.
        """
        assert self.transfer_topo is not None
        block_size_ratio = self.block_size // block_size
        local_base_addresses = self.kv_caches_base_addr[self.engine_id][self.tp_rank]

        blocks_data = self._build_fa_local(local_base_addresses, block_size_ratio)
        logger.debug(
            "Created %s blocks for src engine %s and rank %s on device id %s",
            blocks_data[:, 4].sum(),
            self.engine_id,
            self.tp_rank,
            self.device_id,
        )
        if self._has_mamba:
            assert self.num_descs * block_size_ratio == blocks_data[:, 4].sum()
            # TODO (ZhanqiuHu): For homogeneous TP (tp_ratio == 1), the 3-descs split
            # is unnecessary — a single conv desc per block suffices.  Consider
            # adding a fast path that falls back to the standard 2-region
            # registration (_build_fa_local mamba=True) when no hetero-TP
            # remote has been seen.  Currently we always register 4 regions
            # because local descs are created before knowing the remote TP.
            logger.debug("Registering local Mamba descriptors (4 regions/layer)")
            mamba = self._build_mamba_local(local_base_addresses)
            blocks_data = np.concatenate([blocks_data, mamba])

        if self._mixed_mem_types:
            desc_is_dram = np.concatenate(
                [
                    np.full(
                        count * block_size_ratio,
                        mem_type == "DRAM",
                        dtype=bool,
                    )
                    for mem_type, count in zip(
                        self.region_mem_types,
                        self.region_num_blocks,
                        strict=True,
                    )
                ]
            )
            assert len(desc_is_dram) == blocks_data[:, 4].sum()
            desc_pos = np.empty(len(desc_is_dram), dtype=np.int64)
            dram_idx = np.where(desc_is_dram)[0]
            vram_idx = np.where(~desc_is_dram)[0]
            desc_pos[dram_idx] = np.arange(len(dram_idx), dtype=np.int64)
            desc_pos[vram_idx] = np.arange(len(vram_idx), dtype=np.int64)
            self._desc_is_dram_by_block_size[block_size] = desc_is_dram
            self._desc_pos_by_block_size[block_size] = desc_pos
            # DRAM descriptors are registered under CPU device 0.
            # A strided desc never spans regions, so its first block decides.
            strided_is_dram = desc_is_dram[self._strided_desc_starts(blocks_data)]
            blocks_data[strided_is_dram, 2] = 0
            if self._skip_dram_xfer:
                self._dram_src_handles_by_block_size[block_size] = None
            else:
                self._dram_src_handles_by_block_size[block_size] = (
                    self.nixl_wrapper.prep_xfer_dlist(
                        "NIXL_INIT_AGENT",
                        blocks_data[strided_is_dram],
                        mem_type="DRAM",
                    )
                )
            device_handle = self.nixl_wrapper.prep_xfer_dlist(
                "NIXL_INIT_AGENT",
                blocks_data[~strided_is_dram],
                mem_type=self.nixl_memory_type,
            )
            return device_handle, blocks_data

        # NIXL_INIT_AGENT to be used for preparations of local descs.
        handle = self.nixl_wrapper.prep_xfer_dlist(
            "NIXL_INIT_AGENT", blocks_data, mem_type=self.region_mem_types[0]
        )
        return handle, blocks_data

    def _sub_block_remote_meta(
        self, meta: NixlAgentMetadata, remote_dcp_size: int
    ) -> int:
        """View a DCP pair-mode peer's larger per-rank blocks as sub-blocks of
        the local per-rank block; returns ``X`` (1: unchanged).

        A packed Kimi K3 hybrid block scales with the per-rank KDA state page,
        so a TP1 prefiller (DEP16) has X = 4 times the tokens per block of a
        TP4/DCP4 decoder. Every attention page is token-major in 64-token
        kernel pages, so sub-block q of remote block b is the contiguous q-th
        1/X of each attention page: the remote then looks like a peer with the
        local per-rank block and X times the blocks (flat id X b + q), and the
        pair-mode read map and staged exchange apply unchanged. The scheduler
        expands P's block ids the same way (``expand_sub_block_ids``). KDA
        state regions are untouched: they pair by state, sliced by head. So are
        groups packed as slots of the pool blocks (``_slot_region_indices``, the
        release GQA draft at the prefix-match unit): their blocks hold the
        group's own token count on both sides, whatever the pool block.

        Raises:
            RuntimeError: The peer packs other regions as slots than this
                worker (e.g. a different ``--prefix-match-unit``): their
                blocks cannot be paired.
        """
        local_block = self.block_size * self._physical_blocks_per_logical_kv_block
        remote_block = meta.block_size * meta.physical_blocks_per_logical_kv_block
        if not (
            remote_block > local_block
            and remote_block % local_block == 0
            and self._TRANSFER_MODE == "pull"
            and self._dcp_pair_exchange is True
            and self.dcp_size % remote_dcp_size == 0
            and _is_pow2_ratio(self.dcp_size // remote_dcp_size)
            and self._physical_blocks_per_logical_kv_block == 1
            and meta.physical_blocks_per_logical_kv_block == 1
            and self.pcp_size == meta.pcp_size == 1
            and self.vllm_config.parallel_config.cp_kv_cache_interleave_size == 1
            and (remote_dcp_size == 1 or meta.cp_kv_cache_interleave_size == 1)
            and not self._transfer_layer_region_indices
            and not self.use_host_buffer
            and not self._mixed_mem_types
            and meta.region_names is not None
            and meta.region_names == self.region_names
            and len(meta.block_lens) == len(self.block_len_per_layer)
        ):
            return 1
        sub_blocks = remote_block // local_block
        region_num_blocks = meta.region_num_blocks or [meta.num_blocks] * len(
            meta.block_lens
        )
        # A slot-packed region advertises one block per slot, more than the
        # pool blocks (KDA states and pool-block attention regions: equal).
        remote_slots = {
            i for i, n in enumerate(region_num_blocks) if n != meta.num_blocks
        }
        if remote_slots != self._slot_region_indices:
            differ = sorted(remote_slots ^ self._slot_region_indices)
            raise RuntimeError(
                "NIXL DCP pair mode: the prefiller packs KV regions "
                f"{sorted(remote_slots)} as slots of its pool blocks, this "
                f"decoder {sorted(self._slot_region_indices)} (differ: "
                f"{[self.region_names[i] for i in differ]}), so their blocks "
                "cannot be paired. Use the same --prefix-match-unit and drafter "
                "on prefill and decode."
            )
        whole = set(self._ssm_region_indices) | self._slot_region_indices
        split = [i for i in range(len(meta.block_lens)) if i not in whole]
        if any(meta.block_lens[i] % sub_blocks for i in split):
            return 1
        meta.block_size //= sub_blocks
        meta.block_lens = [
            n // sub_blocks if i not in whole else n
            for i, n in enumerate(meta.block_lens)
        ]
        meta.region_num_blocks = [
            n * sub_blocks if i not in whole else n
            for i, n in enumerate(region_num_blocks)
        ]
        logger.info_once(
            "NIXL: reading remote %d-token blocks as %d sub-blocks of the local "
            "%d-token block (DCP %d -> %d pair mode).",
            remote_block,
            sub_blocks,
            local_block,
            remote_dcp_size,
            self.dcp_size,
        )
        return sub_blocks

    def _split_remote_blocks(
        self, meta: NixlAgentMetadata, remote_tp_size: int = 1
    ) -> None:
        """View remote blocks as gcd-sized kernel blocks when the local block
        size is not a multiple of the remote one.

        Hybrid blocks are sized to cover the TP-sharded SSM page, so P and D
        differ with TP. Backends that accept any kernel block size keep them
        whole, and non-multiples cannot otherwise be paired.

        Padded rows (a page inside a larger block row, block stride > block
        length, e.g. K3.1's packed MLA + indexer pages) keep their row stride:
        units abut only within a row, so the descriptors cut each row
        (``_build_fa_remote_rows``) and the SSM state keeps the row geometry.
        """
        if self.block_size % meta.block_size == 0:
            return
        unit = math.gcd(self.block_size, meta.block_size)
        split = meta.block_size // unit
        if max(split, self.block_size // unit) > _MAX_HYBRID_BLOCK_SPLIT:
            logger.warning(
                "Not pairing remote %d-token blocks with local %d-token blocks: "
                "their %d-token common unit would split each block into more "
                "than %d transfers.",
                meta.block_size,
                self.block_size,
                unit,
                _MAX_HYBRID_BLOCK_SPLIT,
            )
            return
        padded = meta.block_strides != meta.block_lens
        region_splits = self._remote_region_splits(meta, split, remote_tp_size)
        if (
            meta.ple_block_len is not None
            or region_splits is None
            or any(
                block_len % s
                for block_len, s in zip(meta.block_lens, region_splits, strict=True)
            )
            or (padded and self._transfer_layer_region_indices)
            or (not padded and any(s != split for s in region_splits))
        ):
            logger.warning(
                "Not pairing remote %d-token blocks with local %d-token blocks: "
                "the remote KV layout cannot be split into %d-token units.",
                meta.block_size,
                self.block_size,
                unit,
            )
            return
        logger.info_once(
            "Transferring remote %d-token blocks as %d-token kernel blocks to "
            "pair them with local %d-token blocks.",
            meta.block_size,
            unit,
            self.block_size,
        )
        meta.block_size //= split
        meta.physical_blocks_per_logical_kv_block *= split
        meta.num_blocks *= split
        # A region whose remote block holds fewer local blocks (e.g. a packed
        # draft group: P 8192 vs D 4096 tokens while the target is 16384 vs
        # 4096) is cut into its own unit count. Every region still exposes
        # ``split`` descriptors per remote row (the real units first, then
        # padding that no block id addresses), so descriptor ids stay
        # ``region * num_blocks + kernel id`` for all regions.
        meta.block_lens = [
            block_len // s
            for block_len, s in zip(meta.block_lens, region_splits, strict=True)
        ]
        if not padded:
            meta.block_strides = list(meta.block_lens)
        if meta.region_num_blocks is not None:
            meta.region_num_blocks = [n * split for n in meta.region_num_blocks]
        self._remote_block_split = {
            **self._remote_block_split,
            meta.engine_id: (split, padded),
        }
        if any(s != split for s in region_splits):
            group_splits = self._group_splits(region_splits, split)
            logger.info_once(
                "Remote %d-token blocks split per KV group into %s local "
                "%d-token blocks.",
                meta.block_size * split,
                group_splits,
                self.block_size,
            )
            self._remote_region_split = {
                **self._remote_region_split,
                meta.engine_id: region_splits,
            }
            self._remote_group_split = {
                **self._remote_group_split,
                meta.engine_id: group_splits,
            }

    def _remote_region_splits(
        self, meta: NixlAgentMetadata, split: int, remote_tp_size: int
    ) -> tuple[int, ...] | None:
        """Local blocks per remote block of each region, or None when a region
        cannot be paired. A token-major region holds ``remote_len / local_len``
        local blocks; a head-sharded draft region on D holds only this rank's
        heads of each token, so its ratio also takes the heads per rank of each
        side. SSM regions keep ``split`` (state slots, row geometry only)."""
        ssm = set(self._ssm_region_indices or ())
        heads = self._head_sharded_draft_kv_heads
        splits = []
        for i, remote_len in enumerate(meta.block_lens):
            if i in ssm or i >= len(self.block_len_per_layer):
                splits.append(split)
                continue
            num, den = remote_len, self.block_len_per_layer[i]
            if i in self._head_sharded_draft_regions and heads:
                assert self.transfer_topo is not None
                num *= max(1, heads // self.transfer_topo.tp_size)
                den *= max(1, heads // remote_tp_size)
            if den == 0 or num % den or not 1 <= num // den <= split:
                return None
            splits.append(num // den)
        return tuple(splits)

    def _group_splits(
        self, region_splits: tuple[int, ...], split: int
    ) -> tuple[int, ...]:
        """Local blocks per remote block of each transfer group, from its
        attention regions (SSM groups keep ``split``; their ids never expand)."""
        ssm = set(self._ssm_region_indices or ())
        group_splits = []
        for g, spec_type in enumerate(self._group_spec_types):
            regions = (
                self._group_region_indices[g] if self._group_region_indices else None
            )
            if not _is_attention_spec(spec_type):
                group_splits.append(split)
                continue
            values = {
                region_splits[r]
                for r in (regions if regions is not None else range(len(region_splits)))
                if r not in ssm
            }
            if len(values) != 1:
                raise ValueError(
                    f"KV group {g}: its regions split remote blocks into different "
                    f"unit counts {sorted(values)}; cannot pair them with local "
                    f"{self.block_size}-token blocks."
                )
            group_splits.append(values.pop())
        return tuple(group_splits)

    def add_remote_agent(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_rank: int = 0,
        remote_tp_size: int = 1,
        remote_dcp_size: int = 1,
    ) -> str:
        """Add the remote NIXL agent and prepare the descriptors for reading cache
        blocks from remote.

        In particular, handle both homogeneous and heterogeneous TP. The former
        requires local rank_i to read from remote rank_i.
        The latter, in the case of D.world_size < P.world_size, requires that a
        local (D) TP worker reads from multiple remote (P) TP workers.
        Conversely, assuming D.world_size > P.world_size, two or more local TP
        workers will read from a single remote TP worker.

        Here's an example for the last case described above (non-MLA):

        rank_offset     p_remote_tp_rank
        (kv split no)
        --------------------------------
            0                 0      Worker0  ---- 1st half of KV ----> Worker0  [ KV Cache ]
                                                                        /
            1                 0      Worker1  ---- 2nd half of KV -----/

            0                 1      Worker2  ---- 1st half of KV ----> Worker1  [ KV Cache ]
                                                                        /
            1                 1      Worker3  ---- 2nd half of KV -----/


                                Decoder TP workers                     Prefix TP workers
                                  (world_size=4)                         (world_size=2)
                                                 tp_ratio = 4 // 2 = 2

        Considering the KV Caches, if P-Worker_i has cache size [2, num_blocksP, kv_heads, block_size, head_dim]
        then D-Worker_j has [2, num_blocksD, kv_heads//tp_ratio, block_size, head_dim]. Mind the "LBHNC" layout format.
        Assuming num_blocksD >= num_blocksP, D-Worker0 reads from P-Worker0 by preparing the kv_heads//tp_ratio
        first heads from all the slots of all the blocks. D-Worker1 will do the same, but reading the second split
        along the kv_heads dimension, and so forth until "tp_ratio" D TP workers have pulled from P-Worker0.

        Note that the above will also hold true for the homogeneous TP case, where tp_ratio evaluates to 1.

        Regarding MLA case, the cache is replicated across TP workers so the rank_offset will just always be 0
        so that the whole cache is shared by "tp_ratio" D TP workers.

        For Mamba hetero-TP, both tp_ratio > 0 (D_TP > P_TP) and
        tp_ratio < 0 (P_TP > D_TP) are supported by the 3-read transfer.
        """  # noqa: E501
        engine_id = nixl_agent_meta.engine_id
        # TODO re-evaluate refreshing for scaling/recovery
        if (0, remote_tp_rank) in self._remote_agents.get(engine_id, {}):
            logger.debug(
                "Remote agent with engine_id %s and rank"
                "%s already exchanged metadata, skip handshake.",
                engine_id,
                remote_tp_rank,
            )
            return self._remote_agents[engine_id][(0, remote_tp_rank)]

        assert self.transfer_topo is not None
        transfer_topo = self.transfer_topo
        # Number of physical regions registered locally (one per layer/tensor).
        num_local_regions = len(self.block_len_per_layer)
        if self._transfer_layer_region_indices:
            if self.block_size != nixl_agent_meta.block_size:
                raise NotImplementedError(
                    "Attention-HMA push requires identical P/D block sizes."
                )
            if remote_tp_size > transfer_topo.tp_size and not self.use_mla:
                raise NotImplementedError(
                    "Attention-HMA push does not support decode TP greater than "
                    "prefill TP yet"
                )
            self._align_remote_regions_by_layer(nixl_agent_meta)
        elif nixl_agent_meta.packed_member_layouts and not self._packed_member_layouts:
            # With HiSparse, P may be on BL* while D is LB*, as only indexer is on HBM.
            # TODO (NickLucche) we may consider not allowing this case at all (P BL*)
            # and just clear this function.
            self._split_remote_packed_rows(nixl_agent_meta)
        elif (
            self.pp_size > 1
            and len(nixl_agent_meta.kv_caches_base_addr) > num_local_regions
        ):
            # This worker holds a PP layer-slice; the PP=1 remote registered
            # the full model. Slice its regions to our layer window so the
            # logic below sees congruent local/remote lists.
            start = self._remote_region_offset
            end = start + num_local_regions
            assert len(nixl_agent_meta.kv_caches_base_addr) >= end
            nixl_agent_meta.kv_caches_base_addr = nixl_agent_meta.kv_caches_base_addr[
                start:end
            ]
            nixl_agent_meta.block_lens = nixl_agent_meta.block_lens[start:end]
            nixl_agent_meta.block_strides = nixl_agent_meta.block_strides[start:end]
            if nixl_agent_meta.region_num_blocks is not None:
                nixl_agent_meta.region_num_blocks = nixl_agent_meta.region_num_blocks[
                    start:end
                ]
            if nixl_agent_meta.region_group_ids is not None:
                nixl_agent_meta.region_group_ids = nixl_agent_meta.region_group_ids[
                    start:end
                ]
            if nixl_agent_meta.region_names is not None:
                nixl_agent_meta.region_names = nixl_agent_meta.region_names[start:end]
            if nixl_agent_meta.region_mem_types is not None:
                nixl_agent_meta.region_mem_types = nixl_agent_meta.region_mem_types[
                    start:end
                ]
            if nixl_agent_meta.region_dcp_sharded is not None:
                nixl_agent_meta.region_dcp_sharded = nixl_agent_meta.region_dcp_sharded[
                    start:end
                ]
        # Original per-region page lengths: draft head reads address P's pages.
        remote_page_lens = list(nixl_agent_meta.block_lens)
        remote_block_size = nixl_agent_meta.block_size
        sub_blocks = (
            self._sub_block_remote_meta(nixl_agent_meta, remote_dcp_size)
            if self._TRANSFER_MODE == "pull"
            else 1
        )
        if sub_blocks > 1:
            self._sub_block_peers.setdefault(
                engine_id,
                SubBlockPeer(sub_blocks, remote_page_lens, remote_block_size),
            )
        # The push WRITE path is not validated with split remote blocks.
        if self._has_mamba and self.use_mla and self._TRANSFER_MODE == "pull":
            self._split_remote_blocks(nixl_agent_meta, remote_tp_size)

        if (
            self._packed_member_layouts
            and not self._transfer_layer_region_indices
            and self._packed_member_layouts != nixl_agent_meta.packed_member_layouts
        ):
            # Whole rows transfer as one unit, so both sides must pack them alike.
            raise RuntimeError(
                "Packed KV block rows differ between P and D. Use the same "
                "VLLM_KV_CACHE_LAYOUT and block size on both sides."
            )

        ### Register remote engine in TransferTopology (idempotent).
        physical_blocks_per_logical = (
            nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        transfer_info = EngineTransferInfo(
            remote_tp_size=remote_tp_size,
            remote_block_size=nixl_agent_meta.block_size,
            remote_block_len=nixl_agent_meta.block_lens[0],
            remote_physical_blocks_per_logical=physical_blocks_per_logical,
            remote_dcp_size=remote_dcp_size,
        )
        transfer_topo.register_remote_engine(engine_id, transfer_info)
        logger.info("Transfer plan: %s", transfer_topo.describe(engine_id))

        self.tp_mappings[engine_id] = compute_tp_mapping(
            transfer_topology=transfer_topo,
            remote_tp_size=remote_tp_size,
            group_spec_types=self._group_spec_types,
            remote_dcp_size=remote_dcp_size,
            # Producers wait for every reader of a request, the draft's too.
            draft_kv_heads=(
                self._head_sharded_draft_kv_heads
                if self._head_sharded_draft_regions and self._head_sharded_draft_groups
                else None
            ),
        )
        if self._head_sharded_draft_regions:
            draft_plan = self.draft_tp_mappings[engine_id] = compute_tp_mapping(
                transfer_topology=transfer_topo,
                remote_tp_size=remote_tp_size,
                group_spec_types=self._group_spec_types,
                remote_dcp_size=remote_dcp_size,
                head_sharded_kv_heads=self._head_sharded_draft_kv_heads,
            )
            # Draft groups read their head slices from the draft's source ranks.
            plan = self.tp_mappings[engine_id]
            source_ranks_per_group = tuple(
                draft_plan.source_ranks_per_group[g]
                if g in self._head_sharded_draft_groups
                else ranks
                for g, ranks in enumerate(plan.source_ranks_per_group)
            )
            self.tp_mappings[engine_id] = replace(
                plan,
                source_ranks_per_group=source_ranks_per_group,
                all_source_ranks=tuple(sorted(set().union(*source_ranks_per_group))),
            )

        remote_agent_name = self.nixl_wrapper.add_remote_agent(
            nixl_agent_meta.agent_metadata
        )

        # Create dst descs and xfer side handles. TP workers have same #blocks
        # so we only register once per engine_id.
        # Example:
        # block_size_ratio > 1:
        # remote:               | 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|
        # local origin:|          0|          1|          8|         12|
        # local mapped:| 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|
        block_size_ratio = transfer_topo.block_size_ratio(nixl_agent_meta.block_size)

        if engine_id not in self.dst_num_blocks:
            num_remote_regions = len(nixl_agent_meta.kv_caches_base_addr)
            self.dst_num_blocks[engine_id] = nixl_agent_meta.num_blocks
            self.dst_region_num_blocks[engine_id] = (
                nixl_agent_meta.region_num_blocks
                or [nixl_agent_meta.num_blocks] * num_remote_regions
            )
            remote_region_group_ids = nixl_agent_meta.region_group_ids or (
                self.region_group_ids
                if len(self.region_group_ids) == num_remote_regions
                else [0] * num_remote_regions
            )
            self.dst_region_group_ids[engine_id] = remote_region_group_ids
            self.dst_uses_region_group_mapping[engine_id] = (
                len(set(self.dst_region_group_ids[engine_id])) > 1
            )
            self.dst_region_mem_types[engine_id] = (
                nixl_agent_meta.region_mem_types
                or [self.nixl_memory_type] * num_remote_regions
            )

        # Keep track of remote agent kv caches base addresses.
        self.kv_caches_base_addr[engine_id][remote_tp_rank] = (
            nixl_agent_meta.kv_caches_base_addr
        )
        self._validate_remote_agent_handshake(
            nixl_agent_meta, remote_tp_size, remote_dcp_size
        )

        # This is 1 when P and D `--tensor-parallel-size` match. Otherwise,
        # this is the ratio between the two sizes.
        tp_ratio = transfer_topo.tp_ratio(remote_tp_size)

        logger.debug(
            "Registering remote agent (%s, rank %s) memory regions with tp_ratio %s",
            engine_id,
            remote_tp_rank,
            tp_ratio,
        )

        plan = self.tp_mappings[engine_id]

        ### (Optional) Register a local handler at the remote engine's block
        ### granularity (remote/prefill blocks smaller than local).
        remote_block_size = nixl_agent_meta.block_size
        src_blocks_data = self.src_blocks_data
        if block_size_ratio > 1:
            if remote_block_size not in self.src_xfer_handles_by_block_size:
                handle, blocks_data = self.register_local_xfer_handler(
                    remote_block_size
                )
                self.src_xfer_handles_by_block_size[remote_block_size] = handle
                self.src_blocks_data_by_block_size[remote_block_size] = blocks_data
            src_blocks_data = self.src_blocks_data_by_block_size[remote_block_size]

        ### (Optional) Register local agent memory regions. MLA is not split.
        split_key = (tp_ratio, remote_block_size)
        if self._needs_split_local_xfer_handles(tp_ratio, plan) and (
            split_key not in self.src_xfer_handles_by_tp_ratio
        ):
            # Remote tp_size > local tp_size: read from multiple remote ranks.
            # Logically "split" own regions into per-source chunks. Hybrid
            # MLA+SSM also needs this path: MLA is replicated and read once,
            # while the SSM state is sharded across every remote TP rank.
            # We only do this once per remote (tp_size, block_size).
            self.src_xfer_handles_by_tp_ratio[split_key] = []
            if self._mixed_mem_types:
                self._dram_src_handles_by_tp_ratio[split_key] = []

            for handle_data in self._build_local_splits_from_plan(
                plan,
                src_blocks_data,
                self.num_descs * block_size_ratio,
                block_size_ratio,
                self.draft_tp_mappings.get(engine_id),
            ):
                if self._mixed_mem_types:
                    desc_is_dram = self._desc_is_dram_by_block_size[remote_block_size]
                    strided_is_dram = desc_is_dram[
                        self._strided_desc_starts(handle_data)
                    ]
                    if self._skip_dram_xfer:
                        dram_handle = None
                    else:
                        dram_handle = self.nixl_wrapper.prep_xfer_dlist(
                            "NIXL_INIT_AGENT",
                            handle_data[strided_is_dram],
                            mem_type="DRAM",
                        )
                    self._dram_src_handles_by_tp_ratio[split_key].append(dram_handle)
                    handle_data = handle_data[~strided_is_dram]
                handle = self.nixl_wrapper.prep_xfer_dlist(
                    "NIXL_INIT_AGENT", handle_data, mem_type=self.nixl_memory_type
                )
                self.src_xfer_handles_by_tp_ratio[split_key].append(handle)

        ### Register remote agent memory regions
        # With homogeneous TP, D pulls the whole kv cache from corresponding rank. With
        # heterogeneous TP, prepare the descriptors by splitting the P KV cache along
        # kv_head dim, of D worker's kv_head size (D>P).
        # Eg. PTP1 DTP2 => P0 KV:[block0-KV_0 | block0-KV_1..].

        # Register all remote blocks, but only the corresponding kv heads.
        split, padded = self._remote_block_split.get(engine_id, (1, False))
        if padded:
            chunks = self._padded_split_chunks(tp_ratio)
            region_splits = self._remote_region_split.get(engine_id)
            blocks_data = self._build_fa_remote_rows(
                nixl_agent_meta, split, chunks, region_splits
            )
            meta = nixl_agent_meta
            rows = [
                n // split
                for n in (
                    meta.region_num_blocks
                    or [meta.num_blocks] * len(meta.kv_caches_base_addr)
                )
            ]
            region_s = region_splits or (split,) * len(rows)
            self._check_remote_rows_in_pages(
                blocks_data,
                list(meta.kv_caches_base_addr),
                list(meta.block_strides),
                [n * s for n, s in zip(meta.block_lens, region_s, strict=True)],
                rows,
                [
                    r * split * (chunks[i] if chunks is not None else 1)
                    for i, r in enumerate(rows)
                ],
            )
            if chunks is not None:
                self._remote_region_chunks = {
                    **self._remote_region_chunks,
                    engine_id: chunks,
                }
                if chunks not in self._chunked_src_handles:
                    self._chunked_src_handles[chunks] = (
                        self._register_chunked_local_xfer_handler(chunks)
                    )
        else:
            blocks_data = self._build_fa_remote(
                plan,
                nixl_agent_meta,
                block_size_ratio,
            )
        logger.debug(
            "Created %s blocks for dst engine %s with remote rank %s and local rank %s",
            blocks_data[:, 4].sum(),
            engine_id,
            remote_tp_rank,
            self.tp_rank,
        )
        if self._has_mamba:
            logger.debug(
                "Registering remote Mamba blocks for engine %s rank %s",
                engine_id,
                remote_tp_rank,
            )
            mamba = self._build_mamba_remote(nixl_agent_meta, tp_ratio, transfer_info)
            blocks_data = np.concatenate([blocks_data, mamba])

        remote_mem_types = set(self.dst_region_mem_types[engine_id])
        if len(remote_mem_types) != 1:
            raise NotImplementedError(
                "NIXL pull does not yet support a mixed-memory producer"
            )
        remote_mem_type = remote_mem_types.pop()
        self.dst_xfer_side_handles[engine_id][remote_tp_rank] = (
            self.nixl_wrapper.prep_xfer_dlist(
                remote_agent_name, blocks_data, mem_type=remote_mem_type
            )
        )
        if engine_id in self._sub_block_peers and self._sub_block_draft_regions():
            self._register_draft_head_dlists(
                nixl_agent_meta,
                remote_agent_name,
                remote_tp_rank,
                remote_tp_size,
                remote_mem_type,
            )

        return remote_agent_name

    def _sub_block_draft_regions(self) -> list[int]:
        """The head-sharded draft regions a sub-block peer's pool blocks
        split, read per head (``_draft_head_dlists``). Slot-packed draft
        regions keep whole blocks and are read like an equal-block peer's."""
        return sorted(self._head_sharded_draft_regions - self._slot_region_indices)

    def _draft_head_dlists(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_rank: int,
        remote_tp_size: int,
    ) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        """Per local draft head ``j``, the local and remote Nx5 descs of a
        sub-block peer's head-sharded draft regions; None when
        ``remote_tp_rank`` does not hold this rank's draft heads.

        A draft page is ``[heads, tokens, bytes per token-head]``, so a local
        head's tokens of one remote sub-block are a contiguous run: remote
        block ``b`` of head ``h`` holds tokens ``[q T_D, (q + 1) T_D)`` at
        ``(h T_P + q T_D) c``. Local block ``i`` of head ``j`` is the
        ``j``-th ``T_D c`` run of its page. Desc ``k`` of region ``r`` sits
        at the region's offset plus the block id (remote: ``X b + q``).
        """
        engine_id = nixl_agent_meta.engine_id
        assert self.transfer_topo is not None
        total_heads = self._head_sharded_draft_kv_heads
        tp_size = self.transfer_topo.tp_size
        assert total_heads is not None
        if total_heads % tp_size or total_heads % remote_tp_size:
            raise NotImplementedError(
                "NIXL sub-block draft reads need the draft KV heads "
                f"({total_heads}) divisible by both TP sizes (local {tp_size}, "
                f"remote {remote_tp_size})"
            )
        local_heads = total_heads // tp_size
        remote_heads = total_heads // remote_tp_size
        first = self.tp_rank * local_heads - remote_tp_rank * remote_heads
        if not 0 <= first <= remote_heads - local_heads:
            return None
        peer = self._sub_block_peers[engine_id]
        sub_blocks, page_lens, remote_block = (
            peer.sub_blocks,
            peer.page_lens,
            peer.block_size,
        )
        local_block = self.block_size
        assert remote_block == sub_blocks * local_block
        region_num_blocks = nixl_agent_meta.region_num_blocks
        assert region_num_blocks is not None
        local_bases = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        local: list[list[np.ndarray]] = [[] for _ in range(local_heads)]
        remote: list[list[np.ndarray]] = [[] for _ in range(local_heads)]
        for r in self._sub_block_draft_regions():
            chunk = self.block_len_per_layer[r] // local_heads
            # Bytes per token-head: P's page over its heads and tokens.
            token_head, rest = divmod(page_lens[r], remote_heads * remote_block)
            if rest or chunk * local_heads != self.block_len_per_layer[r] or (
                chunk != local_block * token_head
            ):
                raise NotImplementedError(
                    f"NIXL sub-block draft reads: region {r} pages do not split "
                    f"by head (local page {self.block_len_per_layer[r]} for "
                    f"{local_heads} heads x {local_block} tokens, remote page "
                    f"{page_lens[r]} for {remote_heads} heads x {remote_block})"
                )
            for j in range(local_heads):
                local[j].append(
                    self._pack_strided_descs(
                        [
                            (
                                local_bases[r] + j * chunk,
                                chunk,
                                self.device_id,
                                self.block_stride_per_layer[r],
                                self.region_num_blocks[r],
                            )
                        ]
                    )
                )
                remote[j].append(
                    self._block_strided_descs(
                        nixl_agent_meta.kv_caches_base_addr[r]
                        + (first + j) * remote_block * token_head,
                        chunk,
                        nixl_agent_meta.block_strides[r],
                        region_num_blocks[r] // sub_blocks,
                        sub_blocks,
                        nixl_agent_meta.device_id,
                    )
                )
        return [np.concatenate(d) for d in local], [np.concatenate(d) for d in remote]

    def _register_draft_head_dlists(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_agent_name: str,
        remote_tp_rank: int,
        remote_tp_size: int,
        remote_mem_type: str,
    ) -> None:
        """Prepare the per-head draft dlists of a sub-block peer's rank (see
        ``_draft_head_dlists``), and the local ones once."""
        dlists = self._draft_head_dlists(
            nixl_agent_meta, remote_tp_rank, remote_tp_size
        )
        if dlists is None:
            return
        local, remote = dlists
        engine_id = nixl_agent_meta.engine_id
        regions = self._sub_block_draft_regions()
        region_num_blocks = nixl_agent_meta.region_num_blocks
        assert region_num_blocks is not None
        if not self._draft_head_src_handles:
            self._draft_head_region_offsets = np.cumsum(
                [0] + [self.region_num_blocks[r] for r in regions[:-1]]
            ).tolist()
            self._draft_head_src_handles = [
                self.nixl_wrapper.prep_xfer_dlist(
                    "NIXL_INIT_AGENT", descs, mem_type=self.nixl_memory_type
                )
                for descs in local
            ]
        peer = self._sub_block_peers[engine_id]
        peer.draft_region_offsets = np.cumsum(
            [0] + [region_num_blocks[r] for r in regions[:-1]]
        ).tolist()
        peer.draft_dst_handles[remote_tp_rank] = [
            self.nixl_wrapper.prep_xfer_dlist(
                remote_agent_name, descs, mem_type=remote_mem_type
            )
            for descs in remote
        ]

    @staticmethod
    def _set_ucx_env_defaults() -> None:
        """UCX defaults for KV transfers, set before the UCX backend is created;
        explicit settings win.

        Without GPUDirect RDMA (no nvidia_peermem, e.g. in containers) UCX
        stages GPU memory through host fragments. Its error-handling pipeline
        protocol for that moves ~14 GB/s per GPU; the fragmented copy-in /
        copy-out protocol reaches the NIC line rate (98 GB/s of 2 x 400 Gb/s,
        VR200 nodes). GPUDirect transfers use neither.

        With a per-rank NIC list (UCX_NET_DEVICES), UCX's GPU-NIC assignment
        splits those NICs among every GPU the process can see, so the rank's own
        GPU can get none and its GPU-memory lanes are dropped (VR200, UCX 1.23:
        3-5 GB/s per reader instead of 32, 0.1 GB/s between two such ranks).
        The list already names this rank's NICs: turn the assignment off.
        """
        os.environ.setdefault("UCX_RNDV_PIPELINE_ERROR_HANDLING", "n")
        if os.environ.get("UCX_NET_DEVICES"):
            os.environ.setdefault("UCX_GPU_NIC_ASSIGNMENT_MODE", "off")

    @staticmethod
    def _select_ucx_net_devices(spec: str | None, gpu: int | None = None) -> None:
        """Set UCX_NET_DEVICES for this rank from ``spec``: ``;``-separated
        ``<gpus>=<devices>`` entries, ``<gpus>`` a local CUDA device index or an
        inclusive range, e.g. ``"0-1=mlx5_0:1,mlx5_1:1;2-3=mlx5_6:1,mlx5_7:1"``;
        ``+`` also separates devices (for comma-split CLI lists). Ranks that no
        entry covers keep the inherited UCX_NET_DEVICES. ``<gpus>`` are node
        (physical) indices: a rank whose visible devices are masked, e.g. one
        process per attention-DP rank, still maps to its own NUMA-local NICs."""
        if not spec:
            return
        if gpu is None:
            gpu = torch.accelerator.current_device_index()
            with contextlib.suppress(Exception):
                gpu = current_platform.visible_device_id_to_physical_device_id(gpu)
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import nic_check

        if spec.strip() == "auto":
            # Node-derived list (rail gpu+1 of the data fabric), validated.
            devices = nic_check.select_and_check("auto", gpu)
            os.environ["UCX_NET_DEVICES"] = devices
            logger.info("NIXL: UCX_NET_DEVICES=%s for local GPU %d", devices, gpu)
            return
        for entry in spec.split(";"):
            gpus, _, devices = entry.strip().partition("=")
            lo, _, hi = gpus.partition("-")
            devices = devices.replace("+", ",")
            if devices and int(lo) <= gpu <= int(hi or lo):
                # A table written for another node class names absent NICs;
                # UCX would only warn and the handshakes would fail later.
                devices = nic_check.select_and_check(devices, gpu)
                os.environ["UCX_NET_DEVICES"] = devices
                logger.info("NIXL: UCX_NET_DEVICES=%s for local GPU %d", devices, gpu)
                return

    def _validate_hybrid_hetero_dcp(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_size: int,
        remote_dcp_size: int,
    ) -> None:
        """Hybrid MLA+Mamba peers with different DCP sizes (e.g. a TP8/DCP8
        prefiller feeding a TP16/DCP16 decoder).

        MLA KV is matched block by block by global DCP position
        (``_apply_dcp_prefix_caching``), which needs both sides fully DCP-sharded
        (DCP == TP), the same per-rank logical block size, and one of the
        interleave modes of ``_hetero_dcp_interleave_problem``. An interleave or
        mode mismatch, or any problem in pair mode, raises
        ``NixlPeerConfigMismatch``; in block mode the other problems only fail
        the handshake. Mamba state is not DCP-sharded and is read from the rank
        owning this rank's heads (``TPMapping`` SSM sources).
        """
        local_block = self.block_size * self._physical_blocks_per_logical_kv_block
        remote_block = (
            nixl_agent_meta.block_size
            * nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        local_interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        problems = []
        if not self.use_mla:
            problems.append("the attention layers must be MLA")
        if self.world_size < remote_tp_size:
            problems.append(
                f"local TP {self.world_size} must be >= remote TP {remote_tp_size}"
            )
        if self.dcp_size != self.world_size or remote_dcp_size != remote_tp_size:
            problems.append(
                "DCP must span TP on both sides "
                f"(local TP/DCP {self.world_size}/{self.dcp_size}, "
                f"remote {remote_tp_size}/{remote_dcp_size})"
            )
        if self.pcp_size > 1 or nixl_agent_meta.pcp_size > 1:
            problems.append("PCP is not supported")
        if local_block != remote_block:
            problems.append(
                f"per-rank block sizes differ (local {local_block}, remote "
                f"{remote_block}); set the same --block-size on both"
            )
        pair_mode = self._is_dcp_pair_peer(nixl_agent_meta, remote_dcp_size)
        interleave_problem = self._hetero_dcp_interleave_problem(
            nixl_agent_meta, remote_dcp_size
        )
        if interleave_problem is not None:
            problems.append(interleave_problem)
        if problems:
            fatal = pair_mode or interleave_problem is not None
            error = NixlPeerConfigMismatch if fatal else RuntimeError
            raise error(
                "Hybrid MLA+Mamba NIXL transfers with different DCP sizes "
                f"(local={self.dcp_size}, remote={remote_dcp_size}): "
                + "; ".join(problems)
                + "."
            )
        logger.info_once(
            "Hybrid MLA+Mamba NIXL transfer with heterogeneous DCP: local "
            "TP/DCP %d/%d, remote %d/%d, per-rank block %d, interleave %d (%s "
            "mode).",
            self.world_size,
            self.dcp_size,
            remote_tp_size,
            remote_dcp_size,
            local_block,
            local_interleave,
            "pair" if pair_mode else "block",
        )

    def _is_dcp_pair_peer(
        self, nixl_agent_meta: NixlAgentMetadata, remote_dcp_size: int
    ) -> bool:
        """Whether this decoder pulls from the peer in DCP pair mode: interleave
        1 on both sides, the same per-rank block, no PCP, local DCP = R x remote
        DCP with R a power of two (2, 4, ...), and pull mode with
        ``dcp_pair_exchange`` on. Partner decoder ranks then swap half-blocks
        after the reads, in log2(R) stages."""
        local_block = self.block_size * self._physical_blocks_per_logical_kv_block
        remote_block = (
            nixl_agent_meta.block_size
            * nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        local_interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        return (
            self._dcp_pair_exchange is True
            and self._TRANSFER_MODE == "pull"
            and local_interleave == 1
            # A DCP-1 peer never shards by its interleave.
            and (
                remote_dcp_size == 1
                or nixl_agent_meta.cp_kv_cache_interleave_size == 1
            )
            and self.dcp_size % remote_dcp_size == 0
            and _is_pow2_ratio(self.dcp_size // remote_dcp_size)
            and local_block == remote_block
            and self.pcp_size == nixl_agent_meta.pcp_size == 1
        )

    def _hetero_dcp_interleave_problem(
        self, nixl_agent_meta: NixlAgentMetadata, remote_dcp_size: int
    ) -> str | None:
        """Why peers with different DCP sizes cannot pair their attention
        blocks, or None when one of two modes applies.

        Block mode: each DCP-sharded side's interleave equals its per-rank
        block, so a block holds one interleave chunk and blocks match by global
        position. Pair mode: see ``_is_dcp_pair_peer``.
        """
        local_block = self.block_size * self._physical_blocks_per_logical_kv_block
        remote_block = (
            nixl_agent_meta.block_size
            * nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        local_interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        remote_interleave = nixl_agent_meta.cp_kv_cache_interleave_size
        block_mode = (self.dcp_size == 1 or local_interleave == local_block) and (
            remote_dcp_size == 1 or remote_interleave == remote_block
        )
        if block_mode or self._is_dcp_pair_peer(nixl_agent_meta, remote_dcp_size):
            return None
        return (
            "cp_kv_cache_interleave_size must equal the per-rank block size on "
            "each DCP-sharded side, or be 1 on both sides with the same per-rank "
            "block, no PCP, local DCP = remote DCP x 2^k (k >= 1), pull mode and "
            f"dcp_pair_exchange on (local: DCP {self.dcp_size}, PCP "
            f"{self.pcp_size}, interleave {local_interleave}, block {local_block}, "
            f"{self._TRANSFER_MODE} mode, dcp_pair_exchange "
            f"{'on' if self._dcp_pair_exchange else 'off'}; remote: DCP "
            f"{remote_dcp_size}, PCP {nixl_agent_meta.pcp_size}, interleave "
            f"{_describe_interleave(remote_interleave)}, block {remote_block})"
        )

    def _head_sharded_draft_dcp_problem(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_dcp_size: int,
        tp_ratio: int,
        block_size_ratio: int,
    ) -> str | None:
        """Why a head-sharded draft's KV cannot be pulled from a peer when
        either side runs DCP, or None.

        A drafter at DCP 1 (``_dcp_replicated_draft_groups``) holds every token
        of its heads on every rank: each rank reads its heads' slice from their
        owner by TP, its blocks paired by position from the end, whatever the
        DCP sizes. That needs the peer's draft unsharded too, local TP >= remote
        TP and, unless TP and DCP sizes match, equal blocks. Any other draft KV
        pairs ranks 1:1, so needs equal TP and DCP sizes.
        """
        homogeneous = tp_ratio == 1 and self.dcp_size == remote_dcp_size
        replicated_regions = {
            region
            for g in self._dcp_replicated_draft_groups
            for region in self._group_region_indices[g] or ()
        }
        if not self._head_sharded_draft_regions <= replicated_regions:
            if homogeneous:
                return None
            return "a draft that DCP shards needs equal TP and DCP sizes"
        if self._TRANSFER_MODE != "pull" and not homogeneous:
            return "push mode pairs ranks 1:1, so needs equal TP and DCP sizes"
        remote_sharded = nixl_agent_meta.region_dcp_sharded
        if remote_sharded is None:
            if homogeneous:
                # The peer runs the same TP and DCP sizes, so lays it out alike.
                return None
            return "the peer does not advertise its DCP-sharded regions (older peer)"
        sharded = sorted(
            region
            for region in replicated_regions
            if region >= len(remote_sharded) or remote_sharded[region]
        )
        if remote_dcp_size > 1 and sharded:
            return (
                f"DCP shards the peer's draft regions {sharded}, which hold every "
                "token on this rank (the drafter must run at DCP 1 on both sides)"
            )
        if tp_ratio < 0:
            return "local TP must be >= remote TP"
        if block_size_ratio != 1 and not homogeneous:
            return (
                f"the per-rank blocks differ (local {self.block_size}, remote "
                f"{nixl_agent_meta.block_size} tokens)"
            )
        return None

    def _validate_mamba_state_geometry(self, nixl_agent_meta: NixlAgentMetadata):
        """Fail the handshake when the peers' Mamba state pages differ.

        The state is sharded over TP on dim 0, so dim 0 is compared as a global
        size and every other dim must match. Conv rows count the speculative
        columns, so e.g. a draft-length-3 prefiller paired with a draft-length-7 decoder is rejected
        here instead of transferring misaligned conv state.
        """
        local = self._mamba_state_geometry
        remote = nixl_agent_meta.mamba_state_geometry
        if local is None:
            return
        if remote is None:
            logger.warning(
                "Remote engine %s does not advertise its Mamba state geometry; "
                "skipping the check.",
                nixl_agent_meta.engine_id,
            )
            return
        local_tp, local_shapes, local_dtypes = local
        remote_tp, remote_shapes, remote_dtypes = remote
        local_global = [[s[0] * local_tp, *s[1:]] for s in local_shapes]
        remote_global = [[s[0] * remote_tp, *s[1:]] for s in remote_shapes]
        if local_global != remote_global or list(local_dtypes) != list(remote_dtypes):
            raise RuntimeError(
                "NIXL handshake with engine "
                f"{nixl_agent_meta.engine_id} rejected: Mamba state geometry "
                f"differs (global shapes local {local_global} vs remote "
                f"{remote_global}; dtypes local {list(local_dtypes)} vs remote "
                f"{list(remote_dtypes)}). Conv rows include the speculative "
                "columns: check that both sides use the same "
                "num_speculative_tokens and mamba_ssm_cache_dtype."
            )

    def _validate_remote_agent_handshake(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_size: int,
        remote_dcp_size: int = 1,
    ):
        """Validate the remote agent handshake metadata ensuring the
        invariants hold true.
        """
        remote_engine_id = nixl_agent_meta.engine_id

        assert self.transfer_topo is not None
        remote_info = self.transfer_topo.get_engine_info(remote_engine_id)
        assert remote_info.remote_tp_size == remote_tp_size
        assert remote_info.remote_dcp_size == remote_dcp_size
        # DCP sizes must divide one another; this is what keeps the
        # read-slicing math in pull_worker a closed form.
        assert (
            self.dcp_size % remote_dcp_size == 0 or remote_dcp_size % self.dcp_size == 0
        ), (
            f"DCP sizes must divide one another: local={self.dcp_size}, "
            f"remote={remote_dcp_size} (engine {remote_engine_id})."
        )
        if self.dcp_size != remote_dcp_size:
            if self._has_mamba:
                self._validate_hybrid_hetero_dcp(
                    nixl_agent_meta, remote_tp_size, remote_dcp_size
                )
            elif problem := self._hetero_dcp_interleave_problem(
                nixl_agent_meta, remote_dcp_size
            ):
                raise NixlPeerConfigMismatch(
                    "NIXL transfers with different DCP sizes (local="
                    f"{self.dcp_size}, remote={remote_dcp_size}): {problem}."
                )
        if self._has_mamba:
            self._validate_mamba_state_geometry(nixl_agent_meta)

        tp_ratio = self.transfer_topo.tp_ratio(remote_tp_size)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            nixl_agent_meta.block_size
        )
        # num_kv_heads > tp_size with P_TP > D_TP not supported for non-mamba.
        # Mamba models can have replicated FA KV with tp_ratio < 0.
        # MLA models do not need to handle kv replication.
        if not self.use_mla and not self._has_mamba:
            assert not (
                tp_ratio < 0 and self.transfer_topo.is_kv_replicated(remote_engine_id)
            )
        has_draft_regions = bool(self._head_sharded_draft_regions)
        draft_local_heads = draft_remote_heads = 1
        if has_draft_regions:
            assert self._head_sharded_draft_kv_heads is not None
            draft_local_heads = max(
                1, self._head_sharded_draft_kv_heads // self.transfer_topo.tp_size
            )
            draft_remote_heads = max(
                1, self._head_sharded_draft_kv_heads // remote_tp_size
            )
            # A hybrid target already reads its SSM state from every source
            # rank, so the draft's heads can be gathered from them too.
            if tp_ratio < 0 and not self._has_mamba:
                raise NotImplementedError(
                    "NIXL head-sharded draft KV under an MLA target requires "
                    "local TP >= remote TP (unless the target is hybrid): "
                    f"local TP={self.transfer_topo.tp_size}, "
                    f"remote TP={remote_tp_size}, "
                    f"local DCP={self.dcp_size}, remote DCP={remote_dcp_size}, "
                    f"transfer_mode={self._TRANSFER_MODE}."
                )
            if (self.dcp_size > 1 or remote_dcp_size > 1) and (
                problem := self._head_sharded_draft_dcp_problem(
                    nixl_agent_meta, remote_dcp_size, tp_ratio, block_size_ratio
                )
            ):
                # Pair mode keeps no per-request fallback (see
                # _validate_hybrid_hetero_dcp).
                error = (
                    NixlPeerConfigMismatch
                    if self._is_dcp_pair_peer(nixl_agent_meta, remote_dcp_size)
                    else NotImplementedError
                )
                raise error(
                    "NIXL head-sharded draft KV under an MLA target with DCP "
                    f"(local TP/DCP {self.transfer_topo.tp_size}/{self.dcp_size}, "
                    f"remote {remote_tp_size}/{remote_dcp_size}, "
                    f"transfer_mode={self._TRANSFER_MODE}): {problem}."
                )

        remote_physical_per_logical = (
            nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        if (
            (self.dcp_size > 1 or remote_dcp_size > 1)
            and self.region_group_ids
            and self.region_group_ids != self.dst_region_group_ids[remote_engine_id]
            and (
                self._physical_blocks_per_logical_kv_block != 1
                or remote_physical_per_logical != 1
            )
        ):
            raise NotImplementedError(
                "DCP region pulls require matching logical and physical block sizes"
            )
        if (
            self._has_mamba
            and remote_physical_per_logical
            != self._physical_blocks_per_logical_kv_block
            and self.vllm_config.cache_config.enable_prefix_caching
            # Pulls from remote blocks split into local-block units pair them
            # by token position (_align_split_block_ids).
            and not (
                remote_engine_id in self._remote_block_split
                and nixl_agent_meta.block_size == self.block_size
            )
        ):
            raise RuntimeError(
                "Prefix caching with heterogeneous physical_blocks_per_logical "
                "is not supported for Mamba hybrid models. "
                f"Local: {self._physical_blocks_per_logical_kv_block}, "
                f"Remote: {remote_physical_per_logical}. "
                "Disable prefix caching with --disable-prefix-caching."
            )

        if block_size_ratio != 1:
            # Heterogeneous block sizes transfer at remote-block granularity;
            # the untransferred tail of the last local attention block is
            # zeroed in the receive post-process, and mamba state pages
            # transfer 1:1 (never sub-split).
            assert not self.use_host_buffer, (
                "Heterogeneous block sizes are not supported with host buffer"
            )
        kv_cache_layout = (
            self.kv_cache_layout
            if not self.use_host_buffer
            else self.host_buffer_kv_cache_layout
        )
        if not self.use_mla and nixl_agent_meta.kv_cache_layout != kv_cache_layout:
            if (
                self.kv_transfer_config.enable_permute_local_kv
                and nixl_agent_meta.kv_cache_layout == "LBHNC"
                and kv_cache_layout == "LBNHC"
            ):
                logger.info(
                    "Remote is LBHNC and local is LBNHC, enabled additional permute "
                    "on local device KV."
                )
                assert not self._is_hma_required, (
                    "HMA does not support block size post processing"
                )
                self.enable_permute_local_kv = True
            else:
                raise RuntimeError(
                    "Heterogeneous TP expects same kv_cache_layout (local "
                    f"{kv_cache_layout}, remote {nixl_agent_meta.kv_cache_layout}). "
                    "Or enable experimental feature to receive LBHNC into a local "
                    "LBNHC cache by setting 'enable_permute_local_kv'=True "
                    "in --kv-transfer-config."
                )
        # if remote_agent used attn is not same as local,
        # hint heterogenuous attn post process
        if (
            nixl_agent_meta.attn_backend_name != self.backend_name
            and self.backend_name in ["CPU_ATTN"]
        ):
            if self._is_hma_required:
                raise RuntimeError(
                    "heterogeneous attn post process is not supported with HMA"
                )
            logger.info(
                "[Experimental] CPU_ATTN backend is used, "
                "hint heterogeneous attn post process"
            )
            self.enable_heterogeneous_attn_post_process = True

        # Heterogeneous TP requires head-splitting, which only works with
        # block-contiguous layouts (e.g. LBHNC). MLA and replicated-KV cases
        # don't split on heads. Mamba doesn't support heterogeneous TP.
        if (
            abs(tp_ratio) != 1
            and not self.use_mla
            and not self.transfer_topo.is_kv_replicated(remote_engine_id)
            and not KVCacheLayout[kv_cache_layout].is_block_contiguous
            and not self.enable_permute_local_kv
        ):
            raise RuntimeError(
                "Heterogeneous TP head-dimension splitting requires contiguous heads. "
                "Use a block-contiguous layout (e.g. LBHNC) on the prefill side."
            )
        # The MLA exemption above does not cover a head-sharded draft, which
        # slices the prefill draft block by head.
        if (
            has_draft_regions
            and draft_remote_heads != draft_local_heads
            and (
                nixl_agent_meta.kv_cache_layout != kv_cache_layout
                or not KVCacheLayout[kv_cache_layout].is_block_contiguous
            )
        ):
            raise RuntimeError(
                "Head-sharded draft KV under an MLA target needs the same "
                "block-contiguous kv_cache_layout (e.g. LBHNC) on prefill and "
                f"decode, got local={kv_cache_layout}, "
                f"remote={nixl_agent_meta.kv_cache_layout}."
            )

        # NVFP4 pages store all heads' data before all heads' scales, so a
        # head's bytes are not a contiguous slice of the page.
        if (
            not self.use_mla
            and self.transfer_topo.local_physical_heads
            != max(1, self.transfer_topo.total_num_kv_heads // remote_tp_size)
            and any(
                isinstance(spec, AttentionSpec) and spec.kv_quant_mode.is_nvfp4
                for spec in self._layer_specs.values()
            )
        ):
            raise RuntimeError(
                "NIXL KV-head re-sharding is not supported for NVFP4 KV cache "
                f"(local TP {self.transfer_topo.tp_size}, remote TP "
                f"{remote_tp_size}). Use matching TP sizes on prefill and decode."
            )

        # Per-region block_len validation enforcing the P/D invariant.
        # REPLICATE regions (MLA, or a whole-model MLA / replicated-KV transfer)
        # only allow the number of blocks to differ; SPLIT regions scale with
        # the per-rank KV head ratio rather than the raw tp_ratio, because GQA
        # replication caps per-rank heads at 1 when tp > total_kv_heads
        # (issue #45330). Mamba uses the ssm_sizes counterpart, so skip here.
        local_regions = self._transfer_layer_region_indices or range(
            len(self.block_len_per_layer)
        )
        if self._has_mamba and self.use_mla:
            # Hybrid MLA+SSM (e.g. KimiLinear's KDA+MLA): regions are
            # kernel-granularity views of the mamba-unified page. The MLA
            # per-token page is TP-independent, so the block lengths must
            # match up to the kernel block size ratio even under
            # heterogeneous TP (remote kernel blocks may be smaller).
            # SSM geometry is validated via ssm_sizes/conv offsets instead.
            # A head-sharded draft's blocks also scale with its heads per rank.
            local_lens = self.block_len_per_layer
            remote_lens = [
                block_len * block_size_ratio * draft_local_heads // draft_remote_heads
                if i in self._head_sharded_draft_regions
                else block_len * block_size_ratio
                for i, block_len in enumerate(nixl_agent_meta.block_lens)
            ]
            if self._has_packed_cache:
                # Block-outermost pages: an SSM region is the per-rank state, which
                # scales with 1/TP. With the same KV cache groups (see
                # VLLM_PACKED_KV_STATE_GROUPS) both sides register the same
                # regions in the same order; compare the attention ones.
                assert len(local_lens) == len(remote_lens), (
                    "Hybrid packed KV caches must register the same regions on P "
                    "and D (VLLM_PACKED_KV_STATE_GROUPS must match): "
                    f"local={local_lens}, remote={nixl_agent_meta.block_lens}."
                )
                ssm = set(self._ssm_region_indices)
                local_lens = [n for i, n in enumerate(local_lens) if i not in ssm]
                remote_lens = [n for i, n in enumerate(remote_lens) if i not in ssm]
            assert local_lens == remote_lens, (
                "Hybrid MLA kernel-granularity block lengths must match "
                f"between P and D (block_size_ratio={block_size_ratio}): "
                f"local={self.block_len_per_layer}, "
                f"remote={nixl_agent_meta.block_lens}."
            )
        elif not self._has_mamba:
            assert len(local_regions) == len(nixl_agent_meta.block_lens), (
                "Number of KV layers must match between prefill and decode"
            )
            model_replicated = self.use_mla or self.transfer_topo.is_kv_replicated(
                remote_engine_id
            )
            total_kv_heads = self.transfer_topo.total_num_kv_heads
            for i, region_idx in enumerate(local_regions):
                local_len = self.block_len_per_layer[region_idx]
                remote_len = nixl_agent_meta.block_lens[i]
                if region_idx in self._head_sharded_draft_regions:
                    replicated = False
                    local_heads = draft_local_heads
                    remote_heads = draft_remote_heads
                else:
                    replicated = model_replicated or self._is_region_replicated(
                        region_idx
                    )
                    local_heads = self.transfer_topo.local_physical_heads
                    remote_heads = max(1, total_kv_heads // remote_tp_size)
                if replicated:
                    assert local_len // block_size_ratio == remote_len, (
                        "KV cache sizes must match between P and D when "
                        f"replicated (region {i}: local={local_len}, "
                        f"remote={remote_len}, bsr={block_size_ratio})."
                    )
                elif tp_ratio > 0:
                    assert (
                        remote_len
                        == (local_len * remote_heads // local_heads) // block_size_ratio
                    ), (
                        f"SPLIT region {i}: remote P KV block_len {remote_len} "
                        f"must equal local {local_len} * remote_heads "
                        f"{remote_heads} // local_heads {local_heads} "
                        f"// block_size_ratio {block_size_ratio}."
                    )
                else:
                    assert block_size_ratio == 1, (
                        "Different local/remote block sizes are not supported "
                        "when P TP > D TP."
                    )
                    assert remote_len == local_len * remote_heads // local_heads, (
                        f"SPLIT region {i}: remote P KV block_len {remote_len} "
                        f"must equal local {local_len} * remote_heads "
                        f"{remote_heads} // local_heads {local_heads}."
                    )

        # TP workers that handhshake with same remote have same #blocks.
        assert self.dst_num_blocks[remote_engine_id] == nixl_agent_meta.num_blocks
        assert len(nixl_agent_meta.kv_caches_base_addr) == len(local_regions)
        num_remote_regions = len(nixl_agent_meta.kv_caches_base_addr)
        if nixl_agent_meta.region_num_blocks is not None:
            assert len(nixl_agent_meta.region_num_blocks) == num_remote_regions
        assert len(nixl_agent_meta.block_strides) == num_remote_regions
        assert all(
            stride >= block_len
            for stride, block_len in zip(
                nixl_agent_meta.block_strides,
                nixl_agent_meta.block_lens,
                strict=True,
            )
        )
        if nixl_agent_meta.region_group_ids is not None:
            assert len(nixl_agent_meta.region_group_ids) == num_remote_regions
        if nixl_agent_meta.region_names is not None:
            expected_names = (
                list(self._transfer_layer_names)
                if self._transfer_layer_names
                else self.region_names
            )
            assert nixl_agent_meta.region_names == expected_names, (
                "NIXL transfer regions must name the same model caches in the "
                "same order"
            )
        if nixl_agent_meta.region_mem_types is not None:
            assert len(nixl_agent_meta.region_mem_types) == num_remote_regions

    def sync_recved_kv_to_device(self, req_id: str, meta: ReqMeta):
        """Copy recved kv from host buffer to device."""
        assert self.use_host_buffer
        assert self.copy_blocks is not None

        local_block_ids = meta.local_physical_block_ids
        # Every KV cache group allocates from the same BlockPool, so block ids
        # are unique across groups and the per-group copies can be issued as one.
        block_ids = [block_id for group in local_block_ids for block_id in group]
        # The h2d block copy below is intentionally synchronous.
        with gpu_sync_allowed():
            self.copy_blocks(
                self.host_xfer_buffers,
                self.device_kv_caches,
                block_ids,
                block_ids,
                "h2d",
            )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "synced recved kv of request[%s] to device kv buffer,"
                "local_block_ids: %s. ",
                req_id,
                ",".join(map(str, local_block_ids)),
            )

    def save_kv_to_host(self, metadata: NixlConnectorMetadata):
        """Copy kv from device to host buffer."""
        assert self.use_host_buffer
        assert self.copy_blocks is not None

        # The d2h block copies below are intentionally synchronous.
        with gpu_sync_allowed():
            for req_id, meta in metadata.reqs_to_save.items():
                meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                    self._dsa_dp_local_block_ids(meta.local_block_ids),
                    self._physical_blocks_per_logical_kv_block,
                )
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "save_load_kv for request[%s] to host xfer buffer."
                        "local_block_ids: %s. ",
                        req_id,
                        ",".join(map(str, meta.local_physical_block_ids)),
                    )
                # blocking
                block_ids = [
                    block_id
                    for group in meta.local_physical_block_ids
                    for block_id in group
                ]
                self.copy_blocks(
                    self.device_kv_caches,
                    self.host_xfer_buffers,
                    block_ids,
                    block_ids,
                    "d2h",
                )

    def post_process_device_kv_on_receive(
        self,
        block_size_ratio: int,
        block_ids_list: list[tuple[int, list[int], int]],
        convert: bool = True,
    ):
        """Post process device kv cache after receiving from remote.

        3 types of conversion supported (``convert``):
            * kv_cache_postprocess_layout => convert from HND to NHD
            * kv_cache_postprocess_blksize => convert from small block size
              to large block size
            * kv_cache_postprocess_blksize_and_layout => convert from small
              block size to large block size and convert from HND to NHD

        The transfer only covers ``covered_sub_blocks`` remote-sized
        sub-blocks of each request's local attention blocks; the rest was
        clipped, either by remote-block pairing (block-size ratio) or by the
        hetero-ppl front trim in ``_apply_prefix_caching``. Those blocks were
        excluded from the scheduler's alloc-time KV zeroing (which would race
        the RDMA write), so everything past the covered range is zeroed here.
        Stale bytes would otherwise surface as garbage or NaNs once decode
        grows into the untransferred tail.
        """
        if len(self.device_kv_caches) == 0:
            return
        assert block_size_ratio >= 1, "Only nP < nD supported currently."
        assert self.transfer_topo is not None
        if not convert:
            logger.debug(
                "Post-processing device kv cache on receive by zeroing "
                "untransferred blocks."
            )
        elif self.enable_permute_local_kv and block_size_ratio > 1:
            logger.debug(
                "Post-processing device kv cache on receive by converting "
                "block_size with %sx bigger and permuting layout from HND"
                " to NHD.",
                block_size_ratio,
            )
        elif self.enable_permute_local_kv:
            logger.debug(
                "Post-processing device kv cache on receive by permuting layout"
                "from HND to NHD."
            )
        else:
            logger.debug(
                "Post-processing device kv cache on receive by converting "
                "block_size with %sx bigger.",
                block_size_ratio,
            )

        for group, block_ids, covered_sub_blocks in block_ids_list:
            attn_caches = [
                self.device_kv_caches[name]
                for name in self.kv_cache_config.transfer_groups[group].layer_names
            ]
            # Blocks the transfer didn't write: the token tail of the last
            # partially covered block, then everything beyond it.
            covered_blocks, sub_blocks_in_last = divmod(
                covered_sub_blocks, block_size_ratio
            )
            first_stale = covered_blocks + (1 if sub_blocks_in_last else 0)
            has_stale = first_stale < len(block_ids)
            indices = None
            if convert or has_stale:
                indices = async_tensor_h2d(block_ids, attn_caches[0].device, torch.long)

            if convert:
                for cache in attn_caches:
                    if self.enable_permute_local_kv:
                        kv_postprocess_blksize_and_layout_on_receive(
                            cache, indices, block_size_ratio
                        )
                    elif KVCacheLayout[self.kv_cache_layout].is_block_contiguous:
                        # Token-major blocks get the sub-blocks in token order.
                        kv_postprocess_blksize_on_receive(
                            cache, indices, block_size_ratio
                        )

            if sub_blocks_in_last:
                last_block_id = block_ids[covered_blocks]
                for cache in attn_caches:
                    # Attention caches are [B, H, N, C]: tokens on dim 2.
                    sub_block_tokens = cache.shape[2] // block_size_ratio
                    zero_from = sub_blocks_in_last * sub_block_tokens
                    cache[last_block_id, :, zero_from:].zero_()
            if has_stale:
                assert indices is not None
                stale_ids = indices[first_stale:]
                for cache in attn_caches:
                    cache.index_fill_(0, stale_ids, 0)

    def post_process_device_kv_on_receive_heterogeneous_attn(
        self, block_ids: list[int]
    ):
        """Post process device kv cache after receiving from remote
        for heterogeneous attention.
        """
        assert self.enable_heterogeneous_attn_post_process

        indices = torch.tensor(block_ids, device=self.device_type, dtype=torch.long)

        for _, cache_or_caches in self.device_kv_caches.items():
            current_platform.pack_kv_cache(
                kv_cache=cache_or_caches,
                indices=indices,
            )

    def _leaves_dram_xfer_to_rank0(self) -> bool:
        """Whether this rank leaves the DRAM regions' NIXL work to TP rank 0.

        A HiSparse host pool shared by the local TP ranks (one mmap per DP
        rank) is registered with NIXL and filled by TP rank 0 alone: every
        rank would otherwise register the same pages on every NIC and READ the
        same host KV into them. Private pools are unaffected.
        """
        if not (
            self._mixed_mem_types and self.kv_cache_config.hisparse_shared_host_pool
        ):
            return False
        skip = self.tp_rank != 0
        logger.info(
            "HiSparse host pool: NIXL DRAM registration and reads on TP rank 0 "
            "only (tp_rank=%d, skip=%s)",
            self.tp_rank,
            skip,
        )
        return skip

    def _build_page_zeroer(self) -> PageZeroer | None:
        """Segment table over the device views of every attention group."""
        caches_by_group: dict[int, list[torch.Tensor]] = {}
        flat_page_bytes: dict[int, int | None] = {}
        for g, group in enumerate(self.kv_cache_config.transfer_groups):
            spec = group.kv_cache_spec
            if (
                not _is_attention_spec(get_representative_spec_type(spec))
                or group.host_resident
            ):
                continue
            caches = [
                self.device_kv_caches[name]
                for name in group.layer_names
                if name in self.device_kv_caches
                and self.device_kv_caches[name].device.type != "cpu"
            ]
            if not caches:
                continue
            caches_by_group[g] = caches
            # Only a flat 1-D view needs it, as registration does.
            flat_page_bytes[g] = (
                spec.page_size_bytes // self._physical_blocks_per_logical_kv_block
            )
        if not caches_by_group:
            return None
        return PageZeroer(caches_by_group, flat_page_bytes)

    def _queue_unwritten_zeroing(
        self,
        req_id: str,
        meta: ReqMeta,
        written: list[set[int]],
        block_size_ratio: int,
    ) -> None:
        """Queue the attention blocks the posted reads of a pull leave unwritten.

        The scheduler skipped their alloc-time zeroing, since the pull was to
        fill them. The reads never touch them, so they can be zeroed now, while
        the transfer is in flight. With a host buffer they are deferred: the
        h2d sync at completion would copy the stale host pages back.
        """
        if self._page_zeroer is None:
            return
        local = meta.local_physical_block_ids
        ids = {
            g: blocks
            for g in self._page_zeroer.groups
            if g < len(local)
            and (blocks := unwritten_blocks(local[g], written[g], block_size_ratio))
        }
        if not ids:
            return
        if self.use_host_buffer:
            meta.unwritten_blocks = ids
            return
        for g, blocks in ids.items():
            self._unwritten_batch.setdefault(g, []).extend(blocks)
        self._fresh_zeroed_reqs.add(req_id)

    def _flush_unwritten_zeroing(self) -> None:
        """Zero the queued blocks in one launch per group, off the main stream."""
        if self._page_zeroer is None or not self._unwritten_batch:
            return
        batch, self._unwritten_batch = self._unwritten_batch, {}
        logger.info_once(
            "NIXL pull: zeroing local attention blocks the pull leaves unwritten "
            "(first batch: %d kernel blocks)",
            sum(len(ids) for ids in batch.values()),
        )
        self._page_zeroer.zero_async(batch)

    def _zero_attention_blocks(self, block_ids: BlockIds) -> None:
        """Zero every attention block of a request (failed pull)."""
        if self._page_zeroer is None or not block_ids:
            return
        self._page_zeroer.zero(
            {g: block_ids[g] for g in self._page_zeroer.groups if g < len(block_ids)}
        )

    def _zero_region_blocks(self, block_ids: BlockIds) -> None:
        """Clear clipped physical pages in their owning region only."""
        if not any(block_ids):
            return
        bases = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        for region, blocks in enumerate(block_ids):
            if not blocks:
                continue
            if self._skip_dram_xfer and self.region_mem_types[region] == "DRAM":
                # The shared pool is rank 0's to write.
                continue
            cache = self.device_kv_caches[self.region_names[region]]
            storage = cache.untyped_storage()
            pages = torch.empty(0, dtype=torch.uint8, device=cache.device).set_(
                storage,
                bases[region] - storage.data_ptr(),
                (self.region_num_blocks[region], self.block_len_per_layer[region]),
                (self.block_stride_per_layer[region], 1),
            )
            for block in blocks:
                pages[block].zero_()

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Get transfers that completed on this specific worker.

        The scheduler process (via the MultiprocExecutor) will use this output
        to track which workers are done.
        """
        self._raise_peer_config_mismatch()
        assert self.transfer_topo is not None
        self._log_pull_retry_summary()
        if self._early_release:
            self._start_early_release_poller()
            done_sending = self._take_early_fallback()
        else:
            done_sending = self._get_new_notifs()
        done_recving, newly_failed = self._pop_done_transfers(self._recving_transfers)
        if newly_failed:
            self._recv_failures.update(newly_failed)

        done_sending.update(self._replicated_pcp_done_sending)
        self._replicated_pcp_done_sending.clear()

        # Process receive failures reported by background threads. Each
        # producer already recorded a specific metric (handshake or
        # notification), so only the failure bookkeeping runs here.
        while not self._failed_recv_reqs.empty():
            try:
                req_id = self._failed_recv_reqs.get_nowait()
            except queue.Empty:
                break
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )

        failed_recv_reqs: set[ReqId] = set()
        if self._recv_failures:
            # Keep failure bookkeeping independent of healthy request count.
            for req_id in tuple(self._recv_failures):
                if req_id not in self._recving_metadata:
                    self._recv_failures.remove(req_id)
                    if self._pull_retry_disconnect:
                        self._disconnect_failed_reqs.pop(req_id, None)
                        self._pull_retry_attempted.discard(req_id)
                elif req_id not in self._recving_transfers:
                    self._recv_failures.remove(req_id)
                    # All of its reads have drained: retry a remote disconnect
                    # once instead of reporting the failure.
                    if self._should_retry_pull(req_id):
                        self._schedule_pull_retry(req_id)
                        # Drained, so _pop_done_transfers listed it as done.
                        done_recving.discard(req_id)
                        continue
                    if self._pull_retry_disconnect:
                        self._disconnect_failed_reqs.pop(req_id, None)
                    failed_recv_reqs.add(req_id)
            done_recving.update(failed_recv_reqs)
        if done_recving and self._pull_retry_disconnect:
            self._pull_retry_attempted.difference_update(done_recving)

        self._gate_on_remote_lease(done_recving, failed_recv_reqs)

        if len(done_sending) > 0 or len(done_recving) > 0:
            logger.debug(
                "Rank %s, get_finished: %s requests done sending "
                "and %s requests done recving (%s failed)",
                self.tp_rank,
                len(done_sending),
                len(done_recving),
                len(failed_recv_reqs),
            )

        block_ids_for_blocksize_post_process = defaultdict(list)
        block_ids_for_heterogeneous_attn_post_process = list[list[int]]()
        direct_device_recving = set[str]()
        for req_id in done_recving:
            # clean up metadata for completed requests
            meta = self._recving_metadata.pop(req_id, None)
            assert meta is not None, f"{req_id} not found in recving_metadata list"

            # Skip KV sync and post-processing for failed requests
            if req_id in failed_recv_reqs:
                if self._lease_pinned(meta):
                    # Nothing of ours reads P any more: release the pinned
                    # blocks now instead of after kv_lease_pin_s.
                    self._send_pending_recv_notifs(req_id)
                else:
                    self._pending_recv_notifs.pop(req_id, None)
                # Every page may be partly written or not written at all. The
                # scheduler recomputes them; zero them so no stale byte
                # survives into a block it keeps or reallocates for a load.
                self._zero_attention_blocks(meta.local_physical_block_ids)
                # TODO (NickLucche) handle failed transfer for HMA.
                if not self._is_hma_required:
                    self._invalid_block_ids.put(set(meta.local_block_ids[0]))
                logger.warning(
                    "Skipping KV post-processing for failed request %s",
                    req_id,
                )
                continue

            self._send_pending_recv_notifs(req_id)
            assert meta.remote is not None
            if self.use_host_buffer:
                self.sync_recved_kv_to_device(req_id, meta)

            direct_device_recving.add(req_id)

            if meta.region_blocks_to_zero is not None:
                # P/D group positions differ. Use the actual region read plan,
                # including any local allocation padding the read did not cover.
                self._zero_region_blocks(meta.region_blocks_to_zero)
                continue

            if meta.unwritten_blocks and self._page_zeroer is not None:
                # Host buffer: the sync above restored the stale pages.
                self._page_zeroer.zero(meta.unwritten_blocks)

            # Post processing for heteroblocksize/layout. Whole blocks the
            # transfer left unwritten were zeroed when its reads were posted;
            # this also zeroes the token tail of a block the remote-sized
            # sub-blocks (block_size_ratio > 1) cover only in part.
            remote_info = self.transfer_topo.get_engine_info(meta.remote.engine_id)
            block_size_ratio = self.transfer_topo.block_size_ratio(
                remote_info.remote_block_size
            )
            if block_size_ratio > 1 or self.enable_permute_local_kv:
                for g, local_group in enumerate(meta.local_physical_block_ids):
                    if not local_group or _is_ssm_spec(self._group_spec_types[g]):
                        continue
                    # Number of remote-sized sub-blocks the transfer covered;
                    # everything past this was clipped and must be zeroed.
                    covered_end = len(meta.remote.block_ids[g])
                    if (
                        block_size_ratio > 1
                        and meta.remote.num_tokens is not None
                        and issubclass(self._group_spec_types[g], SlidingWindowSpec)
                    ):
                        # The window pairs by token position; sub-blocks before
                        # it are never attended.
                        covered_end += self._sliding_window_first_sub_block(
                            len(local_group),
                            covered_end,
                            meta.remote.num_tokens,
                            block_size_ratio,
                        )
                    covered_sub_blocks = min(
                        len(local_group) * block_size_ratio, covered_end
                    )
                    block_ids_for_blocksize_post_process[block_size_ratio].append(
                        (g, local_group, covered_sub_blocks)
                    )
            # post processing for heterogeneous attention
            if self.enable_heterogeneous_attn_post_process:
                block_ids_for_heterogeneous_attn_post_process.append(
                    meta.local_physical_block_ids[0]
                )
        for (
            block_size_ratio,
            block_ids_list,
        ) in block_ids_for_blocksize_post_process.items():
            # MLA never needs the block-size/layout conversion, but its
            # clipped blocks still need zeroing.
            convert = not self.use_mla and (
                block_size_ratio > 1 or self.enable_permute_local_kv
            )
            drafts = [
                entry
                for entry in block_ids_list
                if entry[0] in self._head_sharded_draft_groups
            ]
            if drafts:
                # A head-sharded draft's sub-blocks arrive as [sub-block, head,
                # token], under an MLA target too.
                self.post_process_device_kv_on_receive(
                    block_size_ratio, drafts, convert=block_size_ratio > 1
                )
                block_ids_list = [
                    entry
                    for entry in block_ids_list
                    if entry[0] not in self._head_sharded_draft_groups
                ]
            self.post_process_device_kv_on_receive(
                block_size_ratio, block_ids_list, convert
            )

        for block_ids in block_ids_for_heterogeneous_attn_post_process:
            self.post_process_device_kv_on_receive_heterogeneous_attn(block_ids)

        self._sync_device_after_direct_recv(direct_device_recving)

        if self._page_zeroer is not None:
            # Order the next forward after the zeroing queued in earlier steps;
            # it ran beside this step's forward, so the wait is free. Zeroing
            # queued this step is waited on only for a pull that also finished
            # this step, the one case where the next forward may read it.
            self._page_zeroer.step_fence(
                include_fresh=not self._fresh_zeroed_reqs.isdisjoint(done_recving)
            )
            self._fresh_zeroed_reqs.clear()

        # Handle timeout to avoid stranding blocks on remote.
        self._reap_expired_send_leases(done_sending)
        if self._fingerprint_log is not None and self._fingerprint_log.side == "P":
            done_sending = self._release_logged_sends(done_sending)
        if self._pair_times is not None:
            self._pair_times.poll()

        self._cleanup_remote_engines()
        return KVConnectorTransferResults(
            finished_sending=done_sending,
            finished_recving=done_recving,
            failed_recving=failed_recv_reqs,
        )

    def _raise_peer_config_mismatch(self) -> None:
        """Re-raise on the main thread the peer mismatch a handshake found, so
        the engine stops instead of recomputing that peer's requests."""
        if self._peer_config_mismatch is not None:
            raise self._peer_config_mismatch

    def finalize_loaded_kv(self, metadata: NixlConnectorMetadata) -> None:
        """Run this step's DCP pair exchanges, before the model runner zeroes
        new blocks, applies copy-on-write copies and runs the forward. With KV
        fingerprints on, log the pulls that ended right after them."""
        if self._pair_side_events:
            # Earlier steps' side-stream exchanges finish before this step's
            # device work (their requests may be admitted now; an aborted
            # one's freed blocks may be reused), without a host wait.
            stream = torch.cuda.current_stream()
            for event in self._pair_side_events:
                stream.wait_event(event)
            self._pair_side_events = ()
        if metadata.reqs_to_pair_exchange:
            self.run_pair_exchanges(metadata)
            self._pair_consumed = metadata
        if metadata.fingerprint_pulls and self._fingerprint_log is not None:
            # Debug runs: the sums read the exchanged blocks on this stream.
            for event in self._pair_side_events:
                torch.cuda.current_stream().wait_event(event)
            self._log_fingerprints(metadata.fingerprint_pulls)

    def log_send_fingerprints(self, metadata: NixlConnectorMetadata) -> None:
        """P with KV fingerprints on: log the requests whose KV D will pull,
        in the step after request_finished, and let this step report their
        sends (see _release_logged_sends)."""
        log = self._fingerprint_log
        if log is None or log.side != "P":
            return
        if metadata.fingerprint_sends:
            self._log_fingerprints(metadata.fingerprint_sends)
        # The scheduler sends a request's fingerprint with its reqs_to_send.
        self._fingerprint_decided.update(metadata.reqs_to_send)

    def _log_fingerprints(self, reqs: dict[ReqId, KVFingerprintReq]) -> None:
        """Log each request's KV per KV cache group: its block table from its
        prefix hit ``m`` on, holding tokens ``[m * B * DCP, L)`` on this
        rank. A failed record is reported, never raised: the comparator then
        finds the request's cells missing."""
        log = self._fingerprint_log
        assert log is not None
        # The sums are read back to the host: a sync, debug runs only.
        with gpu_sync_allowed():
            for local_id, req in reqs.items():
                try:
                    if not req.exchanged:
                        log.log_unexchanged(
                            req.req_id,
                            req.num_tokens,
                            req.first_block,
                            "no exchange plan emitted",
                            extra={"local_req": local_id},
                        )
                        continue
                    for group, views in self._fingerprint_views:
                        block_ids = req.block_ids[group]
                        if (
                            self._dsa_dp_groups
                            and group in self.kv_cache_config.dsa_dp_group_ids
                        ):
                            block_ids = self._dsa_dp_card_pages(block_ids)
                            if not block_ids:
                                continue
                        log.log_request(
                            req.req_id,
                            views,
                            block_ids[req.first_block :],
                            req.num_tokens,
                            first_block=req.first_block,
                            extra={"group": group, "local_req": local_id},
                        )
                    for group, states in self._fingerprint_states:
                        if (block := req.state_blocks.get(group)) is None:
                            continue
                        log.log_values(
                            req.req_id,
                            "state",
                            [
                                (v.name, "state", False, state_fingerprint(v, block))
                                for v in states
                            ],
                            req.num_tokens,
                            extra={
                                "group": group,
                                "local_req": local_id,
                                "block": block,
                            },
                        )
                    for group, drafts in self._fingerprint_drafts:
                        log.log_values(
                            req.req_id,
                            "draft",
                            [
                                (
                                    v.name,
                                    "draft_h",
                                    True,
                                    draft_fingerprint(
                                        v, req.block_ids[group], req.num_tokens
                                    ),
                                )
                                for v in drafts
                            ],
                            req.num_tokens,
                            extra={"group": group, "local_req": local_id},
                        )
                except Exception:
                    logger.exception(
                        "NIXL KV fingerprint of request %s (%s) failed.",
                        local_id,
                        req.req_id,
                    )

    def _release_logged_sends(self, done_sending: set[str]) -> set[str]:
        """P with KV fingerprints on: report a send only once this rank
        processed the metadata announcing it, so after its fingerprint.

        D can read and notify first, since async scheduling lets P lag, and
        reporting the send then would free the blocks the fingerprint reads.
        Holding it only delays that free: the scheduler answers D's lease
        queries as held until the send is reported, and the lease timer and
        heartbeats only extend requests whose reads have not all ended.
        """
        pending = self._fingerprint_held | done_sending
        done = pending & self._fingerprint_decided
        self._fingerprint_held = pending - done
        self._fingerprint_decided -= done
        return done

    def check_pair_exchanges_ran(self, metadata: NixlConnectorMetadata) -> None:
        """Stop before the forward if this step's DCP pair exchanges did not
        run: its blocks would be read in P's row order."""
        if metadata.reqs_to_pair_exchange and self._pair_consumed is not metadata:
            raise RuntimeError(
                "NIXL DCP pair exchange did not run before the forward: the model "
                "runner (or a connector wrapping NIXL) did not call "
                "finalize_loaded_kv for this step."
            )

    def run_pair_exchanges(self, metadata: NixlConnectorMetadata) -> None:
        """Exchange the units of every request with the partner rank, in
        metadata order as on every rank, and record an event after them."""
        exchanger = self._pair_exchanger
        if exchanger is None:
            raise RuntimeError(
                "NIXL DCP pair exchange: the scheduler emitted pair units, but "
                "this worker built no exchanger (dcp_pair_exchange is off)."
            )
        units = [u for plan in metadata.reqs_to_pair_exchange.values() for u in plan]
        # The exchanger addresses only block ids: a unit of another group, or a
        # block twice, would rewrite blocks it does not own. Every rank checks
        # the same units, so all raise before any NCCL round.
        groups = {u.group for u in units}
        num_blocks = len({u.block_id for u in units})
        if groups - {self._pair_group} or num_blocks != len(units):
            raise RuntimeError(
                f"NIXL DCP pair exchange: {len(units)} units of transfer groups "
                f"{sorted(groups)} on {num_blocks} distinct blocks, but the "
                "exchanger rewrites distinct blocks of transfer group "
                f"{self._pair_group}."
            )
        if not units:
            return
        side = self._pair_side
        times = self._pair_times
        if times is not None:
            times.begin()
        # Packs run here, after everything queued so far (the pulls' zeroing
        # and receive post-processing) and before this step's forward; with a
        # side stream, the swaps and unpacks run beside the forward
        # (DcpPairExchanger._run: no peer ever waits for an SM kernel queued
        # behind a spinning one).
        if side is None:
            exchanger.exchange(units)
        else:
            exchanger.exchange(units, side=side)
        with contextlib.nullcontext() if side is None else torch.cuda.stream(side):
            if times is not None:
                times.end(len(metadata.reqs_to_pair_exchange), len(units))
            event = exchanger.record_event()
        if side is not None:
            self._pair_side_events += (event,)
        self._pair_events += (
            (metadata, event, frozenset(u.block_id for u in units)),
        )

    def _drain_pair_events(self, metadata: NixlConnectorMetadata) -> None:
        """Wait for the exchanges of earlier steps that this step's READs
        could race.

        An aborted request frees its blocks while its exchange may still be
        queued, and a later pull can READ into them. Only a READ into a block
        an unfinished exchange rewrites is a hazard (NIXL writes are not
        stream-ordered; everything else on the device is), so the host waits
        only for those exchanges: a full wait would drain the async-scheduling
        lookahead on every step after an admission. This step's exchanges
        need no wait: their requests were alive when this metadata was built,
        so its pulls do not target their blocks.
        """
        if not self._pair_events:
            return
        targets: set[int] | None = None
        pending = []
        for meta, event, blocks in self._pair_events:
            if meta is metadata:
                pending.append((meta, event, blocks))
                continue
            if event.query():
                continue
            if targets is None:
                targets = self._pair_read_targets(metadata)
            if targets.isdisjoint(blocks):
                pending.append((meta, event, blocks))
                continue
            with gpu_sync_allowed():
                event.synchronize()
        self._pair_events = tuple(pending)

    def _pair_read_targets(self, metadata: NixlConnectorMetadata) -> set[int]:
        """Blocks of the exchanged group that this step's pulls READ into."""
        group = self._pair_group
        targets: set[int] = set()
        for meta in metadata.reqs_to_recv.values():
            if group < len(meta.local_block_ids):
                targets.update(meta.local_block_ids[group])
        return targets

    def get_finished(self) -> tuple[set[str], set[str]]:
        """Compatibility wrapper for the legacy completion API."""
        results = self.get_transfer_results()
        return results.finished_sending, results.finished_recving

    def _sync_device_after_direct_recv(self, done_recving: set[str]) -> None:
        """Make direct NIXL writes visible before model execution."""
        requires_sync = current_platform.is_rocm() and self._has_mamba
        if self.use_host_buffer or not done_recving or not requires_sync:
            return

        torch.accelerator.synchronize()

    def _get_new_notifs(self) -> set[str]:
        """Get req_ids which got a remote xfer notification.

        Subclasses must implement this to handle mode-specific notifications.
        """
        raise NotImplementedError

    def _emul_schedule_send(self, req_id: str, t_finish: float) -> None:
        """Bench only: synthesize the READ-done notification of ``req_id``."""
        if req_id in self._emul_seen:
            return
        self._emul_seen.add(req_id)
        med = float(os.environ.get("VLLM_NIXL_EMUL_READ_MED_MS", "235")) / 1e3
        sig = float(os.environ.get("VLLM_NIXL_EMUL_READ_SIGMA", "0.40"))
        tail_p = float(os.environ.get("VLLM_NIXL_EMUL_TAIL_P", "0.03"))
        r = med * math.exp(sig * float(self._emul_rng.standard_normal()))
        if float(self._emul_rng.random()) < tail_p:
            r += float(self._emul_rng.uniform(0.4, 1.0))
        heapq.heappush(self._emul_heap, (t_finish + r, req_id))
        st = self._emul_stats
        st[0] += 1
        st[1] += r

    def _emul_merge_notifs(self, notifs: Any) -> Any:
        """Bench only: add the due synthesized notifications to ``notifs``."""
        if not self._emul_pd:
            return notifs
        now = time.perf_counter()
        due = []
        with self._send_lock:
            while self._emul_heap and self._emul_heap[0][0] <= now:
                t_due, rid = heapq.heappop(self._emul_heap)
                self._emul_seen.discard(rid)
                self._emul_stats[2] += now - t_due
                due.append(f"{rid}:1".encode())
            st = self._emul_stats
            if time.monotonic() - st[3] >= 60.0 and st[0]:
                logger.info(
                    "NIXL emulated reads: %d sends, read-done mean %.1f ms, "
                    "delivery lag mean %.1f ms (last 60 s)",
                    st[0], 1e3 * st[1] / st[0], 1e3 * st[2] / max(1, st[0]),
                )
                self._emul_stats = [0, 0.0, 0.0, time.monotonic()]
        if not due:
            return notifs
        merged = dict(notifs or {})
        merged["emul-decode"] = list(merged.get("emul-decode", [])) + due
        return merged

    def _start_early_release_poller(self) -> None:
        """Main thread, from the first get_transfer_results (caches and
        transfer topology registered by then)."""
        if self._early_thread is not None:
            return
        from vllm import envs

        self._early_side_host = envs.VLLM_NIXL_SIDE_CHANNEL_HOST
        self._early_side_port = (
            envs.VLLM_NIXL_SIDE_CHANNEL_PORT
            + self.vllm_config.parallel_config.data_parallel_index
        )
        logger.info(
            "NIXL early release poller started: reports to %s:%d every %.1f ms",
            self._early_side_host,
            self._early_side_port,
            self._early_poll_s * 1e3,
        )
        self._early_thread = threading.Thread(
            target=self._early_release_loop, daemon=True, name="nixl_early_release"
        )
        self._early_thread.start()

    def _take_early_fallback(self) -> set[str]:
        with self._send_lock:
            done, self._early_fallback = self._early_fallback, set()
        return done

    def _early_release_loop(self) -> None:
        """Poll NIXL notifications; report requests whose READs all ended to
        this engine's scheduler, which frees them at its next schedule().

        Exactly-once: a request leaves the send bookkeeping here under
        _send_lock (as _get_new_notifs did), then is either accepted by the
        scheduler (freed early; a later regular report of it is dropped
        there) or goes to _early_fallback (reported on the regular path). A
        notification is sent by D only after its READs completed, so freeing
        on it is the same rule as before, applied one step boundary sooner.
        """
        timeout_s = float(os.environ.get("VLLM_NIXL_EARLY_RELEASE_TIMEOUT_S", "2"))
        while not self._early_stop.is_set():
            try:
                self._early_release_poll_once(timeout_s)
            except Exception:
                logger.exception("NIXL early release poller error")
                time.sleep(0.1)
            self._early_stop.wait(self._early_poll_s)

    def _early_release_poll_once(self, timeout_s: float) -> set[str]:
        """One poll: drain notifications, count consumers, report releases.
        Returns the requests the scheduler accepted."""
        notifs = self._emul_merge_notifs(self.nixl_wrapper.get_new_notifs())
        t_notif = time.time()
        with self._send_lock:
            done = self._process_notifs(notifs) if notifs else set()
            if done and self._fingerprint_log is not None:
                # Fingerprints hold sends until logged: regular path.
                self._early_fallback |= done
                done = set()
        if not done:
            return set()
        ids = sorted(done)
        try:
            acc = send_early_release(
                self._early_side_host, self._early_side_port, ids, t_notif, timeout_s
            )
        except Exception as e:
            logger.warning(
                "NIXL early release of %d request(s) not delivered (%r); "
                "reporting them on the step path.",
                len(ids),
                e,
            )
            acc = [False] * len(ids)
        rejected = {r for r, a in zip(ids, acc) if not a}
        if rejected:
            with self._send_lock:
                self._early_fallback |= rejected
        return done - rejected

    def _process_notifs(self, notifs: Mapping[str, Sequence[bytes]]) -> set[str]:
        """Count the notifications of ``notifs`` (agent -> messages), caller
        holds _send_lock. Mode-specific; pull mode implements it."""
        raise NotImplementedError

    def _needs_lease_check(self, meta: "ReqMeta | None") -> TypeGuard["ReqMeta"]:
        return (
            getattr(self, "_lease_check_enabled", False)
            and meta is not None
            and meta.remote is not None
            and meta.remote.lease_check is True
        )

    def _read_within_lease(self, meta: ReqMeta, now: float) -> bool:
        """Whether a read seen complete at ``now`` finished before P's initial
        lease deadline (heartbeats only extend it), with a clock margin."""
        assert meta.remote is not None
        deadline = meta.remote.lease_deadline
        offset = self._engine_clock_offset.get(meta.remote.engine_id)
        if deadline is None or offset is None:
            return False
        return now + _LEASE_CHECK_CLOCK_MARGIN_S < deadline - offset

    def _submit_lease_check(self, meta: ReqMeta) -> Future[bool]:
        assert meta.remote is not None
        remote = meta.remote
        timeout = self._lease_check_timeout_s

        def _query() -> bool:
            return query_remote_leases(
                remote.host, remote.port, [remote.request_id], timeout
            )[0]

        return self._lease_check_executor.submit(_query)

    def _lease_pinned(self, meta: ReqMeta | None) -> bool:
        """D side: whether this pull pins P's lease (see _pin_remote_lease)."""
        return bool(
            getattr(self, "_lease_check_enabled", False)
            and meta is not None
            and meta.awaiting_kvs
            and meta.remote is not None
            and meta.remote.lease_check is True
        )

    def _pin_remote_lease(self, meta: ReqMeta) -> None:
        """D side: the READs of ``meta`` are being posted. Pin P's lease so a
        slow read (queued transport, stalled heartbeats) cannot outlive it;
        D's completion notifications (sent on failure too) release the blocks.
        Fire and forget: a lost pin leaves the heartbeats and the post-read
        lease check in charge. One message per request (TP rank 0)."""
        if not self._lease_pinned(meta) or self.tp_rank != 0:
            return
        remote = meta.remote
        assert remote is not None
        try:
            self._lease_check_executor.submit(
                send_lease_pin,
                remote.host,
                remote.port,
                [remote.request_id],
                self._lease_check_timeout_s,
            )
        except RuntimeError:  # executor shut down
            pass

    def _gate_on_remote_lease(
        self, done_recving: set[ReqId], failed_recv_reqs: set[ReqId]
    ) -> None:
        """Hold back pulled requests until their read is shown to be in-lease.

        P frees its blocks when the lease expires, and the one-sided READ gives
        P no way to see a read in flight. A read that may have finished after
        that point may hold another request's KV, so it is never used:

        * finished before P's exported deadline -> used now (no round trip);
        * otherwise P's scheduler is asked (side channel) whether the blocks
          are still held. The completion notification, which releases them, is
          held back until then. Held -> used; released, error or no answer
          within ``kv_lease_check_timeout_s`` -> the load fails (recompute or
          abort per kv_load_failure_policy).
        """
        if not getattr(self, "_lease_check_enabled", False):
            return
        now = time.perf_counter()
        for req_id in tuple(done_recving):
            if req_id in failed_recv_reqs or req_id in self._lease_checks:
                continue
            meta = self._recving_metadata.get(req_id)
            if not self._needs_lease_check(meta) or self._read_within_lease(meta, now):
                continue
            assert meta is not None and meta.remote is not None
            done_recving.discard(req_id)
            try:
                fut = self._submit_lease_check(meta)
            except Exception as e:  # e.g. executor shut down
                fut = Future()
                fut.set_exception(e)
            self._lease_checks[req_id] = (fut, now)
            logger.info(
                "NIXL read for request %s finished past the KV lease deadline "
                "of remote engine %s; checking the lease before using it.",
                req_id,
                meta.remote.engine_id,
            )

        for req_id, (fut, started) in tuple(self._lease_checks.items()):
            if fut.done():
                try:
                    held, reason = fut.result(), "released"
                except Exception as e:
                    held, reason = False, f"query failed: {e!r}"
            elif now - started >= self._lease_check_timeout_s:
                fut.cancel()
                held, reason = False, "no answer"
            else:
                continue
            del self._lease_checks[req_id]
            done_recving.add(req_id)
            if held:
                continue
            self.xfer_stats.record_kv_lease_lost()
            meta = self._recving_metadata.get(req_id)
            logger.warning(
                "KV lease lost for request %s (remote engine %s, %s): its pulled "
                "KV may have been overwritten and is discarded.",
                req_id,
                meta.remote.engine_id if meta and meta.remote else None,
                reason,
            )
            if reason != "released":
                # P may still hold the blocks: release them now, not at expiry.
                self._send_pending_recv_notifs(req_id)
            else:
                self._pending_recv_notifs.pop(req_id, None)
            failed_recv_reqs.add(req_id)

    def _reap_expired_send_leases(self, done_sending: set[str]) -> None:
        """Reclaim expired send-side KV leases into ``done_sending``.

        ``_reqs_to_send`` is not ordered by expiry: heartbeats update the
        deadline in place, and mixed TTLs share the map, so a live head
        entry can sit in front of already-expired ones. Scan every entry
        rather than stopping at the first still-live request.
        """
        with self._send_lock:
            self._reap_expired_send_leases_locked(done_sending)

    def _reap_expired_send_leases_locked(self, done_sending: set[str]) -> None:
        if not self._reqs_to_send:
            return
        now = time.perf_counter()
        expired = [
            req_id for req_id, expires in self._reqs_to_send.items() if now >= expires
        ]
        if not expired:
            return
        unretrieved = 0
        for req_id in expired:
            count = self.consumer_notification_counts_by_req.pop(req_id, 0)
            self.expected_consumer_notifications_by_req.pop(req_id, None)
            self.xfer_stats.record_kv_expired_req()
            unretrieved += count == 0
            logger.debug(
                "Releasing expired KV blocks for request %s which were "
                "retrieved by %d remote worker(s) before lease expired.",
                req_id,
                count,
            )
            self._reqs_to_process.remove(req_id)
            del self._reqs_to_send[req_id]
            done_sending.add(req_id)
        # One line per pass: a burst of expiries otherwise logs a line per
        # request on every worker, and a blocked log write stalls the step.
        logger.warning(
            "Released expired KV blocks of %d request(s) (%d not retrieved by "
            "any remote worker) before their leases expired.",
            len(expired),
            unretrieved,
        )

    def _handle_heartbeat(self, payload: str) -> None:
        """Extend leases for requests referenced in a heartbeat.

        Args:
            payload: comma-separated P-side request IDs, e.g.
                     "req_abc,req_def".

        """
        with self._send_lock:
            self._handle_heartbeat_locked(payload)

    def _handle_heartbeat_locked(self, payload: str) -> None:
        new_expiry = time.perf_counter() + self._lease_extension
        for req_id in payload.split(","):
            if req_id in self._reqs_to_send:
                old = self._reqs_to_send[req_id]
                self._reqs_to_send[req_id] = max(old, new_expiry)
                logger.debug(
                    "Heartbeat extended lease for request %s "
                    "by %ds (old_expiry=%.1f, new_expiry=%.1f)",
                    req_id,
                    self._lease_extension,
                    old,
                    new_expiry,
                )

    def _handle_lease_pins(self, req_ids: set[str]) -> None:
        """P side: D posted the READs of ``req_ids``; keep their leases until
        D's notification releases them, or ``kv_lease_pin_s`` (D died)."""
        with self._send_lock:
            self._handle_lease_pins_locked(req_ids)

    def _handle_lease_pins_locked(self, req_ids: set[str]) -> None:
        pinned_until = time.perf_counter() + self._lease_pin_s
        for req_id in req_ids:
            if req_id in self._reqs_to_send:
                self._reqs_to_send[req_id] = max(
                    self._reqs_to_send[req_id], pinned_until
                )

    def _pop_done_transfers(
        self, transfers: dict[str, list[int]]
    ) -> tuple[set[str], set[str]]:
        """Poll transfers, retaining handles until they can be released.

        Args:
            transfers: Outstanding handles by request, updated in place.

        Returns:
            Requests with no outstanding handles and requests with observed
            failures. Failed requests may still have outstanding handles.

        """
        done_req_ids: set[str] = set()
        failed_req_ids: set[str] = set()
        for req_id, handles in list(transfers.items()):
            in_progress = []
            for handle in handles:
                try:
                    xfer_state = self.nixl_wrapper.check_xfer_state(handle)
                    if xfer_state == "DONE":
                        res = self.nixl_wrapper.get_xfer_telemetry(handle)
                        self.xfer_stats.record_transfer(res)
                        self._note_xfer_span(req_id, res)
                        self.nixl_wrapper.release_xfer_handle(handle)
                    elif xfer_state == "PROC":
                        in_progress.append(handle)
                    else:
                        self._log_failure(
                            failure_type="transfer_failed",
                            req_id=req_id,
                            xfer_state=xfer_state,
                        )
                        if not self._handle_failed_transfer(
                            req_id, handle, failed_req_ids
                        ):
                            in_progress.append(handle)
                except Exception as e:
                    self._log_failure(
                        failure_type="transfer_exception",
                        req_id=req_id,
                        error=e,
                    )
                    if not self._handle_failed_transfer(
                        req_id, handle, failed_req_ids, error=e
                    ):
                        in_progress.append(handle)

            if not in_progress:
                done_req_ids.add(req_id)
                del transfers[req_id]
                span = self._xfer_span_us.pop(req_id, None)
                if span is not None and req_id not in failed_req_ids:
                    self.xfer_stats.record_request_xfer_wall((span[1] - span[0]) / 1e6)
            else:
                transfers[req_id] = in_progress
        for req_id in failed_req_ids:
            self._xfer_span_us.pop(req_id, None)
        return done_req_ids, failed_req_ids

    def _note_xfer_span(self, req_id: str, res: Any) -> None:
        """Extend the request's transfer span (first start to last end) by one
        done transfer; skipped when the telemetry has no start time."""
        try:
            start = float(res.startTime)
            end = start + float(res.xferDuration)
        except Exception:
            return
        span = self._xfer_span_us.get(req_id)
        if span is None:
            self._xfer_span_us[req_id] = [start, end]
        else:
            span[0] = min(span[0], start)
            span[1] = max(span[1], end)

    def _try_release_xfer_handle(self, req_id: str, handle: int) -> bool:
        """Release a handle, returning False if the caller must retain it."""
        try:
            self.nixl_wrapper.release_xfer_handle(handle)
        except Exception as e:
            # A status error does not guarantee that the backend stopped DMA.
            self._log_failure(
                failure_type="transfer_release_failed",
                msg="Retaining handle and blocks until release succeeds",
                req_id=req_id,
                error=e,
            )
            return False
        return True

    def _handle_failed_transfer(
        self,
        req_id: str,
        handle: int | None,
        failed_req_ids: set[str] | None = None,
        record_failed_transfer: bool = True,
        error: BaseException | None = None,
    ) -> bool:
        """Record a failure and release its handle, returning False to retain it.

        Args:
            req_id: The request ID.
            handle: The transfer handle.
            failed_req_ids: Requests observed as failed; each stays listed
                until it has no outstanding handles.
            record_failed_transfer: Whether to count the failure toward the
                transport-failure metric. Callers that already recorded a more
                specific metric (eg KV expiry, reported separately from
                transport failures) pass False.
            error: The exception the transfer raised, if any. A remote
                disconnect invalidates the peer even though its local
                metadata survives (see ``_cleanup_remote_engines``).

        """
        if record_failed_transfer:
            self.xfer_stats.record_failed_transfer()
            if (
                self._TRANSFER_MODE == "pull"
                and (meta := self._recving_metadata.get(req_id)) is not None
                and meta.remote is not None
            ):
                self._failed_remote_engines.add(meta.remote.engine_id)
                if _is_remote_disconnect(error):
                    self._disconnected_remote_engines |= {meta.remote.engine_id}
                    if self._pull_retry_disconnect:
                        self._disconnect_failed_reqs.setdefault(
                            req_id,
                            self._engine_generation.get(meta.remote.engine_id, 0),
                        )
        if failed_req_ids is not None:
            failed_req_ids.add(req_id)
        return handle is None or self._try_release_xfer_handle(req_id, handle)

    def _should_retry_pull(self, req_id: ReqId) -> bool:
        """Whether a drained failed pull gets its one retry: its peer reported
        a remote disconnect and the request has not been retried yet."""
        meta = self._recving_metadata.get(req_id)
        return (
            self._TRANSFER_MODE == "pull"
            and self._pull_retry_disconnect
            and req_id in self._disconnect_failed_reqs
            and req_id not in self._pull_retry_attempted
            and meta is not None
            and meta.remote is not None
        )

    def _schedule_pull_retry(
        self, req_id: ReqId, generation: int | None = None
    ) -> None:
        """Park a request for one re-post of its reads.

        Its reads have drained (or were never posted). The P-side notifications
        were deferred, so P still holds the blocks; the re-posted reads queue
        them again. The request's local blocks stay allocated (it is still
        waiting for remote KV) and are overwritten by the re-posted reads.
        """
        meta = self._recving_metadata[req_id]
        assert meta.remote is not None
        failed_generation = self._disconnect_failed_reqs.pop(req_id, None)
        if generation is None:
            generation = (
                failed_generation
                if failed_generation is not None
                else self._engine_generation.get(meta.remote.engine_id, 0)
            )
        self._pull_retry_attempted.add(req_id)
        self._pending_recv_notifs.pop(req_id, None)
        self._pull_retry_pending[req_id] = (time.perf_counter(), generation)
        if (stats := self._pull_retry_stats) is not None:
            stats.retried += 1
            stats.engines[meta.remote.engine_id] += 1
        logger.info(
            "NIXL pull-retry: event=scheduled req=%s engine=%s",
            req_id,
            meta.remote.engine_id,
        )
        logger.warning(
            "NIXL pull for request %s from remote engine %s failed after a "
            "remote disconnect; re-posting its reads once the peer is "
            "re-handshaken.",
            req_id,
            meta.remote.engine_id,
        )

    def _log_pull_retry_summary(self, force: bool = False) -> None:
        """Every _PULL_RETRY_SUMMARY_S (or on force), log this worker's
        cumulative pull/retry counters if they changed. Logging only."""
        stats = self._pull_retry_stats
        if stats is None or stats.pulls == 0:
            return
        now = time.perf_counter()
        if not force and now - self._pull_retry_summary_at < _PULL_RETRY_SUMMARY_S:
            return
        self._pull_retry_summary_at = now
        if stats.key() == stats.logged:
            return
        stats.logged = stats.key()
        logger.info("NIXL pull-retry summary: %s", stats.summary())

    def _pull_retry_ready(self, engine_id: EngineId, generation: int) -> bool:
        """The peer's failed endpoints are gone: released (the next read
        re-handshakes) or replaced by a newer handshake, and not invalid."""
        if engine_id in self._invalid_remote_engines:
            return False
        return (
            engine_id not in self._remote_agents
            or self._engine_generation.get(engine_id, 0) > generation
        )

    def _chunk_read_descs(
        self, local_ids: Any, remote_ids: Any, num_blocks: int
    ) -> list[tuple[Any, Any]]:
        """Split one read's paired descriptor lists so that each NIXL transfer
        covers at most ``pull_max_blocks_per_xfer`` local blocks per region."""
        cap = self._pull_max_blocks_per_xfer
        if cap <= 0 or num_blocks <= cap or len(local_ids) <= 1:
            return [(local_ids, remote_ids)]
        n = min(cdiv(num_blocks, cap), len(local_ids))
        return list(
            zip(
                np.array_split(np.asarray(local_ids), n),
                np.array_split(np.asarray(remote_ids), n),
            )
        )

    def _send_pending_recv_notifs(self, req_id: str) -> None:
        """Send notifications deferred by split DRAM/VRAM reads."""
        for agent_name, notif_id in self._pending_recv_notifs.pop(req_id, []):
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=req_id,
                    error=e,
                    remote_agent_name=agent_name,
                )
                self.xfer_stats.record_failed_notification()

    def _send_heartbeats(self, metadata: NixlConnectorMetadata) -> None:
        """Send heartbeats to remote engines, extending the lease on KV blocks."""
        for engine_id, hb_info in metadata.heartbeat_by_engine.items():
            # Proactive handshake (this request may still be in waiting queue) so
            # the **next** heartbeat for this remote can go through.
            if (
                self._ensure_handshake(
                    engine_id,
                    hb_info.host,
                    hb_info.port,
                    hb_info.tp_size,
                    hb_info.dcp_size,
                    hb_info.pp_size,
                    self._hb_handshake_notif_only and hb_info.pp_size > 1,
                )
                is not None
            ):
                continue  # handshake is still pending

            # Refresh the TTL: a heartbeat means the router still paired this P-D,
            # so requests are still waiting on this engine
            self._engine_last_active[engine_id] = time.perf_counter()
            # Build the heartbeat message: "HB:req1,req2,..."
            hb_msg = ("HB:" + ",".join(hb_info.req_ids)).encode()
            for agent_name in self._remote_agents[engine_id].values():
                try:
                    self.nixl_wrapper.send_notif(agent_name, notif_msg=hb_msg)
                except Exception:
                    logger.debug(
                        "Failed to send heartbeat to engine %s",
                        engine_id,
                        exc_info=True,
                    )

    def get_mapped_blocks(
        self, block_ids: np.ndarray, block_size_ratio: int
    ) -> np.ndarray:
        """Calculates the new set of block IDs by mapping every element
          in the (potentially sparse) input array.
          Example: block_ids=[0, 2], block_size_ratio=2
        get_mapped_blocks    0     1     [2     3]     4     5
              # remote is |h0-b0|h1-b0||h0-b1|h1-b1||h0-b1|h1-b1||
              # local is  |h0-b0......||h1-b0......||h2-b0........
        local_block_ids         0           [1]           2
        """
        if block_ids.size == 0:
            return np.array([], dtype=np.int64)

        start_ids = block_ids * block_size_ratio
        offsets = np.arange(block_size_ratio)
        mapped_2d = start_ids[:, None] + offsets[None, :]

        return mapped_2d.flatten().astype(np.int64)

    def _map_block_ids_for_block_size_ratio(
        self,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        block_size_ratio: int,
        num_tokens: int | None = None,
    ) -> tuple[BlockIds, BlockIds]:
        """Map attention-group block ids to remote-block granularity.

        Each local attention block is split into ``block_size_ratio``
        sub-blocks paired 1:1 with remote blocks. Sub-blocks beyond the
        remote list — the untransferred tail of the last local block — are
        clipped here and zeroed in the receive post-process. Mamba state
        blocks are indivisible and transfer 1:1, unexpanded.

        ex: remote (prefill) block ids with block_size 4:
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        Local (decode) block ids with block_size 16: [1, 2, 3] expand to
        [4, 5, ..., 15], then clip to the first 10 to pair 1:1 with remote.

        Sliding-window lists hold only the window, so given the transferred
        ``num_tokens`` they pair by token position instead.
        """
        mapped_local: list[list[int]] = []
        mapped_remote: list[list[int]] = []
        for i, remote_group in enumerate(remote_block_ids):
            local_group = local_block_ids[i] if local_block_ids else []
            if _is_ssm_spec(self._group_spec_types[i]):
                mapped_local.append(list(local_group))
                mapped_remote.append(list(remote_group))
                continue
            mapped = self.get_mapped_blocks(
                np.asarray(local_group), block_size_ratio
            ).tolist()
            if num_tokens is not None and issubclass(
                self._group_spec_types[i], SlidingWindowSpec
            ):
                start = self._sliding_window_first_sub_block(
                    len(local_group), len(remote_group), num_tokens, block_size_ratio
                )
                lo, hi = max(start, 0), min(start + len(remote_group), len(mapped))
                mapped_local.append(mapped[lo:hi])
                mapped_remote.append(list(remote_group[lo - start : hi - start]))
                continue
            if len(mapped) > len(remote_group):
                mapped = mapped[: len(remote_group)]
            mapped_local.append(mapped)
            mapped_remote.append(list(remote_group))
        if not any(mapped_local):
            # Full prefix cache hit is indicated with an empty list.
            return [], mapped_remote
        return mapped_local, mapped_remote

    def _align_split_block_ids(
        self,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        local_num_computed_blocks: tuple[int, ...],
        num_tokens: int | None,
        split: int | Sequence[int],
    ) -> tuple[BlockIds, BlockIds]:
        """Pair attention units by token position when _split_remote_blocks cut
        each remote block into ``split`` units of the local kernel block
        (a sequence: per transfer group, see ``_remote_group_split``).

        Inputs are kernel ids (remote ones expanded per unit). A full-attention
        remote list starts at token 0 and the local one after its prefix-cache
        hit; sliding-window lists hold the window and end at the block holding
        the last transferred token. Units past that token (the tail of the last
        remote block, or a local block D recomputes) are dropped; untransferred
        local blocks are zeroed after the pull. SSM state slots are unchanged.
        """
        if num_tokens is None:
            return local_block_ids, remote_block_ids
        unit = self.block_size
        last_unit = (num_tokens - 1) // unit
        transfer_groups = self.kv_cache_config.transfer_group_ids
        aligned_local: list[list[int]] = []
        aligned_remote: list[list[int]] = []
        for g, (local, remote) in enumerate(
            zip(local_block_ids, remote_block_ids, strict=True)
        ):
            spec_type = self._group_spec_types[g]
            if not _is_attention_spec(spec_type) or not local:
                aligned_local.append(list(local))
                aligned_remote.append(list(remote))
                continue
            if issubclass(spec_type, SlidingWindowSpec):
                group_split = split if isinstance(split, int) else split[g]
                local_start = last_unit - len(local) + 1
                remote_start = (last_unit // group_split + 1) * group_split - len(
                    remote
                )
            else:
                hits = (
                    local_num_computed_blocks[transfer_groups[g]]
                    if local_num_computed_blocks
                    else 0
                )
                local_start = hits * self._physical_blocks_per_logical_kv_block
                remote_start = 0
            lo = max(local_start, remote_start)
            hi = min(
                local_start + len(local), remote_start + len(remote), last_unit + 1
            )
            if hi <= lo:
                aligned_local.append([])
                aligned_remote.append([])
                continue
            aligned_local.append(list(local[lo - local_start : hi - local_start]))
            aligned_remote.append(list(remote[lo - remote_start : hi - remote_start]))
        return aligned_local, aligned_remote

    def _sliding_window_first_sub_block(
        self,
        num_local_blocks: int,
        num_remote_blocks: int,
        num_tokens: int,
        block_size_ratio: int,
    ) -> int:
        """Index of a sliding-window group's first remote block among its local
        blocks split into remote-sized sub-blocks; negative when the remote list
        starts earlier. Both lists end at the block holding the last transferred
        token (see ``get_exchange_clipped_blocks``)."""
        last_token = num_tokens - 1
        first_local = last_token // self.block_size - num_local_blocks + 1
        remote_block_size = self.block_size // block_size_ratio
        first_remote = last_token // remote_block_size - num_remote_blocks + 1
        return first_remote - first_local * block_size_ratio

    def _dsa_dp_card_pages(self, block_ids: list[int]) -> list[int]:
        """DSA-DP: a DSA group's region ids as this card's pages, or none when
        another card owns the request."""
        from vllm.models.kimi_k3.nvidia.ops import dsa_dp

        cfg = self.kv_cache_config
        if dsa_dp.region_owner(block_ids, cfg) not in (None, self.tp_rank):
            return []
        return dsa_dp.region_block_ids(block_ids, cfg, self.tp_rank)

    def _dsa_dp_local_block_ids(self, block_ids: BlockIds) -> BlockIds:
        """Transfer-group block ids with the DSA-DP groups as this card's pages."""
        if not self._dsa_dp_groups or not block_ids:
            return block_ids
        return [
            self._dsa_dp_card_pages(ids) if g in self._dsa_dp_groups else ids
            for g, ids in enumerate(block_ids)
        ]

    def _remote_kernel_block_ids(
        self, engine_id: EngineId, block_ids: BlockIds, ratio: int
    ) -> BlockIds:
        """Expand a remote engine's logical block ids into the kernel ids of its
        descriptors: ``ratio`` per block, or per group when its groups split
        into different unit counts (``_remote_group_split``)."""
        group_splits = self._remote_group_split.get(engine_id)
        if group_splits is None:
            return self._logical_to_kernel_block_ids(block_ids, ratio)
        split, _ = self._remote_block_split[engine_id]
        base = ratio // split
        return self._logical_to_kernel_block_ids(
            block_ids, [base * s for s in group_splits]
        )

    def _logical_to_kernel_block_ids(
        self, block_ids: BlockIds, ratio: int | Sequence[int]
    ) -> BlockIds:
        """Convert block ids to kernel physical block ids.
        This is required when the logical block size (the one set by the user)
        does not match the one required by the attn backend.
        `ratio` is the number of physical blocks per logical block.
        We always receive logical blocks from the engine, so we expand them here eg:
        logical block ids: [(SW-clipped) [1], (FA) [2, 3]], ratio=2
        physical block ids: [(SW-clipped) [2, 3], (FA) [4, 5, 6, 7]]
        """
        if isinstance(ratio, int) and ratio == 1:
            # Noop when physical and logical block sizes are the same
            return block_ids
        # Mamba blocks have no logical<>physical discrepancy (block-size=1)
        physical_block_ids = []
        for i, group in enumerate(block_ids):
            spec = self.kv_cache_config.transfer_groups[i].kv_cache_spec
            group_ratio = ratio if isinstance(ratio, int) else ratio[i]
            if _is_ssm_spec(get_representative_spec_type(spec)) or group_ratio == 1:
                physical_block_ids.append(group)
            else:
                physical_block_ids.append(
                    (
                        np.array(group)[:, None] * group_ratio
                        + np.arange(group_ratio).reshape(1, -1)
                    )
                    .reshape(-1)
                    .tolist()
                )
        return physical_block_ids

    def _apply_dcp_prefix_caching(
        self,
        local_ids: list[int],
        remote_ids: list[int],
        remote_rank: int,
        local_dcp_size: int,
        local_dcp_rank: int,
        remote_dcp_size: int,
        local_num_computed_blocks: int,
        num_remote_blocks: int | None = None,
    ) -> tuple[list[int], list[int]]:
        """Match local and remote block IDs by global DCP position.

        ``local_ids`` excludes blocks already satisfied by the local prefix
        cache, while ``remote_ids`` contains the full transferable remote list.
        ``num_remote_blocks``, when provided, is the global block count before
        DCP partitioning and excludes allocation padding.

        Example:
            local DCP size 2, rank 0 owns *global positions*=[0, 2, 4, 6]
            cached_blocks=[0,2,4]
            to transfer: [6] (the rest is cached)

            remote DCP size 4
            remote rank 0 owns [0, 4] -> no more match, skip the read
            remote rank 2 owns [2, 6] -> match position 6 and read

        An empty result (rank 0 above) takes the notification-only path, allowing the
        remote to release its blocks without performing a transfer.

        """
        local_size, remote_size = local_dcp_size, remote_dcp_size
        if num_remote_blocks is not None:
            num_local = cdiv(num_remote_blocks - local_dcp_rank, local_size)
            local_ids = local_ids[: max(0, num_local - local_num_computed_blocks)]

        if local_size == remote_size:
            local_slice = local_ids
            remote_slice = remote_ids[local_num_computed_blocks:]
        elif local_size < remote_size:
            k = remote_size // local_size
            p = (remote_rank - local_dcp_rank) // local_size
            start_local = (p - local_num_computed_blocks) % k
            start_remote = (local_num_computed_blocks + start_local - p) // k
            local_slice = local_ids[start_local::k]
            remote_slice = remote_ids[start_remote:]
        else:
            k = local_size // remote_size
            remote_dcp_rank = remote_rank % remote_size
            c = (local_dcp_rank - remote_dcp_rank) // remote_size
            start_remote = c + local_num_computed_blocks * k
            local_slice = local_ids
            remote_slice = remote_ids[start_remote::k]

        matched_blocks = min(len(local_slice), len(remote_slice))
        if num_remote_blocks is not None and matched_blocks < len(local_slice):
            raise ValueError("Remote KV pages do not cover the requested range")
        return local_slice[:matched_blocks], remote_slice[:matched_blocks]

    def _num_unsharded_group_blocks(
        self, group: int, num_tokens: int | None
    ) -> int | None:
        """Blocks of transfer group ``group``, which DCP does not shard,
        holding ``num_tokens`` tokens; None when the count is unknown."""
        if num_tokens is None:
            return None
        spec = self.kv_cache_config.transfer_groups[group].kv_cache_spec
        return cdiv(num_tokens, spec.block_size)

    @staticmethod
    def _pair_blocks_from_end(
        local_ids: list[int],
        remote_ids: list[int],
        num_remote_blocks: int | None = None,
    ) -> tuple[list[int], list[int]]:
        """Pair the blocks of a group DCP does not shard (a DCP-replicated
        draft's) by position: both lists end at the block of the last
        transferred token, and the local one starts after its prefix-cache hit
        (a sliding window keeps only its tail). ``num_remote_blocks``, the
        blocks holding the remote's computed tokens, first drops the
        speculative lookahead blocks a prefiller may allocate past them. Local
        blocks without a remote one stay unwritten, so they are zeroed."""
        if num_remote_blocks is not None:
            remote_ids = remote_ids[:num_remote_blocks]
        num_blocks = min(len(local_ids), len(remote_ids))
        if num_blocks < len(local_ids):
            logger.warning_once(
                "NIXL pull: %d local blocks of a DCP-replicated draft group have "
                "no remote block (remote has %d); zeroing them.",
                len(local_ids) - num_blocks,
                len(remote_ids),
            )
        return (
            local_ids[len(local_ids) - num_blocks :],
            remote_ids[len(remote_ids) - num_blocks :],
        )

    @staticmethod
    def _block_ids_by_region(
        block_ids: BlockIds, region_group_ids: list[int]
    ) -> BlockIds:
        """Expand group block IDs into the corresponding region order."""
        shared_block_ids = list(itertools.chain.from_iterable(block_ids))
        block_ids_by_region = []
        for group_id in region_group_ids:
            if group_id == _SHARED_REGION_GROUP_ID:
                block_ids_by_region.append(shared_block_ids.copy())
                continue
            block_ids_by_region.append(list(block_ids[group_id]))
        return block_ids_by_region

    def _apply_prefix_caching_by_region(
        self,
        decode_block_ids: BlockIds,
        prefill_block_ids: BlockIds,
        *,
        num_computed_blocks: list[int] | None = None,
        num_remote_blocks: int | None = None,
        remote_rank: int = 0,
        remote_dcp_size: int = 1,
    ) -> tuple[BlockIds, BlockIds]:
        """Pair an uncached decode suffix with the same prefill regions."""
        assert len(decode_block_ids) == len(prefill_block_ids)
        if not any(decode_block_ids):
            empty_regions: list[list[int]] = [[] for _ in decode_block_ids]
            return empty_regions, empty_regions.copy()

        if num_computed_blocks is not None:
            assert num_remote_blocks is not None
            matched_decode, matched_prefill = [], []
            for decode_region, prefill_region, start in zip(
                decode_block_ids, prefill_block_ids, num_computed_blocks, strict=True
            ):
                local, remote = self._apply_dcp_prefix_caching(
                    decode_region,
                    prefill_region,
                    remote_rank,
                    self.dcp_size,
                    self.dcp_rank,
                    remote_dcp_size,
                    start,
                    num_remote_blocks=num_remote_blocks,
                )
                matched_decode.append(local)
                matched_prefill.append(remote)
            return matched_decode, matched_prefill

        trimmed_prefill: list[list[int]] = []
        for decode_region, prefill_region in zip(
            decode_block_ids, prefill_block_ids, strict=True
        ):
            if len(decode_region) > len(prefill_region):
                raise ValueError(
                    "Decode allocated more KV pages than the prefill worker supplied"
                )
            trimmed_prefill.append(
                list(prefill_region[-len(decode_region) :]) if decode_region else []
            )
        return decode_block_ids, trimmed_prefill

    def _apply_prefix_caching(
        self,
        decode_block_ids: BlockIds,
        prefill_block_ids: BlockIds,
        decode_physical_per_logical: int,
        prefill_physical_per_logical: int,
    ) -> tuple[BlockIds, BlockIds]:
        """Trim block ID lists so only the uncomputed suffix is transferred.

        Inputs are *kernel* (physical) block IDs, already expanded from logical IDs
        with each side's physical-per-logical ratio. Both pull and push call this after
        that expansion so the trim happens at kernel granularity.

        The prefix-cache hit is always on the decode (D) side, so ``decode``
        holds only its uncomputed blocks while prefill (P) holds the full
        sequence. This is mode-independent: pull passes its own (D) blocks as
        ``decode``, push passes the remote D registration as ``decode``.

        For non-Mamba models: end-trim ``prefill`` to match ``decode`` count, so
        already-cached prefix blocks are skipped in the transfer.

        For Mamba hybrid: SSM groups pair state slots by position and FA
        groups end-trim to the uncomputed suffix when physical-per-logical
        matches.
        """
        # Partial prefix cache hit: just transfer uncomputed blocks.
        # Skip mamba groups — their blocks represent full state (conv+ssm),
        # not per-token data, so trimming would corrupt the transfer.
        prefill_block_ids = list(prefill_block_ids)
        if not self._has_mamba:
            for i, prefill_group in enumerate(prefill_block_ids):
                num_decode_blocks = len(decode_block_ids[i])
                assert num_decode_blocks <= len(prefill_group)
                if num_decode_blocks < len(prefill_group):
                    prefill_block_ids[i] = prefill_group[-num_decode_blocks:]
        else:
            # (NOTE: ZhanqiuHu) HeteroTP can cause different kernel block counts
            # due to logical block rounding.
            # Example: 640 prompt tokens, kernel_block_size=64
            #   prefill physical_per_logical=10, decode physical_per_logical=6
            #   prefill logical ids from kv_transfer_params = [0]
            #   decode logical ids allocated = [0, 1]
            #   prefill kernel blocks: [0..9]  (1*10=10)
            #   decode kernel blocks:  [0..11] (2*6=12)
            #   actual data blocks = ceil(640/64) = 10, trim both to 10
            # Vice versa (prefill physical_per_logical=6, decode=10):
            #   prefill logical ids = [0, 1], decode logical ids = [0]
            #   prefill kernel blocks: [0..11] (2*6=12)
            #   decode kernel blocks:  [0..9]  (1*10=10)
            #   actual data blocks = ceil(640/64) = 10, trim both to 10
            decode_block_ids = list(decode_block_ids)
            for i, prefill_group in enumerate(prefill_block_ids):
                num_decode_blocks = len(decode_block_ids[i])
                num_prefill_blocks = len(prefill_group)
                if _is_ssm_spec(self._group_spec_types[i]):
                    if num_decode_blocks == num_prefill_blocks:
                        continue
                    # Only state-bearing slots reach here, normally just one
                    # (see get_exchange_clipped_blocks). A longer prefill list
                    # carries earlier positions the decode side already has
                    # (prefix hit) -> take its tail; a longer decode list holds
                    # the position D recomputes itself, which gets no prefill
                    # state.
                    assert num_decode_blocks - num_prefill_blocks <= 1, (
                        f"Group {i}: unpairable SSM state slots, "
                        f"decode={num_decode_blocks} prefill={num_prefill_blocks}"
                    )
                    num_blocks = min(num_decode_blocks, num_prefill_blocks)
                    if num_decode_blocks < num_prefill_blocks:
                        prefill_block_ids[i] = prefill_group[-num_blocks:]
                    else:
                        decode_block_ids[i] = decode_block_ids[i][:num_blocks]
                elif (
                    decode_physical_per_logical == prefill_physical_per_logical
                    and num_decode_blocks < num_prefill_blocks
                ):
                    # Partial prefix cache hit for FA group.
                    prefill_block_ids[i] = prefill_group[-num_decode_blocks:]
                else:
                    # TODO Handle prefix caching with different block_sizes
                    # Allocation rounding legitimately leaves up to
                    # ppl - 1 trailing dead kernel blocks per side (plus one
                    # extra decode block for the recomputed final token), so
                    # the counts may differ by up to the sum of the two
                    # ratios; anything larger indicates mismatched lists.
                    max_padding = (
                        decode_physical_per_logical + prefill_physical_per_logical
                    )
                    assert abs(num_decode_blocks - num_prefill_blocks) <= max_padding, (
                        f"Group {i}: |{num_decode_blocks} - "
                        f"{num_prefill_blocks}| > {max_padding}"
                    )
                    num_blocks = min(num_decode_blocks, num_prefill_blocks)
                    decode_block_ids[i] = decode_block_ids[i][:num_blocks]
                    prefill_block_ids[i] = prefill_group[:num_blocks]
        return decode_block_ids, prefill_block_ids

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Get the KV transfer stats for the connector."""
        # Clear stats for next iteration
        if not self.xfer_stats.is_empty():
            return self.xfer_stats.clone_and_reset()
        return None

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return and clear the set of block IDs that failed to load.

        This is called by the scheduler to identify blocks that need
        to be retried after a NIXL transfer failure.
        """
        # Drain the queue (thread-safe, no lock needed).
        result: set[int] = set()
        while not self._invalid_block_ids.empty():
            try:
                result.update(self._invalid_block_ids.get_nowait())
            except queue.Empty:
                break
        return result

    def _evict_stale_engines(self) -> None:
        """Scan for and evict remote engines that have exceeded their TTL.

        Called from the main thread in when a new remote engine appears.
        We can only go OOM as we discover and register a new remote, therefore we make
        sure we clean up stale engine data structures before then. This invariant
        prevents us from using background threads, though memory usage is not guaranteed
        to be "optimal" until a new handshake is performed.

        Engines with active transfers, heartbeats or pending handshakes cannot
        be stale:
        - Reads stamp _engine_last_active when they are issued, and engines a
          transfer is still reading from are held back explicitly, since the
          stamp is not refreshed while the read runs.
        - Heartbeats stamp it too, so an engine stays registered while this
          instance holds requests waiting on it.
        - Pending handshakes don't have an _engine_last_active entry yet
        """
        # NOTE (NickLucche): This does NOT currently prevent OOMing if a huge number
        # of remote engines is registered all at once (adding a background cleanup
        # thread wouldnt help either).
        # If that scenario is plausible, we can follow up with an LRU eviction policy.
        if self._engine_ttl <= 0:
            return

        now = time.perf_counter()
        busy = self._engines_with_inflight_transfers()
        for eid, last_active in list(self._engine_last_active.items()):
            if now - last_active > self._engine_ttl and eid not in busy:
                self._cleanup_remote_engine(eid)

    def _engines_with_inflight_transfers(self) -> set[EngineId]:
        """Remote engines a transfer is still reading from.

        The timestamp is stamped when a read is issued and not refreshed while
        it runs, so a transfer that outlives the TTL leaves its engine looking
        idle. A peer that has lost its NIC holds one indefinitely.
        """
        return {
            meta.remote.engine_id
            for req_id in self._recving_transfers
            if (meta := self._recving_metadata.get(req_id)) is not None
            and meta.remote is not None
        }

    def _track_remote_engine_replacement(
        self, engine_id: EngineId, host: str, port: int
    ) -> None:
        """Record the engine currently serving a pull peer address."""
        # TODO: Also handle push mode, which handshakes in both directions.
        if self._TRANSFER_MODE != "pull":
            return
        previous = self._engine_by_address.get((host, port))
        self._engine_by_address[(host, port)] = engine_id
        if previous is None or previous == engine_id:
            return
        logger.info(
            "Remote engine at %s:%d changed from %s to %s.",
            host,
            port,
            previous,
            engine_id,
        )

    def _cleanup_remote_engines(self) -> None:
        """Release replaced or locally invalid pull peers after their reads drain."""
        # TODO: Also handle push mode, which handshakes in both directions.
        if self._TRANSFER_MODE != "pull":
            return
        # A background handshake may be loading native metadata with the GIL
        # released. Defer both probing and cleanup until it has finished.
        with self._handshake_lock:
            if self._handshake_futures:
                return
            replaced = self._remote_agents.keys() - self._engine_by_address.values()
        now = time.perf_counter()
        for engine_id in self._failed_remote_engines - self._invalid_remote_engines:
            if engine_id in self._disconnected_remote_engines:
                # NIXL_ERR_REMOTE_DISCONNECT: the metadata is still loaded, so the
                # probe below would pass, but the endpoints are dead and every
                # later read on them fails. Re-handshake after the reads drain.
                self._mark_remote_engine_invalid(
                    engine_id, now, reason="reported a remote disconnect"
                )
                continue
            agents = self._remote_agents.get(engine_id, {}).values()
            try:
                # No descriptors: query local existence, not peer health.
                if not all(map(self.nixl_wrapper.check_remote_metadata, agents)):
                    self._mark_remote_engine_invalid(engine_id, now)
            except Exception:
                logger.warning(
                    "Could not check local NIXL metadata for engine %s.",
                    engine_id,
                    exc_info=True,
                )
        self._failed_remote_engines.clear()
        self._disconnected_remote_engines = frozenset()
        # Invalid peers keep rejecting new reads until their backoff has elapsed.
        invalid = {
            engine_id
            for engine_id in self._invalid_remote_engines
            if self._invalid_engine_backoff.get(engine_id, (0.0, 0.0))[1] <= now
        }
        if not replaced and not invalid:
            return
        # _recving_metadata is only accessed from this (main) thread.
        busy = {
            meta.remote.engine_id
            for meta in self._recving_metadata.values()
            if meta.remote is not None
        }
        # Replaced peers can still serve queued requests. Invalid peers reject
        # new reads, but must retain descriptors until outstanding handles end.
        invalid -= self._engines_with_inflight_transfers()
        for engine_id in (replaced - busy) | invalid:
            self._cleanup_remote_engine(engine_id, log_eviction=False)
            logger.info(
                "Released NIXL state for replaced or locally invalid remote engine %s.",
                engine_id,
            )

    def _mark_remote_engine_invalid(
        self,
        engine_id: EngineId,
        now: float,
        reason: str = "local NIXL metadata was invalidated",
    ) -> None:
        """Schedule release of an engine whose local NIXL metadata is gone, or
        whose connection the peer reported lost.

        The first invalidation is released as soon as reads drain. Repeats
        before the peer has stayed healthy for the max backoff double the
        delay, during which reads fail fast instead of re-handshaking.
        """
        # Forget engines that have stayed healthy long enough.
        for eid, (_, release_at) in list(self._invalid_engine_backoff.items()):
            if now - release_at > _INVALID_PEER_MAX_BACKOFF_S:
                del self._invalid_engine_backoff[eid]
        prev = self._invalid_engine_backoff.get(engine_id)
        backoff = 0.0
        if prev is not None:
            backoff = min(
                max(2 * prev[0], _INVALID_PEER_MIN_BACKOFF_S),
                _INVALID_PEER_MAX_BACKOFF_S,
            )
        self._invalid_engine_backoff[engine_id] = (backoff, now + backoff)
        self._invalid_remote_engines.add(engine_id)
        logger.warning(
            "Remote engine %s %s; re-handshaking after reads drain%s.",
            engine_id,
            reason,
            f" and a {backoff:.0f}s backoff" if backoff else "",
        )

    def _cleanup_remote_engine(
        self, engine_id: EngineId, *, log_eviction: bool = True
    ) -> None:
        """Remove all state for a single remote engine.

        Releases NIXL resources (dlist handles, remote agents) and clears
        all per-engine data structures. Used by TTL eviction, replaced/invalid
        peer cleanup and shutdown.
        """
        assert engine_id in self._remote_agents

        # Notif-only engines (push-mode D side) have no descriptor state.
        for handle in self.dst_xfer_side_handles.pop(engine_id, {}).values():
            self.nixl_wrapper.release_dlist_handle(handle)
        if (peer := self._sub_block_peers.pop(engine_id, None)) is not None:
            for handles in peer.draft_dst_handles.values():
                for handle in handles:
                    self.nixl_wrapper.release_dlist_handle(handle)
        # Pop under the handshake lock; NIXL teardown stays outside it.
        with self._handshake_lock:
            agents = self._remote_agents.pop(engine_id)
            for address, eid in list(self._engine_by_address.items()):
                if eid == engine_id:
                    del self._engine_by_address[address]
        for agent_name in agents.values():
            self.nixl_wrapper.remove_remote_agent(agent_name)

        self._failed_remote_engines.discard(engine_id)
        self._invalid_remote_engines.discard(engine_id)
        self._disconnected_remote_engines -= {engine_id}

        self.kv_caches_base_addr.pop(engine_id, None)
        self.dst_num_blocks.pop(engine_id, None)
        self.dst_region_num_blocks.pop(engine_id, None)
        self.dst_region_group_ids.pop(engine_id, None)
        self.dst_uses_region_group_mapping.pop(engine_id, None)
        self.dst_region_mem_types.pop(engine_id, None)
        self.tp_mappings.pop(engine_id, None)
        self.draft_tp_mappings.pop(engine_id, None)
        if self.transfer_topo is not None:
            self.transfer_topo.unregister_remote_engine(engine_id)

        # Drop the cached clock offset; it is re-measured on the next handshake.
        self._engine_clock_offset.pop(engine_id, None)
        # A just-completed handshake may not have recorded activity yet, so
        # tolerate a missing entry.
        last_active = self._engine_last_active.pop(engine_id, None)
        if log_eviction and last_active is not None:
            logger.info(
                "Evicted stale remote engine %s (inactive for %.1fs).",
                engine_id,
                time.perf_counter() - last_active,
            )

    def __del__(self):
        with contextlib.suppress(Exception):
            self.shutdown()

    def _release_local_xfer_handles(self) -> None:
        try:
            for handle in self.src_xfer_handles_by_block_size.values():
                self.nixl_wrapper.release_dlist_handle(handle)
            for handles in self.src_xfer_handles_by_tp_ratio.values():
                for handle in handles:
                    self.nixl_wrapper.release_dlist_handle(handle)
            for dram_handles in self._dram_src_handles_by_tp_ratio.values():
                for dram_handle in dram_handles:
                    if dram_handle is not None:
                        self.nixl_wrapper.release_dlist_handle(dram_handle)
            for dram_handle in self._dram_src_handles_by_block_size.values():
                if dram_handle is not None:
                    self.nixl_wrapper.release_dlist_handle(dram_handle)
        finally:
            self.src_xfer_handles_by_block_size.clear()
            self.src_xfer_handles_by_tp_ratio.clear()
            self._dram_src_handles_by_tp_ratio.clear()
            self._dram_src_handles_by_block_size.clear()

    def _finish_shutdown(self) -> None:
        self._recving_transfers.clear()
        self._xfer_span_us.clear()
        try:
            self._release_local_xfer_handles()
        except Exception:
            logger.exception("NIXL dlist-handle release failed at shutdown.")
        try:
            for engine_id in list(self._remote_agents):
                self._cleanup_remote_engine(engine_id, log_eviction=False)
        except Exception:
            logger.exception("NIXL remote-engine cleanup failed at shutdown.")
        try:
            if not self._kv_unregistered:
                for desc in self._registered_descs:
                    self.nixl_wrapper.deregister_memory(desc)
        finally:
            self._registered_descs.clear()
            # Drop cache references before their owners release registered
            # host memory; handshake futures may outlive model-runner shutdown.
            self.device_kv_caches = {}
            self.host_xfer_buffers = {}

    def shutdown(self) -> None:
        """Shutdown the connector worker."""
        if not hasattr(self, "_handshake_initiation_executor"):
            # error happens during init, no need to shutdown
            return
        self._handshake_initiation_executor.shutdown(wait=False)
        if getattr(self, "_early_thread", None) is not None:
            self._early_stop.set()
            self._early_thread.join(timeout=5)
            self._early_thread = None
        if hasattr(self, "_lease_check_executor"):
            self._lease_check_executor.shutdown(wait=False, cancel_futures=True)
        for handles in self._recving_transfers.values():
            for handle in handles:
                self.nixl_wrapper.release_xfer_handle(handle)
        self._recving_transfers.clear()
        self._xfer_span_us.clear()
        self._finish_shutdown()
