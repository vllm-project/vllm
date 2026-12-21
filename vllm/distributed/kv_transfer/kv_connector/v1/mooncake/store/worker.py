# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# The transfer-thread scaffolding (KVTransferThread, KVCacheStoreSendingThread,
# KVCacheStoreRecvingThread) is adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Worker-side logic for MooncakeStoreConnector.

Includes the store worker, transfer threads, lookup server,
and MooncakeDistributedStore integration.
"""

import dataclasses
import functools
import heapq
import itertools
import math
import os
import pickle
import queue
import random
import socket
import threading
import struct
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import AbstractContextManager
from typing import Any, TypeVar

import torch
import zmq

import vllm.envs as envs
from vllm.config import ModelConfig, VllmConfig
from vllm.distributed import (
    get_dcp_group,
    get_pcp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import rdma_utils
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.bounded import (
    DEFAULT_STORE_OP_TIMEOUT_S,
    StoreCallGuard,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator import (  # noqa: E501
    ExternalCachedBlockPool,
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (  # noqa: E501
    BlobBlockHashes,
    ChunkedTokenDatabase,
    KeyMetadata,
    LBHNCStoreLayout,
    LBNHCStoreLayout,
    MooncakeLookupResult,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    PoolKey,
    RankLocalStoreLayout,
    ReqMeta,
    StoreShardId,
    TailKeyBoundary,
    TPShardedStoreLayout,
    group_compact_kernel_blocks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.protocol import (  # noqa: E501
    LOOKUP_MSG,
    RESET_MSG,
    RESP_ERR,
    RESP_OK,
    decode_lookup_response,
    encode_lookup_response,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.selective_lease import (  # noqa: E501
    SelectiveLookupLease,
    hit_loaded_keys,
    lookup_store_timeout,
)
from vllm.distributed.mooncake_store import MooncakeStoreConfig, setup_mooncake_store
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_ip, make_zmq_socket
from vllm.utils.torch_utils import is_non_overlapping_and_dense
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    maybe_convert_block_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    RSWASpec,
    SinkFullAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from .metrics import MooncakeStoreConnectorStats

logger = init_logger(__name__)

# Opt-in (K31_LOOKUP_PROBE_ONE_NS=1): with the selective lease on, lookup() probes
# one rank namespace per KV group; lease_hit() leases, and so re-checks, every
# rank namespace of the keys a hit loads.
_K31_LOOKUP_PROBE_ONE_NS = os.environ.get("K31_LOOKUP_PROBE_ONE_NS", "0") == "1"

MOONCAKE_NO_AVAILABLE_HANDLE = -200
MOONCAKE_OBJECT_NOT_FOUND = -704
# Result code of a get failed by debug_fail_loads (any negative code is a
# failed get; Mooncake's own transfer errors are negative too).
DEBUG_FAILED_GET = -1
MOONCAKE_OBJECT_HAS_LEASE = -706
# Superseded-checkpoint keys are removed after the master's read lease (granted
# by gets and by exists checks, default 60 s) has run out. A session whose
# lookups keep probing its old keys keeps re-leasing them, so retry a while.
DEFAULT_PRUNE_DELAY_S = 65.0
DEFAULT_PRUNE_MAX_ATTEMPTS = 10
# ``store_tail_rows``: tail objects hold only their rows, so they never share
# keys with whole-block tails of the historical format.
TAIL_ROWS_NAMESPACE = "@store_tail:rows1"
_T = TypeVar("_T")


def resolve_store_tp_size(extra_config: dict[str, Any]) -> int | None:
    """Resolve the common Store TP requested by connector config."""
    if extra_config.get("enable_store_tp_lcm") is True:
        prefill_tp_sizes = extra_config.get("prefill_tp_sizes")
        if not isinstance(prefill_tp_sizes, list) or not prefill_tp_sizes:
            return None
        if any(
            type(tp_size) is not int or tp_size <= 0 for tp_size in prefill_tp_sizes
        ):
            return None
        return math.lcm(*prefill_tp_sizes)

    store_tp_size = extra_config.get("store_tp_size")
    return store_tp_size if type(store_tp_size) is int and store_tp_size > 0 else None


_TAIL_ROWS_LOGGED = {"put": 0, "load": 0}


def _log_tail_rows(
    op: str, group_id: int, rows: int, sizes: list[int], layout: Any
) -> None:
    """The first few tail-row objects per direction, at INFO (a discriminator
    that the sized objects are put and read)."""
    if _TAIL_ROWS_LOGGED[op] >= 3:
        return
    _TAIL_ROWS_LOGGED[op] += 1
    logger.info(
        "Mooncake store tail rows %s: group %d, %d rows, %d bytes in %d slices "
        "(whole block %d bytes)",
        op,
        group_id,
        rows,
        sum(sizes),
        len(sizes),
        sum(layout.block_len),
    )


def _rotate_list(values: list[_T], offset: int) -> list[_T]:
    return values[offset:] + values[:offset]


def _replicate_config_supports_group_ids(
    replicate_config_cls: type[Any],
    replicate_config: Any,
) -> bool:
    if hasattr(replicate_config_cls, "group_ids"):
        return True
    return hasattr(replicate_config, "group_ids")


def _make_mooncake_group_id(metadata: KeyMetadata, chunk_hash: str) -> str:
    # Mooncake group ids describe the lifecycle unit. For vLLM, that unit is
    # a prefix chunk, so shard dimensions stay only in the object key.
    prefix = f"{metadata.cache_prefix}@" if metadata.cache_prefix else ""
    return (
        f"vllm-mooncake-store:{prefix}{metadata.model_name}"
        f"{metadata.store_namespace}@{chunk_hash}"
    )


# Mirrors FileStorageConfig::local_buffer_size in Mooncake C++.
DEFAULT_MOONCAKE_DISK_STAGING_BUFFER_BYTES = 1280 * 1024 * 1024

# Mirrors DirectIO alignment in Mooncake's AllocateBatch.
_DIRECT_IO_ALIGNMENT = 4096
_DIRECT_IO_PADDING_BYTES = 2 * _DIRECT_IO_ALIGNMENT


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _estimate_disk_offload_staging_bytes(size_list: list[int]) -> int:
    data_size = sum(size_list)
    return _align_up(data_size, _DIRECT_IO_ALIGNMENT) + _DIRECT_IO_PADDING_BYTES


def _sum_batch_bytes(sizes: list[list[int]]) -> int:
    return sum(sum(size) for size in sizes)


def _get_usable_disk_offload_buffer_budget_bytes(raw_budget_bytes: int) -> int:
    return max(1, int(raw_budget_bytes * envs.VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO))


def _split_disk_offload_load_batches(
    keys: list[str],
    addrs: list[list[int]],
    sizes: list[list[int]],
    usable_budget_bytes: int,
    raw_budget_bytes: int,
) -> tuple[list[tuple[list[str], list[list[int]], list[list[int]]]], str | None]:
    """Split a GET into sub-batches that fit the owner's staging buffer.

    ``addrs[i]`` / ``sizes[i]`` are scatter-gather lists (K/V or multi-layer
    segments) for key ``i``. ``usable_budget_bytes`` caps a multi-key batch;
    ``raw_budget_bytes`` is the hard per-key cap.

    Returns ``(batches, oversize_key)``. Aborts with ``([], key)`` if any
    single key exceeds ``raw_budget_bytes``; otherwise ``oversize_key`` is
    ``None``.
    """
    batches: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
    batch_keys: list[str] = []
    batch_addrs: list[list[int]] = []
    batch_sizes: list[list[int]] = []
    batch_bytes = 0

    for key, addr, size in zip(keys, addrs, sizes, strict=True):
        key_bytes = _estimate_disk_offload_staging_bytes(size)
        if key_bytes > raw_budget_bytes:
            return [], key
        if key_bytes > usable_budget_bytes:
            if batch_keys:
                batches.append((batch_keys, batch_addrs, batch_sizes))
                batch_keys, batch_addrs, batch_sizes = [], [], []
                batch_bytes = 0
            batches.append(([key], [addr], [size]))
            continue
        if batch_keys and batch_bytes + key_bytes > usable_budget_bytes:
            batches.append((batch_keys, batch_addrs, batch_sizes))
            batch_keys, batch_addrs, batch_sizes = [], [], []
            batch_bytes = 0
        batch_keys.append(key)
        batch_addrs.append(addr)
        batch_sizes.append(size)
        batch_bytes += key_bytes

    if batch_keys:
        batches.append((batch_keys, batch_addrs, batch_sizes))
    return batches, None


def _call_replica_predicate(replica_desc: Any, method_name: str) -> bool:
    method = getattr(replica_desc, method_name, None)
    if method is None:
        return False
    try:
        return bool(method())
    except Exception:
        return False


def _classify_replica_tier(replica_descs: Any) -> str:
    if not replica_descs:
        return "unknown"
    try:
        replica_desc = replica_descs[0]
    except (IndexError, KeyError, TypeError):
        return "unknown"

    if _call_replica_predicate(replica_desc, "is_memory_replica"):
        return "memory"
    if _call_replica_predicate(
        replica_desc, "is_disk_replica"
    ) or _call_replica_predicate(replica_desc, "is_local_disk_replica"):
        return "disk"
    return "unknown"


def _get_replica_tiers_by_key(store: Any, keys: list[str]) -> dict[str, str]:
    tiers_by_key = {key: "unknown" for key in keys}
    try:
        replica_descs_by_key = store.batch_get_replica_desc(keys)
    except Exception as e:
        logger.warning(
            "Failed to get Mooncake replica descriptors for tier logging "
            "(batch_keys=%d, error=%s); marking tiers unknown",
            len(keys),
            e,
        )
        return tiers_by_key

    for key in keys:
        if hasattr(replica_descs_by_key, "get"):
            replica_descs = replica_descs_by_key.get(key)
        else:
            try:
                replica_descs = replica_descs_by_key[key]
            except (KeyError, TypeError):
                replica_descs = None
        tiers_by_key[key] = _classify_replica_tier(replica_descs)
    return tiers_by_key


def _log_mooncake_load_tier_summary(
    req_id: str,
    batch_keys: list[str],
    load_results: list[int],
    tiers_by_key: dict[str, str],
) -> None:
    tier_counts = {"memory": 0, "disk": 0, "unknown": 0}
    bytes_by_tier = {"memory": 0, "disk": 0, "unknown": 0}
    success_keys = 0
    failed_keys = 0

    for index, key in enumerate(batch_keys):
        tier = tiers_by_key.get(key, "unknown")
        if tier not in tier_counts:
            tier = "unknown"
        tier_counts[tier] += 1

        value = load_results[index] if index < len(load_results) else -1
        if value >= 0:
            success_keys += 1
            bytes_by_tier[tier] += int(value)
        else:
            failed_keys += 1

    logger.info(
        "Mooncake load tier summary: req_id=%s batch_keys=%d "
        "memory_keys=%d disk_keys=%d unknown_keys=%d "
        "success_keys=%d failed_keys=%d bytes_by_tier=%s",
        req_id,
        len(batch_keys),
        tier_counts["memory"],
        tier_counts["disk"],
        tier_counts["unknown"],
        success_keys,
        failed_keys,
        bytes_by_tier,
    )


# ============================================================
# Transfer Threads
# ============================================================


class KVTransferThread(threading.Thread):
    """Base class for async KV cache transfer threads."""

    def __init__(
        self,
        store: Any,
        token_databases: list[ChunkedTokenDatabase],
        block_size: int,
        tp_rank: int,
        ready_event: threading.Event,
        name: str,
        record_operation: Callable[..., None] | None = None,
        request_queue: queue.Queue[Any] | None = None,
    ):
        super().__init__(daemon=True, name=name)
        self.store = store
        self.ready_event = ready_event
        self.block_size = block_size
        self.tp_rank = tp_rank
        self.token_databases = token_databases
        self._record_operation_cb = record_operation
        self.done_task_lock = threading.Lock()
        self.request_queue: queue.Queue[Any] = request_queue or queue.Queue()
        self.finished_requests: set[str] = set()
        self.kv_event_lock = threading.Lock()
        self.kv_events: list[BlockStored] = []
        # Bounded store calls (store_op_failover); None = direct calls.
        self.store_guard: StoreCallGuard | None = None

    # DSA-DP owner hooks; the worker binds its own when it creates the thread.
    @staticmethod
    def _dsa_dp_owner(
        g_idx: int, req_id: str, block_ids: Sequence[int] = ()
    ) -> int | None:
        return None

    @staticmethod
    def _dsa_dp_block_ids(
        g_idx: int, req_id: str, block_ids: list[int], to_global: bool = False
    ) -> list[int]:
        return block_ids

    def _store_call(
        self, op: str, fn: Callable[..., _T], *args: Any, keys: Sequence[str] = ()
    ) -> _T:
        """Run one RDMA store call, bounded by ``store_guard`` when set: a
        timeout raises, which the callers treat as a failed get / put."""
        if self.store_guard is None:
            return fn(*args)
        return self.store_guard.call(op, fn, *args, keys=keys)

    def add_request(self, request: ReqMeta) -> None:
        self.request_queue.put(request)

    def get_and_clear_finished_requests(self) -> set[str]:
        with self.done_task_lock:
            finished = self.finished_requests.copy()
            self.finished_requests.clear()
        return finished

    def set_finished_request(self, req_id: str):
        with self.done_task_lock:
            self.finished_requests.add(req_id)

    def run(self):
        self.ready_event.set()
        while True:
            request_data = None
            try:
                request_data = self.request_queue.get()
                if request_data is None:
                    logger.warning("Received a None request!")
                    self.request_queue.task_done()
                    continue
                self._handle_request(request_data)
            except Exception:
                req_id = getattr(request_data, "req_id", "<unknown>")
                logger.exception("Error in %s (req=%s)", self.name, req_id)

    def _handle_request(self, req_meta: Any):
        pass

    def _record_operation(
        self,
        operation: str,
        start_time: float,
        num_keys: int,
        *,
        num_bytes: int = 0,
        status: str = "ok",
        num_failed_keys: int = 0,
    ) -> None:
        if self._record_operation_cb is None:
            return
        self._record_operation_cb(
            operation=operation,
            duration_seconds=time.perf_counter() - start_time,
            num_keys=num_keys,
            num_bytes=num_bytes,
            status=status,
            num_failed_keys=num_failed_keys,
        )

    def update_kv_event(self, events: list[BlockStored]):
        with self.kv_event_lock:
            self.kv_events.extend(events)

    def get_kv_events(self) -> list[BlockStored]:
        with self.kv_event_lock:
            events = self.kv_events.copy()
            self.kv_events.clear()
        return events


class KVCacheStoreSendingThread(KVTransferThread):
    """Background thread for storing KV cache blocks to the store."""

    def __init__(
        self,
        store: Any,
        coord: MooncakeStoreCoordinator,
        token_databases: list[ChunkedTokenDatabase],
        block_size: int,
        tp_rank: int,
        group_put_steps: Sequence[int],
        kv_role: str,
        ready_event: threading.Event,
        enable_kv_event: bool = False,
        replicate_config: Any = None,
        enable_group_semantics: bool = False,
        supports_group_ids: bool = False,
        record_operation: Callable[..., None] | None = None,
        group_participates: Sequence[bool] | None = None,
    ):
        super().__init__(
            store,
            token_databases,
            block_size,
            tp_rank,
            ready_event,
            name="KVCacheStoreSendingThread",
            record_operation=record_operation,
        )
        # Only ranks with identical group bytes may stripe PUTs (e.g., MLA).
        self.group_put_steps = group_put_steps
        self.coord = coord
        self.kv_role = kv_role
        self.group_participates = (
            list(group_participates)
            if group_participates is not None
            else [True] * len(token_databases)
        )
        # Superseded-checkpoint removals waiting for their read leases to end:
        # (due time, keys, attempts so far).
        self.prune_delay_s = DEFAULT_PRUNE_DELAY_S
        self.prune_max_attempts = DEFAULT_PRUNE_MAX_ATTEMPTS
        self._prune_queue: deque[tuple[float, list[str], int]] = deque()
        # Removals with their own delays (``prune_policy``, idle-tail TTL), by
        # due time: (due time, tie-break, keys, attempts so far).
        self.prune_idle_tail_ttl_s = 0.0
        self._prune_heap: list[tuple[float, int, list[str], int]] = []
        self._prune_seq = itertools.count()
        # req_id -> ids of its store jobs that are still queued or running.
        # Keying by store_job_id, which never repeats for the engine's lifetime,
        # rather than counting jobs per request id makes the ledger immune to id
        # reuse across preemption: a job left over from a retired generation is
        # missing from the set its resumed generation builds, so it can no longer
        # retire that generation, rewind its resume offset, or mark it skipped.
        self.stored_requests: dict[str, set[int]] = {}
        # store_job_id -> times this rank finished with it, drained every step
        # so the scheduler can release the blocks it referenced for those jobs.
        self._completed_saves: dict[int, int] = {}
        self.enable_kv_event = enable_kv_event
        # Caller always passes a non-None ReplicateConfig — see
        # MooncakeStoreWorker.__init__ where store_replicate_config is built.
        self.replicate_config = replicate_config
        self.enable_group_semantics = enable_group_semantics
        self.supports_group_ids = supports_group_ids

        # Pause store requests when CPU/disk offloading is under pressure.
        self._store_pressure_active = False
        self._skip_store_requests: set[str] = set()

        # Per-request high-water mark of tokens actually persisted; the next
        # batch resumes here, so pressure-skipped or failed ranges are retried.
        self._saved_offset: dict[str, int] = {}
        # Retained only after a failed store so retry events can recover the
        # token suffix without full snapshots on the normal path.
        self._retry_token_ids: dict[str, tuple[int, list[int]]] = {}

    def add_request(self, request: ReqMeta) -> None:
        # Register before enqueueing so a job is never picked up unledgered.
        assert request.store_job_id is not None
        with self.done_task_lock:
            self.stored_requests.setdefault(request.req_id, set()).add(
                request.store_job_id
            )
        super().add_request(request)

    def is_live_store_job(self, req_meta: ReqMeta) -> bool:
        with self.done_task_lock:
            return req_meta.store_job_id in self.stored_requests.get(
                req_meta.req_id, ()
            )

    def delete_finished_stored_request(self, req_id: str):
        with self.done_task_lock:
            if req_id in self.stored_requests:
                del self.stored_requests[req_id]
            self._skip_store_requests.discard(req_id)
            self._saved_offset.pop(req_id, None)
            self._retry_token_ids.pop(req_id, None)

    def finish_store_job(self, req_meta: ReqMeta) -> None:
        """Retire a job from the ledger and report its blocks as no longer read.

        Every path out of a job must reach this, skips and failures included: a
        job that never reports leaves its blocks referenced for the rest of the
        run. The discard is a no-op for a job whose generation already retired.
        """
        store_job_id = req_meta.store_job_id
        assert store_job_id is not None, (
            "a queued store job always carries a store_job_id"
        )
        with self.done_task_lock:
            live = self.stored_requests.get(req_meta.req_id)
            if live is not None:
                live.discard(store_job_id)
            self._completed_saves[store_job_id] = (
                self._completed_saves.get(store_job_id, 0) + 1
            )

    def take_completed_saves(self) -> dict[int, int]:
        with self.done_task_lock:
            completed = self._completed_saves
            self._completed_saves = {}
        return completed

    def _record_saved(self, req_meta: ReqMeta, token_len: int) -> None:
        # Guard on job liveness so neither a concurrent finish/preempt pop nor a
        # stale job's offset is written back over the live generation's.
        with self.done_task_lock:
            if req_meta.store_job_id in self.stored_requests.get(req_meta.req_id, ()):
                self._saved_offset[req_meta.req_id] = token_len

    def _get_retry_token_ids(self, req_meta: ReqMeta) -> tuple[int, list[int]] | None:
        """Return retry state only if this store job is still live."""
        with self.done_task_lock:
            if req_meta.store_job_id not in self.stored_requests.get(
                req_meta.req_id, ()
            ):
                return None
            return self._retry_token_ids.get(req_meta.req_id)

    def _update_retry_token_ids(
        self,
        req_meta: ReqMeta,
        save_completed: bool,
        token_ids_start: int,
        event_token_ids: list[int] | None,
    ) -> None:
        """Update retry state without letting a stale job touch a reused ID."""
        with self.done_task_lock:
            if req_meta.store_job_id not in self.stored_requests.get(
                req_meta.req_id, ()
            ):
                return
            if save_completed:
                self._retry_token_ids.pop(req_meta.req_id, None)
            elif event_token_ids is not None:
                self._retry_token_ids[req_meta.req_id] = (
                    token_ids_start,
                    event_token_ids,
                )

    def _should_skip_request(self, req_id: str) -> bool:
        with self.done_task_lock:
            return self._store_pressure_active and req_id in self._skip_store_requests

    def _mark_request_skipped_for_pressure(self, req_meta: ReqMeta) -> bool:
        req_id = req_meta.req_id
        with self.done_task_lock:
            already_skipped = req_id in self._skip_store_requests
            self._store_pressure_active = True
            # The pressure itself is global, but only a live job may sentence its
            # own request to being skipped.
            if req_meta.store_job_id in self.stored_requests.get(req_id, ()):
                self._skip_store_requests.add(req_id)
        return already_skipped

    def _clear_store_pressure(self) -> bool:
        with self.done_task_lock:
            if not self._store_pressure_active and not self._skip_store_requests:
                return False
            self._store_pressure_active = False
            self._skip_store_requests.clear()
        return True

    def _boundary_puts(
        self, req_meta: ReqMeta
    ) -> list[tuple[str, list[int], list[int], KeyMetadata]]:
        """Puts for ``req_meta.boundary_puts``: each block under the hash of
        the prefix ending at its ``num_tokens``.

        The scheduler resolves and pins every block, so none is looked up
        positionally here. That matters for mamba "align" states: ``store_mask``
        masks mamba groups out of the normal save, which resolves a chunk's
        address as ``req_meta.block_ids[g][start // block_size]``. An align-mode
        table is mutated in place (a superseded state block is freed and
        nulled; speculative blocks relocate) without telling the connector, so
        a retried positional read could hit a block that now belongs to another
        request. The handed-off block *is* the state.
        """
        hash_block_size = self.coord.hash_block_size
        puts: list[tuple[str, list[int], list[int], KeyMetadata]] = []
        for group_id, block_id, num_tokens in req_meta.boundary_puts or []:
            if (
                not self.group_participates[group_id]
                or num_tokens == 0
                or block_id == NULL_BLOCK_ID
            ):
                continue
            # A negative index would silently key the block by the last hash.
            assert num_tokens % hash_block_size == 0, (
                f"Boundary put at {num_tokens} tokens is not a multiple of the "
                f"hash block size {hash_block_size}"
            )
            hash_idx = num_tokens // hash_block_size - 1
            if hash_idx >= len(req_meta.block_hashes):
                continue
            db = self.token_databases[group_id]
            dsa_owner = self._dsa_dp_owner(group_id, req_meta.req_id, [block_id])
            if dsa_owner is not None:
                # DSA-DP: only the owner card holds the block.
                if dsa_owner != self.tp_rank:
                    continue
                (block_id,) = self._dsa_dp_block_ids(
                    group_id, req_meta.req_id, [block_id]
                )
            else:
                # Distribute across ranks by the same rule as normal chunks.
                put_step = self.group_put_steps[group_id]
                put_step_rank = (self.tp_rank + group_id) % put_step
                if (cdiv(num_tokens, db.block_size) - 1) % put_step != put_step_rank:
                    continue
            tail_rows = num_tokens % db.block_size
            layout = db.store_layout
            if tail_rows and getattr(layout, "tail_rows_on", False):
                addr, size = layout.prepare_value_for_block_rows(block_id, tail_rows)
                _log_tail_rows("put", group_id, tail_rows, size, layout)
            else:
                addr, size = db.prepare_value_for_block(block_id)
            puts.append(
                (db.key_for(req_meta.block_hashes[hash_idx]), addr, size, db.metadata)
            )
        return puts

    # lag1 origin objects: the producer's resume point of a stored state, as a
    # little-endian int64, under the state's key plus this suffix.
    _ORIGIN_SUFFIX = "#origin"

    def _origin_key(self, num_tokens: int, hashes: Sequence[BlockHash]) -> str | None:
        """The origin object key of the state at ``num_tokens`` (keyed by the
        first participating state group's key), or None when there is none."""
        idx = num_tokens // self.coord.hash_block_size - 1
        if num_tokens <= 0 or not 0 <= idx < len(hashes):
            return None
        for group_id, db in enumerate(self.token_databases):
            spec = self.coord.kv_cache_groups[group_id].kv_cache_spec
            if self.group_participates[group_id] and _has_state_spec(spec):
                try:
                    return db.key_for(hashes[idx]) + self._ORIGIN_SUFFIX
                except RuntimeError:
                    # Non rank-local (TP-sharded) layouts: no single key.
                    return None
        return None

    def _store_state_origins(self, req_meta: ReqMeta) -> None:
        """lag1: record ``state_origin_tokens`` as the origin object of every
        state this job stored. Best effort: a missing object only means a later
        request on another rank cannot prune that origin early (it still goes
        with the lag TTL or eviction)."""
        origin = req_meta.state_origin_tokens
        if origin <= 0:
            return
        bounds = {
            n
            for g, _, n in req_meta.boundary_puts or []
            if n > origin
            and _has_state_spec(self.coord.kv_cache_groups[g].kv_cache_spec)
        }
        value = struct.pack("<q", origin)
        for n in sorted(bounds):
            key = self._origin_key(n, req_meta.block_hashes)
            if key is None:
                continue
            start = time.perf_counter()
            try:
                ret = self._store_call(
                    "origin_put", self.store.put, key, value, keys=[key]
                )
            except Exception as e:
                logger.debug("Mooncake origin put %s failed: %s", key, e)
                ret = -1
            self._record_operation(
                "origin_put",
                start,
                1,
                num_bytes=len(value),
                status="ok" if ret == 0 else "error",
                num_failed_keys=int(ret != 0),
            )

    def _prune_origin_lookups(self, req_meta: ReqMeta) -> None:
        """lag1: for each resume state produced on another rank, read its
        origin object and queue that origin state (with its own origin object)
        for removal after the given delay."""
        for resume, delay_s in req_meta.prune_origin_lookups:
            key = self._origin_key(resume, req_meta.block_hashes)
            if key is None:
                continue
            start = time.perf_counter()
            try:
                raw = self._store_call("origin_get", self.store.get, key, keys=[key])
            except Exception as e:
                logger.debug("Mooncake origin get %s failed: %s", key, e)
                raw = b""
            origin = struct.unpack("<q", raw)[0] if len(raw) == 8 else 0
            self._record_operation(
                "origin_get", start, 1, num_bytes=len(raw), status="ok"
            )
            if not 0 < origin < resume:
                continue
            keys = self._resume_state_keys(origin, req_meta.block_hashes)
            if keys:
                okey = self._origin_key(origin, req_meta.block_hashes)
                self._queue_prune(keys + ([okey] if okey else []), delay_s)

    def _prune_superseded(self, req_meta: ReqMeta) -> None:
        """Remove this rank's keys of the state the request resumed from.

        Called after the request's newer boundary state is stored, so the
        session always keeps a resume point. Removes, at the resume boundary,
        every state group's key and the non-state groups' sub-block keys
        (partial tails, also one hash unit later for the speculative margin);
        block-aligned non-state keys are chain blocks and are kept. Keys under
        a lease (being loaded) are not removed.
        """
        keys = self._resume_state_keys(
            req_meta.prune_resume_tokens, req_meta.block_hashes
        )
        if keys:
            # The lookup that found this resume point leased its keys; remove
            # them once that lease has run out.
            self._prune_queue.append((time.monotonic() + self.prune_delay_s, keys, 0))

    def _resume_state_keys(
        self, resume: int, hashes: Sequence[BlockHash]
    ) -> list[str] | None:
        """This rank's keys of the resume state at ``resume`` tokens."""
        hash_block_size = self.coord.hash_block_size
        if resume <= 0 or resume % hash_block_size or not hashes:
            return None
        keys: list[str] = []
        try:
            for group_id, db in enumerate(self.token_databases):
                if not self.group_participates[group_id]:
                    continue
                spec = self.coord.kv_cache_groups[group_id].kv_cache_spec
                if _has_state_spec(spec):
                    bounds: tuple[int, ...] = (resume,)
                else:
                    bounds = tuple(
                        t
                        for t in (resume, resume + hash_block_size)
                        if t % db.block_size
                    )
                for t in bounds:
                    idx = t // hash_block_size - 1
                    if 0 <= idx < len(hashes):
                        keys.append(db.key_for(hashes[idx]))
        except RuntimeError:
            # Non rank-local (TP-sharded) layouts have no single key per hash.
            return None
        return keys

    def _queue_prune(self, keys: list[str], delay_s: float, attempts: int = 0) -> None:
        heapq.heappush(
            self._prune_heap,
            (time.monotonic() + delay_s, next(self._prune_seq), keys, attempts),
        )

    def _prune_policy_targets(self, req_meta: ReqMeta) -> None:
        """Queue the resume states named by ``req_meta.prune_targets``, each
        with its origin object."""
        for resume, delay_s in req_meta.prune_targets:
            keys = self._resume_state_keys(resume, req_meta.block_hashes)
            if keys:
                okey = self._origin_key(resume, req_meta.block_hashes)
                self._queue_prune(keys + ([okey] if okey else []), delay_s)

    def _queue_idle_tail_expiry(self, req_meta: ReqMeta) -> None:
        """Expire this job's boundary states ``prune_idle_tail_ttl_s`` after
        they are stored: a live chain supersedes its state well before then, so
        what is left belongs to chains that stopped."""
        keys = [key for key, _, _, _ in self._boundary_puts(req_meta)]
        if keys:
            self._queue_prune(keys, self.prune_idle_tail_ttl_s)

    def _drain_prune_queue(self) -> None:
        """Remove queued superseded keys whose read leases have run out.

        Keys still leased (read or probed again) are retried later, up to
        ``prune_max_attempts`` times; keys already gone count as removed.
        """
        now = time.monotonic()
        due: list[tuple[list[str], int]] = []
        while self._prune_queue and self._prune_queue[0][0] <= now:
            _, keys, attempts = self._prune_queue.popleft()
            due.append((keys, attempts))
        num_fifo = len(due)
        while self._prune_heap and self._prune_heap[0][0] <= now:
            _, _, keys, attempts = heapq.heappop(self._prune_heap)
            due.append((keys, attempts))
        if not due:
            return
        keys = [key for batch, _ in due for key in batch]
        start = time.perf_counter()
        try:
            res = self.store.batch_remove(keys)
        except Exception as e:
            self._record_operation(
                "prune_remove",
                start,
                len(keys),
                status="error",
                num_failed_keys=len(keys),
            )
            logger.debug("Mooncake prune of %d keys failed: %s", len(keys), e)
            return
        codes = dict(zip(keys, res))
        failed = 0
        for i, (batch, attempts) in enumerate(due):
            leased = [k for k in batch if codes[k] == MOONCAKE_OBJECT_HAS_LEASE]
            if leased and attempts + 1 < self.prune_max_attempts:
                if i >= num_fifo:
                    self._queue_prune(leased, self.prune_delay_s, attempts + 1)
                    continue
                self._prune_queue.append(
                    (time.monotonic() + self.prune_delay_s, leased, attempts + 1)
                )
            failed += sum(
                1 for k in batch if codes[k] not in (0, MOONCAKE_OBJECT_NOT_FOUND)
            )
        self._record_operation(
            "prune_remove",
            start,
            len(keys),
            status="partial_failure" if failed else "ok",
            num_failed_keys=failed,
        )

    def _maybe_offload_boundary_states(self, req_meta: ReqMeta) -> bool:
        """Persist this job's boundary puts, deduped against the store.

        These are every mamba key the connector writes (``store_mask`` excludes
        mamba groups from the positional normal save) plus the other groups'
        partial-tail blocks in the normal save's lcm gap.

        Returns:
            True when no put is needed or every put succeeds, False otherwise.

        """
        if not req_meta.boundary_puts or not req_meta.block_hashes:
            return True
        puts = self._boundary_puts(req_meta)

        if not puts:
            return True
        keys = [key for key, _, _, _ in puts]
        addrs = [addr for _, addr, _, _ in puts]
        sizes = [size for _, _, size, _ in puts]
        group_ids: list[str] | None = (
            [
                _make_mooncake_group_id(metadata, key.rsplit("@", 1)[-1])
                for key, _, _, metadata in puts
            ]
            if self.enable_group_semantics and self.supports_group_ids
            else None
        )
        exists_start = time.perf_counter()
        try:
            exists = self.store.batch_is_exist(keys)
        except Exception as e:
            self._record_operation(
                "save_exists",
                exists_start,
                len(keys),
                status="error",
                num_failed_keys=len(keys),
            )
            logger.error(
                "Failed to check boundary-state keys for request %s: %s",
                req_meta.req_id,
                e,
            )
            return False
        self._record_operation("save_exists", exists_start, len(keys))
        missing = [i for i, e in enumerate(exists) if e != 1]
        if not missing:
            return True
        keys = [keys[i] for i in missing]
        addrs = [addrs[i] for i in missing]
        sizes = [sizes[i] for i in missing]
        if group_ids is not None:
            group_ids = [group_ids[i] for i in missing]
        if req_meta.current_event is not None:
            # Fence the CoW block copy enqueued earlier this step.
            req_meta.current_event.synchronize()
        if group_ids is not None:
            assert len(group_ids) == len(keys)
            self.replicate_config.group_ids = group_ids
        batch_bytes = _sum_batch_bytes(sizes)
        put_start = time.perf_counter()
        try:
            res = self._store_call(
                "save_put",
                self.store.batch_put_from_multi_buffers,
                keys,
                addrs,
                sizes,
                self.replicate_config,
                keys=keys,
            )
        except Exception as e:
            self._record_operation(
                "save_put",
                put_start,
                len(keys),
                num_bytes=batch_bytes,
                status="error",
                num_failed_keys=len(keys),
            )
            logger.error(
                "Failed to put boundary-state keys for request %s: %s",
                req_meta.req_id,
                e,
            )
            return False

        failed = [i for i, value in enumerate(res) if value < 0]
        self._record_operation(
            "save_put",
            put_start,
            len(keys),
            num_bytes=batch_bytes,
            status="partial_failure" if failed else "ok",
            num_failed_keys=len(failed),
        )
        if failed:
            failed_codes = {res[i] for i in failed}
            logger.warning(
                "Boundary-state put failed for request %s: %d/%d keys failed "
                "(codes=%s)",
                req_meta.req_id,
                len(failed),
                len(keys),
                failed_codes,
            )
            if MOONCAKE_NO_AVAILABLE_HANDLE in failed_codes:
                self._mark_request_skipped_for_pressure(req_meta)
            return False

        if self._clear_store_pressure():
            logger.info(
                "Mooncake CPU/disk offloading pressure cleared after a "
                "successful boundary-state batch"
            )
        return True

    def _handle_request(self, req_meta: ReqMeta):
        if self._prune_queue or self._prune_heap:
            self._drain_prune_queue()
        # The single `finally` is the only way out, so the scheduler releases
        # this job's GPU block references however the job ends.
        save_completed = False
        token_len = 0
        req_id = req_meta.req_id
        event_token_ids = req_meta.token_ids
        token_ids_start = req_meta.token_ids_start
        try:
            # Cache hits are always a multiple of ``lcm_block_size`` tokens,
            # which is also ``store_mask``'s precondition.
            lcm_block_size = self.coord.lcm_block_size
            token_len = req_meta.token_len_chunk // lcm_block_size * lcm_block_size
            block_ids_per_group = req_meta.block_ids
            current_event = req_meta.current_event

            if not self.is_live_store_job(req_meta):
                return

            if self.enable_kv_event:
                retry_token_ids = self._get_retry_token_ids(req_meta)
                if retry_token_ids is not None and event_token_ids is not None:
                    retry_start, retry_ids = retry_token_ids
                    if retry_start + len(retry_ids) == token_ids_start:
                        event_token_ids = retry_ids + event_token_ids
                        token_ids_start = retry_start

            if self._should_skip_request(req_id):
                logger.debug(
                    "Skipping Mooncake store for request %s while CPU/disk "
                    "offloading is under pressure",
                    req_id,
                )
                return

            # Offload the handed-off mamba boundary states (independent of the
            # normal positional save, which may be skipped this step).
            if not self._maybe_offload_boundary_states(req_meta):
                return
            if req_meta.state_origin_tokens and req_meta.boundary_puts:
                self._store_state_origins(req_meta)
            if req_meta.prune_resume_tokens:
                self._prune_superseded(req_meta)
            if req_meta.prune_targets:
                self._prune_policy_targets(req_meta)
            if req_meta.prune_origin_lookups:
                self._prune_origin_lookups(req_meta)
            if self.prune_idle_tail_ttl_s > 0 and req_meta.boundary_puts:
                self._queue_idle_tail_expiry(req_meta)

            if token_len == 0:
                return

            # Resume from where this rank left off; only the new suffix is saved.
            save_start = self._saved_offset.get(req_id, 0)

            # Within each lcm region only per-spec relevant chunks are loaded
            # (e.g., SWA or linear attn), so mask out irrelevant chunks
            store_masks = self.coord.store_mask(
                token_len,
                save_start,
                num_prompt_tokens=req_meta.prefill_end_tokens,
            )

            starts: list[int] = []
            ends: list[int] = []
            keys: list[str] = []
            event_specs: list[tuple[int, int, int, BlockHash]] | None = (
                [] if self.enable_kv_event else None
            )
            group_indices: list[int] = []
            store_shard_ids: list[StoreShardId] = []
            for g_idx, db in enumerate(self.token_databases):
                if not self.group_participates[g_idx]:
                    continue
                # Rotate the stride phase per group to balance load across ranks.
                put_step = self.group_put_steps[g_idx]
                put_step_rank = (self.tp_rank + g_idx) % put_step
                dsa_owner = self._dsa_dp_owner(
                    g_idx, req_id, block_ids_per_group[g_idx]
                )
                if dsa_owner is not None:
                    # DSA-DP: only the owner card holds this request's DSA KV;
                    # it saves every chunk, the other cards none.
                    if dsa_owner != self.tp_rank:
                        continue
                    put_step, put_step_rank = 1, 0
                group_blocks = block_ids_per_group[g_idx]
                for start, end, block_hash in db.process_tokens(
                    token_len,
                    req_meta.block_hashes,
                    mask_num=save_start,
                    chunk_mask=store_masks[g_idx],
                    put_step=put_step,
                    put_step_rank=put_step_rank,
                ):
                    block_idx = start // db.block_size
                    group_blocks = block_ids_per_group[g_idx]
                    if block_idx >= len(group_blocks) or (
                        group_blocks[block_idx] == NULL_BLOCK_ID
                    ):
                        logger.debug(
                            "Skipping unavailable Mooncake store source block "
                            "(req=%s, group=%d, block=%d)",
                            req_id,
                            g_idx,
                            block_idx,
                        )
                        continue
                    for store_shard_id in db.store_layout.local_shard_ids:
                        starts.append(start)
                        ends.append(end)
                        keys.append(db.store_layout.key_for(store_shard_id, block_hash))
                        group_indices.append(g_idx)
                        store_shard_ids.append(store_shard_id)
                        if event_specs is not None:
                            event_specs.append((start, end, g_idx, block_hash))

            if not keys:
                self._record_saved(req_meta, token_len)
                save_completed = True
                return

            # Check which blocks already exist (dedup)
            save_exists_start = time.perf_counter()
            try:
                exists_states = self.store.batch_is_exist(keys)
            except Exception:
                self._record_operation(
                    "save_exists",
                    save_exists_start,
                    len(keys),
                    status="error",
                    num_failed_keys=len(keys),
                )
                raise
            self._record_operation(
                "save_exists",
                save_exists_start,
                len(keys),
            )
            missing_indices = [
                i for i, exists in enumerate(exists_states) if exists != 1
            ]

            if not missing_indices:
                self._record_saved(req_meta, token_len)
                save_completed = True
                return

            if len(missing_indices) != len(keys):
                starts = [starts[i] for i in missing_indices]
                ends = [ends[i] for i in missing_indices]
                keys = [keys[i] for i in missing_indices]
                if event_specs is not None:
                    event_specs = [event_specs[i] for i in missing_indices]
                group_indices = [group_indices[i] for i in missing_indices]
                store_shard_ids = [store_shard_ids[i] for i in missing_indices]

            group_ids = (
                [
                    _make_mooncake_group_id(
                        self.token_databases[g_idx].metadata,
                        key.rsplit("@", 1)[-1],
                    )
                    for key, g_idx in zip(keys, group_indices, strict=True)
                ]
                if self.enable_group_semantics and self.supports_group_ids
                else None
            )

            logger.debug(
                "Storing KV cache for %d blocks (groups=%s) for request %s",
                len(keys),
                set(group_indices),
                req_id,
            )

            addrs: list[list[int]] = []
            sizes: list[list[int]] = []
            chunks_per_group: list[list[tuple[int, int]]] = [
                [] for _ in self.token_databases
            ]
            shards_per_group: list[list[StoreShardId]] = [
                [] for _ in self.token_databases
            ]
            for start, end, g_idx, store_shard_id in zip(
                starts,
                ends,
                group_indices,
                store_shard_ids,
                strict=True,
            ):
                chunks_per_group[g_idx].append((start, end))
                shards_per_group[g_idx].append(store_shard_id)
            for g_idx, chunks in enumerate(chunks_per_group):
                if not chunks:
                    continue
                db = self.token_databases[g_idx]
                group_addrs, group_sizes, _ = db.store_layout.prepare_values(
                    chunks,
                    self._dsa_dp_block_ids(g_idx, req_id, block_ids_per_group[g_idx]),
                    shards_per_group[g_idx],
                )
                addrs.extend(group_addrs)
                sizes.extend(group_sizes)

            if current_event is not None:
                current_event.synchronize()

            if group_ids is not None:
                assert len(group_ids) == len(keys)
                self.replicate_config.group_ids = group_ids

            failed_indices: set[int] = set()
            put_had_exception = False
            batch_bytes = _sum_batch_bytes(sizes)
            put_start = time.perf_counter()
            try:
                res = self._store_call(
                    "save_put",
                    self.store.batch_put_from_multi_buffers,
                    keys,
                    addrs,
                    sizes,
                    self.replicate_config,
                    keys=keys,
                )
            except Exception as e:
                self._record_operation(
                    "save_put",
                    put_start,
                    len(keys),
                    num_bytes=batch_bytes,
                    status="error",
                    num_failed_keys=len(keys),
                )
                logger.error("Failed to put key %s, error: %s", keys, e)
                put_had_exception = True
            else:
                failed_indices = {i for i, value in enumerate(res) if value < 0}
                self._record_operation(
                    "save_put",
                    put_start,
                    len(keys),
                    num_bytes=batch_bytes,
                    status="partial_failure" if failed_indices else "ok",
                    num_failed_keys=len(failed_indices),
                )
                failed_codes = {res[i] for i in failed_indices}
                if failed_indices:
                    logger.warning(
                        "batch_put failed: %d/%d keys failed "
                        "(codes=%s, batch_bytes=%d), first_key=%s",
                        len(failed_indices),
                        len(keys),
                        failed_codes,
                        batch_bytes,
                        keys[0],
                    )
                if (
                    MOONCAKE_NO_AVAILABLE_HANDLE in failed_codes
                    and not self._mark_request_skipped_for_pressure(req_meta)
                ):
                    logger.warning(
                        "Detected Mooncake CPU/disk offloading pressure "
                        "(NO_AVAILABLE_HANDLE); skipping future store "
                        "batches for request %s until a later store batch succeeds",
                        req_id,
                    )

            if not put_had_exception and not failed_indices:
                self._record_saved(req_meta, token_len)
                save_completed = True
                if self._clear_store_pressure():
                    logger.info(
                        "Mooncake CPU/disk offloading pressure cleared "
                        "after a successful store batch"
                    )

            stored_events: list[BlockStored] = []
            if self.enable_kv_event and not put_had_exception:
                assert event_specs is not None
                # BlockStored is a logical-block event, while one block may map
                # to several Store shards. Emit once only after every missing
                # shard for that block succeeded. Shards that already existed
                # were removed before this mapping and are already satisfied.
                indices_by_event: dict[tuple[int, int, int, BlockHash], list[int]] = {}
                for index, event_spec in enumerate(event_specs):
                    indices_by_event.setdefault(event_spec, []).append(index)

                token_ids_end = token_ids_start + len(event_token_ids or ())
                for (
                    s,
                    end,
                    g_idx,
                    block_hash,
                ), event_indices in indices_by_event.items():
                    if any(index in failed_indices for index in event_indices):
                        continue
                    db = self.token_databases[g_idx]
                    token_ids = (
                        event_token_ids[s - token_ids_start : end - token_ids_start]
                        if event_token_ids is not None
                        and token_ids_start <= s
                        and end <= token_ids_end
                        else []
                    )
                    stored_events.append(
                        BlockStored(
                            block_hashes=[maybe_convert_block_hash(block_hash)],
                            # Store filtering can separate adjacent request
                            # blocks, so derive the predecessor from the request.
                            parent_block_hash=(
                                maybe_convert_block_hash(
                                    req_meta.block_hashes[s // db.hash_block_size - 1]
                                )
                                if s > 0
                                else None
                            ),
                            token_ids=token_ids,
                            block_size=db.block_size,
                            lora_id=None,
                            medium="cpu",
                            lora_name=None,
                            group_idx=g_idx,
                        )
                    )

            if self.enable_kv_event and stored_events:
                self.update_kv_event(stored_events)
        finally:
            if self.enable_kv_event and token_len:
                self._update_retry_token_ids(
                    req_meta,
                    save_completed,
                    token_ids_start,
                    event_token_ids,
                )
            self.finish_store_job(req_meta)
            self.request_queue.task_done()


class KVCacheStoreRecvingThread(KVTransferThread):
    """Background thread for loading KV cache blocks from the store."""

    # Test only: see MooncakeStoreWorker._debug_fail_same_step_loads.
    debug_fail_same_step_loads: float = 0.0
    # Test only: see MooncakeStoreWorker._debug_fail_loads.
    debug_fail_loads: float = 0.0

    def __init__(
        self,
        store: Any,
        coord: MooncakeStoreCoordinator,
        token_databases: list[ChunkedTokenDatabase],
        block_size: int,
        tp_rank: int,
        ready_event: threading.Event,
        disk_offload_buffer_budget_bytes: int | None = None,
        record_operation: Callable[..., None] | None = None,
        request_queue: queue.Queue[Any] | None = None,
        group_participates: Sequence[bool] | None = None,
        is_hma_required: bool = False,
    ):
        # Set by MooncakeStoreWorker: reports a same-step load's end (failed?)
        # to the step waiting for it.
        self.report_same_step_done: Callable[[str, bool], None] | None = None
        # Whether the load being handled is a same-step load.
        self._same_step = False
        super().__init__(
            store,
            token_databases,
            block_size,
            tp_rank,
            ready_event,
            name="KVCacheStoreRecvingThread",
            record_operation=record_operation,
            request_queue=request_queue,
        )
        self.group_participates = (
            list(group_participates)
            if group_participates is not None
            else [True] * len(token_databases)
        )
        # _invalid_block_ids can be access by both the Worker and RecvingThread
        self._invalid_block_ids_lock = threading.Lock()
        self._invalid_block_ids: set[int] = set()
        # With HMA the scheduler tracks a single merged group while block IDs
        # are only unique within a group, so failures are reported per request.
        self._is_hma_required = is_hma_required
        self._failed_requests: set[str] = set()
        # Requests in finished_requests whose load finished without any error.
        # Guarded by done_task_lock. These may be reported early by
        # take_clean_finished_requests() instead of in-band.
        self._clean_finished: set[str] = set()
        self.disk_offload_buffer_budget_bytes = disk_offload_buffer_budget_bytes
        self.usable_disk_offload_buffer_budget_bytes = (
            None
            if disk_offload_buffer_budget_bytes is None
            else _get_usable_disk_offload_buffer_budget_bytes(
                disk_offload_buffer_budget_bytes
            )
        )
        self.coord = coord

    def _add_load_error_block_ids(self, block_ids: list[int]) -> None:
        with self._invalid_block_ids_lock:
            self._invalid_block_ids.update(block_ids)

    def set_failed_request(self, req_id: str):
        with self.done_task_lock:
            self._failed_requests.add(req_id)

    def set_finished_request(self, req_id: str, clean: bool = False) -> None:
        with self.done_task_lock:
            # Only a single clean sighting may be reported early; anything else
            # is left to the in-band report alongside its load errors. Dedup is
            # per thread: a load is queued once, so it runs on one thread.
            if clean and req_id not in self.finished_requests:
                self._clean_finished.add(req_id)
            else:
                self._clean_finished.discard(req_id)
            self.finished_requests.add(req_id)

    def get_and_clear_finished_requests(self, include_clean: bool = True) -> set[str]:
        """Drain finished loads for the in-band report.

        With include_clean=False, clean loads stay pending for
        take_clean_finished_requests().
        """
        with self.done_task_lock:
            if include_clean:
                finished, self.finished_requests = self.finished_requests, set()
                self._clean_finished.clear()
            else:
                finished = self.finished_requests - self._clean_finished
                self.finished_requests = set(self._clean_finished)
        return finished

    def take_clean_finished_requests(self) -> set[str]:
        """Drain the loads that finished without any error."""
        with self.done_task_lock:
            clean, self._clean_finished = self._clean_finished, set()
            self.finished_requests -= clean
        return clean

    def get_and_clear_failed_requests(self) -> set[str]:
        with self.done_task_lock:
            failed = self._failed_requests.copy()
            self._failed_requests.clear()
        return failed

    def _report_load_error(self, req_id: str, block_ids: list[int]) -> None:
        # A same-step load's request already runs: the scheduler recomputes it
        # from failed_recving (block-level errors only cover waiting requests).
        if self._is_hma_required or self._same_step:
            self.set_failed_request(req_id)
        else:
            self._add_load_error_block_ids(block_ids)

    def get_and_clear_block_ids_with_load_errors(self) -> set[int]:
        with self._invalid_block_ids_lock:
            invalid_block_ids = self._invalid_block_ids.copy()
            self._invalid_block_ids.clear()
        return invalid_block_ids

    def _handle_request(self, req_meta: ReqMeta):
        self._same_step = bool(req_meta.load_spec and req_meta.load_spec.same_step)
        # Every load must report back: a load that raises before reporting
        # would leave its request in WAITING_FOR_REMOTE_KVS forever.
        try:
            self._handle_load(req_meta)
        except Exception:
            logger.exception(
                "Mooncake load for request %s failed; recomputing", req_meta.req_id
            )
            self._report_load_error(
                req_meta.req_id, [b for group in req_meta.block_ids for b in group]
            )
            self._finish_load(req_meta.req_id, failed=True)
            self.request_queue.task_done()

    def _finish_load(self, req_id: str, failed: bool) -> None:
        """Report the end of a load as finished (a clean one also early); a
        same-step load also to the step waiting for it, and only in-band: its
        finished_recving lets that step's output carry a failure from every
        worker, and the scheduler skips it."""
        if self._same_step:
            assert self.report_same_step_done is not None
            self.set_finished_request(req_id)
            self.report_same_step_done(req_id, failed)
            return
        self.set_finished_request(req_id, clean=not failed)

    def _wait_load_ready(self, req_meta: ReqMeta) -> None:
        """Block until the GPU work queued before the load was issued is done.

        The store writes the blocks with RDMA, outside any CUDA stream; see
        MooncakeStoreWorker.start_load_kv for why this event is sufficient.
        A failure here raises into _handle_request, which reports the load
        as failed (load errors first, then finished).
        """
        ready_event = req_meta.load_ready_event
        if ready_event is None:
            return
        ready_event.synchronize()
        if req_meta.load_issue_time is not None:
            self._record_operation("load_wait_ready", req_meta.load_issue_time, 0)

    def _handle_load(self, req_meta: ReqMeta):
        self._wait_load_ready(req_meta)
        token_len = req_meta.load_spec.token_len  # type: ignore[union-attr]
        req_id = req_meta.req_id
        mask_num = (
            req_meta.load_spec.vllm_cached_tokens  # type: ignore[union-attr]
            // self.block_size
            * self.block_size
        )

        # Skip chunks the consumer's per-group spec wouldn't populate
        # locally (e.g. SWA pre-window) even if the producer stored them.
        load_mask_per_group = self.coord.load_mask(req_meta.block_hashes, token_len)
        tail_key_boundaries = {
            boundary.group_id: boundary.num_tokens
            for boundary in (
                req_meta.load_spec.tail_key_boundaries  # type: ignore[union-attr]
            )
        }

        addr_list: list[list[int]] = []
        size_list: list[list[int]] = []
        key_list: list[str] = []
        block_id_list: list[int] = []
        dsa_skipped = False
        for g_idx, db in enumerate(self.token_databases):
            if not self.group_participates[g_idx]:
                continue
            dsa_owner = self._dsa_dp_owner(g_idx, req_id, req_meta.block_ids[g_idx])
            if dsa_owner is not None and dsa_owner != self.tp_rank:
                # DSA-DP: the owner card alone reads this request's DSA KV.
                dsa_skipped = True
                continue
            mask = load_mask_per_group[g_idx]
            chunks: list[tuple[int, int]] = []
            store_shard_ids: list[StoreShardId] = []
            # store_tail_rows: (chunk index, rows) of the partial tail objects.
            tail_rows_on = getattr(db.store_layout, "tail_rows_on", False)
            tail_chunks: list[tuple[int, int]] = []
            for start, end, block_hash in db.process_tokens(
                token_len, req_meta.block_hashes, mask_num
            ):
                chunk_idx = start // db.block_size
                if chunk_idx >= len(mask) or not mask[chunk_idx]:
                    continue
                boundary_tokens = (
                    tail_key_boundaries.get(g_idx) if end == token_len else None
                )
                if boundary_tokens is not None:
                    block_hash = req_meta.block_hashes[
                        boundary_tokens // db.hash_block_size - 1
                    ]
                # The object's rows come from the boundary it was stored at
                # (at or past the hit, inside this chunk).
                key_rows = (
                    (boundary_tokens if boundary_tokens is not None else end) - start
                    if tail_rows_on
                    else 0
                )
                for store_shard_id in db.store_layout.local_shard_ids:
                    key_list.append(db.store_layout.key_for(store_shard_id, block_hash))
                    if 0 < key_rows < db.block_size:
                        assert end - start <= key_rows, (start, end, key_rows)
                        tail_chunks.append((len(chunks), key_rows))
                    chunks.append((start, end))
                    store_shard_ids.append(store_shard_id)
            g_addrs, g_sizes, g_block_ids = db.store_layout.prepare_values(
                chunks,
                self._dsa_dp_block_ids(g_idx, req_id, req_meta.block_ids[g_idx]),
                store_shard_ids,
            )
            for chunk_idx, rows in tail_chunks:
                g_addrs[chunk_idx], g_sizes[chunk_idx] = (
                    db.store_layout.prepare_value_for_block_rows(  # type: ignore[attr-defined]
                        g_block_ids[chunk_idx], rows
                    )
                )
                _log_tail_rows("load", g_idx, rows, g_sizes[chunk_idx], db.store_layout)
            # Errors report scheduler block ids.
            g_block_ids = self._dsa_dp_block_ids(
                g_idx, req_id, g_block_ids, to_global=True
            )
            addr_list.extend(g_addrs)
            size_list.extend(g_sizes)
            block_id_list.extend(g_block_ids)

        if not key_list and dsa_skipped:
            # DSA-DP: every hit chunk is another card's DSA KV.
            if self._same_step:
                self._finish_load(req_id, failed=False)
            return
        if not key_list:
            # The lookup reported a hit this rank has no keys for.
            raise RuntimeError(
                f"no store keys for {token_len - mask_num} hit tokens of {req_id}"
            )
        # Rotate aligned lists by tp_rank for load balancing.
        rotation = self.tp_rank % len(key_list)
        key_list_c = _rotate_list(key_list, rotation)
        addr_list_c = _rotate_list(addr_list, rotation)
        size_list_c = _rotate_list(size_list, rotation)
        block_id_list_c = _rotate_list(block_id_list, rotation)

        load_batches = [
            (
                key_list_c,
                addr_list_c,
                size_list_c,
                block_id_list_c,
            )
        ]
        if self.usable_disk_offload_buffer_budget_bytes is not None:
            total_staging_bytes = sum(
                _estimate_disk_offload_staging_bytes(size) for size in size_list_c
            )
            if total_staging_bytes > self.usable_disk_offload_buffer_budget_bytes:
                assert self.disk_offload_buffer_budget_bytes is not None
                split_batches, oversized_key = _split_disk_offload_load_batches(
                    key_list_c,
                    addr_list_c,
                    size_list_c,
                    self.usable_disk_offload_buffer_budget_bytes,
                    self.disk_offload_buffer_budget_bytes,
                )
                if oversized_key is not None:
                    oversized_key_index = key_list_c.index(oversized_key)
                    # Mark every block: we skip the whole request, and the
                    # tp_rank rotation means oversized_key isn't necessarily
                    # the first block in the request's original order.
                    self._report_load_error(req_id, block_id_list_c)
                    oversized_key_bytes = _estimate_disk_offload_staging_bytes(
                        size_list_c[oversized_key_index]
                    )
                    logger.warning(
                        "Skipping Mooncake load for request %s because key %s "
                        "requires %d staging bytes, exceeding budget %d",
                        req_id,
                        oversized_key,
                        oversized_key_bytes,
                        self.disk_offload_buffer_budget_bytes,
                    )
                    self._finish_load(req_id, failed=True)
                    self.request_queue.task_done()
                    return
                load_batches = []
                block_id_offset = 0
                for batch_keys, batch_addrs, batch_sizes in split_batches:
                    next_block_id_offset = block_id_offset + len(batch_keys)
                    batch_block_ids = block_id_list_c[
                        block_id_offset:next_block_id_offset
                    ]
                    load_batches.append(
                        (
                            batch_keys,
                            batch_addrs,
                            batch_sizes,
                            batch_block_ids,
                        )
                    )
                    block_id_offset = next_block_id_offset

        current_batch_keys: list[str] = key_list_c
        current_batch_block_ids: list[int] = block_id_list_c
        batch_bytes = 0
        load_failed = False
        inject_failure = (
            self._same_step and random.random() < self.debug_fail_same_step_loads
        )
        try:
            for (
                batch_keys,
                batch_addrs,
                batch_sizes,
                batch_block_ids,
            ) in load_batches:
                current_batch_keys = batch_keys
                current_batch_block_ids = batch_block_ids
                batch_bytes = _sum_batch_bytes(batch_sizes)
                tiers_by_key: dict[str, str] | None = None
                if envs.VLLM_MOONCAKE_STORE_TIER_LOG:
                    tiers_by_key = _get_replica_tiers_by_key(self.store, batch_keys)
                # Reset so the recorded RPC duration excludes tier lookup.
                load_get_start = time.perf_counter()
                if self.debug_fail_loads and random.random() < self.debug_fail_loads:
                    # Every get of the load fails, as when the store rejects
                    # the destination sizes at submit.
                    res = [DEBUG_FAILED_GET] * len(batch_keys)
                else:
                    res = self._store_call(
                        "load_get",
                        self.store.batch_get_into_multi_buffers,
                        batch_keys,
                        batch_addrs,
                        batch_sizes,
                        keys=batch_keys,
                    )
                if inject_failure:
                    inject_failure = False
                    logger.warning(
                        "Failing a key of the same-step load of request %s "
                        "(debug_fail_same_step_loads)",
                        req_id,
                    )
                    res = [*res[:-1], MOONCAKE_OBJECT_NOT_FOUND]
                if tiers_by_key is not None:
                    _log_mooncake_load_tier_summary(
                        req_id, batch_keys, res, tiers_by_key
                    )
                failed = [
                    (key, value, block_id)
                    for key, value, block_id in zip(
                        batch_keys, res, batch_block_ids, strict=True
                    )
                    if value < 0
                ]
                self._record_operation(
                    "load_get",
                    load_get_start,
                    len(batch_keys),
                    num_bytes=batch_bytes,
                    status="partial_failure" if failed else "ok",
                    num_failed_keys=len(failed),
                )
                if failed:
                    load_failed = True
                    self._report_load_error(
                        req_id, [block_id for _, _, block_id in failed]
                    )
                    logger.warning(
                        "Failed to get %d Mooncake keys from sub-batch "
                        "(batch_keys=%d, first_failures=%s)",
                        len(failed),
                        len(batch_keys),
                        [(key, value) for key, value, _ in failed[:3]],
                    )
                    break
        except Exception as e:
            load_failed = True
            self._report_load_error(req_id, current_batch_block_ids)
            self._record_operation(
                "load_get",
                load_get_start,
                len(current_batch_keys),
                num_bytes=batch_bytes,
                status="error",
                num_failed_keys=len(current_batch_keys),
            )
            logger.warning(
                "Failed to get Mooncake sub-batch %s, error: %s",
                current_batch_keys[:3],
                e,
            )

        # Load errors are recorded above, before the request is reported.
        self._finish_load(req_id, load_failed)
        self.request_queue.task_done()


# ============================================================
# Store Worker
# ============================================================


class MooncakeStoreWorker:
    """Worker-side component for MooncakeStoreConnector."""

    # Test only (fault injection, kv_connector_extra_config
    # "debug_fail_same_step_loads"): the fraction of same-step loads whose last
    # fetched key reads as missing, as when a pruned state goes between the
    # lookup and the load.
    _debug_fail_same_step_loads: float = 0.0
    # Test only (fault injection, "debug_fail_loads"): the fraction of loads
    # whose every get fails.
    _debug_fail_loads: float = 0.0

    @staticmethod
    def _create_mem_pool(
        extra_config: dict[str, Any], model_config: ModelConfig
    ) -> torch.cuda.MemPool | None:
        pool_type = str(extra_config.get("custom_mem_pool") or "").upper()
        if not pool_type:
            return None
        if pool_type not in ("NVLINK", "BAREX"):
            raise ValueError(
                f"Unsupported custom_mem_pool={pool_type!r}, "
                "expected 'NVLINK' or 'BAREX'"
            )
        if model_config.enable_sleep_mode or model_config.enable_cumem_allocator:
            raise ValueError(
                "custom_mem_pool is incompatible with enable_sleep_mode "
                "or enable_cumem_allocator; CuMemAllocator cannot manage "
                "allocations from the custom pool."
            )
        try:
            if pool_type == "NVLINK":
                from mooncake.allocator import NVLinkAllocator as allocator_cls
            else:  # pool_type == "BAREX"
                from mooncake.allocator import BarexAllocator as allocator_cls
        except ImportError as e:
            raise ImportError(
                f"custom_mem_pool={pool_type!r} requires "
                "mooncake-transfer-engine>=0.3.8. Please upgrade Mooncake."
            ) from e

        device = torch.device("cuda", torch.accelerator.current_device_index())
        allocator = allocator_cls.get_allocator(device)
        mem_pool = torch.cuda.MemPool(allocator.allocator())
        logger.info("Using Mooncake custom memory pool: %s", pool_type)
        return mem_pool

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        try:
            from mooncake.store import (  # type: ignore
                MooncakeDistributedStore,
                ReplicateConfig,
            )
        except ImportError as e:
            raise ImportError(
                "Please install mooncake by following the instructions at "
                "https://github.com/kvcache-ai/Mooncake/blob/main/doc/"
                "en/build.md to run vLLM with MooncakeStoreConnector."
            ) from e

        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config

        self.dp_rank = parallel_config.data_parallel_index
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        # DSA-DP per-card DSA KV: the DSA groups' block ids are owner-region
        # ids, mapped to this card's pages (``_dsa_dp_block_ids``).
        self._dsa_kv_cfg = (
            kv_cache_config if kv_cache_config.dsa_dp_region_blocks > 0 else None
        )
        self.pp_size = parallel_config.pipeline_parallel_size
        self.pp_rank = (parallel_config.rank // self.tp_size) % self.pp_size

        self.pcp_size = get_pcp_group().world_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        self.dcp_size = get_dcp_group().world_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_size > 1 else 0

        assert vllm_config.kv_transfer_config is not None
        kv_role = vllm_config.kv_transfer_config.kv_role
        assert kv_role is not None
        self.kv_role = kv_role
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.can_put = self.kv_role in ("kv_producer", "kv_both") or (
            extra_config.get("save_decode_cache", False)
        )
        self.load_async = extra_config.get("load_async", True)
        self._report_attn_hit = int(extra_config.get("store_junction_min_gap", 0)) > 0
        # Representative-key lookups: probe one key per (hash unit, group class)
        # instead of every group x rank-namespace key (see _rep_lookup_plan).
        self._lookup_rep = str(
            os.environ.get(
                "VLLM_MC_LOOKUP_REP", extra_config.get("lookup_rep_keys", "False")
            )
        ).strip().lower() in ("1", "true", "yes", "on")
        # Every Nth representative lookup also runs the full probe and compares
        # the two hits (counters only; 0 = off).
        self._lookup_rep_shadow = int(
            os.environ.get(
                "VLLM_MC_LOOKUP_REP_SHADOW",
                extra_config.get("lookup_rep_shadow_every", 0),
            )
        )
        # lookups, keys probed, full-probe keys, fallbacks, shadow runs,
        # shadow hit > full (caught by the verify), shadow mismatches after verify
        self._rep_stats = [0, 0, 0, 0, 0, 0, 0]
        self._rep_members: dict[int, tuple[int, ...]] | None = None
        # Store failover: bound every RDMA get / put; a failed or timed-out get
        # is a cache miss (recompute), a failed or timed-out put is dropped.
        self._store_op_failover = str(
            extra_config.get("store_op_failover", "False")
        ).strip().lower() in ("1", "true", "yes", "on")
        self._store_op_timeout_s = float(
            extra_config.get("store_op_timeout_s", DEFAULT_STORE_OP_TIMEOUT_S)
        )
        self._debug_fail_same_step_loads = float(
            extra_config.get("debug_fail_same_step_loads", 0.0)
        )
        self._debug_fail_loads = float(extra_config.get("debug_fail_loads", 0.0))
        if self._debug_fail_loads > 0:
            logger.warning(
                "Mooncake test fault injection on: failing every get of %.3f "
                "of loads (debug_fail_loads)",
                self._debug_fail_loads,
            )
        if self._debug_fail_same_step_loads > 0:
            logger.warning(
                "Mooncake test fault injection on: failing %.3f of same-step "
                "loads (debug_fail_same_step_loads)",
                self._debug_fail_same_step_loads,
            )
        if self._store_op_failover:
            logger.info(
                "Mooncake store failover on: store get / put bounded at %.1f s "
                "(timeout = cache miss / dropped put)",
                self._store_op_timeout_s,
            )
        self._prune_delay_s = float(
            extra_config.get("prune_delay_s", DEFAULT_PRUNE_DELAY_S)
        )
        self._prune_max_attempts = int(
            extra_config.get("prune_max_attempts", DEFAULT_PRUNE_MAX_ATTEMPTS)
        )
        self._prune_idle_tail_ttl_s = float(
            extra_config.get("prune_idle_tail_ttl_s", 0.0)
        )
        if self._prune_idle_tail_ttl_s > 0:
            logger.info(
                "Mooncake boundary states expire %.0f s after they are stored",
                self._prune_idle_tail_ttl_s,
            )
        # Partial tail blocks of attention groups are stored as their first
        # rows only (rounded up to whole kernel pages) instead of whole blocks.
        # The object size changes, so the keys move to their own namespace.
        self._store_tail_rows = (
            str(extra_config.get("store_tail_rows", False)).lower() == "true"
        )
        # Set once poll_finished_recving() runs, i.e. once clean loads are
        # reported right before each step output is sent; get_finished() then
        # leaves them to it.
        self._recv_poller_active = False
        # Mirrors MooncakeStoreConnector._capacity_only.
        self._capacity_only = (
            self.kv_role == "kv_consumer"
            and not extra_config.get("enable_lookup", True)
            and not self.can_put
        )
        self.cache_config = vllm_config.cache_config
        self._is_hma_required = len(kv_cache_config.kv_cache_groups) > 1
        self.block_size, self.hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        # Request.block_hashes use the engine core's hash unit, which it
        # resolved from its own config and passes down here. Re-resolving from
        # the worker's config can disagree: platform hooks that run only in
        # worker processes may set prefix_match_unit (Kimi K3.1 sets 64 while
        # the core hashes per 1088-token block), and every key and chunk
        # boundary would then index the wrong hash.
        if kv_cache_config.hash_block_size is not None:
            self.hash_block_size = kv_cache_config.hash_block_size
        self.num_layers = model_config.get_num_layers(parallel_config)

        self.num_kv_head = model_config.get_total_num_kv_heads()

        # Initialize MooncakeDistributedStore with its own TransferEngine
        store_config = MooncakeStoreConfig.load_from_config()
        # Validate and create the custom memory pool before initializing the
        # store so failures cannot leak a partially initialized store handle.
        self._mem_pool = self._create_mem_pool(extra_config, model_config)

        self.store = MooncakeDistributedStore()
        local_ip = get_ip()
        local_hostname = rdma_utils.get_requester_local_hostname(local_ip)
        setup_mooncake_store(self.store, store_config, local_hostname)

        preferred_segment = rdma_utils.get_configured_preferred_segment(extra_config)
        self.preferred_segment = preferred_segment
        self.store_replicate_config = ReplicateConfig()
        self.enable_group_semantics = (
            str(extra_config.get("enable_group_semantics", "False")).strip().lower()
            == "true"
        )
        self._supports_group_ids = _replicate_config_supports_group_ids(
            ReplicateConfig, self.store_replicate_config
        )
        if self.enable_group_semantics and not self._supports_group_ids:
            logger.warning(
                "Mooncake group semantics is enabled, but the installed "
                "Mooncake package does not support ReplicateConfig.group_ids. "
                "Falling back to the existing batch_put_from_multi_buffers path."
            )
        if preferred_segment == "self":
            preferred_segment = self.store.get_hostname()
            self.preferred_segment = preferred_segment
        if preferred_segment is not None:
            self.store_replicate_config.preferred_segment = preferred_segment
        if os.getenv("MOONCAKE_PREFER_SAME_NODE", "0") == "1":
            self.store_replicate_config.prefer_alloc_in_same_node = True
            logger.info("Mooncake prefer_alloc_in_same_node=True")

        logger.info(
            "Mooncake mode=%s (global_segment_size=%d, local_buffer_size=%d, "
            "preferred_segment=%s, enable_offload=%s, tenant_id=%s)",
            store_config.mode,
            store_config.global_segment_size,
            store_config.local_buffer_size,
            preferred_segment or "<none>",
            store_config.enable_offload,
            store_config.tenant_id,
        )
        if store_config.mode == "embedded":
            if store_config.enable_offload and preferred_segment is None:
                logger.warning(
                    "enable_offload is set in embedded mode without "
                    "preferred_segment; SSD tier will only see puts that "
                    "happen to land on the owner segment."
                )
            if preferred_segment is not None:
                logger.warning(
                    "preferred_segment=%s with mode=embedded: rank-"
                    "contributed segments will be idle.",
                    preferred_segment,
                )
        elif (
            store_config.mode == "standalone-store" and not store_config.enable_offload
        ):
            logger.warning(
                "standalone-store mode without enable_offload: large prefills "
                "may exceed the owner DirectIO budget."
            )

        self.disk_offload_buffer_budget_bytes = (
            DEFAULT_MOONCAKE_DISK_STAGING_BUFFER_BYTES
            if store_config.enable_offload
            else None
        )

        self._vllm_config = vllm_config
        # Started with the receive threads (early_load_supported).
        self._early_loads_on = early_load_supported(vllm_config)
        self.early_load_server: EarlyLoadServer | None = None
        # Start lookup server on rank 0 for scheduler-side prefix queries
        self.lookup_server: LookupKeyServer | None = None
        if vllm_config.parallel_config.rank == 0:
            self.lookup_server = LookupKeyServer(self, vllm_config)

        kv_event_config = vllm_config.kv_events_config
        self.enable_kv_events = False
        if kv_event_config and kv_event_config.enable_kv_cache_events:
            self.enable_kv_events = True

        self.kv_send_thread: KVCacheStoreSendingThread | None = None
        # Pool of load-receive threads
        self.kv_recv_threads: list[KVCacheStoreRecvingThread] = []
        self.num_recv_threads = max(1, envs.VLLM_MOONCAKE_LOAD_RECV_THREADS)
        self.recv_request_queue: queue.Queue[ReqMeta] = queue.Queue()
        # Device KV regions (addr -> len) registered with the store.
        self._device_regions: dict[int, int] = {}
        # Device regions unregistered for sleep and not yet registered again.
        self._released_regions: set[int] = set()
        # Same-step loads (LoadSpec.same_step): req id -> whether the load
        # failed, set by the recv threads, taken by wait_same_step_loads().
        self._same_step_cond = threading.Condition()
        self._same_step_landed: dict[str, bool] = {}
        # This step's failed same-step loads: their requests recompute, so the
        # KV this step computes for them is not stored.
        self._same_step_failed: set[str] = set()
        # Same-step loads received but not yet waited for by the step that
        # computes them. An early load can land while the previous step still
        # runs (batch queue); its in-band report is held until its own step's
        # output, which the scheduler expects to carry it.
        self._same_step_unwaited: set[str] = set()
        self._held_finished_recving: set[str] = set()
        self._held_failed_recving: set[str] = set()
        self.finished_store_req: set[str] = set()
        self._kv_connector_stats_lock = threading.Lock()
        self.kv_connector_stats = MooncakeStoreConnectorStats()

        self._kv_cache_config = kv_cache_config
        self.token_dbs: list[ChunkedTokenDatabase] = []
        self._selective_lease: SelectiveLookupLease | None = None

        # a capacity-only instance does not need below utils
        if self._capacity_only:
            logger.info(
                "Mooncake store in capacity-only mode: segment mounted "
                "(global_segment_size=%d), KV transfer disabled.",
                store_config.global_segment_size,
            )
            return

        self.coord = MooncakeStoreCoordinator.from_kv_cache_config(
            kv_cache_config, vllm_config, self.block_size, self.hash_block_size
        )
        self._kv_cache_groups = self.coord.kv_cache_groups
        self.store_tp_size, store_namespace, store_layout_cls = (
            self._select_store_layout(extra_config)
        )
        metadata = KeyMetadata(
            model_name=model_config.model.rstrip("/").split("/")[-1],
            tp_rank=self.tp_rank,
            pcp_rank=self.pcp_rank,
            dcp_rank=self.dcp_rank,
            pp_rank=self.pp_rank,
            cache_prefix=str(
                vllm_config.kv_transfer_config.kv_connector_extra_config.get(
                    "cache_prefix", ""
                )
            ),
            store_namespace=store_namespace
            + (TAIL_ROWS_NAMESPACE if self._store_tail_rows else ""),
        )
        self._group_tp_replication_factors: tuple[int, ...] = (
            self._compute_group_tp_replication_factors()
        )
        self.token_dbs = self._build_token_databases(metadata, store_layout_cls)
        self._init_lookup_key_prefixes()
        if self._lookup_rep:
            self._rep_members = self._rep_lookup_plan()
        if envs.VLLM_MOONCAKE_STORE_SELECTIVE_LEASE:
            lookup_store_timeout_s = lookup_store_timeout(extra_config)
            self._selective_lease = SelectiveLookupLease(
                self.store,
                self.coord,
                self.token_dbs,
                self._kv_cache_groups,
                self._lookup_key_prefixes,
                self._record_kv_connector_operation,
                timeout_s=lookup_store_timeout_s,
            )
            if self.lookup_server is not None:
                self._selective_lease.check_master()
                if _K31_LOOKUP_PROBE_ONE_NS:
                    logger.info(
                        "Mooncake lookup probes one rank namespace per group "
                        "(K31_LOOKUP_PROBE_ONE_NS=1); the lease checks all of them"
                    )
                logger.info(
                    "Mooncake selective lease on: the master serves "
                    "batch_probe_key; a lookup's probe and leases bounded at "
                    "%.1f s in total",
                    lookup_store_timeout_s,
                )

    def _supports_tp_sharded_store_layout(
        self,
        layout_cls: type[TPShardedStoreLayout] | None,
        extra_config: dict[str, Any],
    ) -> bool:
        if (
            layout_cls is None
            or self.pcp_size != 1
            or self.dcp_size != 1
            or len(self._kv_cache_groups) != 1
        ):
            return False

        # Subclasses may use different sharding or cache-lifetime semantics.
        return (
            type(self._kv_cache_groups[0].kv_cache_spec) is FullAttentionSpec
            and str(extra_config.get("enable_cross_layers_blocks", "False")).lower()
            != "true"
        )

    def _select_store_layout(
        self, extra_config: dict[str, Any]
    ) -> tuple[int | None, str, type[TPShardedStoreLayout] | None]:
        """Select the opt-in TP layout and its Store namespace."""
        lcm_store_tp_enabled = extra_config.get("enable_store_tp_lcm") is True
        store_tp_requested = (
            lcm_store_tp_enabled or extra_config.get("store_tp_size") is not None
        )
        if not store_tp_requested:
            return None, "", None

        requested_store_tp_size = resolve_store_tp_size(extra_config)
        cache_layout = self.cache_config.get_resolved_kv_cache_layout()
        layout_cls: type[TPShardedStoreLayout] | None = {
            KVCacheLayout.LBHNC: LBHNCStoreLayout,
            KVCacheLayout.LBNHC: LBNHCStoreLayout,
        }.get(cache_layout)

        if (
            requested_store_tp_size is not None
            and requested_store_tp_size >= self.tp_size
            and requested_store_tp_size % self.tp_size == 0
            and self._supports_tp_sharded_store_layout(layout_cls, extra_config)
        ):
            assert layout_cls is not None
            if self.num_kv_head % requested_store_tp_size == 0:
                if layout_cls is LBNHCStoreLayout:
                    logger.warning_once(
                        "Mooncake Store TP sharding is using the LBNHC (NHC) "
                        "KV cache layout, which creates many transfer segments "
                        "and may significantly reduce PUT/GET performance. Use "
                        "LBHNC (HNC) when supported by the attention backend."
                    )
                return (
                    requested_store_tp_size,
                    layout_cls.shared_namespace(requested_store_tp_size, self.pp_size),
                    layout_cls,
                )
            if self.num_kv_head == 1:
                logger.info(
                    "Mooncake heterogeneous-TP store sharing uses the replicated "
                    "MQA layout for store_tp_size=%d",
                    requested_store_tp_size,
                )
                return (
                    None,
                    f"@store_pp:{self.pp_size}@store_format:tp_shared_mqa",
                    None,
                )

        store_namespace = (
            f"@store_pp:{self.pp_size}@store_format:"
            f"rank_local_tp{self.tp_size}_layout_{cache_layout.name}"
        )
        requested_topology = (
            extra_config.get("prefill_tp_sizes")
            if lcm_store_tp_enabled
            else extra_config.get("store_tp_size")
        )
        logger.warning(
            "Mooncake heterogeneous-TP store sharing is disabled for "
            "Store TP configuration %r with KV layout %s; using a "
            "compatibility-namespaced rank-local store layout",
            requested_topology,
            cache_layout,
        )
        return None, store_namespace, None

    def _build_token_databases(
        self,
        metadata: KeyMetadata,
        layout_cls: type[TPShardedStoreLayout] | None,
    ) -> list[ChunkedTokenDatabase]:
        """Construct token databases and their Store layouts."""
        token_dbs: list[ChunkedTokenDatabase] = []
        for group_idx, group in enumerate(self._kv_cache_groups):
            hash_block_size = (
                self.hash_block_size
                if group.kv_cache_spec.prefix_cacheable
                else group.kv_cache_spec.block_size
            )
            group_tp_rank = self.tp_rank
            if layout_cls is None:
                group_tp_rank //= self._group_tp_replication_factors[group_idx]
            group_metadata = dataclasses.replace(
                metadata,
                group_id=group_idx,
                tp_rank=group_tp_rank,
            )
            store_layout: TPShardedStoreLayout | None = None
            if layout_cls is not None:
                assert self.store_tp_size is not None
                store_layout = layout_cls(
                    group_metadata,
                    group.kv_cache_spec.block_size,
                    hash_block_size,
                    local_tp_size=self.tp_size,
                    store_tp_size=self.store_tp_size,
                    tp_rank=self.tp_rank,
                    num_kv_heads=self.num_kv_head,
                )
            token_dbs.append(
                ChunkedTokenDatabase(
                    group_metadata,
                    group.kv_cache_spec.block_size,
                    hash_block_size=hash_block_size,
                    store_layout=store_layout,
                )
            )
        return token_dbs

    def _enable_tail_rows(self, group: Any, db: ChunkedTokenDatabase) -> None:
        """``store_tail_rows``: size this group's partial tail objects to their
        rows, for full-attention groups whose views are addressable by token
        units (states and windowed groups keep whole blocks)."""
        layout = db.store_layout
        spec = group.kv_cache_spec
        inner = (
            tuple(spec.kv_cache_specs.values())
            if isinstance(spec, UniformTypeKVCacheSpecs)
            else (spec,)
        )
        eligible = (
            isinstance(layout, RankLocalStoreLayout)
            and spec.prefix_cacheable
            and db.block_size > db.hash_block_size
            and all(
                isinstance(s, FullAttentionSpec)
                and not isinstance(
                    s, (RSWASpec, SinkFullAttentionSpec, HiddenStateCacheSpec)
                )
                for s in inner
            )
        )
        on = eligible and layout.enable_tail_rows()
        if not on:
            logger.info(
                "Mooncake store tail rows off for group %d (%s %s, eligible=%s): "
                "partial tails stay whole blocks",
                db.metadata.group_id,
                type(spec).__name__,
                sorted({type(s).__name__ for s in inner}),
                eligible,
            )
            return
        assert isinstance(layout, RankLocalStoreLayout)
        unit = layout.tail_unit_tokens()
        full = sum(layout.block_len)
        rows = [unit, db.block_size // 2, db.block_size - unit]
        logger.info(
            "Mooncake store tail rows on for group %d (%s %s, %d views, block %d "
            "tokens, unit %d tokens): object bytes at rows %s = %s of %d "
            "(slices %s)",
            db.metadata.group_id,
            type(spec).__name__,
            sorted({type(s).__name__ for s in inner}),
            sum(len(v) for v in layout._tail_geom or ()),
            db.block_size,
            unit,
            rows,
            [sum(n for r in layout.tail_slices(x) for _, n in r) for x in rows],
            full,
            [sum(len(r) for r in layout.tail_slices(x)) for x in rows],
        )

    def get_mem_pool_context(self) -> AbstractContextManager | None:
        """Return a context manager for the custom MemPool, or None if
        no custom pool is configured."""
        if self._mem_pool is None:
            return None
        return torch.cuda.use_mem_pool(self._mem_pool)

    def _spec_tp_replication_factor(self, spec: KVCacheSpec) -> int:
        if self.dcp_size > 1:
            return 1
        inner_specs = (
            tuple(spec.kv_cache_specs.values())
            if isinstance(spec, UniformTypeKVCacheSpecs)
            else (spec,)
        )
        # Any rank-specific state makes the whole packed value rank-specific.
        if any(isinstance(inner, MambaSpec) for inner in inner_specs):
            return 1
        # A pure MLA packed value is replicated on every TP rank.
        if all(
            isinstance(inner, (MLAAttentionSpec, SlidingWindowMLASpec))
            for inner in inner_specs
        ):
            return self.tp_size
        return max(1, self.tp_size // self.num_kv_head)

    def _dsa_dp_owner(
        self, g_idx: int, req_id: str, block_ids: Sequence[int] = ()
    ) -> int | None:
        """DSA-DP (models/kimi_k3/nvidia/ops/dsa_dp.py): the request's owner card
        for a DSA cache group, or None (not a DSA-DP group). With per-card DSA
        regions the owner is the region of the request's blocks: a load can run
        before this worker has seen the request (async load)."""
        from vllm.models.kimi_k3.nvidia.ops import dsa_dp

        if not dsa_dp.ENABLED or self.dcp_size > 1 or self.tp_size == 1:
            return None
        names = self._kv_cache_groups[g_idx].layer_names
        if not any(name in dsa_dp.DSA_LAYER_NAMES for name in names):
            return None
        cfg = self._dsa_kv_cfg
        if cfg is not None:
            s = cfg.dsa_dp_shared_blocks
            first = next((b for b in block_ids if b >= s), None)
            if first is not None:
                return (first - s) // cfg.dsa_dp_region_blocks
        return dsa_dp.REQ_OWNER.get(req_id, 0)

    def _dsa_dp_block_ids(
        self, g_idx: int, req_id: str, block_ids: list[int], to_global: bool = False
    ) -> list[int]:
        """DSA-DP per-card DSA KV: a DSA group's scheduler block ids as this
        (owner) card's pages, or back (``to_global``); other groups unchanged."""
        from vllm.models.kimi_k3.nvidia.ops import dsa_dp

        cfg = self._dsa_kv_cfg
        if cfg is None or self._dsa_dp_owner(g_idx, req_id, block_ids) is None:
            return block_ids
        return dsa_dp.region_block_ids(block_ids, cfg, self.tp_rank, to_global)

    def _compute_group_tp_replication_factors(self) -> tuple[int, ...]:
        """Return the number of byte-identical TP replicas per cache group.

        DCP and Mamba use 1; MLA uses ``tp_size``; GQA uses
        ``tp_size // num_kv_head``.
        """
        return tuple(
            self._spec_tp_replication_factor(group.kv_cache_spec)
            for group in self._kv_cache_groups
        )

    def _init_lookup_key_prefixes(self) -> None:
        def rank_namespaces(factor: int) -> tuple[tuple[int, int, int, int], ...]:
            if self.dcp_size > 1:
                # DCP is a TP subdivision: dcp_rank == tp_rank % dcp_size.
                return tuple(
                    (tp_rank, pcp_rank, tp_rank % self.dcp_size, pp_rank)
                    for pcp_rank in range(self.pcp_size)
                    for tp_rank in range(self.tp_size)
                    for pp_rank in range(self.pp_size)
                )
            return tuple(
                (shard_rank, pcp_rank, 0, pp_rank)
                for pcp_rank in range(self.pcp_size)
                for shard_rank in range(self.tp_size // factor)
                for pp_rank in range(self.pp_size)
            )

        self._lookup_key_prefixes = tuple(
            db.store_layout.lookup_key_prefixes(
                rank_namespaces(self._group_tp_replication_factors[g_idx])
            )
            for g_idx, db in enumerate(self.token_dbs)
        )

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
    ) -> None:
        """Register KV cache tensors and start transfer threads."""
        if self._capacity_only:
            return
        if not kv_caches:
            logger.warning("No KV caches to offload.")
            return

        # A layer's cache is one tensor, or a list of state tensors that share
        # one raw storage (Mamba).
        def _layer_views(v: torch.Tensor | list[torch.Tensor]) -> list[torch.Tensor]:
            assert isinstance(v, torch.Tensor | list)
            return [v] if isinstance(v, torch.Tensor) else v

        self.num_blocks = self._kv_cache_config.num_blocks
        use_group_regions = self._kv_cache_config.hisparse_host_num_blocks is not None

        if not use_group_regions:
            store_layer_names = {
                layer_name
                for group in self._kv_cache_groups
                for layer_name in group.layer_names
            }
            seen_storage_ptrs: set[int] = set()
            cache_tensors = [
                _layer_views(cache)[0]
                for layer_name, cache in kv_caches.items()
                if layer_name in store_layer_names
            ]
            for cache in cache_tensors:
                cache_storage = cache.untyped_storage()
                base_addr = cache_storage.data_ptr()
                if base_addr in seen_storage_ptrs:
                    continue
                seen_storage_ptrs.add(base_addr)
                region_len = cache_storage.nbytes()
                ret = self.store.register_buffer(base_addr, region_len)
                if ret != 0:
                    logger.error(
                        "register_buffer failed for addr %#x len %d: %d",
                        base_addr,
                        region_len,
                        ret,
                    )
                else:
                    self._device_regions[base_addr] = region_len
            for group, db in zip(self._kv_cache_groups, self.token_dbs, strict=True):
                # In a hybrid model each KV cache group registers only its own
                # layers. A group with no layers on this PP rank registers all.
                # Kernel-block views: the layout groups them itself, after
                # checking that each manager block is one gapless byte run.
                # A group packed as slots of the pool's blocks has a block per
                # slot (its block IDs are slot IDs).
                group_caches = [
                    view
                    for layer_name in group.layer_names
                    if layer_name in kv_caches
                    for view in _layer_views(kv_caches[layer_name])
                ]
                db.store_layout.register_kv_caches(
                    group_caches or cache_tensors,
                    self.num_blocks * group.blocks_per_pool_block,
                )
                if self._store_tail_rows:
                    self._enable_tail_rows(group, db)

        registered_buffers: dict[int, int] = {}
        num_host_segments = 0
        num_device_segments = 0

        for group, db in zip(self._kv_cache_groups, self.token_dbs, strict=True):
            if not use_group_regions:
                continue
            missing_layers = [
                layer_name
                for layer_name in group.layer_names
                if layer_name not in kv_caches
            ]
            if missing_layers:
                raise ValueError(
                    f"Missing transferable KV caches for layers: {missing_layers}"
                )
            group_caches = [
                (layer_name, kv_caches[layer_name]) for layer_name in group.layer_names
            ]

            seen_group_ptrs: set[int] = set()
            addrs: list[int] = []
            block_lens: list[int] = []
            for layer_name, value in group_caches:
                cache = _layer_views(value)[0]
                is_host_resident = group.host_resident
                if is_host_resident:
                    num_blocks = self._kv_cache_config.hisparse_host_num_blocks
                    assert num_blocks is not None
                else:
                    num_blocks = (
                        self._kv_cache_config.num_blocks * group.blocks_per_pool_block
                    )
                cache, block_compact = group_compact_kernel_blocks(cache, num_blocks)
                cache_storage = cache.untyped_storage()
                if is_host_resident:
                    base_addr = cache.data_ptr()
                    region_len = cache.nbytes
                else:
                    base_addr = cache_storage.data_ptr()
                    region_len = cache_storage.nbytes()
                if region_len % num_blocks != 0:
                    raise ValueError(
                        f"KV cache region for {layer_name} has size {region_len}, "
                        f"which is not divisible by its {num_blocks} blocks."
                    )

                registered_len = registered_buffers.get(base_addr)
                if registered_len is None:
                    ret = self.store.register_buffer(base_addr, region_len)
                    if ret != 0:
                        mem_kind = "host" if is_host_resident else "device"
                        raise RuntimeError(
                            "Mooncake register_buffer failed for addr "
                            f"{base_addr:#x} len {region_len} ({mem_kind}): {ret}"
                        )
                    registered_buffers[base_addr] = region_len
                    if not is_host_resident:
                        self._device_regions[base_addr] = region_len
                elif registered_len != region_len:
                    raise ValueError(
                        f"KV cache views at {base_addr:#x} expose inconsistent "
                        f"region sizes: {registered_len} and {region_len}."
                    )

                regions: list[tuple[int, int]] = []
                if not block_compact:
                    for head_idx in range(cache.shape[1]):
                        head_cache = cache[:, head_idx]
                        assert is_non_overlapping_and_dense(head_cache[0])
                        regions.append(
                            (
                                head_cache.data_ptr(),
                                head_cache.stride(0) * head_cache.element_size(),
                            )
                        )
                elif cache.stride(0) * cache.element_size() * num_blocks == region_len:
                    regions.append((base_addr, region_len // num_blocks))
                else:
                    regions.append(
                        (cache.data_ptr(), cache.stride(0) * cache.element_size())
                    )

                for region_addr, block_len in regions:
                    if region_addr in seen_group_ptrs:
                        continue
                    seen_group_ptrs.add(region_addr)
                    addrs.append(region_addr)
                    block_lens.append(block_len)
                    if is_host_resident:
                        num_host_segments += 1
                    else:
                        num_device_segments += 1

            db.set_kv_caches_base_addr(addrs)
            db.set_block_len(block_lens)

        logger.info(
            "Registered KV caches: num_groups=%d, num_segments=%d (host=%d, device=%d)",
            len(self.token_dbs),
            num_host_segments + num_device_segments,
            num_host_segments,
            num_device_segments,
        )

        # Start transfer threads
        if self.can_put:
            ready_event_sending = threading.Event()
            self.kv_send_thread = KVCacheStoreSendingThread(
                self.store,
                self.coord,
                self.token_dbs,
                self.block_size,
                self.tp_rank,
                self._group_tp_replication_factors,
                self.kv_role,
                ready_event_sending,
                self.enable_kv_events,
                self.store_replicate_config,
                enable_group_semantics=self.enable_group_semantics,
                supports_group_ids=self._supports_group_ids,
                record_operation=self._record_kv_connector_operation,
                group_participates=[
                    group.kv_cache_spec.prefix_cacheable
                    for group in self._kv_cache_groups
                ],
            )
            self.kv_send_thread.prune_delay_s = getattr(
                self, "_prune_delay_s", DEFAULT_PRUNE_DELAY_S
            )
            self.kv_send_thread.prune_max_attempts = getattr(
                self, "_prune_max_attempts", DEFAULT_PRUNE_MAX_ATTEMPTS
            )
            self.kv_send_thread.prune_idle_tail_ttl_s = getattr(
                self, "_prune_idle_tail_ttl_s", 0.0
            )
            self.kv_send_thread.store_guard = self._make_store_guard(
                "KVCacheStoreSendingThread", self.kv_send_thread
            )
            self.kv_send_thread._dsa_dp_owner = self._dsa_dp_owner
            self.kv_send_thread._dsa_dp_block_ids = self._dsa_dp_block_ids
            self.kv_send_thread.start()

        self.kv_recv_threads = []
        ready_events_recving = []
        for i in range(self.num_recv_threads):
            ready_event_recving = threading.Event()
            recv_thread = KVCacheStoreRecvingThread(
                self.store,
                self.coord,
                self.token_dbs,
                self.block_size,
                self.tp_rank,
                ready_event_recving,
                disk_offload_buffer_budget_bytes=self.disk_offload_buffer_budget_bytes,
                record_operation=self._record_kv_connector_operation,
                request_queue=self.recv_request_queue,
                group_participates=[
                    group.kv_cache_spec.prefix_cacheable
                    for group in self._kv_cache_groups
                ],
                is_hma_required=self._is_hma_required,
            )
            recv_thread.name = f"KVCacheStoreRecvingThread-{i}"
            recv_thread.store_guard = self._make_store_guard(
                recv_thread.name, recv_thread
            )
            recv_thread._dsa_dp_owner = self._dsa_dp_owner
            recv_thread._dsa_dp_block_ids = self._dsa_dp_block_ids
            recv_thread.report_same_step_done = self._report_same_step_done
            recv_thread.debug_fail_same_step_loads = self._debug_fail_same_step_loads
            recv_thread.debug_fail_loads = self._debug_fail_loads
            recv_thread.start()
            self.kv_recv_threads.append(recv_thread)
            ready_events_recving.append(ready_event_recving)
        for ready_event_recving in ready_events_recving:
            ready_event_recving.wait()
        logger.info(
            "Started %d Mooncake KV-load receive thread(s)", self.num_recv_threads
        )
        if (
            getattr(self, "_early_loads_on", False)
            and getattr(self, "early_load_server", None) is None
        ):
            if self._vllm_config.parallel_config.world_size > 1:
                self._start_early_load_fanout()
            else:
                self.early_load_server = EarlyLoadServer(
                    self._vllm_config, self._issue_early_load
                )
            logger.info("Mooncake early loads on (issued at schedule time)")

    def _start_early_load_fanout(self) -> None:
        """K31_EARLY_LOAD_TP, world_size > 1: global rank 0 serves the scheduler's
        same-host early-load channel and forwards every load to the other ranks
        (TCP PUSH -> PULL); every rank queues it for its own receive threads.
        Called from register_kv_caches on every rank (world CPU group)."""
        import torch.distributed as dist

        from vllm.distributed.parallel_state import get_world_group

        group = get_world_group()
        rank, world = group.rank_in_group, group.world_size
        ctx = zmq.Context.instance()  # type: ignore[attr-defined]
        pull = None
        addr = None
        if rank != 0:
            pull = ctx.socket(zmq.PULL)  # type: ignore[attr-defined]
            pull.setsockopt(zmq.RCVHWM, 0)  # type: ignore[attr-defined]
            ip = get_ip()
            host = f"[{ip}]" if ":" in ip else ip
            if ":" in ip:
                pull.setsockopt(zmq.IPV6, 1)  # type: ignore[attr-defined]
            port = pull.bind_to_random_port(f"tcp://{host}")
            addr = f"tcp://{host}:{port}"
        addrs: list = [None] * world
        dist.all_gather_object(addrs, addr, group=group.cpu_group)
        if rank == 0:
            pushes = []
            for r in range(1, world):
                s = ctx.socket(zmq.PUSH)  # type: ignore[attr-defined]
                s.setsockopt(zmq.SNDHWM, 0)  # type: ignore[attr-defined]
                s.setsockopt(zmq.LINGER, 0)  # type: ignore[attr-defined]
                if addrs[r].startswith("tcp://["):
                    s.setsockopt(zmq.IPV6, 1)  # type: ignore[attr-defined]
                s.connect(addrs[r])
                s.send(b"k31-early-load-hello")  # blocks until connected
                pushes.append(s)
            self._early_load_pushes = pushes
            self.early_load_server = EarlyLoadServer(
                self._vllm_config, self._issue_early_load_fanout
            )
        else:
            assert pull is not None
            if not pull.poll(timeout=300_000):
                raise RuntimeError("K31_EARLY_LOAD_TP: no greeting from rank 0")
            assert pull.recv() == b"k31-early-load-hello"
            self.early_load_peer = EarlyLoadPeer(pull, self._issue_early_load)
        dist.barrier(group=group.cpu_group)
        logger.info(
            "Mooncake early loads fanned out from rank 0 to %d ranks "
            "(K31_EARLY_LOAD_TP)",
            world - 1,
        )

    def _issue_early_load_fanout(self, req_meta: ReqMeta) -> None:
        """Rank 0 (K31_EARLY_LOAD_TP): forward the load to every other rank, then
        queue it here. Runs on the EarlyLoadServer thread (sole user of the
        PUSH sockets)."""
        payload = pickle.dumps(req_meta, protocol=pickle.HIGHEST_PROTOCOL)
        for s in self._early_load_pushes:
            s.send(payload, copy=False)
        self._issue_early_load(req_meta)

    def _issue_early_load(self, req_meta: ReqMeta) -> None:
        """Queue a load the scheduler issued when it allocated the blocks.

        No GPU-order wait: the scheduler issues a load early only into blocks
        no step still in flight uses (BlockFreeClock), and the blocks' own
        step (zeroing skips loaded groups, no copy-on-write for a loading
        request) does not touch them. Reported like any load.
        """
        load_spec = req_meta.load_spec
        assert load_spec is not None and load_spec.can_load
        load_spec.token_len = load_spec.kvpool_cached_tokens
        self._mark_same_step_unwaited(req_meta)
        req_meta.load_ready_event = None
        req_meta.load_issue_time = time.perf_counter()
        self._increment_kv_connector_counter("load_issued_early", 1)
        self.recv_request_queue.put(req_meta)

    def unregister_kv_caches(self) -> None:
        """Unregister device KV buffers after the engine has drained transfers."""
        for addr in self._device_regions.keys() - self._released_regions:
            if self.store.unregister_buffer(addr) != 0:
                raise RuntimeError(f"Mooncake unregister_buffer failed for {addr:#x}")
            self._released_regions.add(addr)

    def restore_kv_caches(self) -> None:
        """Register the released regions again: same addresses, new pages."""
        for addr in list(self._released_regions):
            if self.store.register_buffer(addr, self._device_regions[addr]) != 0:
                raise RuntimeError(f"Mooncake register_buffer failed for {addr:#x}")
            self._released_regions.discard(addr)

    def _make_store_guard(
        self, name: str, thread: KVTransferThread
    ) -> StoreCallGuard | None:
        if not getattr(self, "_store_op_failover", False):
            return None

        def on_late(op: str, keys: Sequence[str], error: BaseException | None):
            # A late put may have read blocks that were reused meanwhile:
            # drop whatever it committed rather than serve it later.
            if op == "save_put" and keys and thread.store is not None:
                thread.store.batch_remove(list(keys))

        return StoreCallGuard(name, self._store_op_timeout_s, on_late=on_late)

    def store_failover_counters(self) -> dict[str, int]:
        """Summed failover counters of this worker's transfer threads."""
        totals = {"timeouts": 0, "degraded_skips": 0, "late_completions": 0}
        totals["late_gets"] = 0
        for thread in (self.kv_send_thread, *self.kv_recv_threads):
            guard = getattr(thread, "store_guard", None) if thread else None
            if guard is not None:
                for key in totals:
                    totals[key] += getattr(guard.counters, key)
        return totals

    def start_load_kv(self, metadata: MooncakeStoreConnectorMetadata):
        """Issue this step's async loads.

        Called by MooncakeStoreConnector.bind_connector_metadata, i.e. when
        the model runner binds the step's metadata right before it launches
        the forward, instead of after that launch: the loads into blocks the
        scheduler allocated for this step start one step earlier.

        Submission is a queue put per request; the recv threads do the work.
        Before writing any block, a recv thread waits for an event recorded
        here on the current (compute) stream. Every GPU op queued before
        this point has then completed: the forwards of all earlier steps
        (any of which may have written a block's previous owner) and this
        step's block zeroing and copy-on-write copies. GPU work queued after
        this point never touches these blocks: they belong to requests that
        wait for this load (WAITING_FOR_REMOTE_KVS) and are not cached yet.
        """
        if self._capacity_only:
            return
        assert self.load_async, "load_async must be True for better performance."

        loads = [
            request
            for request in metadata.requests
            if request.load_spec is not None and request.load_spec.can_load
        ]
        if not loads:
            return

        ready_event = torch.cuda.Event()
        ready_event.record()
        issue_time = time.perf_counter()
        for request in loads:
            load_spec = request.load_spec
            assert load_spec is not None
            load_spec.token_len = load_spec.kvpool_cached_tokens
            self._mark_same_step_unwaited(request)
            request.load_ready_event = ready_event
            request.load_issue_time = issue_time
            self.recv_request_queue.put(request)

    def _mark_same_step_unwaited(self, req_meta: ReqMeta) -> None:
        """Before a same-step load can land: hold its report until the step
        that computes it has waited for it."""
        if req_meta.load_spec is not None and req_meta.load_spec.same_step:
            with self._same_step_cond:
                self._same_step_unwaited.add(req_meta.req_id)

    def _hold_unwaited_same_step(self, req_ids: set[str], held: set[str]) -> set[str]:
        """``req_ids`` plus earlier held ones, minus same-step loads whose step
        has not waited for them yet (kept in ``held`` for a later output)."""
        with self._same_step_cond:
            req_ids = req_ids | held
            held.clear()
            held |= req_ids & self._same_step_unwaited
            return req_ids - held

    def _report_same_step_done(self, req_id: str, failed: bool) -> None:
        with self._same_step_cond:
            self._same_step_landed[req_id] = failed
            self._same_step_cond.notify_all()

    def wait_same_step_loads(self, req_ids: Sequence[str]) -> None:
        """Block until this step's same-step loads have landed.

        Called right before the step's forward. The scheduler issued the loads
        early when it admitted their requests, while the previous step was
        still in flight on the GPU, so they normally land before this point.
        Like any async load, a load cannot be abandoned (a late write would
        land in blocks the step reuses), so this keeps waiting and warns.
        """
        pending = set(req_ids)
        failed: set[str] = set()
        start = time.perf_counter()
        with self._same_step_cond:
            while True:
                for req_id in pending & self._same_step_landed.keys():
                    pending.discard(req_id)
                    if self._same_step_landed.pop(req_id):
                        failed.add(req_id)
                if not pending:
                    break
                if not self._same_step_cond.wait(timeout=30.0):
                    logger.warning(
                        "Waiting %.0f s for same-step Mooncake loads of %d "
                        "request(s) before the forward",
                        time.perf_counter() - start,
                        len(pending),
                    )
            # This step's output may now report them.
            self._same_step_unwaited.difference_update(req_ids)
        self._same_step_failed = failed
        if req_ids:
            self._record_kv_connector_operation(
                "load_wait_same_step", time.perf_counter() - start, len(req_ids)
            )

    def poll_finished_recving(self) -> set[str]:
        """Drain loads that finished without error, for an early report.

        Runs on the worker's output thread right before a step output is
        sent. From the first call on, get_finished() stops reporting clean
        loads, so each load is reported exactly once.
        """
        if self._capacity_only or not self.load_async:
            return set()
        # Activate before the first drain; from then on get_finished() leaves
        # clean loads to this poll.
        self._recv_poller_active = True
        finished_recving: set[str] = set()
        for recv_thread in self.kv_recv_threads:
            finished_recving |= recv_thread.take_clean_finished_requests()
        if finished_recving:
            self._increment_kv_connector_counter(
                "recv_reported_by_poll", len(finished_recving)
            )
        return finished_recving

    def wait_for_save(self, metadata: MooncakeStoreConnectorMetadata):
        """Issue async stores with CUDA event synchronization.

        Runs after the forward launch for compute-I/O overlap.
        """
        if self._capacity_only or not self.can_put:
            return

        current_event = None
        for request in metadata.requests:
            if request.can_save:
                current_event = torch.cuda.Event()
                current_event.record()
                break

        for request in metadata.requests:
            if not request.can_save:
                continue
            assert self.kv_send_thread is not None
            if request.req_id in self._same_step_failed:
                # Computed over a failed load: report the job done, store nothing.
                self.kv_send_thread.finish_store_job(request)
                continue
            request.current_event = current_event
            self.kv_send_thread.add_request(request)

    def get_finished(
        self, finished_req_ids: set[str], meta: MooncakeStoreConnectorMetadata
    ) -> tuple[set[str], set[str]]:
        """Get completed send/recv request IDs.

        Loads are issued in start_load_kv() and stores in wait_for_save().
        """
        if self._capacity_only:
            return set(), set()

        if self.can_put:
            self._close_ended_store_requests(finished_req_ids, meta)

        # Blocks read by a store job are released by the scheduler when the job
        # reports back (see build_connector_worker_meta), so no request ever waits
        # on a `finished_sending` signal to get its blocks back.
        done_sending: set[str] = set()
        done_recving: set[str] = set()
        if self.load_async:
            # Once the poller runs, clean loads are left to it.
            include_clean = not self._recv_poller_active
            for recv_thread in self.kv_recv_threads:
                done_recving |= recv_thread.get_and_clear_finished_requests(
                    include_clean=include_clean
                )
            done_recving = self._hold_unwaited_same_step(
                done_recving, self._held_finished_recving
            )
            if done_recving:
                self._increment_kv_connector_counter(
                    "recv_reported_in_band", len(done_recving)
                )

        logger.debug(
            "Completed send: %d, recv: %d, tp_rank: %d",
            len(done_sending),
            len(done_recving),
            self.tp_rank,
        )
        return done_sending, done_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        block_ids: set[int] = set()
        for recv_thread in self.kv_recv_threads:
            block_ids |= recv_thread.get_and_clear_block_ids_with_load_errors()
        return block_ids

    def get_transfer_results(
        self, finished_req_ids: set[str], meta: MooncakeStoreConnectorMetadata
    ) -> KVConnectorTransferResults:
        """Get completed sends/recvs plus requests whose remote KV load failed."""
        done_sending, done_recving = self.get_finished(finished_req_ids, meta)

        if self._capacity_only:
            return KVConnectorTransferResults(done_sending, done_recving)

        failed_recving: set[str] = set()
        if self.load_async:
            for recv_thread in self.kv_recv_threads:
                failed_recving |= recv_thread.get_and_clear_failed_requests()
            failed_recving = self._hold_unwaited_same_step(
                failed_recving, self._held_failed_recving
            )

        return KVConnectorTransferResults(
            finished_sending=done_sending,
            finished_recving=done_recving,
            failed_recving=failed_recving,
        )

    def _record_kv_connector_operation(
        self,
        operation: str,
        duration_seconds: float,
        num_keys: int,
        *,
        num_bytes: int = 0,
        status: str = "ok",
        num_failed_keys: int = 0,
    ) -> None:
        with self._kv_connector_stats_lock:
            self.kv_connector_stats.record_operation(
                operation=operation,
                duration_seconds=duration_seconds,
                num_keys=num_keys,
                num_bytes=num_bytes,
                status=status,
                num_failed_keys=num_failed_keys,
            )

    def _increment_kv_connector_counter(self, event: str, count: int) -> None:
        with self._kv_connector_stats_lock:
            self.kv_connector_stats.increment(event, count)

    def get_kv_connector_stats(self) -> MooncakeStoreConnectorStats | None:
        with self._kv_connector_stats_lock:
            if self.kv_connector_stats.is_empty():
                return None
            kv_connector_stats = self.kv_connector_stats
            self.kv_connector_stats = MooncakeStoreConnectorStats()
            return kv_connector_stats

    def _close_ended_store_requests(
        self,
        finished_req_ids: set[str],
        meta: MooncakeStoreConnectorMetadata,
    ) -> None:
        """Retire the ledger entries of requests that finished or were preempted.

        An entry may only go once its jobs have drained, because they still read
        the resume offset it owns; a request that comes back after preemption
        then saves from the start rather than from where the last attempt got to.
        """
        assert self.kv_send_thread is not None

        for req_id in meta.preempted_req_ids:
            self.kv_send_thread.delete_finished_stored_request(req_id)

        for req_id in finished_req_ids | self.finished_store_req:
            if self.kv_send_thread.stored_requests.get(req_id):
                # Queued jobs still need the resume offset; retire on a later step.
                self.finished_store_req.add(req_id)
            else:
                self.finished_store_req.discard(req_id)
                self.kv_send_thread.delete_finished_stored_request(req_id)

    def build_connector_worker_meta(self) -> MooncakeStoreWorkerMetadata | None:
        if self.kv_send_thread is None:
            return None
        completed_saves = self.kv_send_thread.take_completed_saves()
        if not completed_saves:
            return None
        return MooncakeStoreWorkerMetadata(completed_saves=completed_saves)

    # Report the full-attention-only hit (store-side junction detection);
    # set from kv_connector_extra_config["store_junction_min_gap"] > 0.
    _report_attn_hit: bool = False

    def _rep_lookup_plan(self) -> dict[int, tuple[int, ...]]:
        """Representative-key lookup classes: rep group -> member groups.

        Groups in one coordinator spec group (same hit rule, same probed units)
        with the same chunk size, key-namespace count and state kind form one
        class; a lookup probes only the class's first group in its first rank
        namespace and infers the other ``members x namespaces`` keys. On the
        K3.1 DCP prefill that is 3 keys per hash unit (DSA, KDA states,
        drafter) instead of 11 groups x DCP ranks.

        Exactness does not rest on the inference: the keys the resulting hit
        loads are then checked in every namespace (the selective lease, or a
        probe of the same keys), and any missing key redoes the lookup with
        every key probed. Inferred presence is a superset of the full probe's
        (a pair counts only if all of its keys exist, so a missing
        representative is also a full-probe miss), hence the inferred hit is
        >= the full hit; a hit whose loaded keys all exist is one the full
        probe accepts, hence <= the full hit. Equal when the check passes.
        """
        members: dict[int, list[int]] = {}
        for sg in self.coord.attention_groups:
            classes: dict[tuple, int] = {}
            for g_idx in sg.group_ids:
                spec = self._kv_cache_groups[g_idx].kv_cache_spec
                if not spec.prefix_cacheable:
                    continue
                key = (
                    self.token_dbs[g_idx].block_size,
                    len(self._lookup_key_prefixes[g_idx]),
                    _has_state_spec(spec),
                )
                rep = classes.setdefault(key, g_idx)
                members.setdefault(rep, []).append(g_idx)
        plan = {rep: tuple(gs) for rep, gs in members.items()}
        nsp = [len(p) for p in self._lookup_key_prefixes]
        logger.info(
            "Mooncake representative-key lookup on: %d classes %s; keys per unit "
            "%d (full probe %d); shadow every %d",
            len(plan),
            {rep: list(gs) for rep, gs in plan.items()},
            len(plan),
            sum(nsp[g] for gs in plan.values() for g in gs),
            self._lookup_rep_shadow,
        )
        return plan

    def lookup(
        self,
        num_tokens: int,
        block_hashes: Sequence[BlockHash],
        known_prefix_tokens: int = 0,
    ) -> MooncakeLookupResult:
        if (
            self._capacity_only
            or getattr(self, "_rep_members", None) is None
            or self._report_attn_hit
        ):
            return self._lookup(num_tokens, block_hashes, known_prefix_tokens)
        st = self._rep_stats
        st[0] += 1
        res = self._lookup(num_tokens, block_hashes, known_prefix_tokens, rep=True)
        if res is None:
            st[3] += 1
            res = self._lookup(num_tokens, block_hashes, known_prefix_tokens)
        if st[0] % 256 == 0:
            logger.info(
                "Mooncake representative-key lookup: %d lookups, keys %d (full "
                "probe %d, %.1fx fewer), %d fell back to the full probe; shadow "
                "%d runs, %d inferred > full (verify caught), %d mismatches",
                st[0], st[1], st[2], st[2] / max(1, st[1]), st[3], st[4],
                st[5], st[6],
            )  # fmt: skip
        return res  # type: ignore[return-value]

    def _lookup(
        self,
        num_tokens: int,
        block_hashes: Sequence[BlockHash],
        known_prefix_tokens: int = 0,
        rep: bool = False,
    ) -> MooncakeLookupResult | None:
        """Check how many prefix tokens exist in the store.

        Checks across all rank-specific key namespaces that may be loaded. A
        hit covering all ``num_tokens`` is re-derived below the request end so
        the last token is recomputed for sampling.

        ``known_prefix_tokens`` (fine-grained lookups only) is the local GPU
        hit. An external hit is only useful beyond it, and loads start at the
        scheduler block containing it, so units below that block are not
        probed: attention units there count as present (never loaded from the
        store) and state (Mamba) units as absent (they cannot extend the hit).
        """
        if self._capacity_only:
            return MooncakeLookupResult(0)

        token_len = self.coord.align_lookup_length(num_tokens)
        if not block_hashes or token_len <= 0:
            return MooncakeLookupResult(0)

        # Build per-(group, hash) candidate keys expanded across rank namespaces.
        # Each segment is (group, its hashes' bytes, namespaces per hash); its
        # keys are hash-major, so a hash's namespaces are adjacent.
        candidate_keys: list[str] = []
        segments: list[tuple[int, list[bytes], int]] = []
        fine_grained = self.coord.enable_partial_hash_hits
        lookup_masks = None if fine_grained else self.coord.lookup_mask(token_len)
        start_unit = 0
        if fine_grained and known_prefix_tokens > 0:
            start_unit = (
                known_prefix_tokens // self.block_size * self.block_size
            ) // self.hash_block_size
        trusted: set[tuple[int, bytes]] = set()
        full_keys = 0
        rep_segments: list[tuple[int, ...]] = []
        for g_idx, db in enumerate(self.token_dbs):
            group_spec = self._kv_cache_groups[g_idx].kv_cache_spec
            if not group_spec.prefix_cacheable:
                continue
            spec_block_size = db.block_size
            key_prefixes = self._lookup_key_prefixes[g_idx]
            if (
                _K31_LOOKUP_PROBE_ONE_NS
                and self._selective_lease is not None
                and len(key_prefixes) > 1
            ):
                # One namespace in the probe; lease_hit() leases (and so checks)
                # every namespace of the keys the hit loads.
                key_prefixes = key_prefixes[:1]
            if fine_grained:
                max_units = min(len(block_hashes), token_len // self.hash_block_size)
                first_unit = min(start_unit, max_units)
                unit_ids: range | list[int] = range(first_unit, max_units)
                group_hashes: Sequence[BlockHash] = block_hashes
                if first_unit and not _has_state_spec(group_spec):
                    trusted.update(
                        (g_idx, bytes(block_hashes[u])) for u in range(first_unit)
                    )
            else:
                lookup_mask = lookup_masks[g_idx]  # type: ignore[index]
                group_hashes = self.coord.block_hashes_for_spec(
                    block_hashes, self._kv_cache_groups[g_idx].kv_cache_spec
                )
                max_chunks = min(len(group_hashes), cdiv(token_len, spec_block_size))
                mask_limit = (
                    max_chunks
                    if lookup_mask is None
                    else min(max_chunks, len(lookup_mask))
                )
                unit_ids = [
                    chunk_id
                    for chunk_id in range(mask_limit)
                    if lookup_mask is None or lookup_mask[chunk_id]
                ]
            if rep:
                class_members = self._rep_members.get(g_idx)  # type: ignore[union-attr]
                if class_members is None:
                    continue  # probed through its class representative
                hexes, raws = _hash_units(group_hashes, unit_ids)
                if raws:
                    full_keys += len(raws) * sum(
                        len(self._lookup_key_prefixes[m]) for m in class_members
                    )
                    candidate_keys += PoolKey.build_key_strings(
                        key_prefixes[:1], hexes
                    )
                    segments.append((g_idx, raws, 1))
                    rep_segments.append(class_members)
                continue
            hexes, raws = _hash_units(group_hashes, unit_ids)
            if raws:
                candidate_keys += PoolKey.build_key_strings(key_prefixes, hexes)
                segments.append((g_idx, raws, len(key_prefixes)))

        if not candidate_keys:
            return MooncakeLookupResult(0, known_prefix_tokens=known_prefix_tokens)

        lookup_start = time.perf_counter()
        try:
            if self._selective_lease is None:
                res = self.store.batch_is_exist(candidate_keys)
            else:
                res = self._selective_lease.probe(candidate_keys)
            self._record_kv_connector_operation(
                "lookup_exists",
                time.perf_counter() - lookup_start,
                len(candidate_keys),
            )
        except Exception as e:
            self._record_kv_connector_operation(
                "lookup_exists",
                time.perf_counter() - lookup_start,
                len(candidate_keys),
                status="error",
                num_failed_keys=len(candidate_keys),
            )
            logger.error("Remote connection failed in lookup: %s", e)
            return MooncakeLookupResult(0)

        # A (group, hash) is "present" only when every namespace that will be
        # loaded has it (per-group count: sharded groups need every rank's
        # shard, replicated groups one namespace per unique KV head).
        exists_set = trusted
        pos = 0
        for seg_idx, (g_idx, raws, count) in enumerate(segments):
            end = pos + len(raws) * count
            hit_flags = [r == 1 for r in res[pos:end]]
            pos = end
            present = (
                hit_flags
                if count == 1
                else map(all, zip(*(hit_flags[j::count] for j in range(count))))
            )
            if rep:
                found = [h for h, ok in zip(raws, present, strict=True) if ok]
                for m in rep_segments[seg_idx]:
                    exists_set.update((m, h) for h in found)
                continue
            exists_set.update(
                (g_idx, h) for h, ok in zip(raws, present, strict=True) if ok
            )

        hit = self._longest_hit(
            num_tokens, token_len, block_hashes, known_prefix_tokens, exists_set
        )
        if rep:
            st = self._rep_stats
            st[1] += len(candidate_keys)
            st[2] += full_keys
            if self._lookup_rep_shadow > 0 and st[0] % self._lookup_rep_shadow == 0:
                self._rep_shadow(
                    hit, num_tokens, block_hashes, known_prefix_tokens, start_unit
                )
            if self._selective_lease is None and hit.hit_length > 0:
                # No lease to check the loaded keys: probe them here.
                keys, _ = hit_loaded_keys(
                    self.coord,
                    self.token_dbs,
                    self._kv_cache_groups,
                    self._lookup_key_prefixes,
                    block_hashes,
                    hit,
                    start_unit * self.hash_block_size,
                )
                if keys:
                    try:
                        flags = self.store.batch_is_exist(keys)
                    except Exception as e:
                        logger.error("Remote connection failed in lookup: %s", e)
                        return MooncakeLookupResult(0)
                    if any(f != 1 for f in flags):
                        return None
        if self._selective_lease is None:
            return hit
        leased = self._selective_lease.lease_hit(
            block_hashes,
            hit,
            exists_set,
            functools.partial(
                self._longest_hit,
                num_tokens,
                token_len,
                block_hashes,
                known_prefix_tokens,
            ),
            mask_num=start_unit * self.hash_block_size,
            strict=rep,
        )
        if leased is None:
            return None
        if hit.attn_hit_length > leased.hit_length and not leased.attn_hit_length:
            leased.attn_hit_length = hit.attn_hit_length
        return leased

    def _rep_shadow(
        self,
        rep_hit: MooncakeLookupResult,
        num_tokens: int,
        block_hashes: Sequence[BlockHash],
        known_prefix_tokens: int,
        start_unit: int,
    ) -> None:
        """Shadow check: full probe (no lease) vs the inferred hit, after the
        same loaded-key check the lookup applies."""
        lease, self._selective_lease = self._selective_lease, None
        rep_members, self._rep_members = self._rep_members, None
        try:
            full = self._lookup(num_tokens, block_hashes, known_prefix_tokens)
        finally:
            self._selective_lease, self._rep_members = lease, rep_members
        st = self._rep_stats
        st[4] += 1
        if full is None or rep_hit.hit_length == full.hit_length:
            return
        verified = rep_hit.hit_length > 0
        if verified:
            keys, _ = hit_loaded_keys(
                self.coord,
                self.token_dbs,
                self._kv_cache_groups,
                self._lookup_key_prefixes,
                block_hashes,
                rep_hit,
                start_unit * self.hash_block_size,
            )
            flags = self.store.batch_probe_key(keys) if lease else (
                self.store.batch_is_exist(keys)
            )
            verified = all(f == 1 for f in flags)
        if rep_hit.hit_length > full.hit_length and not verified:
            st[5] += 1
        else:
            st[6] += 1
            logger.warning(
                "Mooncake representative-key lookup mismatch: inferred hit %d, "
                "full probe hit %d (num_tokens %d, local hit %d)",
                rep_hit.hit_length, full.hit_length, num_tokens,
                known_prefix_tokens,
            )  # fmt: skip

    def _longest_hit(
        self,
        num_tokens: int,
        token_len: int,
        block_hashes: Sequence[BlockHash],
        known_prefix_tokens: int,
        exists_set: set[tuple[int, bytes]],
    ) -> MooncakeLookupResult:
        """Longest prefix hit over the ``(group, hash)`` pairs in the store."""
        cached_block_pool = ExternalCachedBlockPool(
            self.hash_block_size,
            exists_set,
        )
        _, hit_length = self.coord.find_longest_cache_hit(
            block_hashes,
            token_len,
            cached_block_pool,
        )
        if hit_length >= num_tokens:
            usable_length = self.coord.align_lookup_length(num_tokens - 1)
            if usable_length <= 0:
                return MooncakeLookupResult(0)
            _, hit_length = self.coord.find_longest_cache_hit(
                block_hashes,
                usable_length,
                cached_block_pool,
            )
        attn_hit_length = 0
        if self._report_attn_hit:
            attn_hit_length = self.coord.full_attention_hit_length(
                block_hashes,
                self.coord.align_lookup_length(num_tokens - 1),
                cached_block_pool,
            )
            if attn_hit_length <= hit_length:
                attn_hit_length = 0
        return MooncakeLookupResult(
            hit_length,
            self._tail_key_boundaries(
                block_hashes,
                hit_length,
                cached_block_pool,
            ),
            known_prefix_tokens=known_prefix_tokens,
            attn_hit_length=attn_hit_length,
        )

    def _tail_key_boundaries(
        self,
        block_hashes: Sequence[BlockHash],
        hit_length: int,
        cached_block_pool: ExternalCachedBlockPool,
    ) -> tuple[TailKeyBoundary, ...]:
        """Return the hash boundary used to store each group's tail block.

        With fine-grained prefix matching, ``hit_length`` may fall within a
        physical cache block and may not align with the hash boundary used to
        store that block. For each KV-cache group, return the token boundary
        whose hash was used as the store key.
        """
        if hit_length <= 0:
            return ()

        boundaries = []
        hit_boundary_hash_idx = hit_length // self.hash_block_size - 1
        for group_id, db in enumerate(self.token_dbs):
            if not self._kv_cache_groups[group_id].kv_cache_spec.prefix_cacheable:
                # Scratch groups are never stored, so they have no tail key.
                continue
            chunk_id = cdiv(hit_length, db.block_size) - 1
            boundary_tokens = hit_length
            contains_hit_boundary = cached_block_pool.contains(
                group_id, block_hashes[hit_boundary_hash_idx]
            )
            if not self.coord.enable_partial_hash_hits:
                assert contains_hit_boundary
            if not contains_hit_boundary:
                next_chunk_hash_idx = min(
                    (chunk_id + 1) * db.block_size // self.hash_block_size,
                    len(block_hashes),
                )
                for hash_idx in range(hit_boundary_hash_idx + 1, next_chunk_hash_idx):
                    if cached_block_pool.contains(group_id, block_hashes[hash_idx]):
                        boundary_tokens = (hash_idx + 1) * self.hash_block_size
                        break
                else:
                    raise AssertionError(
                        f"No tail key found for cache group {group_id} at "
                        f"hit length {hit_length}"
                    )
            boundaries.append(TailKeyBoundary(group_id, boundary_tokens))
        return tuple(boundaries)

    def get_kv_events(self) -> list[BlockStored]:
        if self.enable_kv_events and self.kv_send_thread is not None:
            return self.kv_send_thread.get_kv_events()
        return []

    @property
    def group_tp_replication_factors(self) -> tuple[int, ...]:
        return self._group_tp_replication_factors

    def close(self) -> None:
        """Release the MooncakeDistributedStore handle on teardown.

        Closing the store frees its TransferEngine, the registered RDMA
        buffers, and the connection to the master server. Idempotent so it is
        safe to call from both the explicit shutdown path and ``__del__``.
        """
        early_load_server = getattr(self, "early_load_server", None)
        if early_load_server is not None:
            self.early_load_server = None
            early_load_server.close()
        early_load_peer = getattr(self, "early_load_peer", None)
        if early_load_peer is not None:
            self.early_load_peer = None
            early_load_peer.close()
        store = getattr(self, "store", None)
        if store is None:
            return
        self.store = None
        deadline = time.monotonic() + 5.0
        for thread in (self.kv_send_thread, *self.kv_recv_threads):
            if thread is None:
                continue
            while thread.request_queue.unfinished_tasks and time.monotonic() < deadline:
                time.sleep(0.05)
            if thread.request_queue.unfinished_tasks:
                logger.warning(
                    "Mooncake store %s still has %d in-flight requests at "
                    "close; closing anyway.",
                    thread.name,
                    thread.request_queue.unfinished_tasks,
                )
        for thread in (self.kv_send_thread, *self.kv_recv_threads):
            guard = getattr(thread, "store_guard", None) if thread else None
            if guard is not None:
                guard.shutdown()
        lease = getattr(self, "_selective_lease", None)
        if lease is not None:
            lease.close()
        try:
            store.close()
        except Exception as e:
            logger.warning("Error closing MooncakeDistributedStore: %s", e)


def _hash_units(
    hashes: Sequence[BlockHash], unit_ids: Sequence[int]
) -> tuple[list[str], list[bytes]]:
    """Hex strings and bytes of ``hashes[u]`` for each ``u`` in ``unit_ids``.

    A contiguous range of a ``BlobBlockHashes`` (the lookup server's input) is
    converted in one pass; anything else per hash.
    """
    if (
        isinstance(hashes, BlobBlockHashes)
        and isinstance(unit_ids, range)
        and unit_ids.step == 1
    ):
        return hashes.hex_and_bytes(unit_ids.start, unit_ids.stop)
    raws = [bytes(hashes[u]) for u in unit_ids]
    return [h.hex() for h in raws], raws


def _has_state_spec(spec: Any) -> bool:
    """Whether a (possibly packed) group spec holds per-request state."""
    inner_specs = (
        tuple(spec.kv_cache_specs.values())
        if isinstance(spec, UniformTypeKVCacheSpecs)
        else (spec,)
    )
    return any(isinstance(inner, MambaSpec) for inner in inner_specs)


# ============================================================
# Lookup Key Server
# ============================================================


class LookupKeyServer:
    """ZMQ server on worker rank 0 for the LookupKey admin channel.

    Handles two request types, tagged at frame 0:
    - ``LOOKUP_MSG``: prefix-cache hit query, returns its load plan.
    - ``RESET_MSG``: drains the send thread queue, then runs
      ``store.remove_all(force=True)``. Caller must have paused the
      scheduler first.
    """

    def __init__(
        self,
        store_worker: MooncakeStoreWorker,
        vllm_config: VllmConfig,
    ):
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self._ipc_path = socket_path.removeprefix("ipc://")
        if os.path.exists(self._ipc_path):
            os.unlink(self._ipc_path)
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REP,  # type: ignore[attr-defined]
            bind=True,
        )

        self.store_worker = store_worker
        self.running = True

        def process_request():
            while self.running:
                all_frames = self.socket.recv_multipart(copy=False)
                msg_type = bytes(all_frames[0])

                if msg_type == LOOKUP_MSG:
                    num_tokens = int.from_bytes(all_frames[1], byteorder="big")
                    hash_len = int.from_bytes(all_frames[2], byteorder="big")
                    blob = all_frames[3].buffer
                    block_hashes = BlobBlockHashes(blob, hash_len)
                    known_prefix_tokens = (
                        int.from_bytes(all_frames[4], byteorder="big")
                        if len(all_frames) > 4
                        else 0
                    )
                    try:
                        result = self.store_worker.lookup(
                            num_tokens, block_hashes, known_prefix_tokens
                        )
                    except Exception:
                        # Always answer: the REQ client blocks until we do.
                        logger.exception("Mooncake lookup failed; reporting a miss")
                        result = MooncakeLookupResult(0)
                    self.socket.send(encode_lookup_response(result))

                elif msg_type == RESET_MSG:
                    try:
                        # Drain in-flight puts before wiping the master;
                        # otherwise stale puts can repopulate it post-reset.
                        # Safe across HMA: store.remove_all wipes the underlying
                        # flat key space, clearing every (group_id, hash) entry.
                        if self.store_worker.kv_send_thread is not None:
                            self.store_worker.kv_send_thread.request_queue.join()
                        self.store_worker.store.remove_all(force=True)
                        logger.info("Mooncake store reset via remove_all succeeded.")
                        self.socket.send(RESP_OK)
                    except Exception as e:
                        logger.error("Mooncake remove_all failed: %s", e)
                        self.socket.send(RESP_ERR)

                else:
                    logger.warning(
                        "LookupKeyServer received unknown msg_type: %r",
                        msg_type,
                    )
                    self.socket.send(RESP_ERR)

        self.thread = threading.Thread(target=process_request, daemon=True)
        self.thread.start()

    def close(self):
        self.socket.close(linger=0)
        if os.path.exists(self._ipc_path):
            os.unlink(self._ipc_path)


# ============================================================
# Lookup Key Client
# ============================================================


class LookupKeyClient:
    """ZMQ client for the LookupKey admin channel.

    Routes both prefix-cache lookups and admin commands (currently:
    ``reset``) to ``LookupKeyServer`` on worker rank 0. The first frame
    of every request is a named tag from ``protocol.py``.
    """

    def __init__(self, vllm_config: VllmConfig):
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REQ,  # type: ignore[attr-defined]
            bind=False,
        )

        # Async lookup support
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="MooncakeLookupClient"
        )
        # req_id -> its lookup. A finished lookup's result is kept until
        # ``discard`` (the request is admitted or finishes), so every query of
        # one admission attempt, including the scheduler re-queueing a demoted
        # request within the same step, sees one result instead of starting a
        # new lookup each time.
        self.futures: dict[str, Future[MooncakeLookupResult]] = {}
        # req_id -> the lookup inputs its future was computed for. A query with
        # other inputs never reuses it (it starts a new lookup).
        self._inputs: dict[str, tuple[int, int, bytes]] = {}
        # Arrival lookups (``prefetch``) still owned by the arriving Request
        # object: the scheduler has not taken that request in yet.
        self._arrival_owner: dict[str, object] = {}
        # Arrival lookups not yet read by the scheduler (for the counters).
        self._arrival_unread: set[str] = set()
        # ``prefetch`` runs on the engine core's input thread, everything else
        # on the scheduler thread.
        self._lock = threading.Lock()
        self.stats = {
            "arrival_lookups": 0,
            "ready_at_first_use": 0,
            "pending_at_first_use": 0,
            "refreshed": 0,
            "dropped": 0,
        }
        extra_config = (
            vllm_config.kv_transfer_config.kv_connector_extra_config
            if vllm_config.kv_transfer_config is not None
            else {}
        )
        # Bound on a blocking (lookup_async=False) lookup; past it the lookup
        # counts as a miss and the request recomputes.
        self.lookup_timeout_s = float(extra_config.get("lookup_timeout_s", 10.0))

    @staticmethod
    def _lookup_inputs(
        num_tokens: int, block_hashes: Sequence[BlockHash]
    ) -> tuple[int, int, bytes]:
        # Block hashes are chained, so the last one stands for all of them.
        return (
            num_tokens,
            len(block_hashes),
            bytes(block_hashes[-1]) if block_hashes else b"",
        )

    def _submit_locked(
        self,
        req_id: str,
        num_tokens: int,
        block_hashes: Sequence[BlockHash],
        known_prefix_tokens: int,
    ) -> Future[MooncakeLookupResult]:
        future = self.executor.submit(
            self._lookup, num_tokens, list(block_hashes), known_prefix_tokens
        )
        self.futures[req_id] = future
        self._inputs[req_id] = self._lookup_inputs(num_tokens, block_hashes)
        return future

    def _drop_locked(self, req_id: str) -> None:
        future = self.futures.pop(req_id, None)
        self._inputs.pop(req_id, None)
        self._arrival_owner.pop(req_id, None)
        self._arrival_unread.discard(req_id)
        if future is not None:
            future.cancel()

    def _lookup(
        self,
        num_tokens: int,
        block_hashes: list[BlockHash],
        known_prefix_tokens: int = 0,
    ) -> MooncakeLookupResult:
        hash_len = len(block_hashes[0]) if block_hashes else 0
        all_frames: tuple[bytes, ...] = (
            LOOKUP_MSG,
            num_tokens.to_bytes(4, byteorder="big"),
            hash_len.to_bytes(2, byteorder="big"),
            b"".join(block_hashes),
        )
        if known_prefix_tokens > 0:
            all_frames += (known_prefix_tokens.to_bytes(4, byteorder="big"),)
        self.socket.send_multipart(all_frames, copy=False)
        resp = self.socket.recv()
        result = decode_lookup_response(resp)
        result.known_prefix_tokens = known_prefix_tokens
        return result

    def peek_hit(self, req_id: str) -> int | None:
        """Hit length of ``req_id``'s finished lookup, without starting,
        consuming, counting or dropping anything; None if there is none."""
        with self._lock:
            future = self.futures.get(req_id)
            if future is None or not future.done() or future.cancelled():
                return None
        try:
            return future.result().hit_length
        except Exception:
            return None

    def lookup_in_flight(self, req_id: str) -> bool:
        """Whether ``req_id`` has a lookup started and not finished yet."""
        with self._lock:
            future = self.futures.get(req_id)
            return future is not None and not future.done()

    def prefetch(
        self,
        req_id: str,
        num_tokens: int,
        block_hashes: Sequence[BlockHash],
        owner: object,
    ) -> bool:
        """Start the lookup of a request that just arrived, before the
        scheduler has it, so the result is ready when it is first scheduled.

        It is the lookup the scheduler would start at that first schedule
        (same inputs, no known local prefix), kept and dropped like it: read
        by ``lookup`` only while its inputs still match, dropped by
        ``discard`` at admission or finish. Until the scheduler takes the
        request in (``adopt``), ``owner`` (the arriving Request object) owns
        it, and ``release_unadopted`` drops it if the request never becomes a
        scheduler request. Never replaces an existing lookup of ``req_id``.
        Thread-safe; returns whether a lookup was started.
        """
        with self._lock:
            if req_id in self.futures:
                return False
            self._submit_locked(req_id, num_tokens, block_hashes, 0)
            self._arrival_owner[req_id] = owner
            self._arrival_unread.add(req_id)
            self.stats["arrival_lookups"] += 1
            if self.stats["arrival_lookups"] % 1000 == 0:
                logger.info("Mooncake arrival lookups: %s", dict(self.stats))
        return True

    def adopt(self, req_id: str, owner: object) -> None:
        """The scheduler took in ``owner``: its arrival lookup now lives
        exactly like a lookup the scheduler started (until ``discard``)."""
        with self._lock:
            if self._arrival_owner.get(req_id) is owner:
                del self._arrival_owner[req_id]

    def release_unadopted(self, req_id: str, owner: object) -> None:
        """Drop ``owner``'s arrival lookup if the scheduler never took the
        request in (rejected, failed, or a streaming-session update)."""
        with self._lock:
            if self._arrival_owner.get(req_id) is owner:
                self.stats["dropped"] += 1
                self._drop_locked(req_id)

    def invalidate_all(self) -> None:
        """Drop every kept or in-flight lookup (the store was reset)."""
        with self._lock:
            for req_id in list(self.futures):
                self._drop_locked(req_id)

    def lookup(
        self,
        req_id: str,
        num_tokens: int,
        block_hashes: list[BlockHash],
        non_block: bool = False,
        known_prefix_tokens: int = 0,
    ) -> MooncakeLookupResult | None:
        """If non_block is True, will return None until the result is ready,
        so the caller retries on a later step. ``known_prefix_tokens`` (the
        local GPU hit) lets the server skip probing below it; the result
        records the value used."""
        with self._lock:
            future = self.futures.get(req_id)
            if future is not None and self._inputs.get(
                req_id
            ) != self._lookup_inputs(num_tokens, block_hashes):
                # Computed for other tokens (e.g. the request's hashes were
                # rebuilt after it arrived): never serve it.
                self.stats["refreshed"] += 1
                self._drop_locked(req_id)
                future = None
            if future is None:
                future = self._submit_locked(
                    req_id, num_tokens, block_hashes, known_prefix_tokens
                )
            elif req_id in self._arrival_unread:
                self._arrival_unread.discard(req_id)
                key = "ready_at_first_use" if future.done() else "pending_at_first_use"
                self.stats[key] += 1
        if non_block and not future.done():
            return None
        try:
            return future.result(timeout=self.lookup_timeout_s)
        except FutureTimeoutError:
            logger.warning(
                "Mooncake lookup for %s did not return within %.1f s; "
                "treating it as a miss.",
                req_id,
                self.lookup_timeout_s,
            )
            self._drop_if_current(req_id, future)
            return MooncakeLookupResult(0)
        except Exception as e:
            logger.error("Async Mooncake lookup failed for %s: %s", req_id, e)
            self._drop_if_current(req_id, future)
            return MooncakeLookupResult(0)

    def _drop_if_current(
        self, req_id: str, future: Future[MooncakeLookupResult]
    ) -> None:
        with self._lock:
            if self.futures.get(req_id) is future:
                self._drop_locked(req_id)

    def discard(self, req_id: str) -> None:
        """Drop any cached/in-flight lookup for ``req_id`` (e.g. on abort)."""
        with self._lock:
            self._drop_locked(req_id)

    def _reset(self) -> bool:
        """Trigger ``store.remove_all(force=True)`` on worker rank 0.

        Ordering assumption: caller MUST ensure no in-flight Mooncake
        lookups or transfers when invoking reset. In RL workflows this
        holds naturally at the step boundary after weight updates and
        rollout drain. Returns True on ACK, False on NACK.
        """
        self.socket.send(RESET_MSG)
        resp = self.socket.recv()
        return bytes(resp) == RESP_OK

    def reset(self) -> bool:
        return self.executor.submit(self._reset).result()

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.socket.close(linger=0)


def get_zmq_rpc_path_lookup(vllm_config: VllmConfig) -> str:
    """Construct IPC path for ZMQ lookup socket."""
    assert vllm_config.kv_transfer_config is not None
    dp_rank = vllm_config.parallel_config.data_parallel_index
    base_url = envs.VLLM_RPC_BASE_PATH
    rpc_port = 0
    hostname = socket.gethostname()
    extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
    if "lookup_rpc_port" in extra_config:
        rpc_port = extra_config["lookup_rpc_port"]
    logger.debug("Base URL: %s, RPC Port: %s", base_url, rpc_port)
    return (
        f"ipc://{base_url}/lookup_rpc_port_{rpc_port}_host_{hostname}_dp_rank{dp_rank}"
    )


# ============================================================
# Early loads (issued by the scheduler at schedule time)
# ============================================================


# K31_EARLY_LOAD_TP=1 (opt-in): early loads also for world_size > 1 (global rank 0 fans
# them out to the other ranks; see _start_early_load_fanout).
_K31_EARLY_LOAD_TP = os.environ.get("K31_EARLY_LOAD_TP") == "1"


def early_load_supported(vllm_config: VllmConfig) -> bool:
    """Whether the scheduler may hand async loads straight to the worker when
    it allocates their blocks (EarlyLoadClient -> EarlyLoadServer) instead of
    in the step's connector metadata.

    The metadata path starts a load only when the worker binds the step,
    after its CPU launched the previous step, and then orders it after that
    step's forward: the load overlaps the step it is scheduled in, and its
    report comes with that step's output, after the next step was already
    scheduled (async scheduling), so the request's first chunk runs two steps
    after the allocation. An early load overlaps the step still in flight at
    allocation instead and is usually reported with its output, one step
    sooner. The scheduler issues one early only for blocks no in-flight step
    uses (BlockFreeClock), which needs the scheduler's deferred block frees
    (async scheduling with two batches in flight and a KV consumer role) and
    a single worker per engine (the scheduler addresses one worker).
    """
    # Every condition must hold exactly (``is True`` / ``== 1``): a partial or
    # mock config never turns early loads on.
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if kv_transfer_config is None or parallel_config is None:
        return False
    extra_config = getattr(kv_transfer_config, "kv_connector_extra_config", None)
    if not isinstance(extra_config, dict):
        return False
    return (
        extra_config.get("load_async", True) is True
        and getattr(kv_transfer_config, "is_kv_consumer", False) is True
        and (
            getattr(parallel_config, "world_size", 0) == 1
            or (_K31_EARLY_LOAD_TP and getattr(parallel_config, "world_size", 0) > 1)
        )
        and getattr(parallel_config, "pipeline_parallel_size", 0) == 1
        and getattr(vllm_config, "max_concurrent_batches", 0) == 2
    )


def get_zmq_path_early_load(vllm_config: VllmConfig) -> str:
    """IPC path of the early-load channel of this engine's worker."""
    lookup_path = get_zmq_rpc_path_lookup(vllm_config)
    return lookup_path.replace("/lookup_rpc_port_", "/early_load_port_", 1)


class EarlyLoadServer:
    """Worker side of the early-load channel: queues each load the scheduler
    sends (a pickled load-only ReqMeta) for the receive threads at once."""

    def __init__(
        self, vllm_config: VllmConfig, submit: Callable[[ReqMeta], None]
    ) -> None:
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_path_early_load(vllm_config)
        self._ipc_path = socket_path.removeprefix("ipc://")
        if os.path.exists(self._ipc_path):
            os.unlink(self._ipc_path)
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.PULL,  # type: ignore[attr-defined]
            bind=True,
        )
        self._submit = submit
        self._running = True
        self.thread = threading.Thread(
            target=self._run, daemon=True, name="MooncakeEarlyLoadServer"
        )
        self.thread.start()

    def _run(self) -> None:
        # The socket is used by this thread only; close() stops the loop.
        while self._running:
            if not self.socket.poll(timeout=100):
                continue
            frame = self.socket.recv(copy=False)
            self._submit(pickle.loads(frame.buffer))

    def close(self) -> None:
        self._running = False
        self.thread.join(timeout=5)
        self.socket.close(linger=0)
        self.ctx.term()
        if os.path.exists(self._ipc_path):
            os.unlink(self._ipc_path)


class EarlyLoadPeer:
    """K31_EARLY_LOAD_TP, ranks > 0: queue each load rank 0 forwards."""

    def __init__(self, pull, submit: Callable[[ReqMeta], None]) -> None:
        self.socket = pull
        self._submit = submit
        self._running = True
        self.thread = threading.Thread(
            target=self._run, daemon=True, name="MooncakeEarlyLoadPeer"
        )
        self.thread.start()

    def _run(self) -> None:
        while self._running:
            if not self.socket.poll(timeout=100):
                continue
            frame = self.socket.recv(copy=False)
            self._submit(pickle.loads(frame.buffer))

    def close(self) -> None:
        self._running = False
        self.thread.join(timeout=5)
        self.socket.close(linger=0)


class EarlyLoadClient:
    """Scheduler side of the early-load channel (see early_load_supported)."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        # The process-wide context: a dropped client then never terminates a
        # context of its own from the garbage collector.
        self.socket = zmq.Context.instance().socket(zmq.PUSH)  # type: ignore[attr-defined]
        self.socket.setsockopt(zmq.LINGER, 0)  # type: ignore[attr-defined]
        # Queue only on an established connection (set before connecting):
        # until the worker listens, send() fails and the load goes with the
        # step's metadata.
        self.socket.setsockopt(zmq.IMMEDIATE, 1)  # type: ignore[attr-defined]
        self.socket.connect(get_zmq_path_early_load(vllm_config))

    def send(self, req_meta: ReqMeta) -> bool:
        """Hand ``req_meta`` to the worker; False (nothing sent) when the
        worker is not connected or its queue is full."""
        try:
            self.socket.send(
                pickle.dumps(req_meta, protocol=pickle.HIGHEST_PROTOCOL),
                flags=zmq.NOBLOCK,  # type: ignore[attr-defined]
                copy=False,
            )
        except zmq.Again:  # type: ignore[attr-defined]
            return False
        return True

    def close(self) -> None:
        self.socket.close(linger=0)
