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
import itertools
import logging
import math
import os
import queue
import socket
import threading
import time
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from typing import Any, Literal, TypeVar, cast

import torch
import zmq

import vllm.envs as envs
from vllm.config import ModelConfig, VllmConfig
from vllm.config.utils import hash_config, hash_factors
from vllm.distributed import (
    get_dcp_group,
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.utils import (
    CircuitBreaker,
    draft_layer_names,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_engine_registry import (  # noqa: E501
    SharedMooncakeTransferEngine,
    get_shared_transfer_engine,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import rdma_utils
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (  # noqa: E501
    ExternalCachedBlockPool,
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (  # noqa: E501
    BlobBlockHashes,
    ChunkedTokenDatabase,
    MooncakeLookupResult,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    ReqMeta,
    TailKeyBoundary,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (  # noqa: E501
    ATTENTION_STORE_LAYOUTS,
    AttentionStoreLayout,
    KeyMetadata,
    LayerRangeObjects,
    MambaStoreLayout,
    PoolKey,
    RankLocalStoreLayout,
    StoreLayout,
    StoreShardId,
    TokenMajorStoreLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (  # noqa: E501
    LOOKUP_MSG,
    RESET_MSG,
    RESP_ERR,
    RESP_OK,
    decode_lookup_response,
    encode_lookup_response,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.selective_lease import (  # noqa: E501
    SelectiveLookupLease,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (
    MooncakeStoreService,
)
from vllm.distributed.mooncake_store import MooncakeStoreConfig, setup_mooncake_store
from vllm.distributed.utils import get_default_pp_partition, get_pp_indices
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_ip, make_zmq_socket
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    maybe_convert_block_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpec,
    KVCacheViews,
    MambaSpec,
    MLAAttentionSpec,
    group_kernel_blocks,
)

from . import layerwise as lw
from . import layerwise_plan as lp
from .metrics import MooncakeStoreConnectorStats

logger = init_logger(__name__)

MOONCAKE_NO_AVAILABLE_HANDLE = -200
_BoundaryRange = tuple[str, list[int], list[int], KeyMetadata, tuple[str, ...]]
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class _StoreGroupPlan:
    layer_specs: tuple[KVCacheSpec, ...]
    local_block_size: int
    logical_tp_size: int
    store_shard_count: int
    tp_rank: int
    layout_cls: type[StoreLayout]
    schema_fingerprint: str
    store_chunk_size: int | None = None


_STORE_SPEC_FAMILIES: dict[type[KVCacheSpec], Literal["attention", "mamba"]] = {
    AttentionSpec: "attention",
    MambaSpec: "mamba",
}


def _store_spec_family(spec: KVCacheSpec) -> Literal["attention", "mamba"] | None:
    for spec_cls in type(spec).__mro__:
        if family := _STORE_SPEC_FAMILIES.get(spec_cls):
            return family
    return None


def _is_mla_group(group: KVCacheGroup) -> bool:
    return bool(group.kv_cache_specs) and all(
        isinstance(spec, MLAAttentionSpec) for spec in group.kv_cache_specs.values()
    )


def _group_layer_specs(group: KVCacheGroup) -> tuple[KVCacheSpec, ...]:
    return tuple(group.kv_cache_specs[name] for name in group.layer_names)


def _decoder_layer_index(layer_name: str) -> int:
    """Decoder layer index of `layer_name`, e.g. 7 for LongCat-Flash's
    `model.layers.7.self_attn.1.attn`."""
    parts = layer_name.split(".")
    for part, index in zip(parts, parts[1:]):
        if part == "layers" and index.isdigit():
            return int(index)
    return extract_layer_index(layer_name)


def _layer_range_index(layer_ranges: Sequence[tuple[int, int]], layer: int) -> int:
    """Index of the range holding `layer`."""
    for index, (start, end) in enumerate(layer_ranges):
        if start <= layer < end:
            return index
    raise ValueError(f"Layer {layer} is not in the Store layer ranges {layer_ranges}")


def _group_range_objects(
    metadata: KeyMetadata,
    group: KVCacheGroup,
    layer_ranges: Sequence[tuple[int, int]],
    draft_layers: frozenset[str],
    range_namespace: Callable[[Sequence[KVCacheSpec]], str] | None = None,
) -> LayerRangeObjects:
    """One Store object per layer range holding some of the group's layers
    (none if the group has no layers on this stage).

    Draft layers belong to the last range. Within an object, layers are
    ordered by KV cache spec in order of first appearance, then in group
    order. `range_namespace` maps a range's layer specs to its namespace; by
    default every range uses `metadata`'s.
    """
    specs = group.kv_cache_specs
    last_range = len(layer_ranges) - 1
    range_layers: dict[int, dict[KVCacheSpec, list[str]]] = {}
    for name in group.layer_names:
        range_index = (
            last_range
            if last_range == 0 or name in draft_layers
            else _layer_range_index(layer_ranges, _decoder_layer_index(name))
        )
        spec_layers = range_layers.setdefault(range_index, {})
        spec_layers.setdefault(specs[name], []).append(name)
    range_metadata: list[KeyMetadata] = []
    layers: dict[str, tuple[int, int]] = {}
    for range_index in sorted(range_layers):
        names = list(itertools.chain.from_iterable(range_layers[range_index].values()))
        for name in names:
            layers[name] = (len(range_metadata), len(layers))
        range_metadata.append(
            replace(
                metadata,
                layer_range=layer_ranges[range_index],
                store_namespace=(
                    range_namespace([specs[name] for name in names])
                    if range_namespace is not None
                    else metadata.store_namespace
                ),
            )
        )
    return LayerRangeObjects(tuple(range_metadata), layers)


def _store_pp_partition(store_pp_size: object, num_layers: int) -> list[int]:
    """Layer count of each Store layer range: a PP size uses its default
    partition, a list gives the count of each range."""
    partition: list[int] = []
    if type(store_pp_size) is int and store_pp_size > 0:
        partition = get_default_pp_partition(num_layers, store_pp_size)
    elif isinstance(store_pp_size, list):
        partition = store_pp_size
    if not (
        all(type(count) is int and count > 0 for count in partition)
        and sum(partition) == num_layers
    ):
        raise ValueError(
            f"store_pp_size must be a PP size of at most {num_layers} or a list "
            f"of per-stage layer counts summing to {num_layers}, got "
            f"{store_pp_size!r}"
        )
    return partition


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


def resolve_store_chunk_size(extra_config: dict[str, Any]) -> int | None:
    """Resolve an explicitly shared Attention Store chunk size."""
    store_chunk_size = extra_config.get("store_chunk_size")
    return (
        store_chunk_size
        if type(store_chunk_size) is int and store_chunk_size > 0
        else None
    )


def _resolve_attention_store_chunk(
    group: KVCacheGroup,
    tp_size: int,
    replication_factor: int,
    requested_store_tp_size: int,
    hash_block_size: int,
    normalize_hybrid_chunks: bool,
    requested_store_chunk_size: int | None = None,
) -> tuple[tuple[AttentionSpec, ...], int, int, int] | None:
    if tp_size % replication_factor:
        return None
    layer_specs = _group_layer_specs(group)
    if not all(isinstance(spec, AttentionSpec) for spec in layer_specs):
        return None
    attention_specs = cast(tuple[AttentionSpec, ...], layer_specs)
    logical_tp_size = tp_size // replication_factor
    store_shard_count = AttentionStoreLayout.resolve_store_shard_count(
        attention_specs, logical_tp_size, requested_store_tp_size
    )
    if store_shard_count is None:
        return None
    store_chunk_size = AttentionStoreLayout.resolve_store_chunk_size(
        attention_specs,
        requested_store_chunk_size=(
            requested_store_chunk_size
            if requested_store_chunk_size is not None
            else hash_block_size
            if normalize_hybrid_chunks
            else None
        ),
    )
    if store_chunk_size is None or store_chunk_size % hash_block_size:
        return None
    return attention_specs, logical_tp_size, store_shard_count, store_chunk_size


def _rotate_list(values: list[_T], offset: int) -> list[_T]:
    return values[offset:] + values[:offset]


def _replicate_config_supports_group_ids(
    replicate_config_cls: type[Any],
    replicate_config: Any,
) -> bool:
    if hasattr(replicate_config_cls, "group_ids"):
        return True
    return hasattr(replicate_config, "group_ids")


def _resolve_cache_prefix(vllm_config: VllmConfig) -> str:
    """Return the configured cache_prefix, deriving one for "auto".

    "auto" namespaces keys by build and model identity, so a new image or
    model revision does not read KV written by a different deployment.
    Ranks and Store payload format are already part of the key.
    """
    assert vllm_config.kv_transfer_config is not None
    extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
    prefix = str(extra_config.get("cache_prefix", ""))
    if prefix != "auto":
        return prefix
    # Default dev identities do not change with the code, so reject them.
    image_tag = envs.VLLM_IMAGE_TAG.strip()
    build_commit = envs.VLLM_BUILD_COMMIT.strip()
    build = (image_tag if image_tag != "local/vllm-openai:dev" else "") or (
        build_commit if build_commit != "unknown" else ""
    )
    if not build:
        raise ValueError(
            "MooncakeStore cache_prefix='auto' requires VLLM_IMAGE_TAG or "
            "VLLM_BUILD_COMMIT to identify the deployed code."
        )
    model_config = vllm_config.model_config
    prefix = "auto-" + hash_factors(
        {
            "build": build,
            "model": hash_config(model_config),
            "hf_commit": getattr(model_config.hf_config, "_commit_hash", None),
            "cache": hash_config(vllm_config.cache_config),
        }
    )
    logger.info("MooncakeStore resolved cache_prefix: %s", prefix)
    return prefix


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

    `addrs[i]` / `sizes[i]` are scatter-gather lists (K/V or multi-layer
    segments) for key `i`. `usable_budget_bytes` caps a multi-key batch;
    `raw_budget_bytes` is the hard per-key cap.

    Returns `(batches, oversize_key)`. Aborts with `([], key)` if any
    single key exceeds `raw_budget_bytes`; otherwise `oversize_key` is
    `None`.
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
        lw.record_safely(
            self._record_operation_cb,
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
        store_service: MooncakeStoreService,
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
        group_put_writer_indices: Sequence[int] | None = None,
    ):
        super().__init__(
            store_service.store,
            token_databases,
            block_size,
            tp_rank,
            ready_event,
            name="KVCacheStoreSendingThread",
            record_operation=record_operation,
            request_queue=store_service.save_queue,
        )
        self.store_service = store_service
        # Only ranks with identical group bytes may stripe PUTs (e.g., MLA).
        self.group_put_steps = group_put_steps
        self.group_put_writer_indices = (
            list(group_put_writer_indices)
            if group_put_writer_indices is not None
            else [tp_rank] * len(token_databases)
        )
        self.coord = coord
        self.kv_role = kv_role
        self.group_participates = (
            list(group_participates)
            if group_participates is not None
            else [True] * len(token_databases)
        )
        # req_id -> ids of its store jobs that are still queued or running.
        # Keying by store_job_id, which never repeats for the engine's lifetime,
        # rather than counting jobs per request id makes the ledger immune to id
        # reuse across preemption: a job left over from a retired generation is
        # missing from the set its resumed generation builds, so it can no longer
        # retire that generation, rewind its resume offset, or mark it skipped.
        self.stored_requests: dict[str, set[int]] = {}
        self._save_deps: dict[int, lw.WriteStep | tuple[Future[bool], ...]] = {}
        self._sender_wake = threading.Event()
        self._open_keys: set[str] = set()
        self._reserved_bytes = 0
        self._byte_waiters: list[int] = []
        self._closing = False
        self._session_error: lw.SessionStateError | None = None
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

        # Per-request high-water mark of complete hybrid checkpoints.
        self._saved_offset: dict[str, int] = {}
        # Retained only after a failed store so retry events can recover the
        # token suffix without full snapshots on the normal path.
        self._retry_token_ids: dict[str, tuple[int, list[int]]] = {}

    def _put_stride_and_phase(self, group_id: int) -> tuple[int, int]:
        stride = self.group_put_steps[group_id]
        phase = (self.group_put_writer_indices[group_id] + group_id) % stride
        return stride, phase

    def add_request(
        self,
        request: ReqMeta,
        write_step: lw.WriteStep | None = None,
        *,
        gates: tuple[Future[bool], ...] = (),
    ) -> None:
        # Register before enqueueing so a job is never picked up unledgered.
        assert request.store_job_id is not None
        with self.done_task_lock:
            if self._closing:
                raise RuntimeError("Mooncake sender is closing")
            if self._session_error is not None:
                raise self._session_error
            if write_step is not None:
                write_step.bind_sender(self._sender_wake)
            request.layerwise_save = write_step is not None
            if write_step or gates:
                self._save_deps[request.store_job_id] = write_step or gates
            self.stored_requests.setdefault(request.req_id, set()).add(
                request.store_job_id
            )
            # The unbounded queue insertion and stop_admission must serialize.
            super().add_request(request)
        if write_step is not None:
            self._sender_wake.set()

    def stop_admission(self) -> None:
        with self.done_task_lock:
            self._closing = True

    def is_live_store_job(self, req_meta: ReqMeta) -> bool:
        with self.done_task_lock:
            return (
                self._session_error is None
                and req_meta.store_job_id
                in self.stored_requests.get(req_meta.req_id, ())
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
            if self._session_error is not None:
                raise self._session_error
            completed = self._completed_saves
            self._completed_saves = {}
        return completed

    def _record_saved_offset(self, req_meta: ReqMeta, offset: int) -> None:
        # Guard on job liveness so neither a concurrent finish/preempt pop nor a
        # stale job's offset is written back over the live generation's.
        with self.done_task_lock:
            if req_meta.store_job_id in self.stored_requests.get(req_meta.req_id, ()):
                self._saved_offset[req_meta.req_id] = max(
                    self._saved_offset.get(req_meta.req_id, 0), offset
                )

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
        self, req_meta: ReqMeta, owners: list[tuple[str, ...]] | None = None
    ) -> list[tuple[str, list[int], list[int], KeyMetadata]]:
        """Build Store chunks from scheduler-resolved, pinned blocks.

        Attention pages may contain several chunks. Mamba entries retain the
        exact handed-off state block under its checkpoint hash.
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
            assert num_tokens % hash_block_size == 0, (
                f"Boundary put at {num_tokens} tokens is not a multiple of the "
                f"hash block size {hash_block_size}"
            )
            hash_idx = num_tokens // hash_block_size - 1
            if hash_idx >= len(req_meta.block_hashes):
                continue
            db = self.token_databases[group_id]
            # Distribute across ranks by the same rule as normal chunks.
            put_step, put_step_rank = self._put_stride_and_phase(group_id)
            shard_ids = db.store_layout.local_shard_ids
            block_size = db.store_layout.block_size
            block_start = (cdiv(num_tokens, block_size) - 1) * block_size
            for start in range(block_start, num_tokens, db.chunk_size):
                if start // db.chunk_size % put_step != put_step_rank:
                    continue
                end = min(start + db.chunk_size, num_tokens)
                key_hash = req_meta.block_hashes[end // hash_block_size - 1]
                addrs, sizes, _ = db.store_layout.prepare_values(
                    [(start - block_start, end - block_start)] * len(shard_ids),
                    [block_id],
                    shard_ids,
                )
                for shard_id, addr, size in zip(shard_ids, addrs, sizes, strict=True):
                    if owners is not None:
                        owners.append(_store_owners(db, shard_id))
                    puts.append(
                        (
                            db.store_layout.key_for(shard_id, key_hash),
                            addr,
                            size,
                            db.metadata,
                        )
                    )
        return puts

    def _check_keys_exist(self, req_id: str, keys: list[str]) -> list[int] | None:
        start = time.perf_counter()
        try:
            results = self.store_service.check_save_exists(keys)
        except Exception as e:
            self._record_operation(
                "save_exists",
                start,
                len(keys),
                status="error",
                num_failed_keys=len(keys),
            )
            logger.warning(
                "Mooncake existence check failed for request %s: %s", req_id, e
            )
            return None

        failed = [result for result in results if result < 0]
        status = "ok"
        if failed:
            status = "error" if len(failed) == len(keys) else "partial_failure"
        self._record_operation(
            "save_exists", start, len(keys), status=status, num_failed_keys=len(failed)
        )
        if failed:
            logger.warning(
                "Mooncake existence check failed for request %s: "
                "%d/%d keys failed (codes=%s)",
                req_id,
                len(failed),
                len(keys),
                set(failed),
            )
            return None
        return results

    def _maybe_offload_boundary_states(
        self, req_meta: ReqMeta, pending: list[_BoundaryRange] | None = None
    ) -> bool:
        """Persist this job's boundary puts, deduped against the store.

        These are every mamba key the connector writes (`store_mask` excludes
        mamba groups from the positional normal save) plus the other groups'
        partial-tail blocks in the normal save's lcm gap.

        Returns:
            True when no put is needed or every put succeeds, False otherwise.

        """
        if not req_meta.boundary_puts or not req_meta.block_hashes:
            return True
        owners: list[tuple[str, ...]] = []
        puts = self._boundary_puts(req_meta, owners if pending is not None else None)

        if not puts:
            return True
        if pending is not None:
            # Deduplicate after any conflicting sender has published or revoked.
            pending.extend((*r, o) for r, o in zip(puts, owners, strict=True))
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
        exists = self._check_keys_exist(req_meta.req_id, keys)
        if exists is None:
            return False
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
            res = self.store_service.put(keys, addrs, sizes, self.replicate_config)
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

    # Bound additional in-flight work. One large job may run alone.
    _MAX_SEND_JOBS = 8
    _MAX_PENDING_BYTES = 256 << 20

    def _handle_request(self, req_meta: ReqMeta) -> None:
        """Single SDK owner. Park blocked jobs and keep unrelated jobs moving."""
        jobs = []
        bulk: ReqMeta | None = req_meta
        if req_meta.layerwise_save:
            jobs.append((req_meta, self._store_job(req_meta)))
            bulk = None
        while jobs:
            self._sender_wake.clear()
            while bulk is None and len(jobs) < self._MAX_SEND_JOBS:
                try:
                    req = self.request_queue.get_nowait()
                except queue.Empty:
                    break
                if req is None:
                    self.request_queue.task_done()
                    continue
                if not req.layerwise_save:
                    bulk = req
                    break
                jobs.append((req, self._store_job(req)))

            pending = []
            busy: set[str] = set()
            progress = False
            for req, job in jobs:
                if req.req_id not in busy:
                    try:
                        advanced = next(job)
                    except StopIteration:
                        progress = True
                        continue
                    except Exception:
                        logger.exception("Store job %s failed", req.store_job_id)
                        progress = True
                        continue
                    progress |= advanced
                    busy.add(req.req_id)
                pending.append((req, job))
            jobs = pending
            if jobs and not progress:
                # CUDA event completion has no Python notifier.
                self._sender_wake.wait(0.001)

        if bulk is not None:
            for _ in self._store_job(bulk):
                pass

    def _store_job(self, req_meta: ReqMeta) -> Generator[bool, None, None]:
        owned: list[str] = []
        reserved = 0
        # The single `finally` is the only way out, so the scheduler releases
        # this job's GPU block references however the job ends.
        save_completed = False
        available_token_len = 0
        checkpoint_len = 0
        req_id = req_meta.req_id
        event_token_ids = req_meta.token_ids
        token_ids_start = req_meta.token_ids_start
        try:
            assert req_meta.store_job_id is not None
            deps = None
            if self._save_deps:
                with self.done_task_lock:
                    deps = self._save_deps.pop(req_meta.store_job_id, None)
            write_step = deps if isinstance(deps, lw.WriteStep) else None
            if req_meta.layerwise_save != (write_step is not None):
                raise RuntimeError("Inconsistent Store job dependency")
            if isinstance(deps, tuple):
                try:
                    lw.require_approval(deps)
                except Exception:
                    logger.warning("Discarding unverified Bulk save", exc_info=True)
                    return
            lcm_block_size = self.coord.lcm_block_size
            available_token_len = req_meta.token_len_chunk
            checkpoint_len = available_token_len // lcm_block_size * lcm_block_size
            block_ids_per_group = req_meta.block_ids
            current_event = req_meta.current_event

            if not self.is_live_store_job(req_meta):
                return

            if self.enable_kv_event:
                retry_token_ids = self._get_retry_token_ids(req_meta)
                if retry_token_ids is not None and event_token_ids is not None:
                    retry_start, retry_ids = retry_token_ids
                    if retry_start <= token_ids_start <= retry_start + len(retry_ids):
                        event_token_ids = (
                            retry_ids[: token_ids_start - retry_start] + event_token_ids
                        )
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
            pending: list[_BoundaryRange] = []
            if not self._maybe_offload_boundary_states(
                req_meta, pending if write_step is not None else None
            ):
                return

            save_start = max(req_meta.store_floor, self._saved_offset.get(req_id, 0))
            if checkpoint_len <= save_start and not pending:
                return

            # Within each lcm region only per-spec relevant chunks are loaded
            # (e.g., SWA or linear attn), so mask out irrelevant chunks
            replay_boundary = req_meta.prefill_end_tokens
            if (
                self.kv_role == "kv_consumer"
                and replay_boundary is not None
                and checkpoint_len > replay_boundary
            ):
                replay_boundary = checkpoint_len + 1
            # Successful saves advance by complete scheduler-aligned intervals.
            store_masks = (
                self.coord.store_mask(
                    checkpoint_len, save_start, num_prompt_tokens=replay_boundary
                )
                if checkpoint_len > save_start
                else None
            )

            starts: list[int] = []
            ends: list[int] = []
            keys: list[str] = []
            event_specs: list[tuple[int, int, int, BlockHash]] | None = (
                [] if self.enable_kv_event else None
            )
            group_indices: list[int] = []
            store_shard_ids: list[StoreShardId] = []
            missing_source_blocks = False
            for g_idx, db in enumerate(self.token_databases):
                if store_masks is None:
                    break
                if not self.group_participates[g_idx]:
                    continue
                # Rotate the stride phase per group to balance load across ranks.
                put_step, put_step_rank = self._put_stride_and_phase(g_idx)
                store_mask = store_masks[g_idx]
                group_blocks = block_ids_per_group[g_idx]
                for start, end, block_hash in db.process_tokens(
                    checkpoint_len,
                    req_meta.block_hashes,
                    mask_num=save_start,
                    put_step=put_step,
                    put_step_rank=put_step_rank,
                ):
                    block_idx = start // db.store_layout.block_size
                    if store_mask is not None:
                        mask_idx = block_idx - cdiv(
                            save_start, db.store_layout.block_size
                        )
                        if (
                            not 0 <= mask_idx < len(store_mask)
                            or not store_mask[mask_idx]
                        ):
                            continue
                    if block_idx >= len(group_blocks) or (
                        group_blocks[block_idx] == NULL_BLOCK_ID
                    ):
                        missing_source_blocks = True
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

            if not keys and not pending:
                save_completed = not missing_source_blocks
                return

            lookup = keys + [row[0] for row in pending] if pending else keys
            if write_step is not None:
                while not self._open_keys.isdisjoint(lookup):
                    if not self.is_live_store_job(req_meta):
                        return
                    yield False

            # One existence check for positional and boundary objects.
            exists_states = self._check_keys_exist(req_id, lookup)
            if exists_states is None:
                return
            if pending:
                tail = exists_states[len(keys) :]
                pending = [
                    r for r, flag in zip(pending, tail, strict=True) if flag != 1
                ]
                exists_states = exists_states[: len(keys)]
            missing_indices = [
                i for i, exists in enumerate(exists_states) if exists != 1
            ]

            if not missing_indices and not pending:
                save_completed = not missing_source_blocks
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
                    block_ids_per_group[g_idx],
                    shards_per_group[g_idx],
                )
                addrs.extend(group_addrs)
                sizes.extend(group_sizes)

            # Appending leaves positional KV-event indices unchanged.
            for key, ptrs, lengths, metadata, _ in pending:
                keys.append(key)
                addrs.append(ptrs)
                sizes.append(lengths)
                if group_ids is not None:
                    suffix = key.rsplit("@", 1)[-1]
                    group_ids.append(_make_mooncake_group_id(metadata, suffix))
            batch_bytes = _sum_batch_bytes(sizes)
            if write_step is not None:
                # No yield between checking key ownership and claiming all keys.
                owned = keys.copy()
                self._open_keys.update(owned)
                # FIFO for byte reservations only. An oversized job must see
                # an empty budget before new small jobs can refill it.
                job_id = req_meta.store_job_id
                self._byte_waiters.append(job_id)
                try:
                    while True:
                        if write_step.sealed.cancelled() or not self.is_live_store_job(
                            req_meta
                        ):
                            return
                        free = self._MAX_PENDING_BYTES - self._reserved_bytes
                        fits = not self._reserved_bytes or batch_bytes <= free
                        if self._byte_waiters[0] == job_id and fits:
                            break
                        yield False
                finally:
                    self._byte_waiters.remove(job_id)
                reserved = batch_bytes
                self._reserved_bytes += reserved
                query = getattr(current_event, "query", None)
                while query is not None and not query():
                    if not self.is_live_store_job(req_meta):
                        return
                    yield False
            if current_event is not None:
                current_event.synchronize()

            if group_ids is not None:
                assert len(group_ids) == len(keys)
                self.replicate_config.group_ids = group_ids

            failed_indices: set[int] = set()
            failed_codes: set[int] = set()
            put_had_exception = False
            operation = "save_put" if write_step is None else "save_session"
            put_start = time.perf_counter()
            try:
                if write_step is None:
                    res = self.store_service.put(
                        keys, addrs, sizes, self.replicate_config
                    )
                else:
                    shards = zip(group_indices, store_shard_ids, strict=True)
                    dbs = self.token_databases
                    owners = [_store_owners(dbs[g], shard) for g, shard in shards]
                    owners.extend(row[-1] for row in pending)
                    res = yield from write_step.iter_put(
                        self.store,
                        lw.Plan.split(keys, addrs, sizes, owners),
                        self.replicate_config,
                        lambda: self.is_live_store_job(req_meta),
                        record=self._record_operation,
                    )
            except Exception as e:
                if isinstance(e, lw.SessionStateError):
                    # Refuse all subsequent completions before the scheduler
                    # can drop the block references for this job.
                    with self.done_task_lock:
                        self._session_error = e
                if isinstance(e, lw.PutStartError):
                    failed_codes = set(e.codes) - {0}
                    logger.warning(
                        "PUT reservation rejected, dropping %d keys (codes=%s)",
                        len(keys),
                        failed_codes,
                    )
                else:
                    logger.error("Failed to put key %s, error: %s", keys, e)
                self._record_operation(
                    operation,
                    put_start,
                    len(keys),
                    num_bytes=batch_bytes,
                    status="error",
                    num_failed_keys=len(keys),
                )
                put_had_exception = True
                failed_indices = set(range(len(keys)))
            else:
                failed_indices = {i for i, value in enumerate(res) if value < 0}
                self._record_operation(
                    operation,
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

            if (
                not put_had_exception
                and not failed_indices
                and not missing_source_blocks
            ):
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
                        and end + req_meta.num_hash_lookahead_tokens <= token_ids_end
                        else []
                    )
                    lookahead_token_ids = None
                    if (
                        token_ids
                        and req_meta.num_hash_lookahead_tokens
                        and event_token_ids is not None
                    ):
                        offset = end - token_ids_start
                        lookahead_token_ids = [
                            event_token_ids[
                                offset : offset + req_meta.num_hash_lookahead_tokens
                            ]
                        ]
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
                            lookahead_token_ids=lookahead_token_ids,
                            block_size=db.chunk_size,
                            lora_id=None,
                            medium="cpu",
                            lora_name=None,
                            group_idx=g_idx,
                        )
                    )

            if self.enable_kv_event and stored_events:
                self.update_kv_event(stored_events)
        finally:
            if owned:
                self._open_keys.difference_update(owned)
                self._reserved_bytes -= reserved
            if save_completed:
                self._record_saved_offset(req_meta, checkpoint_len)
            if self.enable_kv_event and available_token_len:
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

    def __init__(
        self,
        store_service: MooncakeStoreService,
        coord: MooncakeStoreCoordinator,
        token_databases: list[ChunkedTokenDatabase],
        block_size: int,
        tp_rank: int,
        ready_event: threading.Event,
        disk_offload_buffer_budget_bytes: int | None = None,
        record_operation: Callable[..., None] | None = None,
        group_participates: Sequence[bool] | None = None,
        is_hma_required: bool = False,
    ):
        super().__init__(
            store_service.store,
            token_databases,
            block_size,
            tp_rank,
            ready_event,
            name="KVCacheStoreRecvingThread",
            record_operation=record_operation,
            request_queue=store_service.load_queue,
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
        self.disk_offload_buffer_budget_bytes = disk_offload_buffer_budget_bytes
        self.usable_disk_offload_buffer_budget_bytes = (
            None
            if disk_offload_buffer_budget_bytes is None
            else _get_usable_disk_offload_buffer_budget_bytes(
                disk_offload_buffer_budget_bytes
            )
        )
        self.coord = coord
        self.store_service = store_service

    def _add_load_error_block_ids(self, block_ids: list[int]) -> None:
        with self._invalid_block_ids_lock:
            self._invalid_block_ids.update(block_ids)

    def set_failed_request(self, req_id: str):
        with self.done_task_lock:
            self._failed_requests.add(req_id)

    def get_and_clear_failed_requests(self) -> set[str]:
        with self.done_task_lock:
            failed = self._failed_requests.copy()
            self._failed_requests.clear()
        return failed

    def _report_load_error(self, req_id: str, block_ids: list[int]) -> None:
        # Request-level failure survives cross-rank aggregation until every
        # transfer is drained, including layouts with globally unique block IDs.
        self.set_failed_request(req_id)
        if not self._is_hma_required:
            self._add_load_error_block_ids(block_ids)

    def get_and_clear_block_ids_with_load_errors(self) -> set[int]:
        with self._invalid_block_ids_lock:
            invalid_block_ids = self._invalid_block_ids.copy()
            self._invalid_block_ids.clear()
        return invalid_block_ids

    def _handle_request(self, req_meta: ReqMeta):
        try:
            self._load_request(req_meta)
        except Exception:
            self._report_load_error(
                req_meta.req_id,
                [
                    bid
                    for group in req_meta.block_ids
                    for bid in group
                    if bid != NULL_BLOCK_ID
                ],
            )
            logger.exception("Mooncake load failed for request %s", req_meta.req_id)
        finally:
            self.set_finished_request(req_meta.req_id)
            self.request_queue.task_done()

    def prepare_layer_load(self, req_meta: ReqMeta) -> lw.Plan:
        owners: list[tuple[str, ...]] = []
        keys, addrs, sizes, _ = self._prepare_load(req_meta, owners)
        if not keys:
            # No local shard may participate in this particular prefix.
            if any(self.group_participates):
                raise RuntimeError("No Store keys for the matched prefix")
            return lw.Plan([], [], {})
        # Keep the rank rotation of Bulk; move every aligned column together.
        rotation = self.tp_rank % len(keys)
        return lw.Plan.split(
            _rotate_list(keys, rotation),
            _rotate_list(addrs, rotation),
            _rotate_list(sizes, rotation),
            _rotate_list(owners, rotation),
        )

    def _prepare_load(
        self,
        req_meta: ReqMeta,
        owners: list[tuple[str, ...]] | None = None,
    ) -> tuple[list[str], list[list[int]], list[list[int]], list[int]]:
        token_len = req_meta.load_spec.token_len  # type: ignore[union-attr]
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
        for g_idx, db in enumerate(self.token_databases):
            if not self.group_participates[g_idx]:
                continue
            mask = load_mask_per_group[g_idx]
            chunks: list[tuple[int, int]] = []
            store_shard_ids: list[StoreShardId] = []
            for start, end, block_hash in db.process_tokens(
                token_len,
                req_meta.block_hashes,
                mask_num,
            ):
                block_index = start // db.store_layout.block_size
                if block_index >= len(mask) or not mask[block_index]:
                    continue
                boundary_tokens = (
                    tail_key_boundaries.get(g_idx) if end == token_len else None
                )
                if boundary_tokens is not None:
                    block_hash = req_meta.block_hashes[
                        boundary_tokens // db.hash_block_size - 1
                    ]
                for store_shard_id in db.store_layout.local_shard_ids:
                    key_list.append(db.store_layout.key_for(store_shard_id, block_hash))
                    chunks.append((start, end))
                    store_shard_ids.append(store_shard_id)
            # Validate each participating group before grouping its state ranges.
            if (
                owners is not None
                and not chunks
                and g_idx in self.coord.mamba_group_ids
            ):
                raise RuntimeError("Missing checkpoint ranges before pre-copy")
            g_addrs, g_sizes, g_block_ids = db.store_layout.prepare_values(
                chunks,
                req_meta.block_ids[g_idx],
                store_shard_ids,
            )
            addr_list.extend(g_addrs)
            size_list.extend(g_sizes)
            block_id_list.extend(g_block_ids)
            if owners is not None:
                if NULL_BLOCK_ID in g_block_ids:
                    raise RuntimeError("Refusing a layerwise GET into a null block")
                owners.extend(_store_owners(db, shard) for shard in store_shard_ids)
        return key_list, addr_list, size_list, block_id_list

    def _load_request(self, req_meta: ReqMeta):
        req_id = req_meta.req_id
        key_list, addr_list, size_list, block_id_list = self._prepare_load(req_meta)
        if not key_list:
            return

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
        batch_bytes = 0
        load_get_start = time.perf_counter()
        try:
            remaining_blocks = list(block_id_list_c)
            for (
                batch_keys,
                batch_addrs,
                batch_sizes,
                batch_block_ids,
            ) in load_batches:
                current_batch_keys = batch_keys
                batch_bytes = _sum_batch_bytes(batch_sizes)
                tiers_by_key: dict[str, str] | None = None
                if envs.VLLM_MOONCAKE_STORE_TIER_LOG:
                    tiers_by_key = _get_replica_tiers_by_key(self.store, batch_keys)
                # Reset so the recorded RPC duration excludes tier lookup.
                load_get_start = time.perf_counter()
                res = self.store_service.get(batch_keys, batch_addrs, batch_sizes)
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
                    self._report_load_error(
                        req_id,
                        [block_id for _, _, block_id in failed]
                        + remaining_blocks[len(batch_block_ids) :],
                    )
                    logger.warning(
                        "Failed to get %d Mooncake keys from sub-batch "
                        "(batch_keys=%d, first_failures=%s)",
                        len(failed),
                        len(batch_keys),
                        [(key, value) for key, value, _ in failed[:3]],
                    )
                    break
                remaining_blocks = remaining_blocks[len(batch_block_ids) :]
        except Exception as e:
            self._report_load_error(req_id, remaining_blocks)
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


# ============================================================
# Store Worker
# ============================================================


def _reused_transfer_engine() -> SharedMooncakeTransferEngine:
    """Return the PD TransferEngine this store client should attach to."""
    shared = get_shared_transfer_engine()
    if shared is None:
        raise RuntimeError(
            "reuse_pd_transfer_engine is set, but this process has no "
            "MooncakeConnector TransferEngine. List MooncakeConnector before "
            "MooncakeStoreConnector in MultiConnector."
        )
    return shared


def _component_views(
    components: Sequence[torch.Tensor], num_blocks: int
) -> list[torch.Tensor]:
    """Keep gaps between kernel blocks out of a component's payload."""
    views: list[torch.Tensor] = []
    for component in components:
        if not component.numel():
            continue
        if component.shape[0] != num_blocks and not component.is_contiguous():
            # Another component can occupy the gaps between kernel blocks.
            views.extend(group_kernel_blocks(component, num_blocks).unbind(1))
        else:
            views.append(component)
    if not views:
        raise ValueError("Expected at least one non-empty KV cache component")
    return views


def _store_owners(db: ChunkedTokenDatabase, shard: StoreShardId) -> tuple[str, ...]:
    layout = db.store_layout
    assert isinstance(layout, RankLocalStoreLayout) and layout.layer_owners is not None
    return layout.segment_layers[shard]


def _scrub_ranges(row: lw.Ranges) -> None:
    # Only for completed per-key failures. Never race an outstanding DMA.
    from cuda.bindings import runtime

    stream = torch.cuda.current_stream().cuda_stream
    for ptrs, sizes in zip(row.addresses, row.sizes, strict=True):
        for ptr, size in zip(ptrs, sizes, strict=True):
            status = runtime.cudaMemsetAsync(ptr, 0, size, stream)[0]
            if status != runtime.cudaError_t.cudaSuccess:
                raise RuntimeError("Failed to initialize short GET destination")


def _producer_event() -> torch.Event:
    event = torch.Event()
    event.record()
    return event


@dataclass(slots=True)
class _TransferStep:
    """One forward, including any state loads before metadata binding."""

    meta: MooncakeStoreConnectorMetadata
    loads: list[ReqMeta]
    pending_index: set[str]
    bound: bool = False
    gate_id: int | None = None
    read: lw.ReadStep | None = None
    write: lw.WriteStep | None = None


class MooncakeStoreWorker:
    """Worker-side component for MooncakeStoreConnector."""

    # Bare workers built with __new__ in tests read this default.
    _reuse_pd_transfer_engine: bool = False
    layerwise = lw.LayerwiseConfig(False, False)
    _index_first: frozenset[str] = frozenset()
    _closing = False
    _breakable = _bounded_replay = False
    _step: _TransferStep | None = None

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
        # Resolve before connecting so a missing build identity fails fast.
        cache_prefix = _resolve_cache_prefix(vllm_config)
        try:
            from mooncake.store import (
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
        self.pp_size = parallel_config.pipeline_parallel_size

        self.pcp_size = get_pcp_group().world_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        # Workers are laid out as PP x PCP x TP, TP innermost.
        self.pp_rank = (
            parallel_config.rank // (self.tp_size * self.pcp_size)
        ) % self.pp_size
        self.dcp_size = get_dcp_group().world_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_size > 1 else 0
        # Writer copies follow TP x PCP chunk order, not DCP rank order.
        self._tp_pcp_rank = self.tp_rank * self.pcp_size + self.pcp_rank
        self.cp_kv_cache_interleave_size = parallel_config.cp_kv_cache_interleave_size

        assert vllm_config.kv_transfer_config is not None
        kv_role = vllm_config.kv_transfer_config.kv_role
        assert kv_role is not None
        self.kv_role = kv_role
        extra_config = lw.LayerwiseConfig.normalized(
            vllm_config.kv_transfer_config.kv_connector_extra_config
        )
        self.save_decode_cache = extra_config.get("save_decode_cache", False)
        self.can_put = (
            self.kv_role in ("kv_producer", "kv_both") or self.save_decode_cache
        )
        self.layerwise = lw.LayerwiseConfig.parse(extra_config, self.kv_role)
        self.load_async = self.layerwise.load_async(extra_config)
        self._reader: ThreadPoolExecutor | None = None
        self.capability: lp.Capability | None = None
        self._gates: dict[int, Future[bool]] = {}
        self._votes: dict[int, dict[int, bool]] = {}
        self._failed_sync: set[str] = set()
        self._unsafe_io = False
        self._close_lock = threading.Lock()
        self._bounded_replay = self.layerwise.get and any(
            g.prefix_replay_tokens for g in kv_cache_config.kv_cache_groups
        )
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
        self.num_layers = model_config.get_num_layers(parallel_config)

        self.num_kv_head = model_config.get_total_num_kv_heads()

        # Initialize MooncakeDistributedStore. reuse_pd_transfer_engine attaches
        # this client to the MooncakeConnector TransferEngine in this process
        # instead of creating a second one inside setup().
        store_config = MooncakeStoreConfig.load_from_config()
        # Validate and create the custom memory pool before initializing the
        # store so failures cannot leak a partially initialized store handle.
        self._mem_pool = self._create_mem_pool(extra_config, model_config)
        self._reuse_pd_transfer_engine = (
            extra_config.get("reuse_pd_transfer_engine") is True
        )
        self.store = MooncakeDistributedStore()
        self._setup_store(store_config)
        self.store_service = MooncakeStoreService(self.store)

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
        if preferred_segment is not None:
            self.store_replicate_config.preferred_segment = preferred_segment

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
        # Device KV regions (addr -> len) registered with the store.
        self._device_regions: dict[int, int] = {}
        # Device regions unregistered for sleep and not yet registered again.
        self._released_regions: set[int] = set()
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

        if (
            self.save_decode_cache
            and kv_cache_config.has_mamba_layers
            and kv_cache_config.prefix_cache_retention_interval == 0
        ):
            kv_cache_config.prefix_cache_retention_interval = None
        self.coord = MooncakeStoreCoordinator.from_kv_cache_config(
            kv_cache_config, vllm_config, self.block_size, self.hash_block_size
        )
        self._kv_cache_groups = self.coord.kv_cache_groups
        self._group_tp_replication_factors = (
            self._compute_group_tp_replication_factors()
        )
        self.store_tp_size, rank_local_format, store_group_plans = (
            self._select_store_layout(extra_config)
        )
        num_layers = model_config.get_total_num_hidden_layers()
        stages = [
            get_pp_indices(num_layers, rank, self.pp_size)
            for rank in range(self.pp_size)
        ]
        store_layer_ranges = self._resolve_store_layer_ranges(
            extra_config, num_layers, stages, store_group_plans
        )
        metadata = KeyMetadata(
            model_name=model_config.model.rstrip("/").split("/")[-1],
            tp_rank=self.tp_rank,
            pcp_rank=self.pcp_rank,
            dcp_rank=self.dcp_rank,
            layer_range=stages[self.pp_rank],
            cache_prefix=cache_prefix,
            store_namespace=(
                self._store_namespace(rank_local_format) if rank_local_format else ""
            ),
        )
        self.token_dbs = self._build_token_databases(
            metadata,
            store_group_plans,
            store_layer_ranges,
            draft_layer_names(vllm_config),
        )
        if store_layer_ranges is not None:
            # Every object costs a Store operation per save, load and lookup.
            logger.info(
                "Mooncake store writes %d objects per block on this rank for "
                "layer ranges %s (store_pp_size=%s)",
                sum(len(db.store_layout.local_shard_ids) for db in self.token_dbs),
                store_layer_ranges,
                extra_config.get("store_pp_size"),
            )
        if self.layerwise.enabled:
            self._init_layerwise(vllm_config)
        self._init_lookup_key_prefixes()
        if envs.VLLM_MOONCAKE_STORE_SELECTIVE_LEASE:
            self._selective_lease = SelectiveLookupLease(
                self.store,
                self.token_dbs,
                self._kv_cache_groups,
                self._lookup_key_prefixes,
                self._record_kv_connector_operation,
            )

    def _init_layerwise(self, config: VllmConfig) -> None:
        self.layerwise.check_sdk(self.store, can_put=self.can_put)
        if (
            not torch.cuda.is_available()
            or torch.version.hip is not None
            or self.disk_offload_buffer_budget_bytes is not None
            or self.save_decode_cache
            or self._reuse_pd_transfer_engine
            or envs.VLLM_MOONCAKE_STORE_SELECTIVE_LEASE
        ):
            raise ValueError(
                "Layerwise Store requires NVIDIA GPU, independent "
                "memory Store, prefill-only saves and no selective lease"
            )
        lp.check_outer_attention(config.model_config.architecture, self.tp_size)
        names: set[str] = set()
        states: set[str] = set()
        layouts = []
        for group, db in zip(self._kv_cache_groups, self.token_dbs, strict=True):
            layout = db.store_layout
            if group.host_resident or not isinstance(layout, RankLocalStoreLayout):
                raise ValueError("Layerwise Store requires rank-local GPU caches")
            names.update(group.layer_names)
            specs = group.kv_cache_specs.items()
            states.update(n for n, spec in specs if isinstance(spec, MambaSpec))
            layouts.append(layout)

        cache, graph = config.cache_config, config.compilation_config
        if cache.kv_sharing_fast_prefill or graph.cudagraph_mode.has_full_cudagraphs():
            raise ValueError("Layerwise requires all source callbacks, no FULL graph")
        if states and (cache.use_replayssm or not cache.enable_prefix_caching):
            raise ValueError("Checkpoints require prefix caching without ReplaySSM")
        mode = lp.execution_mode(graph)
        self._plan = plan = lp.from_context(
            names,
            graph.static_forward_context,
            _decoder_layer_index,
            mode != "native",
            state_names=frozenset(states),
        )
        for layout in layouts:
            layout.layer_owners = plan.owners
        extra = config.additional_config
        backend = extra.get("decode_backend") if isinstance(extra, dict) else None
        sparse = any(route in ("sparse", "indexed") for _, route in plan.routes)
        if backend == "latency_specialized" or (sparse and backend != "stock"):
            raise ValueError("Use stock sparse MLA, no specialized decode")
        self._breakable = mode == "breakable" and bool(plan.routes)
        self._index_first = frozenset(p for p, r in plan.routes if r == "indexed")
        self.capability = lp.Capability(
            tuple(sorted(plan.owners.items())),
            plan.read_order,
            plan.routes,
            tuple(sorted(plan.replay)),
            mode,
            self.layerwise.get,
            self.layerwise.put,
        )
        if self.layerwise.get:
            self._reader = ThreadPoolExecutor(1, thread_name_prefix="StoreRangeGET")
        logger.info(
            "Layerwise Store %s (%s), %d points", self.layerwise, mode, len(plan.points)
        )

    def _setup_store(self, config: MooncakeStoreConfig) -> None:
        """Initialize this worker's Store transport."""
        shared_engine: Any | None = None
        if self._reuse_pd_transfer_engine:
            shared = _reused_transfer_engine()
            shared_engine = shared.engine.get_engine()
            local_hostname = f"{shared.hostname}:{shared.rpc_port}"
            config = replace(config, metadata_server="", protocol=shared.protocol)
            logger.info(
                "Mooncake store reusing MooncakeConnector TransferEngine at %s (%s)",
                local_hostname,
                shared.protocol,
            )
        else:
            local_hostname = rdma_utils.get_requester_local_hostname(get_ip())

        setup_mooncake_store(self.store, config, local_hostname, engine=shared_engine)

    def _select_store_layout(
        self, extra_config: dict[str, Any]
    ) -> tuple[int | None, str, tuple[_StoreGroupPlan | None, ...] | None]:
        """Select compatible Store layouts for every KV-cache group."""
        lcm_store_tp_enabled = extra_config.get("enable_store_tp_lcm") is True
        store_tp_requested = (
            lcm_store_tp_enabled or extra_config.get("store_tp_size") is not None
        )
        self.requested_store_chunk_size = resolve_store_chunk_size(extra_config)
        if not store_tp_requested:
            return None, "", None

        requested_store_tp_size = resolve_store_tp_size(extra_config)
        store_chunk_requested = extra_config.get("store_chunk_size") is not None
        hybrid_store_requested = len(self._kv_cache_groups) > 1
        prefix_match_unit = self.cache_config.prefix_match_unit
        if (
            hybrid_store_requested
            and prefix_match_unit is not None
            and not store_chunk_requested
        ):
            self.requested_store_chunk_size = prefix_match_unit

        cache_layout = self.cache_config.get_resolved_kv_cache_layout()
        store_layout_cls = ATTENTION_STORE_LAYOUTS.get(cache_layout)

        fallback_reason: str | None = None
        if requested_store_tp_size is None:
            fallback_reason = "invalid Store TP configuration"
        elif hybrid_store_requested and prefix_match_unit is None:
            fallback_reason = "Hybrid Store TP sharing requires prefix_match_unit"
        elif store_chunk_requested and self.requested_store_chunk_size is None:
            fallback_reason = "invalid Store chunk size"
        elif (
            hybrid_store_requested
            and self.requested_store_chunk_size is not None
            and self.requested_store_chunk_size % self.hash_block_size
        ):
            fallback_reason = "Store chunk size is not aligned to prefix_match_unit"
        elif store_layout_cls is None:
            fallback_reason = f"unsupported KV cache layout {cache_layout}"
        elif self.pcp_size != 1 or self.dcp_size != 1:
            fallback_reason = "PCP or DCP is enabled"
        elif str(extra_config.get("enable_cross_layers_blocks", "False")).lower() == (
            "true"
        ):
            fallback_reason = "cross-layer KV blocks are enabled"
        elif (
            requested_store_tp_size < self.tp_size
            or requested_store_tp_size % self.tp_size
        ):
            fallback_reason = "Store TP is not divisible by local TP"

        plans: list[_StoreGroupPlan | None] = []
        if fallback_reason is None:
            assert requested_store_tp_size is not None
            assert store_layout_cls is not None
            for group_index, (group, replication_factor) in enumerate(
                zip(
                    self._kv_cache_groups,
                    self._group_tp_replication_factors,
                    strict=True,
                )
            ):
                if not group.prefix_cacheable:
                    plans.append(None)
                    continue
                plan = self._make_store_group_plan(
                    group,
                    requested_store_tp_size,
                    store_layout_cls,
                    replication_factor,
                )
                if plan is None:
                    fallback_reason = (
                        f"cache group {group_index} has an incompatible Store layout"
                    )
                    break
                plans.append(plan)

        if fallback_reason is None:
            if store_layout_cls is TokenMajorStoreLayout:
                logger.warning_once(
                    "Mooncake Store TP sharding is using a token-major KV cache "
                    "layout, which creates many transfer segments and may "
                    "significantly reduce PUT/GET performance. Use a head-major "
                    "layout when supported by the attention backend."
                )
            return requested_store_tp_size, "", tuple(plans)

        rank_local_format = f"rank_local_tp{self.tp_size}_layout_{cache_layout.name}"
        requested_topology = (
            extra_config.get("prefill_tp_sizes")
            if lcm_store_tp_enabled
            else extra_config.get("store_tp_size")
        )
        logger.warning(
            "Store TP configuration %r with KV layout %s falls back because %s; "
            "using Store format %s",
            requested_topology,
            cache_layout,
            fallback_reason,
            rank_local_format,
        )
        return None, rank_local_format, None

    @staticmethod
    def _store_namespace(
        store_format: str,
        *,
        store_tp_size: int | None = None,
        schema: str | None = None,
    ) -> str:
        """Namespace of keys with an opt-in Store payload format."""
        return (
            (f"@store_tp:{store_tp_size}" if store_tp_size is not None else "")
            + f"@store_format:{store_format}"
            + (f"@store_schema:{schema}" if schema is not None else "")
        )

    def _store_tp_range_namespace(
        self, plan: _StoreGroupPlan, specs: Sequence[KVCacheSpec]
    ) -> str:
        """Namespace of Store TP keys that name a layer range. It fingerprints
        the specs of the layers the range's object holds."""
        assert plan.store_chunk_size is not None
        return self._store_namespace(
            plan.layout_cls.store_format,
            store_tp_size=self.store_tp_size,
            schema=AttentionStoreLayout.schema_fingerprint(
                cast(tuple[AttentionSpec, ...], tuple(specs)),
                plan.logical_tp_size,
                plan.store_shard_count,
                plan.store_chunk_size,
            ),
        )

    def _resolve_store_layer_ranges(
        self,
        extra_config: dict[str, Any],
        num_layers: int,
        stages: Sequence[tuple[int, int]],
        plans: tuple[_StoreGroupPlan | None, ...] | None,
    ) -> tuple[tuple[int, int], ...] | None:
        """Layer ranges this PP stage stores as separate objects: those of
        `store_pp_size`, by default the stage's own layers. None when the
        Store TP layout keeps one object per group, keyed by the stage's layers.
        """
        store_pp_size = extra_config.get("store_pp_size")
        boundaries = (
            [start for start, _ in stages] + [num_layers]
            if store_pp_size is None
            else [
                0,
                *itertools.accumulate(_store_pp_partition(store_pp_size, num_layers)),
            ]
        )
        plan = plans[0] if plans else None
        fallback_reason: str | None = None
        if plans is not None and len(self._kv_cache_groups) != 1:
            fallback_reason = "Store TP sharing has several KV cache groups"
        elif plan is not None and not issubclass(plan.layout_cls, AttentionStoreLayout):
            fallback_reason = "the Store TP layout is not an attention layout"
        elif plan is not None and any(
            spec != plan.layer_specs[0] for spec in plan.layer_specs
        ):
            fallback_reason = "the Store TP layout has layers with different specs"
        if fallback_reason is not None:
            if store_pp_size is not None:
                logger.warning(
                    "Mooncake store ignores store_pp_size=%s because %s",
                    store_pp_size,
                    fallback_reason,
                )
            return None
        # Every stage checks every stage boundary, so all stages fail together.
        misaligned = [start for start, _ in stages if start not in boundaries]
        if misaligned:
            raise ValueError(
                f"PP stage boundaries {misaligned} are not layer range boundaries "
                f"{boundaries} of store_pp_size={store_pp_size!r}; align "
                "VLLM_PP_LAYER_PARTITION or store_pp_size"
            )
        start, end = stages[self.pp_rank]
        return tuple(
            layer_range
            for layer_range in itertools.pairwise(boundaries)
            if start <= layer_range[0] < end
        )

    def _group_metadata(
        self, metadata: KeyMetadata, group_id: int, group: KVCacheGroup
    ) -> KeyMetadata:
        if not self._shares_mla_keys(group):
            return dataclasses.replace(
                metadata,
                group_id=group_id,
                tp_rank=self.tp_rank // self._group_tp_replication_factors[group_id],
            )
        layer_specs = cast(tuple[AttentionSpec, ...], _group_layer_specs(group))
        schema = hash_factors(
            {
                "layers": group.layer_names,
                "layout": self.cache_config.get_resolved_kv_cache_layout().name,
                "manager": group.manager_cls.__name__,
                "policy": dataclasses.asdict(group.manager_config.params),
                "payload": AttentionStoreLayout.schema_fingerprint(
                    layer_specs,
                    local_tp_size=1,
                    store_shard_count=1,
                    store_chunk_size=group.block_size,
                ),
            }
        )
        rank_namespace = (
            f"@mla_dcp:{self.dcp_size}"
            f"@dcp_interleave:{self.cp_kv_cache_interleave_size}"
            if group.dcp_sharded
            else "@mla_replicated"
        )
        return dataclasses.replace(
            metadata,
            group_id=group_id,
            tp_rank=0,
            pcp_rank=0,
            dcp_rank=self.dcp_rank if group.dcp_sharded else 0,
            store_namespace=f"{rank_namespace}@store_schema:{schema}",
        )

    def _build_token_databases(
        self,
        metadata: KeyMetadata,
        plans: tuple[_StoreGroupPlan | None, ...] | None,
        layer_ranges: tuple[tuple[int, int], ...] | None = None,
        draft_layers: frozenset[str] = frozenset(),
    ) -> list[ChunkedTokenDatabase]:
        """Construct token databases and their Store layouts."""
        token_dbs: list[ChunkedTokenDatabase] = []
        for group_idx, group in enumerate(self._kv_cache_groups):
            hash_block_size = (
                self.hash_block_size if group.prefix_cacheable else group.block_size
            )
            plan = plans[group_idx] if plans is not None else None
            if plan is None:
                group_metadata = self._group_metadata(metadata, group_idx, group)
                range_objects = _group_range_objects(
                    group_metadata,
                    group,
                    layer_ranges or (metadata.layer_range,),
                    draft_layers,
                )
                token_dbs.append(
                    ChunkedTokenDatabase(
                        group_metadata,
                        group.block_size,
                        store_layout=RankLocalStoreLayout(
                            group.block_size, hash_block_size, range_objects
                        ),
                    )
                )
                continue
            assert self.store_tp_size is not None
            if layer_ranges is None:
                group_namespace = self._store_namespace(
                    plan.layout_cls.store_format,
                    store_tp_size=self.store_tp_size,
                    schema=plan.schema_fingerprint,
                )
            else:
                # Mooncake group ids use this namespace: the schema of one
                # layer, which every range shares at every PP size. Each
                # range's keys use the schema of the layers they hold.
                group_namespace = self._store_tp_range_namespace(
                    plan, plan.layer_specs[:1]
                )
            group_metadata = dataclasses.replace(
                metadata,
                group_id=group_idx,
                tp_rank=plan.tp_rank,
                store_namespace=group_namespace,
            )
            if issubclass(plan.layout_cls, AttentionStoreLayout):
                attention_layout_cls = plan.layout_cls
                store_layout: StoreLayout = attention_layout_cls(
                    group_metadata,
                    plan.local_block_size,
                    hash_block_size,
                    local_tp_size=plan.logical_tp_size,
                    store_tp_size=plan.store_shard_count,
                    tp_rank=plan.tp_rank,
                    layer_specs=cast(tuple[AttentionSpec, ...], plan.layer_specs),
                    store_chunk_size=plan.store_chunk_size,
                    range_objects=(
                        _group_range_objects(
                            group_metadata,
                            group,
                            layer_ranges,
                            draft_layers,
                            functools.partial(self._store_tp_range_namespace, plan),
                        )
                        if layer_ranges is not None
                        else None
                    ),
                )
            else:
                store_layout = MambaStoreLayout(
                    group_metadata,
                    plan.local_block_size,
                    hash_block_size,
                    local_tp_size=plan.logical_tp_size,
                    store_tp_size=plan.store_shard_count,
                    tp_rank=plan.tp_rank,
                    layer_specs=cast(tuple[MambaSpec, ...], plan.layer_specs),
                )
            token_dbs.append(
                ChunkedTokenDatabase(
                    group_metadata,
                    plan.store_chunk_size or plan.local_block_size,
                    store_layout=store_layout,
                )
            )
        return token_dbs

    def _make_store_group_plan(
        self,
        group: KVCacheGroup,
        requested_store_tp_size: int,
        attention_layout_cls: type[AttentionStoreLayout],
        replication_factor: int,
    ) -> _StoreGroupPlan | None:
        layer_specs = _group_layer_specs(group)
        families = {_store_spec_family(spec) for spec in layer_specs}
        if len(families) != 1 or None in families:
            return None
        family = families.pop()
        assert family is not None

        if family == "attention":
            resolved = _resolve_attention_store_chunk(
                group,
                self.tp_size,
                replication_factor,
                requested_store_tp_size,
                self.hash_block_size,
                len(self._kv_cache_groups) > 1,
                self.requested_store_chunk_size,
            )
            if resolved is None:
                return None
            attention_specs, logical_tp_size, store_shard_count, store_chunk_size = (
                resolved
            )
            return _StoreGroupPlan(
                layer_specs=layer_specs,
                local_block_size=group.block_size,
                logical_tp_size=logical_tp_size,
                store_shard_count=store_shard_count,
                tp_rank=self.tp_rank // replication_factor,
                layout_cls=attention_layout_cls,
                schema_fingerprint=AttentionStoreLayout.schema_fingerprint(
                    attention_specs,
                    logical_tp_size,
                    store_shard_count,
                    store_chunk_size,
                ),
                store_chunk_size=store_chunk_size,
            )

        mamba_specs = cast(tuple[MambaSpec, ...], layer_specs)
        try:
            schema_fingerprint = MambaStoreLayout.schema_fingerprint(
                mamba_specs, self.tp_size, requested_store_tp_size
            )
        except (AssertionError, IndexError, NotImplementedError, ValueError):
            return None
        return _StoreGroupPlan(
            layer_specs=layer_specs,
            local_block_size=group.block_size,
            logical_tp_size=self.tp_size,
            store_shard_count=requested_store_tp_size,
            tp_rank=self.tp_rank,
            layout_cls=MambaStoreLayout,
            schema_fingerprint=schema_fingerprint,
        )

    def get_mem_pool_context(self) -> AbstractContextManager | None:
        """Return a context manager for the custom MemPool, or None if
        no custom pool is configured."""
        if self._mem_pool is None:
            return None
        return torch.cuda.use_mem_pool(self._mem_pool)

    def _shares_mla_keys(self, group: KVCacheGroup) -> bool:
        return self.dcp_size > 1 and _is_mla_group(group)

    def _group_tp_replication_factor(self, group: KVCacheGroup) -> int:
        if self._shares_mla_keys(group):
            tp_pcp_size = self.tp_size * self.pcp_size
            assert tp_pcp_size % self.dcp_size == 0, (
                f"TP*PCP={tp_pcp_size} must be divisible by DCP={self.dcp_size}"
            )
            return tp_pcp_size // self.dcp_size if group.dcp_sharded else tp_pcp_size
        if self.dcp_size > 1:
            return 1
        inner_specs = group.kv_cache_specs.values()
        if any(isinstance(inner, MambaSpec) for inner in inner_specs):
            return 1
        factors = [
            (
                self.tp_size
                if isinstance(inner, MLAAttentionSpec)
                else max(1, self.tp_size // self.num_kv_head)
            )
            for inner in inner_specs
        ]
        return min(factors, default=1)

    def _compute_group_tp_replication_factors(self) -> tuple[int, ...]:
        # The whole model's groups, so every stage keys a group alike.
        groups = self._kv_cache_config.global_kv_cache_groups
        return tuple(
            self._group_tp_replication_factor(groups[group_id])
            for group_id in self._kv_cache_config.prefix_cacheable_group_ids
        )

    def _compute_group_put_writer_indices(self) -> tuple[int, ...]:
        indices = []
        for group in self._kv_cache_groups:
            writer_index = self.tp_rank
            if self._shares_mla_keys(group):
                writer_index = self._tp_pcp_rank
                if group.dcp_sharded:
                    writer_index //= self.dcp_size
            indices.append(writer_index)
        return tuple(indices)

    def _init_lookup_key_prefixes(self) -> None:
        def rank_namespaces(
            group: KVCacheGroup, factor: int
        ) -> tuple[tuple[int, int, int], ...]:
            if self._shares_mla_keys(group):
                return (
                    tuple((0, 0, rank) for rank in range(self.dcp_size))
                    if group.dcp_sharded
                    else ((0, 0, 0),)
                )
            if self.dcp_size > 1:
                # Match initialize_model_parallel: chunk TP x PCP, then sort.
                rank_order = [
                    pcp_rank * self.tp_size + tp_rank
                    for tp_rank in range(self.tp_size)
                    for pcp_rank in range(self.pcp_size)
                ]
                dcp_ranks = {}
                for start in range(0, len(rank_order), self.dcp_size):
                    group_ranks = sorted(rank_order[start : start + self.dcp_size])
                    dcp_ranks.update(
                        (rank, dcp_rank) for dcp_rank, rank in enumerate(group_ranks)
                    )
                return tuple(
                    (
                        tp_rank,
                        pcp_rank,
                        dcp_ranks[pcp_rank * self.tp_size + tp_rank],
                    )
                    for pcp_rank in range(self.pcp_size)
                    for tp_rank in range(self.tp_size)
                )
            return tuple(
                (shard_rank, pcp_rank, 0)
                for pcp_rank in range(self.pcp_size)
                for shard_rank in range(self.tp_size // factor)
            )

        self._lookup_key_prefixes = tuple(
            db.store_layout.lookup_key_prefixes(
                rank_namespaces(
                    self._kv_cache_groups[g_idx],
                    self._group_tp_replication_factors[g_idx],
                )
            )
            for g_idx, db in enumerate(self.token_dbs)
        )
        if self.pp_size > 1:
            # Each stage's schema describes its own layers, not the whole model.
            stage_prefixes: list[tuple[tuple[str, ...], ...]] = [()] * self.pp_size
            torch.distributed.all_gather_object(
                stage_prefixes,
                self._lookup_key_prefixes,
                group=get_pp_group().cpu_group,
            )
            self._lookup_key_prefixes = tuple(
                tuple(prefix for stage in stage_prefixes for prefix in stage[g_idx])
                for g_idx in range(len(self.token_dbs))
            )

    def register_kv_caches(self, kv_caches: KVCacheViews) -> None:
        """Register KV cache tensors and start transfer threads."""
        if self._capacity_only:
            return
        if not kv_caches:
            logger.warning("No KV caches to offload.")
            return

        register_kv = not self._reuse_pd_transfer_engine
        if not register_kv:
            logger.info(
                "Mooncake store skipping KV registration; "
                "MooncakeConnector already registered the device buffers."
            )

        assert self.store is not None
        # Address of each registered region -> whether it is host memory.
        regions: dict[int, bool] = {}
        registered_pools: set[int] = set()
        for group, db in zip(self._kv_cache_groups, self.token_dbs, strict=True):
            pool = int(group.host_resident)
            num_blocks = self._kv_cache_config.pool_num_blocks(pool)
            layer_names: list[str] = []
            group_tensors: list[torch.Tensor] = []
            for name in group.layer_names:
                cache = kv_caches[name]
                if isinstance(cache, torch.Tensor):
                    layer_names.append(name)
                    group_tensors.append(cache)
                    continue
                if not isinstance(db.store_layout, RankLocalStoreLayout):
                    raise ValueError(
                        "Multi-component KV caches require rank-local Store"
                    )
                views = _component_views(cache, num_blocks)
                layer_names.extend([name] * len(views))
                group_tensors.extend(views)
            db.store_layout.register_kv_caches(
                group_tensors, num_blocks, layer_names=layer_names
            )

            if not register_kv or not group_tensors or pool in registered_pools:
                continue
            registered_pools.add(pool)
            for tensor in kv_caches.memory.registration_tensors[pool]:
                addr, length = tensor.data_ptr(), tensor.nbytes
                if addr in regions:
                    continue
                regions[addr] = group.host_resident
                if (ret := self.store.register_buffer(addr, length)) != 0:
                    raise RuntimeError(
                        f"Mooncake register_buffer failed for {addr:#x} "
                        f"len {length}: {ret}"
                    )
                if not group.host_resident:
                    self._device_regions[addr] = length
        logger.info(
            "Registered KV caches: num_groups=%d, num_regions=%d (host=%d)",
            len(self.token_dbs),
            len(regions),
            sum(regions.values()),
        )

        # Start transfer threads
        if self.can_put:
            ready_event_sending = threading.Event()
            self.kv_send_thread = KVCacheStoreSendingThread(
                self.store_service,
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
                    group.prefix_cacheable for group in self._kv_cache_groups
                ],
                group_put_writer_indices=self._compute_group_put_writer_indices(),
            )
            self.kv_send_thread.start()

        self.kv_recv_threads = []
        ready_events_recving = []
        for i in range(self.num_recv_threads):
            ready_event_recving = threading.Event()
            recv_thread = KVCacheStoreRecvingThread(
                self.store_service,
                self.coord,
                self.token_dbs,
                self.block_size,
                self._tp_pcp_rank,
                ready_event_recving,
                disk_offload_buffer_budget_bytes=self.disk_offload_buffer_budget_bytes,
                record_operation=self._record_kv_connector_operation,
                group_participates=[
                    group.prefix_cacheable for group in self._kv_cache_groups
                ],
                is_hma_required=self._is_hma_required,
            )
            recv_thread.name = f"KVCacheStoreRecvingThread-{i}"
            recv_thread.start()
            self.kv_recv_threads.append(recv_thread)
            ready_events_recving.append(ready_event_recving)
        for ready_event_recving in ready_events_recving:
            ready_event_recving.wait()
        logger.info(
            "Started %d Mooncake KV-load receive thread(s)", self.num_recv_threads
        )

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

    def precopy_layers(self, meta: MooncakeStoreConnectorMetadata) -> tuple[str, ...]:
        states = self._plan.states
        return states if states and any(r.can_load for r in meta.requests) else ()

    def begin_layerwise(
        self, meta: MooncakeStoreConnectorMetadata, precopy: str | None = None
    ) -> None:
        if self._capacity_only:
            return
        if self._closing or self._unsafe_io:
            raise RuntimeError("Mooncake I/O did not drain, retire this worker")
        step = self._step
        if step is None:
            loads = [r for r in meta.requests if self.layerwise.get and r.can_load]
            step = _TransferStep(meta, loads, set(self._index_first))
        elif step.bound or step.meta is not meta or precopy is not None:
            raise RuntimeError("Unfinished layerwise step")
        self._step = step
        try:
            if precopy is not None:
                if not self._plan.states or precopy != self._plan.states[0]:
                    raise RuntimeError("Unexpected KV wait before metadata binding")
                self._start_read(step)
                return
            step.bound = True
            self._bind_transfers(step)
        except Exception:
            self.abort_layerwise()
            raise

    def _bind_transfers(self, step: _TransferStep) -> None:
        meta = step.meta
        saves = []
        if self.layerwise.put and self.can_put:
            saves = [r for r in meta.requests if r.can_save and r.layerwise_save]
        if self._breakable:
            lp.check_step_mode(bool(step.loads or saves))
        for prior, ok in meta.decisions.items():
            gate = self._gates.pop(prior, None)
            if gate is not None:
                gate.set_result(ok)
        if (tx := meta.verify_id) is not None:
            if tx in self._gates:
                raise RuntimeError("Duplicate layerwise validation")
            self._gates[tx] = Future()
            step.gate_id = tx
        elif step.loads and self.can_put:
            raise RuntimeError("Unverified GET cannot publish KV")
        if not self.layerwise.put or not self.can_put:
            return
        sender = self.kv_send_thread
        assert sender is not None
        for req_id in meta.preempted_req_ids:
            sender.delete_finished_stored_request(req_id)
        if saves:
            step.write = lw.WriteStep(
                self._plan.points,
                tuple(self._gates.values()),
                replay=self._plan.replay,
                tail=self._plan.tail,
            )
            for request in saves:
                sender.add_request(request, step.write)

    def transfer_source(self, name: str, *, save: bool) -> None:
        step = self._step
        if step is None:
            return
        owner = self._plan.owners.get(name)
        try:
            if save:
                if step.write is not None and owner == name:
                    step.write.record(name, _producer_event)
                return
            if not step.loads or owner is None:
                return
            if step.read is None:
                raise RuntimeError("Missing pre-forward layerwise GET")
            if owner in self._index_first:
                if owner not in step.pending_index:
                    return
                if owner == name:
                    raise RuntimeError("Missing index cache wait before MLA")
            step.read.wait(owner)
            step.pending_index.discard(owner)
        except Exception:
            self.abort_layerwise()
            raise

    def abort_layerwise(self) -> None:
        step, self._step = self._step, None
        if step is None:
            return
        if step.gate_id is not None:
            self._gates.pop(step.gate_id).cancel()
            self._votes.pop(step.gate_id, None)
        if step.write is not None:
            step.write.abort()
        if step.read is not None:
            try:
                step.read.close(abort=True)
            except Exception:
                self._unsafe_io = True
                raise

    def _finish_layerwise(self) -> None:
        step = self._step
        if step is None:
            return
        try:
            if not step.bound or (step.loads and step.read is None):
                raise RuntimeError("Incomplete layerwise step")
            if step.read is not None:
                step.read.close()
                failed = step.read.failed_requests
                self._failed_sync.update(failed)
                if (tx := step.gate_id) is not None:
                    self._votes[tx] = {self.tp_rank: not failed}
                step.read = None
            if step.write is not None:
                step.write.finish(_producer_event)
            self._step = None
        except Exception:
            self.abort_layerwise()
            raise

    def _start_read(self, step: _TransferStep) -> None:
        if step.read is not None:
            if self._plan.states:
                return  # Pre-copy started this step's GET.
            raise RuntimeError("Duplicate GET submission")
        if self._plan.states and step.bound:
            raise RuntimeError("Missing checkpoint wait before pre-copy")
        partial = False
        for request in step.loads:
            spec = request.load_spec
            assert spec is not None
            spec.token_len = spec.kvpool_cached_tokens
            partial |= bool(spec.token_len % self.block_size)
        prior = _producer_event()
        receiver = self.kv_recv_threads[0]

        def prepare() -> dict[str, lw.Plan]:
            prior.synchronize()
            return {r.req_id: receiver.prepare_layer_load(r) for r in step.loads}

        assert self._reader is not None
        order = self._plan.read_order
        step.read = lw.ReadStep(
            self._reader,
            self.store,
            order,
            prepare,
            _scrub_ranges,
            record=receiver._record_operation,
            check_destinations=logger.isEnabledFor(logging.DEBUG),
        )
        # Fence partial pages before any kernel can write a suffix into them.
        if partial:
            for point in order:
                step.read.wait(point)

    def start_load_kv(self, metadata: MooncakeStoreConnectorMetadata):
        """Issue async loads.

        Runs after the forward launch on steps without sync loads
        (SchedulerOutput.has_sync_kv_loads), keeping load submission off
        the critical path while preserving compute-I/O overlap.
        """
        if self._capacity_only:
            return

        if self.layerwise.get:
            step = self._step
            if step and step.loads:
                try:
                    if step.meta is not metadata:
                        raise RuntimeError("Stale GET metadata")
                    self._start_read(step)
                except Exception:
                    self.abort_layerwise()
                    raise
            return

        for request in metadata.requests:
            load_spec = request.load_spec
            if load_spec is None or not load_spec.can_load:
                continue

            load_spec.token_len = load_spec.kvpool_cached_tokens
            self.store_service.load_queue.put(request)

        assert self.load_async, "load_async must be True for better performance."

    def wait_for_save(self, metadata: MooncakeStoreConnectorMetadata):
        """Issue async stores with CUDA event synchronization.

        Runs after the forward launch for compute-I/O overlap.
        """
        if self._capacity_only:
            return
        self._finish_layerwise()
        if not self.can_put:
            return
        assert self.kv_send_thread is not None
        if not self.layerwise.put:
            for req_id in metadata.preempted_req_ids:
                self.kv_send_thread.delete_finished_stored_request(req_id)

        current_event = None
        for request in metadata.requests:
            if not request.can_save or (self.layerwise.put and request.layerwise_save):
                continue
            if current_event is None:
                current_event = _producer_event()
            request.current_event = current_event
            if self.layerwise.get and self._gates:
                gates = tuple(self._gates.values())
                self.kv_send_thread.add_request(request, gates=gates)
            else:
                self.kv_send_thread.add_request(request)

    def get_finished(
        self, finished_req_ids: set[str], meta: MooncakeStoreConnectorMetadata | None
    ) -> tuple[set[str], set[str]]:
        """Get completed send/recv request IDs.

        Loads are issued in start_load_kv() and stores in wait_for_save().
        """
        if self._capacity_only:
            return set(), set()

        if self.can_put and meta is not None:
            self._close_ended_store_requests(finished_req_ids, meta)

        # Blocks read by a store job are released by the scheduler when the job
        # reports back (see build_connector_worker_meta), so no request ever waits
        # on a `finished_sending` signal to get its blocks back.
        done_sending: set[str] = set()
        done_recving: set[str] = set()
        if self.load_async:
            for recv_thread in self.kv_recv_threads:
                done_recving |= recv_thread.get_and_clear_finished_requests()

        if done_recving:
            logger.debug(
                "Completed recv: %d, tp_rank: %d", len(done_recving), self.tp_rank
            )
        return done_sending, done_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        block_ids: set[int] = set()
        for recv_thread in self.kv_recv_threads:
            block_ids |= recv_thread.get_and_clear_block_ids_with_load_errors()
        return block_ids

    def get_transfer_results(
        self, finished_req_ids: set[str], meta: MooncakeStoreConnectorMetadata | None
    ) -> KVConnectorTransferResults:
        """Get completed sends/recvs plus requests whose remote KV load failed.

        `meta` is None when polling between steps.
        """
        done_sending, done_recving = self.get_finished(finished_req_ids, meta)

        if self._capacity_only:
            return KVConnectorTransferResults(done_sending, done_recving)

        failed_recving: set[str] = set()
        if self.load_async:
            for recv_thread in self.kv_recv_threads:
                failed_recving |= recv_thread.get_and_clear_failed_requests()

        failed_sync = set()
        if self.layerwise.get and meta is not None:
            failed_sync, self._failed_sync = self._failed_sync, set()
        return KVConnectorTransferResults(
            failed_sync_recving=failed_sync,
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
        """Retire the ledger entries of finished requests.

        An entry may only go once its jobs have drained, because they still read
        the resume offset it owns.
        """
        assert self.kv_send_thread is not None

        pending_save_req_ids = {
            request.req_id for request in meta.requests if request.can_save
        }
        for req_id in finished_req_ids | self.finished_store_req:
            if (
                req_id in pending_save_req_ids
                or self.kv_send_thread.stored_requests.get(req_id)
            ):
                # Current or queued saves still need the request's bookkeeping.
                self.finished_store_req.add(req_id)
            else:
                self.finished_store_req.discard(req_id)
                self.kv_send_thread.delete_finished_stored_request(req_id)

    def build_connector_worker_meta(self) -> MooncakeStoreWorkerMetadata | None:
        if self.kv_send_thread is None:
            return None
        completed_saves = self.kv_send_thread.take_completed_saves()
        votes = {}
        if self.layerwise.get:
            votes, self._votes = self._votes, {}
        if not completed_saves and not votes:
            return None
        return MooncakeStoreWorkerMetadata(completed_saves=completed_saves, votes=votes)

    def lookup(
        self, num_tokens: int, block_hashes: Sequence[BlockHash]
    ) -> MooncakeLookupResult | None:
        """Check how many prefix tokens exist in the store.

        Checks across all rank-specific key namespaces that may be loaded. A
        hit covering all `num_tokens` is re-derived below the request end so
        the last token is recomputed for sampling.
        """
        if self._capacity_only:
            return MooncakeLookupResult(0)

        token_len = self.coord.align_lookup_length(num_tokens)
        if not block_hashes or token_len <= 0:
            return MooncakeLookupResult(0)

        # Build per-(group, hash) candidate keys expanded across rank namespaces.
        # candidate_meta stores (group, hash_bytes, end_token) for each key slice.
        candidate_keys: list[str] = []
        candidate_meta: list[tuple[int, bytes, int]] = []
        fine_grained = self.coord.enable_partial_hash_hits
        lookup_masks = None if fine_grained else self.coord.lookup_mask(token_len)
        for g_idx, db in enumerate(self.token_dbs):
            if not self._kv_cache_groups[g_idx].prefix_cacheable:
                continue
            spec_block_size = self._kv_cache_groups[g_idx].block_size
            key_prefixes = self._lookup_key_prefixes[g_idx]
            lookup_mask = None if lookup_masks is None else lookup_masks[g_idx]
            unit_size = self.hash_block_size if fine_grained else db.chunk_size
            max_units = (
                min(token_len, len(block_hashes) * self.hash_block_size) // unit_size
            )
            for unit_id in range(max_units):
                block_id = unit_id * unit_size // spec_block_size
                if lookup_mask is not None and (
                    block_id >= len(lookup_mask) or not lookup_mask[block_id]
                ):
                    continue
                end_token = (unit_id + 1) * unit_size
                h = block_hashes[end_token // self.hash_block_size - 1]
                hash_hex = h.hex()
                for key_prefix in key_prefixes:
                    candidate_keys.append(
                        PoolKey.build_key_string(key_prefix, hash_hex)
                    )
                candidate_meta.append((g_idx, bytes(h), end_token))

        if not candidate_keys:
            return MooncakeLookupResult(0)

        exists_fn = (
            self.store.batch_is_exist
            if self._selective_lease is None
            else self._selective_lease.probe
        )
        lookup_start = time.perf_counter()
        try:
            res = self.store_service.lookup_exists(candidate_keys, exists_fn)
        except Exception as e:
            self._record_kv_connector_operation(
                "lookup_exists",
                time.perf_counter() - lookup_start,
                len(candidate_keys),
                status="error",
                num_failed_keys=len(candidate_keys),
            )
            logger.error("Remote connection failed in lookup: %s", e)
            return None

        failed_keys = sum(value < 0 for value in res)
        status = "ok"
        if failed_keys:
            status = (
                "error" if failed_keys == len(candidate_keys) else "partial_failure"
            )
        self._record_kv_connector_operation(
            "lookup_exists",
            time.perf_counter() - lookup_start,
            len(candidate_keys),
            status=status,
            num_failed_keys=failed_keys,
        )
        if failed_keys:
            return None

        # A (group, hash) is "present" only when every namespace that will be
        # loaded has it (per-group count: sharded groups need every rank's
        # shard, replicated groups one namespace per unique KV head).
        exists_set = set()
        pos = 0
        previous_page = None
        preceding_chunks_present = True
        for g_idx, hash_bytes, end_token in candidate_meta:
            spec_block_size = self._kv_cache_groups[g_idx].block_size
            page = (g_idx, (end_token - 1) // spec_block_size)
            if page != previous_page:
                preceding_chunks_present = True
                previous_page = page
            count = len(self._lookup_key_prefixes[g_idx])
            present = all(res[pos + j] == 1 for j in range(count))
            # A page-prefix hit covers every Store chunk before its final chunk.
            if preceding_chunks_present and present:
                exists_set.add((g_idx, hash_bytes))
            if end_token % self.token_dbs[g_idx].chunk_size == 0:
                preceding_chunks_present &= present
            pos += count

        hit, load_masks = self._longest_hit(
            num_tokens, token_len, block_hashes, exists_set
        )
        if self._selective_lease is None:
            return hit
        return self._selective_lease.lease_hit(
            block_hashes,
            hit,
            load_masks,
            exists_set,
            functools.partial(self._longest_hit, num_tokens, token_len, block_hashes),
        )

    def _longest_hit(
        self,
        num_tokens: int,
        token_len: int,
        block_hashes: Sequence[BlockHash],
        exists_set: set[tuple[int, bytes]],
    ) -> tuple[MooncakeLookupResult, tuple[list[bool], ...]]:
        """Longest prefix hit and its load masks over the stored group/hash pairs."""
        cached_block_pool = ExternalCachedBlockPool(
            self.hash_block_size,
            exists_set,
        )
        load_masks, hit_length = self.coord.find_longest_cache_hit(
            block_hashes,
            token_len,
            cached_block_pool,
        )
        if hit_length >= num_tokens:
            usable_length = self.coord.align_lookup_length(num_tokens - 1)
            if usable_length <= 0:
                return MooncakeLookupResult(0), ()
            load_masks, hit_length = self.coord.find_longest_cache_hit(
                block_hashes,
                usable_length,
                cached_block_pool,
            )
        # The scheduler rounds a bounded-replay hit down to a physical
        # boundary. Re-run the real lookup so masks and tail keys match it.
        if self._bounded_replay:
            while hit_length % self.block_size:
                cap = hit_length - hit_length % self.block_size
                if not cap:
                    return MooncakeLookupResult(0), ()
                load_masks, hit_length = self.coord.find_longest_cache_hit(
                    block_hashes, cap, cached_block_pool
                )
                if hit_length > cap:
                    raise RuntimeError("Invalid replay prefix length")
        return (
            MooncakeLookupResult(
                hit_length,
                self._tail_key_boundaries(
                    block_hashes,
                    hit_length,
                    cached_block_pool,
                    load_masks,
                ),
            ),
            load_masks,
        )

    def _tail_key_boundaries(
        self,
        block_hashes: Sequence[BlockHash],
        hit_length: int,
        cached_block_pool: ExternalCachedBlockPool,
        load_masks: tuple[list[bool], ...],
    ) -> tuple[TailKeyBoundary, ...]:
        """Return the hash boundary used to store each group's tail block.

        With fine-grained prefix matching, `hit_length` may fall within a
        physical cache block and may not align with the hash boundary used to
        store that block. For each KV-cache group, return the token boundary
        whose hash was used as the store key.
        """
        if hit_length <= 0:
            return ()

        boundaries = []
        hit_boundary_hash_idx = hit_length // self.hash_block_size - 1
        for group_id, db in enumerate(self.token_dbs):
            if not load_masks[group_id] or not load_masks[group_id][-1]:
                continue
            chunk_id = cdiv(hit_length, db.chunk_size) - 1
            boundary_tokens = hit_length
            contains_hit_boundary = cached_block_pool.contains(
                group_id, block_hashes[hit_boundary_hash_idx]
            )
            if not self.coord.enable_partial_hash_hits:
                assert contains_hit_boundary
            if not contains_hit_boundary:
                next_chunk_hash_idx = min(
                    (chunk_id + 1) * db.chunk_size // self.hash_block_size,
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

        Closing the store frees a TransferEngine it created, the RDMA buffers
        it registered, and the connection to the master server. An engine
        borrowed from MooncakeConnector stays owned by that connector; closing
        the store drops the store client's reference and unmounts the segments
        the store itself mounted. Idempotent so it is safe to call from both
        the explicit shutdown path and `__del__`.
        """
        # A partially constructed worker may not have allocated its lock.
        lock = getattr(self, "_close_lock", None) or threading.Lock()
        with lock:
            self._close_store()

    def _check_put_session(self) -> None:
        sender = self.kv_send_thread
        if sender is not None:
            with sender.done_task_lock:
                if sender._session_error is not None:
                    self._unsafe_io = True
                    raise RuntimeError(
                        "Unsafe to release Mooncake buffers; retire worker"
                    ) from sender._session_error

    def _close_store(self) -> None:
        store = getattr(self, "store", None)
        if store is None:
            return
        sender = self.kv_send_thread
        if self.layerwise.enabled:
            self._closing = True
            if sender is not None:
                sender.stop_admission()
            if self._unsafe_io:
                raise RuntimeError("Unsafe to release Mooncake buffers; retire worker")
        for gate in getattr(self, "_gates", {}).values():
            gate.cancel()
        if self.layerwise.enabled:
            try:
                self.abort_layerwise()
            finally:
                if self._reader is not None:
                    self._reader.shutdown(wait=False, cancel_futures=True)
            self._check_put_session()
        else:
            self.store = None
        deadline = time.monotonic() + (
            lw.TRANSFER_TIMEOUT if self.layerwise.enabled else 5.0
        )
        for thread in (self.kv_send_thread, *self.kv_recv_threads):
            if thread is None:
                continue
            while thread.request_queue.unfinished_tasks and time.monotonic() < deadline:
                time.sleep(0.05)
            if thread.request_queue.unfinished_tasks:
                if self.layerwise.enabled:
                    self._unsafe_io = True
                    raise RuntimeError("Mooncake queue not drained; retire worker")
                logger.warning(
                    "Mooncake store %s still has %d in-flight requests at "
                    "close; closing anyway.",
                    thread.name,
                    thread.request_queue.unfinished_tasks,
                )
        # A failed job still calls task_done(). Only after the last job has
        # exited is the Session result final and the handle safe to drop.
        if self.layerwise.enabled:
            self._check_put_session()
        try:
            store.close()
        except Exception as e:
            if self.layerwise.enabled:
                self._unsafe_io = True
                raise
            logger.warning("Error closing MooncakeDistributedStore: %s", e)
        self.store = None


# ============================================================
# Lookup Key Server
# ============================================================


class LookupKeyServer:
    """ZMQ server on worker rank 0 for the LookupKey admin channel.

    Handles two request types, tagged at frame 0:
    - `LOOKUP_MSG`: prefix-cache hit query, returns its load plan.
    - `RESET_MSG`: drains the send thread queue, then runs
      `store.remove_all(force=True)`. Caller must have paused the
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
                    try:
                        result = self.store_worker.lookup(num_tokens, block_hashes)
                        self.socket.send(
                            RESP_ERR
                            if result is None
                            else encode_lookup_response(result)
                        )
                    except Exception:
                        logger.exception("Mooncake prefix lookup failed")
                        self.socket.send(RESP_ERR)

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


# Consecutive failed lookups that open the breaker, and how long it stays open.
LOOKUP_BREAKER_FAILURE_THRESHOLD = 3
LOOKUP_BREAKER_COOLDOWN_S = 30.0
# Reset drains pending saves on the server before replying, so allow longer.
RESET_TIMEOUT_S = 60.0


@dataclasses.dataclass(slots=True)
class LookupState:
    future: Future[MooncakeLookupResult]
    signature: tuple[int, int, bytes]
    deadline: float
    # Freshness runs from when the RPC returned, not when it was queued.
    completed_at: float | None = None
    # Repeated reads of a cached outcome must not update the breaker again.
    result: MooncakeLookupResult | None = None

    def __post_init__(self) -> None:
        self.future.add_done_callback(self._mark_completed)

    def _mark_completed(self, _: Future) -> None:
        self.completed_at = time.monotonic()


def _lookup_signature(
    num_tokens: int, block_hashes: list[BlockHash]
) -> tuple[int, int, bytes]:
    # Block hashes form a cumulative chain; its last hash identifies it.
    return (
        num_tokens,
        len(block_hashes),
        bytes(block_hashes[-1]) if block_hashes else b"",
    )


class LookupKeyClient:
    """ZMQ client for the LookupKey admin channel.

    Routes both prefix-cache lookups and admin commands (currently:
    `reset`) to `LookupKeyServer` on worker rank 0. The first frame
    of every request is a named tag from `protocol.py`.
    """

    class _LookupExpired(TimeoutError):
        """The deadline passed while queued, before any RPC was sent."""

    def __init__(self, vllm_config: VllmConfig):
        assert vllm_config.kv_transfer_config is not None
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self._lookup_timeout_s = extra_config.get("lookup_timeout_s", 1.0)
        assert self._lookup_timeout_s > 0, "lookup_timeout_s must be positive"
        self.circuit_breaker = CircuitBreaker(
            "Mooncake lookup",
            LOOKUP_BREAKER_COOLDOWN_S,
            LOOKUP_BREAKER_FAILURE_THRESHOLD,
            probe_window_s=self._lookup_timeout_s,
        )
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REQ,  # type: ignore[attr-defined]
            bind=False,
        )

        # Allow a new request after a timeout and discard late replies to it.
        self.socket.setsockopt(zmq.REQ_RELAXED, 1)
        self.socket.setsockopt(zmq.REQ_CORRELATE, 1)

        # Async lookup support
        # One shared ZMQ REQ socket requires serial send/receive operations.
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="MooncakeLookupClient"
        )
        self._lookups: dict[str, LookupState] = {}
        prefetch_limit = extra_config.get("lookup_prefetch_limit", 0)
        self._prefetch_slots = (
            threading.BoundedSemaphore(prefetch_limit) if prefetch_limit > 0 else None
        )
        self._lookup_ttl_s = extra_config.get("lookup_prefetch_ttl_s", 2.0)

    def _wait_for_socket(self, event: int, deadline: float) -> None:
        remaining_ms = int((deadline - time.monotonic()) * 1000)
        if remaining_ms <= 0 or not self.socket.poll(remaining_ms, event):
            raise TimeoutError("Mooncake lookup timed out")

    def _request(self, frames: Sequence[bytes], deadline: float) -> bytes:
        self._wait_for_socket(zmq.POLLOUT, deadline)
        self.socket.send_multipart(frames, copy=False, flags=zmq.NOBLOCK)
        while True:
            self._wait_for_socket(zmq.POLLIN, deadline)
            try:
                return self.socket.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                # REQ_CORRELATE can discard a late reply after POLLIN.
                continue

    def _lookup(
        self, num_tokens: int, block_hashes: list[BlockHash], deadline: float
    ) -> MooncakeLookupResult:
        if time.monotonic() >= deadline:
            raise self._LookupExpired("Mooncake lookup expired while queued")
        hash_len = len(block_hashes[0]) if block_hashes else 0
        all_frames = (
            LOOKUP_MSG,
            num_tokens.to_bytes(4, byteorder="big"),
            hash_len.to_bytes(2, byteorder="big"),
            b"".join(block_hashes),
        )
        return decode_lookup_response(self._request(all_frames, deadline))

    def lookup(
        self,
        req_id: str,
        num_tokens: int,
        block_hashes: list[BlockHash],
        non_block: bool = False,
    ) -> MooncakeLookupResult | None:
        """If non_block is True, will return None until the result is ready,
        then cache it until expiry or discard()."""
        now = time.monotonic()
        signature = _lookup_signature(num_tokens, block_hashes)
        state = self._lookups.get(req_id)
        if state is not None and (
            state.signature != signature
            or (
                state.completed_at is not None
                and now - state.completed_at > self._lookup_ttl_s
            )
        ):
            self.discard(req_id)
            state = None
        if state is None:
            # Only new lookups are gated; pending ones are bounded by deadline.
            if not self.circuit_breaker.allow():
                return MooncakeLookupResult(0)
            deadline = now + self._lookup_timeout_s
            state = LookupState(
                future=self.executor.submit(
                    self._lookup, num_tokens, list(block_hashes), deadline
                ),
                signature=signature,
                deadline=deadline,
            )
            self._lookups[req_id] = state
        if state.result is None:
            remaining_s = state.deadline - time.monotonic()
            if non_block and not state.future.done() and remaining_s > 0:
                return None
            try:
                state.result = state.future.result(timeout=max(0, remaining_s))
                self.circuit_breaker.record_success()
            except Exception as e:
                # Expiring queued behind other lookups says nothing about the
                # store; cancel() is True only if the lookup never started.
                if isinstance(e, self._LookupExpired) or state.future.cancel():
                    logger.debug("Mooncake lookup expired for %s", req_id)
                else:
                    self.circuit_breaker.record_failure()
                    logger.error("Mooncake lookup failed for %s: %s", req_id, e)
                state.result = MooncakeLookupResult(0)
        result = state.result
        if not non_block:
            self.discard(req_id)
        return result

    def prefetch(
        self, req_id: str, num_tokens: int, block_hashes: list[BlockHash]
    ) -> bool:
        """Start a lookup for a newly added request; a later lookup(req_id)
        reuses it. At most `lookup_prefetch_limit` prefetches are in flight;
        beyond that, returns False and the scheduler looks up as usual."""
        assert req_id not in self._lookups
        slots = self._prefetch_slots
        if slots is None or not slots.acquire(blocking=False):
            return False
        if not self.circuit_breaker.allow():
            slots.release()
            return False
        try:
            deadline = time.monotonic() + self._lookup_timeout_s
            future = self.executor.submit(
                self._lookup, num_tokens, list(block_hashes), deadline
            )
        except RuntimeError:  # executor shut down
            slots.release()
            return False
        future.add_done_callback(lambda _: slots.release())
        self._lookups[req_id] = LookupState(
            future=future,
            signature=_lookup_signature(num_tokens, block_hashes),
            deadline=deadline,
        )
        return True

    def discard(self, req_id: str) -> None:
        """Drop any cached/in-flight lookup for `req_id` (e.g. on abort)."""
        state = self._lookups.pop(req_id, None)
        if state is not None:
            state.future.cancel()

    def _reset(self) -> bool:
        """Trigger `store.remove_all(force=True)` on worker rank 0.

        Ordering assumption: caller MUST ensure no in-flight Mooncake
        lookups or transfers when invoking reset. In RL workflows this
        holds naturally at the step boundary after weight updates and
        rollout drain. Returns True on ACK, False on NACK or timeout.
        """
        try:
            resp = self._request((RESET_MSG,), time.monotonic() + RESET_TIMEOUT_S)
        except TimeoutError:
            logger.error("Mooncake store reset timed out")
            return False
        return bytes(resp) == RESP_OK

    def reset(self) -> bool:
        success = self.executor.submit(self._reset).result()
        if success:
            for req_id in list(self._lookups):
                self.discard(req_id)
        return success

    def close(self):
        for req_id in list(self._lookups):
            self.discard(req_id)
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
