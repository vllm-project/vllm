# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import contextlib
import itertools
import logging
import os
import queue
import resource
import secrets
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Collection, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import IntEnum
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, Any, Final

import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio
from huggingface_hub.utils import httpx
from numpy.typing import NDArray

from vllm import envs
from vllm.config import KVTransferConfig, VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    TransferTopology,
    get_current_attn_backends,
    sliding_window_transfer_blocks,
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
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    MooncakeBootstrapServer,
    RegisterWorkerPayload,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.rd2h import (
    MooncakeRD2HMetadata,
    MooncakeRD2HScheduler,
    MooncakeRD2HWorker,
    build_rd2h_spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.stats import (
    MooncakeKVConnectorStats,
    MooncakePromMetrics,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    MemoryRegion,
    TransferBackend,
    TransferOp,
    TransferState,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.factory import (
    create_transfer_backend,
    resolve_transfer_engine,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.te import (
    TransferEngineBackend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_engine_registry import (  # noqa: E501
    clear_shared_transfer_engine,
    register_shared_transfer_engine,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_ip, make_zmq_path, make_zmq_socket
from vllm.utils.torch_utils import is_non_overlapping_and_dense
from vllm.utils.vmm_driver import CudaVmmDriver, get_vmm_driver
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.hisparse.runtime import get_hisparse_host_leader_rank
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    KVCacheViews,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager

logger = init_logger(__name__)

_BOOTSTRAP_MAX_ATTEMPTS: Final[int] = 3
_SEND_EXPIRY_CHECK_INTERVAL_S: Final[float] = 1.0
# Wire protocol versions: 0 = request D2D, 1 = layerwise, 2 = RD2H indexed host pull.
_PROTOCOL_VERSION_RD2H: Final[int] = 2
# Decode restarts mint new layout ids, so stale peer layouts pile up. Evicting
# one only costs that peer a LAYOUT_MISS and one layout resend.
_MAX_PEER_LAYOUTS: Final[int] = 1024
# A pull's reply can only arrive on the connection it was sent on: P's ROUTER
# drops replies to a lost connection, and a refused reconnect means nothing
# listens there.
_PULL_LOST_EVENTS: Final[int] = zmq.EVENT_DISCONNECTED | zmq.EVENT_CONNECT_RETRIED
# ZMTP heartbeats also drop the connection to a P worker that stopped
# answering, such as a frozen process or an unreachable host.
_PULL_HEARTBEAT_IVL_MS: Final[int] = 2000
_PULL_HEARTBEAT_TIMEOUT_MS: Final[int] = 10000


def _load_transfer_engine() -> type | None:
    """Imports the classic engine only when the TE backend is selected.

    The TENT module and the engine bundled with older Mooncake releases link
    different asio builds, so loading the classic engine on a TENT worker can
    make `import tent` fail with an undefined symbol.
    """
    try:
        from mooncake.engine import TransferEngine
    except ImportError:
        logger.warning(
            "Please install mooncake by following the instructions at "
            "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "
            "to run VLLM with MooncakeTransferEngine."
        )
        return None
    return TransferEngine


if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
    from vllm.v1.request import Request

WorkerKey = tuple[str, int, int, int]
BlockRuns = dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, ...]]


def _concat_transfer_arrays(chunks: list[NDArray[np.uint64]]) -> NDArray[np.uint64]:
    if not chunks:
        return np.empty(0, dtype=np.uint64)
    if len(chunks) == 1:
        return chunks[0]
    return np.concatenate(chunks)


ReqId = str  # Internal scheduler request ID
TransferId = str  # KV transfer coordination ID (shared by P/D)

# Follow NIXL (`nixl/base_worker.py`): HMA packed pages can put more than one
# KV group on a single allocation. group_index=-1 flattens every group's block
# ids onto that region. Hybrid KV manager assigns distinct ids per group, so
# flatten does not copy the same block twice.
_SHARED_REGION_GROUP_ID = -1


@dataclass(frozen=True, slots=True)
class TransferRegion:
    layer_name: str
    layer_index: int
    base_addr: int
    block_len: int
    kv_block_len: int
    group_index: int = 0
    # Groups that share this allocation. Empty unless group_index is -1.
    shared_group_ids: tuple[int, ...] = ()
    # Byte offset of this view from the start of its block row.
    row_offset: int = 0


def _block_ids_for_region(
    block_ids_by_group: list[list[int]],
    group_index: int,
    shared_group_ids: tuple[int, ...] = (),
) -> list[int]:
    """Follow NIXL `_block_ids_by_region`.

    -1 flattens only the groups that share this allocation. NIXL can flatten
    every group because its packed flag means they all share one storage;
    Mooncake can still have a separate Mamba group in the same request.
    """
    if group_index == _SHARED_REGION_GROUP_ID:
        assert shared_group_ids, "Shared packed region is missing its group ids."
        return list(
            itertools.chain.from_iterable(
                block_ids_by_group[group] for group in shared_group_ids
            )
        )
    assert 0 <= group_index < len(block_ids_by_group), (
        "Transfer region references a missing KV group."
    )
    return list(block_ids_by_group[group_index])


def _contiguous_runs(
    src_ids: np.ndarray, dst_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Start index and length of each run that steps by +1 on both sides."""
    assert len(src_ids) == len(dst_ids), "Source and destination ids must pair up."
    if len(src_ids) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    breaks = np.flatnonzero((np.diff(src_ids) != 1) | (np.diff(dst_ids) != 1)) + 1
    starts = np.concatenate(([0], breaks))
    return starts, np.diff(np.append(starts, len(src_ids)))


def _get_tp_ratio(local_tp_size: int, remote_tp_size: int) -> int:
    """Return the TP ratio used by heterogeneous TP transfer planning.

    Positive values mean one local rank maps into a larger remote KV region.
    Negative values mean one local rank must gather from multiple remote KV
    regions.
    """
    if local_tp_size >= remote_tp_size:
        assert local_tp_size % remote_tp_size == 0, (
            f"Local tensor parallel size {local_tp_size} is not divisible "
            f"by remote tensor parallel size {remote_tp_size}."
        )
        return local_tp_size // remote_tp_size

    assert remote_tp_size % local_tp_size == 0, (
        f"Remote tensor parallel size {remote_tp_size} is not divisible "
        f"by local tensor parallel size {local_tp_size}."
    )
    return -(remote_tp_size // local_tp_size)


def _expand_transfer_regions(
    base_addrs: list[int],
    block_lens: list[int],
    kv_block_lens: list[int],
    layer_names: list[str],
    layer_indices: list[int],
    group_indices: list[int] | None = None,
    shared_group_ids: list[tuple[int, ...]] | None = None,
    row_offsets: list[int] | None = None,
) -> list[TransferRegion]:
    """Expand registered KV tensors into the regions transferred by Mooncake."""
    assert (
        len(base_addrs)
        == len(block_lens)
        == len(kv_block_lens)
        == len(layer_names)
        == len(layer_indices)
    ), (
        "Mooncake transfer regions require matching metadata lengths, got "
        f"base_addrs={len(base_addrs)}, block_lens={len(block_lens)}, "
        f"kv_block_lens={len(kv_block_lens)}, "
        f"layer_names={len(layer_names)}, "
        f"layer_indices={len(layer_indices)}."
    )
    if group_indices is None:
        group_indices = [0] * len(layer_names)
    assert len(group_indices) == len(layer_names), (
        "Mooncake transfer regions require matching group metadata lengths, "
        f"got group_indices={len(group_indices)}, layer_names={len(layer_names)}."
    )
    if shared_group_ids is None:
        shared_group_ids = [() for _ in layer_names]
    assert len(shared_group_ids) == len(layer_names)
    # Missing offsets must not look like row starts, or every run would be
    # promoted to the full row.
    if row_offsets is None:
        row_offsets = [-1] * len(layer_names)
    assert len(row_offsets) == len(layer_names)
    regions: list[TransferRegion] = []
    for (
        base_addr,
        block_len,
        kv_block_len,
        layer_name,
        layer_index,
        group_index,
        region_groups,
        row_offset,
    ) in zip(
        base_addrs,
        block_lens,
        kv_block_lens,
        layer_names,
        layer_indices,
        group_indices,
        shared_group_ids,
        row_offsets,
    ):
        regions.append(
            TransferRegion(
                layer_name=layer_name,
                layer_index=layer_index,
                base_addr=base_addr,
                block_len=block_len,
                kv_block_len=kv_block_len,
                group_index=group_index,
                shared_group_ids=region_groups,
                row_offset=row_offset,
            )
        )
    return regions


def _compute_sender_transfer_plan(
    local_tp_rank: int,
    local_tp_size: int,
    remote_tp_rank: int,
    remote_tp_size: int,
    local_kv_block_len: int,
    remote_kv_block_len: int,
    producer_cache_replicated: bool,
    total_num_kv_heads: int | None = None,
) -> tuple[bool, int, int, int]:
    """Plan one producer-rank to one consumer-rank copy for heterogeneous TP."""
    tp_ratio = _get_tp_ratio(local_tp_size, remote_tp_size)

    if tp_ratio == 1:
        return True, 0, 0, local_kv_block_len

    if total_num_kv_heads is not None:
        consumer_cache_replicated = remote_tp_size > total_num_kv_heads
        if producer_cache_replicated != consumer_cache_replicated:
            local_head_count = max(total_num_kv_heads // local_tp_size, 1)
            local_replica_count = max(local_tp_size // total_num_kv_heads, 1)

            local_head = local_tp_rank * total_num_kv_heads // local_tp_size
            remote_head = remote_tp_rank * total_num_kv_heads // remote_tp_size
            bytes_per_head = local_kv_block_len // local_head_count

            return (
                local_tp_rank % local_replica_count == 0,
                max(remote_head - local_head, 0) * bytes_per_head,
                max(local_head - remote_head, 0) * bytes_per_head,
                bytes_per_head,
            )

    if tp_ratio > 0:
        if producer_cache_replicated:
            return local_tp_rank % tp_ratio == 0, 0, 0, local_kv_block_len
        return (
            True,
            0,
            (local_tp_rank % tp_ratio) * local_kv_block_len,
            local_kv_block_len,
        )

    if producer_cache_replicated:
        return True, 0, 0, local_kv_block_len

    ratio_abs = -tp_ratio
    return (
        True,
        (remote_tp_rank % ratio_abs) * remote_kv_block_len,
        0,
        remote_kv_block_len,
    )


def _can_coalesce_block_transfers(
    local_region_block_len: int,
    remote_region_block_len: int,
    src_region_offset: int,
    dst_region_offset: int,
    transfer_len: int,
) -> bool:
    """Whether a contiguous block group can be emitted as one larger copy."""
    return (
        src_region_offset == 0
        and dst_region_offset == 0
        and transfer_len == local_region_block_len
        and transfer_len == remote_region_block_len
    )


def _validate_asymmetric_region_lengths(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
    local_tp_size: int,
    remote_tp_size: int,
    producer_cache_replicated: bool,
    total_num_kv_heads: int | None = None,
) -> str | None:
    """Validate transfer-region metadata for a fixed producer/consumer pair.

    This checks registered KV regions, not per-request block counts. A region
    corresponds to one registered KV tensor, or one K/V half after expansion
    for layouts that store K and V together.
    """
    if len(local_regions) != len(remote_regions):
        return (
            "Mooncake asymmetric TP requires matching KV region counts between "
            "producer and consumer."
        )

    if total_num_kv_heads is not None:
        # TP ranks beyond the KV-head count replicate existing shards.
        local_tp_size = min(local_tp_size, total_num_kv_heads)
        remote_tp_size = min(remote_tp_size, total_num_kv_heads)
    elif producer_cache_replicated:
        return None

    tp_ratio = _get_tp_ratio(local_tp_size, remote_tp_size)
    for idx, (local_region, remote_region) in enumerate(
        zip(local_regions, remote_regions)
    ):
        if tp_ratio == 1:
            if local_region.kv_block_len != remote_region.kv_block_len:
                return (
                    "Mooncake KV region length mismatch for homogeneous TP at "
                    f"region {idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}."
                )
        elif tp_ratio > 0:
            if remote_region.kv_block_len != local_region.kv_block_len * tp_ratio:
                return (
                    "Mooncake destination KV region length does not match the "
                    "producer TP ratio at region "
                    f"{idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}, tp_ratio={tp_ratio}."
                )
        else:
            ratio_abs = -tp_ratio
            if local_region.kv_block_len != remote_region.kv_block_len * ratio_abs:
                return (
                    "Mooncake source KV region length does not match the "
                    "consumer TP ratio at region "
                    f"{idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}, tp_ratio={tp_ratio}."
                )

    return None


def _align_transfer_regions(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
    *,
    allow_partial_layers: bool = False,
) -> tuple[list[TransferRegion], list[TransferRegion], str | None]:
    """Align KV transfer regions by registered layer-name occurrence.

    PP shards own different layer subsets. Positional matching is therefore
    wrong once producer and consumer have different PP layouts. Multiple
    registered transfer buffers for the same layer are represented by repeated
    layer names and matched by occurrence order.
    """

    def keyed_regions(
        regions: list[TransferRegion],
    ) -> list[tuple[tuple[str, int], TransferRegion]]:
        counts: dict[str, int] = defaultdict(int)
        keyed: list[tuple[tuple[str, int], TransferRegion]] = []
        for region in regions:
            occurrence = counts[region.layer_name]
            counts[region.layer_name] += 1
            keyed.append(((region.layer_name, occurrence), region))
        return keyed

    local_keyed = keyed_regions(local_regions)
    remote_keyed = keyed_regions(remote_regions)
    remote_by_key = dict(remote_keyed)
    aligned_local: list[TransferRegion] = []
    aligned_remote: list[TransferRegion] = []
    for key, local_region in local_keyed:
        remote_region = remote_by_key.get(key)
        if remote_region is None:
            if (
                allow_partial_layers
                and (local_region.layer_name, 0) not in remote_by_key
            ):
                continue
            return (
                [],
                [],
                (
                    "Mooncake producer registered layer has no matching "
                    f"consumer occurrence: {key[0]} occurrence {key[1]}."
                ),
            )
        if local_region.layer_index != remote_region.layer_index:
            return (
                [],
                [],
                (
                    "Mooncake registered layer index mismatch for "
                    f"{local_region.layer_name}: producer="
                    f"{local_region.layer_index}, consumer="
                    f"{remote_region.layer_index}."
                ),
            )
        aligned_local.append(local_region)
        aligned_remote.append(remote_region)

    return aligned_local, aligned_remote, None


def _groups_match(
    local_regions: Sequence[TransferRegion],
    remote_regions: Sequence[TransferRegion],
) -> bool:
    """Whether paired regions can use the ordinary group-indexed planner."""
    return all(
        local.group_index == remote.group_index
        and (
            not local.shared_group_ids
            or not remote.shared_group_ids
            or local.shared_group_ids == remote.shared_group_ids
        )
        for local, remote in zip(local_regions, remote_regions)
    )


def _coalesce_contiguous_transfer_regions(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
    *,
    promote_full_row: bool = False,
) -> tuple[list[TransferRegion], list[TransferRegion]]:
    """Merge aligned packed slices that are adjacent on both sides.

    Page-contiguous views stay addressable by layer name for hetero PP
    (#56033). KV groups overlay one row and must stay separate: each group
    owns a different block-id space. A run that starts at row offset 0 is
    lifted to the full row so consecutive blocks can coalesce.
    """
    if len(local_regions) != len(remote_regions):
        return local_regions, remote_regions

    def adjacent(
        run_start: TransferRegion, prev: TransferRegion, nxt: TransferRegion
    ) -> bool:
        # Page padding sits between unpadded payloads. Allow that gap, but
        # keep the whole run inside the row that `run_start` began. Anchoring
        # on `prev` would slide the bound forward as the run grows.
        return (
            prev.group_index == nxt.group_index
            and prev.shared_group_ids == nxt.shared_group_ids
            and prev.block_len == nxt.block_len
            and prev.base_addr + prev.kv_block_len <= nxt.base_addr
            and nxt.base_addr + nxt.kv_block_len
            <= run_start.base_addr + run_start.block_len
        )

    def span(region: TransferRegion, kv_block_len: int) -> TransferRegion:
        return TransferRegion(
            layer_name=region.layer_name,
            layer_index=region.layer_index,
            base_addr=region.base_addr,
            block_len=region.block_len,
            kv_block_len=kv_block_len,
            group_index=region.group_index,
            shared_group_ids=region.shared_group_ids,
            row_offset=region.row_offset,
        )

    def promote(
        merged_local: list[TransferRegion], merged_remote: list[TransferRegion]
    ) -> tuple[list[TransferRegion], list[TransferRegion]]:
        if not promote_full_row:
            return merged_local, merged_remote
        # Each KV group overlays the row from offset 0. Promoting that run to
        # the full row copies bytes the group's block ids exclusively own.
        # Equal block_len is the row-structure check: both peers packed the
        # same stride, so row_offset does not need a second compare in align.
        promoted_local: list[TransferRegion] = []
        promoted_remote: list[TransferRegion] = []
        for local_region, remote_region in zip(merged_local, merged_remote):
            if (
                local_region.row_offset == 0
                and remote_region.row_offset == 0
                and local_region.block_len == remote_region.block_len
                and local_region.kv_block_len <= local_region.block_len
                and remote_region.kv_block_len <= remote_region.block_len
            ):
                promoted_local.append(span(local_region, local_region.block_len))
                promoted_remote.append(span(remote_region, remote_region.block_len))
            else:
                promoted_local.append(local_region)
                promoted_remote.append(remote_region)
        return promoted_local, promoted_remote

    if len(local_regions) <= 1:
        return promote(list(local_regions), list(remote_regions))

    merged_local: list[TransferRegion] = []
    merged_remote: list[TransferRegion] = []
    run_local = [local_regions[0]]
    run_remote = [remote_regions[0]]

    def flush() -> None:
        if len(run_local) == 1:
            merged_local.append(run_local[0])
            merged_remote.append(run_remote[0])
            return
        for merged, run in ((merged_local, run_local), (merged_remote, run_remote)):
            span_len = run[-1].base_addr + run[-1].kv_block_len - run[0].base_addr
            merged.append(span(run[0], span_len))

    for local_region, remote_region in zip(local_regions[1:], remote_regions[1:]):
        if adjacent(run_local[0], run_local[-1], local_region) and adjacent(
            run_remote[0], run_remote[-1], remote_region
        ):
            run_local.append(local_region)
            run_remote.append(remote_region)
            continue
        flush()
        run_local = [local_region]
        run_remote = [remote_region]
    flush()
    return promote(merged_local, merged_remote)


def _has_opaque_packed_row(
    row_offsets: list[int], kv_block_lens: list[int], block_lens: list[int]
) -> bool:
    """Branch B is one row-sized region at offset 0, so later layer names are gone.

    Page-contiguous views keep kv_block_len below the stride until promotion,
    and promotion happens after this handshake check.
    """
    if (
        not row_offsets
        or len(row_offsets) != len(kv_block_lens)
        or len(row_offsets) != len(block_lens)
    ):
        return False
    return any(
        offset == 0 and length == stride
        for offset, length, stride in zip(row_offsets, kv_block_lens, block_lens)
    )


def _pp_mismatch_hides_packed_layers(
    local_pp_size: int,
    remote_pp_size: int,
    *,
    local_has_opaque_row: bool,
    remote_row_offsets: list[int],
    remote_kv_block_lens: list[int],
    remote_block_lens: list[int],
) -> bool:
    """A row that dropped per-layer names cannot be aligned across PP sizes.

    Either side may be the one that collapsed the row. Matching PP still
    lines up, because both stages keep the same first layer name.
    """
    if local_pp_size == remote_pp_size:
        return False
    return local_has_opaque_row or _has_opaque_packed_row(
        remote_row_offsets, remote_kv_block_lens, remote_block_lens
    )


def _get_tensor_dense_flag(tensor: torch.Tensor) -> bool | None:
    is_dense = getattr(tensor, "is_non_overlapping_and_dense", None)
    if callable(is_dense):
        return bool(is_dense())
    return None


@dataclass(frozen=True)
class TransferRequest:
    """One request's blocks on the two sides of a transfer.

    Attributes:
        key: Request id that a failed transfer is reported with.
        src_block_ids: Per KV group, the blocks that hold the bytes.
        dst_block_ids: Per KV group, the blocks that receive them.

    """

    key: ReqId
    src_block_ids: list[list[int]]
    dst_block_ids: list[list[int]]


def _region_group_ids(region: TransferRegion) -> tuple[int, ...]:
    if region.group_index == _SHARED_REGION_GROUP_ID:
        return region.shared_group_ids
    return (region.group_index,)


def _kernel_split_error(
    local_regions: Sequence[TransferRegion],
    remote_regions: Sequence[TransferRegion],
    local_splits: Sequence[int],
    remote_splits: Sequence[int],
) -> str | None:
    """Verify every aligned region pair uses the same kernel block split."""
    for local_region, remote_region in zip(local_regions, remote_regions, strict=True):
        local_gids = _region_group_ids(local_region)
        remote_gids = _region_group_ids(remote_region)
        if not local_gids or len(local_gids) != len(remote_gids):
            return (
                f"Mooncake transfer group mismatch for {local_region.layer_name}: "
                f"local={local_gids}, remote={remote_gids}."
            )
        for local_gid, remote_gid in zip(local_gids, remote_gids, strict=True):
            if not (0 <= local_gid < len(local_splits)) or not (
                0 <= remote_gid < len(remote_splits)
            ):
                return (
                    f"Mooncake missing kernel block split for "
                    f"{local_region.layer_name}: local={list(local_splits)}, "
                    f"remote={list(remote_splits)}."
                )
            local_split = local_splits[local_gid]
            remote_split = remote_splits[remote_gid]
            if local_split <= 0 or remote_split <= 0 or local_split != remote_split:
                return (
                    f"Mooncake requires matching kernel block splits for "
                    f"{local_region.layer_name}: local={local_split}, "
                    f"remote={remote_split}."
                )
    return None


def _kernel_block_ids(
    block_ids: list[list[int]],
    blocks_per_logical: Sequence[int],
) -> list[list[int]]:
    """Expand logical block ids to the kernel blocks that serve them."""
    return [
        group
        if blocks == 1 or not group
        else (np.array(group)[:, None] * blocks + np.arange(blocks).reshape(1, -1))
        .reshape(-1)
        .tolist()
        for blocks, group in zip(blocks_per_logical, block_ids, strict=True)
    ]


def _drop_mamba_placeholders(
    block_ids: list[list[int]], group_specs: Sequence["KVCacheGroup"]
) -> list[list[int]]:
    """Drop null blocks, which are prefix-cache placeholders without state."""
    return [
        (
            [block_id for block_id in group if block_id != NULL_BLOCK_ID]
            if issubclass(group_specs[index].manager_cls, MambaManager)
            else group
        )
        for index, group in enumerate(block_ids)
    ]


def _grouped_block_pairs(
    src_block_ids: list[list[int]],
    dst_block_ids: list[list[int]],
    group_specs: Sequence["KVCacheGroup"],
    blocks_per_logical: Sequence[int],
) -> tuple[list[list[int]], list[list[int]], str | None]:
    """Trim both sides to the blocks this transfer covers, then expand them."""
    src_groups = _drop_mamba_placeholders(src_block_ids, group_specs)
    dst_groups = _drop_mamba_placeholders(dst_block_ids, group_specs)
    trimmed_src: list[list[int]] = []
    trimmed_dst: list[list[int]] = []
    for src_group, dst_group in zip(src_groups, dst_groups):
        if len(src_group) < len(dst_group):
            return [], [], "P num blocks less than D"
        if len(src_group) > len(dst_group):
            # The destination already holds a prefix of the request, so the
            # transfer covers the source's last blocks.
            src_group = src_group[-len(dst_group) :] if dst_group else []
        trimmed_src.append(src_group)
        trimmed_dst.append(dst_group)
    # Normalize before kernel expansion so _contiguous_runs can coalesce the
    # resulting ascending kernel runs.
    for index, (src_group, dst_group) in enumerate(zip(trimmed_src, trimmed_dst)):
        if src_group:
            trimmed_src[index], trimmed_dst[index] = _normalize_paired_block_order(
                src_group, dst_group
            )
    return (
        _kernel_block_ids(trimmed_src, blocks_per_logical),
        _kernel_block_ids(trimmed_dst, blocks_per_logical),
        None,
    )


def _region_mapped_pair(
    src_block_ids: list[list[int]],
    dst_block_ids: list[list[int]],
    src_region: TransferRegion,
    dst_region: TransferRegion,
) -> tuple[list[int], list[int], str | None]:
    """Pick the blocks one source and destination region pair maps to."""
    source_group = src_region.group_index
    destination_group = dst_region.group_index
    if source_group < 0 or destination_group < 0:
        return [], [], "Opaque groups cannot use region-mapped planning"
    if not (
        0 <= source_group < len(src_block_ids)
        and 0 <= destination_group < len(dst_block_ids)
    ):
        return [], [], "Region-mapped imports reference a missing KV group"
    src_ids = src_block_ids[source_group]
    dst_ids = dst_block_ids[destination_group]
    if len(src_ids) < len(dst_ids):
        return [], [], "Producer has fewer pages than the destination"
    if any(block <= 0 for block in src_ids + dst_ids):
        return [], [], "Region-mapped imports cannot transfer null pages"
    src_ids = src_ids[-len(dst_ids) :] if dst_ids else []
    src_ids, dst_ids = _normalize_paired_block_order(src_ids, dst_ids)
    return src_ids, dst_ids, None


def plan_transfer_descriptors(
    requests: Sequence[TransferRequest],
    *,
    src_regions: Sequence[TransferRegion],
    dst_regions: Sequence[TransferRegion],
    group_specs: Sequence["KVCacheGroup"],
    blocks_per_logical: Sequence[int],
    plan: Callable[[TransferRegion, TransferRegion], tuple[bool, int, int, int]],
) -> tuple[
    NDArray[np.uint64],
    NDArray[np.uint64],
    NDArray[np.uint64],
    list[ReqId],
    str | None,
]:
    """Plan one transfer per request into source and destination descriptors.

    The source side holds the bytes: the prefiller in both connector modes, so
    a push plans from its local regions and a pull from the peer's. Pairing
    covers both handshakes: group-indexed regions, and the region-mapped
    regions of a HiSparse producer.

    Args:
        requests: Requests to transfer, each carrying both sides' block ids.
        src_regions: Aligned regions of the side that holds the bytes.
        dst_regions: Aligned regions of the side that receives them.
        group_specs: KV cache groups of the local worker.
        blocks_per_logical: Kernel blocks that serve one logical block, per
            KV cache group.
        plan: Callback returning whether to transfer at all, the source byte
            offset, the destination byte offset and the copy length.

    Returns:
        Source pointers, destination pointers, copy lengths, the request ids
        that cannot be transferred, and the reason for those failures.

    """
    src_chunks: list[NDArray[np.uint64]] = []
    dst_chunks: list[NDArray[np.uint64]] = []
    length_chunks: list[NDArray[np.uint64]] = []
    err_reqs: list[ReqId] = []
    err_msg: str | None = None
    groups_match = _groups_match(src_regions, dst_regions)

    for request in requests:
        if not any(request.dst_block_ids):
            # No blocks to copy: the transfer only releases the source's blocks.
            continue

        if groups_match:
            if len(request.src_block_ids) != len(request.dst_block_ids):
                logger.error(
                    "req %s: KV group count mismatch: src=%d, dst=%d",
                    request.key,
                    len(request.src_block_ids),
                    len(request.dst_block_ids),
                )
                err_reqs.append(request.key)
                err_msg = err_msg or "KV group count mismatch"
                continue
            if len(request.dst_block_ids) != len(group_specs):
                logger.error(
                    "req %s: KV group count mismatch: request=%d, local=%d",
                    request.key,
                    len(request.dst_block_ids),
                    len(group_specs),
                )
                err_reqs.append(request.key)
                err_msg = err_msg or "KV group count mismatch"
                continue
            src_groups, dst_groups, error = _grouped_block_pairs(
                request.src_block_ids,
                request.dst_block_ids,
                group_specs,
                blocks_per_logical,
            )
        else:
            # Region-mapped peers can hold a different number of groups; the
            # region group indices say which pair feeds which.
            src_groups = request.src_block_ids
            dst_groups = request.dst_block_ids
            error = None
        if error is not None:
            logger.error("req %s: %s", request.key, error)
            err_reqs.append(request.key)
            err_msg = err_msg or error
            continue

        # Regions of one group pair share block ids; pair them once.
        runs: dict[tuple, tuple[np.ndarray, ...]] = {}
        request_src: list[NDArray[np.uint64]] = []
        request_dst: list[NDArray[np.uint64]] = []
        request_len: list[NDArray[np.uint64]] = []
        for src_region, dst_region in zip(src_regions, dst_regions):
            group_key = (
                src_region.group_index,
                src_region.shared_group_ids,
                dst_region.group_index,
                dst_region.shared_group_ids,
            )
            pair = runs.get(group_key)
            if pair is None:
                if groups_match:
                    src_ids = _block_ids_for_region(
                        src_groups,
                        src_region.group_index,
                        src_region.shared_group_ids,
                    )
                    dst_ids = _block_ids_for_region(
                        dst_groups,
                        dst_region.group_index,
                        src_region.shared_group_ids,
                    )
                else:
                    src_ids, dst_ids, error = _region_mapped_pair(
                        src_groups, dst_groups, src_region, dst_region
                    )
                    if error is not None:
                        break
                src_array = np.asarray(src_ids, dtype=np.int64)
                dst_array = np.asarray(dst_ids, dtype=np.int64)
                pair = (src_array, dst_array, *_contiguous_runs(src_array, dst_array))
                runs[group_key] = pair
            src_ids, dst_ids, run_starts, run_lens = pair
            if len(dst_ids) == 0:
                continue

            should_transfer, src_offset, dst_offset, transfer_len = plan(
                src_region, dst_region
            )
            if not should_transfer:
                # A replicated source cache: another rank holds these bytes.
                continue

            assert src_offset + transfer_len <= src_region.kv_block_len, (
                "Computed transfer offset exceeds the source KV block size."
            )
            assert dst_offset + transfer_len <= dst_region.kv_block_len, (
                "Computed transfer offset exceeds the destination KV block size."
            )
            # Collapse a contiguous block run into one larger descriptor when
            # every block in it copies the same byte range.
            if _can_coalesce_block_transfers(
                local_region_block_len=src_region.block_len,
                remote_region_block_len=dst_region.block_len,
                src_region_offset=src_offset,
                dst_region_offset=dst_offset,
                transfer_len=transfer_len,
            ):
                src_ids = src_ids[run_starts]
                dst_ids = dst_ids[run_starts]
                request_len.append(run_lens.astype(np.uint64) * np.uint64(transfer_len))
            else:
                request_len.append(np.full(len(src_ids), transfer_len, dtype=np.uint64))
            request_src.append(
                src_ids.astype(np.uint64) * np.uint64(src_region.block_len)
                + np.uint64(src_region.base_addr + src_offset)
            )
            request_dst.append(
                dst_ids.astype(np.uint64) * np.uint64(dst_region.block_len)
                + np.uint64(dst_region.base_addr + dst_offset)
            )

        if error is not None:
            logger.error("req %s: %s", request.key, error)
            err_reqs.append(request.key)
            err_msg = err_msg or error
            continue
        src_chunks.extend(request_src)
        dst_chunks.extend(request_dst)
        length_chunks.extend(request_len)

    if not src_chunks:
        empty = np.empty(0, dtype=np.uint64)
        return empty, empty.copy(), empty.copy(), err_reqs, err_msg
    return (
        np.concatenate(src_chunks),
        np.concatenate(dst_chunks),
        np.concatenate(length_chunks),
        err_reqs,
        err_msg,
    )


class MooncakeXferMetadata(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    remote_hostname: str
    remote_port: int
    remote_tp_size: int
    remote_tp_rank: int
    req_blocks: dict[ReqId, tuple[TransferId, list[list[int]]]]
    kv_caches_base_addr: list[int]
    block_lens: list[int]
    kv_block_lens: list[int]
    registered_layer_names: list[str] = msgspec.field(default_factory=list)
    registered_layer_indices: list[int] = msgspec.field(default_factory=list)
    registered_group_indices: list[int] = msgspec.field(default_factory=list)
    # Parallel to registered regions. Each entry is the groups that share
    # that region. Empty means the peer did not send the field.
    registered_shared_group_ids: list[list[int]] = msgspec.field(default_factory=list)
    # Byte offset of each registered view from its block row. -1 means the
    # peer did not send the field, so the run must not be promoted.
    registered_row_offsets: list[int] = msgspec.field(default_factory=list)
    remote_pp_size: int = 1
    # Whether the sending worker's KV cache is replicated across its TP ranks.
    # Only a reader that plans the copy itself needs this.
    producer_cache_replicated: bool = False
    # Random per register_kv_caches, so ids never repeat across restarts.
    # 0 means the peer sends the layout on every pull.
    layout_id: int = 0
    requires_draft_context_kv: bool = False
    # Prefiller's read-lease timeout (seconds), sent to pull readers with its
    # layout so they renew fast enough even if their local timeout is longer.
    read_lease_timeout_s: float | None = None

    remote_engine_id: str = ""
    remote_pp_rank: int = 0
    remote_pcp_rank: int = 0
    remote_pcp_size: int = 1
    cache_specs: dict[str, str] = msgspec.field(default_factory=dict)
    logical_block_size: int = 0
    # Kernel blocks per logical block, per transfer group, as this worker's
    # cache packs them.
    physical_blocks_per_group: list[int] = msgspec.field(default_factory=list)
    protocol_version: int = 0
    # Per-request token counts assigned to this connector by D's scheduler.
    # Independent of layout caching; zero means a release-only notification.
    req_num_external_tokens: dict[ReqId, int] = msgspec.field(default_factory=dict)
    # RD2H pulls only (protocol_version == _PROTOCOL_VERSION_RD2H): exact
    # logical producer block indices per transfer group, plus per-group block
    # sizes sent with the layout so P validates block-size agreement once.
    req_src_block_indices: dict[ReqId, list[list[int]]] = msgspec.field(
        default_factory=dict
    )
    rd2h_block_sizes: list[int] = msgspec.field(default_factory=list)

    @property
    def worker_key(self) -> WorkerKey:
        return (
            self.remote_engine_id,
            self.remote_tp_rank,
            self.remote_pp_rank,
            self.remote_pcp_rank,
        )


class MooncakeXferResponseStatus(IntEnum):
    # Transfer finished
    FINISH = 0
    # Continue to receive
    CONTINUE = 1
    # Something wrong, see err_msg
    ERROR = 2
    # P does not hold the layout for this layout_id; resend it.
    # Only sent for pulls with a nonzero layout_id and no layout.
    LAYOUT_MISS = 3


class MooncakeXferResponse(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    status: MooncakeXferResponseStatus
    ok_reqs: list[ReqId] | None = None
    err_reqs: list[ReqId] | None = None
    err_msg: str | None = None
    # A pull answer: the prefiller's regions when the reader asked for them,
    # and the blocks it resolved for this wave.
    metadata: MooncakeXferMetadata | None = None
    # The pull's layout_id once P holds that layout. D omits the layout only
    # after seeing it, so a P that predates this field always gets it.
    layout_id: int = 0
    covered_layers: list[str] = msgspec.field(default_factory=list)
    # Producer KV checksums of ok_reqs, keyed by decode req id.
    kv_checksums: dict[ReqId, bytes] | None = None


class MooncakeLeaseHeartbeat(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    """Sent by D to renew P's lease on KV blocks that D has not pulled yet.

    It shares P's side channel with pulls. A pull decodes as a heartbeat with
    no transfer ids, because msgspec skips the fields it does not know.
    """

    lease_transfer_ids: list[TransferId] = msgspec.field(default_factory=list)


@dataclass(slots=True)
class LeaseHeartbeat:
    """Transfers that one P engine holds for this D engine under a lease."""

    remote_bootstrap_addr: str
    transfer_ids: list[TransferId]


def _get_kv_lease_duration(kv_transfer_config: KVTransferConfig) -> float | None:
    """Return `kv_lease_duration` in seconds, or None when leases are off."""
    duration = kv_transfer_config.get_from_extra_config("kv_lease_duration", None)
    if duration is None:
        return None
    duration = float(duration)
    if duration <= 0:
        raise ValueError(f"kv_lease_duration must be positive, got {duration}.")
    return duration


@dataclass(slots=True)
class PullReqMeta:
    d_req_id: ReqId
    transfer_id: TransferId
    local_block_ids: list[list[int]]
    remote_engine_id: EngineId
    remote_bootstrap_addr: str
    # Set expire time to avoid infinitely sending requests.
    expire_time: float = float("inf")
    # Designed for one D pairing to multiple P
    pull_tasks_count: int = 0
    # A failure is sticky; still settle later peer results before releasing
    # destination blocks to prevent write-after-free from delayed peer writes.
    failed: bool = False
    # RD2H only: stage-1 pull job id and exact producer block indices. Pulls
    # with a job id settle via RD2H worker metadata, never finished_recving.
    rd2h_job_id: int | None = None
    src_block_indices: list[list[int]] | None = None
    num_external_tokens: int = 0


@dataclass(slots=True)
class SendBlockMeta:
    p_req_id: ReqId
    transfer_id: TransferId
    local_block_ids: list[list[int]]
    ready: asyncio.Event
    expire_time: float = float("inf")
    need_send: int = 0
    sent: int = 0
    sending: int = 0
    # Set when the prefiller drops the transfer, so a connector whose peer
    # waits for these blocks stops waiting instead of running into its own
    # timeout.
    aborted: asyncio.Event = field(default_factory=asyncio.Event)
    kv_checksums: bytes | None = None


class MooncakeConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        # Use (engine_id, dp_rank) to group reqs with same dp.
        # See comments in MooncakeBootstrapServer.
        self.reqs_to_recv: dict[EngineId, dict[ReqId, PullReqMeta]] = defaultdict(dict)
        self.reqs_to_send: dict[ReqId, tuple[TransferId, list[list[int]]]] = {}
        self.reqs_not_processed: set[TransferId] = set()
        # KV checksums of finished reqs_to_send, sent to D with their KV.
        self.kv_checksums: dict[ReqId, bytes] = {}
        # D side: lease renewals to send this step, by remote P engine.
        self.lease_heartbeats: dict[EngineId, LeaseHeartbeat] = {}
        # RD2H pulls into host DRAM and stage-2 host-to-device loads.
        self.rd2h = MooncakeRD2HMetadata()
        self.requests: tuple[PushReqMeta, ...] = ()
        self.aborted_reqs: dict[ReqId, TransferId] = {}
        self.finished_req_ids: set[str] = set()
        self.preempted_req_ids: set[str] = set()

    def add_new_req(
        self,
        request_id: ReqId,
        local_block_ids: list[list[int]],
        kv_transfer_params: dict[str, Any],
        load_remote_cache: bool = True,
        num_external_tokens: int = 0,
    ):
        transfer_id = kv_transfer_params["transfer_id"]
        if load_remote_cache:
            remote_engine_id = kv_transfer_params["remote_engine_id"]
            self.reqs_to_recv[remote_engine_id][request_id] = PullReqMeta(
                d_req_id=request_id,
                local_block_ids=local_block_ids,
                remote_engine_id=remote_engine_id,
                remote_bootstrap_addr=kv_transfer_params["remote_bootstrap_addr"],
                transfer_id=transfer_id,
                num_external_tokens=num_external_tokens,
            )
        else:
            self.reqs_to_send[request_id] = (transfer_id, local_block_ids)


def _drain(items: set[ReqId]) -> set[ReqId]:
    """Empty a set that other threads may be adding to."""
    drained: set[ReqId] = set()
    while items:
        drained.add(items.pop())
    return drained


def _use_layerwise(config: KVTransferConfig | None) -> bool:
    assert config is not None
    mode = config.get_from_extra_config("transfer_mode", "request")
    if mode not in ("request", "layerwise"):
        raise ValueError("Mooncake transfer_mode must be request or layerwise")
    return mode == "layerwise"


def _get_layerwise_transfer_interval(config: KVTransferConfig) -> int:
    interval = config.get_from_extra_config("layerwise_transfer_interval", 1)
    if type(interval) is not int or interval < 1:
        raise ValueError(
            "Mooncake layerwise_transfer_interval must be a positive integer"
        )
    return interval


def _validate_layerwise_config(
    vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: "KVCacheConfig"
) -> None:
    transfer = vllm_config.kv_transfer_config
    if transfer is None or transfer.kv_role not in ("kv_producer", "kv_consumer"):
        raise ValueError(
            "Layerwise requires a fixed kv_role: kv_producer (P) or "
            "kv_consumer (D). kv_both and role switching are not supported."
        )

    if (
        transfer.is_kv_producer
        and vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
    ):
        raise ValueError(
            "Layerwise P requires per-layer Python hooks and cannot use FULL "
            "CUDA graphs. Use PIECEWISE or eager mode on kv_producer."
        )
    if kv_cache_config.hisparse_host_num_blocks is not None:
        raise ValueError("Layerwise does not support HiSparse")
    _get_layerwise_transfer_interval(transfer)
    parallel = vllm_config.parallel_config
    if parallel.decode_context_parallel_size != 1:
        raise ValueError("Layerwise does not support DCP now.")


@dataclass(frozen=True)
class _BlockSlice:
    source: tuple[int, ...]
    destination: tuple[int, ...]
    end_tokens: int


def _build_pending_block_slice(
    source: Sequence[int],
    destination: Sequence[int],
    token_end: int,
    available: int,
    sent: int | None,
    block_size: int,
    final: bool,
    token_start: int | None = None,
) -> _BlockSlice | None:
    """Build the ready, unsent block slice and validate the D suffix offset."""
    if not destination:
        return None
    target = (token_end + block_size - 1) // block_size
    offset = target - len(destination)
    if offset < 0:
        raise ValueError("D requests more blocks than the handoff contains")
    if token_start is not None:
        if not 0 <= token_start <= token_end:
            raise ValueError("D transfer start is outside the P handoff range")
        if token_start % block_size:
            raise ValueError("D transfer start must align to the cache block size")
        start_block = token_start // block_size
        if start_block != offset:
            raise ValueError(
                "D external token count disagrees with destination blocks: "
                f"token start block={start_block}, block-table start={offset}"
            )
        offset = start_block
    end = min(target, (available + (block_size - 1 if final else 0)) // block_size)
    start = offset if sent is None else sent // block_size
    if end <= start:
        return None
    src = tuple(source[start:end])
    dst = tuple(destination[start - offset : end - offset])
    if len(src) != end - start or len(dst) != len(src):
        raise ValueError("Incomplete source/destination block mapping")
    return _BlockSlice(src, dst, end * block_size)


def _build_window_block_slice(
    source: Sequence[int],
    destination: Sequence[int],
    token_end: int,
    block_size: int,
    null_block: int,
) -> _BlockSlice:
    """Align a clipped destination suffix without compacting logical null slots."""
    target = (token_end + block_size - 1) // block_size
    offset = target - len(destination)
    if offset < 0:
        raise ValueError("Window exceeds the handoff block table")
    src, dst = [], []
    for index, block in enumerate(destination, offset):
        if block == null_block:
            continue
        if index >= len(source) or source[index] == null_block:
            raise ValueError("Required window block was retired on producer")
        src.append(source[index])
        dst.append(block)
    return _BlockSlice(tuple(src), tuple(dst), target * block_size)


def _build_state_block_slice(
    source: Sequence[int],
    destination: Sequence[int],
    token_end: int,
    null_block: int,
    num_speculative_blocks: int = 0,
) -> _BlockSlice:
    """Pair resident states, excluding speculative scratch and placeholders."""
    if num_speculative_blocks:
        if min(len(source), len(destination)) <= num_speculative_blocks:
            raise ValueError("Producer/consumer is missing a recurrent state slot")
        source = source[:-num_speculative_blocks]
        destination = destination[:-num_speculative_blocks]
    src = tuple(block for block in source if block != null_block)
    dst = tuple(block for block in destination if block != null_block)
    if len(src) < len(dst):
        raise ValueError("Producer is missing required recurrent state slots")
    return _BlockSlice(src[-len(dst) :] if dst else (), dst, token_end)


@dataclass(frozen=True)
class PushReqMeta:
    req_id: str
    transfer_id: str
    block_ids: tuple[tuple[int, ...], ...]
    scheduled_end_tokens: int
    num_prompt_tokens: int
    num_computed_tokens: int = 0


@dataclass(frozen=True)
class Destination:
    remote_req_id: str
    meta: MooncakeXferMetadata
    layout: "PeerLayout"
    required_layers: tuple[str, ...]


@dataclass
class RequestState:
    """Mutable P state; only the model thread may access it."""

    transfer_id: str
    req_id: str | None = None
    block_ids: tuple[tuple[int, ...], ...] = ()
    scheduled_end_tokens: int = 0
    num_prompt_tokens: int = 0
    inference_finished: bool = False
    transfer_finished: bool = False
    preempted: bool = False
    sent_tokens: dict[tuple[WorkerKey, str], int] = field(default_factory=dict)
    available_tokens: dict[int, int] = field(default_factory=dict)
    sealed: bool = False
    error: str | None = None
    ack_scheduled_workers: set[WorkerKey] = field(default_factory=set)
    cancel_ack: threading.Event = field(default_factory=threading.Event)
    deadline: float = float("inf")
    destinations: dict[WorkerKey, Destination] = field(default_factory=dict)

    @property
    def is_final_chunk(self) -> bool:
        return self.scheduled_end_tokens >= self.num_prompt_tokens

    def mark_preempted(self) -> None:
        self.preempted = True
        self.sent_tokens.clear()
        self.available_tokens.clear()
        self.sealed = False

    def update_from_metadata(self, metadata: PushReqMeta) -> None:
        """Apply the current prefill step's request metadata."""
        self.req_id = metadata.req_id
        self.block_ids = metadata.block_ids
        self.scheduled_end_tokens = metadata.scheduled_end_tokens
        self.num_prompt_tokens = metadata.num_prompt_tokens
        self.preempted = False
        self.inference_finished = False
        # The send timeout starts when the scheduler publishes finished prefill.
        self.deadline = float("inf")


@dataclass(frozen=True)
class SendTask:
    """Block snapshot retaining the destination's registered layout."""

    transfer_id: str
    destination: Destination
    kv_cache_name: str
    block_ids: tuple[tuple[int, ...], ...]
    remote_block_ids: tuple[tuple[int, ...], ...]
    end_tokens: int


@dataclass
class SendResult:
    progress: list[tuple[str, WorkerKey, str, int]] = field(default_factory=list)


@dataclass(frozen=True)
class PeerLayout:
    regions_by_layer: dict[str, tuple[list[TransferRegion], list[TransferRegion]]]
    remote_group_by_layer: dict[str, int]
    remote_kv_cache_names: dict[int, list[str]]
    covered_layers: list[str]
    expected_workers: frozenset[WorkerKey]


@dataclass
class DecodeBatch:
    """Sender-loop-owned socket and pending ACKs for one ready message."""

    identity: bytes
    sock: zmq.asyncio.Socket
    pending: dict[str, str]
    layout_id: int
    layout: PeerLayout
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class MooncakeLayerwiseRequestHandler:
    """Handle layerwise D-ready requests and completion replies across threads.

    Sender-loop owns sockets, ACK contexts and the layout LRU. The queue
    publishes destinations whose layouts remain alive through task references.
    """

    def __init__(self, worker: "MooncakeConnectorWorker") -> None:
        self._worker = worker
        self._ack_contexts: dict[tuple[str, WorkerKey], DecodeBatch] = {}
        self._layouts: OrderedDict[tuple[Any, ...], PeerLayout] = OrderedDict()
        self._retired: dict[str, float] = {}
        self.send_ready_queue: SimpleQueue[Destination] = SimpleQueue()

    def get_decode_ready_requests(self) -> Iterator[Destination]:
        """Yield and remove queued D-ready metadata without waiting for new messages."""
        while True:
            try:
                yield self.send_ready_queue.get_nowait()
            except Empty:
                return

    def retire(self, transfer_id: str, deadline: float) -> None:
        now = time.monotonic()
        self._retired = {key: end for key, end in self._retired.items() if end > now}
        self._retired[transfer_id] = deadline

    def schedule_completion_ack(
        self,
        transfer_id: str,
        worker_key: WorkerKey,
        error: str | None,
        sends: tuple[Future[SendResult], ...] = (),
        cancel_ack: threading.Event | None = None,
    ) -> None:
        """Model thread: schedule an ACK without touching the ZMQ socket."""
        future = asyncio.run_coroutine_threadsafe(
            self._complete_after_sends(
                transfer_id, worker_key, error, sends, cancel_ack
            ),
            self._worker.sender_loop,
        )
        future.add_done_callback(self._log_ack_result)

    async def _complete_after_sends(
        self,
        transfer_id: str,
        worker_key: WorkerKey,
        error: str | None,
        sends: tuple[Future[SendResult], ...],
        cancel_ack: threading.Event | None,
    ) -> None:
        # wrap_future wakes this loop on completion without occupying a sender
        # thread or depending on another model-thread poll. A failed send must
        # never produce a success ACK; the model thread also fails closed.
        if sends:
            await asyncio.gather(*(asyncio.wrap_future(send) for send in sends))
        if cancel_ack is None or not cancel_ack.is_set():
            await self._send_completion_ack(transfer_id, worker_key, error)

    @staticmethod
    def _log_ack_result(future: Future[None]) -> None:
        """Completion callback: log failures without accessing request state."""
        try:
            future.result()
        except Exception:
            logger.exception("Failed to deliver layerwise completion ACK")

    async def receive_decode_ready(
        self,
        identity: bytes,
        sock: zmq.asyncio.Socket,
        meta: MooncakeXferMetadata,
    ) -> None:
        """Register D-ready and release the listener worker immediately."""
        worker = self._worker
        if meta.logical_block_size != worker.logical_block_size:
            raise ValueError("Layerwise peers require equal logical block sizes")
        if meta.remote_tp_rank not in worker.transfer_topo.handshake_target_ranks(
            meta.remote_tp_size
        ):
            raise ValueError("D TP rank does not pair with this P worker")
        key = (meta.worker_key, worker._peer_layout_key(meta), meta.remote_pcp_size)
        layout = self._layouts.get(key) if meta.layout_id else None
        if layout is None:
            if not meta.kv_caches_base_addr:
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.LAYOUT_MISS
                )
                await sock.send_multipart(
                    (identity, self._worker._encoder.encode(response))
                )
                return
            local, remote = worker._prepare_layerwise_regions(meta)
            regions_by_layer: dict[
                str, tuple[list[TransferRegion], list[TransferRegion]]
            ] = {}
            for p, d in zip(local, remote):
                pair = regions_by_layer.setdefault(p.layer_name, ([], []))
                pair[0].append(p)
                pair[1].append(d)
            remote_groups: dict[str, int] = {}
            for name, group in zip(
                meta.registered_layer_names, meta.registered_group_indices
            ):
                if remote_groups.setdefault(name, group) != group:
                    raise ValueError(f"Ambiguous remote group for {name}")
            remote_kv_cache_names: dict[int, list[str]] = {}
            for name in regions_by_layer:
                remote_kv_cache_names.setdefault(
                    worker._layer_index_by_name[name], []
                ).append(name)
            layout = PeerLayout(
                regions_by_layer,
                remote_groups,
                remote_kv_cache_names,
                sorted(regions_by_layer),
                frozenset(
                    (meta.remote_engine_id, tp, pp, pcp)
                    for tp in worker.transfer_topo.handshake_target_ranks(
                        meta.remote_tp_size
                    )
                    for pp in range(meta.remote_pp_size)
                    for pcp in range(meta.remote_pcp_size)
                ),
            )
            if meta.layout_id:
                self._layouts[key] = layout
                while len(self._layouts) > _MAX_PEER_LAYOUTS:
                    self._layouts.popitem(last=False)
        else:
            self._layouts.move_to_end(key)
        pending: dict[str, str] = {}
        for req_id, (transfer_id, _) in meta.req_blocks.items():
            if (transfer_id, meta.worker_key) in self._ack_contexts:
                raise ValueError("Duplicate D-ready for this transfer and worker")
            pending[transfer_id] = req_id
        if not pending:
            response = MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH)
            await sock.send_multipart(
                (identity, self._worker._encoder.encode(response))
            )
            return
        batch = DecodeBatch(identity, sock, pending, meta.layout_id, layout)
        for transfer_id, req_id in list(pending.items()):
            blocks = meta.req_blocks[req_id][1]
            required_layers = tuple(
                name
                for name in layout.regions_by_layer
                if blocks and blocks[layout.remote_group_by_layer[name]]
            )
            self._ack_contexts[transfer_id, meta.worker_key] = batch
            if self._retired.get(transfer_id, 0) > time.monotonic():
                await self._send_completion_ack(
                    transfer_id, meta.worker_key, "P transfer already retired"
                )
                continue
            self.send_ready_queue.put(
                Destination(req_id, meta, layout, required_layers)
            )

    async def _send_completion_ack(
        self, transfer_id: str, worker_key: WorkerKey, error: str | None
    ) -> None:
        batch = self._ack_contexts.pop((transfer_id, worker_key), None)
        if batch is None:
            return
        async with batch.lock:
            req_id = batch.pending.pop(transfer_id)
            response = MooncakeXferResponse(
                covered_layers=batch.layout.covered_layers,
                status=(
                    MooncakeXferResponseStatus.CONTINUE
                    if batch.pending
                    else MooncakeXferResponseStatus.FINISH
                ),
                ok_reqs=[req_id] if error is None else None,
                err_reqs=[req_id] if error is not None else None,
                err_msg=error,
                layout_id=batch.layout_id,
            )
            await batch.sock.send_multipart(
                (batch.identity, self._worker._encoder.encode(response))
            )


class MooncakeBaseConnector(KVConnectorBase_V1, SupportsHMA):
    """Connector API shared by the Mooncake push and pull connectors.

    Both modes drive the same scheduler; each supplies the worker for its
    transfer direction.
    """

    _cache_hit_source = CacheHitSource.P2P

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        # Registers the device KV cache with an RDMA engine.
        return KVCacheAccess.REGISTERS

    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config: KVTransferConfig) -> bool:
        # Blocks are copied whole from the producer's KV cache, which its own
        # cache writer filled. That is canonical only if the producer runs the
        # same build, KV cache dtype and attention config, so the operator
        # opts in.
        extra_config = kv_transfer_config.kv_connector_extra_config
        return extra_config.get("canonical_kv") is True

    @property
    def supports_transfer_polling(self) -> bool:
        # Keep layerwise completion accounting on its existing step path.
        return not self._layerwise

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        # A decode pulls the unhashed blocks of every transfer group, so the
        # recurrent-state slot arrives even when the attention prefix is local.
        # Roles that prefill locally keep the lookup that finds the shared
        # prefix boundary.
        return self._pulls_mamba_state

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
        *,
        rd2h_spec: Any = None,
    ):
        self._layerwise = _use_layerwise(vllm_config.kv_transfer_config)
        if self._layerwise:
            _validate_layerwise_config(vllm_config, role, kv_cache_config)
        parallel = vllm_config.parallel_config
        if parallel.prefill_context_parallel_size > 1:
            if parallel.decode_context_parallel_size != 1:
                raise ValueError("Mooncake PCP requires complete KV replicas (DCP=1).")
            if role == KVConnectorRole.WORKER:
                transfer = vllm_config.kv_transfer_config
                assert transfer is not None
                transfer.engine_id = get_pcp_group().broadcast_object(
                    transfer.engine_id, src=0
                )
        super().__init__(vllm_config, role, kv_cache_config)

        assert vllm_config.kv_transfer_config is not None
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
        self.connector_worker: MooncakeConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            assert kv_cache_config is not None, (
                "kv_cache_config is required for SCHEDULER role"
            )
            self.connector_scheduler = MooncakeConnectorScheduler(
                vllm_config, self.engine_id, kv_cache_config, rd2h_spec=rd2h_spec
            )

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig):
        if vllm_config.model_config is None:
            # This fallback mostly exists for unit tests that instantiate the
            # connector without a fully populated model config.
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
    ) -> MooncakeConnectorMetadata:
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

    def reset_cache(self) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.reset_cache()

    def has_pending_push_work(self) -> bool:
        if self.connector_scheduler is None:
            return False
        return self.connector_scheduler.has_pending_push_work()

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
        if _use_layerwise(kv_transfer_config):
            return False
        # Sleep mode is only validated over RDMA, not NVLink or TENT.
        if any(
            v in os.environ
            for v in (
                "MC_FORCE_MNNVL",
                "MC_INTRANODE_NVLINK",
                "MC_USE_TENT",
                "MC_USE_TEV1",
            )
        ):
            return False
        extra_config = kv_transfer_config.kv_connector_extra_config
        return extra_config.get("mooncake_protocol", "rdma") == "rdma"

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
        """Get the finished recving and sending requests."""
        assert self.connector_worker is not None
        return self.connector_worker.get_finished()

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        """Get finished and failed sends/recvs from the worker."""
        assert self.connector_worker is not None
        return self.connector_worker.get_transfer_results()

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Get block IDs whose remote KV load failed."""
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        assert self.connector_worker is not None
        return self.connector_worker.build_connector_worker_meta()

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, MooncakeConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """KV loads complete at request granularity."""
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

    def wait_for_save(self) -> None:
        assert self.connector_worker is not None
        self.connector_worker.wait_for_save()

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Return worker-local transfer stats since the last call.

        The side that issues the transfer records the successful latency,
        bytes, and descriptor counts: the prefiller in push mode
        (`batch_transfer_sync_write`), the decoder in pull mode
        (`batch_transfer_sync_read`). Failures are recorded by whichever side
        observes them, so aggregated NIXL-style dashboards read the
        successful-transfer counters from the issuing worker.
        """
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


class MooncakeConnector(MooncakeBaseConnector):
    """Push-based (WRITE) Mooncake KV transfer connector.

    A decoder asks the prefiller for its blocks and the prefiller writes them
    into the decoder's registered KV cache.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        rd2h_spec = build_rd2h_spec(vllm_config, kv_cache_config)
        super().__init__(vllm_config, role, kv_cache_config, rd2h_spec=rd2h_spec)
        if role == KVConnectorRole.WORKER:
            self.connector_worker = MooncakeConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config, rd2h_spec=rd2h_spec
            )


class MooncakeConnectorScheduler:
    """Implementation of Scheduler side methods."""

    _layerwise = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
        rd2h_spec: Any = None,
    ):
        self._layerwise = _use_layerwise(vllm_config.kv_transfer_config)
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        self.kv_cache_config = kv_cache_config

        assert vllm_config.kv_transfer_config
        self.is_kv_producer: bool = (
            vllm_config.kv_transfer_config.kv_role == "kv_producer"
        )
        self.is_kv_consumer: bool = (
            vllm_config.kv_transfer_config.kv_role == "kv_consumer"
        )
        logger.info("Initializing Mooncake Transfer Engine Scheduler %s", engine_id)

        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not issubclass(g.manager_cls, FullAttentionManager)
                for g in kv_cache_config.transfer_groups
            )
        )
        # Set by `bind_kv_cache_manager`, see `_num_prefill_backoff_tokens`.
        self._kv_cache_manager: KVCacheManager | None = None
        # GDN is represented as a MambaSpec in vLLM. This Mooncake MambaSpec
        # path is currently tested with GDN; Mamba2 is not validated yet.
        self._has_mamba = kv_cache_config.has_mamba_layers
        self._bounded_replay = any(
            g.prefix_replay_tokens > 0 for g in kv_cache_config.kv_cache_groups
        )
        # Opt-in: widen the backoff down to the last Mamba prefix-cache
        # checkpoint, see `_num_prefill_backoff_tokens`. Off by default because
        # the decoder then prefills the tail inside its decode steps. P and D
        # must agree on it.
        self._mamba_checkpoint_backoff = bool(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "mamba_checkpoint_backoff", False
            )
        )

        # Requests that need to start recv/send.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        self._reqs_need_recv: dict[ReqId, tuple[Request, list[list[int]], int]] = {}
        self._reqs_need_send: dict[ReqId, tuple[Request, list[list[int]]]] = {}
        # Reqs to remove from processed set because they're not to send after
        # remote prefill or aborted.
        self._reqs_not_processed: set[TransferId] = set()

        # D side: requests whose KV P still holds under a lease, from arrival
        # until the pull settles. A request can wait in the queue for longer
        # than the lease, so renewal cannot wait until it is scheduled.
        self._kv_lease_duration = _get_kv_lease_duration(vllm_config.kv_transfer_config)
        self._lease_reqs: dict[ReqId, tuple[EngineId, str, TransferId]] = {}
        self._last_heartbeat_time = 0.0

        self.blocks_per_sw = [
            sliding_window_transfer_blocks(g) for g in kv_cache_config.transfer_groups
        ]
        if self._layerwise:
            self._prefill_requests: dict[str, Request] = {}
            self._pending_layerwise_sends: set[str] = set()
            self._aborted_layerwise_reqs: dict[ReqId, TransferId] = {}
            self._completed_layerwise_sends: set[str] = set()

        self._rd2h: MooncakeRD2HScheduler | None = (
            MooncakeRD2HScheduler(
                rd2h_spec,
                vllm_config,
                get_remote_prefill_token_count=self._get_remote_prefill_token_count,
                release_remote_kv=self._release_remote_kv,
                drop_kv_lease=self._drop_kv_lease,
                make_pull=self._make_rd2h_pull,
            )
            if rd2h_spec is not None
            else None
        )

    def _drop_kv_lease(self, req_id: ReqId) -> None:
        self._lease_reqs.pop(req_id, None)

    def _release_remote_kv(self, request: "Request") -> None:
        params = request.kv_transfer_params or {}
        if all(
            params.get(p)
            for p in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
        ):
            self._reqs_need_recv[request.request_id] = (request, [], 0)
        params["do_remote_prefill"] = False
        self._lease_reqs.pop(request.request_id, None)

    @staticmethod
    def _make_rd2h_pull(
        request: "Request",
        job_id: int,
        host_block_ids: list[list[int]],
        src_block_indices: list[list[int]],
    ) -> PullReqMeta:
        params = request.kv_transfer_params
        assert params is not None
        return PullReqMeta(
            d_req_id=request.request_id,
            transfer_id=params["transfer_id"],
            local_block_ids=host_block_ids,
            remote_engine_id=params["remote_engine_id"],
            remote_bootstrap_addr=params["remote_bootstrap_addr"],
            rd2h_job_id=job_id,
            src_block_indices=src_block_indices,
        )

    def reset_cache(self) -> bool:
        return True if self._rd2h is None else self._rd2h.reset_cache()

    def has_pending_push_work(self) -> bool:
        return False if self._rd2h is None else self._rd2h.has_pending_push_work()

    def get_sw_clipped_blocks(
        self,
        block_ids: tuple[list[int], ...] | list[list[int]],
    ) -> list[list[int]]:
        """Clip per-group block IDs to sliding window size."""
        if len(block_ids) == 0:
            return []
        if len(block_ids) == len(self.kv_cache_config.transfer_group_ids):
            selected = list(block_ids)
        else:
            selected = list(self.kv_cache_config.select_transfer_block_ids(block_ids))
        if len(selected) == 0 or not self._is_hma_required:
            return selected
        return [
            blocks[-self.blocks_per_sw[i] :] if self.blocks_per_sw[i] > 0 else blocks
            for i, blocks in enumerate(selected)
        ]

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        self._kv_cache_manager = kv_cache_manager

    def _prefill_backoff(self) -> int:
        """Trailing prompt tokens the prefiller must not compute; the decoder
        recomputes them locally."""
        return max(
            1 if self._has_mamba or self._bounded_replay else 0,
            self.vllm_config.num_reprefillable_tokens,
        )

    def _num_prefill_backoff_tokens(self, num_prompt_tokens: int) -> int:
        """Trailing prompt tokens the prefiller skips and the decoder
        recomputes: `_prefill_backoff()`. With `mamba_checkpoint_backoff`, it
        is widened for a prefix-cached Mamba model down to the last checkpoint
        a local prefill would cache. Without it, D holds no prefix-cached
        state for the prompt, but its steps stay decode-only."""
        backoff = self._prefill_backoff()
        if backoff and num_prompt_tokens <= backoff:
            return 0
        if not self._mamba_checkpoint_backoff:
            return backoff
        if self._kv_cache_manager is not None:
            checkpoint = self._kv_cache_manager.get_state_checkpoint_tokens(
                num_prompt_tokens - backoff + 1
            )
            if checkpoint > 0:
                return num_prompt_tokens - checkpoint
        return backoff

    def _get_remote_prefill_token_count(self, request: "Request") -> int:
        """D-side only. The number of prompt tokens to load from the prefiller:
        the prompt minus `_num_prefill_backoff_tokens()`, mirroring P's cut.

        If `remote_num_tokens` is provided in `kv_transfer_params` and
        disagrees with the mirrored cut, follow it unless a recurrent state
        sits past what this decoder must recompute."""
        num_prompt_tokens = len(request.prompt_token_ids or [])
        backoff = self._prefill_backoff()
        max_tokens = (
            num_prompt_tokens - backoff
            if backoff and num_prompt_tokens > backoff
            else num_prompt_tokens
        )
        if request.skip_reading_external_kv:
            return max_tokens
        expected = num_prompt_tokens - self._num_prefill_backoff_tokens(
            num_prompt_tokens
        )
        params = request.kv_transfer_params or {}
        remote_num_tokens = params.get("remote_num_tokens")
        if not remote_num_tokens or remote_num_tokens == expected:
            return expected
        if remote_num_tokens <= max_tokens or not self._has_mamba:
            logger.warning_once(
                "Prefiller stopped at %d of %d prompt tokens, but this decoder "
                "expected %d; outputs are correct but the transferred state may "
                "not be prefix-cached. Check that P and D run the same vLLM "
                "version, block size and speculative config.",
                remote_num_tokens,
                num_prompt_tokens,
                expected,
            )
            return min(remote_num_tokens, max_tokens)
        logger.warning_once(
            "Prefiller computed %d of %d prompt tokens, more than this decoder "
            "can load (%d) for a recurrent model; recomputing the prompt "
            "locally. Check that P and D agree on the speculative config.",
            remote_num_tokens,
            num_prompt_tokens,
            max_tokens,
        )
        return 0

    def _truncate_mamba_request_for_prefill(self, request: "Request") -> None:
        """P-side only: drop the trailing `_num_prefill_backoff_tokens()`
        prompt tokens so the prefiller stops short of what the decoder
        recomputes locally. For Mamba that is the single token needed to yield
        h(N-1), or the tail past a prefix-cache checkpoint.

        Guarded by `_p_side_truncated` to avoid repeated truncation if the
        request is preempted and rescheduled."""
        backoff = self._num_prefill_backoff_tokens(request.num_prompt_tokens)
        params = request.kv_transfer_params
        if (
            backoff
            and params is not None
            and not params.get("_p_side_truncated")
            # A request that skips reading external KV (prompt logprobs)
            # loads nothing on the decoder, which recomputes past its local hit.
            and not request.skip_reading_external_kv
        ):
            if request.prompt_token_ids is not None:
                del request.prompt_token_ids[-backoff:]
            elif request.prompt_embeds is not None:
                request.prompt_embeds = request.prompt_embeds[:-backoff]
            else:
                return

            del request._all_token_ids[-backoff:]
            request.num_prompt_tokens -= backoff
            request.max_tokens = 1
            hash_block_size = self.kv_cache_config.hash_block_size
            assert hash_block_size is not None
            request.truncate_block_hashes(
                hash_block_size, self.vllm_config.num_hash_lookahead_tokens
            )
            params["_p_side_truncated"] = True

    def on_new_request(self, request: "Request") -> None:
        params = request.kv_transfer_params
        if (
            params is not None
            and params.get("do_remote_decode")
            and self._prefill_backoff() > 0
        ):
            self._truncate_mamba_request_for_prefill(request)

        if (
            self._kv_lease_duration is not None
            and params is not None
            and params.get("do_remote_prefill")
            and all(
                params.get(p)
                for p in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
            )
        ):
            self._lease_reqs[request.request_id] = (
                params["remote_engine_id"],
                params["remote_bootstrap_addr"],
                params["transfer_id"],
            )

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        if self._rd2h is not None:
            self._rd2h.update_connector_output(connector_output)
        # Failed pulls are reported here too.
        for req_id in connector_output.finished_recving or ():
            self._lease_reqs.pop(req_id, None)

        if not self._layerwise or not self.is_kv_producer:
            return
        # The executor aggregates ranks; defer early reports until request finish.
        for req_id in connector_output.finished_sending or ():
            request = self._prefill_requests.get(req_id)
            if req_id in self._pending_layerwise_sends or (
                request is not None and not request.is_finished()
            ):
                self._completed_layerwise_sends.add(req_id)
        finished = self._pending_layerwise_sends & self._completed_layerwise_sends
        self._pending_layerwise_sends.difference_update(finished)
        self._completed_layerwise_sends.difference_update(finished)
        connector_output.finished_sending = finished or None

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """For remote prefill, pull all prompt blocks from remote
        asynchronously relative to engine execution.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the
              external KV cache beyond what is already computed.
            * true if the external KV cache tokens will be loaded
              asynchronously (between scheduler steps).

        """
        if self._rd2h is not None:
            rd2h_result = self._rd2h.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
            if rd2h_result is not None:
                return rd2h_result

        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector get_num_new_matched_tokens: "
            "num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if not params:
            return 0, False

        if params.get("do_remote_prefill"):
            # Remote prefill: get all prompt blocks from remote.
            assert not self.is_kv_producer
            count = self._get_remote_prefill_token_count(request) - num_computed_tokens
            if count > 0:
                return count, True

        # No remote prefill for this request.
        return 0, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        if self._rd2h is not None and self._rd2h.update_state_after_alloc(
            request, blocks, num_external_tokens
        ):
            return

        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector update_state_after_alloc: "
            "req_id=%s num_external_tokens=%s, kv_transfer_params=%s",
            request.request_id,
            num_external_tokens,
            params,
        )

        if not params:
            return

        if params.get("do_remote_prefill"):
            assert not self.is_kv_producer
            if all(
                p in params
                for p in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
            ):
                # Zero means no load, including when MultiConnector chose
                # another connector. Still notify P to release its blocks.
                unhashed_block_ids = (
                    blocks.get_unhashed_block_ids_all_groups()
                    if num_external_tokens > 0
                    else ()
                )
                local_block_ids = self.get_sw_clipped_blocks(unhashed_block_ids)
                # Get unhashed blocks to pull from remote.
                self._reqs_need_recv[request.request_id] = (
                    request,
                    local_block_ids,
                    num_external_tokens,
                )
                if not any(local_block_ids):
                    # This pull only releases P's blocks and never reaches
                    # finished_recving, so stop renewing the lease now.
                    self._lease_reqs.pop(request.request_id, None)
            else:
                logger.warning(
                    "Got invalid KVTransferParams: %s. This "
                    "request will not utilize KVTransfer",
                    params,
                )
            # Only trigger 1 KV transfer per request.
            params["do_remote_prefill"] = False

        elif params.get("do_remote_decode"):
            assert not self.is_kv_consumer
            if not params.get("transfer_id"):
                logger.warning("Missing transfer_id in kv_transfer_params from router!")
            elif self._layerwise:
                if (
                    request.sampling_params is None
                    or request.sampling_params.max_tokens != 1
                ):
                    raise ValueError("Layerwise requires one P output token")
                self._prefill_requests[request.request_id] = request
            else:
                # Add an empty list to worker to create event.
                self._reqs_need_send[request.request_id] = (request, [])

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> MooncakeConnectorMetadata:
        meta = MooncakeConnectorMetadata()
        if self._rd2h is not None:
            self._rd2h.build_metadata(meta.rd2h)

        # Loop through scheduled reqs and convert to PullReqMeta.
        if not self.is_kv_producer:
            for req_id, pending_recv in self._reqs_need_recv.items():
                req, block_ids, num_external_tokens = pending_recv
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    num_external_tokens=num_external_tokens,
                )
            self._reqs_need_recv.clear()

            # Renew every lease in one message per P engine, every
            # kv_lease_duration / 6 seconds (as NixlConnector does).
            now = time.perf_counter()
            if (
                self._lease_reqs
                and self._kv_lease_duration is not None
                and now - self._last_heartbeat_time >= self._kv_lease_duration / 6
            ):
                self._last_heartbeat_time = now
                for engine_id, bootstrap_addr, transfer_id in self._lease_reqs.values():
                    heartbeat = meta.lease_heartbeats.get(engine_id)
                    if heartbeat is None:
                        heartbeat = meta.lease_heartbeats[engine_id] = LeaseHeartbeat(
                            remote_bootstrap_addr=bootstrap_addr, transfer_ids=[]
                        )
                    heartbeat.transfer_ids.append(transfer_id)

        if not self.is_kv_consumer:
            for req_id, (req, block_ids) in self._reqs_need_send.items():
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    load_remote_cache=False,
                )
            self._reqs_need_send.clear()
            # Sent to D on the MooncakeXferResponse that reports the transfer.
            meta.kv_checksums = scheduler_output.kv_checksums_to_send or {}
            meta.reqs_not_processed = self._reqs_not_processed
            self._reqs_not_processed = set()

        if self._layerwise and self.is_kv_producer:
            self._build_layerwise_meta(meta, scheduler_output)
        return meta

    def request_finished(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector request_finished, req_id=%s, request_status=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            request.status,
            params,
        )
        self._lease_reqs.pop(request.request_id, None)
        if self._rd2h is not None and self._rd2h.request_finished(request):
            return False, None
        if not params or not params.get("transfer_id"):
            return False, None

        if params.get("do_remote_prefill"):
            # If do_remote_prefill is still True when the request is finished,
            # update_state_after_alloc must not have been called (the request
            # must have been aborted before it was scheduled).
            # To avoid stranding the prefill blocks in the prefill instance,
            # we must add empty block_ids to _reqs_need_recv so that our
            # worker side will notify and free blocks in the prefill instance.
            assert not self.is_kv_producer
            self._reqs_need_recv[request.request_id] = (request, [], 0)
            params["do_remote_prefill"] = False
            return False, None

        if not params.get("do_remote_decode"):
            return False, None

        assert not self.is_kv_consumer

        if request.status != RequestStatus.FINISHED_LENGTH_CAPPED:
            # Cancel the handoff; layerwise sends may still read these blocks.
            self._reqs_not_processed.add(params["transfer_id"])
            if (
                self._layerwise
                and request.request_id in self._completed_layerwise_sends
            ):
                # Every rank already finished; an empty step may carry no output
                # to trigger update_connector_output again.
                self._completed_layerwise_sends.remove(request.request_id)
                return False, None
            if self._layerwise and any(block_ids):
                # Keep aborted sources allocated until the worker drains sends.
                self._pending_layerwise_sends.add(request.request_id)
                self._aborted_layerwise_reqs[request.request_id] = params["transfer_id"]
                return True, None
            if self._layerwise:
                self._completed_layerwise_sends.discard(request.request_id)
            return False, None

        # TODO: check whether block_ids actually ever be 0. If not we could
        # remove the conditional below
        delay_free_blocks = any(len(group) > 0 for group in block_ids)

        if delay_free_blocks:
            if self._layerwise:
                self._pending_layerwise_sends.add(request.request_id)
            self._reqs_need_send[request.request_id] = (
                request,
                list(self.kv_cache_config.select_transfer_block_ids(block_ids))
                if self._layerwise
                else self.get_sw_clipped_blocks(block_ids),
            )

        return delay_free_blocks, None

    def _build_layerwise_meta(
        self, meta: MooncakeConnectorMetadata, scheduler_output: SchedulerOutput
    ) -> None:
        if scheduler_output.preempted_req_ids:
            # Reject before dispatch: a reset can also reuse D's destination.
            raise RuntimeError("Layerwise preemption recovery is not supported")
        meta.aborted_reqs = self._aborted_layerwise_reqs
        self._aborted_layerwise_reqs = {}
        meta.finished_req_ids = set(scheduler_output.finished_req_ids)
        meta.preempted_req_ids = set(scheduler_output.preempted_req_ids or ())
        for req_id in meta.finished_req_ids:
            self._prefill_requests.pop(req_id, None)
        snapshots = []
        for req_id, scheduled in scheduler_output.num_scheduled_tokens.items():
            request = self._prefill_requests.get(req_id)
            if request is None:
                continue
            computed = request.num_computed_tokens
            if computed >= request.num_prompt_tokens:
                continue
            block_state = scheduler_output.kv_connector_block_state
            blocks = block_state.get_block_ids(req_id) if block_state else None
            if blocks is None:
                raise RuntimeError("Layerwise requires scheduler block state")
            assert request.kv_transfer_params is not None
            snapshots.append(
                PushReqMeta(
                    req_id,
                    request.kv_transfer_params["transfer_id"],
                    tuple(
                        tuple(group)
                        for group in self.kv_cache_config.select_transfer_block_ids(
                            blocks
                        )
                    ),
                    computed + scheduled,
                    request.num_prompt_tokens,
                    num_computed_tokens=computed,
                )
            )
        meta.requests = tuple(snapshots)
        # P hooks require initialization before forward, including empty steps
        # that retire old state. D retains the original load scheduling policy.
        scheduler_output.has_sync_kv_loads = True


class MooncakeConnectorWorker:
    """Implementation of Worker side methods."""

    _layerwise = False
    _rd2h: MooncakeRD2HWorker | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
        rd2h_spec: Any = None,
    ):
        self._layerwise = _use_layerwise(vllm_config.kv_transfer_config)
        logger.info("Initializing Mooncake Transfer Engine worker %s", engine_id)

        self.vllm_config = vllm_config
        spec = vllm_config.speculative_config
        self.projects_draft_context_kv = (
            spec is not None and spec.speculator_config.projects_context_kv
        )
        # Capture device BEFORE TransferEngine init — MNNVL's NVLink allocator
        # may change the current CUDA device during engine.initialize().
        self.device_id = torch.accelerator.current_device_index()
        current_platform.set_device(self.device_id)

        self.hostname = get_ip()

        assert (kv_transfer_config := vllm_config.kv_transfer_config)
        self.is_kv_producer: bool = kv_transfer_config.kv_role == "kv_producer"
        self.is_kv_consumer: bool = kv_transfer_config.kv_role == "kv_consumer"
        self.num_sender_workers = kv_transfer_config.kv_connector_extra_config.get(
            "num_workers", 10
        )
        protocol = kv_transfer_config.kv_connector_extra_config.get(  # type: ignore[union-attr]
            "mooncake_protocol", "rdma"
        )
        if vllm_config.cache_config.enable_extensible_kv_cache:
            # Default to DMA-BUF before initializing the transfer engine.
            use_peermem = os.environ.setdefault("WITH_NVIDIA_PEERMEM", "0") != "0"
            if protocol == "rdma" and use_peermem:
                driver = get_vmm_driver()
                if not (
                    isinstance(driver, CudaVmmDriver)
                    and driver.supports_gpudirect_rdma_with_vmm(self.device_id)
                ):
                    raise RuntimeError(
                        "Mooncake's nvidia-peermem registration with the "
                        "extensible KV cache requires GPUDirect RDMA support "
                        f"for CUDA VMM on device {self.device_id}. "
                        "Unset WITH_NVIDIA_PEERMEM to use DMA-BUF, or disable "
                        "the extensible KV cache."
                    )
        device_name = kv_transfer_config.kv_connector_extra_config.get(  # type: ignore[union-attr]
            "device_name", ""
        )
        self._transfer_engine = resolve_transfer_engine(
            kv_transfer_config.kv_connector_extra_config
        )
        engine_cls = _load_transfer_engine() if self._transfer_engine == "te" else None
        if self._transfer_engine == "te" and engine_cls is None:
            logger.error("Mooncake is not available")
            raise RuntimeError("Mooncake is not available")
        logger.info(
            "The Mooncake Transfer Engine is using %s as its protocol.", protocol
        )
        logger.info("The Mooncake connector is using %s.", self._transfer_engine)
        self.transfer_backend: TransferBackend = create_transfer_backend(
            self._transfer_engine,
            engine_cls=engine_cls,
            hostname=self.hostname,
            protocol=protocol,
            device_name=device_name,
            transfer_timeout_s=kv_transfer_config.kv_connector_extra_config.get(
                "transfer_timeout_s"
            ),
            overrides=kv_transfer_config.kv_connector_extra_config.get("tent_config"),
        )
        self.rpc_port = self.transfer_backend.rpc_port

        logger.debug(
            "Mooncake Transfer Engine initialized at %s:%d",
            self.hostname,
            self.rpc_port,
        )
        self._shared_engine = (
            self.transfer_backend.engine
            if isinstance(self.transfer_backend, TransferEngineBackend)
            else None
        )
        if self._shared_engine is not None:
            register_shared_transfer_engine(
                engine=self._shared_engine,
                hostname=self.hostname,
                rpc_port=self.rpc_port,
                protocol=str(protocol),
            )

        self._remote_agents: dict[EngineId, dict[int, dict[int, str]]] = {}
        self._pending_bootstrap_queries: dict[str, asyncio.Event] = {}
        self.side_channel_port: int = 0  # we will bind it in register_kv_caches()
        self.engine_id: EngineId = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.block_len_per_layer: list[int] = []
        self.kv_block_len_per_layer: list[int] = []
        self.registered_layer_names: list[str] = []
        self.registered_layer_indices: list[int] = []
        self.registered_group_indices: list[int] = []
        # Parallel to registered regions. -1 flattens only these groups.
        self.region_shared_groups: list[tuple[int, ...]] = []
        # Parallel to registered regions. -1 is not a packed row view.
        self.region_row_offsets: list[int] = []
        self.opaque_packed_storages: set[int] = set()
        self.seen_base_addresses: list[int] = []
        self._kv_data_lens: list[int] = []
        self._kv_unregistered = False
        # Aligned regions depend only on the peer's registered layout.
        # The third item is an error string when alignment cannot proceed.
        self._prepared_transfer_regions: dict[
            tuple,
            tuple[list[TransferRegion], list[TransferRegion], str | None],
        ] = {}
        # (host, port, tp_rank, pp_size, tp_size, layout_id) -> regions, in LRU
        # order. Filled only after a pull that actually carried the layout.
        self._layout_by_peer: OrderedDict[
            tuple, tuple[list[TransferRegion], list[TransferRegion]]
        ] = OrderedDict()
        self._kv_layout_id = 0
        # Decode side: worker addresses that echoed the current layout_id.
        self._acked_layout_peers: set[str] = set()

        assert (parallel_config := vllm_config.parallel_config)
        dp_rank = parallel_config.data_parallel_index
        dp_local_rank = parallel_config.data_parallel_rank_local
        self.dp_rank = dp_local_rank if parallel_config.local_engines_only else dp_rank
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.pp_rank = get_pp_group().rank_in_group

        self.kv_caches_base_addr: list[int] = []
        self.device_kv_caches: dict[str, torch.Tensor] = {}
        self.reqs_need_send: dict[TransferId, SendBlockMeta] = {}
        # P holds a finished request's blocks for kv_lease_duration seconds,
        # and each renewal from D moves the deadline to at least 2/3 of that
        # from now (as NixlConnector does). Unset keeps the fixed
        # VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT.
        self._kv_lease_duration = _get_kv_lease_duration(kv_transfer_config)
        # Expired transfers in expiry order, so a late pull fails at once
        # instead of waiting for a prefill that already happened.
        self._expired_transfer_ids: OrderedDict[TransferId, float] = OrderedDict()

        # For kv_both, we will act both prefiller and decoder.
        if not self.is_kv_consumer:
            # Background threads for sending kvcaches to D.
            # Each pool thread must be bound to the correct CUDA device
            # because CUDA device selection is thread-local.
            self._sender_executor = ThreadPoolExecutor(
                max_workers=self.num_sender_workers,
                thread_name_prefix="vllm-mooncake-sender",
                initializer=self._bind_sender_thread_device,
            )
            # Bound transfer admission to match the executor pool.
            self._sender_transfer_semaphore = asyncio.Semaphore(self.num_sender_workers)
            logger.debug(
                "Mooncake Prefiller: use %d workers to send kvcaches",
                self.num_sender_workers,
            )
            self.sender_loop = asyncio.new_event_loop()
            # Background thread for processing new sending requests.
            self._sender_listener_t = threading.Thread(
                target=_async_loop, args=(self.sender_loop,), daemon=True
            )
            self._sender_listener_t.start()

            # Start bootstrap server on global rank 0.
            if should_launch_bootstrap_server(vllm_config):
                _, port = get_mooncake_bootstrap_addr(vllm_config)
                self.bootstrap_server = MooncakeBootstrapServer("0.0.0.0", port)
                self.bootstrap_server.start()

        if not self.is_kv_producer:
            self.receiver_loop = asyncio.new_event_loop()
            self._mooncake_receiver_t = threading.Thread(
                target=_async_loop, args=(self.receiver_loop,), daemon=True
            )
            self._mooncake_receiver_t.start()
            logger.debug("Mooncake Decoder: start receiver thread")

        # Filled from the sender and receiver loops, drained from the worker
        # thread. Never replaced, so that no addition is lost.
        self.finished_sending_reqs: set[ReqId] = set()
        self.finished_recving_reqs: set[ReqId] = set()
        # D-side: producer KV checksums of loads, put by the receiver loop
        # and reported by the next get_transfer_results.
        self._received_kv_checksums: queue.Queue[tuple[ReqId, bytes]] = queue.Queue()
        # Written from the receiver loop, drained from the worker thread.
        self._invalid_block_ids: queue.Queue[set[int]] = queue.Queue()
        self._is_hma_required = len(kv_cache_config.kv_cache_groups) > 1
        # Block IDs are only unique within a group, so with multiple groups
        # load failures are reported per request instead.
        self._failed_recv_reqs: queue.Queue[ReqId] = queue.Queue()

        self.xfer_stats = MooncakeKVConnectorStats()

        self.block_size = vllm_config.cache_config.block_size
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.kv_cache_config = kv_cache_config
        self.use_mla = self.model_config.use_mla
        # Filled in by `register_kv_caches` from `KVCacheViews.kernel_block_sizes`.
        self._physical_blocks_per_logical_kv_block = [1] * len(
            kv_cache_config.transfer_groups
        )

        self.attn_backends = get_current_attn_backends(vllm_config)
        logger.debug(
            "Detected attention backends %s",
            [backend.get_name() for backend in self.attn_backends],
        )

        self._tp_size: dict[EngineId, int] = {self.engine_id: self.tp_size}
        self._layer_specs: dict[str, KVCacheSpec] = {
            name: spec
            for group in kv_cache_config.transfer_groups
            for name, spec in group.kv_cache_specs.items()
        }
        self.transfer_topo = TransferTopology(
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=self.use_mla,
            is_mamba=kv_cache_config.has_mamba_layers,
            total_num_kv_heads=self.model_config.get_total_num_kv_heads(),
            attn_backends=self.attn_backends,
        )

        self.async_zmq_ctx = _make_async_zmq_ctx()
        self._encoder = msgspec.msgpack.Encoder()
        self._xfer_meta_decoder = msgspec.msgpack.Decoder(MooncakeXferMetadata)
        self._xfer_resp_decoder = msgspec.msgpack.Decoder(MooncakeXferResponse)
        self._heartbeat_decoder = msgspec.msgpack.Decoder(MooncakeLeaseHeartbeat)
        if self._layerwise:
            self._init_layerwise_state()
        if rd2h_spec is not None:
            self._rd2h = MooncakeRD2HWorker(
                rd2h_spec, vllm_config, kv_cache_config, self.transfer_backend
            )

    def __del__(self):
        # A constructor that raised before the ZeroMQ context existed still
        # reaches this hook, so only shut down a worker that got that far.
        if getattr(self, "async_zmq_ctx", None) is not None:
            self.shutdown()

    def shutdown(self):
        """Cleanup background threads on destruction."""
        if self._layerwise:
            self._shutdown_layerwise()
            return
        shared_engine = getattr(self, "_shared_engine", None)
        if shared_engine is not None:
            clear_shared_transfer_engine(shared_engine)
        loops_stopped = True
        if not self.is_kv_consumer:
            loops_stopped = (
                self._stop_loop(self.sender_loop, self._sender_listener_t)
                and loops_stopped
            )
            if hasattr(self, "bootstrap_server") and should_launch_bootstrap_server(
                self.vllm_config
            ):
                self.bootstrap_server.shutdown()
        if not self.is_kv_producer:
            loops_stopped = (
                self._stop_loop(self.receiver_loop, self._mooncake_receiver_t)
                and loops_stopped
            )
        self._shutdown_executors()
        if loops_stopped:
            self.async_zmq_ctx.term()
        else:
            # A loop thread is still alive, so wait for nothing it may never
            # deliver and tear the context down directly.
            self.async_zmq_ctx.destroy(linger=0)
        if self._rd2h is not None:
            # A live receiver can still use the registered host pool.
            if not loops_stopped:
                logger.warning("Leaving RD2H regions registered until the loops stop.")
                return
            self._rd2h.shutdown()
        if hasattr(self, "transfer_backend"):
            self.transfer_backend.shutdown()

    def _shutdown_executors(self) -> None:
        """Stop the worker pools once the loops that feed them are gone."""
        sender_executor = getattr(self, "_sender_executor", None)
        if sender_executor is not None:
            sender_executor.shutdown(wait=False)

    @staticmethod
    def _stop_loop(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> bool:
        """Cancel a background loop's tasks before stopping its thread."""
        if loop.is_closed():
            return not thread.is_alive()
        if loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(_cancel_loop_tasks(), loop).result(
                    timeout=5.0
                )
            except (TimeoutError, asyncio.CancelledError) as e:
                logger.warning(
                    "Waiting for the tasks of a Mooncake loop to cancel stopped "
                    "early (%s); stopping it.",
                    type(e).__name__,
                )
            except RuntimeError:
                pass
        # The loop may still be starting, so stopping it must not depend on
        # `is_running()`.
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(loop.stop)
        if thread.is_alive():
            thread.join(timeout=5.0)
            if thread.is_alive():
                logger.warning(
                    "A Mooncake loop thread did not stop within 5 seconds; "
                    "leaving its loop open."
                )
                return False
        if not loop.is_closed():
            loop.close()
        return True

    def _shutdown_layerwise(self):
        """Cleanup background threads on destruction."""
        if getattr(self, "_shutdown", False):
            return
        self._shutdown = True
        shared_engine = getattr(self, "_shared_engine", None)
        if shared_engine is not None:
            clear_shared_transfer_engine(shared_engine)
        executor = getattr(self, "_sender_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)
        for loop_name, thread_name in (
            ("sender_loop", "_sender_listener_t"),
            ("receiver_loop", "_mooncake_receiver_t"),
        ):
            loop = getattr(self, loop_name, None)
            if loop is not None and loop.is_running():
                asyncio.run_coroutine_threadsafe(
                    self._cancel_background_tasks(), loop
                ).result()
                loop.call_soon_threadsafe(loop.stop)
                getattr(self, thread_name).join()
        context = getattr(self, "async_zmq_ctx", None)
        if context is not None:
            context.term()
        bootstrap = getattr(self, "bootstrap_server", None)
        if bootstrap is not None:
            bootstrap.shutdown()
        if hasattr(self, "transfer_backend"):
            self.transfer_backend.shutdown()

    @staticmethod
    async def _cancel_background_tasks() -> None:
        current = asyncio.current_task()
        tasks = [task for task in asyncio.all_tasks() if task is not current]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def register_worker_with_bootstrap(self):
        host, port = get_mooncake_bootstrap_addr(self.vllm_config)
        url = make_zmq_path("http", host, port) + "/register"
        worker_addr = make_zmq_path("tcp", self.hostname, self.side_channel_port)
        payload = RegisterWorkerPayload(
            engine_id=self.engine_id,
            dp_rank=self.dp_rank,
            tp_rank=self.tp_rank,
            pp_rank=self.pp_rank,
            addr=worker_addr,
        )
        timeout = envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
        max_attempts = _BOOTSTRAP_MAX_ATTEMPTS
        backoff = 1.0
        for attempt in range(1, max_attempts + 1):
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    response = await client.post(url, json=payload.model_dump())
                    response.raise_for_status()
                logger.debug("Successfully registered with bootstrap server at %s", url)
                return
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                # Rank 0 may be busy registering a large memory segment.
                if attempt == max_attempts:
                    break
                logger.warning(
                    "Bootstrap registration attempt %d/%d for %s failed with %s: %s. "
                    "Retrying in %.1fs.",
                    attempt,
                    max_attempts,
                    payload,
                    type(e).__name__,
                    e,
                    backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
            except Exception as e:
                err_msg = (
                    e.response.text if isinstance(e, httpx.HTTPStatusError) else str(e)
                )
                logger.exception(
                    "Error registering %s with bootstrap server: %s", payload, err_msg
                )
                raise
        raise RuntimeError(
            f"Failed to register {payload} with the Mooncake bootstrap server at "
            f"{url} after {max_attempts} attempts."
        )

    async def _mooncake_sender_listener(self, ready_event: threading.Event):
        """Background thread that listens for Mooncake requests, dispatches them
        to a thread pool, and sends acknowledgments upon completion.
        """
        sock = self.async_zmq_ctx.socket(zmq.ROUTER)
        if self._layerwise:
            sock.setsockopt(zmq.LINGER, 0)
        # Per-request tasks avoid readiness HoL; transfer concurrency stays bounded.
        sender_tasks: set[asyncio.Task[None]] = set()
        try:
            self.side_channel_port = sock.bind_to_random_port(f"tcp://{self.hostname}")
            logger.debug(
                "Mooncake sender starting listening on path: tcp://%s:%d",
                self.hostname,
                self.side_channel_port,
            )
            await self.register_worker_with_bootstrap()
            if not self._layerwise:
                sender_tasks.add(asyncio.create_task(self._expire_sends_periodically()))
            ready_event.set()
            while True:
                identity, metadata_bytes = await sock.recv_multipart()
                # Handle lease control inline so it never queues behind transfers.
                if await self._handle_control_message(identity, metadata_bytes, sock):
                    continue
                task = asyncio.create_task(
                    self._handle_sender_request(sock, identity, metadata_bytes)
                )
                sender_tasks.add(task)
                task.add_done_callback(sender_tasks.discard)
        except zmq.ContextTerminated:
            logger.debug("ZMQ context terminated, exiting Mooncake sender thread.")
        except Exception as e:
            logger.error("Error in Mooncake sender thread: %s. Exiting thread.", str(e))
            if self._layerwise:
                raise
        finally:
            if self._layerwise:
                sock.close(linger=0)
            # Clean up in-flight sender tasks
            pending_tasks = list(sender_tasks)
            for task in pending_tasks:
                task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            if not self._layerwise:
                sock.close(linger=0)

    def _decode_heartbeat(self, message: bytes) -> MooncakeLeaseHeartbeat | None:
        try:
            heartbeat = self._heartbeat_decoder.decode(message)
        except msgspec.DecodeError:
            # Leave malformed messages to the sender worker, which reports them.
            return None
        return heartbeat if heartbeat.lease_transfer_ids else None

    async def _handle_control_message(
        self,
        identity: bytes,
        metadata_bytes: bytes,
        sock: zmq.asyncio.Socket,
    ) -> bool:
        """Handle a message that cannot wait for a sender worker.

        Returns whether the message was answered here.
        """
        heartbeat = self._decode_heartbeat(metadata_bytes)
        if heartbeat is None:
            return False
        response = self._renew_kv_leases(heartbeat.lease_transfer_ids)
        await sock.send_multipart((identity, self._encoder.encode(response)))
        return True

    def _renew_kv_leases(self, transfer_ids: list[TransferId]) -> MooncakeXferResponse:
        if self._kv_lease_duration is None:
            return MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg="kv_lease_duration is not set on this prefill instance.",
            )
        if self._layerwise:
            deadline = time.monotonic() + self._kv_lease_duration * 2 / 3
            for transfer_id in transfer_ids:
                self._lease_renewals.put((transfer_id, deadline))
            return MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH)
        new_expire_time = time.perf_counter() + self._kv_lease_duration * 2 / 3
        for transfer_id in transfer_ids:
            # Skip transfers not prefilled yet or already freed; a renewal
            # must not recreate them.
            send_meta = self.reqs_need_send.get(transfer_id)
            if send_meta is not None:
                send_meta.expire_time = max(send_meta.expire_time, new_expire_time)
        return MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH)

    async def _handle_sender_request(
        self,
        sock: zmq.asyncio.Socket,
        identity: bytes,
        metadata_bytes: bytes,
    ) -> None:
        try:
            await self._handle_side_channel_message(identity, metadata_bytes, sock)
        except (asyncio.CancelledError, zmq.ContextTerminated):
            return
        except Exception as e:
            logger.error("Error processing Mooncake xfer request: %s", e)
            error_response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR, err_msg=str(e)
            )
            try:
                await sock.send_multipart(
                    (identity, self._encoder.encode(error_response))
                )
            except zmq.ZMQError:
                logger.debug("ZMQ socket closed while sending Mooncake error response.")

    async def _handle_side_channel_message(
        self,
        identity: bytes,
        metadata_bytes: bytes,
        sock: zmq.asyncio.Socket,
    ) -> None:
        """Handle one side-channel request in this connector's protocol."""
        metadata = self._xfer_meta_decoder.decode(metadata_bytes)
        await self.send_kv_to_decode(identity, sock, metadata)

    async def send_kv_to_decode(
        self, identity: bytes, sock: zmq.asyncio.Socket, meta: MooncakeXferMetadata
    ):
        expected_versions = (1,) if self._layerwise else (0, _PROTOCOL_VERSION_RD2H)
        if meta.protocol_version not in expected_versions:
            raise ValueError("Mooncake peers must use the same transfer_mode")
        if (
            self._layerwise
            and meta.requires_draft_context_kv
            and not self.projects_draft_context_kv
        ):
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=(
                    "Missing draft context KV. Configure the same drafter on prefill."
                ),
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        if self._layerwise:
            await self._layerwise_request_handler.receive_decode_ready(
                identity, sock, meta
            )
            return
        if meta.remote_pcp_size < 1 or not (
            0 <= meta.remote_pcp_rank < meta.remote_pcp_size
        ):
            raise ValueError("Invalid remote PCP topology: require 0 <= rank < size")
        pending_reqs: dict[ReqId, SendBlockMeta] = {}
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(meta.remote_tp_size)
        if meta.remote_tp_rank not in remote_tp_ranks:
            # This D worker does not pair with the P worker.
            msg = (
                "This D tp_rank "
                f"{meta.remote_tp_rank} is not paired with P tp_rank "
                f"{self.tp_rank}; expected one of {remote_tp_ranks}."
            )
            logger.error(msg)
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=msg,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        if _pp_mismatch_hides_packed_layers(
            self.pp_size,
            meta.remote_pp_size,
            local_has_opaque_row=bool(self.opaque_packed_storages),
            remote_row_offsets=meta.registered_row_offsets,
            remote_kv_block_lens=meta.kv_block_lens,
            remote_block_lens=meta.block_lens,
        ):
            msg = (
                "Mooncake non-page-contiguous packed regions keep only the "
                "first layer name, so they cannot be aligned across PP sizes "
                f"{self.pp_size} and {meta.remote_pp_size}."
            )
            logger.error(msg)
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=msg,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        if meta.layout_id and not meta.kv_caches_base_addr:
            stored = self._lookup_peer_layout(meta)
            if stored is None:
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.LAYOUT_MISS,
                    err_msg=(
                        f"Mooncake KV layout {meta.layout_id:#x} from "
                        f"{meta.remote_hostname}:{meta.remote_port} is not cached."
                    ),
                )
                await sock.send_multipart((identity, self._encoder.encode(response)))
                return
            local_regions, remote_regions = stored
        else:
            local_regions, remote_regions, prep_err = self._prepare_transfer_regions(
                meta
            )
            if prep_err is not None:
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.ERROR,
                    err_msg=prep_err,
                )
                await sock.send_multipart((identity, self._encoder.encode(response)))
                return
        validation_err = _validate_asymmetric_region_lengths(
            local_regions=local_regions,
            remote_regions=remote_regions,
            local_tp_size=self.tp_size,
            remote_tp_size=meta.remote_tp_size,
            producer_cache_replicated=self._producer_cache_is_replicated(),
            total_num_kv_heads=(
                None
                if self.use_mla or self.kv_cache_config.has_mamba_layers
                else self.transfer_topo.total_num_kv_heads
            ),
        )
        if validation_err is not None:
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=validation_err,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        expired_reqs: list[ReqId] = []
        for d_req_id, (transfer_id, _) in meta.req_blocks.items():
            if transfer_id not in self.reqs_need_send:
                if transfer_id in self._expired_transfer_ids:
                    expired_reqs.append(d_req_id)
                    continue
                # This req is not enqueued in P side yet, create it here.
                self.reqs_need_send[transfer_id] = SendBlockMeta(
                    p_req_id="",
                    transfer_id=transfer_id,
                    local_block_ids=[],
                    ready=asyncio.Event(),
                )
            send_meta = self.reqs_need_send[transfer_id]
            pending_reqs[d_req_id] = send_meta

        if expired_reqs:
            logger.warning(
                "Requests %s were pulled after their KV expired on P side.",
                expired_reqs,
            )
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.CONTINUE
                if pending_reqs
                else MooncakeXferResponseStatus.FINISH,
                err_reqs=expired_reqs,
                err_msg="KV expired on P side before the pull.",
                layout_id=meta.layout_id,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))

        async def wait_and_ret(
            d_req_id: ReqId, send_meta: SendBlockMeta
        ) -> tuple[ReqId, SendBlockMeta]:
            await send_meta.ready.wait()
            return d_req_id, send_meta

        wait_tasks = [
            asyncio.create_task(wait_and_ret(d_req_id, send_meta))
            for d_req_id, send_meta in pending_reqs.items()
        ]

        try:
            while wait_tasks:
                done, pending = await asyncio.wait(
                    wait_tasks,
                    timeout=envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if not done:
                    # Timeout, abort all pending requests.
                    logger.warning(
                        "Timeout waiting for P side ready: %s", list(pending_reqs)
                    )
                    response = MooncakeXferResponse(
                        status=MooncakeXferResponseStatus.FINISH,
                        err_reqs=list(pending_reqs),
                        err_msg="Timeout waiting for P side ready.",
                        layout_id=meta.layout_id,
                    )
                    await sock.send_multipart(
                        (identity, self._encoder.encode(response))
                    )
                    break

                wait_tasks = list(pending)
                response_status = (
                    MooncakeXferResponseStatus.CONTINUE
                    if wait_tasks
                    else MooncakeXferResponseStatus.FINISH
                )
                done_reqs: list[tuple[ReqId, SendBlockMeta]] = []
                for task in done:
                    d_req_id, send_meta = task.result()
                    del pending_reqs[d_req_id]
                    done_reqs.append((d_req_id, send_meta))

                async with self._sender_transfer_semaphore:
                    ready_reqs: list[tuple[ReqId, SendBlockMeta]] = []
                    try:
                        for d_req_id, send_meta in done_reqs:
                            # Recheck after admission in case KV expired while queued.
                            if (
                                self.reqs_need_send.get(send_meta.transfer_id)
                                is send_meta
                            ):
                                # Mark it sending to avoid expiration.
                                send_meta.sending += 1
                                ready_reqs.append((d_req_id, send_meta))
                                if not send_meta.need_send:
                                    self.resolve_need_send(
                                        send_meta,
                                        remote_tp_ranks,
                                        meta.remote_pp_size,
                                        meta.remote_pcp_size,
                                    )
                            else:
                                # Otherwise (expired, very unlikely), just forget it.
                                logger.warning(
                                    "Request %s expired before sending on P side.",
                                    d_req_id,
                                )

                        (
                            src_ptrs,
                            dst_ptrs,
                            lengths,
                            err_reqs,
                            err_msg,
                        ) = await self._build_transfer_params(
                            ready_reqs,
                            meta,
                            local_regions,
                            remote_regions,
                        )
                        err_req_set = set(err_reqs)
                        ok_ready_reqs = [
                            (d_req_id, send_meta)
                            for d_req_id, send_meta in ready_reqs
                            if d_req_id not in err_req_set
                        ]

                        if len(src_ptrs):
                            remote_session = (
                                f"{meta.remote_hostname}:{meta.remote_port}"
                            )
                            transfer_err_msg = await self.sender_loop.run_in_executor(
                                self._sender_executor,
                                self._send_blocks,
                                remote_session,
                                src_ptrs,
                                dst_ptrs,
                                lengths,
                            )
                            if transfer_err_msg is not None:
                                err_msg = (
                                    transfer_err_msg
                                    if err_msg is None
                                    else f"{err_msg}; {transfer_err_msg}"
                                )
                                err_reqs = list(err_reqs)
                                for d_req_id, _ in ok_ready_reqs:
                                    err_reqs.append(d_req_id)
                                    err_req_set.add(d_req_id)
                                ok_ready_reqs = []

                        for d_req_id, send_meta in ready_reqs:
                            if d_req_id in err_req_set:
                                continue

                            send_meta.sent += 1
                            if (
                                send_meta.sent == send_meta.need_send
                                and self._drop_transfer(send_meta.transfer_id)
                                is not None
                            ):
                                self.finished_sending_reqs.add(send_meta.p_req_id)
                    finally:
                        for _, send_meta in ready_reqs:
                            send_meta.sending -= 1

                response = MooncakeXferResponse(
                    status=response_status,
                    ok_reqs=[d_req_id for d_req_id, _ in ok_ready_reqs] or None,
                    err_reqs=err_reqs or None,
                    err_msg=err_msg,
                    layout_id=meta.layout_id,
                    kv_checksums={
                        d_req_id: send_meta.kv_checksums
                        for d_req_id, send_meta in ok_ready_reqs
                        if send_meta.kv_checksums is not None
                    }
                    or None,
                )
                await sock.send_multipart((identity, self._encoder.encode(response)))
        finally:
            if wait_tasks:
                for task in wait_tasks:
                    task.cancel()
                await asyncio.gather(*wait_tasks, return_exceptions=True)

    def _expected_peer_workers(
        self, remote_tp_ranks: Collection[int], remote_pp_size: int
    ) -> int:
        expected = len(remote_tp_ranks)
        if remote_pp_size > 1 and remote_pp_size != self.pp_size:
            # Every consumer PP stage pairs with every producer stage,
            # including peers with no shared layers.
            expected *= remote_pp_size
        return expected

    def resolve_need_send(
        self,
        send_meta: SendBlockMeta,
        remote_tp_ranks: list[int],
        remote_pp_size: int = 1,
        remote_pcp_size: int = 1,
    ):
        # Prepare for heterogeneous TP (one P pairs to multiple D)
        send_meta.need_send = (
            self._expected_peer_workers(remote_tp_ranks, remote_pp_size)
            * remote_pcp_size
        )
        logger.debug(
            "Mooncake request %s will be served by %d consumer workers: TP ranks=%s",
            send_meta.transfer_id,
            send_meta.need_send,
            remote_tp_ranks,
        )

    @staticmethod
    def _rd2h_source_blocks(
        local_blocks: list[list[int]],
        host_chunks: list[list[int]],
        src_indices: list[list[int]] | None,
    ) -> list[list[int]]:
        """Select the exact producer blocks for the missing host chunks."""
        if src_indices is None:
            raise ValueError("RD2H pull missing req_src_block_indices")
        if not len(local_blocks) == len(src_indices) == len(host_chunks):
            raise ValueError("RD2H KV group count mismatch")
        remapped = []
        for blocks, indices, chunks in zip(local_blocks, src_indices, host_chunks):
            if len(indices) != len(chunks):
                raise ValueError("RD2H source index and host chunk count mismatch")
            if any(chunk < 0 for chunk in chunks):
                raise ValueError("RD2H host chunk id out of range")
            if any(not 0 <= idx < len(blocks) for idx in indices):
                raise ValueError("RD2H source block index out of range")
            selected = [blocks[idx] for idx in indices]
            if NULL_BLOCK_ID in selected:
                raise ValueError("RD2H cannot address a skipped producer block")
            remapped.append(selected)
        return remapped

    async def _build_transfer_params(
        self,
        ready_reqs: list[tuple[ReqId, SendBlockMeta]],
        agent_meta: MooncakeXferMetadata,
        local_regions: list[TransferRegion],
        remote_regions: list[TransferRegion],
    ) -> tuple[
        NDArray[np.uint64],
        NDArray[np.uint64],
        NDArray[np.uint64],
        list[ReqId],
        str | None,
    ]:
        requests: list[TransferRequest] = []
        err_reqs: list[ReqId] = []
        err_msg: str | None = None
        for d_req_id, send_meta in ready_reqs:
            entry = agent_meta.req_blocks.get(d_req_id)
            if entry is None:
                err_reqs.append(d_req_id)
                err_msg = err_msg or f"Missing remote block ids for request {d_req_id}"
                continue
            src_block_ids = send_meta.local_block_ids
            if agent_meta.protocol_version == _PROTOCOL_VERSION_RD2H:
                try:
                    src_block_ids = self._rd2h_source_blocks(
                        src_block_ids,
                        entry[1],
                        agent_meta.req_src_block_indices.get(d_req_id),
                    )
                except ValueError as e:
                    err_reqs.append(d_req_id)
                    err_msg = err_msg or str(e)
                    continue
            requests.append(
                TransferRequest(
                    key=d_req_id,
                    src_block_ids=src_block_ids,
                    dst_block_ids=entry[1],
                )
            )
        (
            src_ptrs,
            dst_ptrs,
            lengths,
            plan_err_reqs,
            plan_err_msg,
        ) = plan_transfer_descriptors(
            requests,
            src_regions=local_regions,
            dst_regions=remote_regions,
            group_specs=self.kv_cache_config.transfer_groups,
            blocks_per_logical=self._physical_blocks_per_logical_kv_block,
            plan=lambda src, dst: self._get_sender_transfer_plan(
                local_kv_block_len=src.kv_block_len,
                remote_kv_block_len=dst.kv_block_len,
                remote_tp_rank=agent_meta.remote_tp_rank,
                remote_tp_size=agent_meta.remote_tp_size,
            ),
        )
        err_reqs.extend(plan_err_reqs)
        return src_ptrs, dst_ptrs, lengths, err_reqs, err_msg or plan_err_msg

    def _logical_to_kernel_block_ids(
        self, block_ids: list[list[int]]
    ) -> list[list[int]]:
        return _kernel_block_ids(block_ids, self._physical_blocks_per_logical_kv_block)

    def _validate_region_mapped_layout(
        self,
        meta: MooncakeXferMetadata,
        local: list[TransferRegion],
        remote: list[TransferRegion],
    ) -> str | None:
        if (
            self.pp_size != 1
            or meta.remote_pp_size != 1
            or any(ratio != 1 for ratio in self._physical_blocks_per_logical_kv_block)
            or not self.use_mla
        ):
            return "Region-mapped imports require PP1 and unsplit MLA pages"
        if len(local) != len(remote):
            return "Region-mapped imports require the same layers on both endpoints"
        for region in local + remote:
            if region.group_index < 0 or region.shared_group_ids not in (
                (),
                (region.group_index,),
            ):
                return "Region-mapped imports do not support opaque multi-group regions"
        local_by_name = {region.layer_name: region for region in local}
        if len(local_by_name) != len(local):
            return "Region-mapped MLA imports require one region per layer"
        for destination in remote:
            source = local_by_name.get(destination.layer_name)
            if source is None:
                return "Destination has no matching producer layer"
            if source.kv_block_len != destination.kv_block_len:
                return (
                    "Region-mapped source and destination payloads differ "
                    f"for layer {destination.layer_name}: "
                    f"source={source.kv_block_len}, "
                    f"destination={destination.kv_block_len}"
                )
            spec = self._layer_specs[source.layer_name]
            if not isinstance(spec, MLAAttentionSpec):
                return "Region-mapped imports require MLA layers"
        return None

    def _build_block_runs(
        self,
        local_blocks: list[list[int]],
        remote_blocks: list[list[int]],
        local_regions: list[TransferRegion],
    ) -> BlockRuns:
        local_block_ids_by_group = []
        remote_block_ids_by_group = []
        # Normalize before kernel expansion so _contiguous_runs can
        # coalesce the resulting ascending kernel runs.
        for local_group, remote_group in zip(local_blocks, remote_blocks):
            normalized_local, normalized_remote = _normalize_paired_block_order(
                local_group, remote_group
            )
            local_block_ids_by_group.append(normalized_local)
            remote_block_ids_by_group.append(normalized_remote)
        local_block_ids_by_group = self._logical_to_kernel_block_ids(
            local_block_ids_by_group
        )
        remote_block_ids_by_group = self._logical_to_kernel_block_ids(
            remote_block_ids_by_group
        )

        block_runs: BlockRuns = {}
        for local_region in local_regions:
            group_key = (local_region.group_index, local_region.shared_group_ids)
            if group_key not in block_runs:
                local_ids = np.asarray(
                    _block_ids_for_region(
                        local_block_ids_by_group,
                        local_region.group_index,
                        local_region.shared_group_ids,
                    ),
                    dtype=np.int64,
                )
                remote_ids = np.asarray(
                    _block_ids_for_region(
                        remote_block_ids_by_group,
                        local_region.group_index,
                        local_region.shared_group_ids,
                    ),
                    dtype=np.int64,
                )
                block_runs[group_key] = (
                    local_ids,
                    remote_ids,
                    *_contiguous_runs(local_ids, remote_ids),
                )
        return block_runs

    def _build_block_descriptors(
        self,
        local_blocks: list[list[int]],
        remote_blocks: list[list[int]],
        agent_meta: MooncakeXferMetadata,
        local_regions: list[TransferRegion],
        remote_regions: list[TransferRegion],
        block_runs: BlockRuns | None = None,
    ) -> tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.uint64]]:
        """Build region addresses, reusing block runs within a send batch."""
        if block_runs is None:
            block_runs = {}
        missing_regions = [
            region
            for region in local_regions
            if (region.group_index, region.shared_group_ids) not in block_runs
        ]
        if missing_regions:
            block_runs.update(
                self._build_block_runs(local_blocks, remote_blocks, missing_regions)
            )
        src_chunks: list[NDArray[np.uint64]] = []
        dst_chunks: list[NDArray[np.uint64]] = []
        length_chunks: list[NDArray[np.uint64]] = []
        for local_region, remote_region in zip(local_regions, remote_regions):
            assert local_region.group_index == remote_region.group_index, (
                "Aligned Mooncake transfer regions must belong to the same KV group."
            )
            group_key = (local_region.group_index, local_region.shared_group_ids)
            local_ids, remote_ids, run_starts, run_lens = block_runs[group_key]
            if len(local_ids) == 0:
                continue

            (
                should_transfer,
                src_region_offset,
                dst_region_offset,
                transfer_len,
            ) = self._get_sender_transfer_plan(
                local_kv_block_len=local_region.kv_block_len,
                remote_kv_block_len=remote_region.kv_block_len,
                remote_tp_rank=agent_meta.remote_tp_rank,
                remote_tp_size=agent_meta.remote_tp_size,
            )
            if not should_transfer:
                # Replicated KV cache: only one producer rank in the TP group
                # needs to send the actual bytes for this paired decoder rank.
                # TODO: Account for replicated producer KV in
                # get_target_remote_ranks() so we can avoid sending
                # unnecessary ZMQ requests and remove this branch.
                continue

            assert src_region_offset + transfer_len <= local_region.kv_block_len, (
                "Computed source transfer region exceeds local KV block size."
            )
            assert dst_region_offset + transfer_len <= remote_region.kv_block_len, (
                "Destination transfer region exceeds remote KV block size."
            )
            # Collapse one contiguous block group into a single larger
            # transfer descriptor when the per-block copy is identical.
            can_coalesce = _can_coalesce_block_transfers(
                local_region_block_len=local_region.block_len,
                remote_region_block_len=remote_region.block_len,
                src_region_offset=src_region_offset,
                dst_region_offset=dst_region_offset,
                transfer_len=transfer_len,
            )

            if can_coalesce:
                local_ids = local_ids[run_starts]
                remote_ids = remote_ids[run_starts]
                length_chunks.append(
                    run_lens.astype(np.uint64) * np.uint64(transfer_len)
                )
            else:
                length_chunks.append(
                    np.full(len(local_ids), transfer_len, dtype=np.uint64)
                )
            src_chunks.append(
                local_ids.astype(np.uint64) * np.uint64(local_region.block_len)
                + np.uint64(local_region.base_addr + src_region_offset)
            )
            dst_chunks.append(
                remote_ids.astype(np.uint64) * np.uint64(remote_region.block_len)
                + np.uint64(remote_region.base_addr + dst_region_offset)
            )

        return (
            _concat_transfer_arrays(src_chunks),
            _concat_transfer_arrays(dst_chunks),
            _concat_transfer_arrays(length_chunks),
        )

    def _bind_sender_thread_device(self) -> None:
        """ThreadPoolExecutor initializer — binds each pool thread to the
        correct CUDA device.  CUDA device selection is thread-local, so
        without this, NVLink transfers fail for TP ranks > 0."""
        current_platform.set_device(self.device_id)

    def _transfer_blocks(
        self,
        op: TransferOp,
        remote_session: str,
        local_ptrs: NDArray[np.uint64],
        remote_ptrs: NDArray[np.uint64],
        lengths: NDArray[np.uint64],
    ) -> str | None:
        """Move one submission and return why it failed, or None on success."""
        total_bytes = int(lengths.sum())
        num_ranges = len(local_ptrs)
        verb = "Reading from" if op is TransferOp.READ else "Sending to"
        start_time = time.perf_counter()
        result = self.transfer_backend.transfer_sync_arrays(
            remote_session, op, local_ptrs, remote_ptrs, lengths
        )
        duration = time.perf_counter() - start_time
        if result.num_ranges != num_ranges:
            raise RuntimeError(
                f"The transfer backend returned a result for {result.num_ranges} "
                f"ranges, expected {num_ranges}."
            )
        if result.state is TransferState.COMPLETED:
            self.xfer_stats.record_transfer(
                duration_s=duration,
                total_bytes=total_bytes,
                num_descs=num_ranges,
            )
            logger.debug("%s %s done, took %s", verb, remote_session, duration)
            return None
        self.xfer_stats.record_failed_transfer()
        logger.warning(
            "%s %s failed (%s) after %s (%d descriptors, %d bytes)",
            verb,
            remote_session,
            result.error,
            duration,
            num_ranges,
            total_bytes,
        )
        return result.error or f"Mooncake transfer engine state {result.state.name}"

    def _send_blocks(
        self,
        remote_session: str,
        src_ptrs: NDArray[np.uint64],
        dst_ptrs: NDArray[np.uint64],
        lengths: NDArray[np.uint64],
    ) -> str | None:
        return self._transfer_blocks(
            TransferOp.WRITE, remote_session, src_ptrs, dst_ptrs, lengths
        )

    @staticmethod
    def _memory_regions(
        base_addrs: list[int], lengths: list[int]
    ) -> list[MemoryRegion]:
        return [
            MemoryRegion(base_addr=base_addr, length=length)
            for base_addr, length in zip(base_addrs, lengths, strict=True)
        ]

    def _resolve_physical_blocks_per_group(self, kv_caches: KVCacheViews) -> list[int]:
        """Resolve each transfer group's logical-to-kernel block split.

        Core selects a kernel block size per cache group and allocates the views
        with it, so the split is `group.block_size // kernel_block_sizes[gid]`.
        """
        config = self.kv_cache_config
        kernel_sizes = kv_caches.kernel_block_sizes
        ratios: list[int] = []
        for group_id, group in zip(
            config.transfer_group_ids, config.transfer_groups, strict=True
        ):
            kernel_size = kernel_sizes[group_id]
            assert group.block_size % kernel_size == 0, (
                f"Kernel block size {kernel_size} does not divide the block "
                f"size {group.block_size} of KV cache group {group_id}."
            )
            ratio = group.block_size // kernel_size
            if ratio > 1 and any(
                isinstance(spec, AttentionSpec) and spec.tokens_per_state > 1
                for spec in group.kv_cache_specs.values()
            ):
                raise NotImplementedError(
                    "Compressed KV caches cannot be split into kernel blocks."
                )
            ratios.append(ratio)
        return ratios

    def register_kv_caches(self, kv_caches: KVCacheViews):
        """Register the KV Cache data in mooncake."""
        if self._layerwise and self._kv_layout_id:
            raise RuntimeError(
                "Mooncake layerwise does not support replacing KV storage"
            )
        logger.info("Registering KV_Caches. use_mla: %s", self.use_mla)

        kv_data_ptrs: list[int] = []
        kv_data_lens: list[int] = []
        region_base_addresses: list[int] = []
        seen_storage_ptrs: set[int] = set()
        self.block_len_per_layer = []
        self.kv_block_len_per_layer = []
        self.registered_layer_names = []
        self.registered_layer_indices = []
        self.registered_group_indices = []
        self.region_shared_groups = []
        self.region_row_offsets = []
        self.opaque_packed_storages = set()
        self._prepared_transfer_regions.clear()
        self._layout_by_peer.clear()
        self._acked_layout_peers.clear()
        # Odd, so never 0 (the "layout on every pull" marker).
        self._kv_layout_id = secrets.randbits(63) | 1

        packed_storage_to_region: dict[int, int] = {}
        packed_view_to_region: dict[tuple[int, int, int, str], int] = {}
        collapsed_views = 0
        self._physical_blocks_per_logical_kv_block = (
            self._resolve_physical_blocks_per_group(kv_caches)
        )
        skip_host = self.kv_cache_config.hisparse_shared_host_pool and (
            self.tp_rank != get_hisparse_host_leader_rank(self.vllm_config)
        )

        for layer_name, cache in kv_caches.items():
            layer_index = extract_layer_index(layer_name)
            layer_spec = self._layer_specs.get(layer_name)
            if layer_spec is None:
                logger.debug(
                    "Skipping layer %s because no KV cache spec is present.",
                    layer_name,
                )
                continue
            # One raw page tensor per layer; for Mamba that page holds all the
            # recurrent states, unpacked only when binding the cache for execution.
            self._log_debug_cache_registration(layer_name, cache)
            group_index = self.kv_cache_config.transfer_group_index_by_layer[layer_name]
            storage = cache.untyped_storage()
            storage_addr = storage.data_ptr()
            host_group = self.kv_cache_config.transfer_groups[group_index].host_resident
            if not (skip_host and host_group) and storage_addr not in seen_storage_ptrs:
                seen_storage_ptrs.add(storage_addr)
                kv_data_ptrs.append(storage_addr)
                kv_data_lens.append(storage.nbytes())

            is_mla_region = isinstance(layer_spec, MLAAttentionSpec)
            if cache.ndim == 1:
                tensor_blocks = self.kv_cache_config.pool_num_blocks(int(host_group))
                # A flat buffer is block-major only when it is an integral run
                # of this layer's pages. NIXL uses the same remainder check.
                hnc_contiguous = False
                page = (
                    layer_spec.page_size_bytes
                    if isinstance(layer_spec, AttentionSpec)
                    else 0
                )
                remainder = (
                    storage.nbytes() - tensor_blocks * page
                    if tensor_blocks > 0 and page > 0
                    else -1
                )
                if 0 <= remainder < page:
                    block_stride = page
                    storage_is_block_major = True
                else:
                    block_stride = 0
                    storage_is_block_major = False
            else:
                tensor_blocks = cache.shape[0]
                block_stride = cache.stride(0) * cache.element_size()
                # Like NIXL, tolerate a sub-block tail: ROCm pads the shared
                # allocation to a page boundary.
                tail = storage.nbytes() - tensor_blocks * block_stride
                storage_is_block_major = tensor_blocks > 0 and 0 <= tail < block_stride
                hnc_contiguous = (
                    cache.ndim == 4
                    and cache.stride(2) == cache.shape[3]
                    and cache.stride(1) == cache.shape[2] * cache.shape[3]
                )
            # Follow NIXL packed pages. Page-contiguous slices stay per layer so
            # hetero PP can align by name (#56033). A non-contiguous row cannot
            # name a sub-span, so it is one region anchored at the allocation.
            use_packed_row = (
                not isinstance(layer_spec, MambaSpec)
                and not issubclass(
                    self.kv_cache_config.transfer_groups[group_index].manager_cls,
                    CircularBufferManager,
                )
                and storage_is_block_major
                and block_stride > 0
                and (is_mla_region or not hnc_contiguous)
            )
            if use_packed_row:
                page_contiguous = (
                    cache.ndim > 1
                    and cache[0].is_contiguous()
                    and 0 < cache[0].nbytes <= block_stride
                )
                if page_contiguous:
                    view_addr = cache.data_ptr()
                    kv_block_len = cache[0].nbytes
                else:
                    # NIXL branch B: length is the row, base is the allocation.
                    view_addr = storage_addr
                    kv_block_len = block_stride
                    self.opaque_packed_storages.add(storage_addr)
                # Same PP on both sides still aligns by the first layer name.
                # A remote PP mismatch is rejected at send time, once the
                # peer's PP size is known.
                dedupe_key = (
                    view_addr,
                    block_stride,
                    kv_block_len,
                    layer_name if self._layerwise else "",
                )
                region_idx = packed_view_to_region.get(dedupe_key)
                if region_idx is not None:
                    collapsed_views += 1
                    # -1 means these groups share the view. Flatten only them.
                    groups = list(self.region_shared_groups[region_idx])
                    if group_index not in groups:
                        groups.append(group_index)
                        self.region_shared_groups[region_idx] = tuple(groups)
                    if len(self.region_shared_groups[region_idx]) > 1:
                        self.registered_group_indices[region_idx] = (
                            _SHARED_REGION_GROUP_ID
                        )
                    continue
                if not page_contiguous:
                    self.opaque_packed_storages.add(storage_addr)
                if storage_addr not in packed_storage_to_region:
                    packed_storage_to_region[storage_addr] = len(region_base_addresses)
                packed_view_to_region[dedupe_key] = len(region_base_addresses)
                region_base_addresses.append(view_addr)
                self.block_len_per_layer.append(block_stride)
                self.kv_block_len_per_layer.append(kv_block_len)
                self.registered_layer_names.append(layer_name)
                self.registered_layer_indices.append(layer_index)
                self.registered_group_indices.append(group_index)
                self.region_shared_groups.append((group_index,))
                self.region_row_offsets.append(view_addr - storage_addr)
                continue

            block_is_contiguous = is_non_overlapping_and_dense(cache[0])
            if not block_is_contiguous:
                # Non-block-compact layouts scatter a block across per-head
                # regions; each region's blocks are contiguous.
                region_caches = [cache[:, head] for head in range(cache.shape[1])]
                assert all(
                    is_non_overlapping_and_dense(region[0]) for region in region_caches
                )
            else:
                region_caches = [cache]

            for region_cache in region_caches:
                base_addr = region_cache.data_ptr()
                block_len = region_cache.stride(0) * region_cache.element_size()
                region_base_addresses.append(base_addr)

                if isinstance(layer_spec, AttentionSpec) and block_is_contiguous:
                    ratio = self._physical_blocks_per_logical_kv_block[group_index]
                    assert layer_spec.page_size_bytes % ratio == 0
                    kv_block_len = layer_spec.page_size_bytes // ratio
                elif isinstance(layer_spec, MambaSpec) and block_is_contiguous:
                    kv_block_len = layer_spec.page_size_bytes
                else:
                    kv_block_len = block_len
                if kv_block_len > block_len:
                    raise RuntimeError(
                        "Mooncake transfer length exceeds physical block stride "
                        f"for {layer_name}: kv_block_len={kv_block_len}, "
                        f"block_len={block_len}."
                    )
                self.block_len_per_layer.append(block_len)
                self.kv_block_len_per_layer.append(kv_block_len)
                self.registered_layer_names.append(layer_name)
                self.registered_layer_indices.append(layer_index)
                self.registered_group_indices.append(group_index)
                self.region_shared_groups.append((group_index,))
                # Not a view into a shared packed row, so do not promote it.
                self.region_row_offsets.append(-1)

        self.kv_caches_base_addr = region_base_addresses
        self.seen_base_addresses = kv_data_ptrs
        self._kv_data_lens = kv_data_lens

        if not kv_data_ptrs:
            raise RuntimeError("No KV cache tensors were registered with Mooncake.")

        if packed_storage_to_region and (
            collapsed_views
            or len(packed_view_to_region) != len(packed_storage_to_region)
        ):
            logger.info(
                "Mooncake packed KV xfer: %s layer regions over %s storage "
                "regions (%s duplicate views collapsed).",
                len(packed_view_to_region),
                len(packed_storage_to_region),
                collapsed_views,
            )

        if self._layerwise:
            self._init_layerwise_layout()
        self.transfer_backend.register_regions(
            self._memory_regions(kv_data_ptrs, kv_data_lens)
        )

        self.device_kv_caches = kv_caches
        logger.debug(
            "registered block_lens=%s kv_block_lens=%s",
            self.block_len_per_layer,
            self.kv_block_len_per_layer,
        )

        if self._rd2h is not None:
            self._rd2h.register_kv_caches(
                kv_caches,
                physical_blocks_per_logical_kv_block=(
                    self._physical_blocks_per_logical_kv_block
                ),
            )
        # Only the producer's canonical PCP replica needs a sender listener.
        if self.is_kv_consumer or self.pcp_rank != 0:
            return

        # httpx applies the timeout to each phase (connect, read, write, pool)
        # rather than to the whole request, so budget for all four.
        register_timeout = envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
        max_attempts = _BOOTSTRAP_MAX_ATTEMPTS
        backoff_total = sum(min(2.0**i, 10.0) for i in range(max_attempts - 1))
        ready_timeout = max_attempts * 4 * register_timeout + backoff_total + 30.0
        ready_event = threading.Event()
        fut = asyncio.run_coroutine_threadsafe(
            self._mooncake_sender_listener(ready_event), self.sender_loop
        )
        deadline = time.monotonic() + ready_timeout
        while not ready_event.wait(timeout=1.0):
            if fut.done():
                fut.result()
                raise RuntimeError(
                    "Mooncake sender listener exited before becoming ready."
                )
            if time.monotonic() > deadline:
                fut.cancel()
                raise RuntimeError(
                    "Mooncake sender listener did not become ready within "
                    f"{ready_timeout:.0f}s."
                )

    def unregister_kv_caches(self) -> None:
        if self._kv_unregistered or not self.seen_base_addresses:
            return
        self.transfer_backend.unregister_regions(
            self._memory_regions(self.seen_base_addresses, self._kv_data_lens)
        )
        self._kv_unregistered = True

    def restore_kv_caches(self) -> None:
        if not self._kv_unregistered:
            return
        self.transfer_backend.register_regions(
            self._memory_regions(self.seen_base_addresses, self._kv_data_lens)
        )
        self._kv_unregistered = False

    def _drop_transfer(
        self, transfer_id: TransferId, *, abort: bool = False
    ) -> SendBlockMeta | None:
        """Remove a transfer and let the connector release what backed it."""
        send_meta = self.reqs_need_send.pop(transfer_id, None)
        if send_meta is None:
            return None
        if abort:
            send_meta.aborted.set()
        self._on_transfer_dropped(transfer_id)
        return send_meta

    def _on_transfer_dropped(self, transfer_id: TransferId) -> None:
        """Hook called after a transfer leaves reqs_need_send."""

    async def _expire_sends_periodically(self) -> None:
        while True:
            await asyncio.sleep(_SEND_EXPIRY_CHECK_INTERVAL_S)
            try:
                self._expire_sends()
            except Exception:
                logger.exception("Expiring unsent requests failed")

    def _expire_sends(self) -> None:
        """Handle timeout to avoid stranding blocks on remote. Runs on sender_loop."""
        now = time.perf_counter()
        orphan_transfer_ids: list[TransferId] = []
        expired_transfer_ids: list[TransferId] = []
        # Scan every entry: renewals move deadlines, so the map is not in
        # expiry order.
        for transfer_id, send_meta in self.reqs_need_send.items():
            if send_meta.expire_time >= now or not self._send_idle(transfer_id):
                continue
            if not send_meta.p_req_id:
                # A decoder created this placeholder, but the prefiller never
                # registered ready blocks for it.
                orphan_transfer_ids.append(transfer_id)
                continue
            if self._kv_lease_duration is None:
                logger.warning(
                    "Request %s timed out after %d seconds without "
                    "being sent. Freeing its blocks on the producer side.",
                    send_meta.p_req_id,
                    envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                )
            else:
                logger.warning(
                    "KV lease of request %s expired before the decoder "
                    "pulled it. Freeing its blocks on the producer side.",
                    send_meta.p_req_id,
                )
            self.xfer_stats.record_kv_expired_req()
            self.finished_sending_reqs.add(send_meta.p_req_id)
            expired_transfer_ids.append(transfer_id)

        for transfer_id in orphan_transfer_ids:
            self._drop_transfer(transfer_id, abort=True)
        for transfer_id in expired_transfer_ids:
            self._drop_transfer(transfer_id, abort=True)
            self._expired_transfer_ids[transfer_id] = now
        # A pull later than this falls back to the ready-wait timeout.
        horizon = now - envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
        while self._expired_transfer_ids:
            transfer_id, expired_at = next(iter(self._expired_transfer_ids.items()))
            if expired_at >= horizon:
                break
            del self._expired_transfer_ids[transfer_id]

    def _send_idle(self, transfer_id: TransferId) -> bool:
        """Whether a transfer's blocks are free to be released."""
        return self.reqs_need_send[transfer_id].sending == 0

    def get_finished(self) -> tuple[set[str] | None, set[str] | None]:
        """Get requests that are done sending or recving on this specific worker.
        The scheduler process (via the MultiprocExecutor) will use this output
        to track which workers are done.
        """
        if self._layerwise:
            return self._get_finished_layerwise()
        finished_sending_reqs = _drain(self.finished_sending_reqs)
        finished_recving_reqs = _drain(self.finished_recving_reqs)

        if finished_sending_reqs or finished_recving_reqs:
            logger.debug(
                "Rank %s, get_finished: %s requests done sending "
                "and %s requests done recving",
                self.tp_rank,
                len(finished_sending_reqs),
                len(finished_recving_reqs),
            )

        return finished_sending_reqs or None, finished_recving_reqs or None

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Get transfers that completed on this specific worker, including
        requests whose remote KV load failed.

        The scheduler process (via the MultiprocExecutor) will use this output
        to track which workers are done.
        """
        finished_sending_reqs, finished_recving_reqs = self.get_finished()
        kv_checksums: dict[ReqId, bytes] = {}
        while not self._received_kv_checksums.empty():
            req_id, checksums = self._received_kv_checksums.get_nowait()
            # Every producer worker sending to this one sends the same.
            kv_checksums[req_id] = checksums

        failed_recving_reqs: set[ReqId] = set()
        while True:
            try:
                failed_recving_reqs.add(self._failed_recv_reqs.get_nowait())
            except queue.Empty:
                break

        if self._rd2h is not None:
            rd2h_finished, rd2h_failed = self._rd2h.take_h2d_results()
            finished_recving_reqs = (finished_recving_reqs or set()) | rd2h_finished
            failed_recving_reqs |= rd2h_failed

        return KVConnectorTransferResults(
            finished_sending=set(finished_sending_reqs or ()),
            finished_recving=set(finished_recving_reqs or ()),
            failed_recving=failed_recving_reqs,
            kv_checksums=kv_checksums,
        )

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Return transfer stats collected since the last call, or None
        if nothing has been recorded in this interval."""
        if self.xfer_stats.is_empty():
            return None
        return self.xfer_stats.clone_and_reset()

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        return None if self._rd2h is None else self._rd2h.build_connector_worker_meta()

    def _forget_peer_agents(self, worker_addr: str) -> None:
        """Drop a lost peer's engine so the next request queries it again."""
        for engine_id, agents in list(self._remote_agents.items()):
            if any(worker_addr in pp_addrs.values() for pp_addrs in agents.values()):
                del self._remote_agents[engine_id]

    async def receive_kv_from_single_worker(
        self,
        worker_addr: str,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        # Each peer settles its own requests, sharing the per-request counters.
        pull_metas = pull_metas.copy()
        req_ids = set(pull_metas)
        is_rd2h = any(pm.rd2h_job_id is not None for pm in pull_metas.values())
        if is_rd2h:
            assert self._rd2h is not None and self._rd2h.host_layout is not None
            layout_id = self._rd2h.host_layout.layout_id
            acked_peers = self._rd2h.acked_layout_peers
        else:
            layout_id = self._kv_layout_id
            acked_peers = self._acked_layout_peers
        include_layout = not layout_id or worker_addr not in acked_peers
        # Each pass either returns or breaks out of the recv loop to resend
        # the layout after a LAYOUT_MISS.
        while True:
            metadata = self._build_pull_metadata(
                pull_metas, include_layout=include_layout
            )
            encoded_data = self._encoder.encode(metadata)
            logger.debug(
                "MooncakeXferMetadata to %s is %d bytes (%s).",
                worker_addr,
                len(encoded_data),
                "layout" if include_layout else "blocks",
            )
            logger.debug(
                "Sending kv transfer request for %s on path: %s", req_ids, worker_addr
            )
            try:
                with (
                    make_zmq_socket(
                        self.async_zmq_ctx,
                        worker_addr,
                        zmq.DEALER,
                        bind=False,
                        linger=0,
                        heartbeat_ivl_ms=_PULL_HEARTBEAT_IVL_MS,
                        heartbeat_timeout_ms=_PULL_HEARTBEAT_TIMEOUT_MS,
                    ) as sock,
                    _lost_peer_monitor(sock) as monitor,
                ):
                    sock.setsockopt(
                        zmq.RCVTIMEO,
                        (envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 60) * 1000,
                    )
                    await sock.send(encoded_data)
                    while True:
                        ret_msg = await _recv_unless_lost(sock, monitor)
                        if ret_msg is None:
                            # Look P up again: it may have restarted elsewhere.
                            self._forget_peer_agents(worker_addr)
                            self._handle_failed_recv(
                                pull_metas,
                                req_ids,
                                f"lost connection to prefill worker {worker_addr}",
                            )
                            return
                        response = self._xfer_resp_decoder.decode(ret_msg)
                        status = response.status
                        if status == MooncakeXferResponseStatus.LAYOUT_MISS:
                            acked_peers.discard(worker_addr)
                            if not include_layout:
                                logger.info(
                                    "Mooncake prefill %s lost the KV layout; "
                                    "resending it.",
                                    worker_addr,
                                )
                                include_layout = True
                                break
                        if status in (
                            MooncakeXferResponseStatus.ERROR,
                            MooncakeXferResponseStatus.LAYOUT_MISS,
                        ):
                            self._handle_failed_recv(
                                pull_metas,
                                req_ids,
                                response.err_msg or "transfer error",
                            )
                            return
                        if layout_id and response.layout_id == layout_id:
                            acked_peers.add(worker_addr)
                        self.process_pulling_result(response, pull_metas)
                        if status == MooncakeXferResponseStatus.FINISH:
                            # P may omit expired requests from its final response.
                            self._handle_failed_recv(
                                pull_metas,
                                list(pull_metas),
                                "peer finished without reporting a transfer result",
                            )
                            return
            except zmq.ContextTerminated:
                logger.debug(
                    "ZMQ context terminated, exiting Mooncake receiver thread."
                )
                return
            except Exception as e:
                self._handle_failed_recv(pull_metas, req_ids, f"transfer failed: {e}")
                return

    def _handle_failed_recv(
        self,
        pull_metas: dict[ReqId, PullReqMeta],
        req_ids: Collection[ReqId],
        reason: str,
    ) -> None:
        """Report a failed remote KV load so the scheduler can fail or recompute it."""
        failed: list[ReqId] = []
        for req_id in req_ids:
            pull_meta = pull_metas.pop(req_id, None)
            if pull_meta is None:
                continue
            if pull_meta.failed:
                self._complete_pull_task(pull_meta)
                continue
            pull_meta.failed = True
            failed.append(req_id)
            self.xfer_stats.record_failed_recv()

            if pull_meta.rd2h_job_id is not None:
                # RD2H stage-1 pulls settle via RD2H worker metadata only.
                self._complete_pull_task(pull_meta)
                continue

            invalid = {b for group in pull_meta.local_block_ids for b in group}
            if not invalid:
                # A pull with no local blocks only asks P to release its blocks
                # for a request that never reached the scheduler (see
                # AsyncLLM.notify_kv_transfer_request_rejected, which submits an
                # abort_immediately request just to run request_finished). No D
                # request is waiting on a load, and reporting one here would trip
                # the scheduler's `assert req_id in self.requests`.
                self._complete_pull_task(pull_meta)
                continue
            if self._is_hma_required:
                self._failed_recv_reqs.put(pull_meta.d_req_id)
            else:
                self._invalid_block_ids.put(invalid)
            self._complete_pull_task(pull_meta)

        if failed:
            logger.error("pulling kv_caches for %s failed: %s", failed, reason)

    def _complete_pull_task(self, pull_meta: PullReqMeta) -> None:
        # Bootstrap failures have no peer tasks to settle.
        if pull_meta.pull_tasks_count > 0:
            pull_meta.pull_tasks_count -= 1
        if pull_meta.pull_tasks_count != 0:
            return
        if pull_meta.rd2h_job_id is not None:
            assert self._rd2h is not None
            self._rd2h.on_pull_settled(pull_meta.rd2h_job_id, not pull_meta.failed)
        elif any(pull_meta.local_block_ids):
            self.finished_recving_reqs.add(pull_meta.d_req_id)
        if self._layerwise:
            self._received_layers.pop(pull_meta.d_req_id, None)

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Drain the blocks whose remote KV load failed since the last call."""
        result: set[int] = set()
        while True:
            try:
                result.update(self._invalid_block_ids.get_nowait())
            except queue.Empty:
                break
        return result

    def process_pulling_result(
        self,
        response: MooncakeXferResponse,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        if self._layerwise:
            missing_layer_reqs = self._check_layerwise_coverage(response, pull_metas)
            if missing_layer_reqs:
                self._handle_failed_recv(
                    pull_metas,
                    missing_layer_reqs,
                    "Producer stages omitted required cache layers",
                )
        if response.err_reqs:
            self._handle_failed_recv(
                pull_metas, response.err_reqs, response.err_msg or "unknown error"
            )
        ok_reqs: list[ReqId] = response.ok_reqs or []

        kv_checksums = response.kv_checksums or {}
        for req_id in ok_reqs:
            pull_meta = pull_metas.pop(req_id, None)
            if pull_meta is not None:
                if (checksums := kv_checksums.get(req_id)) is not None:
                    self._received_kv_checksums.put((pull_meta.d_req_id, checksums))
                self._complete_pull_task(pull_meta)

        if ok_reqs:
            logger.debug("pulling kv_caches for %s finished", ok_reqs)

    async def _connect_to_prefiller_bootstrap(self, remote_bootstrap_addr: str):
        url = remote_bootstrap_addr + "/query"
        max_attempts = _BOOTSTRAP_MAX_ATTEMPTS
        try:
            async with httpx.AsyncClient(
                timeout=envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
            ) as client:
                retry_delay = 0.1
                for attempt in range(1, max_attempts + 1):
                    try:
                        response = await client.get(url)
                        break
                    except httpx.RequestError as e:
                        if attempt == max_attempts:
                            raise
                        logger.warning(
                            "Bootstrap query to %s failed on attempt %d/%d "
                            "(%s: %s); retrying in %.1f seconds",
                            remote_bootstrap_addr,
                            attempt,
                            max_attempts,
                            type(e).__name__,
                            e,
                            retry_delay,
                        )
                        await asyncio.sleep(retry_delay)
                response.raise_for_status()
                data: dict = response.json()
                for _, dp_entry in data.items():
                    remote_engine_id = dp_entry["engine_id"]
                    self._remote_agents[remote_engine_id] = {
                        int(tp_rank): {
                            int(pp_rank): worker_addr
                            for pp_rank, worker_addr in tp_entry.items()
                        }
                        for tp_rank, tp_entry in dp_entry["worker_addr"].items()
                    }
                    self._tp_size[remote_engine_id] = len(dp_entry["worker_addr"])
        except Exception as e:
            logger.error(
                "Failed to connect to bootstrap server %s (%s): %s",
                remote_bootstrap_addr,
                type(e).__name__,
                e,
            )

        # Always notify others regardless of connection success or failure.
        self._pending_bootstrap_queries[remote_bootstrap_addr].set()
        del self._pending_bootstrap_queries[remote_bootstrap_addr]

    def _select_remote_workers(
        self, remote_engine_id: EngineId
    ) -> dict[int, list[int]]:
        """Return the producer PP ranks to pull from, by producer TP rank."""
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(
            self._tp_size[remote_engine_id]
        )
        selected_remote_pp: dict[int, list[int]] = {}
        for remote_tp_rank in remote_tp_ranks:
            pp_to_addr = self._remote_agents[remote_engine_id][remote_tp_rank]
            if (
                not self._layerwise
                and self.pp_size == len(pp_to_addr)
                and self.pp_rank in pp_to_addr
            ):
                selected_remote_pp[remote_tp_rank] = [self.pp_rank]
            else:
                selected_remote_pp[remote_tp_rank] = sorted(pp_to_addr)
        return selected_remote_pp

    def _remote_worker_addrs(
        self, remote_engine_id: EngineId, selected_remote_pp: dict[int, list[int]]
    ) -> list[str]:
        agents = self._remote_agents[remote_engine_id]
        return [
            agents[tp_rank][pp_rank]
            for tp_rank, pp_ranks in selected_remote_pp.items()
            for pp_rank in pp_ranks
        ]

    def receive_kv(
        self,
        remote_engine_id: EngineId,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        selected_remote_pp = self._select_remote_workers(remote_engine_id)
        worker_addrs = self._remote_worker_addrs(remote_engine_id, selected_remote_pp)

        if not worker_addrs:
            self._handle_failed_recv(pull_metas, list(pull_metas), "No source stages")
            return

        count = len(worker_addrs)
        logger.debug(
            "Receiving Mooncake KV for engine %s from producer TP ranks %s "
            "and PP ranks %s",
            remote_engine_id,
            list(selected_remote_pp),
            selected_remote_pp,
        )
        for pull_meta in pull_metas.values():
            pull_meta.pull_tasks_count = count
            if self._layerwise:
                self._received_layers[pull_meta.d_req_id] = set()
        for worker_addr in worker_addrs:
            asyncio.create_task(
                self.receive_kv_from_single_worker(worker_addr, pull_metas)
            )

    async def _query_bootstrap(self, remote_bootstrap_addr: str):
        """Query a bootstrap server, or wait for the query already running."""
        if remote_bootstrap_addr not in self._pending_bootstrap_queries:
            self._pending_bootstrap_queries[remote_bootstrap_addr] = asyncio.Event()
            await self._connect_to_prefiller_bootstrap(remote_bootstrap_addr)
        else:
            await self._pending_bootstrap_queries[remote_bootstrap_addr].wait()

    async def _send_lease_heartbeat(
        self, remote_engine_id: EngineId, heartbeat: LeaseHeartbeat
    ):
        """Renew the leases one P engine holds for this worker's requests."""
        if remote_engine_id not in self._remote_agents:
            # The requests may still be queued. Query now so this renewal,
            # and the pull later, can reach P's workers.
            await self._query_bootstrap(heartbeat.remote_bootstrap_addr)
            if remote_engine_id not in self._remote_agents:
                logger.warning(
                    "Skipping KV lease renewal for %d requests: remote "
                    "engine_id %s not found from bootstrap server %s.",
                    len(heartbeat.transfer_ids),
                    remote_engine_id,
                    heartbeat.remote_bootstrap_addr,
                )
                return
        payload = self._encoder.encode(
            MooncakeLeaseHeartbeat(lease_transfer_ids=heartbeat.transfer_ids)
        )
        selected_remote_pp = self._select_remote_workers(remote_engine_id)
        await asyncio.gather(
            *(
                self._send_heartbeat_to_worker(addr, payload)
                for addr in self._remote_worker_addrs(
                    remote_engine_id, selected_remote_pp
                )
            )
        )

    async def _send_heartbeat_to_worker(self, worker_addr: str, payload: bytes):
        assert self._kv_lease_duration is not None
        try:
            with make_zmq_socket(
                self.async_zmq_ctx, worker_addr, zmq.DEALER, bind=False, linger=0
            ) as sock:
                # Wait for the reply: linger=0 drops a message still unsent.
                sock.setsockopt(zmq.RCVTIMEO, int(self._kv_lease_duration / 6 * 1000))
                await sock.send(payload)
                response = self._xfer_resp_decoder.decode(await sock.recv())
        except zmq.ContextTerminated:
            return
        except Exception as e:
            # The pull reports a P that is really gone.
            logger.debug("KV lease renewal to %s failed: %s", worker_addr, e)
            return
        if response.status == MooncakeXferResponseStatus.ERROR:
            logger.warning_once(
                "Mooncake prefill worker %s rejected a KV lease renewal (%s). "
                "Set the same kv_lease_duration on prefill and decode "
                "instances.",
                worker_addr,
                response.err_msg,
            )

    async def handle_new_engine_id(
        self,
        remote_engine_id: EngineId,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        remote_bootstrap_addr = next(iter(pull_metas.values())).remote_bootstrap_addr
        await self._query_bootstrap(remote_bootstrap_addr)

        if remote_engine_id not in self._remote_agents:
            self._handle_failed_recv(
                pull_metas,
                list(pull_metas),
                f"remote engine_id {remote_engine_id} not found from bootstrap "
                f"server {remote_bootstrap_addr}",
            )
            return

        self.receive_kv(remote_engine_id, pull_metas)

    async def _start_load_kv(
        self, reqs_to_recv: dict[EngineId, dict[ReqId, PullReqMeta]]
    ):
        for remote_engine_id, pull_metas in reqs_to_recv.items():
            if remote_engine_id not in self._remote_agents:
                asyncio.create_task(
                    self.handle_new_engine_id(remote_engine_id, pull_metas)
                )
            else:
                self.receive_kv(remote_engine_id, pull_metas)

    async def record_send_reqs(self, metadata: MooncakeConnectorMetadata):
        for p_req_id, (transfer_id, block_ids) in metadata.reqs_to_send.items():
            if block_ids:
                # Already gone through request_finished()
                send_meta = self.reqs_need_send.get(transfer_id)
                if send_meta is None:
                    send_meta = SendBlockMeta(
                        p_req_id=p_req_id,
                        transfer_id=transfer_id,
                        local_block_ids=block_ids,
                        ready=asyncio.Event(),
                    )
                    self.reqs_need_send[transfer_id] = send_meta
                send_meta.p_req_id = p_req_id
                send_meta.local_block_ids = block_ids
                send_meta.kv_checksums = metadata.kv_checksums.get(p_req_id)
                send_meta.expire_time = time.perf_counter() + (
                    self._kv_lease_duration or envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
                )
                send_meta.ready.set()
            else:
                # From update_state_after_alloc(),
                # but not reach request_finished() yet
                # This may be already created by send_kv_to_decode()
                # when D is sending MooncakeXferMetadata.
                existing = self.reqs_need_send.get(transfer_id)
                if existing is None:
                    self.reqs_need_send[transfer_id] = SendBlockMeta(
                        p_req_id=p_req_id,
                        transfer_id=transfer_id,
                        local_block_ids=[],
                        ready=asyncio.Event(),
                    )
                elif not existing.p_req_id:
                    # The prefiller now owns a placeholder a decoder may have
                    # created before this request reached request_finished().
                    existing.p_req_id = p_req_id
                    existing.expire_time = float("inf")
        for transfer_id in metadata.reqs_not_processed:
            existing = self.reqs_need_send.get(transfer_id)
            if existing is not None:
                assert not existing.ready.is_set()
            self._drop_transfer(transfer_id, abort=True)
            # A pull that arrives after the abort must fail at once instead of
            # creating a placeholder that waits for blocks that never come.
            expired = getattr(self, "_expired_transfer_ids", None)
            if expired is not None:
                expired[transfer_id] = time.perf_counter()

    async def _send_lease_heartbeats(
        self, lease_heartbeats: dict[EngineId, LeaseHeartbeat]
    ):
        for remote_engine_id, heartbeat in lease_heartbeats.items():
            asyncio.create_task(self._send_lease_heartbeat(remote_engine_id, heartbeat))

    def start_load_kv(self, metadata: MooncakeConnectorMetadata):
        if self._rd2h is not None and not metadata.rd2h.is_empty():
            if metadata.rd2h.pulls:
                asyncio.run_coroutine_threadsafe(
                    self._start_load_kv(metadata.rd2h.pulls), self.receiver_loop
                )
            self._rd2h.start_h2d_and_failures(metadata.rd2h)

        if not self.is_kv_producer and metadata.reqs_to_recv:
            asyncio.run_coroutine_threadsafe(
                self._start_load_kv(metadata.reqs_to_recv), self.receiver_loop
            )

        if not self.is_kv_producer and metadata.lease_heartbeats:
            asyncio.run_coroutine_threadsafe(
                self._send_lease_heartbeats(metadata.lease_heartbeats),
                self.receiver_loop,
            )

        if self.is_kv_consumer:
            return
        if self._layerwise:
            self._start_layerwise_step(metadata)
        elif self.pcp_rank != 0:
            # Only PCP rank 0 sends; all replicas must report completion.
            self.finished_sending_reqs.update(
                req_id
                for req_id, (_, block_ids) in metadata.reqs_to_send.items()
                if block_ids
            )
        elif metadata.reqs_to_send or metadata.reqs_not_processed:
            asyncio.run_coroutine_threadsafe(
                self.record_send_reqs(metadata), self.sender_loop
            )

    def _producer_cache_is_replicated(self) -> bool:
        return self.transfer_topo.local_replicates_kv_cache

    def _build_local_transfer_regions(self) -> tuple[list[TransferRegion], str | None]:
        """Expand this worker's registered cache views into transfer regions."""
        shared_groups: list[tuple[int, ...]] | None = self.region_shared_groups
        if len(self.region_shared_groups) != len(self.registered_layer_names):
            if _SHARED_REGION_GROUP_ID in self.registered_group_indices:
                return [], (
                    "Mooncake shared-group metadata does not match "
                    "registered layers, so a shared packed region cannot "
                    "be transferred."
                )
            shared_groups = None
        row_offsets: list[int] | None = self.region_row_offsets
        if len(self.region_row_offsets) != len(self.registered_layer_names):
            row_offsets = None
        return (
            self._get_transfer_regions(
                self.kv_caches_base_addr,
                self.block_len_per_layer,
                self.kv_block_len_per_layer,
                self.registered_layer_names,
                self.registered_layer_indices,
                self.registered_group_indices,
                shared_groups,
                row_offsets,
            ),
            None,
        )

    def _prepare_transfer_regions(
        self, meta: MooncakeXferMetadata, *, is_pull: bool = False
    ) -> tuple[list[TransferRegion], list[TransferRegion], str | None]:
        """Align and coalesce once per peer layout and transfer direction."""
        consumer_needs_draft = (
            self.projects_draft_context_kv
            if is_pull
            else meta.requires_draft_context_kv
        )
        producer_has_draft = (
            meta.requires_draft_context_kv
            if is_pull
            else self.projects_draft_context_kv
        )
        if consumer_needs_draft and not producer_has_draft:
            msg = "Missing draft context KV. Configure the same drafter on prefill."
            return [], [], msg
        if meta.protocol_version == _PROTOCOL_VERSION_RD2H:
            if any(ratio != 1 for ratio in self._physical_blocks_per_logical_kv_block):
                return (
                    [],
                    [],
                    "RD2H does not support logical blocks split into kernel blocks",
                )
            parallel_config = self.vllm_config.parallel_config
            if (
                parallel_config.decode_context_parallel_size > 1
                or parallel_config.prefill_context_parallel_size > 1
            ):
                return (
                    [],
                    [],
                    "RD2H does not support decode or prefill context parallelism",
                )
            # Host chunk zero is data, not a Mamba placeholder.
            if self.kv_cache_config.has_mamba_layers:
                return [], [], "RD2H requires full-retention KV groups"
            local_block_sizes = [
                g.block_size for g in self.kv_cache_config.transfer_groups
            ]
            if meta.rd2h_block_sizes != local_block_sizes:
                return (
                    [],
                    [],
                    (
                        "RD2H block size mismatch between producer "
                        f"{local_block_sizes} and consumer {meta.rd2h_block_sizes}"
                    ),
                )
        producer_replicated = (
            meta.producer_cache_replicated
            if is_pull
            else self._producer_cache_is_replicated()
        )
        cache_key = (
            meta.protocol_version,
            meta.remote_hostname,
            meta.remote_port,
            meta.remote_tp_size,
            meta.remote_tp_rank,
            meta.remote_pp_size,
            tuple(meta.kv_caches_base_addr),
            tuple(meta.block_lens),
            tuple(meta.kv_block_lens),
            tuple(meta.registered_layer_names),
            tuple(meta.registered_layer_indices),
            tuple(meta.registered_group_indices),
            tuple(tuple(groups) for groups in meta.registered_shared_group_ids),
            tuple(meta.registered_row_offsets),
            tuple(meta.rd2h_block_sizes),
            tuple(meta.physical_blocks_per_group),
            is_pull,
            producer_replicated,
        )
        cached = self._prepared_transfer_regions.get(cache_key)
        if cached is not None:
            # A new layout_id can carry a layout this cache already holds.
            if not is_pull:
                self._remember_peer_layout(meta, cached)
            return cached

        def finish(
            local: list[TransferRegion],
            remote: list[TransferRegion],
            err: str | None,
        ) -> tuple[list[TransferRegion], list[TransferRegion], str | None]:
            prepared = (local, remote, err)
            self._prepared_transfer_regions[cache_key] = prepared
            return prepared

        local_regions, local_err = self._build_local_transfer_regions()
        if local_err is not None:
            return finish([], [], local_err)
        remote_shared_groups = [
            tuple(groups) for groups in meta.registered_shared_group_ids
        ]
        remote_shared: list[tuple[int, ...]] | None = remote_shared_groups
        if len(remote_shared_groups) != len(meta.registered_layer_names):
            remote_shared = None
        remote_rows = meta.registered_row_offsets
        remote_row_offsets: list[int] | None = remote_rows
        if len(remote_rows) != len(meta.registered_layer_names):
            remote_row_offsets = None
        remote_regions = self._get_transfer_regions(
            meta.kv_caches_base_addr,
            meta.block_lens,
            meta.kv_block_lens,
            meta.registered_layer_names,
            meta.registered_layer_indices,
            meta.registered_group_indices,
            remote_shared,
            remote_row_offsets,
        )
        pre_align_local = local_regions
        pre_align_remote = remote_regions
        local_regions, remote_regions, align_err = _align_transfer_regions(
            local_regions,
            remote_regions,
            allow_partial_layers=meta.remote_pp_size != self.pp_size,
        )
        if align_err is not None:
            return finish([], [], align_err)
        groups_match = _groups_match(local_regions, remote_regions)
        if not groups_match:
            if meta.protocol_version == _PROTOCOL_VERSION_RD2H:
                return finish(
                    [], [], "RD2H requires matching producer and consumer KV groups"
                )
            # The local side is the destination of a pull read.
            layout_err = self._validate_region_mapped_layout(
                meta,
                pre_align_remote if is_pull else pre_align_local,
                pre_align_local if is_pull else pre_align_remote,
            )
            if layout_err is not None:
                return finish([], [], layout_err)
        split_err = _kernel_split_error(
            local_regions,
            remote_regions,
            self._physical_blocks_per_logical_kv_block,
            meta.physical_blocks_per_group,
        )
        if split_err is not None:
            return finish([], [], split_err)
        # Head checks must see every layer name. Coalesce keeps only the first.
        head_err = self._validate_head_resharding_layout(
            meta.remote_tp_size, local_regions
        )
        if head_err is not None:
            return finish([], [], head_err)
        # Hetero TP indexes kv_block_len as one head-sharded payload. A merged
        # multi-layer span would land that offset on the wrong layer.
        # Replicated KV keeps that offset at 0. MLA is replicated in practice;
        # gating on use_mla alone would promote and then fail the length check
        # for a non-replicated MLA rank with tp_ratio != 1.
        tp_ratio = _get_tp_ratio(self.tp_size, meta.remote_tp_size)
        if groups_match and (tp_ratio == 1 or producer_replicated):
            covered_both_sides = len(local_regions) == len(pre_align_local) and len(
                remote_regions
            ) == len(pre_align_remote)
            n_aligned = len(local_regions)
            local_regions, remote_regions = _coalesce_contiguous_transfer_regions(
                local_regions,
                remote_regions,
                promote_full_row=covered_both_sides,
            )
            logger.info(
                "Mooncake packed coalesce: %s aligned regions -> %s transfer regions.",
                n_aligned,
                len(local_regions),
            )
        prepared = (local_regions, remote_regions, None)
        self._prepared_transfer_regions[cache_key] = prepared
        if not is_pull:
            self._remember_peer_layout(meta, prepared)
        return prepared

    def _peer_layout_key(self, meta: MooncakeXferMetadata) -> tuple:
        return (
            meta.protocol_version,
            meta.remote_hostname,
            meta.remote_port,
            meta.remote_tp_rank,
            meta.remote_pp_size,
            meta.remote_tp_size,
            meta.layout_id,
            tuple(meta.physical_blocks_per_group),
        )

    def _remember_peer_layout(
        self,
        meta: MooncakeXferMetadata,
        prepared: tuple[list[TransferRegion], list[TransferRegion], str | None],
    ) -> None:
        local_regions, remote_regions, err = prepared
        if err is not None or not meta.layout_id:
            return
        key = self._peer_layout_key(meta)
        self._layout_by_peer[key] = (local_regions, remote_regions)
        self._layout_by_peer.move_to_end(key)
        while len(self._layout_by_peer) > _MAX_PEER_LAYOUTS:
            self._layout_by_peer.popitem(last=False)

    def _lookup_peer_layout(
        self, meta: MooncakeXferMetadata
    ) -> tuple[list[TransferRegion], list[TransferRegion]] | None:
        key = self._peer_layout_key(meta)
        stored = self._layout_by_peer.get(key)
        if stored is not None:
            self._layout_by_peer.move_to_end(key)
        return stored

    def _filter_host_block_ids(self, block_ids: list[list[int]]) -> list[list[int]]:
        """Empty the host-resident groups a non-leader rank does not own."""
        if not self.kv_cache_config.hisparse_shared_host_pool or (
            self.tp_rank == get_hisparse_host_leader_rank(self.vllm_config)
        ):
            return block_ids
        return [
            [] if group.host_resident else ids
            for group, ids in zip(self.kv_cache_config.transfer_groups, block_ids)
        ]

    def _build_pull_metadata(
        self,
        pull_metas: dict[ReqId, PullReqMeta],
        *,
        include_layout: bool,
    ) -> MooncakeXferMetadata:
        is_rd2h = any(pm.rd2h_job_id is not None for pm in pull_metas.values())
        if is_rd2h:
            assert self._rd2h is not None and self._rd2h.host_layout is not None
            layout = self._rd2h.host_layout
            req_blocks = {}
            req_src_block_indices = {}
            for req_id, pull_meta in pull_metas.items():
                block_ids = pull_meta.local_block_ids
                src_indices = pull_meta.src_block_indices
                # Non-writers still participate in completion accounting.
                if not self._rd2h.is_host_writer:
                    block_ids = [[] for _ in block_ids]
                    if src_indices is not None:
                        src_indices = [[] for _ in src_indices]
                req_blocks[req_id] = (pull_meta.transfer_id, block_ids)
                if src_indices is not None:
                    req_src_block_indices[req_id] = src_indices
            meta = self._build_xfer_metadata(req_blocks, include_regions=False)
            meta.layout_id = layout.layout_id
            meta.protocol_version = _PROTOCOL_VERSION_RD2H
            meta.req_src_block_indices = req_src_block_indices
            if include_layout:
                meta.requires_draft_context_kv = self.projects_draft_context_kv
                meta.kv_caches_base_addr = layout.kv_caches_base_addr
                meta.block_lens = layout.block_lens
                meta.kv_block_lens = layout.kv_block_lens
                meta.registered_layer_names = layout.registered_layer_names
                meta.registered_layer_indices = layout.registered_layer_indices
                meta.registered_group_indices = layout.registered_group_indices
                meta.registered_shared_group_ids = layout.registered_shared_group_ids
                meta.registered_row_offsets = layout.registered_row_offsets
                meta.rd2h_block_sizes = layout.rd2h_block_sizes
            return meta

        # Filter the wire request only; all ranks retain their completion state.
        req_blocks = {
            req_id: (
                pull_meta.transfer_id,
                self._filter_host_block_ids(pull_meta.local_block_ids),
            )
            for req_id, pull_meta in pull_metas.items()
        }
        meta = self._build_xfer_metadata(req_blocks, include_regions=include_layout)
        meta.remote_pcp_rank = self.pcp_rank
        meta.remote_pcp_size = (
            self.vllm_config.parallel_config.prefill_context_parallel_size
        )
        if self._layerwise:
            meta.protocol_version = 1
            meta.req_num_external_tokens = {
                req_id: pull_meta.num_external_tokens
                for req_id, pull_meta in pull_metas.items()
            }
            meta.remote_engine_id = self.engine_id
            meta.remote_pp_rank = self.pp_rank
            meta.logical_block_size = self.logical_block_size
            if include_layout:
                meta.cache_specs = self._cache_specs
        return meta

    def _build_xfer_metadata(
        self,
        req_blocks: dict[ReqId, tuple[TransferId, list[list[int]]]],
        *,
        include_regions: bool,
        read_lease_timeout_s: float | None = None,
    ) -> MooncakeXferMetadata:
        meta = MooncakeXferMetadata(
            remote_hostname=self.hostname,
            remote_port=self.rpc_port,
            remote_tp_size=self.tp_size,
            remote_tp_rank=self.tp_rank,
            remote_pp_size=self.pp_size,
            physical_blocks_per_group=list(self._physical_blocks_per_logical_kv_block),
            producer_cache_replicated=self._producer_cache_is_replicated(),
            layout_id=self._kv_layout_id,
            req_blocks=req_blocks,
            kv_caches_base_addr=[],
            block_lens=[],
            kv_block_lens=[],
            requires_draft_context_kv=(
                self.projects_draft_context_kv
                if include_regions or self._layerwise
                else False
            ),
            read_lease_timeout_s=read_lease_timeout_s,
        )
        if include_regions:
            meta.kv_caches_base_addr = self.kv_caches_base_addr
            meta.block_lens = self.block_len_per_layer
            meta.kv_block_lens = self.kv_block_len_per_layer
            meta.registered_layer_names = self.registered_layer_names
            meta.registered_layer_indices = self.registered_layer_indices
            meta.registered_group_indices = self.registered_group_indices
            meta.registered_shared_group_ids = [
                list(groups) for groups in self.region_shared_groups
            ]
            meta.registered_row_offsets = self.region_row_offsets
        return meta

    def _validate_head_resharding_layout(
        self, remote_tp_size: int, local_regions: list[TransferRegion]
    ) -> str | None:
        """Reject unsupported layouts before splitting or gathering KV heads."""
        if self.use_mla or self.kv_cache_config.has_mamba_layers:
            return None
        num_kv_heads = self.transfer_topo.total_num_kv_heads
        if min(self.tp_size, num_kv_heads) == min(remote_tp_size, num_kv_heads):
            return None

        for region in local_regions:
            spec = self._layer_specs[region.layer_name]
            if not isinstance(spec, AttentionSpec):
                continue
            if spec.page_size_bytes > spec.unpadded_page_size_bytes:
                return (
                    "Mooncake KV-head re-sharding is not supported for padded "
                    f"KV pages (layer {region.layer_name})."
                )
            if spec.kv_quant_mode.is_nvfp4:
                return (
                    "Mooncake KV-head re-sharding is not supported for NVFP4 KV cache."
                )
        return None

    def _get_transfer_regions(
        self,
        base_addrs: list[int],
        block_lens: list[int],
        kv_block_lens: list[int],
        layer_names: list[str],
        layer_indices: list[int],
        group_indices: list[int] | None = None,
        shared_group_ids: list[tuple[int, ...]] | None = None,
        row_offsets: list[int] | None = None,
    ) -> list[TransferRegion]:
        if not group_indices:
            group_indices = [
                self.kv_cache_config.transfer_group_index_by_layer.get(layer_name, 0)
                for layer_name in layer_names
            ]
        return _expand_transfer_regions(
            base_addrs=base_addrs,
            block_lens=block_lens,
            kv_block_lens=kv_block_lens,
            layer_names=layer_names,
            layer_indices=layer_indices,
            group_indices=group_indices,
            shared_group_ids=shared_group_ids,
            row_offsets=row_offsets,
        )

    def _total_num_kv_heads(self) -> int | None:
        if self.use_mla or self.kv_cache_config.has_mamba_layers:
            return None
        return self.transfer_topo.total_num_kv_heads

    def _get_sender_transfer_plan(
        self,
        local_kv_block_len: int,
        remote_kv_block_len: int,
        remote_tp_rank: int,
        remote_tp_size: int,
    ) -> tuple[bool, int, int, int]:
        return _compute_sender_transfer_plan(
            local_tp_rank=self.tp_rank,
            local_tp_size=self.tp_size,
            remote_tp_rank=remote_tp_rank,
            remote_tp_size=remote_tp_size,
            local_kv_block_len=local_kv_block_len,
            remote_kv_block_len=remote_kv_block_len,
            producer_cache_replicated=self._producer_cache_is_replicated(),
            total_num_kv_heads=self._total_num_kv_heads(),
        )

    def _log_debug_cache_registration(
        self, layer_name: str, cache: torch.Tensor
    ) -> None:
        if not logger.isEnabledFor(logging.DEBUG):
            return
        logger.debug(
            "Mooncake register view layer=%s shape=%s stride=%s "
            "storage_offset=%d contiguous=%s dense=%s data_ptr=%d",
            layer_name,
            tuple(cache.shape),
            tuple(cache.stride()),
            cache.storage_offset(),
            cache.is_contiguous(),
            _get_tensor_dense_flag(cache),
            cache.data_ptr(),
        )

    def _init_layerwise_state(self) -> None:
        assert self.vllm_config.kv_transfer_config is not None
        self._layerwise_transfer_interval = _get_layerwise_transfer_interval(
            self.vllm_config.kv_transfer_config
        )
        self._saved_layer_indices: set[int] = set()
        self.requests_to_send: dict[str, RequestState] = {}
        # Transfer IDs of requests prefilling in the current scheduler step.
        self.prefilling_transfer_ids: tuple[str, ...] = ()
        self.logical_block_size = self.vllm_config.cache_config.block_size
        self._received_layers: dict[str, set[str]] = {}
        self._layerwise_request_handler = MooncakeLayerwiseRequestHandler(self)
        self._pending_sends: list[tuple[tuple[SendTask, ...], Future[SendResult]]] = []
        # Shared across layer submissions within one forward, then cleared.
        self.cached_block_slices: dict[tuple, _BlockSlice | None] = {}
        self._ready_event: torch.Event | None = None
        self.retired_transfer_expiry_times: dict[str, float] = {}
        self._layer_index_by_name: dict[str, int] = {}
        self._cache_specs: dict[str, str] = {}
        self._local_transfer_regions: list[TransferRegion] = []
        self._lease_renewals: SimpleQueue[tuple[TransferId, float]] = SimpleQueue()

    def _get_finished_layerwise(self) -> tuple[set[str] | None, set[str] | None]:
        if not self.is_kv_producer:
            return None, _drain(self.finished_recving_reqs) or None
        self._apply_lease_renewals()
        aborted_finished = _drain(self.finished_sending_reqs)
        if self.pcp_rank != 0:
            replica_finished: set[str] = aborted_finished
            for transfer_id, state in list(self.requests_to_send.items()):
                if (
                    state.req_id is not None
                    and (state.sealed or state.inference_finished)
                    and not state.transfer_finished
                ):
                    state.transfer_finished = True
                    replica_finished.add(state.req_id)
                if state.inference_finished and state.req_id is not None:
                    self.requests_to_send.pop(transfer_id)
            return replica_finished or None, None
        # Sends may outlive the forward that submitted them. Only completed
        # transfers may publish progress or allow source blocks to be released.
        self._finish_pending_send()
        pending_ids = {
            task.transfer_id for tasks, _ in self._pending_sends for task in tasks
        }
        now = time.monotonic()
        finished: set[str] = aborted_finished
        for transfer_id, state in list(self.requests_to_send.items()):
            if transfer_id in pending_ids:
                continue
            if now >= state.deadline and state.error is None:
                state.error = "P transfer expired"
                self.xfer_stats.record_kv_expired_req()
            complete = self._finish_destinations(state)
            if not complete and state.error is None:
                continue
            if (
                state.req_id is not None
                and not state.transfer_finished
                and (state.inference_finished or (state.sealed and state.error is None))
            ):
                state.transfer_finished = True
                finished.add(state.req_id)
            if not state.inference_finished and (
                state.req_id is not None or state.error is None
            ):
                # Keep active P requests, and ready-only requests awaiting P.
                continue
            self._retire_request(transfer_id)
        self.retired_transfer_expiry_times = {
            transfer_id: deadline
            for transfer_id, deadline in self.retired_transfer_expiry_times.items()
            if deadline > now
        }
        return finished or None, None

    def _aborted_transfer_ids(self, metadata: MooncakeConnectorMetadata) -> set[str]:
        # Normal handoffs may arrive with finished_req_ids before worker state
        # has inference_finished set. They retain their blocks and need no wait.
        aborted = metadata.reqs_not_processed | set(metadata.aborted_reqs.values())
        finished = metadata.finished_req_ids - metadata.reqs_to_send.keys()
        if not finished:
            return aborted
        return aborted | {
            transfer_id
            for transfer_id, state in self.requests_to_send.items()
            if state.req_id in finished and not state.inference_finished
        }

    def _start_layerwise_step(self, metadata: MooncakeConnectorMetadata) -> None:
        aborted = self._aborted_transfer_ids(metadata)
        if aborted:
            for transfer_id in aborted:
                if (state := self.requests_to_send.get(transfer_id)) is not None:
                    state.cancel_ack.set()
            # The scheduler retains aborted sources until finished_sending.
            # Drain before notifying D or allowing either side to release blocks.
            self._finish_pending_send(aborted_transfer_ids=aborted)
        # SendTask retains immutable block tables and its readiness event.
        # Normal prefill can advance while those source blocks remain retained.
        self._finish_pending_send()
        self._saved_layer_indices.clear()
        self.cached_block_slices.clear()
        self.process_decode_ready_requests()
        ids = tuple(request.transfer_id for request in metadata.requests)
        cached_prefix_available = False
        # Reset preempted progress before applying this step's prefill metadata.
        for existing_state in self.requests_to_send.values():
            if existing_state.req_id in metadata.preempted_req_ids:
                existing_state.mark_preempted()
        for request in metadata.requests:
            state = self.requests_to_send.get(request.transfer_id)
            if state is None:
                state = RequestState(request.transfer_id)
                self.requests_to_send[request.transfer_id] = state
            state.update_from_metadata(request)
            if request.num_computed_tokens:
                for layer_index in self._prefix_layer_indices:
                    state.available_tokens[layer_index] = max(
                        state.available_tokens.get(layer_index, 0),
                        request.num_computed_tokens,
                    )
                cached_prefix_available |= bool(self._prefix_layer_indices)
        for transfer_id, blocks in metadata.reqs_to_send.values():
            if not any(blocks):
                continue
            state = self.requests_to_send.get(transfer_id)
            if state is None:
                raise RuntimeError("Finished prefill has no transfer state")
            state.block_ids = tuple(tuple(group) for group in blocks)
            state.inference_finished = True
            state.deadline = time.monotonic() + (
                self._kv_lease_duration or envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
            )
        # Finished requests without a normal handoff are treated as aborted.
        aborted_req_ids = {
            transfer_id: req_id for req_id, transfer_id in metadata.aborted_reqs.items()
        }
        for transfer_id in aborted:
            state = self.requests_to_send.get(transfer_id)
            if state is not None:
                state.error = "P request ended without a transferable prefill"
                self._finish_destinations(state)
            if (req_id := aborted_req_ids.get(transfer_id)) is not None and (
                state is None or not state.transfer_finished
            ):
                self.finished_sending_reqs.add(req_id)
            # Retire only after drain; the scheduler releases on finished_sending.
            self._retire_request(transfer_id)
        self.prefilling_transfer_ids = ids
        if cached_prefix_available:
            self._ready_event = self._record_event()
            self._process_pending_transfers()
        # Empty steps must make progress without waiting on unrelated sends.
        if not ids:
            self._process_pending_transfers()
            self.cached_block_slices.clear()

    def _prepare_layerwise_regions(
        self, meta: MooncakeXferMetadata
    ) -> tuple[list[TransferRegion], list[TransferRegion]]:
        local = self._local_transfer_regions
        remote = self._get_transfer_regions(
            meta.kv_caches_base_addr,
            meta.block_lens,
            meta.kv_block_lens,
            meta.registered_layer_names,
            meta.registered_layer_indices,
            meta.registered_group_indices,
            [tuple(groups) for groups in meta.registered_shared_group_ids] or None,
            meta.registered_row_offsets or None,
        )
        if any(r.group_index < 0 for r in (*local, *remote)):
            raise ValueError(
                "Layerwise requires individually attributable cache regions"
            )
        for kv_cache_name in set(self._layer_specs) & set(meta.registered_layer_names):
            cache_group = self.kv_cache_config.transfer_groups[
                self.get_group_from_layer_name(kv_cache_name)
            ]
            if issubclass(
                cache_group.manager_cls, (MambaManager, CircularBufferManager)
            ) and (meta.remote_tp_size != self.tp_size):
                raise ValueError("Recurrent states currently require equal TP sizes")
            if meta.cache_specs.get(kv_cache_name) != self._cache_specs[kv_cache_name]:
                raise ValueError(f"Incompatible cache semantics for {kv_cache_name}")
        local, remote, error = _align_transfer_regions(
            local, remote, allow_partial_layers=True
        )
        if error:
            raise ValueError(error)
        error = _kernel_split_error(
            local,
            remote,
            self._physical_blocks_per_logical_kv_block,
            meta.physical_blocks_per_group,
        )
        if error:
            raise ValueError(error)
        remote = [
            replace(
                region,
                group_index=local_region.group_index,
                shared_group_ids=(local_region.group_index,),
            )
            for local_region, region in zip(local, remote, strict=True)
        ]
        if (self.tp_size == meta.remote_tp_size or self.use_mla) and any(
            p.kv_block_len != d.kv_block_len for p, d in zip(local, remote)
        ):
            raise ValueError("Peer cache component payload lengths differ")
        error = self._validate_head_resharding_layout(
            meta.remote_tp_size, local
        ) or _validate_asymmetric_region_lengths(
            local_regions=local,
            remote_regions=remote,
            local_tp_size=self.tp_size,
            remote_tp_size=meta.remote_tp_size,
            producer_cache_replicated=self._producer_cache_is_replicated(),
            total_num_kv_heads=(
                None if self.use_mla else self.transfer_topo.total_num_kv_heads
            ),
        )
        if error:
            raise ValueError(error)
        return local, remote

    def _check_layerwise_coverage(
        self, response: MooncakeXferResponse, pull_metas: dict[ReqId, PullReqMeta]
    ) -> list[ReqId]:
        missing_layer_reqs: list[ReqId] = []
        for req_id in response.ok_reqs or ():
            pull = pull_metas.get(req_id)
            if pull is None:
                continue
            covered = self._received_layers.setdefault(pull.d_req_id, set())
            covered.update(response.covered_layers)
            if (
                pull.pull_tasks_count == 1
                and not pull.failed
                and not {
                    name
                    for name in self._layer_index_by_name
                    if pull.local_block_ids[self.get_group_from_layer_name(name)]
                }
                <= covered
            ):
                missing_layer_reqs.append(req_id)
        return missing_layer_reqs

    @property
    def pcp_rank(self) -> int:
        if self.vllm_config.parallel_config.prefill_context_parallel_size == 1:
            return 0
        return get_pcp_group().rank_in_group

    def _init_layerwise_layout(self) -> None:
        if self.opaque_packed_storages:
            raise ValueError("Layerwise requires individually addressable layers")
        writers: dict[tuple[int, int, int, int], str] = {}
        for name, group, base, stride, length in zip(
            self.registered_layer_names,
            self.registered_group_indices,
            self.kv_caches_base_addr,
            self.block_len_per_layer,
            self.kv_block_len_per_layer,
        ):
            # HMA groups may alias storage but own distinct live block IDs.
            if writers.setdefault((group, base, stride, length), name) != name:
                raise ValueError("Layerwise cannot distinguish aliased cache writers")
        self._layer_index_by_name = dict(
            zip(self.registered_layer_names, self.registered_layer_indices)
        )
        self._prefix_layer_indices = {
            index
            for index in self._layer_index_by_name.values()
            if all(
                issubclass(
                    self.kv_cache_config.transfer_groups[
                        self.get_group_from_layer_name(name)
                    ].manager_cls,
                    FullAttentionManager,
                )
                and self._layer_specs[name].tokens_per_state == 1
                for name, layer_index in self._layer_index_by_name.items()
                if layer_index == index
            )
        }
        if self._layer_index_by_name.keys() != self._layer_specs.keys():
            raise ValueError("Registration collapsed cache writer identities")
        self._cache_specs = {
            name: self._spec_signature(name) for name in self._layer_specs
        }
        self._local_transfer_regions = [
            replace(region, shared_group_ids=(region.group_index,))
            for region in self._get_transfer_regions(
                self.kv_caches_base_addr,
                self.block_len_per_layer,
                self.kv_block_len_per_layer,
                self.registered_layer_names,
                self.registered_layer_indices,
                self.registered_group_indices,
                self.region_shared_groups,
                self.region_row_offsets,
            )
        ]

    def process_decode_ready_requests(self) -> None:
        for destination in self._layerwise_request_handler.get_decode_ready_requests():
            meta = destination.meta
            transfer_id, _ = meta.req_blocks[destination.remote_req_id]
            if transfer_id in self.retired_transfer_expiry_times:
                self._layerwise_request_handler.schedule_completion_ack(
                    transfer_id, meta.worker_key, "P transfer already retired"
                )
                continue
            state = self.requests_to_send.get(transfer_id)
            if state is not None and state.transfer_finished:
                self._layerwise_request_handler.schedule_completion_ack(
                    transfer_id, meta.worker_key, "P transfer already completed"
                )
                continue
            if state is None:
                state = RequestState(transfer_id)
                self.requests_to_send[transfer_id] = state
            if state.req_id is None and not state.destinations:
                state.deadline = (
                    time.monotonic() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
                )
            if meta.worker_key in state.destinations:
                self._layerwise_request_handler.schedule_completion_ack(
                    transfer_id, meta.worker_key, "Duplicate D-ready"
                )
                continue
            state.destinations[meta.worker_key] = destination

    def get_group_from_layer_name(self, kv_cache_name: str) -> int:
        return self.kv_cache_config.transfer_group_index_by_layer[kv_cache_name]

    def _spec_signature(self, kv_cache_name: str) -> str:
        spec = self._layer_specs[kv_cache_name]
        group = self.kv_cache_config.transfer_groups[
            self.get_group_from_layer_name(kv_cache_name)
        ]
        policy = (group.manager_cls.__name__, group.manager_config.params)
        if issubclass(group.manager_cls, CircularBufferManager):
            assert isinstance(spec, AttentionSpec)
            return repr(
                (
                    *policy,
                    type(spec).__name__,
                    spec.block_size,
                    spec.page_size_bytes,
                    spec.head_size,
                    str(spec.dtype),
                    spec.tokens_per_state,
                )
            )
        if isinstance(spec, MambaSpec):
            return repr(
                (
                    *policy,
                    type(spec).__name__,
                    spec.block_size,
                    spec.shapes,
                    tuple(str(dtype) for dtype in spec.dtypes),
                    spec.mamba_type,
                    spec.tokens_per_state,
                    spec.tp_replicated,
                )
            )
        assert isinstance(spec, AttentionSpec)
        return repr(
            (
                *policy,
                type(spec).__name__,
                spec.block_size,
                str(spec.dtype),
                spec.head_size,
                getattr(spec, "head_size_v", None),
                str(spec.tokens_per_state),
                getattr(spec, "cache_dtype_str", None),
                str(spec.kv_quant_mode),
                getattr(spec, "model_version", None),
            )
        )

    def _build_layer_transfer_params(
        self, task: SendTask, block_runs: BlockRuns | None = None
    ) -> tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.uint64]]:
        local, remote = task.destination.layout.regions_by_layer[task.kv_cache_name]
        return self._build_block_descriptors(
            [list(group) for group in task.block_ids],
            [list(group) for group in task.remote_block_ids],
            task.destination.meta,
            local,
            remote,
            block_runs,
        )

    def _send_batch(
        self, session: str, tasks: tuple[SendTask, ...], event: torch.Event
    ) -> SendResult:
        """Executor: prepare and send one destination's batch."""
        result = SendResult()
        planned_transfers = []
        block_runs_by_mapping: dict[tuple, BlockRuns] = {}
        for layer_transfer_task in tasks:
            block_runs = block_runs_by_mapping.setdefault(
                (layer_transfer_task.block_ids, layer_transfer_task.remote_block_ids),
                {},
            )
            src, dst, sizes = self._build_layer_transfer_params(
                layer_transfer_task, block_runs
            )
            planned_transfers.append((layer_transfer_task, src, dst, sizes))
        event.synchronize()
        src_chunks: list[NDArray[np.uint64]] = []
        dst_chunks: list[NDArray[np.uint64]] = []
        length_chunks: list[NDArray[np.uint64]] = []
        for layer_transfer_task, src, dst, sizes in planned_transfers:
            src_chunks.append(src)
            dst_chunks.append(dst)
            length_chunks.append(sizes)
            result.progress.append(
                (
                    layer_transfer_task.transfer_id,
                    layer_transfer_task.destination.meta.worker_key,
                    layer_transfer_task.kv_cache_name,
                    layer_transfer_task.end_tokens,
                )
            )
        batch_src = _concat_transfer_arrays(src_chunks)
        if len(batch_src):
            error = self._send_blocks(
                session,
                batch_src,
                _concat_transfer_arrays(dst_chunks),
                _concat_transfer_arrays(length_chunks),
            )
            if error is not None:
                raise RuntimeError(error)
        return result

    def _finish_pending_send(
        self, *, wait: bool = False, aborted_transfer_ids: set[str] | None = None
    ) -> None:
        pending = []
        for tasks, future in self._pending_sends:
            aborted = aborted_transfer_ids is not None and any(
                task.transfer_id in aborted_transfer_ids for task in tasks
            )
            if not wait and not aborted and not future.done():
                pending.append((tasks, future))
                continue
            try:
                result = future.result()
            except Exception as exc:
                # A failed API call is not proof that every issued DMA has
                # stopped. Do not ACK or release pages on that assumption.
                raise RuntimeError(
                    "Layerwise send failed; DMA drain is unconfirmed"
                ) from exc
            else:
                for transfer_id, worker_key, layer_name, end in result.progress:
                    self.requests_to_send[transfer_id].sent_tokens[
                        worker_key, layer_name
                    ] = end
        self._pending_sends = pending

    def _build_layer_transfer_task(
        self, state, destination, kv_cache_name, cached_block_slices
    ):
        meta = destination.meta
        local_group_index = self.get_group_from_layer_name(kv_cache_name)
        remote_group_index = destination.layout.remote_group_by_layer[kv_cache_name]
        _, remote_block_ids = meta.req_blocks[destination.remote_req_id]
        remote_group_block_ids = remote_block_ids[remote_group_index]
        if not remote_group_block_ids:
            return None
        num_external_tokens = meta.req_num_external_tokens[destination.remote_req_id]
        # P's prompt already reflects any Mamba/bounded-replay truncation.
        token_start = state.num_prompt_tokens - num_external_tokens
        spec = self._layer_specs[kv_cache_name]
        group = self.kv_cache_config.transfer_groups[local_group_index]
        block_size = spec.block_size
        layer_index = self._layer_index_by_name[kv_cache_name]
        available_tokens = state.available_tokens[layer_index]
        final_layer_ready = state.sealed or (
            state.is_final_chunk and available_tokens == state.scheduled_end_tokens
        )
        sent_tokens = state.sent_tokens.get((meta.worker_key, kv_cache_name))
        is_state = issubclass(group.manager_cls, (MambaManager, CircularBufferManager))
        is_window = issubclass(group.manager_cls, SlidingWindowManager)
        # State and window caches are sent once, when this layer's final KV is ready.
        if (is_state or is_window) and (
            not final_layer_ready or sent_tokens is not None
        ):
            return None
        slice_key = (
            state.transfer_id,
            meta.worker_key,
            local_group_index,
            remote_group_index,
            "state" if is_state else "window" if is_window else "attention",
            available_tokens,
            sent_tokens,
            final_layer_ready,
        )
        if slice_key not in cached_block_slices:
            block_mapping: _BlockSlice | None
            if is_state:
                block_mapping = _build_state_block_slice(
                    state.block_ids[local_group_index],
                    remote_group_block_ids,
                    token_end=state.num_prompt_tokens,
                    null_block=NULL_BLOCK_ID,
                    num_speculative_blocks=(
                        group.manager_config.params.num_speculative_blocks
                        if isinstance(group.manager_config.params, MambaManager.Params)
                        else 0
                    ),
                )
            elif is_window:
                block_mapping = _build_window_block_slice(
                    state.block_ids[local_group_index],
                    remote_group_block_ids,
                    token_end=state.num_prompt_tokens,
                    block_size=block_size,
                    null_block=NULL_BLOCK_ID,
                )
            else:
                block_mapping = _build_pending_block_slice(
                    state.block_ids[local_group_index],
                    remote_group_block_ids,
                    token_end=state.num_prompt_tokens,
                    available=available_tokens,
                    sent=sent_tokens,
                    block_size=block_size,
                    final=final_layer_ready,
                    token_start=token_start,
                )
            cached_block_slices[slice_key] = block_mapping
        block_mapping = cached_block_slices[slice_key]
        if block_mapping is None:
            return None
        local_groups: list[tuple[int, ...]] = [()] * len(state.block_ids)
        remote_groups: list[tuple[int, ...]] = [()] * len(state.block_ids)
        local_groups[local_group_index] = block_mapping.source
        remote_groups[local_group_index] = block_mapping.destination
        assert state.req_id is not None
        return SendTask(
            transfer_id=state.transfer_id,
            destination=destination,
            kv_cache_name=kv_cache_name,
            block_ids=tuple(local_groups),
            remote_block_ids=tuple(remote_groups),
            end_tokens=block_mapping.end_tokens,
        )

    def _submit_available_layers(self) -> None:
        """Model thread: snapshot block ranges and retain their destination layouts."""
        # Serialize ranges only within one request/destination/cache region.
        # sent_tokens advances on completion, never on submission.
        in_flight = {
            (task.transfer_id, task.destination.meta.worker_key, task.kv_cache_name)
            for tasks, _ in self._pending_sends
            for task in tasks
        }
        session_tasks: dict[str, list[SendTask]] = {}
        now = time.monotonic()
        for state in self.requests_to_send.values():
            if now >= state.deadline and state.error is None:
                state.error = "Layerwise transfer expired before submission"
                self.xfer_stats.record_kv_expired_req()
            if state.preempted or state.error or not state.block_ids:
                continue
            for worker_key, destination in state.destinations.items():
                meta = destination.meta
                if (
                    worker_key in state.ack_scheduled_workers
                    or not destination.required_layers
                ):
                    continue
                remote_kv_cache_names = destination.layout.remote_kv_cache_names
                session = f"{meta.remote_hostname}:{meta.remote_port}"
                try:
                    for layer_index in state.available_tokens:
                        for kv_cache_name in remote_kv_cache_names.get(layer_index, ()):
                            key = (state.transfer_id, worker_key, kv_cache_name)
                            if key in in_flight:
                                continue
                            layer_transfer_task = self._build_layer_transfer_task(
                                state,
                                destination,
                                kv_cache_name,
                                self.cached_block_slices,
                            )
                            if layer_transfer_task is not None:
                                session_tasks.setdefault(session, []).append(
                                    layer_transfer_task
                                )
                except ValueError as exc:
                    state.error = str(exc)
                    break
        if session_tasks and self._ready_event is not None:
            for session, tasks in session_tasks.items():
                task_snapshot = tuple(
                    layer_transfer_task
                    for layer_transfer_task in tasks
                    if self.requests_to_send[layer_transfer_task.transfer_id].error
                    is None
                )
                if not task_snapshot:
                    continue
                future = self._sender_executor.submit(
                    self._send_batch, session, task_snapshot, self._ready_event
                )
                self._pending_sends.append((task_snapshot, future))

    def _process_pending_transfers(self, wait: bool = False) -> None:
        self.process_decode_ready_requests()
        self._apply_lease_renewals()
        self._finish_pending_send(wait=wait)
        self._submit_available_layers()
        if wait:
            # Finish all destination batches before advancing transfer state.
            self._finish_pending_send(wait=True)
        for state in self.requests_to_send.values():
            if state.error is None:
                self._finish_destinations(state)
            else:
                # Error replies still require the existing pending-send drain.
                state.cancel_ack.set()

    def _apply_lease_renewals(self) -> None:
        while True:
            try:
                transfer_id, deadline = self._lease_renewals.get_nowait()
            except Empty:
                return
            state = self.requests_to_send.get(transfer_id)
            if state is not None and state.error is None:
                state.deadline = max(state.deadline, deadline)

    def _finish_destinations(self, state: RequestState) -> bool:
        """Arm an ACK once submitted ranges cover the sealed destination."""
        if state.error is not None:
            state.cancel_ack.set()
        for worker_key, destination in state.destinations.items():
            if worker_key in state.ack_scheduled_workers and state.error is None:
                continue
            required_layers = destination.required_layers
            sends: list[Future[SendResult]] = []
            if state.error is None and required_layers:
                if not state.sealed:
                    continue
                submitted = {
                    name: state.sent_tokens.get((worker_key, name), -1)
                    for name in required_layers
                }
                for tasks, future in self._pending_sends:
                    relevant = False
                    for task in tasks:
                        if (
                            task.transfer_id == state.transfer_id
                            and task.destination.meta.worker_key == worker_key
                        ):
                            submitted[task.kv_cache_name] = max(
                                submitted.get(task.kv_cache_name, -1), task.end_tokens
                            )
                            relevant = True
                    if relevant:
                        sends.append(future)
                if any(
                    submitted[name] < state.num_prompt_tokens
                    for name in required_layers
                ):
                    continue
            self._layerwise_request_handler.schedule_completion_ack(
                state.transfer_id,
                worker_key,
                state.error,
                tuple(sends),
                state.cancel_ack if state.error is None else None,
            )
            state.ack_scheduled_workers.add(worker_key)
        if not state.destinations:
            return False
        layout = next(iter(state.destinations.values())).layout
        return layout.expected_workers <= state.ack_scheduled_workers

    def _retire_request(self, transfer_id: str) -> None:
        self.requests_to_send.pop(transfer_id, None)
        if self.pcp_rank == 0:
            self.retired_transfer_expiry_times[transfer_id] = (
                time.monotonic() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
            )
            self.sender_loop.call_soon_threadsafe(
                self._layerwise_request_handler.retire,
                transfer_id,
                self.retired_transfer_expiry_times[transfer_id],
            )

    @staticmethod
    def _record_event() -> torch.Event:
        stream = torch.accelerator.current_stream()
        event = torch.Event()
        event.record(stream)
        return event

    def save_kv_layer(self, layer_name: str) -> None:
        if not self._layerwise:
            return
        if not self.is_kv_producer or not self.prefilling_transfer_ids:
            return
        layer_index = self._layer_index_by_name.get(layer_name)
        if layer_index is None:
            return
        # The attention save hook must follow all KV writes for this transformer
        # layer across groups, including an independent indexer.
        for transfer_id in self.prefilling_transfer_ids:
            state = self.requests_to_send[transfer_id]
            state.available_tokens[layer_index] = state.scheduled_end_tokens
        if self._layerwise_transfer_interval > 1:
            if layer_index in self._saved_layer_indices:
                return
            self._saved_layer_indices.add(layer_index)
            if len(self._saved_layer_indices) % self._layerwise_transfer_interval:
                return
        # All KV writes use one stream; this event fences the entire batch.
        self._ready_event = self._record_event()
        self._process_pending_transfers()

    def wait_for_save(self) -> None:
        if not self._layerwise:
            return
        if not self.is_kv_producer or not self.prefilling_transfer_ids:
            return
        # Retain the final fence for D-ready arriving without another forward.
        self._ready_event = self._record_event()
        layer_indices = set(self._layer_index_by_name.values())
        for transfer_id in self.prefilling_transfer_ids:
            state = self.requests_to_send[transfer_id]
            if state.is_final_chunk:
                state.sealed = True
                # End-of-forward fallback for regions without a per-layer hook.
                for layer_index in layer_indices:
                    state.available_tokens[layer_index] = state.scheduled_end_tokens
        self._process_pending_transfers()
        self.cached_block_slices.clear()
        self.prefilling_transfer_ids = ()
        self._saved_layer_indices.clear()


def _normalize_paired_block_order(
    src_ids: list[int], dst_ids: list[int]
) -> tuple[list[int], list[int]]:
    """Reverse jointly descending consecutive runs without changing block pairs."""
    if len(src_ids) < 2:
        return src_ids, dst_ids

    descending = (np.diff(np.asarray(src_ids, dtype=np.int64)) == -1) & (
        np.diff(np.asarray(dst_ids, dtype=np.int64)) == -1
    )
    if not descending.any():
        return src_ids, dst_ids
    if descending.all():
        return src_ids[::-1], dst_ids[::-1]

    boundaries = np.flatnonzero(np.diff(descending, prepend=False, append=False))
    src_ids, dst_ids = src_ids.copy(), dst_ids.copy()
    for start, stop in boundaries.reshape(-1, 2):
        # A run of descending edges covers one more block than edges.
        src_ids[start : stop + 1] = src_ids[start : stop + 1][::-1]
        dst_ids[start : stop + 1] = dst_ids[start : stop + 1][::-1]
    return src_ids, dst_ids


def get_mooncake_side_channel_port(vllm_config: VllmConfig) -> int:
    # This logic is now centralized
    return (
        envs.VLLM_MOONCAKE_BOOTSTRAP_PORT
        + vllm_config.parallel_config.data_parallel_index
        * vllm_config.parallel_config.tensor_parallel_size
    )


def _make_async_zmq_ctx() -> zmq.asyncio.Context:
    """Make a ZMQ context that fits one socket set per in-flight pull.

    A pull holds a DEALER socket and a lost-peer monitor pair (three ZMQ
    sockets) until P has prefilled the request and sent its KV, so a busy D
    worker has many pulls in flight. libzmq's default of 1023 sockets per
    context caps that at 341 pulls; past it, opening a socket fails with
    EMFILE and the request fails. Raise the cap to what the process's file
    descriptor limit can back: a pull uses one descriptor per socket plus its
    TCP connection.
    """
    ctx = zmq.asyncio.Context()
    soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    max_sockets = ctx.get(zmq.SOCKET_LIMIT)
    if soft_limit != resource.RLIM_INFINITY:
        max_sockets = min(max_sockets, soft_limit // 2)
    if max_sockets > ctx.get(zmq.MAX_SOCKETS):
        ctx.set(zmq.MAX_SOCKETS, max_sockets)
    return ctx


@contextlib.contextmanager
def _lost_peer_monitor(sock: zmq.asyncio.Socket):
    monitor = sock.get_monitor_socket(_PULL_LOST_EVENTS)
    try:
        yield monitor
    finally:
        sock.disable_monitor()
        monitor.close(linger=0)


async def _recv_unless_lost(
    sock: zmq.asyncio.Socket, monitor: zmq.asyncio.Socket
) -> bytes | None:
    """Return the peer's next reply, or None once its connection is lost."""
    recv = asyncio.ensure_future(sock.recv())
    lost = asyncio.ensure_future(monitor.recv_multipart())
    try:
        await asyncio.wait((recv, lost), return_when=asyncio.FIRST_COMPLETED)
    finally:
        recv.cancel()
        lost.cancel()
    return recv.result() if recv.done() and not recv.cancelled() else None


def _async_loop(loop: asyncio.AbstractEventLoop):
    asyncio.set_event_loop(loop)
    loop.run_forever()


async def _cancel_loop_tasks() -> None:
    """Cancel every task of a background loop, then let it stop."""
    current = asyncio.current_task()
    tasks = [task for task in asyncio.all_tasks() if task is not current]
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


def should_launch_bootstrap_server(vllm_config: VllmConfig) -> bool:
    if (kv_config := vllm_config.kv_transfer_config) is not None and (
        kv_config.get_from_extra_config("bootstrap_server_address", None) is not None
    ):
        return False
    assert (parallel_config := vllm_config.parallel_config)
    # Only the TP=0, PP=0, PCP=0 worker of the designated engine should launch it.
    if get_tensor_model_parallel_rank() != 0:
        return False
    if get_pp_group().rank_in_group != 0:
        return False
    if (
        parallel_config.prefill_context_parallel_size > 1
        and get_pcp_group().rank_in_group != 0
    ):
        return False

    # In hybrid or external LB mode,
    # each instance should have its own bootstrap server.
    if parallel_config.local_engines_only:
        return parallel_config.data_parallel_rank_local == 0

    # In internal LB mode,
    # only the first data-parallel engine should launch the bootstrap server.
    return parallel_config.data_parallel_index == 0


def get_mooncake_bootstrap_addr(vllm_config: VllmConfig) -> tuple[str, int]:
    """Returns the address of the Mooncake bootstrap server.
    This is only used by prefillers to register workers.
    Decoders should get addr from kv_transfer_params.
    """
    if (kv_config := vllm_config.kv_transfer_config) is not None:
        address = kv_config.get_from_extra_config("bootstrap_server_address", None)
        if address is not None:
            from vllm.utils.network_utils import split_host_port

            host, port = split_host_port(address)
            if not host or not 1 <= port <= 65535:
                raise ValueError(
                    "bootstrap_server_address must specify a host and port"
                )
            return host, port
    assert (parallel_config := vllm_config.parallel_config)
    if parallel_config.local_engines_only:
        # In hybrid or external LB mode, connect to local server.
        host = "127.0.0.1"
    elif parallel_config.nnodes_within_dp > 1:
        # Internal LB multi-node TP/PP uses the model-parallel master as the
        # single bootstrap endpoint for all ranks in the engine.
        host = parallel_config.master_addr
    else:
        host = parallel_config.data_parallel_master_ip
    port = envs.VLLM_MOONCAKE_BOOTSTRAP_PORT
    return (host, port)
