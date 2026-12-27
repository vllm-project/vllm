# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import contextlib
import os
import queue
import resource
import secrets
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, Any, ClassVar, Final, NamedTuple, cast

import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio
from huggingface_hub.utils import httpx
from numpy.typing import NDArray

from vllm import envs
from vllm.config import KVTransferConfig, ParallelConfig, VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    ForwardAnchoredSends,
    TransferTopology,
    byte_view,
    clip_ssm_state_blocks,
    coalesce_byte_ranges,
    contiguous_byte_ranges,
    deserialize_layer_meta_tensors,
    expand_block_ids,
    get_current_attn_backends,
    pair_shards,
    serialize_layer_meta_tensors,
    sliding_window_transfer_blocks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    KVConnectorWorkerMemoryPlan,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    MooncakeConnectorConfig,
    PeermemEnvObservation,
    only_restores_canonical_kv,
    resolve_connector_config,
    resolve_worker_config,
    supports_sleep_mode,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    LeaseHeartbeat,
    MooncakeConnectorMetadata,
    PullReqMeta,
    PushReqMeta,
    ReqId,
    SendBlockMeta,
    TransferId,
    WorkerKey,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    MooncakeBootstrapServer,
    RegisterWorkerPayload,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    MooncakeLeaseHeartbeat,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    TransferRegion,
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
    resolve_transfer_engine_with_sources,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.te import (
    TransferEngineBackend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.tent import (
    DEFAULT_TRANSFER_TIMEOUT_S,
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

from ..compression import BufferSpan, CompressedChunk
from .compression.adapter import compression_enabled, create_chunk_io
from .compression.tokens import suffix_token_counts
from .session_ipc import (
    CompressChunkJob,
    ConsumerMetadata,
    ConsumerRequest,
    DecompressChunkJob,
    DrainSlotsJob,
    InitMessage,
    JobDone,
    OpenProducerJob,
    ProducerAnnouncement,
    ProducerMetadata,
    ProducerPublish,
    validate_session_process_mode,
)
from .session_process import SessionProcess

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager


def _compression_total_chunks(
    logical_block_count: int, logical_blocks_per_chunk: int
) -> int:
    return (
        (logical_block_count + logical_blocks_per_chunk - 1) // logical_blocks_per_chunk
    ) * 2


def _producer_session_metadata(
    metadata: "MooncakeConnectorMetadata",
) -> ProducerMetadata:
    announced: list[ProducerAnnouncement] = []
    published: list[ProducerPublish] = []
    for p_req_id, (transfer_id, block_ids) in metadata.reqs_to_send.items():
        if block_ids:
            announced.append(
                ProducerAnnouncement(
                    p_req_id=p_req_id,
                    transfer_id=transfer_id,
                    local_block_ids=[list(group) for group in block_ids],
                    num_tokens=metadata.num_tokens.get(p_req_id),
                )
            )
        else:
            published.append(
                ProducerPublish(p_req_id=p_req_id, transfer_id=transfer_id)
            )
    return ProducerMetadata(
        announced=announced,
        published=published,
        dropped=list(metadata.reqs_not_processed),
    )


def _consumer_session_metadata(
    metadata: "MooncakeConnectorMetadata",
) -> ConsumerMetadata:
    requests: list[ConsumerRequest] = []
    for pull_metas in metadata.reqs_to_recv.values():
        for pull_meta in pull_metas.values():
            requests.append(
                ConsumerRequest(
                    d_req_id=pull_meta.d_req_id,
                    transfer_id=pull_meta.transfer_id,
                    local_block_ids=[
                        list(group) for group in pull_meta.local_block_ids
                    ],
                    num_tokens=pull_meta.num_tokens,
                    remote_engine_id=pull_meta.remote_engine_id,
                    remote_bootstrap_addr=pull_meta.remote_bootstrap_addr,
                )
            )
    return ConsumerMetadata(requests=requests)


logger = init_logger(__name__)

_BOOTSTRAP_MAX_ATTEMPTS: Final[int] = 3
_SEND_EXPIRY_CHECK_INTERVAL_S: Final[float] = 1.0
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
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


class BlockCopy(NamedTuple):
    """One contiguous copy repeated at the block strides of both endpoints."""

    src: int
    dst: int
    size: int
    src_stride: int
    dst_stride: int

    @classmethod
    def from_range(
        cls, src: TransferRegion, dst: TransferRegion, byte_range: tuple[int, int, int]
    ) -> "BlockCopy":
        src_offset, dst_offset, size = byte_range
        return cls(
            src.address(src_offset, size),
            dst.address(dst_offset, size),
            size,
            src.block_stride,
            dst.block_stride,
        )


_GroupPair = tuple[int, int]
_GroupCopies = dict[tuple[_GroupPair, ...], list[BlockCopy]]


@dataclass(frozen=True, slots=True)
class TransferPlan:
    # Groups can share a copy only if both physical ranges match.
    by_group: _GroupCopies
    splits: tuple[int, ...]
    mamba_groups: frozenset[int] = frozenset()
    remapped: bool = False


@dataclass(frozen=True, slots=True)
class _TransferLayout:
    """One endpoint's registered layout, independent of request metadata."""

    tp: tuple[int, int]
    pp_size: int
    requires_draft_context_kv: bool
    splits: list[int] = field(default_factory=list)
    layers: dict[str, TransferRegion] = field(default_factory=dict)
    layer_views: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict)

    @classmethod
    def from_peer(cls, meta: MooncakeXferMetadata) -> "_TransferLayout":
        layers = {}
        layer_views = {}
        for region in meta.regions:
            name = region.layer_name
            if name in layers:
                raise ValueError("Duplicate layer in Mooncake peer layout")
            region.validate_views()
            layers[name] = region
            layer_views[name] = deserialize_layer_meta_tensors(region.views)
        return cls(
            (meta.remote_tp_size, meta.remote_tp_rank),
            meta.remote_pp_size,
            meta.requires_draft_context_kv,
            meta.physical_blocks_per_group,
            layers,
            layer_views,
        )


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


def _tp_slices(
    src: TransferRegion,
    dst: TransferRegion,
    producer: _TransferLayout,
    consumer: _TransferLayout,
) -> list[BlockCopy]:
    """Pair one layer in producer order for both writes and reads."""
    p_size, p_rank = producer.tp
    d_size, d_rank = consumer.tp
    if src.views.keys() != dst.views.keys():
        raise ValueError(f"Missing or incompatible TP views for {src.layer_name}")
    whole = src.contiguous and dst.contiguous and src.views == dst.views
    if (whole or p_size == d_size) and src.page_size != dst.page_size:
        raise ValueError(f"Page length mismatch for {src.layer_name}")

    pairs = pair_shards(
        producer.layer_views[src.layer_name],
        p_size,
        p_rank,
        consumer.layer_views[dst.layer_name],
        d_size,
        receiving=False,
    ).get(d_rank)
    if not pairs:
        return []
    # Identical contiguous pages include padding after replica selection.
    ranges = [(0, 0, src.page_size)] if whole else contiguous_byte_ranges(pairs)
    return [BlockCopy.from_range(src, dst, span) for span in ranges]


def _coalesce_copies(
    layers: Iterable[tuple[TransferRegion, TransferRegion, list[BlockCopy]]],
) -> _GroupCopies:
    """Merge adjacent bytes within each group pair, then identical copies."""
    rows: dict[tuple, list[BlockCopy]] = defaultdict(list)
    for src, dst, copies in layers:
        pair = (src.group_index, dst.group_index)
        rows[pair, src.row, dst.row].extend(copies)

    owners: dict[BlockCopy, list[_GroupPair]] = defaultdict(list)
    for (pair, _, _), row in rows.items():
        for merged in coalesce_byte_ranges(sorted(row)):
            copy = BlockCopy(*merged)
            if pair not in owners[copy]:
                owners[copy].append(pair)
    by_group: _GroupCopies = defaultdict(list)
    for copy, pairs in owners.items():
        by_group[tuple(pairs)].append(copy)
    return dict(by_group)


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


def _physical_block_pair(
    src_ids: list[int], dst_ids: list[int], split: int
) -> tuple[list[int], list[int]]:
    """Normalize logical pairs before expanding consecutive kernel blocks."""
    src, dst = _normalize_paired_block_order(src_ids, dst_ids)
    if split == 1 or not src:
        return src, dst
    return expand_block_ids(src, split).tolist(), expand_block_ids(dst, split).tolist()


def _group_blocks(
    request: TransferRequest,
    plan: TransferPlan,
) -> Iterator[tuple[list[BlockCopy], list[int], list[int]]]:
    """Pair each group's suffix before combining groups that share copies."""
    source, target = request.src_block_ids, request.dst_block_ids
    if not plan.remapped and not (len(source) == len(target) == len(plan.splits)):
        raise ValueError("KV group count mismatch")
    for pairs, copies in plan.by_group.items():
        src_ids: list[int] = []
        dst_ids: list[int] = []
        for i, j in pairs:
            if i >= len(source) or j >= len(target):
                raise ValueError("Region-mapped imports reference a missing KV group")
            src, dst = source[i], target[j]
            if plan.remapped:
                if any(block <= 0 for block in src + dst):
                    raise ValueError("Region-mapped imports cannot transfer null pages")
            elif i in plan.mamba_groups:
                src = [b for b in src if b != NULL_BLOCK_ID]
                dst = [b for b in dst if b != NULL_BLOCK_ID]
            if len(src) < len(dst):
                raise ValueError("P num blocks less than D")
            if dst:
                left, right = _physical_block_pair(
                    src[-len(dst) :], dst, plan.splits[i]
                )
                src_ids.extend(left)
                dst_ids.extend(right)
        if src_ids:
            yield copies, src_ids, dst_ids


_Descriptors = tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.uint64]]


def _descriptors(
    copies: list[BlockCopy], src_ids: Sequence[int], dst_ids: Sequence[int]
) -> Iterator[_Descriptors]:
    src = np.asarray(src_ids, dtype=np.uint64)
    dst = np.asarray(dst_ids, dtype=np.uint64)
    runs = None
    for copy in copies:
        if copy.size == copy.src_stride == copy.dst_stride:
            if runs is None:
                starts, lengths = _contiguous_runs(src, dst)
                runs = src[starts], dst[starts], lengths.astype(np.uint64)
            left, right, counts = runs
            sizes = counts * np.uint64(copy.size)
        else:
            left, right = src, dst
            sizes = np.full(len(src), copy.size, dtype=np.uint64)
        yield (
            left * np.uint64(copy.src_stride) + np.uint64(copy.src),
            right * np.uint64(copy.dst_stride) + np.uint64(copy.dst),
            sizes,
        )


def _concat_descriptors(chunks: list[_Descriptors]) -> _Descriptors:
    if not chunks:
        empty = np.empty(0, dtype=np.uint64)
        return empty, empty.copy(), empty.copy()
    if len(chunks) == 1:
        return chunks[0]
    src, dst, sizes = zip(*chunks)
    return np.concatenate(src), np.concatenate(dst), np.concatenate(sizes)


def plan_transfer_descriptors(
    requests: Sequence[TransferRequest], plan: TransferPlan
) -> tuple[
    NDArray[np.uint64],
    NDArray[np.uint64],
    NDArray[np.uint64],
    list[ReqId],
    str | None,
]:
    """Apply a producer-to-consumer plan to each request atomically."""
    chunks: list[_Descriptors] = []
    err_reqs: list[ReqId] = []
    err_msg: str | None = None
    for request in requests:
        if not plan.by_group or not any(request.dst_block_ids):
            continue
        try:
            groups = list(_group_blocks(request, plan))
        except ValueError as exc:
            logger.error("req %s: %s", request.key, exc)
            err_reqs.append(request.key)
            err_msg = err_msg or str(exc)
            continue
        for copies, src, dst in groups:
            chunks.extend(_descriptors(copies, src, dst))

    return (*_concat_descriptors(chunks), err_reqs, err_msg)


def _drain(items: set[ReqId]) -> set[ReqId]:
    """Empty a set that other threads may be adding to."""
    drained: set[ReqId] = set()
    while items:
        drained.add(items.pop())
    return drained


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
    """D already excluded its scratch slots. Drop P's before compacting nulls."""
    if num_speculative_blocks:
        source = source[:-num_speculative_blocks]
    src = tuple(block for block in source if block != null_block)
    dst = tuple(block for block in destination if block != null_block)
    if len(src) < len(dst):
        raise ValueError("Producer is missing required recurrent state slots")
    return _BlockSlice(src[-len(dst) :] if dst else (), dst, token_end)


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
    blocks: _BlockSlice


@dataclass
class SendResult:
    progress: list[tuple[str, WorkerKey, str, int]] = field(default_factory=list)


class LayerTransfer(NamedTuple):
    remote_group: int
    split: int
    copies: list[BlockCopy]


@dataclass(frozen=True)
class PeerLayout:
    layers: dict[str, LayerTransfer]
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
            if not meta.regions:
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.LAYOUT_MISS
                )
                await sock.send_multipart(
                    (identity, self._worker._encoder.encode(response))
                )
                return
            layers = worker._prepare_layerwise_regions(meta)
            remote_kv_cache_names: dict[int, list[str]] = {}
            for name in layers:
                remote_kv_cache_names.setdefault(
                    worker._layer_index_by_name[name], []
                ).append(name)
            layout = PeerLayout(
                layers,
                remote_kv_cache_names,
                sorted(layers),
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
                for name, layer in layout.layers.items()
                if blocks and blocks[layer.remote_group]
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
        return only_restores_canonical_kv(kv_transfer_config)

    @property
    def supports_transfer_polling(self) -> bool:
        # Keep layerwise completion accounting on its existing step path.
        return not self.connector_config.layerwise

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
    ):
        assert vllm_config.kv_transfer_config is not None
        self.connector_config = resolve_connector_config(vllm_config.kv_transfer_config)
        if self.connector_config.layerwise:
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
                vllm_config,
                self.engine_id,
                kv_cache_config,
                connector_config=self.connector_config,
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
    ) -> tuple[int, bool]:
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

    ############################################################
    # Worker Side Methods
    ############################################################
    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: KVTransferConfig) -> bool:
        return supports_sleep_mode(kv_transfer_config, os.environ)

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

    def can_preempt(self, request_id: str) -> bool:
        return (
            self.connector_scheduler is None
            or self.connector_scheduler.far.can_preempt(request_id)
        )

    def wait_for_save(self) -> None:
        assert self.connector_worker is not None
        metadata = self._connector_metadata
        assert metadata is None or isinstance(metadata, MooncakeConnectorMetadata)
        self.connector_worker.wait_for_save(metadata)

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
        super().__init__(vllm_config, role, kv_cache_config)
        if role == KVConnectorRole.WORKER:
            self.connector_worker = MooncakeConnectorWorker(
                vllm_config,
                self.engine_id,
                kv_cache_config,
                connector_config=self.connector_config,
            )

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: KVTransferConfig) -> bool:
        return not compression_enabled(
            kv_transfer_config.kv_connector_extra_config
        ) and super().supports_sleep_mode(kv_transfer_config)

    @classmethod
    def build_worker_memory_plan(
        cls,
        vllm_config: VllmConfig,
        kv_cache_specs: dict[str, Any],
    ) -> KVConnectorWorkerMemoryPlan:
        from .compression.adapter import build_memory_plan

        plan = build_memory_plan(vllm_config, kv_cache_specs)
        if plan is None:
            return KVConnectorWorkerMemoryPlan()
        return KVConnectorWorkerMemoryPlan(
            reserved_bytes=plan.reserved_bytes,
            connector_data=plan,
        )

    def initialize_worker_memory(
        self, memory_plan: KVConnectorWorkerMemoryPlan | None
    ) -> None:
        assert self.connector_worker is not None
        self.connector_worker.initialize_worker_memory(memory_plan)

    def shutdown(self):
        if self.connector_worker is not None:
            self.connector_worker.shutdown()


class MooncakeConnectorScheduler:
    """Implementation of Scheduler side methods."""

    @property
    def _layerwise(self) -> bool:
        return self.connector_config.layerwise

    @property
    def _kv_lease_duration(self) -> float | None:
        return self.connector_config.kv_lease_duration

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
        *,
        connector_config: MooncakeConnectorConfig,
    ):
        self.connector_config = connector_config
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

        # Requests that need to start recv/send.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        self._reqs_need_recv: dict[ReqId, tuple[Request, list[list[int]], int]] = {}
        self._reqs_need_send: dict[ReqId, tuple[Request, list[list[int]]]] = {}
        # Reqs to remove from processed set because they're not to send after
        # remote prefill or aborted.
        self._reqs_not_processed: set[TransferId] = set()
        self._reqs_to_commit: set[TransferId] = set()
        self._compression_configured = compression_enabled(
            vllm_config.kv_transfer_config.kv_connector_extra_config
        )
        self.far = ForwardAnchoredSends(
            kv_cache_config,
            enabled=self.is_kv_producer
            and not self._compression_configured
            and not self._layerwise
            and not vllm_config.kv_transfer_config.enable_kv_checksum
            and current_platform.is_cuda_alike(),
        )

        # D side: requests whose KV P still holds under a lease, from arrival
        # until the pull settles. A request can wait in the queue for longer
        # than the lease, so renewal cannot wait until it is scheduled.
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

    def get_exchange_clipped_blocks(
        self,
        block_ids: tuple[list[int], ...] | list[list[int]],
    ) -> list[list[int]]:
        """Clip sliding windows and keep only the running state on layerwise D."""
        if len(block_ids) == 0:
            return []
        if len(block_ids) == len(self.kv_cache_config.transfer_group_ids):
            selected = list(block_ids)
        else:
            selected = list(self.kv_cache_config.select_transfer_block_ids(block_ids))
        clip_ssm = self._layerwise and self._has_mamba
        if not self._is_hma_required and not clip_ssm:
            return selected
        for i, blocks in enumerate(selected):
            if self._is_hma_required and (n_sw := self.blocks_per_sw[i]):
                selected[i] = blocks[-n_sw:]
            elif clip_ssm:
                params = self.kv_cache_config.transfer_groups[i].manager_config.params
                if isinstance(params, MambaManager.Params):
                    selected[i] = clip_ssm_state_blocks(
                        blocks, params.num_speculative_blocks
                    )
        return selected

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
        # Both peers opt in to prefill the tail from the last Mamba checkpoint.
        if not self.connector_config.mamba_checkpoint_backoff:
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
    ) -> tuple[int, bool]:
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
                local_block_ids = self.get_exchange_clipped_blocks(unhashed_block_ids)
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
                self.far.track(request)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = MooncakeConnectorMetadata()

        # Loop through scheduled reqs and convert to PullReqMeta.
        if not self.is_kv_producer:
            for req_id, pending_recv in self._reqs_need_recv.items():
                req, block_ids, num_external_tokens = pending_recv
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    num_tokens=self._get_remote_prefill_token_count(req)
                    if self._compression_configured
                    else None,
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
                    num_tokens=min(
                        req.num_computed_tokens - req.num_in_flight_tokens,
                        req.num_prompt_tokens,
                    )
                    if self._compression_configured
                    else None,
                    load_remote_cache=False,
                )
            self._reqs_need_send.clear()
            # Sent to D on the MooncakeXferResponse that reports the transfer.
            meta.kv_checksums = scheduler_output.kv_checksums_to_send or {}
            for req, prompt_blocks in self.far.arm(
                scheduler_output, self._kv_cache_manager
            ):
                assert req.kv_transfer_params is not None
                meta.reqs_to_arm[req.request_id] = (
                    req.kv_transfer_params["transfer_id"],
                    self.get_exchange_clipped_blocks(prompt_blocks),
                )
            meta.reqs_to_commit, self._reqs_to_commit = self._reqs_to_commit, set()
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

        was_armed = self.far.finish(request)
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
            return was_armed, None
        if was_armed:
            # The worker holds the armed send's completion until committed.
            self._reqs_to_commit.add(params["transfer_id"])
            return True, None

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
                else self.get_exchange_clipped_blocks(block_ids),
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

    _uses_reader_pool_on_decode: ClassVar[bool] = False
    _compression_configured = False
    _session_process: SessionProcess | None = None
    compression: Any = None

    @property
    def _layerwise(self) -> bool:
        return self.connector_config.layerwise

    @property
    def _kv_lease_duration(self) -> float | None:
        return self.connector_config.kv_lease_duration

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
        *,
        connector_config: MooncakeConnectorConfig,
    ):
        self.connector_config = connector_config
        logger.info("Initializing Mooncake Transfer Engine worker %s", engine_id)

        self.vllm_config = vllm_config
        # Capture device BEFORE TransferEngine init — MNNVL's NVLink allocator
        # may change the current CUDA device during engine.initialize().
        self.device_id = torch.accelerator.current_device_index()
        current_platform.set_device(self.device_id)

        self.hostname = get_ip()

        assert (kv_transfer_config := vllm_config.kv_transfer_config)
        self.is_kv_producer: bool = kv_transfer_config.kv_role == "kv_producer"
        self.is_kv_consumer: bool = kv_transfer_config.kv_role == "kv_consumer"
        extra = kv_transfer_config.kv_connector_extra_config
        self._compression_configured = compression_enabled(extra)
        if self._compression_configured:
            validate_session_process_mode()
            if kv_transfer_config.kv_role == "kv_both":
                raise ValueError("Mooncake compression does not support kv_both")
            parallel = vllm_config.parallel_config
            if (
                self._uses_reader_pool_on_decode
                or self._layerwise
                or kv_transfer_config.enable_kv_checksum
                or self._kv_lease_duration is not None
                or parallel.prefill_context_parallel_size > 1
                or parallel.decode_context_parallel_size > 1
            ):
                raise ValueError(
                    "Compression requires push mode without layerwise transfer, "
                    "checksums, leases or context parallelism"
                )
        needs_registration = not self.is_kv_consumer and self.pcp_rank == 0
        selection = resolve_transfer_engine_with_sources(extra)
        cfg, tent_overrides = resolve_worker_config(
            extra,
            uses_worker_pool=not self.is_kv_consumer
            or self._uses_reader_pool_on_decode,
            connector=connector_config,
            engine_sources=selection.sources,
            needs_bootstrap_registration=needs_registration,
            get_typed=lambda name: getattr(envs, name),
            is_set=envs.is_set,
            get_raw=os.environ.get,
            tent_default_timeout_s=DEFAULT_TRANSFER_TIMEOUT_S,
        )
        self.worker_config = cfg

        self._peermem_env_observation: PeermemEnvObservation | None = None
        if vllm_config.cache_config.enable_extensible_kv_cache:
            # Default to DMA-BUF before initializing the transfer engine.
            name = "WITH_NVIDIA_PEERMEM"
            preexisting = name in os.environ
            value = os.environ.setdefault(name, "0")
            self._peermem_env_observation = PeermemEnvObservation(
                source="preexisting" if preexisting else "adapter_default",
                enabled=value != "0",
            )
            if (
                cfg.mooncake_protocol == "rdma"
                and self._peermem_env_observation.enabled
            ):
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

        engine_cls = _load_transfer_engine() if cfg.transfer_engine == "te" else None
        if cfg.transfer_engine == "te" and engine_cls is None:
            logger.error("Mooncake is not available")
            raise RuntimeError("Mooncake is not available")
        logger.info(
            "The Mooncake Transfer Engine is using %s as its protocol.",
            cfg.mooncake_protocol,
        )
        logger.info("The Mooncake connector is using %s.", cfg.transfer_engine)
        self.transfer_backend: TransferBackend = create_transfer_backend(
            cfg.transfer_engine,
            engine_cls=engine_cls,
            hostname=self.hostname,
            protocol=cfg.mooncake_protocol,
            device_name=cfg.device_name,
            transfer_timeout_s=cfg.transfer_timeout_s,
            overrides=tent_overrides,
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
                protocol=str(cfg.mooncake_protocol),
            )

        self._remote_agents: dict[EngineId, dict[int, dict[int, str]]] = {}
        self._pending_bootstrap_queries: dict[str, asyncio.Event] = {}
        self.side_channel_port: int = 0  # we will bind it in register_kv_caches()
        self.engine_id: EngineId = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.seen_base_addresses: list[int] = []
        self._kv_data_lens: list[int] = []
        self._kv_unregistered = False
        self._layout_by_peer: OrderedDict[tuple, TransferPlan] = OrderedDict()
        self._kv_layout_id = 0
        # Decode side: worker addresses that echoed the current layout_id.
        self._acked_layout_peers: set[str] = set()

        assert (parallel_config := vllm_config.parallel_config)
        dp_rank = parallel_config.data_parallel_index
        dp_local_rank = parallel_config.data_parallel_rank_local
        self.dp_rank = dp_local_rank if parallel_config.local_engines_only else dp_rank
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.pp_rank = get_pp_group().rank_in_group

        self.device_kv_caches: dict[str, torch.Tensor] = {}
        self.reqs_need_send: dict[TransferId, SendBlockMeta] = {}
        # Non-sending PCP replicas track armed sends to report completion on
        # commit or cancel without touching sender_loop.
        self._pcp_armed_reqs: dict[TransferId, ReqId] = {}
        # Expired transfers in expiry order, so a late pull fails at once
        # instead of waiting for a prefill that already happened.
        self._expired_transfer_ids: OrderedDict[TransferId, float] = OrderedDict()

        # For kv_both, we will act both prefiller and decoder.
        if not self.is_kv_consumer and not self._compression_configured:
            # Background threads for sending kvcaches to D.
            # Each pool thread must be bound to the correct CUDA device
            # because CUDA device selection is thread-local.
            self._sender_executor = ThreadPoolExecutor(
                max_workers=cfg.num_workers,
                thread_name_prefix="vllm-mooncake-sender",
                initializer=self._bind_sender_thread_device,
            )
            # Bound transfer admission to match the executor pool.
            self._sender_transfer_semaphore = asyncio.Semaphore(
                cast(int, cfg.num_workers)
            )
            self._event_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="vllm-mooncake-kv-ready",
                initializer=self._bind_sender_thread_device,
            )
            logger.debug(
                "Mooncake Prefiller: use %d workers to send kvcaches",
                cfg.num_workers,
            )
            self.sender_loop = asyncio.new_event_loop()
            # Background thread for processing new sending requests.
            self._sender_listener_t = threading.Thread(
                target=_async_loop, args=(self.sender_loop,), daemon=True
            )
            self._sender_listener_t.start()

        # Start bootstrap server on global rank 0.
        if cfg.needs_bootstrap_registration and should_launch_bootstrap_server(
            parallel_config, external_address=cfg.bootstrap_server_address
        ):
            _, port = get_mooncake_bootstrap_addr(
                parallel_config,
                external_address=cfg.bootstrap_server_address,
                embedded_port=cfg.bootstrap_port,
            )
            self.bootstrap_server = MooncakeBootstrapServer("0.0.0.0", port)
            self.bootstrap_server.start()

        if not self.is_kv_producer and not self._compression_configured:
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
        spec = vllm_config.speculative_config
        self._layout = _TransferLayout(
            (self.tp_size, self.tp_rank),
            self.pp_size,
            requires_draft_context_kv=(
                spec is not None and spec.speculator_config.projects_context_kv
            ),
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

    def __del__(self):
        # A constructor that raised before the ZeroMQ context existed still
        # reaches this hook, so only shut down a worker that got that far.
        if getattr(self, "async_zmq_ctx", None) is not None:
            self.shutdown()

    def shutdown(self):
        """Cleanup background threads on destruction."""
        if getattr(self, "_shutdown_complete", False):
            return
        self._shutdown_complete = True
        session_process = getattr(self, "_session_process", None)
        if session_process is not None:
            try:
                session_process.shutdown()
            except Exception:
                logger.exception(
                    "Compression helper shutdown is unsafe; retaining registered memory"
                )
                return
            self._session_process = None
        if self._layerwise:
            self._shutdown_layerwise()
            return
        shared_engine = getattr(self, "_shared_engine", None)
        if shared_engine is not None:
            clear_shared_transfer_engine(shared_engine)
        loops_stopped = True
        if not self.is_kv_consumer and not self._compression_configured:
            loops_stopped = (
                self._stop_loop(self.sender_loop, self._sender_listener_t)
                and loops_stopped
            )
        bootstrap = getattr(self, "bootstrap_server", None)
        if bootstrap is not None:
            bootstrap.shutdown()
        if not self.is_kv_producer and not self._compression_configured:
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
        if hasattr(self, "transfer_backend"):
            self.transfer_backend.shutdown()
        if self.compression is not None:
            self.compression.shutdown()

    def _shutdown_executors(self) -> None:
        """Stop the worker pools once the loops that feed them are gone."""
        for attr in ("_sender_executor", "_event_executor"):
            executor = getattr(self, attr, None)
            if executor is not None:
                executor.shutdown(wait=False)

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
        event_executor = getattr(self, "_event_executor", None)
        if event_executor is not None:
            event_executor.shutdown(wait=False)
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
        cfg = self.worker_config
        host, port = get_mooncake_bootstrap_addr(
            self.vllm_config.parallel_config,
            external_address=cfg.bootstrap_server_address,
            embedded_port=cfg.bootstrap_port,
        )
        url = make_zmq_path("http", host, port) + "/register"
        worker_addr = make_zmq_path("tcp", self.hostname, self.side_channel_port)
        payload = RegisterWorkerPayload(
            engine_id=self.engine_id,
            dp_rank=self.dp_rank,
            tp_rank=self.tp_rank,
            pp_rank=self.pp_rank,
            addr=worker_addr,
        )
        timeout = self.worker_config.connector_timeout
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
        if meta.protocol_version != int(self._layerwise):
            raise ValueError("Mooncake peers must use the same transfer_mode")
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
        if meta.layout_id and not meta.regions:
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
            plan = stored
        else:
            try:
                plan = self._prepare_push_plan(meta)
            except (ValueError, RuntimeError, OverflowError) as exc:
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.ERROR,
                    err_msg=str(exc),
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
                    timeout=self.worker_config.abort_request_timeout,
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
                    rejected_reqs: list[ReqId] = []
                    rejected_msg: str | None = None
                    failed: set[ReqId] | None = None
                    peer = (
                        meta.remote_hostname,
                        meta.remote_port,
                        meta.remote_tp_rank,
                        meta.remote_pp_rank,
                        meta.remote_pcp_rank,
                    )
                    try:
                        for d_req_id, send_meta in done_reqs:
                            # Recheck after admission (may have expired or cancelled).
                            live = (
                                self.reqs_need_send.get(send_meta.transfer_id)
                                is send_meta
                            )
                            if (
                                live
                                and not send_meta.cancelled
                                and peer not in send_meta.claimed_peers
                                and not (
                                    send_meta.need_send
                                    and send_meta.sent + send_meta.sending
                                    >= send_meta.need_send
                                )
                            ):
                                # Mark it sending to avoid expiration.
                                send_meta.claimed_peers.add(peer)
                                send_meta.sending += 1
                                ready_reqs.append((d_req_id, send_meta))
                                if not send_meta.need_send:
                                    self.resolve_need_send(
                                        send_meta,
                                        remote_tp_ranks,
                                        meta.remote_pp_size,
                                        meta.remote_pcp_size,
                                    )
                            elif send_meta.cancelled:
                                rejected_reqs.append(d_req_id)
                                rejected_msg = (
                                    rejected_msg or "Request cancelled on P side."
                                )
                                logger.warning(
                                    "Request %s cancelled before sending on P side.",
                                    d_req_id,
                                )
                            elif live:
                                rejected_reqs.append(d_req_id)
                                reason = (
                                    "Duplicate pull from consumer worker on P side."
                                    if peer in send_meta.claimed_peers
                                    else "Transfer already satisfied on P side."
                                )
                                rejected_msg = rejected_msg or reason
                                logger.warning(
                                    "Request %s rejected on P side: %s",
                                    d_req_id,
                                    reason,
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
                        ) = self._plan_writes(
                            ready_reqs,
                            meta,
                            plan,
                        )
                        if rejected_reqs:
                            err_reqs = [*rejected_reqs, *err_reqs]
                            err_msg = (
                                rejected_msg
                                if err_msg is None
                                else f"{rejected_msg}; {err_msg}"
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

                        failed = err_req_set
                    finally:
                        for d_req_id, send_meta in ready_reqs:
                            if (
                                failed is not None
                                and d_req_id not in failed
                                and not send_meta.cancelled
                            ):
                                send_meta.sent += 1
                            else:
                                send_meta.claimed_peers.discard(peer)
                            send_meta.sending -= 1
                            if send_meta.sending != 0:
                                continue
                            if send_meta.cancelled:
                                if (
                                    self.reqs_need_send.get(send_meta.transfer_id)
                                    is send_meta
                                ):
                                    self._drop_transfer(
                                        send_meta.transfer_id, abort=True
                                    )
                                self.finished_sending_reqs.add(send_meta.p_req_id)
                            elif (
                                not send_meta.awaiting_commit
                                and send_meta.need_send
                                and send_meta.sent >= send_meta.need_send
                                and self._drop_transfer(send_meta.transfer_id)
                                is not None
                            ):
                                self.finished_sending_reqs.add(send_meta.p_req_id)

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
    def _plan_writes(
        ready_reqs: list[tuple[ReqId, SendBlockMeta]],
        meta: MooncakeXferMetadata,
        plan: TransferPlan,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[ReqId], str | None]:
        requests = [
            TransferRequest(req_id, send.local_block_ids, meta.req_blocks[req_id][1])
            for req_id, send in ready_reqs
        ]
        return plan_transfer_descriptors(requests, plan)

    def _validate_region_mapped_layout(
        self,
        producer: _TransferLayout,
        consumer: _TransferLayout,
        pairs: list[tuple[TransferRegion, TransferRegion]],
    ) -> None:
        if not self.use_mla or any(
            layout.pp_size != 1 or any(s != 1 for s in layout.splits)
            for layout in (producer, consumer)
        ):
            raise ValueError("Region-mapped imports require PP1 and unsplit MLA pages")
        if len(pairs) != len(consumer.layers):
            raise ValueError("Region-mapped imports require matching layer sets")
        for source, destination in pairs:
            if source.page_size != destination.page_size:
                raise ValueError(
                    "Region-mapped source and destination payloads differ "
                    f"for layer {destination.layer_name}: "
                    f"source={source.page_size}, "
                    f"destination={destination.page_size}"
                )
            if not isinstance(self._layer_specs[source.layer_name], MLAAttentionSpec):
                raise ValueError("Region-mapped imports require MLA layers")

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

    @property
    def registered_regions(self) -> list[TransferRegion]:
        return list(self._layout.layers.values())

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

        config = self.kv_cache_config
        memory = kv_caches.memory
        registered_pools: list[int] = []
        self._layout_by_peer.clear()
        self._acked_layout_peers.clear()
        # Odd, so never 0 (the "layout on every pull" marker).
        self._kv_layout_id = secrets.randbits(63) | 1

        splits = self._resolve_physical_blocks_per_group(kv_caches)
        layers: dict[str, TransferRegion] = {}
        layer_views: dict[str, dict[str, torch.Tensor]] = {}
        # Packed rows start at pool offset zero. Other spans start their own segment.
        segment_starts = {(s.pool, s.offset) for s in memory.segments}
        skip_host = config.hisparse_shared_host_pool and (
            self.tp_rank != get_hisparse_host_leader_rank(self.vllm_config)
        )
        for layer_name in kv_caches:
            layer_spec = self._layer_specs.get(layer_name)
            if layer_spec is None:
                logger.debug(
                    "Skipping layer %s because no KV cache spec is present.",
                    layer_name,
                )
                continue
            group_index = config.transfer_group_index_by_layer[layer_name]
            group = config.transfer_groups[group_index]
            page_spans = memory.layer_spans[layer_name]
            span = page_spans[0]
            pool = span.pool
            if not (skip_host and group.host_resident) and pool not in registered_pools:
                registered_pools.append(pool)
            kernel_blocks = splits[group_index]
            length = sum(s.length for s in page_spans)
            assert span.block_stride % kernel_blocks == 0
            assert length % kernel_blocks == 0
            block = byte_view(kv_caches[layer_name][:1])
            views = layer_spec.slice_for_tp_transfer(block)
            layer_views[layer_name] = views
            # Singleton strides do not affect which bytes a view addresses.
            serialized = serialize_layer_meta_tensors(views)
            for name, (offset, shape, strides) in serialized.items():
                strides = tuple(0 if n == 1 else s for n, s in zip(shape, strides))
                serialized[name] = offset, shape, strides
            region = TransferRegion(
                layer_name=layer_name,
                base_addr=memory.address(span),
                block_stride=span.block_stride // kernel_blocks,
                page_size=length // kernel_blocks,
                group_index=group_index,
                row_offset=0 if (pool, span.offset) in segment_starts else span.offset,
                span_offsets=tuple(s.offset - span.offset for s in page_spans)
                if len(page_spans) > 1
                else (),
                views=serialized,
            )
            region.validate_views()
            layers[layer_name] = region

        registered = {
            tensor.data_ptr(): tensor
            for pool in registered_pools
            for tensor in memory.registration_tensors[pool]
        }
        self.seen_base_addresses = list(registered)
        self._kv_data_lens = [tensor.nbytes for tensor in registered.values()]

        if not registered:
            raise RuntimeError("No KV cache tensors were registered with Mooncake.")

        self._layout = replace(
            self._layout, splits=splits, layers=layers, layer_views=layer_views
        )
        if self._layerwise:
            self._init_layerwise_layout()
        self.transfer_backend.register_regions(
            self._memory_regions(self.seen_base_addresses, self._kv_data_lens)
        )

        self.device_kv_caches = kv_caches
        logger.debug("Registered %d layer regions", len(layers))

        if not self._compression_configured:
            self._start_sender_listener()

    def _start_sender_listener(self) -> None:
        # Only the producer's canonical PCP replica needs a sender listener.
        if not self.worker_config.needs_bootstrap_registration:
            return

        # httpx applies the timeout to each phase (connect, read, write, pool)
        # rather than to the whole request, so budget for all four.
        register_timeout = self.worker_config.connector_timeout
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
        send_meta.claimed_peers.clear()
        if abort:
            send_meta.aborted.set()
            send_meta.ready.set()
        self._on_transfer_dropped(transfer_id)
        return send_meta

    def _on_transfer_dropped(self, transfer_id: TransferId) -> None:
        """Hook called after a transfer leaves reqs_need_send."""

    def initialize_worker_memory(
        self, memory_plan: KVConnectorWorkerMemoryPlan | None
    ) -> None:
        if memory_plan is None or memory_plan.connector_data is None:
            return

        from .compression.adapter import create_worker_runtime

        plan = memory_plan.connector_data
        groups = self.kv_cache_config.transfer_group_index_by_layer
        factors = {
            self._layout.splits[groups[part.layer_name]]
            for part in plan.layout.layer_parts
        }
        if len(factors) != 1:
            raise ValueError("Compressed layers require matching kernel block splits")
        self.compression = create_worker_runtime(
            plan=plan,
            cache_layout=self.kv_cache_config.kv_cache_layout or "LBHNC",
            block_factor=factors.pop(),
            device=torch.device("cuda", self.device_id),
        )
        # KV cache tensors are registered by ``initialize_kv_cache`` before
        # this post allocation hook runs.  Bind them now and register the
        # connector-owned pool with Mooncake before any transfer can start.
        self.compression.bind_kv_caches(
            self.device_kv_caches, self.kv_cache_config.transfer_group_index_by_layer
        )
        compression_ptrs, compression_lens = self.compression.registered_memory()
        self.transfer_backend.register_regions(
            self._memory_regions(compression_ptrs, compression_lens)
        )
        self._start_session_process()
        logger.info(
            "Initialized Mooncake compression session pool: "
            "transport=%s reserved=%d arena=%d "
            "aux_per_slot=%d workspace=%d slots=%d",
            plan.config.transport,
            plan.reserved_bytes,
            plan.layout.arena_bytes,
            plan.layout.aux_arena_bytes,
            plan.codec_workspace_bytes,
            plan.config.slot_count,
        )

    def _start_session_process(self) -> None:
        assert self.compression is not None
        bootstrap_host, bootstrap_port = get_mooncake_bootstrap_addr(
            self.vllm_config.parallel_config,
            external_address=self.worker_config.bootstrap_server_address,
            embedded_port=self.worker_config.bootstrap_port,
        )
        needs_sender = not self.is_kv_consumer
        self._chunk_io = create_chunk_io(self.compression)
        init = InitMessage(
            needs_sender=needs_sender,
            needs_receiver=not self.is_kv_producer,
            register_with_bootstrap=needs_sender,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
            engine_id=self.engine_id,
            dp_rank=self.dp_rank if self.dp_rank is not None else 0,
            hostname=self.hostname,
            rpc_port=self.rpc_port,
            bootstrap_host=bootstrap_host,
            bootstrap_port=bootstrap_port,
            slot_buffers=[
                self._chunk_io.slot_buffers(slot_id)
                for slot_id in range(self.compression.config.slot_count)
            ],
            regions=self.registered_regions,
            physical_blocks_per_group=self._layout.splits,
            requires_draft_context_kv=self._layout.requires_draft_context_kv,
            abort_timeout_s=float(self.worker_config.abort_request_timeout),
            compression_profile=f"buffers-v1:{self._chunk_io.wire_profile}",
            logical_blocks_per_chunk=self.compression.config.logical_blocks_per_chunk,
            fa_group_block_sizes=self._compression_block_sizes(),
        )
        self._session_process = SessionProcess(
            handler=self._session_process_execute,
            init=init,
            finished_sending=self.finished_sending_reqs,
            finished_recving=self.finished_recving_reqs,
            invalid_block_ids=self._invalid_block_ids,
            failed_recving=self._failed_recv_reqs if self._is_hma_required else None,
            stats=self.xfer_stats,
            device_id=self.device_id,
        )
        self._session_process.start()
        logger.info(
            "Mooncake compression session helper started: transport=%s role=%s port=%d",
            self.compression.config.transport,
            "producer" if needs_sender else "consumer",
            self._session_process.side_channel_port,
        )

    def _compression_block_sizes(self) -> dict[int, int]:
        assert self.compression is not None
        return {
            index: self.kv_cache_config.transfer_groups[index].block_size
            for index in self.compression.fa_group_indices
        }

    def _match_compression_blocks(
        self,
        send_meta: SendBlockMeta,
        remote_block_ids: list[list[int]],
    ) -> tuple[list[list[int]], list[list[int]]]:
        if not remote_block_ids:
            remote_block_ids = [[] for _ in send_meta.local_block_ids]
        local_result: list[list[int]] = []
        remote_result: list[list[int]] = []
        for group_index, (local_group, remote_group) in enumerate(
            zip(send_meta.local_block_ids, remote_block_ids, strict=True)
        ):
            is_mamba = issubclass(
                self.kv_cache_config.transfer_groups[group_index].manager_cls,
                MambaManager,
            )
            if is_mamba:
                local_group = [b for b in local_group if b != NULL_BLOCK_ID]
                remote_group = [b for b in remote_group if b != NULL_BLOCK_ID]
            if len(local_group) < len(remote_group):
                raise ValueError("P num blocks less than D")
            local_result.append(
                local_group[-len(remote_group) :] if remote_group else []
            )
            remote_result.append(remote_group)
        return local_result, remote_result

    def _send_compressed_blocks(
        self,
        chunk: CompressedChunk,
        remote_session: str,
        remote_buffers: tuple[BufferSpan, ...],
    ) -> None:
        if len(chunk.buffers) != len(remote_buffers):
            raise ValueError("Compressed buffer count differs between peers")
        sources, destinations, lengths = [], [], []
        for (source, length), (destination, capacity) in zip(
            chunk.buffers, remote_buffers, strict=True
        ):
            if not 0 <= length <= capacity or (length and not (source and destination)):
                raise ValueError("Compressed buffer exceeds the peer slot capacity")
            if length:
                sources.append(source)
                destinations.append(destination)
                lengths.append(length)
        if lengths:
            error = self._send_blocks(
                remote_session,
                np.asarray(sources, dtype=np.uint64),
                np.asarray(destinations, dtype=np.uint64),
                np.asarray(lengths, dtype=np.uint64),
            )
            if error is not None:
                raise RuntimeError(f"Mooncake compressed transfer failed: {error}")

    def _session_process_execute(self, job) -> JobDone:
        if isinstance(job, OpenProducerJob):
            return self._session_job_open_producer(job)
        if isinstance(job, CompressChunkJob):
            return self._session_job_compress_chunk(job)
        if isinstance(job, DecompressChunkJob):
            return self._session_job_decompress_chunk(job)
        if isinstance(job, DrainSlotsJob):
            return self._session_job_drain_slots(job)
        raise ValueError(f"Unsupported session job {type(job).__name__}")

    def _session_job_open_producer(self, job: OpenProducerJob) -> JobDone:
        assert self.compression is not None
        metadata = job.metadata
        if (
            metadata.remote_tp_size != self.tp_size
            or metadata.remote_pp_size != self.pp_size
        ):
            raise ValueError(
                "Compressed Mooncake transport requires matching TP/PP topology"
            )
        raw = not self.compression.config.pipeline
        send_meta = SendBlockMeta(
            p_req_id="",
            transfer_id=job.transfer_id,
            local_block_ids=job.local_block_ids,
            ready=asyncio.Event(),
            expire_time=float("inf"),
            need_send=0,
            sent=0,
            sending=0,
            num_tokens=job.num_tokens,
        )
        local_ids, remote_ids = self._match_compression_blocks(
            send_meta, metadata.req_blocks[job.d_req_id][1]
        )
        if raw:
            valid_tokens_by_group: dict[int, int] = {}
        else:
            assert send_meta.num_tokens is not None
            valid_tokens_by_group = suffix_token_counts(
                send_meta.num_tokens, remote_ids, self._compression_block_sizes()
            )
        # Pair by layer before coalescing. A unified group may interleave
        # compressed full attention and uncompressed sliding-window layers.
        consumer = _TransferLayout.from_peer(metadata)
        producer = self._layout
        if not raw:
            encoded = {part.layer_name for part in self.compression.layout.layer_parts}
            if (
                not encoded <= producer.layers.keys()
                or producer.layers.keys() != consumer.layers.keys()
            ):
                raise ValueError("Compressed KV layer sets differ between peers")
            for src, dst in self._pair_layers(producer, consumer):
                if src.group_index != dst.group_index:
                    raise ValueError("Compressed KV group indices differ between peers")
            # Exclude encoded layers from both layouts before constructing
            # byte copies, including when multiple cache types share a group.
            producer = replace(
                producer,
                layers={
                    name: layer
                    for name, layer in producer.layers.items()
                    if name not in encoded
                },
            )
            consumer = replace(
                consumer,
                layers={
                    name: layer
                    for name, layer in consumer.layers.items()
                    if name not in encoded
                },
            )
        plan = self._plan_layer_copies(producer, consumer)
        src_ptrs, dst_ptrs, lengths, err_reqs, err_msg = plan_transfer_descriptors(
            [TransferRequest(job.d_req_id, local_ids, remote_ids)], plan
        )
        if err_reqs:
            raise RuntimeError(err_msg or "Raw KV transfer planning failed.")
        if len(src_ptrs):
            remote_session = f"{metadata.remote_hostname}:{metadata.remote_port}"
            error = self._send_blocks(remote_session, src_ptrs, dst_ptrs, lengths)
            if error is not None:
                raise RuntimeError(f"Mooncake raw transfer failed: {error}")
        if raw:
            logical_count = 0
        else:
            logical_count = len(
                remote_ids[next(iter(self.compression.fa_group_indices))]
            )
        total_chunks = (
            _compression_total_chunks(
                logical_count, self.compression.config.logical_blocks_per_chunk
            )
            if not raw
            else 0
        )
        return JobDone(
            job_id=job.job_id,
            logical_block_count=logical_count,
            total_chunks=total_chunks,
            local_block_ids=local_ids,
            valid_tokens_by_group=valid_tokens_by_group,
        )

    def _session_job_compress_chunk(self, job: CompressChunkJob) -> JobDone:
        plan = self._chunk_io.plan(
            job.slot_id,
            job.local_block_ids,
            job.chunk_id % 2,
            job.valid_tokens_by_group,
        )
        chunk = self._chunk_io.compress(plan)
        self._send_compressed_blocks(chunk, job.remote_session, job.buffers)
        return JobDone(
            job_id=job.job_id,
            lengths=tuple(length for _, length in chunk.buffers),
            descriptor=chunk.descriptor,
        )

    def _session_job_decompress_chunk(self, job: DecompressChunkJob) -> JobDone:
        plan = self._chunk_io.plan(
            job.slot_id,
            job.local_block_ids,
            job.chunk_id % 2,
            job.valid_tokens_by_group,
        )
        self._chunk_io.decompress(plan, job.lengths, job.descriptor).synchronize()
        return JobDone(job_id=job.job_id)

    def _session_job_drain_slots(self, job: DrainSlotsJob) -> JobDone:
        assert self.compression is not None
        for slot_id in job.slot_ids:
            event = torch.cuda.Event()
            event.record(self.compression.streams[slot_id])
            event.synchronize()
        return JobDone(job_id=job.job_id)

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
                    self.worker_config.abort_request_timeout,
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
        horizon = now - self.worker_config.abort_request_timeout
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
        if self._session_process is not None:
            self._session_process.check_health()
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
        include_layout = (
            not self._kv_layout_id or worker_addr not in self._acked_layout_peers
        )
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
                        (self.worker_config.abort_request_timeout + 60) * 1000,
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
                            self._acked_layout_peers.discard(worker_addr)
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
                        if (
                            self._kv_layout_id
                            and response.layout_id == self._kv_layout_id
                        ):
                            self._acked_layout_peers.add(worker_addr)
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
        if pull_meta.pull_tasks_count == 0 and any(pull_meta.local_block_ids):
            self.finished_recving_reqs.add(pull_meta.d_req_id)
        if self._layerwise and pull_meta.pull_tasks_count == 0:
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
                timeout=self.worker_config.connector_timeout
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

        if self._layerwise and not worker_addrs:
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
                send_meta.num_tokens = metadata.num_tokens.get(p_req_id)
                send_meta.kv_checksums = metadata.kv_checksums.get(p_req_id)
                send_meta.expire_time = time.perf_counter() + (
                    self.worker_config.kv_retention_timeout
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
        expired = getattr(self, "_expired_transfer_ids", None)
        for transfer_id in metadata.reqs_to_commit:
            send_meta = self.reqs_need_send[transfer_id]
            send_meta.awaiting_commit = False
            if send_meta.cancelled:
                self._drop_transfer(transfer_id, abort=True)
                if expired is not None:
                    expired[transfer_id] = time.perf_counter()
                self.finished_sending_reqs.add(send_meta.p_req_id)
            elif (
                send_meta.sending == 0
                and send_meta.need_send
                and send_meta.sent >= send_meta.need_send
            ):
                # D pulled everything before request_finished() committed it.
                self._drop_transfer(transfer_id)
                self.finished_sending_reqs.add(send_meta.p_req_id)
            elif send_meta.ready.is_set():
                send_meta.expire_time = time.perf_counter() + (
                    self.worker_config.kv_retention_timeout
                )
        for transfer_id in metadata.reqs_not_processed:
            # A pull that arrives after the abort must fail at once instead of
            # creating a placeholder that waits for blocks that never come.
            if expired is not None:
                expired[transfer_id] = time.perf_counter()
            aborted_meta = self.reqs_need_send.get(transfer_id)
            if aborted_meta is not None:
                aborted_meta.cancelled = True
                self._drop_transfer(transfer_id, abort=True)
                if not aborted_meta.sending and aborted_meta.awaiting_commit:
                    # Armed: the scheduler holds its blocks until reported.
                    self.finished_sending_reqs.add(aborted_meta.p_req_id)

    async def _arm_send_reqs(
        self,
        reqs_to_arm: dict[ReqId, tuple[TransferId, list[list[int]]]],
        kv_ready: torch.cuda.Event,
    ):
        armed = []
        for p_req_id, (transfer_id, block_ids) in reqs_to_arm.items():
            send_meta = self.reqs_need_send.setdefault(
                transfer_id,
                SendBlockMeta(p_req_id, transfer_id, [], asyncio.Event()),
            )
            send_meta.p_req_id = p_req_id
            send_meta.local_block_ids = block_ids
            send_meta.awaiting_commit = True
            armed.append(send_meta)
        try:
            await self.sender_loop.run_in_executor(
                self._event_executor, kv_ready.synchronize
            )
        except Exception:
            logger.exception("Failed waiting for KV-ready event on armed sends")
            expired = getattr(self, "_expired_transfer_ids", None)
            for send_meta in armed:
                if self.reqs_need_send.get(send_meta.transfer_id) is not send_meta:
                    continue
                send_meta.cancelled = True
                if not send_meta.awaiting_commit:
                    self._drop_transfer(send_meta.transfer_id, abort=True)
                    if expired is not None:
                        expired[send_meta.transfer_id] = time.perf_counter()
                    self.finished_sending_reqs.add(send_meta.p_req_id)
                else:
                    send_meta.ready.set()
            return
        lease = self.worker_config.kv_retention_timeout
        for send_meta in armed:
            # Skip sends cancelled while the forward was still running.
            if self.reqs_need_send.get(send_meta.transfer_id) is send_meta:
                send_meta.ready.set()
                if not send_meta.awaiting_commit:
                    send_meta.expire_time = time.perf_counter() + lease

    async def _send_lease_heartbeats(
        self, lease_heartbeats: dict[EngineId, LeaseHeartbeat]
    ):
        for remote_engine_id, heartbeat in lease_heartbeats.items():
            asyncio.create_task(self._send_lease_heartbeat(remote_engine_id, heartbeat))

    def start_load_kv(self, metadata: MooncakeConnectorMetadata):
        if self._compression_configured:
            if self._session_process is None:
                raise RuntimeError("Compression worker memory must be initialized")
            if not self.is_kv_producer and metadata.reqs_to_recv:
                self._session_process.publish(_consumer_session_metadata(metadata))
            if not self.is_kv_consumer and (
                metadata.reqs_to_send or metadata.reqs_not_processed
            ):
                self._session_process.publish(_producer_session_metadata(metadata))
            return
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
            for transfer_id in metadata.reqs_to_commit | metadata.reqs_not_processed:
                if (
                    armed_req_id := self._pcp_armed_reqs.pop(transfer_id, None)
                ) is not None:
                    self.finished_sending_reqs.add(armed_req_id)
            for req_id, (transfer_id, _) in metadata.reqs_to_arm.items():
                self._pcp_armed_reqs[transfer_id] = req_id
        elif (
            metadata.reqs_to_send
            or metadata.reqs_not_processed
            or metadata.reqs_to_commit
        ):
            asyncio.run_coroutine_threadsafe(
                self.record_send_reqs(metadata), self.sender_loop
            )

    def _pair_layers(
        self, producer: _TransferLayout, consumer: _TransferLayout
    ) -> list[tuple[TransferRegion, TransferRegion]]:
        """Pair the common PP layers in producer order."""
        if (
            consumer.requires_draft_context_kv
            and not producer.requires_draft_context_kv
        ):
            raise ValueError(
                "Missing draft context KV. Configure the same drafter on prefill."
            )
        src_splits = producer.splits
        dst_splits = consumer.splits
        partial = self._layerwise or producer.pp_size != consumer.pp_size
        pairs = []
        for name, src in producer.layers.items():
            dst = consumer.layers.get(name)
            if dst is None:
                if partial:
                    continue
                raise ValueError(f"No matching consumer layer for {name}")
            i, j = src.group_index, dst.group_index
            if not (0 <= i < len(src_splits) and 0 <= j < len(dst_splits)):
                raise ValueError(f"Missing kernel block split for {name}")
            if src_splits[i] <= 0 or src_splits[i] != dst_splits[j]:
                raise ValueError(f"Expected matching kernel block splits for {name}")
            pairs.append((src, dst))
        return pairs

    def _plan_layer_copies(
        self, producer: _TransferLayout, consumer: _TransferLayout
    ) -> TransferPlan:
        pairs = self._pair_layers(producer, consumer)
        remapped = any(src.group_index != dst.group_index for src, dst in pairs)
        if remapped:
            self._validate_region_mapped_layout(producer, consumer, pairs)
        copies = _coalesce_copies(
            (src, dst, _tp_slices(src, dst, producer, consumer)) for src, dst in pairs
        )
        mamba_groups = frozenset(
            i
            for i, group in enumerate(self.kv_cache_config.transfer_groups)
            if issubclass(group.manager_cls, MambaManager)
        )
        return TransferPlan(copies, tuple(producer.splits), mamba_groups, remapped)

    def _prepare_pull_plan(self, meta: MooncakeXferMetadata) -> TransferPlan:
        return self._plan_layer_copies(_TransferLayout.from_peer(meta), self._layout)

    def _prepare_push_plan(self, meta: MooncakeXferMetadata) -> TransferPlan:
        plan = self._plan_layer_copies(self._layout, _TransferLayout.from_peer(meta))
        if meta.layout_id:
            key = self._peer_layout_key(meta)
            self._layout_by_peer[key] = plan
            self._layout_by_peer.move_to_end(key)
            if len(self._layout_by_peer) > _MAX_PEER_LAYOUTS:
                self._layout_by_peer.popitem(last=False)
        return plan

    def _peer_layout_key(self, meta: MooncakeXferMetadata) -> tuple:
        return (
            meta.remote_hostname,
            meta.remote_port,
            meta.remote_tp_rank,
            meta.remote_pp_size,
            meta.remote_tp_size,
            meta.layout_id,
        )

    def _lookup_peer_layout(self, meta: MooncakeXferMetadata) -> TransferPlan | None:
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
        # Filter the wire request only; all ranks retain their completion state.
        req_blocks = {
            req_id: (
                pull_meta.transfer_id,
                self._filter_host_block_ids(pull_meta.local_block_ids),
            )
            for req_id, pull_meta in pull_metas.items()
        }
        meta = self._build_xfer_metadata(req_blocks, include_regions=include_layout)
        meta.remote_pp_rank = self.pp_rank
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
        return MooncakeXferMetadata(
            remote_hostname=self.hostname,
            remote_port=self.rpc_port,
            remote_tp_size=self.tp_size,
            remote_tp_rank=self.tp_rank,
            remote_pp_size=self.pp_size,
            physical_blocks_per_group=(self._layout.splits if include_regions else []),
            layout_id=self._kv_layout_id,
            req_blocks=req_blocks,
            regions=self.registered_regions if include_regions else [],
            requires_draft_context_kv=(
                include_regions and self._layout.requires_draft_context_kv
            ),
            read_lease_timeout_s=read_lease_timeout_s,
        )

    def _init_layerwise_state(self) -> None:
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
                self.worker_config.kv_retention_timeout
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
    ) -> dict[str, LayerTransfer]:
        producer = self._layout
        consumer = _TransferLayout.from_peer(meta)
        layers = {}
        for src, dst in self._pair_layers(producer, consumer):
            name = src.layer_name
            group = self.kv_cache_config.transfer_groups[src.group_index]
            if (
                issubclass(group.manager_cls, (MambaManager, CircularBufferManager))
                and self.tp_size != meta.remote_tp_size
            ):
                raise ValueError("Recurrent states currently require equal TP sizes")
            if meta.cache_specs.get(name) != self._cache_specs[name]:
                raise ValueError(f"Incompatible cache semantics for {name}")
            copies = _tp_slices(src, dst, producer, consumer)
            if copies:
                layers[name] = LayerTransfer(
                    dst.group_index, producer.splits[src.group_index], copies
                )
        return layers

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
        writers: dict[tuple[int, int, int, int], str] = {}
        for region in self._layout.layers.values():
            key = (
                region.group_index,
                region.base_addr,
                region.block_stride,
                region.page_size,
            )
            if writers.setdefault(key, region.layer_name) != region.layer_name:
                raise ValueError("Layerwise cannot distinguish aliased cache writers")
        self._layer_index_by_name = {
            name: extract_layer_index(name) for name in self._layout.layers
        }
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
                    time.monotonic() + self.worker_config.abort_request_timeout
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
        params = group.manager_config.params
        if isinstance(params, MambaManager.Params):
            # Scratch slots are local to each peer and never transferred.
            params = replace(params, num_speculative_blocks=0)
        policy = (group.manager_cls.__name__, params)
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

    def _send_batch(
        self, session: str, tasks: tuple[SendTask, ...], event: torch.Event
    ) -> SendResult:
        """Executor: prepare and send one destination's batch."""
        result = SendResult()
        batches: dict[tuple, list[BlockCopy]] = defaultdict(list)
        for task in tasks:
            name = task.kv_cache_name
            layer = task.destination.layout.layers[name]
            blocks = task.blocks
            if blocks.source:
                key = (layer.split, blocks.source, blocks.destination)
                batches[key].extend(layer.copies)
            result.progress.append(
                (
                    task.transfer_id,
                    task.destination.meta.worker_key,
                    name,
                    blocks.end_tokens,
                )
            )

        chunks = []
        for (split, src, dst), copies in batches.items():
            ids = _physical_block_pair(list(src), list(dst), split)
            chunks.extend(_descriptors(copies, *ids))
        sources, targets, sizes = _concat_descriptors(chunks)
        event.synchronize()
        if len(sources):
            error = self._send_blocks(session, sources, targets, sizes)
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
        remote_group_index = destination.layout.layers[kv_cache_name].remote_group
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
        return SendTask(state.transfer_id, destination, kv_cache_name, block_mapping)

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
                                submitted.get(task.kv_cache_name, -1),
                                task.blocks.end_tokens,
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
                time.monotonic() + self.worker_config.abort_request_timeout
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
        interval = self.connector_config.layerwise_transfer_interval
        assert interval is not None
        if interval > 1:
            if layer_index in self._saved_layer_indices:
                return
            self._saved_layer_indices.add(layer_index)
            if len(self._saved_layer_indices) % interval:
                return
        # All KV writes use one stream; this event fences the entire batch.
        self._ready_event = self._record_event()
        self._process_pending_transfers()

    def wait_for_save(self, metadata: MooncakeConnectorMetadata | None = None) -> None:
        if not self._layerwise:
            if self.pcp_rank != 0 or metadata is None or not metadata.reqs_to_arm:
                return
            kv_ready = torch.cuda.Event(blocking=True)
            kv_ready.record()
            asyncio.run_coroutine_threadsafe(
                self._arm_send_reqs(metadata.reqs_to_arm, kv_ready), self.sender_loop
            )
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


def should_launch_bootstrap_server(
    parallel_config: ParallelConfig, *, external_address: str | None
) -> bool:
    if external_address is not None:
        return False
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


def get_mooncake_bootstrap_addr(
    parallel_config: ParallelConfig,
    *,
    external_address: str | None,
    embedded_port: int | None,
) -> tuple[str, int]:
    """Resolve the registration endpoint. Decoders get it from each request."""
    if external_address is not None:
        from vllm.utils.network_utils import split_host_port

        host, port = split_host_port(external_address)
        if not host or not 1 <= port <= 65535:
            raise ValueError("bootstrap_server_address must specify a host and port")
        return host, port
    assert embedded_port is not None
    if parallel_config.local_engines_only:
        # In hybrid or external LB mode, connect to local server.
        host = "127.0.0.1"
    elif parallel_config.nnodes_within_dp > 1:
        # Internal LB multi-node TP/PP uses the model-parallel master as the
        # single bootstrap endpoint for all ranks in the engine.
        host = parallel_config.master_addr
    else:
        host = parallel_config.data_parallel_master_ip
    return host, embedded_port
