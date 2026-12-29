# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Composed layerwise WRITE transfer engine for Mooncake P2P KV connector."""

import asyncio
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Collection, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from queue import Empty, SimpleQueue
from typing import Any, NamedTuple, Protocol

import numpy as np
import torch
import zmq.asyncio
from numpy.typing import NDArray

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    MooncakeConnectorConfig,
    MooncakeWorkerConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.kv_layout import (
    RegisteredKVLayout,
    classify_kv_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    MooncakeConnectorMetadata,
    PullReqMeta,
    PushReqMeta,
    ReqId,
    TransferId,
    WorkerKey,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_plan import (
    BlockCopy,
    PreparedBlockPair,
    TransferLayout,
    pair_transfer_layers,
    plan_prepared_block_descriptors,
    prepare_block_pair,
    slice_layer_copies,
)
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

logger = init_logger(__name__)

U64 = NDArray[np.uint64]


class LayerwiseHost(Protocol):
    """Minimal typed runtime contract injected by the push worker."""

    @property
    def sender_loop(self) -> asyncio.AbstractEventLoop: ...

    @property
    def _sender_executor(self) -> ThreadPoolExecutor: ...

    @property
    def pcp_rank(self) -> int: ...

    def _send_blocks(
        self, remote_session: str, src_ptrs: U64, dst_ptrs: U64, lengths: U64
    ) -> str | None: ...

    def _peer_layout_key(self, meta: MooncakeXferMetadata) -> tuple: ...

    def handshake_target_ranks(self, remote_tp_size: int) -> Collection[int]: ...

    def encode_response(self, response: MooncakeXferResponse) -> bytes: ...

    def max_peer_layouts(self) -> int: ...

    def record_kv_expired(self) -> None: ...

    def mark_finished_sending(self, req_id: ReqId) -> None: ...


@dataclass(frozen=True, slots=True)
class _LayerMeta:
    """Precomputed static per-layer metadata used on the save_kv_layer hot path."""

    group_index: int
    layer_index: int
    block_size: int
    kind: str  # "state" | "window" | "attention"
    num_speculative_blocks: int


@dataclass(frozen=True)
class _BlockSlice:
    source: tuple[int, ...]
    destination: tuple[int, ...]
    end_tokens: int
    _prepared: dict[int, PreparedBlockPair] = field(
        default_factory=dict, compare=False, repr=False
    )

    def prepared(self, split: int) -> PreparedBlockPair:
        pair = self._prepared.get(split)
        if pair is None:
            pair = prepare_block_pair(self.source, self.destination, split)
            self._prepared[split] = pair
        return pair


@dataclass(frozen=True, slots=True)
class _PreparedLayerwiseLayout:
    """Validated derived layout metadata committed atomically after registration."""

    layer_index_by_name: dict[str, int]
    layer_meta: dict[str, _LayerMeta]
    prefix_layer_names: tuple[str, ...]
    cache_specs: dict[str, str]


def _prune_expired(retired: OrderedDict[str, float], now: float) -> None:
    """Pop expired entries from the front of a monotonic-expiry OrderedDict."""
    while retired:
        first_key, deadline = next(iter(retired.items()))
        if deadline > now:
            break
        retired.pop(first_key)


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


def _plan_layer_slice(
    layer_meta: _LayerMeta,
    src_blocks: Sequence[int],
    dst_blocks: Sequence[int],
    *,
    num_prompt_tokens: int,
    available_tokens: int,
    sent_tokens: int | None,
    final_layer_ready: bool,
    token_start: int,
) -> _BlockSlice | None:
    """Pure block-slice computation for state, window, or attention layers."""
    if layer_meta.kind == "state":
        return _build_state_block_slice(
            src_blocks,
            dst_blocks,
            token_end=num_prompt_tokens,
            null_block=NULL_BLOCK_ID,
            num_speculative_blocks=layer_meta.num_speculative_blocks,
        )
    if layer_meta.kind == "window":
        return _build_window_block_slice(
            src_blocks,
            dst_blocks,
            token_end=num_prompt_tokens,
            block_size=layer_meta.block_size,
            null_block=NULL_BLOCK_ID,
        )
    return _build_pending_block_slice(
        src_blocks,
        dst_blocks,
        token_end=num_prompt_tokens,
        available=available_tokens,
        sent=sent_tokens,
        block_size=layer_meta.block_size,
        final=final_layer_ready,
        token_start=token_start,
    )


@dataclass(frozen=True)
class Destination:
    remote_req_id: str
    meta: MooncakeXferMetadata
    layout: "PeerLayout"
    required_layers: tuple[str, ...]
    worker_key: WorkerKey = field(init=False)
    session: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "worker_key", self.meta.worker_key)
        object.__setattr__(
            self, "session", f"{self.meta.remote_hostname}:{self.meta.remote_port}"
        )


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
    submitted_tokens: dict[tuple[WorkerKey, str], int] = field(default_factory=dict)
    available_tokens: dict[str, int] = field(default_factory=dict)
    dirty_layers: set[str] = field(default_factory=set)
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
        self.submitted_tokens.clear()
        self.available_tokens.clear()
        self.dirty_layers.clear()
        self.sealed = False

    def mark_layer_available(self, layer_name: str, end_tokens: int) -> None:
        prev = self.available_tokens.get(layer_name)
        if prev is None or end_tokens > prev:
            self.available_tokens[layer_name] = end_tokens
        self.dirty_layers.add(layer_name)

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

    def __init__(self, engine: "LayerwiseWriteEngine") -> None:
        self._engine = engine
        self._ack_contexts: dict[tuple[str, WorkerKey], DecodeBatch] = {}
        self._layouts: OrderedDict[tuple[Any, ...], PeerLayout] = OrderedDict()
        self._retired: OrderedDict[str, float] = OrderedDict()
        self.send_ready_queue: SimpleQueue[Destination] = SimpleQueue()

    def get_decode_ready_requests(self) -> Iterator[Destination]:
        """Yield and remove queued D-ready metadata without waiting for new messages."""
        while True:
            try:
                yield self.send_ready_queue.get_nowait()
            except Empty:
                return

    def retire(self, transfer_id: str, deadline: float) -> None:
        _prune_expired(self._retired, time.monotonic())
        self._retired[transfer_id] = deadline
        self._retired.move_to_end(transfer_id)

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
            self._engine.host.sender_loop,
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
        engine = self._engine
        host = engine.host
        if meta.logical_block_size != engine.logical_block_size:
            raise ValueError("Layerwise peers require equal logical block sizes")
        target_tp_ranks = host.handshake_target_ranks(meta.remote_tp_size)
        if meta.remote_tp_rank not in target_tp_ranks:
            raise ValueError("D TP rank does not pair with this P worker")
        worker_key = meta.worker_key
        key = (worker_key, host._peer_layout_key(meta), meta.remote_pcp_size)
        layout = self._layouts.get(key) if meta.layout_id else None
        if layout is None:
            if not meta.regions:
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.LAYOUT_MISS
                )
                await sock.send_multipart((identity, host.encode_response(response)))
                return
            layers = engine.prepare_regions(meta)
            layout = PeerLayout(
                layers,
                sorted(layers),
                frozenset(
                    (meta.remote_engine_id, tp, pp, pcp)
                    for tp in target_tp_ranks
                    for pp in range(meta.remote_pp_size)
                    for pcp in range(meta.remote_pcp_size)
                ),
            )
            if meta.layout_id:
                self._layouts[key] = layout
                max_layouts = host.max_peer_layouts()
                while len(self._layouts) > max_layouts:
                    self._layouts.popitem(last=False)
        else:
            self._layouts.move_to_end(key)
        pending: dict[str, str] = {}
        for req_id, (transfer_id, _) in meta.req_blocks.items():
            if (transfer_id, worker_key) in self._ack_contexts:
                raise ValueError("Duplicate D-ready for this transfer and worker")
            pending[transfer_id] = req_id
        if not pending:
            response = MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH)
            await sock.send_multipart((identity, host.encode_response(response)))
            return
        batch = DecodeBatch(identity, sock, pending, meta.layout_id, layout)
        now = time.monotonic()
        for transfer_id, req_id in list(pending.items()):
            blocks = meta.req_blocks[req_id][1]
            required_layers = tuple(
                name
                for name, layer in layout.layers.items()
                if blocks and blocks[layer.remote_group]
            )
            self._ack_contexts[transfer_id, worker_key] = batch
            if self._retired.get(transfer_id, 0) > now:
                await self._send_completion_ack(
                    transfer_id, worker_key, "P transfer already retired"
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
                (batch.identity, self._engine.host.encode_response(response))
            )


class LayerwiseWriteEngine:
    """Composed layerwise WRITE execution engine injected into push worker."""

    def __init__(
        self,
        kv_layout: RegisteredKVLayout,
        *,
        connector_config: MooncakeConnectorConfig,
        worker_config: MooncakeWorkerConfig,
        is_producer: bool,
        logical_block_size: int,
        host: LayerwiseHost,
    ) -> None:
        self._kv_layout = kv_layout
        self._connector_config = connector_config
        self._worker_config = worker_config
        self._is_producer = is_producer
        self.logical_block_size = logical_block_size
        self.host = host

        self._saved_layer_indices: set[int] = set()
        self.requests_to_send: dict[str, RequestState] = {}
        # Transfer IDs of requests prefilling in the current scheduler step.
        self.prefilling_transfer_ids: tuple[str, ...] = ()
        self.received_layers: dict[str, set[str]] = {}
        self.request_handler = MooncakeLayerwiseRequestHandler(self)
        self._pending_batches: dict[Future[SendResult], tuple[SendTask, ...]] = {}
        self._completed_sends: SimpleQueue[Future[SendResult]] = SimpleQueue()
        self._transfer_futures: dict[str, set[Future[SendResult]]] = defaultdict(set)
        self._in_flight_keys: set[tuple[str, WorkerKey, str]] = set()
        self._dest_futures: dict[tuple[str, WorkerKey], set[Future[SendResult]]] = (
            defaultdict(set)
        )
        # Shared across layer submissions within one forward, then cleared.
        self.cached_block_slices: dict[tuple, _BlockSlice | None] = {}
        self._ready_event: torch.Event | None = None
        self.retired_transfer_expiry_times: OrderedDict[str, float] = OrderedDict()
        self.layer_index_by_name: dict[str, int] = {}
        self._layer_meta: dict[str, _LayerMeta] = {}
        self._prefix_layer_names: tuple[str, ...] = ()
        self.cache_specs: dict[str, str] = {}
        self._lease_renewals: SimpleQueue[tuple[TransferId, float]] = SimpleQueue()

    @property
    def pending_sends(self) -> list[tuple[tuple[SendTask, ...], Future[SendResult]]]:
        return [(tasks, future) for future, tasks in self._pending_batches.items()]

    def queue_lease_renewals(
        self, transfer_ids: list[TransferId], lease_extension_s: float
    ) -> None:
        deadline = time.monotonic() + lease_extension_s
        for transfer_id in transfer_ids:
            self._lease_renewals.put((transfer_id, deadline))

    def prepare_layout(
        self, candidate_layout: TransferLayout
    ) -> _PreparedLayerwiseLayout:
        """Pure pre-registration validation returning derived layout metadata."""
        writers: dict[tuple[int, int, int, int], str] = {}
        for region in candidate_layout.layers.values():
            key = (
                region.group_index,
                region.base_addr,
                region.block_stride,
                region.page_size,
            )
            if writers.setdefault(key, region.layer_name) != region.layer_name:
                raise ValueError("Layerwise cannot distinguish aliased cache writers")
        layer_index_by_name = {
            name: extract_layer_index(name) for name in candidate_layout.layers
        }
        kv_cfg = self._kv_layout.kv_cache_config
        specs = self._kv_layout.layer_specs
        if layer_index_by_name.keys() != specs.keys():
            raise ValueError("Registration collapsed cache writer identities")
        layer_meta: dict[str, _LayerMeta] = {}
        prefix_layer_names: list[str] = []
        for name, layer_index in layer_index_by_name.items():
            group_index = kv_cfg.transfer_group_index_by_layer[name]
            group = kv_cfg.transfer_groups[group_index]
            kind, num_spec = classify_kv_group(group)
            layer_meta[name] = _LayerMeta(
                group_index=group_index,
                layer_index=layer_index,
                block_size=specs[name].block_size,
                kind=kind,
                num_speculative_blocks=num_spec,
            )
            if (
                issubclass(group.manager_cls, FullAttentionManager)
                and specs[name].tokens_per_state == 1
            ):
                prefix_layer_names.append(name)
        cache_specs = {
            name: self._spec_signature(name, layer_meta[name].group_index)
            for name in specs
        }
        return _PreparedLayerwiseLayout(
            layer_index_by_name=layer_index_by_name,
            layer_meta=layer_meta,
            prefix_layer_names=tuple(prefix_layer_names),
            cache_specs=cache_specs,
        )

    def commit_layout(self, prepared: _PreparedLayerwiseLayout) -> None:
        self.layer_index_by_name = prepared.layer_index_by_name
        self._layer_meta = prepared.layer_meta
        self._prefix_layer_names = prepared.prefix_layer_names
        self.cache_specs = prepared.cache_specs

    def rollback_layout(self) -> None:
        self.layer_index_by_name = {}
        self._layer_meta = {}
        self._prefix_layer_names = ()
        self.cache_specs = {}

    def _spec_signature(self, kv_cache_name: str, group_index: int) -> str:
        spec = self._kv_layout.layer_specs[kv_cache_name]
        group = self._kv_layout.kv_cache_config.transfer_groups[group_index]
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

    def prepare_regions(self, meta: MooncakeXferMetadata) -> dict[str, LayerTransfer]:
        producer = self._kv_layout.layout
        consumer = TransferLayout.from_peer(meta)
        layers: dict[str, LayerTransfer] = {}
        for src, dst in pair_transfer_layers(producer, consumer, allow_partial=True):
            name = src.layer_name
            group = self._kv_layout.kv_cache_config.transfer_groups[src.group_index]
            if (
                issubclass(group.manager_cls, (MambaManager, CircularBufferManager))
                and self._kv_layout.tp_size != meta.remote_tp_size
            ):
                raise ValueError("Recurrent states currently require equal TP sizes")
            if meta.cache_specs.get(name) != self.cache_specs[name]:
                raise ValueError(f"Incompatible cache semantics for {name}")
            copies = slice_layer_copies(src, dst, producer, consumer)
            if copies:
                layers[name] = LayerTransfer(
                    dst.group_index, producer.splits[src.group_index], copies
                )
        return layers

    def check_coverage(
        self, response: MooncakeXferResponse, pull_metas: dict[ReqId, PullReqMeta]
    ) -> list[ReqId]:
        missing_layer_reqs: list[ReqId] = []
        if not response.ok_reqs:
            return missing_layer_reqs
        response_layers = response.covered_layers
        for req_id in response.ok_reqs:
            pull = pull_metas.get(req_id)
            if pull is None or not pull.local_block_ids:
                continue
            covered = self.received_layers.get(pull.d_req_id)
            if covered is None:
                covered = set()
                self.received_layers[pull.d_req_id] = covered
            covered.update(response_layers)
            if (
                pull.pull_tasks_count == 1
                and not pull.failed
                and any(
                    name not in covered
                    for name, meta in self._layer_meta.items()
                    if meta.group_index < len(pull.local_block_ids)
                    and pull.local_block_ids[meta.group_index]
                )
            ):
                missing_layer_reqs.append(req_id)
        return missing_layer_reqs

    def get_finished(
        self,
        *,
        aborted_finished: set[str],
        finished_recving: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        if not self._is_producer:
            return None, finished_recving or None
        self._apply_lease_renewals()
        if self.host.pcp_rank != 0:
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
        self.finish_pending_send()
        now = time.monotonic()
        finished: set[str] = aborted_finished
        to_retire: list[str] = []
        for transfer_id, state in self.requests_to_send.items():
            if transfer_id in self._transfer_futures:
                continue
            if now >= state.deadline and state.error is None:
                state.error = "P transfer expired"
                self.host.record_kv_expired()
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
                continue
            to_retire.append(transfer_id)
        for transfer_id in to_retire:
            self._retire_request(transfer_id)
        if self.retired_transfer_expiry_times:
            _prune_expired(self.retired_transfer_expiry_times, now)
        return finished or None, None

    def _aborted_transfer_ids(self, metadata: MooncakeConnectorMetadata) -> set[str]:
        aborted = metadata.reqs_not_processed | set(metadata.aborted_reqs.values())
        finished = metadata.finished_req_ids - metadata.reqs_to_send.keys()
        if not finished:
            return aborted
        return aborted | {
            transfer_id
            for transfer_id, state in self.requests_to_send.items()
            if state.req_id in finished and not state.inference_finished
        }

    def _apply_aborts(
        self, metadata: MooncakeConnectorMetadata, aborted: set[str]
    ) -> None:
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
                self.host.mark_finished_sending(req_id)
            self._retire_request(transfer_id)

    def _apply_prefill_requests(self, metadata: MooncakeConnectorMetadata) -> bool:
        for existing_state in self.requests_to_send.values():
            if existing_state.req_id in metadata.preempted_req_ids:
                existing_state.mark_preempted()
        cached_prefix_available = False
        for request in metadata.requests:
            state = self.requests_to_send.get(request.transfer_id)
            if state is None:
                state = RequestState(request.transfer_id)
                self.requests_to_send[request.transfer_id] = state
            state.update_from_metadata(request)
            if request.num_computed_tokens:
                for layer_name in self._prefix_layer_names:
                    state.mark_layer_available(layer_name, request.num_computed_tokens)
                cached_prefix_available |= bool(self._prefix_layer_names)
        return cached_prefix_available

    def _seal_finished_prefills(self, metadata: MooncakeConnectorMetadata) -> None:
        retention = self._worker_config.kv_retention_timeout
        for transfer_id, blocks in metadata.reqs_to_send.values():
            if not any(blocks):
                continue
            state = self.requests_to_send.get(transfer_id)
            if state is None:
                raise RuntimeError("Finished prefill has no transfer state")
            state.block_ids = tuple(tuple(group) for group in blocks)
            state.inference_finished = True
            state.deadline = time.monotonic() + retention

    def start_step(self, metadata: MooncakeConnectorMetadata) -> None:
        aborted = self._aborted_transfer_ids(metadata)
        if aborted:
            for transfer_id in aborted:
                if (state := self.requests_to_send.get(transfer_id)) is not None:
                    state.cancel_ack.set()
            # Drain aborted sources before notifying D or releasing blocks.
            self.finish_pending_send(aborted_transfer_ids=aborted)
        self.finish_pending_send()
        self._saved_layer_indices.clear()
        self.cached_block_slices.clear()
        self.process_decode_ready_requests()
        ids = tuple(request.transfer_id for request in metadata.requests)
        cached_prefix_available = self._apply_prefill_requests(metadata)
        self._seal_finished_prefills(metadata)
        if aborted:
            self._apply_aborts(metadata, aborted)
        self.prefilling_transfer_ids = ids
        if cached_prefix_available:
            self._ready_event = self._record_event()
            self.process_pending_transfers()
        if not ids:
            self.process_pending_transfers()
            self.cached_block_slices.clear()

    def process_decode_ready_requests(self) -> None:
        for destination in self.request_handler.get_decode_ready_requests():
            meta = destination.meta
            worker_key = destination.worker_key
            transfer_id, _ = meta.req_blocks[destination.remote_req_id]
            if transfer_id in self.retired_transfer_expiry_times:
                self.request_handler.schedule_completion_ack(
                    transfer_id, worker_key, "P transfer already retired"
                )
                continue
            state = self.requests_to_send.get(transfer_id)
            if state is not None and state.transfer_finished:
                self.request_handler.schedule_completion_ack(
                    transfer_id, worker_key, "P transfer already completed"
                )
                continue
            if state is None:
                state = RequestState(transfer_id)
                self.requests_to_send[transfer_id] = state
            if state.req_id is None and not state.destinations:
                state.deadline = (
                    time.monotonic() + self._worker_config.abort_request_timeout
                )
            if worker_key in state.destinations:
                self.request_handler.schedule_completion_ack(
                    transfer_id, worker_key, "Duplicate D-ready"
                )
                continue
            state.destinations[worker_key] = destination
            # New destination needs every layer that already became available.
            if state.available_tokens:
                state.dirty_layers.update(state.available_tokens)

    def send_batch(
        self, session: str, tasks: tuple[SendTask, ...], event: torch.Event
    ) -> SendResult:
        """Executor: prepare and send one destination's batch."""
        result = SendResult()
        batches: dict[
            tuple[int, tuple[int, ...], tuple[int, ...]],
            tuple[_BlockSlice, list[BlockCopy]],
        ] = {}
        for task in tasks:
            name = task.kv_cache_name
            layer = task.destination.layout.layers[name]
            blocks = task.blocks
            if blocks.source:
                key = (layer.split, blocks.source, blocks.destination)
                entry = batches.get(key)
                if entry is None:
                    batches[key] = (blocks, list(layer.copies))
                else:
                    entry[1].extend(layer.copies)
            result.progress.append(
                (task.transfer_id, task.destination.worker_key, name, blocks.end_tokens)
            )

        sources, targets, sizes = plan_prepared_block_descriptors(
            (blocks.prepared(split), copies)
            for (split, _, _), (blocks, copies) in batches.items()
        )
        event.synchronize()
        if len(sources):
            error = self.host._send_blocks(session, sources, targets, sizes)
            if error is not None:
                raise RuntimeError(error)
        return result

    def _index_pending_batch(
        self, tasks: tuple[SendTask, ...], future: Future[SendResult]
    ) -> None:
        self._pending_batches[future] = tasks
        dests: set[tuple[str, WorkerKey]] = set()
        for task in tasks:
            wk = task.destination.worker_key
            self._in_flight_keys.add((task.transfer_id, wk, task.kv_cache_name))
            self._transfer_futures[task.transfer_id].add(future)
            dests.add((task.transfer_id, wk))
            state = self.requests_to_send.get(task.transfer_id)
            if state is not None:
                prev = state.submitted_tokens.get((wk, task.kv_cache_name), -1)
                if task.blocks.end_tokens > prev:
                    state.submitted_tokens[wk, task.kv_cache_name] = (
                        task.blocks.end_tokens
                    )
        for dest_key in dests:
            self._dest_futures[dest_key].add(future)
        future.add_done_callback(self._completed_sends.put)

    def _unindex_pending_batch(
        self, tasks: tuple[SendTask, ...], future: Future[SendResult]
    ) -> None:
        self._pending_batches.pop(future, None)
        dests: set[tuple[str, WorkerKey]] = set()
        transfers: set[str] = set()
        for task in tasks:
            wk = task.destination.worker_key
            self._in_flight_keys.discard((task.transfer_id, wk, task.kv_cache_name))
            dests.add((task.transfer_id, wk))
            transfers.add(task.transfer_id)
        for transfer_id in transfers:
            tfuts = self._transfer_futures.get(transfer_id)
            if tfuts is not None:
                tfuts.discard(future)
                if not tfuts:
                    del self._transfer_futures[transfer_id]
        for dest_key in dests:
            futures = self._dest_futures.get(dest_key)
            if futures is not None:
                futures.discard(future)
                if not futures:
                    del self._dest_futures[dest_key]

    def _settle_completed_future(self, future: Future[SendResult]) -> None:
        tasks = self._pending_batches.get(future)
        if tasks is None:
            return
        try:
            result = future.result()
        except Exception as exc:
            # Keep failed future queued so repeated polls also fail closed.
            self._completed_sends.put(future)
            # A failed API call is not proof that every issued DMA has
            # stopped. Do not ACK or release pages on that assumption.
            raise RuntimeError(
                "Layerwise send failed; DMA drain is unconfirmed"
            ) from exc
        self._unindex_pending_batch(tasks, future)
        for transfer_id, worker_key, layer_name, end in result.progress:
            state = self.requests_to_send[transfer_id]
            state.sent_tokens[worker_key, layer_name] = end
            if state.available_tokens.get(layer_name, 0) > end or (
                state.sealed and end < state.num_prompt_tokens
            ):
                state.dirty_layers.add(layer_name)

    def finish_pending_send(
        self, *, wait: bool = False, aborted_transfer_ids: set[str] | None = None
    ) -> None:
        # O(completed) fast path: drain only futures signaled by done callbacks.
        while True:
            try:
                future = self._completed_sends.get_nowait()
            except Empty:
                break
            self._settle_completed_future(future)

        if wait:
            for future in list(self._pending_batches):
                self._settle_completed_future(future)
        elif aborted_transfer_ids:
            targets: list[Future[SendResult]] = []
            seen: set[Future[SendResult]] = set()
            for transfer_id in aborted_transfer_ids:
                for future in self._transfer_futures.get(transfer_id, ()):
                    if future not in seen:
                        seen.add(future)
                        targets.append(future)
            for future in targets:
                self._settle_completed_future(future)

    def _build_layer_transfer_task(
        self,
        state: RequestState,
        destination: Destination,
        kv_cache_name: str,
        cached_block_slices: dict[tuple, _BlockSlice | None],
    ) -> SendTask | None:
        meta = destination.meta
        layer_meta = self._layer_meta[kv_cache_name]
        local_group_index = layer_meta.group_index
        remote_group_index = destination.layout.layers[kv_cache_name].remote_group
        _, remote_block_ids = meta.req_blocks[destination.remote_req_id]
        remote_group_block_ids = remote_block_ids[remote_group_index]
        if not remote_group_block_ids:
            return None
        num_external_tokens = meta.req_num_external_tokens[destination.remote_req_id]
        token_start = state.num_prompt_tokens - num_external_tokens
        available_tokens = state.available_tokens[kv_cache_name]
        final_layer_ready = state.sealed or (
            state.is_final_chunk and available_tokens == state.scheduled_end_tokens
        )
        worker_key = destination.worker_key
        sent_tokens = state.sent_tokens.get((worker_key, kv_cache_name))
        if layer_meta.kind != "attention" and (
            not final_layer_ready or sent_tokens is not None
        ):
            return None
        slice_key = (
            state.transfer_id,
            worker_key,
            local_group_index,
            remote_group_index,
            layer_meta.kind,
            available_tokens,
            sent_tokens,
            final_layer_ready,
        )
        if slice_key not in cached_block_slices:
            cached_block_slices[slice_key] = _plan_layer_slice(
                layer_meta,
                state.block_ids[local_group_index],
                remote_group_block_ids,
                num_prompt_tokens=state.num_prompt_tokens,
                available_tokens=available_tokens,
                sent_tokens=sent_tokens,
                final_layer_ready=final_layer_ready,
                token_start=token_start,
            )
        block_mapping = cached_block_slices[slice_key]
        if block_mapping is None:
            return None
        return SendTask(state.transfer_id, destination, kv_cache_name, block_mapping)

    def _submit_available_layers(self) -> None:
        """Model thread: snapshot dirty layer ranges and submit per session."""
        session_tasks: dict[str, list[SendTask]] = {}
        now = time.monotonic()
        in_flight = self._in_flight_keys
        for state in self.requests_to_send.values():
            if now >= state.deadline and state.error is None:
                state.error = "Layerwise transfer expired before submission"
                self.host.record_kv_expired()
            if (
                state.preempted
                or state.error
                or not state.block_ids
                or not state.destinations
                or not state.dirty_layers
            ):
                continue
            layers_to_scan = state.dirty_layers
            state.dirty_layers = set()
            for worker_key, destination in state.destinations.items():
                if (
                    worker_key in state.ack_scheduled_workers
                    or not destination.required_layers
                ):
                    continue
                peer_layers = destination.layout.layers
                session = destination.session
                try:
                    for kv_cache_name in layers_to_scan:
                        if kv_cache_name not in peer_layers:
                            continue
                        if (state.transfer_id, worker_key, kv_cache_name) in in_flight:
                            # Completion callback will re-mark dirty if newer
                            # tokens arrived or the request was sealed.
                            continue
                        task = self._build_layer_transfer_task(
                            state,
                            destination,
                            kv_cache_name,
                            self.cached_block_slices,
                        )
                        if task is not None:
                            session_tasks.setdefault(session, []).append(task)
                except ValueError as exc:
                    state.error = str(exc)
                    break
        if session_tasks and self._ready_event is not None:
            executor = self.host._sender_executor
            for session, tasks in session_tasks.items():
                task_snapshot = tuple(
                    task
                    for task in tasks
                    if self.requests_to_send[task.transfer_id].error is None
                )
                if not task_snapshot:
                    continue
                future = executor.submit(
                    self.send_batch, session, task_snapshot, self._ready_event
                )
                self._index_pending_batch(task_snapshot, future)

    def process_pending_transfers(self, wait: bool = False) -> None:
        self.process_decode_ready_requests()
        self._apply_lease_renewals()
        self.finish_pending_send(wait=wait)
        self._submit_available_layers()
        if wait:
            self.finish_pending_send(wait=True)
        for state in self.requests_to_send.values():
            if state.error is None:
                self._finish_destinations(state)
            else:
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
            sends: tuple[Future[SendResult], ...] = ()
            if state.error is None and required_layers:
                if not state.sealed:
                    continue
                if any(
                    max(
                        state.sent_tokens.get((worker_key, name), -1),
                        state.submitted_tokens.get((worker_key, name), -1),
                    )
                    < state.num_prompt_tokens
                    for name in required_layers
                ):
                    continue
                sends = tuple(
                    self._dest_futures.get((state.transfer_id, worker_key), ())
                )
            self.request_handler.schedule_completion_ack(
                state.transfer_id,
                worker_key,
                state.error,
                sends,
                state.cancel_ack if state.error is None else None,
            )
            state.ack_scheduled_workers.add(worker_key)
        if not state.destinations:
            return False
        layout = next(iter(state.destinations.values())).layout
        return layout.expected_workers <= state.ack_scheduled_workers

    def _retire_request(self, transfer_id: str) -> None:
        state = self.requests_to_send.pop(transfer_id, None)
        if state is not None:
            for worker_key in state.destinations:
                self._dest_futures.pop((transfer_id, worker_key), None)
        if self.host.pcp_rank == 0:
            deadline = time.monotonic() + self._worker_config.abort_request_timeout
            self.retired_transfer_expiry_times[transfer_id] = deadline
            self.retired_transfer_expiry_times.move_to_end(transfer_id)
            self.host.sender_loop.call_soon_threadsafe(
                self.request_handler.retire,
                transfer_id,
                deadline,
            )

    @staticmethod
    def _record_event() -> torch.Event:
        stream = torch.accelerator.current_stream()
        event = torch.Event()
        event.record(stream)
        return event

    def save_kv_layer(self, layer_name: str) -> None:
        if not self._is_producer or not self.prefilling_transfer_ids:
            return
        layer_index = self.layer_index_by_name.get(layer_name)
        if layer_index is None:
            return
        for transfer_id in self.prefilling_transfer_ids:
            state = self.requests_to_send[transfer_id]
            state.mark_layer_available(layer_name, state.scheduled_end_tokens)
        interval = self._connector_config.layerwise_transfer_interval
        assert interval is not None
        if interval > 1:
            if layer_index in self._saved_layer_indices:
                return
            self._saved_layer_indices.add(layer_index)
            if len(self._saved_layer_indices) % interval:
                return
        self._ready_event = self._record_event()
        self.process_pending_transfers()

    def wait_for_save(self) -> None:
        if not self._is_producer or not self.prefilling_transfer_ids:
            return
        self._ready_event = self._record_event()
        all_layer_names = tuple(self._layer_meta)
        for transfer_id in self.prefilling_transfer_ids:
            state = self.requests_to_send[transfer_id]
            if state.is_final_chunk:
                state.sealed = True
                for layer_name in all_layer_names:
                    state.mark_layer_available(layer_name, state.scheduled_end_tokens)
        self.process_pending_transfers()
        self.cached_block_slices.clear()
        self.prefilling_transfer_ids = ()
        self._saved_layer_indices.clear()
