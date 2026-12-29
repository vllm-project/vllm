# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Composed layerwise WRITE transfer engine for Mooncake P2P KV connector."""

import asyncio
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Collection, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from queue import Empty, SimpleQueue
from typing import Any, NamedTuple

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
    TransferLayout,
    pair_transfer_layers,
    plan_block_descriptors,
    slice_layer_copies,
)
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

logger = init_logger(__name__)

U64 = NDArray[np.uint64]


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

    def __init__(self, engine: "LayerwiseWriteEngine") -> None:
        self._engine = engine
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
            self._engine.get_sender_loop(),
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
        if meta.logical_block_size != engine.logical_block_size:
            raise ValueError("Layerwise peers require equal logical block sizes")
        target_tp_ranks = engine.target_ranks(meta.remote_tp_size)
        if meta.remote_tp_rank not in target_tp_ranks:
            raise ValueError("D TP rank does not pair with this P worker")
        key = (meta.worker_key, engine.peer_layout_key(meta), meta.remote_pcp_size)
        layout = self._layouts.get(key) if meta.layout_id else None
        if layout is None:
            if not meta.regions:
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.LAYOUT_MISS
                )
                await sock.send_multipart((identity, engine.encode(response)))
                return
            layers = engine.prepare_regions(meta)
            remote_kv_cache_names: dict[int, list[str]] = {}
            for name in layers:
                remote_kv_cache_names.setdefault(
                    engine.layer_index_by_name[name], []
                ).append(name)
            layout = PeerLayout(
                layers,
                remote_kv_cache_names,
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
                max_layouts = engine.get_max_peer_layouts()
                while len(self._layouts) > max_layouts:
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
            await sock.send_multipart((identity, engine.encode(response)))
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
                (batch.identity, self._engine.encode(response))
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
        get_pcp_rank: Callable[[], int],
        logical_block_size: int,
        get_sender_loop: Callable[[], asyncio.AbstractEventLoop],
        get_sender_executor: Callable[[], ThreadPoolExecutor],
        write_blocks: Callable[[str, U64, U64, U64], str | None],
        target_ranks: Callable[[int], Collection[int]],
        peer_layout_key: Callable[[MooncakeXferMetadata], tuple],
        encode: Callable[[MooncakeXferResponse], bytes],
        get_max_peer_layouts: Callable[[], int],
        record_expired: Callable[[], None],
        add_finished_sending: Callable[[ReqId], None],
    ) -> None:
        self._kv_layout = kv_layout
        self._connector_config = connector_config
        self._worker_config = worker_config
        self._is_producer = is_producer
        self._get_pcp_rank = get_pcp_rank
        self.logical_block_size = logical_block_size
        self.get_sender_loop = get_sender_loop
        self._get_sender_executor = get_sender_executor
        self._write_blocks = write_blocks
        self.target_ranks = target_ranks
        self.peer_layout_key = peer_layout_key
        self.encode = encode
        self.get_max_peer_layouts = get_max_peer_layouts
        self._record_expired = record_expired
        self._add_finished_sending = add_finished_sending

        self._saved_layer_indices: set[int] = set()
        self.requests_to_send: dict[str, RequestState] = {}
        # Transfer IDs of requests prefilling in the current scheduler step.
        self.prefilling_transfer_ids: tuple[str, ...] = ()
        self.received_layers: dict[str, set[str]] = {}
        self.request_handler = MooncakeLayerwiseRequestHandler(self)
        self.pending_sends: list[tuple[tuple[SendTask, ...], Future[SendResult]]] = []
        # Shared across layer submissions within one forward, then cleared.
        self.cached_block_slices: dict[tuple, _BlockSlice | None] = {}
        self._ready_event: torch.Event | None = None
        self.retired_transfer_expiry_times: dict[str, float] = {}
        self.layer_index_by_name: dict[str, int] = {}
        self._prefix_layer_indices: set[int] = set()
        self.cache_specs: dict[str, str] = {}
        self._lease_renewals: SimpleQueue[tuple[TransferId, float]] = SimpleQueue()

    def queue_lease_renewals(
        self, transfer_ids: list[TransferId], lease_duration: float
    ) -> None:
        deadline = time.monotonic() + lease_duration * 2 / 3
        for transfer_id in transfer_ids:
            self._lease_renewals.put((transfer_id, deadline))

    def init_layout(self) -> None:
        writers: dict[tuple[int, int, int, int], str] = {}
        for region in self._kv_layout.layout.layers.values():
            key = (
                region.group_index,
                region.base_addr,
                region.block_stride,
                region.page_size,
            )
            if writers.setdefault(key, region.layer_name) != region.layer_name:
                raise ValueError("Layerwise cannot distinguish aliased cache writers")
        self.layer_index_by_name = {
            name: extract_layer_index(name) for name in self._kv_layout.layout.layers
        }
        kv_cfg = self._kv_layout.kv_cache_config
        specs = self._kv_layout.layer_specs
        self._prefix_layer_indices = {
            index
            for index in self.layer_index_by_name.values()
            if all(
                issubclass(
                    kv_cfg.transfer_groups[
                        self.get_group_from_layer_name(name)
                    ].manager_cls,
                    FullAttentionManager,
                )
                and specs[name].tokens_per_state == 1
                for name, layer_index in self.layer_index_by_name.items()
                if layer_index == index
            )
        }
        if self.layer_index_by_name.keys() != specs.keys():
            raise ValueError("Registration collapsed cache writer identities")
        self.cache_specs = {name: self._spec_signature(name) for name in specs}

    def get_group_from_layer_name(self, kv_cache_name: str) -> int:
        return self._kv_layout.kv_cache_config.transfer_group_index_by_layer[
            kv_cache_name
        ]

    def _spec_signature(self, kv_cache_name: str) -> str:
        spec = self._kv_layout.layer_specs[kv_cache_name]
        group = self._kv_layout.kv_cache_config.transfer_groups[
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
        for req_id in response.ok_reqs or ():
            pull = pull_metas.get(req_id)
            if pull is None:
                continue
            covered = self.received_layers.setdefault(pull.d_req_id, set())
            covered.update(response.covered_layers)
            if (
                pull.pull_tasks_count == 1
                and not pull.failed
                and not {
                    name
                    for name in self.layer_index_by_name
                    if pull.local_block_ids[self.get_group_from_layer_name(name)]
                }
                <= covered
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
        if self._get_pcp_rank() != 0:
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
        pending_ids = {
            task.transfer_id for tasks, _ in self.pending_sends for task in tasks
        }
        now = time.monotonic()
        finished: set[str] = aborted_finished
        for transfer_id, state in list(self.requests_to_send.items()):
            if transfer_id in pending_ids:
                continue
            if now >= state.deadline and state.error is None:
                state.error = "P transfer expired"
                self._record_expired()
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

    def start_step(self, metadata: MooncakeConnectorMetadata) -> None:
        aborted = self._aborted_transfer_ids(metadata)
        if aborted:
            for transfer_id in aborted:
                if (state := self.requests_to_send.get(transfer_id)) is not None:
                    state.cancel_ack.set()
            # The scheduler retains aborted sources until finished_sending.
            # Drain before notifying D or allowing either side to release blocks.
            self.finish_pending_send(aborted_transfer_ids=aborted)
        # SendTask retains immutable block tables and its readiness event.
        # Normal prefill can advance while those source blocks remain retained.
        self.finish_pending_send()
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
                self._worker_config.kv_retention_timeout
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
                self._add_finished_sending(req_id)
            # Retire only after drain; the scheduler releases on finished_sending.
            self._retire_request(transfer_id)
        self.prefilling_transfer_ids = ids
        if cached_prefix_available:
            self._ready_event = self._record_event()
            self.process_pending_transfers()
        # Empty steps must make progress without waiting on unrelated sends.
        if not ids:
            self.process_pending_transfers()
            self.cached_block_slices.clear()

    def process_decode_ready_requests(self) -> None:
        for destination in self.request_handler.get_decode_ready_requests():
            meta = destination.meta
            transfer_id, _ = meta.req_blocks[destination.remote_req_id]
            if transfer_id in self.retired_transfer_expiry_times:
                self.request_handler.schedule_completion_ack(
                    transfer_id, meta.worker_key, "P transfer already retired"
                )
                continue
            state = self.requests_to_send.get(transfer_id)
            if state is not None and state.transfer_finished:
                self.request_handler.schedule_completion_ack(
                    transfer_id, meta.worker_key, "P transfer already completed"
                )
                continue
            if state is None:
                state = RequestState(transfer_id)
                self.requests_to_send[transfer_id] = state
            if state.req_id is None and not state.destinations:
                state.deadline = (
                    time.monotonic() + self._worker_config.abort_request_timeout
                )
            if meta.worker_key in state.destinations:
                self.request_handler.schedule_completion_ack(
                    transfer_id, meta.worker_key, "Duplicate D-ready"
                )
                continue
            state.destinations[meta.worker_key] = destination

    def send_batch(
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

        sources, targets, sizes = plan_block_descriptors(
            (split, src, dst, copies) for (split, src, dst), copies in batches.items()
        )
        event.synchronize()
        if len(sources):
            error = self._write_blocks(session, sources, targets, sizes)
            if error is not None:
                raise RuntimeError(error)
        return result

    def finish_pending_send(
        self, *, wait: bool = False, aborted_transfer_ids: set[str] | None = None
    ) -> None:
        pending = []
        for tasks, future in self.pending_sends:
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
        self.pending_sends = pending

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
        spec = self._kv_layout.layer_specs[kv_cache_name]
        group = self._kv_layout.kv_cache_config.transfer_groups[local_group_index]
        block_size = spec.block_size
        layer_index = self.layer_index_by_name[kv_cache_name]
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
            for tasks, _ in self.pending_sends
            for task in tasks
        }
        session_tasks: dict[str, list[SendTask]] = {}
        now = time.monotonic()
        for state in self.requests_to_send.values():
            if now >= state.deadline and state.error is None:
                state.error = "Layerwise transfer expired before submission"
                self._record_expired()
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
            executor = self._get_sender_executor()
            for session, tasks in session_tasks.items():
                task_snapshot = tuple(
                    layer_transfer_task
                    for layer_transfer_task in tasks
                    if self.requests_to_send[layer_transfer_task.transfer_id].error
                    is None
                )
                if not task_snapshot:
                    continue
                future = executor.submit(
                    self.send_batch, session, task_snapshot, self._ready_event
                )
                self.pending_sends.append((task_snapshot, future))

    def process_pending_transfers(self, wait: bool = False) -> None:
        self.process_decode_ready_requests()
        self._apply_lease_renewals()
        self.finish_pending_send(wait=wait)
        self._submit_available_layers()
        if wait:
            # Finish all destination batches before advancing transfer state.
            self.finish_pending_send(wait=True)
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
                for tasks, future in self.pending_sends:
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
            self.request_handler.schedule_completion_ack(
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
        if self._get_pcp_rank() == 0:
            self.retired_transfer_expiry_times[transfer_id] = (
                time.monotonic() + self._worker_config.abort_request_timeout
            )
            self.get_sender_loop().call_soon_threadsafe(
                self.request_handler.retire,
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
        if not self._is_producer or not self.prefilling_transfer_ids:
            return
        layer_index = self.layer_index_by_name.get(layer_name)
        if layer_index is None:
            return
        # The attention save hook must follow all KV writes for this transformer
        # layer across groups, including an independent indexer.
        for transfer_id in self.prefilling_transfer_ids:
            state = self.requests_to_send[transfer_id]
            state.available_tokens[layer_index] = state.scheduled_end_tokens
        interval = self._connector_config.layerwise_transfer_interval
        assert interval is not None
        if interval > 1:
            if layer_index in self._saved_layer_indices:
                return
            self._saved_layer_indices.add(layer_index)
            if len(self._saved_layer_indices) % interval:
                return
        # All KV writes use one stream; this event fences the entire batch.
        self._ready_event = self._record_event()
        self.process_pending_transfers()

    def wait_for_save(self) -> None:
        if not self._is_producer or not self.prefilling_transfer_ids:
            return
        # Retain the final fence for D-ready arriving without another forward.
        self._ready_event = self._record_event()
        layer_indices = set(self.layer_index_by_name.values())
        for transfer_id in self.prefilling_transfer_ids:
            state = self.requests_to_send[transfer_id]
            if state.is_final_chunk:
                state.sealed = True
                # End-of-forward fallback for regions without a per-layer hook.
                for layer_index in layer_indices:
                    state.available_tokens[layer_index] = state.scheduled_end_tokens
        self.process_pending_transfers()
        self.cached_block_slices.clear()
        self.prefilling_transfer_ids = ()
        self._saved_layer_indices.clear()
