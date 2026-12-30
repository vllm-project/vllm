# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push-specific (WRITE) worker-side logic for the NIXL connector.

A dedicated `nixl-push-writer` thread owns all push-related NIXL ops:
calls `get_new_notifs` (routing PUSH_REG internally; HB / completion
notifs are forwarded to the engine main thread), sends PUSH_REG via
`send_notif`, matches D registrations with P finished blocks, and
issues WRITE transfers via `make_prepped_xfer` / `transfer`.

The engine main thread feeds the writer through queues:
`_reg_send_inbox` (D-side regs to send), `_finished_blocks_inbox`
(P-side blocks from metadata) and `_pending_completion_notifs`
(non-PUSH_REG notifs forwarded back for HB / completion accounting).
The handshake-completion callback feeds `_deferred_push_inbox` with
matched pushes whose P→D handshake has finished so the writer can
(re-)issue the WRITE without ever blocking on the network.

Wake model: the writer self-polls every
`_PUSH_WRITER_POLL_INTERVAL_MS` while waiting on a PUSH_REG,
a chunk's forward event, or its WRITE handles. All other progress is
event-driven: the engine main thread sets `_push_writer_wake` from
`start_load_kv` / `wait_for_save` (when handing it new work, including
forward-anchored armed blocks) and from `get_finished`
(so each engine step gives the writer a chance to drain NIXL notifs);
the handshake-completion callback sets the same event after a deferred
PUSH_REG send or a deferred push WRITE has been queued. When a request's
lease expires (the base worker reports it via `done_sending`) or the WRITE completes,
`get_finished` enqueues an eviction onto `_evict_finished_inbox` so
the writer drops any leftover `_push_finished_blocks` and stops
self-polling.
"""

import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import msgspec
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
    _RemoteStage,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    HB_NOTIF_PREFIX,
    KV_CHECKSUM_NOTIF_PREFIX,
    PUSH_REG_NOTIF_PREFIX,
    NixlConnectorMetadata,
    PushChunk,
    RemoteMeta,
    ReqId,
    ReqMeta,
    TransferHandle,
    TransferId,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews

logger = init_logger(__name__)

# Writer-thread poll cadence while there is in-flight push state. When
# fully idle, the writer blocks on a wake event signalled by the engine
# main thread (start_load_kv / get_finished). Smaller -> lower latency
# while active, slightly more CPU.
_PUSH_WRITER_POLL_INTERVAL_MS = 1.0
# Interval (s) between warnings about expired leases held for in-flight WRITEs.
_HELD_LEASE_WARNING_INTERVAL_S = 30.0


@dataclass
class _PendingChunk:
    request_id: str
    chunk: PushChunk
    ready: torch.cuda.Event


@dataclass
class _CancelChunk:
    request_id: str
    drained: threading.Event


@dataclass
class ChunkWrite:
    """Writer-owned progress for one request, in logical D blocks per group."""

    transfer_id: TransferId
    pending: list[_PendingChunk] = field(default_factory=list)
    registration: dict[str, Any] | None = None
    sent: list[int] = field(default_factory=list)
    submitted: list[int] = field(default_factory=list)
    handles: list[int] = field(default_factory=list)
    failed: bool = False
    final: BlockIds | None = None
    cancelled: threading.Event | None = None
    handshake: Future | None = None

    def pop_ready(self) -> _PendingChunk | None:
        """Coalesce only ready snapshots that cover the same request's prefix."""
        selected = None
        waiting = []
        for item in self.pending:
            if not item.ready.query():
                waiting.append(item)
                continue
            if selected is not None:
                old, new = selected.chunk, item.chunk
                if (
                    old.prompt_tokens != new.prompt_tokens
                    or old.block_sizes != new.block_sizes
                    or len(old.blocks) != len(new.blocks)
                    or any(
                        prefix != blocks[: len(prefix)]
                        for prefix, blocks in zip(old.blocks, new.blocks, strict=True)
                    )
                ):
                    waiting.append(item)
                    continue
            selected = item
        self.pending = waiting
        return selected

    def plan(
        self, chunk: PushChunk, reg: dict[str, Any]
    ) -> tuple[BlockIds, BlockIds] | None:
        layout = reg.get("early_push_groups")
        dest = reg["local_block_ids"]
        if (
            not layout
            or len(layout) != len(chunk.blocks)
            or len(dest) != len(layout)
            or reg["early_push_range"][1] != chunk.prompt_tokens
            or (self.registration is not None and self.registration != reg)
        ):
            return None
        self.registration = reg
        if not self.sent:
            self.sent = [0] * len(layout)
        self.submitted = self.sent.copy()
        source: list[list[int]] = [[] for _ in layout]
        target: list[list[int]] = [[] for _ in layout]
        for i, group in enumerate(layout):
            if group is None or group[0] != chunk.block_sizes[i]:
                continue
            # Keep a final WRITE carrying the normal completion notification.
            start = group[1]
            offset = self.sent[i]
            stop = min(len(chunk.blocks[i]) - start, len(dest[i]) - 1)
            if start < 0 or stop <= offset:
                continue
            ids = chunk.blocks[i][start + offset : start + stop]
            if -1 in ids:
                continue
            source[i] = ids
            target[i] = dest[i][offset:stop]
            self.submitted[i] = stop
        return (source, target) if any(source) else None

    def complete(self) -> None:
        if not self.failed:
            self.sent = self.submitted

    def remaining(self, reg: dict[str, Any]) -> dict[str, Any]:
        if self.registration != reg or not any(self.sent):
            return reg
        # The ordinary prefix-cache path aligns P's full table to this suffix.
        return dict(
            reg,
            local_block_ids=[
                group[n:]
                for group, n in zip(reg["local_block_ids"], self.sent, strict=True)
            ],
        )


class NixlPushConnectorWorker(NixlBaseConnectorWorker):
    """Push-specific (WRITE) worker logic. See module docstring."""

    # Distinguishes push from pull in the NIXL compatibility hash.
    _TRANSFER_MODE: str = "push"

    # With UCX worker threads, posting a large WRITE waits on them.
    _DEFAULT_NUM_THREADS: int = 0

    _supports_pp_hma = True

    _writer_device_bound: bool = False

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        if vllm_config.cache_config.kv_cache_host_pinned:
            # Pushes write into the decoder's recycled blocks zero-copy too: only
            # the pull mode has been validated with a host-pinned KV cache.
            raise ValueError(
                "kv_cache_host_pinned is not supported with the NIXL push mode yet."
            )
        super().__init__(vllm_config, engine_id, kv_cache_config)

        # Heartbeat handshakes must be notif-only, like the PUSH_REG path: only
        # it counts the ranks that push here.
        self._hb_handshake_notif_only = True

        # Push-specific state.
        # P-side: outgoing WRITE handles awaiting completion, keyed by
        # request_id. Mutated by writer (submit) and main thread
        # (``_pop_done_transfers``); guarded by
        # ``_sending_transfers_lock``.
        self._sending_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        self._send_failures: set[ReqId] = set()
        self._sending_transfers_lock = threading.Lock()

        # Writer-thread owned matching state.
        self._chunks: dict[str, ChunkWrite] = {}
        # P-side: finished request blocks (and their transfer_id) received from
        # scheduler metadata that have not yet been matched with an incoming D
        # registration.
        self._push_finished_blocks: dict[ReqId, tuple[BlockIds, TransferId]] = {}
        # P-side: KV checksums of finished requests, sent on their WRITE
        # completion notifs; kept until the request is evicted.
        self._push_kv_checksums: dict[ReqId, bytes] = {}
        # P-side: D registrations received via NIXL notification that have
        # not yet been matched with a finished P request. Keyed by transfer_id
        # since D request ids can repeat across D instances.
        self._pending_d_registrations: dict[TransferId, dict[str, Any]] = {}
        # Requests being submitted or with WRITEs in flight -> destination
        # engine. Guarded by ``_sending_transfers_lock``.
        self._inflight_pushes: dict[ReqId, EngineId] = {}
        self._next_held_lease_check = 0.0
        # Forward-anchored pushes: req_id -> write completed before commit.
        self._armed_pushes: dict[ReqId, bool] = {}
        self._kv_ready_events: dict[ReqId, torch.cuda.Event] = {}

        # Cross-thread channels.
        self._reg_send_inbox: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._finished_blocks_inbox = queue.Queue[
            tuple[str, BlockIds, TransferId, bytes | None]
            | _PendingChunk
            | _CancelChunk
        ]()
        self._pending_completion_notifs: queue.Queue[bytes] = queue.Queue()
        # D-side, main thread: KV checksums received on completion notifs,
        # reported by the get_transfer_results that drains the notifs.
        self._received_kv_checksums: dict[ReqId, bytes] = {}
        # Main thread → writer: req_ids whose lease has expired or whose
        # WRITE has completed. Writer drops them from
        # ``_push_finished_blocks`` so an unmatched entry doesn't keep the
        # writer busy-polling forever.
        self._evict_finished_inbox: queue.Queue[str] = queue.Queue()
        # Handshakes that have just completed and are ready for the WRITE on wthread
        self._deferred_push_inbox = queue.Queue[tuple[str, BlockIds, dict[str, Any]]]()

        # Wake signal from engine main thread (start_load_kv / get_finished).
        # Writer self-polls at _PUSH_WRITER_POLL_INTERVAL_MS while it has
        # active in-flight state; otherwise it blocks until signalled.
        self._push_writer_wake = threading.Event()

        self._push_writer_stop = threading.Event()
        self._push_writer_thread: threading.Thread | None = None

    # --- Lifecycle ----------------------------------------------------- #

    def register_kv_caches(self, kv_caches: "KVCacheViews"):
        super().register_kv_caches(kv_caches)
        if self._mixed_mem_types:
            raise NotImplementedError(
                "NixlPushConnector does not support mixed-memory KV caches"
            )
        if self._push_writer_thread is None:
            self._push_writer_thread = threading.Thread(
                target=self._push_writer_loop,
                daemon=True,
                name="nixl-push-writer",
            )
            self._push_writer_thread.start()
            logger.info("nixl-push-writer thread started (rank=%d)", self.tp_rank)

    def shutdown(self) -> None:
        self._push_writer_stop.set()
        # Unblock the writer if it's waiting in the no-active-state branch.
        self._push_writer_wake.set()
        if self._push_writer_thread is not None:
            self._push_writer_thread.join(timeout=2)
            self._push_writer_thread = None
        with self._sending_transfers_lock:
            for handles in self._sending_transfers.values():
                for handle in handles:
                    self.nixl_wrapper.release_xfer_handle(handle)
            for chunk in self._chunks.values():
                for handle in chunk.handles:
                    self.nixl_wrapper.release_xfer_handle(handle)
            self._chunks.clear()
            self._sending_transfers.clear()
            self._send_failures.clear()
            self._inflight_pushes.clear()
            self._armed_pushes.clear()
            self._kv_ready_events.clear()
        super().shutdown()

    # --- Engine-main-thread entry point -------------------------------- #

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Pre-process metadata; defer NIXL ops to the writer thread."""
        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            # Replicated-KV PCP: rank 0 pushes. Report this rank's sends (and
            # cancelled armed sends) as done so aggregation completes.
            cancelled = self._armed_pushes.keys() & metadata.reqs_not_processed
            for req_id in cancelled | metadata.reqs_to_send.keys():
                self._armed_pushes.pop(req_id, None)
            for req_id in metadata.push_armed_blocks:
                self._armed_pushes[req_id] = False
            self._replicated_pcp_done_sending.update(metadata.reqs_to_send, cancelled)
            self._step_housekeeping()
            return

        # D-side: track reqs waiting for P to push.
        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids, self._physical_blocks_per_group
            )
            assert meta.remote is not None
            remote_engine_id = meta.remote.engine_id
            # Update last activity from this remote (same as pull), but only for
            # an already-connected engine so we never leave an _engine_last_active
            # entry without a _remote_agents entry (breaks _cleanup_remote_engine).
            if remote_engine_id in self._remote_agents:
                self._engine_last_active[remote_engine_id] = time.perf_counter()

            logger.debug(
                "start_load_kv (push) for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            self._recving_metadata[req_id] = meta

        # --- D-side: registrations to send to P via NIXL ---
        if metadata.push_registrations:
            for req_id, reg_data in metadata.push_registrations.items():
                self._reg_send_inbox.put((req_id, reg_data))
            self._push_writer_wake.set()

        # Batch + lease tracking (same as pull).
        now_local = time.perf_counter()
        with self._sending_transfers_lock:
            for req_id in metadata.reqs_in_batch:
                self._reqs_to_process.add(req_id)
            for req_id in metadata.reqs_not_processed:
                self._reqs_to_process.discard(req_id)
                assert req_id not in self._reqs_to_send
            # Rebase scheduler-clock deadlines onto this worker's clock — see the
            # equivalent block in pull_worker.start_load_kv for the rationale.
            for req_id, expiration_time in metadata.reqs_to_send.items():
                if not self._armed_pushes.get(req_id):
                    self._armed_pushes.pop(req_id, None)  # committed in-flight
                if req_id in self._reqs_to_process:
                    if metadata.scheduler_clock:
                        expiration_time = now_local + (
                            expiration_time - metadata.scheduler_clock
                        )
                    self._reqs_to_send[req_id] = expiration_time

        # Heartbeats still leave from the main thread (base worker behaviour).
        self._send_heartbeats(metadata)

        # --- P-side: newly finished blocks awaiting a D registration match ---
        # After lease tracking, so the writer can tell a released request.
        if metadata.push_finished_blocks:
            for req_id, (blocks, transfer_id) in metadata.push_finished_blocks.items():
                checksums = metadata.push_finished_kv_checksums.get(req_id)
                self._finished_blocks_inbox.put(
                    (req_id, blocks, transfer_id, checksums)
                )
            self._push_writer_wake.set()

        self._step_housekeeping()

    def wait_for_save(self, metadata: NixlConnectorMetadata) -> None:
        """Hand armed pushes to the writer, gated on this step's forward."""
        if not (metadata.push_armed_blocks or metadata.push_chunks) or (
            self.pcp_rank > 0 and not self.pcp_dcp_sharded
        ):
            return
        event = torch.cuda.Event(blocking=True)
        event.record()
        for rid, chunk in metadata.push_chunks.items():
            self._finished_blocks_inbox.put(_PendingChunk(rid, chunk, event))
        for req_id, (block_ids, transfer_id) in metadata.push_armed_blocks.items():
            self._armed_pushes[req_id] = False
            self._kv_ready_events[req_id] = event
            self._finished_blocks_inbox.put((req_id, block_ids, transfer_id, None))
        self._push_writer_wake.set()

    def cancel_chunks(self, request_ids: set[str]) -> None:
        # FIFO with chunk snapshots, before the model runner can reuse pages.
        fences = [_CancelChunk(rid, threading.Event()) for rid in request_ids]
        for fence in fences:
            self._finished_blocks_inbox.put(fence)
        self._push_writer_wake.set()
        for fence in fences:
            while not fence.drained.wait(timeout=1):
                if self._push_writer_stop.is_set() or (
                    self._push_writer_thread is None
                    or not self._push_writer_thread.is_alive()
                ):
                    raise RuntimeError("NIXL writer stopped during chunk cancellation")

    # --- Writer thread ------------------------------------------------- #

    def _advance_chunks(self) -> bool:
        poll = False
        for rid, state in list(self._chunks.items()):
            if state.handles:
                transfers = {rid: state.handles}
                _, failed = self._pop_done_transfers(transfers)
                state.failed |= rid in failed
                state.handles = transfers.get(rid, [])
                if state.handles:
                    poll = True
                    continue
                state.complete()
                with self._sending_transfers_lock:
                    self._inflight_pushes.pop(rid, None)
            if state.cancelled is not None:
                del self._chunks[rid]
                state.cancelled.set()
                continue
            if state.pending and not state.failed:
                reg = self._pending_d_registrations.get(state.transfer_id)
                if reg is None:
                    poll = True
                    continue
                try:
                    self._submit_chunk(rid, state, reg)
                except Exception:
                    state.failed = True
                    logger.exception(
                        "Chunk push failed for %s; falling back to final push", rid
                    )
                if state.handles or (state.pending and not state.failed):
                    poll = True
                    continue
            if state.final is not None:
                self._handle_finished_blocks(rid, state.final, state.transfer_id)
        return poll

    def _submit_chunk(self, rid: str, state: ChunkWrite, reg: dict[str, Any]) -> None:
        if not self._writer_device_bound:
            current_platform.set_device(self.device_id)
            self._writer_device_bound = True
        if state.handshake is not None:
            if not state.handshake.done():
                return
            state.handshake.result()
            state.handshake = None
        pending = state.pop_ready()
        if pending is None:
            return
        plan = state.plan(pending.chunk, reg)
        if plan is None:
            return
        engine = reg["decode_engine_id"]
        with self._sending_transfers_lock:
            if rid not in self._reqs_to_process and rid not in self._reqs_to_send:
                state.pending.clear()
                return
            self._inflight_pushes[rid] = engine
        try:
            state.handshake = self._ensure_handshake(
                engine,
                reg["decode_host"],
                reg["decode_port"],
                reg["decode_tp_size"],
                dcp_size=self.dcp_size,
            )
            if state.handshake is not None:
                state.pending.insert(0, pending)
                return
            source, target = plan
            self._submit_push(rid, source, target, engine, reg["request_id"], state)
        finally:
            if not state.handles:
                with self._sending_transfers_lock:
                    self._inflight_pushes.pop(rid, None)

    def _push_writer_loop(self) -> None:
        sleep_s = _PUSH_WRITER_POLL_INTERVAL_MS / 1000.0

        while not self._push_writer_stop.is_set():
            poll_chunks = bool(self._chunks)
            try:
                # 1. D registrations to send.
                while not self._push_writer_stop.is_set():
                    try:
                        rid, rd = self._reg_send_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._send_registration_to_p(rid, rd)

                # 2. Deferred P→D pushes whose handshake just completed; do xfer now
                while not self._push_writer_stop.is_set():
                    try:
                        rid, blocks, rd = self._deferred_push_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._do_start_push_kv(rid, blocks, rd)

                # 3. P-side finished blocks; match against pending regs.
                while not self._push_writer_stop.is_set():
                    try:
                        item = self._finished_blocks_inbox.get_nowait()
                    except queue.Empty:
                        break
                    if isinstance(item, _PendingChunk):
                        state = self._chunks.setdefault(
                            item.request_id, ChunkWrite(item.chunk.transfer_id)
                        )
                        state.pending.append(item)
                        continue
                    if isinstance(item, _CancelChunk):
                        if (state := self._chunks.get(item.request_id)) is not None:
                            state.cancelled = item.drained
                            state.pending.clear()
                        else:
                            item.drained.set()
                        continue
                    rid, blocks, transfer_id, checksums = item
                    with self._sending_transfers_lock:
                        live = rid in self._reqs_to_process or rid in self._reqs_to_send
                    if not live:
                        self._kv_ready_events.pop(rid, None)
                        continue
                    if checksums is not None:
                        self._push_kv_checksums[rid] = checksums
                    self._handle_finished_blocks(rid, blocks, transfer_id)

                # 3b. Evict finished blocks for requests that have either
                # completed (WRITE acknowledged) or whose lease expired
                # without a D registration.
                while not self._push_writer_stop.is_set():
                    try:
                        rid = self._evict_finished_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._chunks.pop(rid, None)
                    self._push_finished_blocks.pop(rid, None)
                    self._push_kv_checksums.pop(rid, None)
                    self._kv_ready_events.pop(rid, None)

                if self._push_writer_stop.is_set():
                    break

                if self._chunks:
                    poll_chunks = self._advance_chunks()

                # 4. NIXL notifs: route PUSH_REG; forward the rest.
                for notifs in self.nixl_wrapper.get_new_notifs().values():
                    for notif in notifs:
                        if self._push_writer_stop.is_set():
                            break
                        if notif.startswith(PUSH_REG_NOTIF_PREFIX):
                            self._handle_push_reg_notif(notif)
                        else:
                            self._pending_completion_notifs.put(notif)
                    if self._push_writer_stop.is_set():
                        break
            except Exception:
                logger.exception("nixl-push-writer error; continuing")

            # Poll when waiting on a registration, forward event or chunk WRITE.
            if self._push_finished_blocks or poll_chunks:
                self._push_writer_stop.wait(timeout=sleep_s)
            else:
                self._push_writer_wake.wait()
                self._push_writer_wake.clear()

    def _handle_push_reg_notif(self, notif: bytes) -> None:
        try:
            reg_data = msgspec.msgpack.decode(notif[len(PUSH_REG_NOTIF_PREFIX) :])
        except Exception:
            logger.exception("Failed to decode PUSH_REG notification payload")
            return
        rid = reg_data.get("request_id") if isinstance(reg_data, dict) else None
        if not isinstance(rid, str):
            logger.warning("PUSH_REG notif missing request_id; dropping")
            return
        transfer_id = reg_data.get("transfer_id")
        if not isinstance(transfer_id, str):
            logger.warning("PUSH_REG notif for %s missing transfer_id; dropping", rid)
            return

        match = self._pop_matching_finished_blocks(transfer_id)
        if match is not None:
            fin_id, blocks = match
            self._do_start_push_kv(fin_id, blocks, reg_data)
        else:
            self._pending_d_registrations[transfer_id] = reg_data

    def _handle_finished_blocks(
        self, request_id: str, blocks: BlockIds, transfer_id: TransferId
    ) -> None:
        state = self._chunks.get(request_id)
        if state is not None:
            if state.handles or (state.pending and not state.failed):
                state.final = blocks
                return
            del self._chunks[request_id]
        matched = self._pending_d_registrations.pop(transfer_id, None)
        if matched is not None:
            if state is not None:
                matched = state.remaining(matched)
            self._do_start_push_kv(request_id, blocks, matched)
            return
        self._push_finished_blocks[request_id] = (blocks, transfer_id)

    # --- D-side registration send (writer thread) ---------------------- #

    def _send_registration_to_p(
        self,
        req_id: str,
        reg_data: dict[str, Any],
    ) -> None:
        """Handshake (if needed) then send PUSH_REG. `send_notif` always
        executes on the writer; the handshake runs on the background executor
        and the request is re-queued onto `_reg_send_inbox` once it
        completes (at which point `_ensure_handshake` returns `None` and we
        send directly)."""
        remote_pp_size = reg_data.get("remote_pp_size", 1)
        fut = self._ensure_handshake(
            reg_data["remote_engine_id"],
            reg_data["remote_host"],
            reg_data["remote_port"],
            reg_data["remote_tp_size"],
            pp_size=remote_pp_size,
            # D only ever sends PUSH_REG notifs to P and never reads or writes
            # P's memory in push mode, so it never needs the transfer
            # descriptors set up by the full add_remote_agent path.
            notif_agents_only=True,
        )
        if fut is None:
            self._do_send_reg_notif(req_id, reg_data)
            return

        def _on_handshake(
            f: Future[tuple[dict[tuple[int, int], str], float]],
            rid: str = req_id,
            rd: dict[str, Any] = reg_data,
        ) -> None:
            try:
                f.result()
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_handshake_failed", req_id=rid, error=e
                )
                self._failed_recv_reqs.put(rid)
                return
            # Re-queue for the writer to send now that the handshake is done.
            self._reg_send_inbox.put((rid, rd))
            # Wake the writer so it sends the PUSH_REG promptly even if
            # otherwise parked.
            self._push_writer_wake.set()

        fut.add_done_callback(_on_handshake)

    def _do_send_reg_notif(self, req_id: str, reg_data: dict[str, Any]) -> None:
        engine_id = reg_data["remote_engine_id"]
        notif_msg = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg_data)
        # _remote_agents is mutated on other threads; snapshot under the lock.
        with self._handshake_lock:
            agents = dict(self._remote_agents.get(engine_id) or {})
        if not agents:
            logger.error(
                "No remote agents for engine %s; cannot send registration for %s",
                engine_id,
                req_id,
            )
            self.xfer_stats.record_failed_notification()
            self._failed_recv_reqs.put(req_id)
            return
        for rank, agent_name in agents.items():
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_msg)
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_notif_failed",
                    req_id=req_id,
                    error=e,
                    remote_rank=rank,
                )
                self.xfer_stats.record_failed_notification()
                # Earlier registrations may still trigger WRITEs into D's blocks.
                # Keep the receive pending until those writes are finished.
        logger.debug(
            "Sent PUSH_REG for %s to engine %s (%dB)", req_id, engine_id, len(notif_msg)
        )

    # --- Matching helpers --------------------------------------------- #

    def _pop_matching_finished_blocks(
        self, transfer_id: TransferId
    ) -> tuple[str, BlockIds] | None:
        """Pop the P-side finished blocks with the same *transfer_id*."""
        for fin_id, (blocks, fin_transfer_id) in self._push_finished_blocks.items():
            if fin_transfer_id == transfer_id:
                del self._push_finished_blocks[fin_id]
                return fin_id, blocks
        return None

    # --- WRITE transfer logic (writer thread) ------------------------- #

    def _reap_expired_send_leases(self, done_sending: set[str]) -> None:
        with self._sending_transfers_lock:
            super()._reap_expired_send_leases(done_sending)
        now = time.perf_counter()
        if now < self._next_held_lease_check:
            return
        self._next_held_lease_check = now + _HELD_LEASE_WARNING_INTERVAL_S
        # Expired leases left after reaping are held for in-flight WRITEs.
        held = [(t, r) for r, t in self._reqs_to_send.items() if now >= t]
        if held:
            expires, req_id = min(held)
            logger.warning(
                "%d expired KV lease(s) held until their in-flight WRITEs end; "
                "the oldest, request %s, expired %.0fs ago.",
                len(held),
                req_id,
                now - expires,
            )

    def _has_inflight_send(self, req_id: str) -> bool:
        # Called by the reaper above, under ``_sending_transfers_lock``.
        return req_id in self._inflight_pushes

    def _evict_stale_engines(self) -> None:
        # The writer and engine threads both start handshakes. The lock
        # serializes their evictions and keeps a push from starting meanwhile.
        with self._sending_transfers_lock:
            super()._evict_stale_engines()

    def _engines_with_inflight_transfers(self) -> set[EngineId]:
        # Called by the eviction above, under ``_sending_transfers_lock``.
        busy = super()._engines_with_inflight_transfers()
        return busy | set(self._inflight_pushes.values())

    def _do_start_push_kv(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        registration_data: dict[str, Any],
    ) -> None:
        with self._sending_transfers_lock:
            # Released requests have left both; their blocks may be reused.
            if (
                request_id not in self._reqs_to_send
                and request_id not in self._reqs_to_process
            ):
                logger.warning("Not pushing KV for %s: already released.", request_id)
                return
            self._inflight_pushes[request_id] = registration_data["decode_engine_id"]
        try:
            self._start_push_kv(request_id, local_block_ids, registration_data)
        finally:
            with self._sending_transfers_lock:
                if not self._sending_transfers.get(request_id):
                    self._inflight_pushes.pop(request_id, None)

    def _start_push_kv(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        registration_data: dict[str, Any],
    ) -> None:
        """Start push-based KV transfer from P worker to D node.

        The P→D handshake runs on the base worker's background executor.
        If it isn't ready yet we register a completion callback, defer the
        WRITE, and re-drive this request via `_deferred_push_inbox` once
        the handshake resolves -- so the writer thread never blocks on the
        network (mirrors `_send_registration_to_p`).
        """
        if not local_block_ids:
            logger.warning("No local blocks to push for request %s", request_id)
            return

        # ``local_block_ids`` are P's logical block IDs; ``remote_block_ids``
        # (D's, from the PUSH_REG notif) are also logical.
        decode_engine_id = registration_data["decode_engine_id"]
        remote_block_ids = registration_data["local_block_ids"]
        decode_request_id = registration_data["request_id"]

        # Runs on the background executor; defer the WRITE until it's ready.
        fut = self._ensure_handshake(
            decode_engine_id,
            registration_data["decode_host"],
            registration_data["decode_port"],
            registration_data["decode_tp_size"],
            # A push needs the remote's DCP size to be ours.
            dcp_size=self.dcp_size,
        )
        if fut is not None:

            def _on_handshake(
                f: Future[tuple[dict[tuple[int, int], str], float]],
                rid: str = request_id,
                blocks: BlockIds = local_block_ids,
                rd: dict[str, Any] = registration_data,
            ) -> None:
                if (e := f.exception()) is not None:
                    # The engine reclaims the blocks via the TTL so we dont free here
                    self._log_failure(
                        failure_type="push_handshake_failed", req_id=rid, error=e
                    )
                    return
                self._deferred_push_inbox.put((rid, blocks, rd))
                self._push_writer_wake.set()

            fut.add_done_callback(_on_handshake)
            return
        self._submit_push(
            request_id,
            local_block_ids,
            remote_block_ids,
            decode_engine_id,
            decode_request_id,
        )

    def _submit_push(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        decode_engine_id: str,
        decode_request_id: str,
        chunk: ChunkWrite | None = None,
    ) -> None:
        # Keep the engine alive while it is actively receiving pushes, mirroring
        # how pull-mode transfers touch _engine_last_active in start_load_kv.
        self._engine_last_active[decode_engine_id] = time.perf_counter()

        logical_local = self._as_grouped_block_ids(local_block_ids)
        logical_remote = self._as_grouped_block_ids(remote_block_ids)
        physical_local = self._logical_to_kernel_block_ids(
            logical_local, self._physical_blocks_per_group
        )

        push_meta = ReqMeta(
            local_block_ids=logical_local,
            local_physical_block_ids=physical_local,
            tp_size=self.world_size,
            remote=RemoteMeta(
                block_ids=logical_remote,
                host="",
                port=0,
                engine_id=decode_engine_id,
                request_id=decode_request_id,
            ),
        )

        if (
            chunk is None
            and (event := self._kv_ready_events.pop(request_id, None)) is not None
        ):
            if not self._writer_device_bound:
                current_platform.set_device(self.device_id)
                self._writer_device_bound = True
            event.synchronize()
            if self._push_writer_stop.is_set():
                return

        t0 = time.perf_counter()
        self._xfer_blocks_for_req(req_id=request_id, meta=push_meta, chunk=chunk)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > 200.0:
            logger.warning(
                "_do_start_push_kv for %s took %.1fms (slow NIXL submission)",
                request_id,
                elapsed_ms,
            )

    @staticmethod
    def _as_grouped_block_ids(block_ids: BlockIds) -> BlockIds:
        """Normalise a sequence of block IDs to a tuple-of-groups shape.

        `BlockIds` is canonically a tuple of per-group lists, but some
        registration payloads collapse a single-group case to a flat
        list. Re-wrap that case so downstream group-aware helpers see a
        consistent shape."""
        if block_ids and not isinstance(block_ids[0], (list, tuple)):
            return (list(block_ids),)
        return block_ids

    def _xfer_blocks_for_req(
        self, req_id: str, meta: ReqMeta, chunk: ChunkWrite | None = None
    ):
        """Issue WRITE transfers to one or more remote TP ranks."""
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        source_ranks = self.source_ranks[engine_id]

        # Expand D's logical IDs using the ratio learned during the
        # NIXL handshake. ``meta`` is freshly built by
        # ``_do_start_push_kv`` so mutating it here is safe.
        meta.remote.block_ids = self._logical_to_kernel_block_ids(
            meta.remote.block_ids, self._remote_physical_blocks_per_group[engine_id]
        )
        stage = self._single_remote_stage(engine_id)
        if not self._groups_match(engine_id):
            raise NotImplementedError(
                "NixlPushConnector does not support different producer and "
                "consumer cache-group layouts"
            )

        def group_ids(block_ids: BlockIds, rank: int) -> BlockIds:
            return [
                list(group) if rank in source_ranks[g] else []
                for g, group in enumerate(block_ids)
            ]

        # Each D rank takes the byte ranges the specs slice for it, so KV that
        # D's ranks replicate (e.g. MLA's latent) is written to every one.
        ranks = sorted(set().union(*source_ranks))
        handles: list[int] = [] if chunk is None else chunk.handles
        for rank in ranks:
            logger.debug(
                "Remote agent %s available, calling _xfer_blocks on remote rank %s "
                "for req %s",
                engine_id,
                rank,
                req_id,
            )
            local = group_ids(meta.local_physical_block_ids, rank)
            if chunk is not None and not any(local):
                continue
            handle = self._xfer_blocks(
                remote_rank=rank,
                local_block_ids=local,
                remote_block_ids=group_ids(meta.remote.block_ids, rank),
                request_id=req_id,
                dst_engine_id=engine_id,
                remote_request_id=meta.remote.request_id,
                stage=stage,
                chunk=chunk,
            )
            if handle is not None:
                handles.append(handle)
        if chunk is not None:
            return

        # Publish all the request's WRITE handles in one locked update: a
        # partial set would let ``_pop_done_transfers`` finish the request
        # early, then double-report it as the remaining writes land. A rank
        # whose KV other ranks write (a replica) has nothing to write: done.
        if handles or not ranks:
            with self._sending_transfers_lock:
                self._sending_transfers[req_id].extend(handles)

    def _xfer_blocks(
        self,
        remote_rank: int,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        stage: _RemoteStage,
        chunk: ChunkWrite | None = None,
    ) -> int | None:
        """Post a WRITE point-to-point xfer request.

        Returns the in-flight transfer handle (so the caller can track all of
        a request's handles atomically), or `None` if nothing was submitted.
        """
        assert self.transfer_topo is not None
        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        # The notif D receives when the WRITE completes, with the request's KV
        # checksums if the scheduler sent any.
        if (checksums := self._push_kv_checksums.get(request_id)) is not None:
            notif_id = KV_CHECKSUM_NOTIF_PREFIX + msgspec.msgpack.encode(
                (remote_request_id, self.world_size, checksums)
            )
        else:
            notif_id = f"{remote_request_id}:{self.world_size}".encode()

        if len(local_block_ids) == 0:
            logger.warning("No blocks to push for request %s", request_id)
            return None

        # Prefix caching: D allocated only uncached blocks, so on a partial hit it
        # sends fewer than P's. End-trim P's blocks to that same suffix so we WRITE only
        # the uncomputed tail into D's slots. Runs on kernel ids, post-expansion.
        remote_block_ids, local_block_ids = self._apply_prefix_caching(
            decode_block_ids=remote_block_ids,
            prefill_block_ids=local_block_ids,
            decode_physical_per_logical=remote_info.remote_physical_blocks_per_logical,
            prefill_physical_per_logical=self._physical_blocks_per_logical_kv_block,
        )

        local_block_ids = list(local_block_ids)
        remote_block_ids = list(remote_block_ids)
        assert len(local_block_ids) == len(remote_block_ids), (
            f"push group-count mismatch for {request_id}: {len(local_block_ids)} "
            f"local vs {len(remote_block_ids)} remote groups"
        )
        for i in range(len(local_block_ids)):
            assert len(local_block_ids[i]) == len(remote_block_ids[i]), (
                f"push block-count mismatch for {request_id} group {i}: "
                f"{len(local_block_ids[i])} local vs "
                f"{len(remote_block_ids[i])} remote blocks"
            )

        local_block_descs_ids, remote_block_descs_ids = self._compute_desc_ids(
            stage, remote_rank, local_block_ids, remote_block_ids
        )
        assert len(local_block_descs_ids) == len(remote_block_descs_ids)
        assert stage.local_descs is not None

        handle = None
        try:
            handle = self.nixl_wrapper.make_prepped_xfer(
                "WRITE",
                stage.local_descs.handle,
                local_block_descs_ids,
                stage.xfer_side_handles[remote_rank],
                remote_block_descs_ids,
                notif_msg=notif_id if chunk is None else b"",
            )
            self.nixl_wrapper.transfer(handle)
            # Caller tracks the handle (atomically with the request's other
            # writes) so P can free blocks once all of them are done.
            return handle
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Push WRITE submission failed; releasing handle",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            # On the P side this WRITE failure is purely outbound; we
            # don't have a ``_recving_metadata`` entry to invalidate, so
            # we just release the handle and let the engine reschedule
            # via the lease / watchdog.
            if chunk is not None:
                chunk.failed = True
            else:
                with self._sending_transfers_lock:
                    self._send_failures.add(request_id)
            if not self._handle_failed_transfer(request_id, handle):
                return handle
            return None

    # --- Notification handling on engine main thread ------------------ #

    def _get_new_notifs(self) -> set[str]:
        """Drain HB / completion notifs forwarded by the writer thread.

        The writer owns `nixl_wrapper.get_new_notifs` for push; PUSH_REG
        notifs are handled there. P learns of finished pushes from its WRITE
        handles, so this never reports finished sends.
        """
        while True:
            try:
                notif = self._pending_completion_notifs.get_nowait()
            except queue.Empty:
                break

            if notif.startswith(KV_CHECKSUM_NOTIF_PREFIX):
                try:
                    req_id, _tp_size, checksums = msgspec.msgpack.decode(
                        notif[len(KV_CHECKSUM_NOTIF_PREFIX) :],
                        type=tuple[str, int, bytes],
                    )
                except msgspec.DecodeError:
                    logger.exception("Failed to decode a KV checksum notif")
                    continue
                if req_id in self._recving_metadata:
                    self._received_kv_checksums[req_id] = checksums
            else:
                msg = notif.decode("utf-8")
                if msg.startswith(HB_NOTIF_PREFIX):
                    self._handle_heartbeat(msg[len(HB_NOTIF_PREFIX) :])
                    continue

                req_id = msg.rsplit(":", 1)[0]

            if (meta := self._recving_metadata.get(req_id)) is None:
                # The lease may have expired before the notif arrived.
                self.xfer_stats.record_notification_after_expiry()
                logger.error(
                    "Unrecognized request %s notif (may have expired).", req_id
                )
                continue
            # One notif per producer rank writing here, in every PP stage.
            assert meta.remote is not None
            expected_notifs = sum(self._push_senders[meta.remote.engine_id].values())
            self.consumer_notification_counts_by_req[req_id] += 1
            if self.consumer_notification_counts_by_req[req_id] < expected_notifs:
                continue
            del self.consumer_notification_counts_by_req[req_id]
            # P drove the transfer (we own no NIXL handle), so
            # materialise an empty ``_recving_transfers`` entry for
            # ``_pop_done_transfers`` to report done.
            self._recving_transfers.setdefault(req_id, [])
        return set()

    def get_transfer_results(self) -> KVConnectorTransferResults:
        # Engine main thread asking for completions: also wake the writer
        # so it gets a chance to drain NIXL notifs (heartbeats, completion
        # notifs, late PUSH_REGs) even if it had been parked.
        self._push_writer_wake.set()

        results = super().get_transfer_results()
        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            return results
        done_sending = results.finished_sending

        # ``_pop_done_transfers`` mutates ``_sending_transfers``; the
        # writer thread also appends to it, so guard the pop.
        with self._sending_transfers_lock:
            done_pushing, failed_pushing = self._pop_done_transfers(
                self._sending_transfers
            )
            for req_id in done_pushing:
                self._inflight_pushes.pop(req_id, None)
            # Remember failures until the final sibling WRITE completes.
            self._send_failures.update(failed_pushing)
            armed_done = (
                done_pushing - self._send_failures
            ) & self._armed_pushes.keys()
            for req_id in armed_done & self._reqs_to_process:
                self._armed_pushes[req_id] = True
            committed_armed = {
                req_id
                for req_id, done in self._armed_pushes.items()
                if done and req_id in self._reqs_to_send
            }
            successful = {
                req_id
                for req_id in done_pushing - self._send_failures - armed_done
                if req_id in self._reqs_to_send or req_id in self._reqs_to_process
            } | committed_armed
            # Cancelled armed pushes are released once no WRITE is in flight.
            released = {
                req_id
                for req_id in self._armed_pushes
                if req_id not in self._reqs_to_process
                and req_id not in self._inflight_pushes
            }
            done_sending |= released
            for req_id in committed_armed | done_sending:
                self._armed_pushes.pop(req_id, None)
            self._send_failures.difference_update(done_pushing | done_sending)
            # Expired requests were already reported, even if their WRITEs finish later.
            for req_id in successful:
                self._reqs_to_send.pop(req_id, None)
                self._reqs_to_process.discard(req_id)
                done_sending.add(req_id)

        # Tell the writer to drop any state it still holds for any
        # request that just finished (push completed) or expired
        # (lease ran out without a D registration ever arriving).
        for req_id in done_sending:
            self._evict_finished_inbox.put(req_id)
        if done_sending:
            self._push_writer_wake.set()

        results.kv_checksums = self._received_kv_checksums
        self._received_kv_checksums = {}
        return results
