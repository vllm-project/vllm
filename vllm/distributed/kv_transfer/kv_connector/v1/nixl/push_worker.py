# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push-specific (WRITE) worker-side logic for the NIXL connector.

A dedicated `nixl-push-writer` thread owns all push-related NIXL ops:
calls `get_new_notifs` (routing PUSH_REG internally; HB / completion
notifs are forwarded to the engine main thread), sends PUSH_REG via
`send_notif`, matches D registrations with P requests, and issues WRITE
transfers via `make_prepped_xfer` / `transfer`.

The engine queues ready chunks (gated by a device event) and finished block
lists. The writer matches each request with D's registration, waits for its
handshake and writes the newly ready blocks. Chunk WRITEs carry no notification:
D is notified after the final blocks are processed and all WRITEs succeed.
A whole-request WRITE carries its own notification. Cancellation discards
progress, not outstanding handles.

Each request's state lives in one generator: the writer sends a round's ready
items in and reads back whether the request needs polling. It stops a request
by throwing `_PushAborted`. A failed push parks until the scheduler has finished
or released the request, and only then reports.
"""

import contextlib
import queue
import threading
import time
from collections import deque
from collections.abc import Generator, Iterator, Mapping
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, TypeVar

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
    PUSH_FAIL_NOTIF_PREFIX,
    PUSH_REG_NOTIF_PREFIX,
    NixlConnectorMetadata,
    PushChunkMeta,
    PushFinishedMeta,
    ReqId,
    TransferHandle,
    TransferId,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroupRole

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews

logger = init_logger(__name__)

# Writer-thread poll cadence while there is in-flight push state. When
# fully idle, the writer blocks on a wake event signalled by the engine
# main thread (start_load_kv / get_transfer_results). Smaller -> lower latency
# while active, slightly more CPU.
_PUSH_WRITER_POLL_INTERVAL_MS = 1.0
# Interval (s) between warnings about expired leases held for in-flight WRITEs.
_HELD_LEASE_WARNING_INTERVAL_S = 30.0


_T = TypeVar("_T")


def _drain_queue(pending: queue.Queue[_T]) -> Iterator[_T]:
    while True:
        try:
            item = pending.get_nowait()
        except queue.Empty:
            return
        yield item


class _PushAborted(Exception):
    """Ends a push's submission; its in-flight WRITEs still have to drain."""


# What one writer round hands a push: the chunks that became ready, or the
# request's finished block table (always behind its chunks).
_PushItem = PushChunkMeta | PushFinishedMeta

# One push: takes each round's ready items and yields whether it must be polled
# again. The writer stops a submission by throwing `_PushAborted`.
_PushGenerator = Generator[bool, list[_PushItem], None]


class NixlPushConnectorWorker(NixlBaseConnectorWorker):
    """Push-specific (WRITE) worker logic. See module docstring."""

    # Distinguishes push from pull in the NIXL compatibility hash.
    _TRANSFER_MODE: str = "push"

    # With UCX worker threads, posting a large WRITE waits on them.
    _DEFAULT_NUM_THREADS: int = 0

    _supports_pp_hma = True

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
        # The writer owns all handles. Only terminal request IDs cross back.
        self._finished_pushes: set[ReqId] = set()
        self._sending_transfers_lock = threading.Lock()

        # Writer-thread owned state.
        # P-side: D registrations received via NIXL notification that have
        # not yet been matched with a P request. Keyed by transfer_id since D
        # request ids can repeat across D instances.
        self._pending_d_registrations: dict[TransferId, dict[str, Any]] = {}
        # P-side: the live push of each request being pushed.
        self._push_generators: dict[ReqId, _PushGenerator] = {}
        # Requests being submitted or with WRITEs in flight -> destination
        # engine. Guarded by ``_sending_transfers_lock``.
        self._inflight_pushes: dict[ReqId, EngineId] = {}
        self._next_held_lease_check = 0.0

        # Cross-thread channels.
        self._reg_send_inbox: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._pending_format_notifs: queue.Queue[bytes] = queue.Queue()
        # D-side: requests a P rank reported as failed; they fail once every
        # producer rank has reported (main thread only).
        self._push_failed_recvs: set[ReqId] = set()
        # D-side, main thread: KV checksums received on completion notifs,
        # reported by the get_transfer_results that drains the notifs.
        self._received_kv_checksums: dict[ReqId, bytes] = {}
        # Main thread -> writer, in order: one device event (or None) and the
        # batch's per-request chunks or finished blocks. The writer takes the
        # head batch only once its event is done, so finished blocks follow
        # their chunks.
        self._queued_push_items: deque[
            tuple[
                torch.Event | None,
                Mapping[ReqId, _PushItem],
            ]
        ] = deque()
        # Main thread → writer: cancellations, and req_ids whose lease has
        # expired or whose WRITE has completed. Writer drops them from
        # ``_push_generators`` so an unmatched entry doesn't keep the
        # writer busy-polling forever.
        self._evict_finished_inbox: queue.Queue[str] = queue.Queue()

        # Wake signal from engine main thread (start_load_kv / get_transfer_results).
        # Writer self-polls at _PUSH_WRITER_POLL_INTERVAL_MS while it has
        # active in-flight state; otherwise it blocks until signalled.
        self._push_writer_wake = threading.Event()

        self._push_writer_stop = threading.Event()
        self._push_writer_thread: threading.Thread | None = None

        self._chunk_group_block_sizes = self._get_chunk_group_block_sizes(
            vllm_config, kv_cache_config
        )
        if self._chunk_group_block_sizes:
            logger.info(
                "NIXL chunk-wise push enabled for KV cache groups %s",
                tuple(self._chunk_group_block_sizes),
            )

    def _get_chunk_group_block_sizes(
        self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
    ) -> dict[int, int]:
        """Select groups whose finalized blocks can be pushed chunk by chunk."""
        assert vllm_config.kv_transfer_config is not None
        kv_transfer_config = vllm_config.kv_transfer_config
        if not kv_transfer_config.get_from_extra_config("chunk_wise_push", False):
            return {}

        reason = None
        if kv_transfer_config.kv_buffer_device == "cpu":
            reason = "kv_buffer_device='cpu' is not supported"
        elif vllm_config.parallel_config.prefill_context_parallel_size > 1:
            reason = "prefill context parallelism is not supported"
        if reason is not None:
            logger.warning_once("Disabling NIXL chunk-wise push: %s.", reason)
            return {}

        # Ring buffers overwrite one block in place and must be pushed whole
        # at finish. Compressed states must not straddle a block boundary.
        block_sizes = {
            group_id: group.block_size
            for group_id, group in enumerate(kv_cache_config.transfer_groups)
            if group.role is KVCacheGroupRole.DEFAULT
            and not group.host_resident
            and group.manager_cls is FullAttentionManager
            and all(
                isinstance(spec, AttentionSpec)
                and spec.tokens_per_state >= 1
                and group.block_size % spec.tokens_per_state == 0
                for spec in group.kv_cache_specs.values()
            )
        }
        if not block_sizes:
            logger.warning_once(
                "Disabling NIXL chunk-wise push: "
                "no full-attention (or compressed) KV cache group."
            )
        return block_sizes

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
        with self._sending_transfers_lock:
            self._finished_pushes.clear()
            self._inflight_pushes.clear()
        if self._push_writer_thread is not None and self._push_writer_thread.is_alive():
            # Still inside a NIXL call: its handles are not ours to release yet.
            logger.warning("nixl-push-writer did not stop; leaking its handles")
        else:
            self._push_writer_thread = None
            for push in self._push_generators.values():
                push.close()  # releases whatever WRITEs it still holds
            self._push_generators.clear()
        super().shutdown()

    # --- Engine-main-thread entry point -------------------------------- #

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Pre-process metadata; defer NIXL ops to the writer thread."""
        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            # Replicated-KV PCP: rank 0 pushes. Report this rank's sends as
            # done, as the pull worker does, so the aggregation completes.
            self._replicated_pcp_done_sending.update(metadata.reqs_to_send)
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
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)
        # Aborted P requests: drop their push state. Chunks still waiting for
        # their event are dropped by the writer once the request is released.
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            assert req_id not in self._reqs_to_send
            self._evict_finished_inbox.put(req_id)
        for req_id in metadata.push_cancelled_reqs:
            self._evict_finished_inbox.put(req_id)
        if metadata.reqs_not_processed or metadata.push_cancelled_reqs:
            self._push_writer_wake.set()
        # Rebase scheduler-clock deadlines onto this worker's clock — see the
        # equivalent block in pull_worker.start_load_kv for the rationale.
        now_local = time.perf_counter()
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                if metadata.scheduler_clock:
                    expiration_time = now_local + (
                        expiration_time - metadata.scheduler_clock
                    )
                self._reqs_to_send[req_id] = expiration_time

        # Heartbeats still leave from the main thread (base worker behaviour).
        self._send_heartbeats(metadata)

        # --- P-side: newly finished blocks, behind the request's chunks ---
        # After lease tracking, so the writer can tell a released request.
        if metadata.push_finished_blocks:
            self._queued_push_items.append((None, metadata.push_finished_blocks))
            self._push_writer_wake.set()

        self._step_housekeeping()

    def wait_for_save(self, metadata: NixlConnectorMetadata) -> None:
        """Queue this step's chunks behind one event, recorded after both forwards."""
        if not metadata.push_chunks or not self._chunk_group_block_sizes:
            return
        event = None
        if current_platform.device_type != "cpu":
            event = torch.Event()  # On the device's current stream, the forward's
            event.record()
        self._queued_push_items.append((event, metadata.push_chunks.copy()))
        self._push_writer_wake.set()

    # --- Writer thread ------------------------------------------------- #

    def _push_writer_loop(self) -> None:
        sleep_s = _PUSH_WRITER_POLL_INTERVAL_MS / 1000.0

        while not self._push_writer_stop.is_set():
            try:
                needs_poll = self._push_writer_step()
            except Exception:
                logger.exception("nixl-push-writer error; continuing")
                needs_poll = True
            timeout = sleep_s if needs_poll else None
            self._push_writer_wake.wait(timeout=timeout)
            self._push_writer_wake.clear()

    def _push_writer_step(self) -> bool:
        """Run one writer step; return whether the writer must poll again."""
        chunks: dict[ReqId, list[_PushItem]] = {}
        aborted: set[ReqId] = set()
        while self._queued_push_items:
            event, batch_items = self._queued_push_items[0]
            try:
                if event is not None and not event.query():
                    break  # Blocks must not overtake an unready chunk.
            except Exception:
                logger.exception("Failed to query the chunk-wise push event")
                self._queued_push_items.popleft()
                aborted.update(batch_items)
                continue
            self._queued_push_items.popleft()
            for rid, item in batch_items.items():
                chunks.setdefault(rid, []).append(item)

        for rid, rd in _drain_queue(self._reg_send_inbox):
            self._send_registration_to_p(rid, rd)

        for rid in _drain_queue(self._evict_finished_inbox):
            if rid in self._reqs_to_process:
                # The scheduler is holding this cancelled request's blocks.
                # Let the usual reaper acknowledge them once no WRITE is in
                # flight, instead of giving the push a second terminal path.
                with self._sending_transfers_lock:
                    self._reqs_to_send[rid] = time.perf_counter()
                aborted.add(rid)

        for notifs in self.nixl_wrapper.get_new_notifs().values():
            for notif in notifs:
                if notif.startswith(PUSH_REG_NOTIF_PREFIX):
                    self._handle_push_reg_notif(notif)
                else:
                    self._pending_format_notifs.put(notif)

        needs_poll = False
        for rid in self._push_generators.keys() | chunks.keys() | aborted:
            push_generator = self._push_generators.get(rid)
            if push_generator is None:
                if rid in self._finished_pushes or (
                    rid not in self._reqs_to_process and rid not in self._reqs_to_send
                ):
                    continue  # already reported or released, or never pushed here
                round_items = chunks.get(rid) or []
                transfer_id = round_items[0].transfer_id if round_items else None
                push_generator = self._run_push_for_request(rid, transfer_id)
                next(push_generator)  # Park until the first writer round.
                self._push_generators[rid] = push_generator
            try:
                if rid in aborted:
                    needs_poll |= push_generator.throw(_PushAborted)
                else:
                    needs_poll |= push_generator.send(chunks.get(rid, []))
            except StopIteration:  # reported, or killed by a bug
                self._push_generators.pop(rid, None)
        return needs_poll or bool(self._queued_push_items)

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
        self._pending_d_registrations[transfer_id] = reg_data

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

    # --- Push state machine (writer thread) --------------------------- #

    def _run_push_for_request(
        self, rid: ReqId, transfer_id: TransferId | None
    ) -> _PushGenerator:
        """Push one request: one writer round per resume, state in this frame.

        Each `send()` carries the round's ready items, and the value yielded
        back says whether the request has to be polled again. The writer stops
        a submission by throwing `_PushAborted`. A failed push parks until the
        scheduler has finished or released the request; both then report and end.
        """
        # Source tables and per-group chunk progress. `chunk_block_ids` becomes
        # None for a whole-table WRITE (the community path or preemption fallback).
        written_blocks = [0] * len(self._group_spec_types)
        chunk_block_ids: list[list[int]] | None = [[] for _ in written_blocks]
        final_block_table: BlockIds | None = None  # the scheduler's finished table
        checksums: bytes | None = None
        computed_tokens = prompt_tokens = 0  # prompt tokens P has computed, in total
        ever_scheduled = False  # a second scheduled_new_reqs entry means a restart

        # D's registration and the handshake needed to WRITE to it.
        d_registration: dict[str, Any] | None = None
        handshake_future: Future[Any] | None = None

        # WRITE lifetime and terminal result.
        write_handles: list[TransferHandle] = []
        terminal_notif_sent = False  # riding the request's last WRITE
        succeeded = True  # unless submission or any WRITE fails

        # --- Steps, one writer round each -------------------------------- #
        def sends_whole_table() -> bool:
            """Whether the request goes out in one WRITE, which carries D's
            completion notif itself. Chunk WRITEs never do."""
            return chunk_block_ids is None or not ever_scheduled

        def format_notif() -> bytes:
            assert d_registration is not None
            remote_request_id = d_registration["request_id"]
            notif = f"{remote_request_id}:{self.world_size}".encode()
            if not succeeded:
                return PUSH_FAIL_NOTIF_PREFIX + notif
            if checksums is not None:
                return KV_CHECKSUM_NOTIF_PREFIX + msgspec.msgpack.encode(
                    (remote_request_id, self.world_size, checksums)
                )
            return notif

        def next_blocks_to_write(
            registration: dict[str, Any],
        ) -> tuple[BlockIds, BlockIds]:
            """Blocks to WRITE next: P's local IDs and D's, as registered."""
            remote_groups = self._as_grouped_block_ids(registration["local_block_ids"])
            if sends_whole_table():
                # D's registration already covers the whole table.
                assert final_block_table is not None
                return final_block_table, remote_groups
            if final_block_table is None:
                assert chunk_block_ids is not None
                source_table: BlockIds = chunk_block_ids
                local_ids: list[list[int]] = [[] for _ in remote_groups]
                remote_ids = [[] for _ in remote_groups]
            else:
                # At finish the scheduler's table is authoritative, including
                # for the groups that are not pushed chunk by chunk.
                source_table = final_block_table
                local_ids, remote_ids = list(final_block_table), list(remote_groups)
            for group, block_size in self._chunk_group_block_sizes.items():
                offset = registration["local_block_offsets"][group]
                begin = max(written_blocks[group], offset)
                source_ids = source_table[group]
                end = min(
                    offset + len(remote_groups[group]),
                    cdiv(prompt_tokens, block_size),
                )
                if final_block_table is None and computed_tokens < prompt_tokens:
                    # A chunk only covers the blocks P has fully computed.
                    end = min(end, computed_tokens // block_size)
                assert end <= begin or end <= len(source_ids)
                end = max(begin, end)
                local_ids[group] = source_ids[begin:end]
                # D registered only the uncached suffix; its zero is P's offset.
                remote_ids[group] = remote_groups[group][begin - offset : end - offset]
                written_blocks[group] = end
            return local_ids, remote_ids

        def reap_finished_writes() -> None:
            """Release the finished WRITEs; a failed one ends the push."""
            pending = {rid: write_handles}
            _, failed = self._pop_done_transfers(pending)
            write_handles[:] = pending.get(rid, [])
            if not write_handles:
                with self._sending_transfers_lock:
                    self._inflight_pushes.pop(rid, None)
            if failed:
                raise _PushAborted

        def check_handshake_ready(registration: dict[str, Any]) -> bool:
            nonlocal handshake_future
            if handshake_future is not None:
                if not handshake_future.done():
                    return False
                try:
                    handshake_future.result()
                except Exception as error:
                    self._log_failure(
                        failure_type="push_handshake_failed",
                        req_id=rid,
                        error=error,
                    )
                    raise _PushAborted from error
            handshake_future = self._ensure_handshake(
                registration["decode_engine_id"],
                registration["decode_host"],
                registration["decode_port"],
                registration["decode_tp_size"],
                # A push needs the remote's DCP size to be ours.
                dcp_size=self.dcp_size,
            )
            if handshake_future is None:
                return True
            handshake_future.add_done_callback(lambda _: self._push_writer_wake.set())
            return False

        def submit_ready_items(items: list[_PushItem]) -> bool:
            """Submit what this round unlocked.

            Returns:
                Whether the final block table has been processed.

            Raises:
                _PushAborted: the push cannot be submitted any further.

            """
            nonlocal chunk_block_ids, final_block_table, prompt_tokens
            nonlocal ever_scheduled, computed_tokens, checksums
            nonlocal terminal_notif_sent
            # Reap during submission so preemption-era WRITEs can drain and a
            # failed WRITE stops later chunks.
            reap_finished_writes()
            # A released request may still be waiting for registration or a
            # handshake; _submit_blocks_for_req only guards actual WRITEs.
            if rid not in self._reqs_to_process and rid not in self._reqs_to_send:
                raise _PushAborted
            for item in items:
                if isinstance(item, PushFinishedMeta):
                    final_block_table = item.block_id
                    checksums = item.checksums
                    continue
                if item.just_scheduled:
                    if ever_scheduled:
                        # Preemption may reuse source blocks before old WRITEs
                        # drain, so the old cursor cannot prove D's data is valid.
                        # Discard it and repair every block from the final table.
                        chunk_block_ids, computed_tokens, prompt_tokens = None, 0, 0
                    ever_scheduled = True
                if chunk_block_ids is None:
                    continue  # whole-table mode: nothing to accumulate
                if item.new_block_ids is not None:
                    for group in self._chunk_group_block_sizes:
                        chunk_block_ids[group].extend(item.new_block_ids[group])
                computed_tokens = item.num_computed_tokens
                prompt_tokens = item.num_prompt_tokens

            if d_registration is None:
                return False
            if final_block_table is None and not computed_tokens:
                return False  # nothing WRITE-able yet
            # NIXL handles are unordered: old WRITEs may carry reused source
            # data and must not land after the whole-table repair.
            if sends_whole_table() and write_handles:
                return False
            if not check_handshake_ready(d_registration):
                return False

            local_blocks, remote_blocks = next_blocks_to_write(d_registration)
            computed_tokens = 0  # Idle until the next chunk arrives.
            terminal_notif_sent = any(local_blocks) and sends_whole_table()
            if not any(local_blocks):
                return final_block_table is not None
            notif = format_notif() if terminal_notif_sent else b""
            self._submit_blocks_for_req(
                rid,
                d_registration,
                local_blocks,
                remote_blocks,
                write_handles,
                notif,
            )
            return final_block_table is not None

        try:
            try:
                while True:
                    new_items = yield d_registration is None or bool(write_handles)
                    if d_registration is None and transfer_id is not None:
                        # D may have registered since last round.
                        d_registration = self._pending_d_registrations.pop(
                            transfer_id, None
                        )
                    if submit_ready_items(new_items):
                        break
            except Exception as error:
                succeeded = False
                # E.g., refused by the transfer setup
                if not isinstance(error, _PushAborted):
                    self._log_failure(
                        failure_type="push_write_failed", req_id=rid, error=error
                    )

            # D may reuse its blocks once told, so no WRITE may be in flight by then.
            while write_handles:
                try:
                    yield True
                    reap_finished_writes()
                except _PushAborted:
                    succeeded = False
        finally:
            for handle in write_handles:
                self.nixl_wrapper.release_xfer_handle(handle)
        with self._sending_transfers_lock:
            self._inflight_pushes.pop(rid, None)

        if d_registration is not None and not terminal_notif_sent:
            try:
                self._send_notif(
                    rid, d_registration["decode_engine_id"], format_notif()
                )
            except _PushAborted:
                succeeded = False
        # Reporting frees the source blocks, which the scheduler only allows once
        # it has finished (lease set) or released the request: a push that failed
        # mid-prefill waits for that.
        if not succeeded:
            # A lease means the scheduler has finished the request. Only a
            # request still in prefill has an active entry without a lease.
            while rid in self._reqs_to_process and rid not in self._reqs_to_send:
                # Late chunks and event failures are dropped meanwhile.
                with contextlib.suppress(_PushAborted):
                    yield False
            if rid not in self._reqs_to_process and rid not in self._reqs_to_send:
                return  # Another terminal path already released the request.
        with self._sending_transfers_lock:
            self._finished_pushes.add(rid)

    def _send_notif(self, req_id: str, engine_id: EngineId, notif: bytes):
        """Send D's completion notif to every rank that expects it."""
        with self._handshake_lock:
            agents = dict(self._remote_agents.get(engine_id) or {})
        if not agents:
            raise _PushAborted  # Not handshaked: D cannot be reached.
        # Same notif (and receivers) as the WRITEs of a whole-request push.
        pp_rank = self._single_remote_stage(engine_id).pp_rank
        n_error = 0
        for rank in self._push_write_target_ranks(engine_id):
            try:
                self.nixl_wrapper.send_notif(agents[(pp_rank, rank)], notif_msg=notif)
            except Exception as e:
                self._log_failure(
                    failure_type="push_notif_failed",
                    req_id=req_id,
                    error=e,
                    dst_engine_id=engine_id,
                    remote_rank=rank,
                )
                self.xfer_stats.record_failed_notification()
                n_error += 1
        if n_error:
            raise _PushAborted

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

    def _push_write_target_ranks(self, engine_id: EngineId) -> list[int]:
        """D's TP ranks this rank WRITEs to, each expecting its notif."""
        # Each D rank takes the byte ranges the specs slice for it, so KV that
        # D's ranks replicate (e.g. MLA's latent) reaches every one.
        return sorted(set().union(*self.source_ranks[engine_id]))

    def _submit_blocks_for_req(
        self,
        req_id: str,
        registration: dict[str, Any],
        local_ids: BlockIds,
        remote_ids: BlockIds,
        out_handles: list[TransferHandle],
        notif: bytes = b"",
    ) -> None:
        """Reserve P's blocks and issue WRITEs to the remote TP ranks.

        Each handle is appended to `out_handles` as soon as it is submitted.
        A non-empty `notif` rides each WRITE as D's completion notif.

        Raises:
            _PushAborted: the request was released, its lease expired, or a
                remote rank refused its WRITE.

        """
        assert self.transfer_topo is not None
        engine_id = registration["decode_engine_id"]
        with self._sending_transfers_lock:
            expires = self._reqs_to_send.get(req_id)
            if expires is None and req_id not in self._reqs_to_process:
                logger.warning("Not pushing KV for %s: already released.", req_id)
                raise _PushAborted
            if expires is not None and time.perf_counter() >= expires:
                logger.warning("Not pushing KV for %s: its lease expired.", req_id)
                raise _PushAborted
            self._inflight_pushes[req_id] = engine_id
        # Keep the engine alive while it is actively receiving pushes, mirroring
        # how pull-mode transfers touch _engine_last_active in start_load_kv.
        self._engine_last_active[engine_id] = time.perf_counter()

        stage = self._single_remote_stage(engine_id)
        if not self._groups_match(engine_id):
            raise NotImplementedError(
                "NixlPushConnector does not support different producer and "
                "consumer cache-group layouts"
            )
        # Logical IDs of both sides, expanded to the kernel blocks they span.
        local_physical = self._logical_to_kernel_block_ids(
            self._as_grouped_block_ids(local_ids), self._physical_blocks_per_group
        )
        remote_physical = self._logical_to_kernel_block_ids(
            self._as_grouped_block_ids(remote_ids),
            self._remote_physical_blocks_per_group[engine_id],
        )
        source_ranks = self.source_ranks[engine_id]

        def group_ids(block_ids: BlockIds, rank: int) -> BlockIds:
            return [
                list(group) if rank in source_ranks[g] else []
                for g, group in enumerate(block_ids)
            ]

        for rank in self._push_write_target_ranks(engine_id):
            logger.debug(
                "Remote agent %s available, calling _xfer_blocks on remote rank %s "
                "for req %s",
                engine_id,
                rank,
                req_id,
            )
            self._xfer_blocks(
                remote_rank=rank,
                local_block_ids=group_ids(local_physical, rank),
                remote_block_ids=group_ids(remote_physical, rank),
                request_id=req_id,
                dst_engine_id=engine_id,
                stage=stage,
                out_handles=out_handles,
                notif=notif,
            )

    def _xfer_blocks(
        self,
        remote_rank: int,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        dst_engine_id: str,
        request_id: str,
        stage: _RemoteStage,
        out_handles: list[TransferHandle],
        notif: bytes = b"",
    ) -> None:
        """Post a WRITE and append its handle to `out_handles`.

        A failed submission raises `_PushAborted`. A handle that cannot be
        released is appended as well so the generator can drain it.
        """
        assert self.transfer_topo is not None
        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)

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
        if not notif and not any(local_block_ids):
            # A chunk with nothing for this rank; only the WRITE carrying D's
            # notif must reach every rank.
            return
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
                notif_msg=notif,
            )
            self.nixl_wrapper.transfer(handle)
            out_handles.append(handle)
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Push WRITE submission failed; releasing handle",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            # On the P side this WRITE failure is purely outbound; we don't
            # have a _recving_metadata entry to invalidate, so we just release
            # the handle and end the push.
            if not self._handle_failed_transfer(request_id, handle):
                assert handle is not None
                out_handles.append(handle)
            raise _PushAborted from e

    # --- Notification handling on engine main thread ------------------ #

    def _get_new_notifs(self) -> set[str]:
        """Drain HB / completion notifs forwarded by the writer thread.

        The writer owns `nixl_wrapper.get_new_notifs` for push; PUSH_REG
        notifs are handled there. P learns of finished pushes from its WRITE
        handles, so this never reports finished sends.
        """
        for notif in _drain_queue(self._pending_format_notifs):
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
                # A failed push counts like a completed one: the receive ends
                # once every producer rank has reported.
                if notif.startswith(PUSH_FAIL_NOTIF_PREFIX):
                    msg = msg[len(PUSH_FAIL_NOTIF_PREFIX) :]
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
            if notif.startswith(PUSH_FAIL_NOTIF_PREFIX):
                self._push_failed_recvs.add(req_id)
            expected_notifs = sum(self._push_senders[meta.remote.engine_id].values())
            self.consumer_notification_counts_by_req[req_id] += 1
            if self.consumer_notification_counts_by_req[req_id] < expected_notifs:
                continue
            del self.consumer_notification_counts_by_req[req_id]
            if req_id in self._push_failed_recvs:
                self._push_failed_recvs.discard(req_id)
                self._failed_recv_reqs.put(req_id)
                continue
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
        # A receive may end before every producer has reported; do not retain
        # its failure marker after the base worker has reclaimed its metadata.
        self._push_failed_recvs.intersection_update(self._recving_metadata)
        done_sending = results.finished_sending
        with self._sending_transfers_lock:
            done_pushing, self._finished_pushes = self._finished_pushes, set()
            for req_id in done_pushing:
                if req_id in self._reqs_to_process or req_id in self._reqs_to_send:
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
