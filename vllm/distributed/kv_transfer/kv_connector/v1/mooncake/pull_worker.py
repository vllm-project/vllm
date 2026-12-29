# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-based (READ) Mooncake P2P KV connector worker."""

import asyncio
import contextlib
import time
from collections.abc import Collection, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Final, NamedTuple

import msgspec
import numpy as np
import zmq
import zmq.asyncio

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import control
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.base_worker import (
    MooncakeBaseWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    MooncakeConnectorConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    MooncakeConnectorMetadata,
    PullReqMeta,
    ReqId,
    SendBlockMeta,
    TransferId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    MooncakePullDone,
    MooncakePullDoneAck,
    MooncakePullReading,
    MooncakePullRequest,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    PullMessage,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    TransferOp,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_plan import (
    TransferPlan,
    TransferRequest,
    plan_transfer_descriptors,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Give a clean teardown time to flush its last MooncakePullDone through the ROUTER.
_DONE_LINGER_MS: Final[int] = 1000
# Upper bound on waiting for P's inline DoneAck after FINISH.
_DONE_ACK_TIMEOUT_S: Final[float] = 10.0

# Identifies one reader worker: (engine_id, tp_rank, pp_rank).
ReaderKey = tuple[EngineId, int, int]


class ReadLeases:
    """Which readers hold a transfer's blocks, and until when.

    A refreshed lease means the reader is alive rather than slow.
    """

    def __init__(self) -> None:
        # transfer -> {reader: last time the reader was known to be alive}
        self._held: dict[TransferId, dict[ReaderKey, float]] = {}
        # transfer -> readers that reported the read as finished
        self._reported: dict[TransferId, set[ReaderKey]] = {}

    def __bool__(self) -> bool:
        return bool(self._held or self._reported)

    def hand_out(
        self, transfer_id: TransferId, reader: ReaderKey, now: float | None = None
    ) -> bool:
        """Record that `reader` was given `transfer_id`'s block ids."""
        if reader in self._reported.get(transfer_id, ()) or reader in self._held.get(
            transfer_id, ()
        ):
            return False
        self._held.setdefault(transfer_id, {})[reader] = (
            time.perf_counter() if now is None else now
        )
        return True

    def skip(self, transfer_id: TransferId, reader: ReaderKey) -> bool:
        """Record a reader that legitimately needs no data (e.g. full prefix hit).

        Refuses to overwrite an active read lease so duplicate zero-byte
        requests cannot release blocks still being read.
        """
        if reader in self._held.get(transfer_id, ()):
            return False
        self._reported.setdefault(transfer_id, set()).add(reader)
        return True

    def renew(
        self,
        transfer_id: TransferId,
        reader: ReaderKey,
        timeout: float | None = None,
        now: float | None = None,
    ) -> bool:
        """Extend the lease of a reader that is still reading this transfer."""
        readers = self._held.get(transfer_id)
        if readers is None or reader not in readers:
            return False
        ts = time.perf_counter() if now is None else now
        if timeout is not None and ts - readers[reader] > timeout:
            readers.pop(reader, None)
            return False
        readers[reader] = ts
        return True

    def report(
        self,
        transfer_id: TransferId,
        reader: ReaderKey,
        timeout: float | None = None,
        now: float | None = None,
    ) -> bool:
        """Record that `reader` is done; return whether its lease was still live.

        An unsolicited report from a reader that does not hold an active lease
        is ignored so it cannot prematurely release another reader's blocks.
        """
        readers = self._held.get(transfer_id)
        seen = readers.pop(reader, None) if readers is not None else None
        if seen is None:
            return False
        self._reported.setdefault(transfer_id, set()).add(reader)
        if timeout is not None:
            ts = time.perf_counter() if now is None else now
            if ts - seen > timeout:
                return False
        return True

    def reported(self, transfer_id: TransferId) -> int:
        """How many readers reported this transfer as done."""
        return len(self._reported.get(transfer_id, ()))

    def may_release(
        self, transfer_id: TransferId, timeout: float, now: float | None = None
    ) -> bool:
        """Whether the blocks of this transfer are free to be released."""
        readers = self._held.get(transfer_id)
        if not readers:
            return True
        now = time.perf_counter() if now is None else now
        quiet = [reader for reader, seen in readers.items() if now - seen > timeout]
        for reader in quiet:
            logger.warning(
                "Reader %s did not report the read of %s within %d seconds; "
                "releasing its blocks.",
                reader,
                transfer_id,
                timeout,
            )
            readers.pop(reader)
        return not readers

    def has_holders(self, transfer_id: TransferId) -> bool:
        """Whether any reader still holds an active lease on this transfer."""
        return bool(self._held.get(transfer_id))

    def holders(self, transfer_id: TransferId) -> list[ReaderKey]:
        """Readers that still hold a lease on this transfer."""
        return list(self._held.get(transfer_id, ()))

    def forget(self, transfer_id: TransferId) -> None:
        """Drop every trace of a transfer that no longer needs holding."""
        self._held.pop(transfer_id, None)
        self._reported.pop(transfer_id, None)


class _PeerLayout(NamedTuple):
    """One prefiller's validated layout, reusable across waves and batches."""

    layout_id: int
    plan: TransferPlan
    lease_timeout_s: float | None = None


class MooncakePullConnectorWorker(MooncakeBaseWorker):
    """Worker-side implementation of the pull connector.

    On the prefiller the worker holds KV blocks and hands out its registered
    regions and block ids. On the decoder it reads those blocks into its own
    cache and reports completion, which releases the prefiller's blocks.
    """

    _uses_reader_pool_on_decode: ClassVar[bool] = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
        *,
        connector_config: MooncakeConnectorConfig,
    ):
        if connector_config.layerwise:
            raise ValueError(
                "MooncakePullConnectorWorker does not support "
                "transfer_mode='layerwise'."
            )
        if vllm_config.parallel_config.prefill_context_parallel_size > 1:
            raise ValueError(
                "MooncakePullConnectorWorker does not support PCP "
                "(prefill_context_parallel_size > 1)."
            )
        super().__init__(
            vllm_config, engine_id, kv_cache_config, connector_config=connector_config
        )

        self._pull_message_decoder = msgspec.msgpack.Decoder(PullMessage)
        self._done_ack_decoder = msgspec.msgpack.Decoder(MooncakePullDoneAck)

        # Prefiller side: the leases of the readers that were handed block ids.
        self._leases = ReadLeases()
        # Decoder side: peer worker address -> the layout it reported once.
        self._peer_layouts: dict[str, _PeerLayout] = {}

        if self.is_kv_producer:
            return
        self._reader_executor = ThreadPoolExecutor(
            max_workers=self.worker_config.num_workers,
            thread_name_prefix="vllm-mooncake-reader",
            initializer=self._bind_transfer_thread_device,
        )

    def _invalidate_peer_layouts(self) -> None:
        self._peer_layouts.clear()

    def _shutdown_executors(self) -> None:
        """Wait for in-flight reads before the transfer backend goes away."""
        super()._shutdown_executors()
        reader_executor = getattr(self, "_reader_executor", None)
        if reader_executor is not None:
            reader_executor.shutdown(wait=True)

    ############################################################
    # Prefiller side: hand out blocks and registered regions
    ############################################################

    def _resolve_expected_readers(
        self,
        send_meta: SendBlockMeta,
        expected: int,
        reader_tp_size: int,
        reader_pp_size: int,
    ) -> None:
        if send_meta.need_send and send_meta.need_send != expected:
            raise RuntimeError(
                f"Transfer {send_meta.transfer_id} is read by "
                f"{send_meta.need_send} workers, but the reader topology "
                f"(tp={reader_tp_size}, pp={reader_pp_size}) implies {expected}."
            )
        send_meta.need_send = expected

    def _complete_transfer_if_read_by_all(self, send_meta: SendBlockMeta) -> None:
        if not send_meta.p_req_id or not send_meta.ready.is_set():
            return
        if not send_meta.need_send:
            return
        if self._leases.has_holders(send_meta.transfer_id):
            return
        if self._leases.reported(send_meta.transfer_id) < send_meta.need_send:
            return
        if self.reqs_need_send.get(send_meta.transfer_id) is not send_meta:
            return
        if self._drop_transfer(send_meta.transfer_id) is None:
            return
        self.finished_sending_reqs.add(send_meta.p_req_id)

    def _mark_reader_done(
        self, send_meta: SendBlockMeta, reader_key: ReaderKey
    ) -> bool:
        held = self._leases.report(
            send_meta.transfer_id, reader_key, timeout=self._read_lease_timeout()
        )
        self._complete_transfer_if_read_by_all(send_meta)
        return held

    def _mark_reader_skipped(
        self, send_meta: SendBlockMeta, reader_key: ReaderKey
    ) -> bool:
        if not self._leases.skip(send_meta.transfer_id, reader_key):
            return False
        self._complete_transfer_if_read_by_all(send_meta)
        return True

    def _on_transfer_dropped(self, transfer_id: TransferId) -> None:
        self._leases.forget(transfer_id)

    def _read_lease_timeout(self) -> float:
        return self.worker_config.kv_retention_timeout

    def _can_expire_transfer(self, transfer_id: TransferId) -> bool:
        return self._leases.may_release(transfer_id, self._read_lease_timeout())

    async def record_send_reqs(self, metadata: MooncakeConnectorMetadata) -> None:
        await super().record_send_reqs(metadata)
        for send_meta in list(self.reqs_need_send.values()):
            self._complete_transfer_if_read_by_all(send_meta)

    async def _handle_control_message(
        self, identity: bytes, metadata_bytes: bytes, sock: zmq.asyncio.Socket
    ) -> bool:
        if await super()._handle_control_message(identity, metadata_bytes, sock):
            return True
        try:
            message = self._pull_message_decoder.decode(metadata_bytes)
        except msgspec.DecodeError:
            return False
        if isinstance(message, MooncakePullReading):
            self._handle_read_lease(message)
            return True
        if isinstance(message, MooncakePullDone):
            await self._handle_read_done(identity, sock, message)
            return True
        return False

    async def _handle_side_channel_message(
        self, identity: bytes, metadata_bytes: bytes, sock: zmq.asyncio.Socket
    ) -> None:
        try:
            message = self._pull_message_decoder.decode(metadata_bytes)
        except msgspec.DecodeError as e:
            raise RuntimeError(
                "The peer sent a message that is not a Mooncake pull message, "
                "so the push and pull connectors are mixed on this P/D pair: "
                f"{e}"
            ) from e
        if not isinstance(message, MooncakePullRequest):
            raise RuntimeError(
                "Only pull requests may reach a sender worker; the listener "
                f"handles lease traffic. Got {type(message).__name__}."
            )
        await self._handle_pull_request(identity, sock, message)

    async def _wait_for_blocks(
        self, d_req_id: ReqId, send_meta: SendBlockMeta
    ) -> tuple[ReqId, SendBlockMeta]:
        # _drop_transfer(abort=True) sets both `aborted` and `ready`, so
        # awaiting `ready` wakes on both normal completion and abort.
        await send_meta.ready.wait()
        return d_req_id, send_meta

    def _admit_pull_transfer(
        self, send_meta: SendBlockMeta, reader_key: ReaderKey
    ) -> tuple[list[list[int]] | None, str | None]:
        if (
            send_meta.aborted.is_set()
            or self.reqs_need_send.get(send_meta.transfer_id) is not send_meta
        ):
            return (
                None,
                "The prefiller released this request before handing out its blocks.",
            )
        if not self._leases.hand_out(send_meta.transfer_id, reader_key):
            return None, "This reader already holds or reported the transfer."
        return send_meta.local_block_ids, None

    def _collect_admitted_entry(
        self,
        d_req_id: ReqId,
        send_meta: SendBlockMeta,
        reader_key: ReaderKey,
        resolved: dict[ReqId, tuple[TransferId, list[list[int]]]],
        kv_checksums: dict[ReqId, bytes],
        err_reqs: list[ReqId],
        err_msg: str | None,
    ) -> str | None:
        block_ids, admit_err = self._admit_pull_transfer(send_meta, reader_key)
        if admit_err is not None:
            err_reqs.append(d_req_id)
            return err_msg or admit_err
        assert block_ids is not None
        resolved[d_req_id] = (send_meta.transfer_id, block_ids)
        if send_meta.kv_checksums is not None:
            kv_checksums[d_req_id] = send_meta.kv_checksums
        return err_msg

    async def _handle_pull_request(
        self,
        identity: bytes,
        sock: zmq.asyncio.Socket,
        request: MooncakePullRequest,
    ) -> None:
        reader_key: ReaderKey = (request.engine_id, request.tp_rank, request.pp_rank)

        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(request.tp_size)
        if request.tp_rank not in remote_tp_ranks:
            msg = (
                f"This D tp_rank {request.tp_rank} is not paired with P tp_rank "
                f"{self.tp_rank}; expected one of {remote_tp_ranks}."
            )
            logger.error(msg)
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR, err_msg=msg
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return

        expected_readers = self._expected_peer_workers(remote_tp_ranks, request.pp_size)
        resolved: dict[ReqId, tuple[TransferId, list[list[int]]]] = {}
        kv_checksums: dict[ReqId, bytes] = {}
        err_reqs: list[ReqId] = []
        err_msg: str | None = None
        waiters: dict[asyncio.Task, tuple[ReqId, SendBlockMeta]] = {}

        try:
            for d_req_id, (transfer_id, needs_data) in request.reqs.items():
                send_meta = self.reqs_need_send.get(transfer_id)
                if send_meta is None:
                    if transfer_id in self._expired_transfer_ids:
                        logger.warning(
                            "Request %s was pulled after its KV expired on P side.",
                            d_req_id,
                        )
                        err_reqs.append(d_req_id)
                        err_msg = (
                            err_msg
                            or "The prefiller released this request before handing "
                            "out its blocks."
                        )
                        continue
                    send_meta = self._make_send_placeholder(transfer_id)
                    self.reqs_need_send[transfer_id] = send_meta
                self._resolve_expected_readers(
                    send_meta, expected_readers, request.tp_size, request.pp_size
                )

                if not needs_data:
                    if not self._mark_reader_skipped(send_meta, reader_key):
                        err_reqs.append(d_req_id)
                        err_msg = (
                            err_msg
                            or "This reader already holds a lease on this transfer."
                        )
                        continue
                    resolved[d_req_id] = (transfer_id, [])
                    continue
                if send_meta.ready.is_set() or send_meta.aborted.is_set():
                    err_msg = self._collect_admitted_entry(
                        d_req_id,
                        send_meta,
                        reader_key,
                        resolved,
                        kv_checksums,
                        err_reqs,
                        err_msg,
                    )
                    continue
                waiters[
                    asyncio.create_task(self._wait_for_blocks(d_req_id, send_meta))
                ] = (d_req_id, send_meta)

            include_regions = request.want_regions
            while True:
                status = (
                    MooncakeXferResponseStatus.FINISH
                    if not waiters
                    else MooncakeXferResponseStatus.CONTINUE
                )
                response = MooncakeXferResponse(
                    status=status,
                    layout_id=self._kv_layout_id,
                    metadata=self._build_xfer_metadata(
                        resolved,
                        include_regions=include_regions,
                        read_lease_timeout_s=(
                            self._read_lease_timeout() if include_regions else None
                        ),
                    ),
                    err_reqs=err_reqs or None,
                    err_msg=err_msg,
                    kv_checksums=kv_checksums or None,
                )
                await sock.send_multipart((identity, self._encoder.encode(response)))

                include_regions = False
                resolved = {}
                kv_checksums = {}
                err_reqs = []
                err_msg = None
                if not waiters:
                    break

                done, _ = await asyncio.wait(
                    waiters,
                    timeout=self.worker_config.abort_request_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    err_reqs.extend(d_req_id for d_req_id, _ in waiters.values())
                    err_msg = err_msg or "Timeout waiting for P side ready."
                    for task in waiters:
                        _, send_meta = waiters[task]
                        if send_meta.p_req_id == "" and not self._leases.holders(
                            send_meta.transfer_id
                        ):
                            self._drop_transfer(send_meta.transfer_id, abort=True)
                        else:
                            self._mark_reader_skipped(send_meta, reader_key)
                        task.cancel()
                    waiters.clear()
                    continue

                for task in done:
                    d_req_id, send_meta = waiters.pop(task)
                    err_msg = self._collect_admitted_entry(
                        d_req_id,
                        send_meta,
                        reader_key,
                        resolved,
                        kv_checksums,
                        err_reqs,
                        err_msg,
                    )
        finally:
            for task in waiters:
                task.cancel()

    def _handle_read_lease(self, message: MooncakePullReading) -> None:
        reader_key: ReaderKey = (message.engine_id, message.tp_rank, message.pp_rank)
        timeout = self._read_lease_timeout()
        for transfer_id in message.transfer_ids:
            self._leases.renew(transfer_id, reader_key, timeout=timeout)

    async def _handle_read_done(
        self,
        identity: bytes,
        sock: zmq.asyncio.Socket,
        message: MooncakePullDone,
    ) -> None:
        reader_key: ReaderKey = (message.engine_id, message.tp_rank, message.pp_rank)
        expired: list[TransferId] = []
        for transfer_id in message.transfer_ids:
            send_meta = self.reqs_need_send.get(transfer_id)
            if send_meta is None or not self._mark_reader_done(send_meta, reader_key):
                expired.append(transfer_id)
        ack = MooncakePullDoneAck(
            transfer_ids=message.transfer_ids,
            expired_ids=expired or None,
        )
        await sock.send_multipart((identity, self._encoder.encode(ack)))

    ############################################################
    # Decoder side: read the peer's blocks
    ############################################################

    async def receive_kv_from_single_worker(
        self,
        worker_addr: str,
        pull_metas: dict[ReqId, PullReqMeta],
    ) -> None:
        work = asyncio.create_task(self._read_from_peer(worker_addr, pull_metas))
        deferred = False
        try:
            await asyncio.shield(work)
        except asyncio.CancelledError:
            self._fail_requests(pull_metas, set(pull_metas), "read cancelled")
            work.add_done_callback(partial(self._settle_deferred, pull_metas))
            deferred = True
            raise
        finally:
            if not deferred:
                self._settle_batch(pull_metas)

    def _settle_deferred(
        self, pull_metas: dict[ReqId, PullReqMeta], task: asyncio.Task
    ) -> None:
        if not task.cancelled():
            task.exception()
        self._settle_batch(pull_metas)

    def _settle_batch(self, pull_metas: dict[ReqId, PullReqMeta]) -> None:
        for pull_meta in pull_metas.values():
            self._finish_reader_task(pull_meta)

    async def _execute_read_wave(
        self,
        loop: asyncio.AbstractEventLoop,
        sock: zmq.asyncio.Socket,
        meta: MooncakeXferMetadata,
        layout: _PeerLayout,
        pull_metas: dict[ReqId, PullReqMeta],
        resolved: dict[ReqId, tuple[TransferId, list[list[int]]]],
        active: set[TransferId],
        done_sent: set[TransferId],
        awaiting_ack: dict[TransferId, set[ReqId]],
    ) -> None:
        wave_reqs = {
            req_id: transfer_id for req_id, (transfer_id, _) in resolved.items()
        }
        try:
            local_ptrs, remote_ptrs, lengths, err_reqs, err_msg = self._plan_reads(
                pull_metas, resolved, layout.plan
            )
            if err_reqs:
                self._fail_requests(
                    pull_metas, err_reqs, err_msg or "read planning failed"
                )
            if len(local_ptrs):
                read_err = await loop.run_in_executor(
                    self._reader_executor,
                    partial(
                        self._transfer_blocks,
                        TransferOp.READ,
                        f"{meta.remote_hostname}:{meta.remote_port}",
                        local_ptrs,
                        remote_ptrs,
                        lengths,
                    ),
                )
                if read_err is not None:
                    self._fail_requests(pull_metas, list(wave_reqs), read_err)
        except asyncio.CancelledError:
            active.clear()
            raise
        except Exception as e:
            self._fail_requests(pull_metas, list(wave_reqs), f"read failed: {e}")

        active.difference_update(wave_reqs.values())
        unconfirmed = {
            req_id: transfer_id
            for req_id, transfer_id in wave_reqs.items()
            if not pull_metas[req_id].failed
        }
        try:
            await self._report_done(sock, wave_reqs.values(), done_sent)
        except Exception as e:
            self._fail_requests(
                pull_metas, list(unconfirmed), f"failed to confirm read lease: {e}"
            )
        else:
            for req_id, transfer_id in unconfirmed.items():
                awaiting_ack.setdefault(transfer_id, set()).add(req_id)

    async def _read_from_peer(
        self,
        worker_addr: str,
        pull_metas: dict[ReqId, PullReqMeta],
    ) -> None:
        req_ids = set(pull_metas)
        needs_data = {
            req_id: any(self._filter_host_block_ids(pull_meta.local_block_ids))
            for req_id, pull_meta in pull_metas.items()
        }
        full_hits = {req_id for req_id, needs in needs_data.items() if not needs}
        answered_reqs = set(full_hits)
        done_sent: set[TransferId] = set()
        active: set[TransferId] = {
            pull_meta.transfer_id
            for req_id, pull_meta in pull_metas.items()
            if needs_data[req_id]
        }
        layout = self._peer_layouts.get(worker_addr)
        request = MooncakePullRequest(
            engine_id=self.engine_id,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
            reqs={
                req_id: (pull_meta.transfer_id, needs_data[req_id])
                for req_id, pull_meta in pull_metas.items()
            },
            want_regions=layout is None,
        )
        logger.debug(
            "Reading kv_caches for %s from producer worker %s", req_ids, worker_addr
        )

        read_over = asyncio.Event()
        lease_task: asyncio.Task | None = None
        lease_timeout = self._read_lease_timeout()
        awaiting_ack: dict[TransferId, set[ReqId]] = {}
        ack_deadline: float | None = None
        peer_lost = False
        loop = asyncio.get_running_loop()

        def unfinished() -> list[TransferId]:
            return [
                pull_meta.transfer_id
                for req_id, pull_meta in pull_metas.items()
                if needs_data.get(req_id, False)
                and pull_meta.transfer_id not in done_sent
            ]

        def unsettled_reqs() -> set[ReqId]:
            unsettled = req_ids - answered_reqs
            for reqs in awaiting_ack.values():
                unsettled.update(reqs)
            return unsettled

        try:
            with (
                control.make_zmq_socket(
                    self.async_zmq_ctx,
                    worker_addr,
                    zmq.DEALER,
                    bind=False,
                    linger=0,
                    heartbeat_ivl_ms=control._PULL_HEARTBEAT_IVL_MS,
                    heartbeat_timeout_ms=control._PULL_HEARTBEAT_TIMEOUT_MS,
                ) as sock,
                control._lost_peer_monitor(sock) as monitor,
            ):
                sock.setsockopt(
                    zmq.RCVTIMEO, (self.worker_config.abort_request_timeout + 60) * 1000
                )
                await sock.send(self._encoder.encode(request))
                try:
                    while True:
                        if ack_deadline is not None:
                            try:
                                remaining = ack_deadline - time.monotonic()
                                if remaining <= 0:
                                    raise TimeoutError
                                ret_msg = await asyncio.wait_for(
                                    control._recv_unless_lost(sock, monitor),
                                    timeout=remaining,
                                )
                            except TimeoutError:
                                self._fail_requests(
                                    pull_metas,
                                    unsettled_reqs(),
                                    "timed out waiting for lease confirmation",
                                )
                                break
                        else:
                            ret_msg = await control._recv_unless_lost(sock, monitor)
                        if ret_msg is None:
                            peer_lost = True
                            raise control._PeerLostError(
                                f"lost connection to prefill worker {worker_addr}"
                            )
                        reply = self._decode_pull_reply(ret_msg)
                        if isinstance(reply, MooncakePullDoneAck):
                            self._apply_done_ack(reply, awaiting_ack, pull_metas)
                            if ack_deadline is not None and not awaiting_ack:
                                break
                            continue
                        response = reply
                        if response.status == MooncakeXferResponseStatus.ERROR:
                            self._fail_requests(
                                pull_metas,
                                unsettled_reqs(),
                                response.err_msg or "transfer error",
                            )
                            await self._report_done(sock, unfinished(), done_sent)
                            return
                        meta = response.metadata
                        if meta is None:
                            layout_err: str | None = (
                                f"producer worker {worker_addr} answered without "
                                "its KV layout"
                            )
                        else:
                            layout, layout_err = self._resolve_peer_layout(
                                worker_addr, meta, layout
                            )
                        if layout_err is not None:
                            self._fail_requests(
                                pull_metas, unsettled_reqs(), layout_err
                            )
                            await self._report_done(sock, unfinished(), done_sent)
                            return
                        assert meta is not None and layout is not None
                        if layout.lease_timeout_s is not None:
                            lease_timeout = min(lease_timeout, layout.lease_timeout_s)
                        if active and lease_task is None:
                            lease_task = asyncio.create_task(
                                self._hold_read_lease(
                                    sock, worker_addr, active, read_over, lease_timeout
                                )
                            )
                        if response.err_reqs:
                            answered_reqs.update(response.err_reqs)
                            active.difference_update(
                                pull_metas[req_id].transfer_id
                                for req_id in response.err_reqs
                                if req_id in pull_metas
                            )
                            self._fail_requests(
                                pull_metas,
                                response.err_reqs,
                                response.err_msg or "unknown error",
                            )
                        resolved = {
                            req_id: entry
                            for req_id, entry in meta.req_blocks.items()
                            if needs_data.get(req_id, False)
                        }
                        answered_reqs.update(meta.req_blocks)
                        if response.kv_checksums:
                            for req_id, checksums in response.kv_checksums.items():
                                if req_id in resolved:
                                    self._received_kv_checksums.put((req_id, checksums))
                        if resolved:
                            await self._execute_read_wave(
                                loop,
                                sock,
                                meta,
                                layout,
                                pull_metas,
                                resolved,
                                active,
                                done_sent,
                                awaiting_ack,
                            )
                        if response.status == MooncakeXferResponseStatus.FINISH:
                            missing = req_ids - answered_reqs
                            if missing:
                                self._fail_requests(
                                    pull_metas,
                                    missing,
                                    "prefiller finished without resolving request",
                                )
                            if not awaiting_ack:
                                break
                            if ack_deadline is None:
                                ack_deadline = time.monotonic() + min(
                                    max(lease_timeout, 1.0), _DONE_ACK_TIMEOUT_S
                                )
                except Exception as e:
                    if not isinstance(
                        e, (control._PeerLostError, zmq.ContextTerminated)
                    ):
                        with contextlib.suppress(Exception):
                            await self._report_done(sock, unfinished(), done_sent)
                    raise
                finally:
                    read_over.set()
                    if lease_task is not None:
                        await asyncio.gather(lease_task, return_exceptions=True)
                    if not peer_lost and done_sent:
                        with contextlib.suppress(zmq.ZMQError):
                            sock.setsockopt(zmq.LINGER, _DONE_LINGER_MS)
        except control._PeerLostError as e:
            if layout is not None and self._peer_layouts.get(worker_addr) is layout:
                self._peer_layouts.pop(worker_addr, None)
            self._peer_directory.forget_peer(worker_addr)
            self._fail_requests(pull_metas, unsettled_reqs(), str(e))
        except msgspec.DecodeError as e:
            self._fail_requests(
                pull_metas,
                unsettled_reqs(),
                f"undecodable response from {worker_addr}: {e}. The peer may run "
                "another Mooncake connector mode than this decoder.",
            )
        except zmq.ContextTerminated:
            logger.debug("ZMQ context terminated, exiting Mooncake receiver thread.")
            self._fail_requests(pull_metas, unsettled_reqs(), "ZMQ context terminated")
        except Exception as e:
            self._fail_requests(pull_metas, unsettled_reqs(), f"pull failed: {e}")

    def _decode_pull_reply(
        self, payload: bytes
    ) -> MooncakeXferResponse | MooncakePullDoneAck:
        try:
            return self._xfer_resp_decoder.decode(payload)
        except msgspec.ValidationError:
            return self._done_ack_decoder.decode(payload)

    def _apply_done_ack(
        self,
        ack: MooncakePullDoneAck,
        awaiting_ack: dict[TransferId, set[ReqId]],
        pull_metas: dict[ReqId, PullReqMeta],
    ) -> None:
        expired = set(ack.expired_ids or ())
        for transfer_id in ack.transfer_ids:
            reqs = awaiting_ack.pop(transfer_id, ())
            if reqs and transfer_id in expired:
                self._fail_requests(
                    pull_metas,
                    reqs,
                    "read lease expired on prefiller before read finished",
                )

    def _resolve_peer_layout(
        self,
        worker_addr: str,
        meta: MooncakeXferMetadata,
        layout: _PeerLayout | None,
    ) -> tuple[_PeerLayout | None, str | None]:
        layout = layout or self._peer_layouts.get(worker_addr)
        if layout is None:
            if not meta.regions:
                return (
                    None,
                    (
                        f"producer worker {worker_addr} did not send its KV "
                        "layout, so its blocks cannot be addressed"
                    ),
                )
            try:
                plan = self._prepare_pull_plan(meta)
            except (ValueError, RuntimeError, OverflowError) as exc:
                return None, str(exc)
            layout = _PeerLayout(
                meta.layout_id,
                plan,
                meta.read_lease_timeout_s,
            )
            # layout_id == 0 means the peer sends its layout on every pull.
            if meta.layout_id:
                self._peer_layouts[worker_addr] = layout
        elif layout.layout_id != meta.layout_id:
            if self._peer_layouts.get(worker_addr) is layout:
                self._peer_layouts.pop(worker_addr, None)
            return (
                None,
                (
                    f"producer worker {worker_addr} changed its KV layout "
                    f"({layout.layout_id} -> {meta.layout_id}); it restarted and "
                    "the KV of this request must be recomputed"
                ),
            )
        return layout, None

    async def _report_done(
        self,
        sock: zmq.asyncio.Socket,
        transfer_ids: Iterable[TransferId],
        done_sent: set[TransferId],
    ) -> None:
        fresh = list(
            dict.fromkeys(
                transfer_id
                for transfer_id in transfer_ids
                if transfer_id not in done_sent
            )
        )
        if not fresh:
            return
        done = MooncakePullDone(
            engine_id=self.engine_id,
            tp_rank=self.tp_rank,
            pp_rank=self.pp_rank,
            transfer_ids=fresh,
        )
        await sock.send(self._encoder.encode(done))
        done_sent.update(fresh)

    def _fail_requests(
        self,
        pull_metas: dict[ReqId, PullReqMeta],
        req_ids: Collection[ReqId],
        reason: str,
    ) -> None:
        failed: list[ReqId] = []
        for req_id in req_ids:
            pull_meta = pull_metas.get(req_id)
            if pull_meta is None or pull_meta.failed:
                continue
            pull_meta.failed = True
            failed.append(req_id)
            self.xfer_stats.record_failed_recv()
        if failed:
            logger.error("pulling kv_caches for %s failed: %s", failed, reason)

    def _finish_reader_task(self, pull_meta: PullReqMeta) -> None:
        pull_meta.pull_tasks_count -= 1
        if pull_meta.pull_tasks_count > 0:
            return
        if not any(pull_meta.local_block_ids):
            return
        if pull_meta.failed:
            if self._is_hma_required:
                self._failed_recv_reqs.put(pull_meta.d_req_id)
            else:
                self._invalid_block_ids.put(
                    {block for group in pull_meta.local_block_ids for block in group}
                )
        self.finished_recving_reqs.add(pull_meta.d_req_id)

    def _plan_reads(
        self,
        pull_metas: dict[ReqId, PullReqMeta],
        resolved: dict[ReqId, tuple[TransferId, list[list[int]]]],
        plan: TransferPlan,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[ReqId], str | None]:
        requests = [
            TransferRequest(
                key=d_req_id,
                src_block_ids=producer_block_ids,
                dst_block_ids=self._filter_host_block_ids(
                    pull_metas[d_req_id].local_block_ids
                ),
            )
            for d_req_id, (_, producer_block_ids) in resolved.items()
            if d_req_id in pull_metas
        ]
        remote_ptrs, local_ptrs, lengths, err_reqs, err_msg = plan_transfer_descriptors(
            requests, plan
        )
        return local_ptrs, remote_ptrs, lengths, err_reqs, err_msg

    async def _hold_read_lease(
        self,
        sock: zmq.asyncio.Socket,
        worker_addr: str,
        active_transfers: set[TransferId],
        read_over: asyncio.Event,
        lease_timeout_s: float,
    ) -> None:
        interval = min(max(lease_timeout_s / 3, 0.05), lease_timeout_s / 2)
        try:
            while not read_over.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(read_over.wait(), interval)
                if read_over.is_set():
                    return
                if not active_transfers:
                    continue
                payload = self._encoder.encode(
                    MooncakePullReading(
                        engine_id=self.engine_id,
                        tp_rank=self.tp_rank,
                        pp_rank=self.pp_rank,
                        transfer_ids=sorted(active_transfers),
                    )
                )
                await sock.send(payload)
        except Exception as e:
            logger.warning("Stopped renewing the read leases of %s: %s", worker_addr, e)
