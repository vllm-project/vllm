# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push-based (WRITE) Mooncake P2P KV connector worker."""

import asyncio
import time
from collections import OrderedDict
from collections.abc import Collection
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Final, cast

import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio
from numpy.typing import NDArray

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import control
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.base_worker import (
    MooncakeBaseWorker,
    _drain,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    MooncakeConnectorConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.layerwise import (
    LayerTransfer,
    LayerwiseWriteEngine,
    RequestState,
    SendResult,
    SendTask,
    _BlockSlice,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    MooncakeConnectorMetadata,
    PeerKey,
    PullReqMeta,
    ReqId,
    SendBlockMeta,
    TransferId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    TransferOp,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_plan import (
    TransferLayout,
    TransferPlan,
    TransferRequest,
    plan_transfer_descriptors,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews

logger = init_logger(__name__)

# Decode restarts mint new layout ids, so stale peer layouts pile up. Evicting
# one only costs that peer a LAYOUT_MISS and one layout resend.
_MAX_PEER_LAYOUTS: Final[int] = 1024


class MooncakeConnectorWorker(MooncakeBaseWorker):
    """Push-based (WRITE) Mooncake worker, optionally composing layerwise."""

    _layerwise_engine: LayerwiseWriteEngine | None = None

    @property
    def _use_periodic_send_expiry(self) -> bool:
        return self._layerwise_engine is None

    @property
    def _select_all_remote_pp_stages(self) -> bool:
        return self._layerwise_engine is not None

    def _listener_policy(self) -> control.ListenerPolicy:
        if self._layerwise_engine is not None:
            return control.ListenerPolicy(
                close_socket_before_cancel=True, reraise_errors=True
            )
        return control.ListenerPolicy()

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
        *,
        connector_config: MooncakeConnectorConfig,
    ):
        super().__init__(
            vllm_config,
            engine_id,
            kv_cache_config,
            connector_config=connector_config,
        )
        self._plans_by_peer: OrderedDict[tuple, TransferPlan] = OrderedDict()
        # Decode side: worker addresses that echoed the current layout_id.
        self._acked_layout_peers: set[str] = set()
        # Non-sending PCP replicas track armed sends to report completion on
        # commit or cancel without touching sender_loop.
        self._pcp_armed_reqs: dict[TransferId, ReqId] = {}
        self._xfer_meta_decoder = msgspec.msgpack.Decoder(MooncakeXferMetadata)

        if not self.is_kv_consumer:
            self._sender_transfer_semaphore = asyncio.Semaphore(
                cast(int, self.worker_config.num_workers)
            )
            if not connector_config.layerwise:
                self._event_executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="vllm-mooncake-kv-ready",
                    initializer=self._bind_transfer_thread_device,
                )

        if connector_config.layerwise:
            self._layerwise_engine = LayerwiseWriteEngine(
                self._kv_layout,
                connector_config=connector_config,
                worker_config=self.worker_config,
                is_producer=self.is_kv_producer,
                logical_block_size=vllm_config.cache_config.block_size,
                host=self,
            )

    # LayerwiseHost protocol methods.
    def handshake_target_ranks(self, remote_tp_size: int) -> Collection[int]:
        return self.transfer_topo.handshake_target_ranks(remote_tp_size)

    def encode_response(self, response: MooncakeXferResponse) -> bytes:
        return self._encoder.encode(response)

    def max_peer_layouts(self) -> int:
        return _MAX_PEER_LAYOUTS

    def record_kv_expired(self) -> None:
        self.xfer_stats.record_kv_expired_req()

    def mark_finished_sending(self, req_id: ReqId) -> None:
        self.finished_sending_reqs.add(req_id)

    def _require_layerwise_engine(self) -> LayerwiseWriteEngine:
        engine = self._layerwise_engine
        assert engine is not None, "Layerwise engine is only active in layerwise mode"
        return engine

    # Minimal compatibility accessors used by layerwise unit tests.
    @property
    def logical_block_size(self) -> int:
        return self._require_layerwise_engine().logical_block_size

    @property
    def requests_to_send(self) -> dict[str, RequestState]:
        return self._require_layerwise_engine().requests_to_send

    @property
    def cached_block_slices(self) -> dict[tuple, _BlockSlice | None]:
        return self._require_layerwise_engine().cached_block_slices

    @property
    def _pending_sends(
        self,
    ) -> list[tuple[tuple[SendTask, ...], Future[SendResult]]]:
        return self._require_layerwise_engine().pending_sends

    def _shutdown_executors(self) -> None:
        super()._shutdown_executors()
        event_executor = getattr(self, "_event_executor", None)
        if event_executor is not None:
            event_executor.shutdown(wait=False)

    def _invalidate_peer_layouts(self) -> None:
        self._plans_by_peer.clear()
        self._acked_layout_peers.clear()

    def _prepare_kv_layout(self, candidate_layout: TransferLayout) -> Any:
        if self._layerwise_engine is not None:
            return self._layerwise_engine.prepare_layout(candidate_layout)
        return None

    def _commit_kv_layout(self, prepared: Any) -> None:
        if self._layerwise_engine is not None and prepared is not None:
            self._layerwise_engine.commit_layout(prepared)

    def _rollback_kv_layout(self) -> None:
        if self._layerwise_engine is not None:
            self._layerwise_engine.rollback_layout()

    def register_kv_caches(self, kv_caches: "KVCacheViews") -> None:
        if self._layerwise_engine is not None and self._kv_layout_id:
            raise RuntimeError(
                "Mooncake layerwise does not support replacing KV storage"
            )
        super().register_kv_caches(kv_caches)

    def _apply_lease_renewal(
        self, transfer_ids: list[TransferId], lease_extension_s: float
    ) -> None:
        if self._layerwise_engine is not None:
            self._layerwise_engine.queue_lease_renewals(transfer_ids, lease_extension_s)
            return
        super()._apply_lease_renewal(transfer_ids, lease_extension_s)

    async def _handle_side_channel_message(
        self,
        identity: bytes,
        metadata_bytes: bytes,
        sock: zmq.asyncio.Socket,
    ) -> None:
        metadata = self._xfer_meta_decoder.decode(metadata_bytes)
        await self.send_kv_to_decode(identity, sock, metadata)

    def _resolve_send_plan(
        self, meta: MooncakeXferMetadata, remote_tp_ranks: list[int]
    ) -> tuple[TransferPlan | None, MooncakeXferResponse | None]:
        """Validate peer pairing and resolve (or build) the cached TransferPlan."""
        if meta.remote_tp_rank not in remote_tp_ranks:
            msg = (
                "This D tp_rank "
                f"{meta.remote_tp_rank} is not paired with P tp_rank "
                f"{self.tp_rank}; expected one of {remote_tp_ranks}."
            )
            logger.error(msg)
            return None, MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR, err_msg=msg
            )
        if meta.layout_id and not meta.regions:
            stored = self._lookup_peer_plan(meta)
            if stored is None:
                return None, MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.LAYOUT_MISS,
                    err_msg=(
                        f"Mooncake KV layout {meta.layout_id:#x} from "
                        f"{meta.remote_hostname}:{meta.remote_port} is not cached."
                    ),
                )
            return stored, None
        try:
            return self._prepare_push_plan(meta), None
        except (ValueError, RuntimeError, OverflowError) as exc:
            return None, MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR, err_msg=str(exc)
            )

    def _claim_peer(
        self,
        send_meta: SendBlockMeta,
        meta: MooncakeXferMetadata,
        remote_tp_ranks: list[int],
        peer: PeerKey,
    ) -> bool:
        if not send_meta.need_send:
            self.resolve_need_send(
                send_meta, remote_tp_ranks, meta.remote_pp_size, meta.remote_pcp_size
            )
        if (
            peer in send_meta.claimed_peers
            or send_meta.sent + send_meta.sending >= send_meta.need_send
        ):
            return False
        send_meta.claimed_peers.add(peer)
        return True

    def _register_pending_sends(
        self, meta: MooncakeXferMetadata, remote_tp_ranks: list[int], peer: PeerKey
    ) -> tuple[dict[ReqId, SendBlockMeta], MooncakeXferResponse | None]:
        """Only data pulls wait for ready. P may never see a rejected request."""
        pending: dict[ReqId, SendBlockMeta] = {}
        expired: list[ReqId] = []
        released: list[ReqId] = []
        checksums: dict[ReqId, bytes] = {}
        for d_req_id, (transfer_id, blocks) in meta.req_blocks.items():
            send_meta = self.reqs_need_send.get(transfer_id)
            if send_meta is None and transfer_id not in self._expired_transfer_ids:
                send_meta = self._make_send_placeholder(transfer_id)
                self.reqs_need_send[transfer_id] = send_meta
            if any(blocks):
                if send_meta is None:
                    expired.append(d_req_id)
                else:
                    pending[d_req_id] = send_meta
                continue

            if send_meta is not None:
                if not send_meta.p_req_id:
                    send_meta.expire_time = min(
                        send_meta.expire_time,
                        time.perf_counter() + self.worker_config.abort_request_timeout,
                    )
                if self._claim_peer(send_meta, meta, remote_tp_ranks, peer):
                    send_meta.sent += 1
                self._finish_send_if_ready(send_meta)
                if send_meta.kv_checksums is not None:
                    checksums[d_req_id] = send_meta.kv_checksums
            logger.debug(
                "Acknowledging release-only pull for %s (transfer_id=%s, p_req_id=%s).",
                d_req_id,
                transfer_id,
                send_meta.p_req_id if send_meta is not None else "unregistered",
            )
            released.append(d_req_id)

        if not released and not expired:
            return pending, None
        if expired:
            logger.warning(
                "Requests %s were pulled after their KV expired on P side.",
                [(req_id, meta.req_blocks[req_id][0]) for req_id in expired],
            )
        return pending, MooncakeXferResponse(
            status=MooncakeXferResponseStatus.CONTINUE
            if pending
            else MooncakeXferResponseStatus.FINISH,
            ok_reqs=released or None,
            err_reqs=expired or None,
            err_msg="KV expired on P side before the pull." if expired else None,
            layout_id=meta.layout_id,
            kv_checksums=checksums or None,
        )

    def _admit_ready_wave(
        self,
        done_reqs: list[tuple[ReqId, SendBlockMeta]],
        meta: MooncakeXferMetadata,
        remote_tp_ranks: list[int],
        peer: PeerKey,
    ) -> tuple[list[tuple[ReqId, SendBlockMeta]], list[ReqId], str | None]:
        """Claim ready transfers under the semaphore, rejecting stale/duplicate ones."""
        ready_reqs: list[tuple[ReqId, SendBlockMeta]] = []
        rejected_reqs: list[ReqId] = []
        rejected_msg: str | None = None
        for d_req_id, send_meta in done_reqs:
            live = self.reqs_need_send.get(send_meta.transfer_id) is send_meta
            if (
                live
                and not send_meta.cancelled
                and self._claim_peer(send_meta, meta, remote_tp_ranks, peer)
            ):
                send_meta.sending += 1
                ready_reqs.append((d_req_id, send_meta))
            elif send_meta.cancelled:
                rejected_reqs.append(d_req_id)
                rejected_msg = rejected_msg or "Request cancelled on P side."
                logger.warning(
                    "Request %s cancelled before sending on P side.", d_req_id
                )
            elif live:
                rejected_reqs.append(d_req_id)
                reason = (
                    "Duplicate pull from consumer worker on P side."
                    if peer in send_meta.claimed_peers
                    else "Transfer already satisfied on P side."
                )
                rejected_msg = rejected_msg or reason
                logger.warning("Request %s rejected on P side: %s", d_req_id, reason)
            else:
                logger.warning(
                    "Request %s (transfer_id=%s, p_req_id=%s) expired before "
                    "sending on P side.",
                    d_req_id,
                    send_meta.transfer_id,
                    send_meta.p_req_id or "unregistered",
                )
        return ready_reqs, rejected_reqs, rejected_msg

    async def _execute_and_settle_wave(
        self,
        done_reqs: list[tuple[ReqId, SendBlockMeta]],
        meta: MooncakeXferMetadata,
        plan: TransferPlan,
        remote_tp_ranks: list[int],
        peer: PeerKey,
        response_status: MooncakeXferResponseStatus,
    ) -> MooncakeXferResponse:
        """Plan, write, settle counters/claims, and build one wave response."""
        async with self._sender_transfer_semaphore:
            ready_reqs: list[tuple[ReqId, SendBlockMeta]] = []
            failed: set[ReqId] | None = None
            write_future: asyncio.Future[str | None] | None = None
            try:
                ready_reqs, rejected_reqs, rejected_msg = self._admit_ready_wave(
                    done_reqs, meta, remote_tp_ranks, peer
                )
                src_ptrs, dst_ptrs, lengths, err_reqs, err_msg = self._plan_writes(
                    ready_reqs, meta, plan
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
                    remote_session = f"{meta.remote_hostname}:{meta.remote_port}"
                    write_awaitable = self.sender_loop.run_in_executor(
                        self._sender_executor,
                        self._send_blocks,
                        remote_session,
                        src_ptrs,
                        dst_ptrs,
                        lengths,
                    )
                    if isinstance(write_awaitable, asyncio.Future):
                        write_future = write_awaitable
                        if write_future.get_loop() is asyncio.get_running_loop():
                            transfer_err_msg = await asyncio.shield(write_future)
                        else:
                            transfer_err_msg = await write_future
                    else:
                        transfer_err_msg = await write_awaitable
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
                if write_future is not None and not write_future.done():
                    # Keep sending > 0 until the RDMA WRITE finishes so expiry
                    # cannot release source blocks while DMA is still active.
                    write_future.add_done_callback(
                        lambda _f, reqs=ready_reqs, p=peer: self._settle_wave_claims(
                            reqs, None, p
                        )
                    )
                else:
                    self._settle_wave_claims(ready_reqs, failed, peer)

        return MooncakeXferResponse(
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

    def _settle_wave_claims(
        self,
        ready_reqs: list[tuple[ReqId, SendBlockMeta]],
        failed: set[ReqId] | None,
        peer: PeerKey,
    ) -> None:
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
                if self.reqs_need_send.get(send_meta.transfer_id) is send_meta:
                    self._drop_transfer(send_meta.transfer_id, abort=True)
                self.finished_sending_reqs.add(send_meta.p_req_id)
            else:
                self._finish_send_if_ready(send_meta)

    async def send_kv_to_decode(
        self, identity: bytes, sock: zmq.asyncio.Socket, meta: MooncakeXferMetadata
    ) -> None:
        if meta.protocol_version != int(self._layerwise_engine is not None):
            raise ValueError("Mooncake peers must use the same transfer_mode")
        if self._layerwise_engine is not None:
            await self._layerwise_engine.request_handler.receive_decode_ready(
                identity, sock, meta
            )
            return
        if meta.remote_pcp_size < 1 or not (
            0 <= meta.remote_pcp_rank < meta.remote_pcp_size
        ):
            raise ValueError("Invalid remote PCP topology: require 0 <= rank < size")

        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(meta.remote_tp_size)
        plan, err_resp = self._resolve_send_plan(meta, remote_tp_ranks)
        if err_resp is not None:
            await sock.send_multipart((identity, self._encoder.encode(err_resp)))
            return
        assert plan is not None

        peer: PeerKey = (
            meta.remote_hostname,
            meta.remote_port,
            meta.remote_tp_rank,
            meta.remote_pp_rank,
            meta.remote_pcp_rank,
        )
        pending_reqs, response = self._register_pending_sends(
            meta, remote_tp_ranks, peer
        )
        if response is not None:
            await sock.send_multipart((identity, self._encoder.encode(response)))

        # Fast path: settle already-ready requests without creating waiter tasks.
        immediate_done: list[tuple[ReqId, SendBlockMeta]] = []
        not_ready: dict[ReqId, SendBlockMeta] = {}
        for d_req_id, send_meta in pending_reqs.items():
            if send_meta.ready.is_set():
                await send_meta.ready.wait()
                immediate_done.append((d_req_id, send_meta))
            else:
                not_ready[d_req_id] = send_meta

        if immediate_done:
            response_status = (
                MooncakeXferResponseStatus.CONTINUE
                if not_ready
                else MooncakeXferResponseStatus.FINISH
            )
            response = await self._execute_and_settle_wave(
                immediate_done, meta, plan, remote_tp_ranks, peer, response_status
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))

        if not not_ready:
            return

        async def wait_and_ret(
            d_req_id: ReqId, send_meta: SendBlockMeta
        ) -> tuple[ReqId, SendBlockMeta]:
            await send_meta.ready.wait()
            return d_req_id, send_meta

        wait_tasks = [
            asyncio.create_task(wait_and_ret(d_req_id, send_meta))
            for d_req_id, send_meta in not_ready.items()
        ]
        try:
            while wait_tasks:
                done, pending = await asyncio.wait(
                    wait_tasks,
                    timeout=self.worker_config.abort_request_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    logger.warning(
                        "Timeout waiting for P side ready: %s",
                        [
                            f"{req_id} (transfer_id={send_meta.transfer_id}, "
                            f"p_req_id={send_meta.p_req_id or 'unregistered'})"
                            for req_id, send_meta in not_ready.items()
                        ],
                    )
                    timeout_resp = MooncakeXferResponse(
                        status=MooncakeXferResponseStatus.FINISH,
                        err_reqs=list(not_ready),
                        err_msg="Timeout waiting for P side ready.",
                        layout_id=meta.layout_id,
                    )
                    await sock.send_multipart(
                        (identity, self._encoder.encode(timeout_resp))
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
                    del not_ready[d_req_id]
                    done_reqs.append((d_req_id, send_meta))

                response = await self._execute_and_settle_wave(
                    done_reqs, meta, plan, remote_tp_ranks, peer, response_status
                )
                await sock.send_multipart((identity, self._encoder.encode(response)))
        finally:
            if wait_tasks:
                for task in wait_tasks:
                    task.cancel()
                await asyncio.gather(*wait_tasks, return_exceptions=True)

    def resolve_need_send(
        self,
        send_meta: SendBlockMeta,
        remote_tp_ranks: list[int],
        remote_pp_size: int = 1,
        remote_pcp_size: int = 1,
    ) -> None:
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

    def get_finished(self) -> tuple[set[str] | None, set[str] | None]:
        if self._layerwise_engine is not None:
            return self._layerwise_engine.get_finished(
                aborted_finished=_drain(self.finished_sending_reqs),
                finished_recving=_drain(self.finished_recving_reqs),
            )
        return super().get_finished()

    def _on_receive_kv_start(self, pull_metas: dict[ReqId, PullReqMeta]) -> None:
        if self._layerwise_engine is not None:
            for pull_meta in pull_metas.values():
                self._layerwise_engine.received_layers[pull_meta.d_req_id] = set()

    async def receive_kv_from_single_worker(
        self,
        worker_addr: str,
        pull_metas: dict[ReqId, PullReqMeta],
    ) -> None:
        pull_metas = pull_metas.copy()
        req_ids = set(pull_metas)
        include_layout = (
            not self._kv_layout_id or worker_addr not in self._acked_layout_peers
        )
        try:
            while True:
                metadata = self._build_decode_metadata(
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
                    "Sending kv transfer request for %s on path: %s",
                    req_ids,
                    worker_addr,
                )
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
                        zmq.RCVTIMEO,
                        (self.worker_config.abort_request_timeout + 60) * 1000,
                    )
                    await sock.send(encoded_data)
                    while True:
                        ret_msg = await control._recv_unless_lost(sock, monitor)
                        if ret_msg is None:
                            self._acked_layout_peers.discard(worker_addr)
                            self._peer_directory.forget_peer(worker_addr)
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
                            self._handle_failed_recv(
                                pull_metas,
                                list(pull_metas),
                                "peer finished without reporting a transfer result",
                            )
                            return
        except zmq.ContextTerminated:
            logger.debug("ZMQ context terminated, exiting Mooncake receiver thread.")
            return
        except Exception as e:
            self._handle_failed_recv(pull_metas, req_ids, f"transfer failed: {e}")
            return

    def _complete_peer_receive(self, pull_meta: PullReqMeta) -> None:
        super()._complete_peer_receive(pull_meta)
        if self._layerwise_engine is not None and pull_meta.pull_tasks_count == 0:
            self._layerwise_engine.received_layers.pop(pull_meta.d_req_id, None)

    def process_pulling_result(
        self,
        response: MooncakeXferResponse,
        pull_metas: dict[ReqId, PullReqMeta],
    ) -> None:
        if self._layerwise_engine is not None:
            missing_layer_reqs = self._layerwise_engine.check_coverage(
                response, pull_metas
            )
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
                self._complete_peer_receive(pull_meta)
        if ok_reqs:
            logger.debug("pulling kv_caches for %s finished", ok_reqs)

    async def record_send_reqs(self, metadata: MooncakeConnectorMetadata) -> None:
        await MooncakeBaseWorker.record_send_reqs(self, metadata)
        expired = getattr(self, "_expired_transfer_ids", None)
        for transfer_id in metadata.reqs_to_commit:
            send_meta = self.reqs_need_send[transfer_id]
            send_meta.awaiting_commit = False
            if send_meta.cancelled:
                self._drop_transfer(transfer_id, abort=True)
                if expired is not None:
                    expired[transfer_id] = time.perf_counter()
                self.finished_sending_reqs.add(send_meta.p_req_id)
            elif send_meta.ready.is_set():
                send_meta.expire_time = time.perf_counter() + (
                    self.worker_config.kv_retention_timeout
                )
                self._finish_send_if_ready(send_meta)

    async def _arm_send_reqs(
        self,
        reqs_to_arm: dict[ReqId, tuple[TransferId, list[list[int]]]],
        kv_ready: torch.cuda.Event,
    ) -> None:
        armed = []
        for p_req_id, (transfer_id, block_ids) in reqs_to_arm.items():
            if transfer_id in self._orphan_expired_transfers:
                # D already released this transfer; complete it on commit.
                self.reqs_need_send[transfer_id] = SendBlockMeta(
                    p_req_id=p_req_id,
                    transfer_id=transfer_id,
                    local_block_ids=block_ids,
                    ready=asyncio.Event(),
                    cancelled=True,
                    awaiting_commit=True,
                )
                continue
            send_meta = self.reqs_need_send.get(transfer_id)
            if send_meta is None:
                send_meta = SendBlockMeta(p_req_id, transfer_id, [], asyncio.Event())
                self.reqs_need_send[transfer_id] = send_meta
            send_meta.p_req_id = p_req_id
            send_meta.local_block_ids = block_ids
            send_meta.awaiting_commit = True
            send_meta.expire_time = float("inf")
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
            if self.reqs_need_send.get(send_meta.transfer_id) is send_meta:
                send_meta.ready.set()
                if not send_meta.awaiting_commit:
                    send_meta.expire_time = time.perf_counter() + lease
                    self._finish_send_if_ready(send_meta)

    def _handle_producer_step(self, metadata: MooncakeConnectorMetadata) -> None:
        if self._layerwise_engine is not None:
            self._layerwise_engine.start_step(metadata)
            return
        if self.pcp_rank != 0:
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

    def _prepare_push_plan(self, meta: MooncakeXferMetadata) -> TransferPlan:
        plan = self._plan_layer_copies(self._layout, TransferLayout.from_peer(meta))
        if meta.layout_id:
            key = self._peer_layout_key(meta)
            self._plans_by_peer[key] = plan
            self._plans_by_peer.move_to_end(key)
            if len(self._plans_by_peer) > _MAX_PEER_LAYOUTS:
                self._plans_by_peer.popitem(last=False)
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

    def _lookup_peer_plan(self, meta: MooncakeXferMetadata) -> TransferPlan | None:
        key = self._peer_layout_key(meta)
        stored = self._plans_by_peer.get(key)
        if stored is not None:
            self._plans_by_peer.move_to_end(key)
        return stored

    def _build_decode_metadata(
        self,
        pull_metas: dict[ReqId, PullReqMeta],
        *,
        include_layout: bool,
    ) -> MooncakeXferMetadata:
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
        if self._layerwise_engine is not None:
            meta.protocol_version = 1
            meta.req_num_external_tokens = {
                req_id: pull_meta.num_external_tokens
                for req_id, pull_meta in pull_metas.items()
            }
            meta.remote_engine_id = self.engine_id
            meta.logical_block_size = self._layerwise_engine.logical_block_size
            if include_layout:
                meta.cache_specs = self._layerwise_engine.cache_specs
        return meta

    def save_kv_layer(self, layer_name: str) -> None:
        if self._layerwise_engine is not None:
            self._layerwise_engine.save_kv_layer(layer_name)

    def wait_for_save(self, metadata: MooncakeConnectorMetadata | None = None) -> None:
        if self._layerwise_engine is not None:
            self._layerwise_engine.wait_for_save()
            return
        if self.pcp_rank != 0 or metadata is None or not metadata.reqs_to_arm:
            return
        kv_ready = torch.cuda.Event(blocking=True)
        kv_ready.record()
        asyncio.run_coroutine_threadsafe(
            self._arm_send_reqs(metadata.reqs_to_arm, kv_ready), self.sender_loop
        )

    # Thin layerwise method delegations preserved for existing unit tests.
    def _prepare_layerwise_regions(
        self, meta: MooncakeXferMetadata
    ) -> dict[str, LayerTransfer]:
        return self._require_layerwise_engine().prepare_regions(meta)

    def process_decode_ready_requests(self) -> None:
        self._require_layerwise_engine().process_decode_ready_requests()

    def _send_batch(
        self, session: str, tasks: tuple[SendTask, ...], event: torch.Event
    ) -> SendResult:
        return self._require_layerwise_engine().send_batch(session, tasks, event)

    def _finish_pending_send(
        self, *, wait: bool = False, aborted_transfer_ids: set[str] | None = None
    ) -> None:
        self._require_layerwise_engine().finish_pending_send(
            wait=wait, aborted_transfer_ids=aborted_transfer_ids
        )

    def _process_pending_transfers(self, wait: bool = False) -> None:
        self._require_layerwise_engine().process_pending_transfers(wait=wait)
