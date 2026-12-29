# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push-based (WRITE) Mooncake P2P KV connector worker."""

import asyncio
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Final, cast

import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio
from numpy.typing import NDArray

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import EngineId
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
    MooncakeLayerwiseRequestHandler,
    RequestState,
    SendResult,
    SendTask,
    _BlockSlice,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    MooncakeConnectorMetadata,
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
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_engine_registry import (  # noqa: E501
    clear_shared_transfer_engine,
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
        self._layout_by_peer: OrderedDict[tuple, TransferPlan] = OrderedDict()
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
            self._event_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="vllm-mooncake-kv-ready",
                initializer=self._bind_sender_thread_device,
            )

        self._layerwise_engine: LayerwiseWriteEngine | None = None
        if self._layerwise:
            self._layerwise_engine = LayerwiseWriteEngine(
                self._kv_layout,
                connector_config=connector_config,
                worker_config=self.worker_config,
                is_producer=self.is_kv_producer,
                get_pcp_rank=lambda: self.pcp_rank,
                logical_block_size=vllm_config.cache_config.block_size,
                get_sender_loop=lambda: self.sender_loop,
                get_sender_executor=lambda: self._sender_executor,
                write_blocks=lambda session, src, dst, sizes: self._send_blocks(
                    session, src, dst, sizes
                ),
                target_ranks=self.transfer_topo.handshake_target_ranks,
                peer_layout_key=self._peer_layout_key,
                encode=self._encoder.encode,
                get_max_peer_layouts=lambda: _MAX_PEER_LAYOUTS,
                record_expired=self.xfer_stats.record_kv_expired_req,
                add_finished_sending=self.finished_sending_reqs.add,
            )

    def _require_layerwise_engine(self) -> LayerwiseWriteEngine:
        engine = self._layerwise_engine
        assert engine is not None, "Layerwise engine is only active in layerwise mode"
        return engine

    # Thin compatibility properties/delegations for layerwise callers & tests.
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

    @_pending_sends.setter
    def _pending_sends(
        self,
        value: list[tuple[tuple[SendTask, ...], Future[SendResult]]],
    ) -> None:
        self._require_layerwise_engine().pending_sends = value

    @property
    def _layerwise_request_handler(self) -> MooncakeLayerwiseRequestHandler:
        return self._require_layerwise_engine().request_handler

    def shutdown(self) -> None:
        if self._layerwise:
            self._shutdown_layerwise()
            return
        super().shutdown()

    def _shutdown_executors(self) -> None:
        super()._shutdown_executors()
        event_executor = getattr(self, "_event_executor", None)
        if event_executor is not None:
            event_executor.shutdown(wait=False)

    def _shutdown_layerwise(self) -> None:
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
                    control._cancel_loop_tasks(), loop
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

    def _invalidate_peer_layouts(self) -> None:
        self._layout_by_peer.clear()
        self._acked_layout_peers.clear()

    def _on_kv_layout_ready(self) -> None:
        if self._layerwise_engine is not None:
            self._layerwise_engine.init_layout()

    def register_kv_caches(self, kv_caches: "KVCacheViews") -> None:
        if self._layerwise and self._kv_layout_id:
            raise RuntimeError(
                "Mooncake layerwise does not support replacing KV storage"
            )
        super().register_kv_caches(kv_caches)

    def _renew_kv_leases(self, transfer_ids: list[TransferId]) -> MooncakeXferResponse:
        if self._kv_lease_duration is None:
            return MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg="kv_lease_duration is not set on this prefill instance.",
            )
        if self._layerwise_engine is not None:
            self._layerwise_engine.queue_lease_renewals(
                transfer_ids, self._kv_lease_duration
            )
            return MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH)
        return super()._renew_kv_leases(transfer_ids)

    async def _handle_side_channel_message(
        self,
        identity: bytes,
        metadata_bytes: bytes,
        sock: zmq.asyncio.Socket,
    ) -> None:
        metadata = self._xfer_meta_decoder.decode(metadata_bytes)
        await self.send_kv_to_decode(identity, sock, metadata)

    async def send_kv_to_decode(
        self, identity: bytes, sock: zmq.asyncio.Socket, meta: MooncakeXferMetadata
    ) -> None:
        if meta.protocol_version != int(self._layerwise):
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
        pending_reqs: dict[ReqId, SendBlockMeta] = {}
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(meta.remote_tp_size)
        if meta.remote_tp_rank not in remote_tp_ranks:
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
                        ) = self._plan_writes(ready_reqs, meta, plan)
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

    def receive_kv(
        self,
        remote_engine_id: EngineId,
        pull_metas: dict[ReqId, PullReqMeta],
    ) -> None:
        if self._layerwise_engine is None:
            super().receive_kv(remote_engine_id, pull_metas)
            return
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
            self._layerwise_engine.received_layers[pull_meta.d_req_id] = set()
        for worker_addr in worker_addrs:
            asyncio.create_task(
                self.receive_kv_from_single_worker(worker_addr, pull_metas)
            )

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

    def _complete_pull_task(self, pull_meta: PullReqMeta) -> None:
        super()._complete_pull_task(pull_meta)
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
                self._complete_pull_task(pull_meta)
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
            elif (
                send_meta.sending == 0
                and send_meta.need_send
                and send_meta.sent >= send_meta.need_send
            ):
                self._drop_transfer(transfer_id)
                self.finished_sending_reqs.add(send_meta.p_req_id)
            elif send_meta.ready.is_set():
                send_meta.expire_time = time.perf_counter() + (
                    self.worker_config.kv_retention_timeout
                )

    async def _arm_send_reqs(
        self,
        reqs_to_arm: dict[ReqId, tuple[TransferId, list[list[int]]]],
        kv_ready: torch.cuda.Event,
    ) -> None:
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
            if self.reqs_need_send.get(send_meta.transfer_id) is send_meta:
                send_meta.ready.set()
                if not send_meta.awaiting_commit:
                    send_meta.expire_time = time.perf_counter() + lease

    def start_load_kv(self, metadata: MooncakeConnectorMetadata) -> None:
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
        if self._layerwise_engine is not None:
            self._layerwise_engine.start_step(metadata)
        elif self.pcp_rank != 0:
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

    def _build_pull_metadata(
        self,
        pull_metas: dict[ReqId, PullReqMeta],
        *,
        include_layout: bool,
    ) -> MooncakeXferMetadata:
        meta = super()._build_pull_metadata(pull_metas, include_layout=include_layout)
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


MooncakePushWorker = MooncakeConnectorWorker
