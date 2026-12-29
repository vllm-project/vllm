# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared worker base for Mooncake P2P push (WRITE) and pull (READ) workers."""

import asyncio
import os
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, ClassVar, Final

import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio
from numpy.typing import NDArray

from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    TransferTopology,
    get_current_attn_backends,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import control
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    MooncakeConnectorConfig,
    PeermemEnvObservation,
    resolve_worker_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.kv_layout import (
    RegisteredKVLayout,
    validate_vmm_registration,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    LeaseHeartbeat,
    MooncakeConnectorMetadata,
    PullReqMeta,
    ReqId,
    SendBlockMeta,
    TransferId,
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
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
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
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_plan import (
    TransferLayout,
    TransferPlan,
    plan_layer_copies,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_ip, make_zmq_path
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheSpec, KVCacheViews

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

_SEND_EXPIRY_CHECK_INTERVAL_S: Final[float] = 1.0


def _drain(items: set[ReqId]) -> set[ReqId]:
    """Empty a set that other threads may be adding to."""
    drained: set[ReqId] = set()
    while items:
        drained.add(items.pop())
    return drained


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


class MooncakeBaseWorker:
    """Shared worker lifecycle, layout registration, discovery, and ledger."""

    _uses_reader_pool_on_decode: ClassVar[bool] = False

    @property
    def _layerwise(self) -> bool:
        return self.connector_config.layerwise

    @property
    def _kv_lease_duration(self) -> float | None:
        return self.connector_config.kv_lease_duration

    @property
    def pcp_rank(self) -> int:
        if self.vllm_config.parallel_config.prefill_context_parallel_size == 1:
            return 0
        return get_pcp_group().rank_in_group

    # Layout compatibility properties delegating to RegisteredKVLayout while
    # still tolerating tests that construct bare instances via __new__.
    @property
    def _layout(self) -> TransferLayout:
        kv = self.__dict__.get("_kv_layout")
        return kv.layout if kv is not None else self.__dict__["_layout_fallback"]

    @_layout.setter
    def _layout(self, value: TransferLayout) -> None:
        kv = self.__dict__.get("_kv_layout")
        if kv is not None:
            kv.layout = value
        else:
            self.__dict__["_layout_fallback"] = value

    @property
    def _kv_layout_id(self) -> int:
        kv = self.__dict__.get("_kv_layout")
        return kv.layout_id if kv is not None else self.__dict__.get("_layout_id_fb", 0)

    @_kv_layout_id.setter
    def _kv_layout_id(self, value: int) -> None:
        kv = self.__dict__.get("_kv_layout")
        if kv is not None:
            kv.layout_id = value
        else:
            self.__dict__["_layout_id_fb"] = value

    @property
    def registered_regions(self) -> list[TransferRegion]:
        return list(self._layout.layers.values())

    @property
    def device_kv_caches(self) -> KVCacheViews | dict[str, torch.Tensor]:
        kv = self.__dict__.get("_kv_layout")
        return (
            kv.device_kv_caches
            if kv is not None
            else self.__dict__.get("_device_kv_caches_fb", {})
        )

    @device_kv_caches.setter
    def device_kv_caches(self, value: KVCacheViews | dict[str, torch.Tensor]) -> None:
        kv = self.__dict__.get("_kv_layout")
        if kv is not None:
            kv.device_kv_caches = value
        else:
            self.__dict__["_device_kv_caches_fb"] = value

    @property
    def _layer_specs(self) -> dict[str, KVCacheSpec]:
        kv = self.__dict__.get("_kv_layout")
        return (
            kv.layer_specs
            if kv is not None
            else self.__dict__.get("_layer_specs_fb", {})
        )

    @_layer_specs.setter
    def _layer_specs(self, value: dict[str, KVCacheSpec]) -> None:
        kv = self.__dict__.get("_kv_layout")
        if kv is not None:
            kv.layer_specs = value
        else:
            self.__dict__["_layer_specs_fb"] = value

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

        self._peermem_env_observation: PeermemEnvObservation | None = (
            validate_vmm_registration(
                vllm_config,
                device_id=self.device_id,
                mooncake_protocol=cfg.mooncake_protocol,
            )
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
        self.side_channel_port: int = 0
        self.engine_id: EngineId = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()

        assert (parallel_config := vllm_config.parallel_config)
        dp_rank = parallel_config.data_parallel_index
        dp_local_rank = parallel_config.data_parallel_rank_local
        self.dp_rank = dp_local_rank if parallel_config.local_engines_only else dp_rank
        self.pp_size = parallel_config.pipeline_parallel_size
        self.pp_rank = get_pp_group().rank_in_group

        self.reqs_need_send: dict[TransferId, SendBlockMeta] = {}
        self._expired_transfer_ids: OrderedDict[TransferId, float] = OrderedDict()

        # For kv_both, act as both prefiller and decoder.
        if not self.is_kv_consumer:
            self._sender_executor = ThreadPoolExecutor(
                max_workers=cfg.num_workers,
                thread_name_prefix="vllm-mooncake-sender",
                initializer=self._bind_sender_thread_device,
            )
            logger.debug(
                "Mooncake Prefiller: use %d workers to send kvcaches",
                cfg.num_workers,
            )
            self.sender_loop = asyncio.new_event_loop()
            self._sender_listener_t = threading.Thread(
                target=control._async_loop, args=(self.sender_loop,), daemon=True
            )
            self._sender_listener_t.start()

            if (
                cfg.needs_bootstrap_registration
                and control.should_launch_bootstrap_server(
                    parallel_config, external_address=cfg.bootstrap_server_address
                )
            ):
                _, port = control.get_mooncake_bootstrap_addr(
                    parallel_config,
                    external_address=cfg.bootstrap_server_address,
                    embedded_port=cfg.bootstrap_port,
                )
                self.bootstrap_server = MooncakeBootstrapServer("0.0.0.0", port)
                self.bootstrap_server.start()

        if not self.is_kv_producer:
            self.receiver_loop = asyncio.new_event_loop()
            self._mooncake_receiver_t = threading.Thread(
                target=control._async_loop, args=(self.receiver_loop,), daemon=True
            )
            self._mooncake_receiver_t.start()
            logger.debug("Mooncake Decoder: start receiver thread")

        # Filled from the sender and receiver loops, drained from the worker
        # thread. Never replaced, so that no addition is lost.
        self.finished_sending_reqs: set[ReqId] = set()
        self.finished_recving_reqs: set[ReqId] = set()
        self._received_kv_checksums: queue.Queue[tuple[ReqId, bytes]] = queue.Queue()
        self._invalid_block_ids: queue.Queue[set[int]] = queue.Queue()
        self._is_hma_required = len(kv_cache_config.kv_cache_groups) > 1
        self._failed_recv_reqs: queue.Queue[ReqId] = queue.Queue()

        self.xfer_stats = MooncakeKVConnectorStats()
        self.block_size = vllm_config.cache_config.block_size
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.kv_cache_config = kv_cache_config
        self.use_mla = self.model_config.use_mla
        self._kv_layout = RegisteredKVLayout(
            vllm_config,
            kv_cache_config,
            tp=(self.tp_size, self.tp_rank),
            pp_size=self.pp_size,
            backend=self.transfer_backend,
        )

        self.attn_backends = get_current_attn_backends(vllm_config)
        logger.debug(
            "Detected attention backends %s",
            [backend.get_name() for backend in self.attn_backends],
        )
        self._tp_size: dict[EngineId, int] = {self.engine_id: self.tp_size}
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

        self.async_zmq_ctx = control._make_async_zmq_ctx()
        self._encoder = msgspec.msgpack.Encoder()
        self._xfer_resp_decoder = msgspec.msgpack.Decoder(MooncakeXferResponse)
        self._heartbeat_decoder = msgspec.msgpack.Decoder(MooncakeLeaseHeartbeat)

    def __del__(self):
        if getattr(self, "async_zmq_ctx", None) is not None:
            self.shutdown()

    def shutdown(self):
        """Cleanup background threads on destruction."""
        shared_engine = getattr(self, "_shared_engine", None)
        if shared_engine is not None:
            clear_shared_transfer_engine(shared_engine)
        loops_stopped = True
        if not self.is_kv_consumer:
            loops_stopped = (
                control._stop_loop(self.sender_loop, self._sender_listener_t)
                and loops_stopped
            )
            bootstrap = getattr(self, "bootstrap_server", None)
            if bootstrap is not None:
                bootstrap.shutdown()
        if not self.is_kv_producer:
            loops_stopped = (
                control._stop_loop(self.receiver_loop, self._mooncake_receiver_t)
                and loops_stopped
            )
        self._shutdown_executors()
        if loops_stopped:
            self.async_zmq_ctx.term()
        else:
            self.async_zmq_ctx.destroy(linger=0)
        if hasattr(self, "transfer_backend"):
            self.transfer_backend.shutdown()

    def _shutdown_executors(self) -> None:
        executor = getattr(self, "_sender_executor", None)
        if executor is not None:
            executor.shutdown(wait=False)

    def _bind_sender_thread_device(self) -> None:
        """Bind each pool thread to this worker's CUDA device."""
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

    def _invalidate_peer_layouts(self) -> None:
        """Hook called before re-registering KV caches."""

    def _on_kv_layout_ready(self) -> None:
        """Hook called after regions are built and before backend registration."""

    def register_kv_caches(self, kv_caches: KVCacheViews) -> None:
        """Register the KV Cache data in mooncake."""
        logger.info("Registering KV_Caches. use_mla: %s", self.use_mla)
        self._invalidate_peer_layouts()
        self._kv_layout.register(kv_caches, before_register=self._on_kv_layout_ready)
        if not self.worker_config.needs_bootstrap_registration:
            return
        ready_event = threading.Event()
        control.wait_listener_ready(
            self.sender_loop,
            self._mooncake_sender_listener(ready_event),
            ready_event,
            connector_timeout=self.worker_config.connector_timeout,
        )

    def unregister_kv_caches(self) -> None:
        self._kv_layout.unregister()

    def restore_kv_caches(self) -> None:
        self._kv_layout.restore()

    async def register_worker_with_bootstrap(self) -> None:
        cfg = self.worker_config
        worker_addr = make_zmq_path("tcp", self.hostname, self.side_channel_port)
        payload = RegisterWorkerPayload(
            engine_id=self.engine_id,
            dp_rank=self.dp_rank,
            tp_rank=self.tp_rank,
            pp_rank=self.pp_rank,
            addr=worker_addr,
        )
        await control.register_worker_with_bootstrap(
            parallel_config=self.vllm_config.parallel_config,
            external_address=cfg.bootstrap_server_address,
            embedded_port=cfg.bootstrap_port,
            payload=payload,
            timeout=cfg.connector_timeout,
        )

    async def _mooncake_sender_listener(self, ready_event: threading.Event) -> None:
        def _set_port(port: int) -> None:
            self.side_channel_port = port

        await control.run_sender_listener(
            self.async_zmq_ctx,
            self.hostname,
            ready_event,
            on_port_bound=_set_port,
            register=self.register_worker_with_bootstrap,
            handle_control=self._handle_control_message,
            handle_request=self._handle_sender_request,
            expire_loop=None if self._layerwise else self._expire_sends_periodically,
            layerwise=self._layerwise,
        )

    def _decode_heartbeat(self, message: bytes) -> MooncakeLeaseHeartbeat | None:
        try:
            heartbeat = self._heartbeat_decoder.decode(message)
        except msgspec.DecodeError:
            return None
        return heartbeat if heartbeat.lease_transfer_ids else None

    async def _handle_control_message(
        self,
        identity: bytes,
        metadata_bytes: bytes,
        sock: zmq.asyncio.Socket,
    ) -> bool:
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
        new_expire_time = time.perf_counter() + self._kv_lease_duration * 2 / 3
        for transfer_id in transfer_ids:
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
        raise NotImplementedError

    def _expected_peer_workers(
        self, remote_tp_ranks: Collection[int], remote_pp_size: int
    ) -> int:
        expected = len(remote_tp_ranks)
        if remote_pp_size > 1 and remote_pp_size != self.pp_size:
            expected *= remote_pp_size
        return expected

    def _drop_transfer(
        self, transfer_id: TransferId, *, abort: bool = False
    ) -> SendBlockMeta | None:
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
        for transfer_id, send_meta in self.reqs_need_send.items():
            if send_meta.expire_time >= now or not self._send_idle(transfer_id):
                continue
            if not send_meta.p_req_id:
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
        horizon = now - self.worker_config.abort_request_timeout
        while self._expired_transfer_ids:
            transfer_id, expired_at = next(iter(self._expired_transfer_ids.items()))
            if expired_at >= horizon:
                break
            del self._expired_transfer_ids[transfer_id]

    def _send_idle(self, transfer_id: TransferId) -> bool:
        return self.reqs_need_send[transfer_id].sending == 0

    def get_finished(self) -> tuple[set[str] | None, set[str] | None]:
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
        finished_sending_reqs, finished_recving_reqs = self.get_finished()
        kv_checksums: dict[ReqId, bytes] = {}
        while not self._received_kv_checksums.empty():
            req_id, checksums = self._received_kv_checksums.get_nowait()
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
        if self.xfer_stats.is_empty():
            return None
        return self.xfer_stats.clone_and_reset()

    def _forget_peer_agents(self, worker_addr: str) -> None:
        for engine_id, agents in list(self._remote_agents.items()):
            if any(worker_addr in pp_addrs.values() for pp_addrs in agents.values()):
                del self._remote_agents[engine_id]

    async def receive_kv_from_single_worker(
        self,
        worker_addr: str,
        pull_metas: dict[ReqId, PullReqMeta],
    ) -> None:
        raise NotImplementedError

    def _handle_failed_recv(
        self,
        pull_metas: dict[ReqId, PullReqMeta],
        req_ids: Collection[ReqId],
        reason: str,
    ) -> None:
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
        if pull_meta.pull_tasks_count > 0:
            pull_meta.pull_tasks_count -= 1
        if pull_meta.pull_tasks_count == 0 and any(pull_meta.local_block_ids):
            self.finished_recving_reqs.add(pull_meta.d_req_id)

    def get_block_ids_with_load_errors(self) -> set[int]:
        result: set[int] = set()
        while True:
            try:
                result.update(self._invalid_block_ids.get_nowait())
            except queue.Empty:
                break
        return result

    async def _connect_to_prefiller_bootstrap(self, remote_bootstrap_addr: str) -> None:
        try:
            data = await control.query_bootstrap_workers(
                remote_bootstrap_addr, timeout=self.worker_config.connector_timeout
            )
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

        self._pending_bootstrap_queries[remote_bootstrap_addr].set()
        del self._pending_bootstrap_queries[remote_bootstrap_addr]

    def _select_remote_workers(
        self, remote_engine_id: EngineId
    ) -> dict[int, list[int]]:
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
    ) -> None:
        selected_remote_pp = self._select_remote_workers(remote_engine_id)
        worker_addrs = self._remote_worker_addrs(remote_engine_id, selected_remote_pp)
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
        for worker_addr in worker_addrs:
            asyncio.create_task(
                self.receive_kv_from_single_worker(worker_addr, pull_metas)
            )

    async def _query_bootstrap(self, remote_bootstrap_addr: str) -> None:
        if remote_bootstrap_addr not in self._pending_bootstrap_queries:
            self._pending_bootstrap_queries[remote_bootstrap_addr] = asyncio.Event()
            await self._connect_to_prefiller_bootstrap(remote_bootstrap_addr)
        else:
            await self._pending_bootstrap_queries[remote_bootstrap_addr].wait()

    async def _send_lease_heartbeat(
        self, remote_engine_id: EngineId, heartbeat: LeaseHeartbeat
    ) -> None:
        if remote_engine_id not in self._remote_agents:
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

    async def _send_heartbeat_to_worker(self, worker_addr: str, payload: bytes) -> None:
        assert self._kv_lease_duration is not None
        try:
            with control.make_zmq_socket(
                self.async_zmq_ctx, worker_addr, zmq.DEALER, bind=False, linger=0
            ) as sock:
                sock.setsockopt(zmq.RCVTIMEO, int(self._kv_lease_duration / 6 * 1000))
                await sock.send(payload)
                response = self._xfer_resp_decoder.decode(await sock.recv())
        except zmq.ContextTerminated:
            return
        except Exception as e:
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
    ) -> None:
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
    ) -> None:
        for remote_engine_id, pull_metas in reqs_to_recv.items():
            if remote_engine_id not in self._remote_agents:
                asyncio.create_task(
                    self.handle_new_engine_id(remote_engine_id, pull_metas)
                )
            else:
                self.receive_kv(remote_engine_id, pull_metas)

    async def _send_lease_heartbeats(
        self, lease_heartbeats: dict[EngineId, LeaseHeartbeat]
    ) -> None:
        for remote_engine_id, heartbeat in lease_heartbeats.items():
            asyncio.create_task(self._send_lease_heartbeat(remote_engine_id, heartbeat))

    async def record_send_reqs(self, metadata: MooncakeConnectorMetadata) -> None:
        for p_req_id, (transfer_id, block_ids) in metadata.reqs_to_send.items():
            if block_ids:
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
                    self.worker_config.kv_retention_timeout
                )
                send_meta.ready.set()
            else:
                existing = self.reqs_need_send.get(transfer_id)
                if existing is None:
                    self.reqs_need_send[transfer_id] = SendBlockMeta(
                        p_req_id=p_req_id,
                        transfer_id=transfer_id,
                        local_block_ids=[],
                        ready=asyncio.Event(),
                    )
                elif not existing.p_req_id:
                    existing.p_req_id = p_req_id
                    existing.expire_time = float("inf")
        expired = getattr(self, "_expired_transfer_ids", None)
        for transfer_id in metadata.reqs_not_processed:
            if expired is not None:
                expired[transfer_id] = time.perf_counter()
            aborted_meta = self.reqs_need_send.get(transfer_id)
            if aborted_meta is not None:
                aborted_meta.cancelled = True
                self._drop_transfer(transfer_id, abort=True)
                if not aborted_meta.sending and aborted_meta.awaiting_commit:
                    self.finished_sending_reqs.add(aborted_meta.p_req_id)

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
        if self.pcp_rank != 0:
            self.finished_sending_reqs.update(
                req_id
                for req_id, (_, block_ids) in metadata.reqs_to_send.items()
                if block_ids
            )
        elif metadata.reqs_to_send or metadata.reqs_not_processed:
            asyncio.run_coroutine_threadsafe(
                self.record_send_reqs(metadata), self.sender_loop
            )

    def save_kv_layer(self, layer_name: str) -> None:
        pass

    def wait_for_save(self, metadata: MooncakeConnectorMetadata | None = None) -> None:
        pass

    def _plan_layer_copies(
        self, producer: TransferLayout, consumer: TransferLayout
    ) -> TransferPlan:
        mamba_groups = frozenset(
            i
            for i, group in enumerate(self.kv_cache_config.transfer_groups)
            if issubclass(group.manager_cls, MambaManager)
        )
        return plan_layer_copies(
            producer,
            consumer,
            allow_partial=self._layerwise,
            use_mla=self.use_mla,
            layer_specs=self._layer_specs,
            mamba_groups=mamba_groups,
        )

    def _prepare_pull_plan(self, meta: MooncakeXferMetadata) -> TransferPlan:
        return self._plan_layer_copies(TransferLayout.from_peer(meta), self._layout)

    def _filter_host_block_ids(self, block_ids: list[list[int]]) -> list[list[int]]:
        kv = self.__dict__.get("_kv_layout")
        if kv is not None:
            return kv.filter_host_block_ids(block_ids)
        return block_ids

    def _build_pull_metadata(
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
