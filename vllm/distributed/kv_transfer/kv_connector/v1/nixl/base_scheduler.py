# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base scheduler-side logic for the NIXL connector."""

import ipaddress
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import msgspec
import psutil
import zmq

from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.handoff.interface import (
    GPUBlocks,
    HandoffBackend,
    KVEvent,
    OutgoingTransfer,
    RequestInfo,
)
from vllm.distributed.kv_transfer.kv_connector.handoff.planner import HandoffBlocks
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    yield_req_data,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GET_META_MSG,
    HeartbeatInfo,
    NixlConnectorMetadata,
    NixlHandshakePayload,
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import zmq_ctx
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.core.sched.output import SchedulerOutput

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


class NixlBaseConnectorScheduler(HandoffBackend):
    """Base implementation of Scheduler side methods shared by pull and push."""

    # Emitted in kv_transfer_params so an external router can distinguish a
    # pull (READ) producer from a push (WRITE) one. Overridden by the push
    # scheduler.
    _TRANSFER_MODE: str = "pull"

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        self.vllm_config = vllm_config
        parallel_config = vllm_config.parallel_config
        # TP1 PCP+DCP exposes its DCP shards as transfer ranks.
        self.transfer_tp_size = max(
            parallel_config.tensor_parallel_size,
            parallel_config.decode_context_parallel_size,
        )
        self.block_size = vllm_config.cache_config.block_size
        self.engine_id: EngineId = engine_id
        self.kv_cache_config = kv_cache_config
        self.side_channel_host = envs.VLLM_NIXL_SIDE_CHANNEL_HOST
        # (interface, family) of the side-channel host, set by checkpoint prepare.
        self._side_channel_interface: tuple[str, int] | None = None
        self.side_channel_port = (
            envs.VLLM_NIXL_SIDE_CHANNEL_PORT
            + vllm_config.parallel_config.data_parallel_index
        )
        assert vllm_config.kv_transfer_config is not None
        self._kv_lease_duration: int = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "kv_lease_duration", 30
            )
        )
        # NOTE (NickLucche): For now we use a hardcoded value for a simpler interface.
        self._heartbeat_interval = self._kv_lease_duration // 6
        if current_platform.device_type == "cpu":
            self.use_host_buffer = False
        else:
            self.use_host_buffer = (
                vllm_config.kv_transfer_config.kv_buffer_device == "cpu"
            )
        # The blocks a host-buffer save copies, as a handoff would carry them.
        self._transfer_blocks = HandoffBlocks(vllm_config, kv_cache_config)

        logger.info("Initializing NIXL Scheduler %s", engine_id)
        if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
            logger.info("Hybrid Memory Allocator is enabled with NIXL")

        # Background thread for handling new handshake requests.
        self._nixl_handshake_listener_t: threading.Thread | None = None
        self._stop_event = threading.Event()
        # Payloads the listener serves; a republish after a wake-up updates them.
        self._handshake_data: dict[tuple[int, int], bytes] = {}
        self._registration_generation = 0

        # Requests that need to start recv/send, added by `load`, each with
        # the blocks to receive into and whether the request waits. Used to
        # make metadata passed to Worker.
        self._reqs_need_recv: dict[ReqId, tuple[RequestInfo, GPUBlocks, bool]] = {}
        self._reqs_need_save: dict[ReqId, Request] = {}
        # Reqs to send and their expiration time
        self._reqs_need_send: dict[ReqId, float] = {}
        self._reqs_in_batch: set[ReqId] = set()
        # Reqs to remove from processed set because they're not to send after
        # remote prefill or aborted.
        self._reqs_not_processed: set[ReqId] = set()

        # Heartbeat tracking: requests needing periodic lease-renewal heartbeats to
        # remote P-side, stored as ready-to-send HeartbeatInfo grouped by remote engine
        self._heartbeat_by_engine: dict[EngineId, HeartbeatInfo] = {}
        # Reverse lookup: local req_id -> (engine_id, remote_req_id) for O(1) removal
        self._heartbeat_req_engine: dict[ReqId, tuple[EngineId, ReqId]] = {}
        self._last_heartbeat_time: float = 0.0
        # Requests tracked since the last heartbeat round, sent right away.
        self._new_heartbeat_reqs: set[tuple[EngineId, ReqId]] = set()

        # Threshold to decide whether to compute kv cache locally
        # or pull from a remote node: minimum number of remote
        # tokens to amortize the xfer latencies
        self.kv_recompute_threshold: int = int(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "kv_recompute_threshold", 64
            )
        )
        # Stopping at a Mamba checkpoint lets D cache the state for later
        # turns, but D must compute the rest of the prompt. Push mode's
        # compatibility hash includes it.
        self.mamba_checkpoint_backoff = bool(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "mamba_checkpoint_backoff", False
            )
        )

        # Bi-directional KV transfer feature supports KV block
        # transfers from D node to P node
        self.is_bidirectional_kv_xfer_enabled = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "bidirectional_kv_xfer", False
            )
        )
        if (
            self.is_bidirectional_kv_xfer_enabled
            and vllm_config.cache_config.kv_cache_host_pinned
        ):
            # D->P pulls land in the producer's blocks: not validated with a
            # host-pinned KV cache yet.
            raise ValueError(
                "kv_cache_host_pinned is not supported with bidirectional_kv_xfer yet."
            )
        if self.is_bidirectional_kv_xfer_enabled and self.use_host_buffer:
            raise ValueError(
                "Bidirectional KV transfer is not supported with "
                "kv_buffer_device='cpu' (use_host_buffer=True)."
            )
        self.decoder_kv_blocks_ttl = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "decoder_kv_blocks_ttl", 480
            )
        )

        if self.is_bidirectional_kv_xfer_enabled and self.kv_recompute_threshold > 0:
            logger.info(
                "Bidirectional KV transfer is enabled and the kv "
                "recompute threshold is set to %d tokens."
                "KV blocks on D are released after a TTL of %d seconds.",
                self.kv_recompute_threshold,
                self.decoder_kv_blocks_ttl,
            )

    def shutdown(self):
        self._stop_event.set()
        if self._nixl_handshake_listener_t is not None:
            self._nixl_handshake_listener_t.join()
            self._nixl_handshake_listener_t = None

    def checkpoint_prepare(self) -> None:
        # Stop the handshake listener, which is bound to this pod's address.
        self.shutdown()
        self._side_channel_interface = next(
            (
                (name, addr.family)
                for name, addrs in psutil.net_if_addrs().items()
                for addr in addrs
                if addr.address.split("%")[0] == self.side_channel_host
            ),
            None,
        )

    def checkpoint_restore(self) -> None:
        # The next handshake metadata restarts the listener.
        kv_transfer_config = self.vllm_config.kv_transfer_config
        assert kv_transfer_config is not None and kv_transfer_config.engine_id
        self.engine_id = kv_transfer_config.engine_id
        # An interface address moves to this pod's address on the same
        # interface. A hostname is kept.
        if self._side_channel_interface is not None:
            name, family = self._side_channel_interface
            addresses = [
                addr.address.split("%")[0]
                for addr in psutil.net_if_addrs().get(name, [])
                if addr.family == family
            ]
            if self.side_channel_host not in addresses:
                routable = [
                    address
                    for address in addresses
                    if not (ip := ipaddress.ip_address(address)).is_link_local
                    and not ip.is_loopback
                ]
                if not routable:
                    raise RuntimeError(
                        f"Side-channel interface {name} has no address after restore"
                    )
                self.side_channel_host = routable[0]
        self._stop_event.clear()

    def _track_heartbeat(self, request: RequestInfo) -> None:
        """Renew the prefill's lease on the blocks this decoder will read.

        Not for a prefill reading its decoder's blocks: heartbeats are
        effectively disabled for bidirectional KV transfer."""
        params = request.kv_transfer_params
        # Only track if all required remote fields are present.
        remote_engine_id = params.get("remote_engine_id")
        remote_request_id = params.get("remote_request_id")
        host = params.get("remote_host")
        port = params.get("remote_port")
        tp_size = params.get("tp_size")
        dcp_size = params.get("dcp_size", 1)
        pp_size = params.get("pp_size", 1)
        if (
            remote_engine_id is None
            or remote_request_id is None
            or host is None
            or port is None
            or tp_size is None
        ):
            return
        if remote_engine_id not in self._heartbeat_by_engine:
            self._heartbeat_by_engine[remote_engine_id] = HeartbeatInfo(
                req_ids=set(),
                host=host,
                port=port,
                tp_size=tp_size,
                dcp_size=dcp_size,
                pp_size=pp_size,
            )
        info = self._heartbeat_by_engine[remote_engine_id]
        info.req_ids.add(remote_request_id)
        expiry = params.get("remote_blocks_expiry_time")
        extension = params.get("remote_lease_extension")
        if expiry is not None and extension:
            info.leases[remote_request_id] = (expiry, extension)
        self._heartbeat_req_engine[request.request_id] = (
            remote_engine_id,
            remote_request_id,
        )
        self._new_heartbeat_reqs.add((remote_engine_id, remote_request_id))

    def _stop_heartbeat(self, req_id: ReqId) -> None:
        """Remove *req_id* from heartbeat tracking (if tracked)."""
        if key := self._heartbeat_req_engine.pop(req_id, None):
            self._new_heartbeat_reqs.discard(key)
            engine_id, remote_id = key
            if info := self._heartbeat_by_engine.get(engine_id):
                info.req_ids.discard(remote_id)
                info.leases.pop(remote_id, None)
                if not info.req_ids:
                    # Clean up empty engines so we don't leak a key when remote dies.
                    del self._heartbeat_by_engine[engine_id]

    def set_xfer_handshake_metadata(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        """Set the KV connector handshake metadata for this connector.

        Args:
            metadata (dict): the handshake metadata to set.

        """
        encoder = msgspec.msgpack.Encoder()
        for (pp_rank, tp_rank), rank_metadata in metadata.items():
            if not isinstance(rank_metadata, NixlHandshakePayload):
                raise ValueError(
                    "NixlConnectorScheduler expects NixlHandshakePayload for "
                    "handshake metadata."
                )
            encoded = encoder.encode(rank_metadata)
            if self._handshake_data.get((pp_rank, tp_rank)) != encoded:
                # Peers must handshake again to load the changed registration.
                self._registration_generation += 1
            self._handshake_data[(pp_rank, tp_rank)] = encoded
            logger.debug(
                "PP rank %d, TP rank %d: encoded NixlHandshakePayload size: %s bytes",
                pp_rank,
                tp_rank,
                str(len(self._handshake_data[(pp_rank, tp_rank)])),
            )

        # Only start the listener when we have metadata to serve.
        if self._nixl_handshake_listener_t is None and self._handshake_data:
            ready_event = threading.Event()
            self._nixl_handshake_listener_t = threading.Thread(
                target=self._nixl_handshake_listener,
                args=(
                    self._handshake_data,
                    ready_event,
                    self._stop_event,
                    self.side_channel_host,
                    self.side_channel_port,
                ),
                daemon=True,
                name="nixl_handshake_listener",
            )
            self._nixl_handshake_listener_t.start()
            # The thread exits if it cannot bind, so do not wait forever.
            while not ready_event.wait(timeout=1):
                if not self._nixl_handshake_listener_t.is_alive():
                    self._nixl_handshake_listener_t = None
                    raise RuntimeError(
                        "NIXL handshake listener failed to bind "
                        f"{self.side_channel_host}:{self.side_channel_port}"
                    )

    @staticmethod
    def _nixl_handshake_listener(
        encoded_data: dict[tuple[int, int], Any],
        ready_event: threading.Event,
        stop_event: threading.Event,
        host: str,
        port: int,
    ):
        """Background thread for getting new NIXL handshakes."""
        # NOTE(rob): this is a simple implementation. We will move
        # to a better approach via HTTP endpoint soon.

        # Listen for new requests for metadata.
        path = make_zmq_path("tcp", host, port)
        logger.debug("Starting listening on path: %s", path)
        with zmq_ctx(zmq.ROUTER, path) as sock:
            sock.setsockopt(zmq.RCVTIMEO, 1000)
            ready_event.set()
            while True:
                try:
                    identity, _, msg = sock.recv_multipart()
                except zmq.Again:
                    if stop_event.is_set():
                        break
                    continue
                # Decode (GET_META_MSG, pp_rank, tp_rank).
                msg, target_pp_rank, target_tp_rank = msgspec.msgpack.decode(msg)
                logger.debug(
                    "Received message for pp rank %s, tp rank %s",
                    target_pp_rank,
                    target_tp_rank,
                )
                if msg != GET_META_MSG:
                    logger.warning("Connection listener got unexpected message %s", msg)
                # Echo our perf_counter so P can estimate the clock offset.
                # perf_counter is only comparable within a process, so this
                # listener must run in the same process that stamps the block
                # expiry deadline (`_reqs_need_send`).
                ts = msgspec.msgpack.encode(time.perf_counter())
                sock.send_multipart(
                    (identity, b"", encoded_data[(target_pp_rank, target_tp_rank)], ts)
                )

    def _build_save_meta(
        self,
        meta: NixlConnectorMetadata,
        scheduler_output: SchedulerOutput,
    ) -> None:
        # only called when use_host_buffer is True to build the save metadata

        # NOTE: For the prefill side, there might be a chance that an early added
        # request is a chunked prefill, so we need to check if new blocks are added
        for req_id, new_block_id_groups, _ in yield_req_data(scheduler_output):
            req_to_save = self._reqs_need_save.get(req_id)
            if req_to_save is None or new_block_id_groups is None:
                continue
            req = req_to_save

            assert req.kv_transfer_params is not None
            blocks = self._transfer_blocks(new_block_id_groups, clip_state=False)
            meta.add_new_req_to_save(
                request_id=req_id,
                local_block_ids=blocks.block_ids,
                kv_transfer_params=req.kv_transfer_params,
            )
            assert scheduler_output.num_scheduled_tokens is not None
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            is_partial = (
                req.num_computed_tokens + num_scheduled_tokens
            ) < req.num_prompt_tokens
            if not is_partial:
                # For non-partial prefills, once new req_meta is scheduled, it
                # can be removed from _reqs_need_save.
                # For partial prefill case, we will retain the request in
                # _reqs_need_save until all blocks are scheduled with req_meta.
                # Therefore, only pop if `not is_partial`.
                self._reqs_need_save.pop(req_id)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = NixlConnectorMetadata()

        # Loop through scheduled reqs and convert to ReqMeta.
        for req_id, (req, blocks, awaiting_kvs) in self._reqs_need_recv.items():
            meta.add_new_req_to_recv(
                request_id=req_id,
                local_block_ids=blocks.block_ids,
                kv_transfer_params=req.kv_transfer_params,
                local_first_blocks=blocks.first_blocks,
                awaiting_kvs=awaiting_kvs,
            )

        if self.use_host_buffer:
            self._build_save_meta(meta, scheduler_output)

        meta.reqs_to_send = self._reqs_need_send
        # Clock reference for reqs_to_send: deadlines above are in this
        # process's perf_counter domain; workers (possibly on other nodes,
        # where perf_counter has a different epoch) rebase against this.
        meta.scheduler_clock = time.perf_counter()
        meta.reqs_in_batch = self._reqs_in_batch
        meta.reqs_not_processed = self._reqs_not_processed

        # Package heartbeats, throttled by heartbeat_interval.
        if self._heartbeat_by_engine:
            now = time.perf_counter()
            if now - self._last_heartbeat_time >= self._heartbeat_interval:
                self._last_heartbeat_time = now
                meta.heartbeat_by_engine = self._heartbeat_by_engine
            elif self._new_heartbeat_reqs:
                # Renew new requests' leases now rather than at the next round:
                # a router may have held the request for most of its lease.
                for engine_id, remote_id in self._new_heartbeat_reqs:
                    info = self._heartbeat_by_engine[engine_id]
                    if (new := meta.heartbeat_by_engine.get(engine_id)) is None:
                        new = replace(info, req_ids=set(), leases={})
                        meta.heartbeat_by_engine[engine_id] = new
                    new.req_ids.add(remote_id)
                    if lease := info.leases.get(remote_id):
                        new.leases[remote_id] = lease
            self._new_heartbeat_reqs.clear()

        # Clear the list once workers start the transfers
        self._reqs_need_recv.clear()
        self._reqs_in_batch = set()
        self._reqs_not_processed = set()
        self._reqs_need_send = {}

        return meta

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        """Stop heartbeating for requests whose KV transfer completed."""
        for req_id in connector_output.finished_recving or ():
            self._stop_heartbeat(req_id)

    def has_pending_push_work(self) -> bool:
        return False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        params = request.kv_transfer_params
        if not params:
            return
        # Requests whose blocks a peer may read once they finish.
        if params.get("do_remote_decode") or (
            params.get("do_remote_prefill") and self.is_bidirectional_kv_xfer_enabled
        ):
            self._reqs_in_batch.add(request.request_id)
        if self.use_host_buffer and params.get("do_remote_decode"):
            # NOTE: when accelerator is not directly supported by Nixl,
            # prefilled blocks need to be saved to host memory before transfer.
            self._reqs_need_save[request.request_id] = request

    def on_events(self, events: Sequence[KVEvent]) -> None:
        for event in events:
            req_id = event.request_id
            # Stop heartbeating for aborted requests that never reached
            # finished_recving: normal path cleans up in update_connector_output.
            self._stop_heartbeat(req_id)
            if req_id not in self._reqs_need_send:
                # No peer reads its blocks, e.g. an aborted prefill: workers
                # stop tracking it.
                self._reqs_not_processed.add(req_id)
                self._reqs_need_save.pop(req_id, None)

    def request_finished(self, request: "Request") -> tuple[bool, None]:
        """Whether the workers report the request's blocks sent: if
        `outgoing`, which core calls first, offered them to a peer."""
        return request.request_id in self._reqs_need_send, None

    def _outgoing_transfer(
        self,
        request: RequestInfo,
        num_tokens: int,
        blocks: GPUBlocks,
        is_p_node: bool,
        **params: Any,
    ) -> OutgoingTransfer:
        """The kv_transfer_params a peer reads or receives `blocks` with,
        plus the mode's own `params`."""
        parallel_config = self.vllm_config.parallel_config
        return OutgoingTransfer(
            dict(
                do_remote_prefill=is_p_node,
                do_remote_decode=not is_p_node,
                remote_block_ids=blocks.block_ids,
                remote_engine_id=self.engine_id,
                remote_request_id=request.request_id,
                remote_host=self.side_channel_host,
                remote_port=self.side_channel_port,
                tp_size=self.transfer_tp_size,
                dcp_size=parallel_config.decode_context_parallel_size,
                pp_size=parallel_config.pipeline_parallel_size,
                remote_num_tokens=num_tokens,
                transfer_mode=self._TRANSFER_MODE,
                **params,
            )
        )
