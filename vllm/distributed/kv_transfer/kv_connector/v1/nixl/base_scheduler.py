# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base scheduler-side logic for the NIXL connector."""

import ipaddress
import math
import os
import threading
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import msgspec
import psutil
import zmq

from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    EngineId,
    clip_ssm_state_blocks,
    sliding_window_transfer_blocks,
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
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    get_representative_spec_type,
    zmq_ctx,
)
from vllm.logger import init_logger

from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.dcp_pair_exchange import (
        PairUnit,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

# K31: pulls wait for the oldest unprocessed step's fence (see
# _k31_set_recv_fences); =0 restores the per-step fence.
_K31_PULL_EARLY_FENCE = os.environ.get("VLLM_K31_PULL_EARLY_FENCE", "1") == "1"



class NixlBaseConnectorScheduler:
    """Base implementation of Scheduler side methods shared by pull and push."""

    # Emitted in kv_transfer_params so an external router can distinguish a
    # pull (READ) producer from a push (WRITE) one. Overridden by the push
    # scheduler.
    _TRANSFER_MODE: str = "pull"

    # DCP pair mode (decoder, pull; see dcp_pair_exchange.py), set in
    # __init__. The class default keeps schedulers built without __init__
    # (unit tests) off it.
    _pair_mode: bool = False
    _transfer_block_size: int | None = None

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
        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            # Also handle unlikely SW-only model case instead of checking num_groups>1.
            and any(
                not issubclass(g.manager_cls, FullAttentionManager)
                for g in kv_cache_config.transfer_groups
            )
        )
        self._has_mamba = kv_cache_config.has_mamba_layers
        self._bounded_replay = any(
            g.prefix_replay_tokens > 0 for g in kv_cache_config.kv_cache_groups
        )

        # Set by `bind_kv_cache_manager`, see `_num_prefill_backoff_tokens`.
        self._kv_cache_manager: KVCacheManager

        logger.info("Initializing NIXL Scheduler %s", engine_id)
        if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
            logger.info("Hybrid Memory Allocator is enabled with NIXL")

        # Background thread for handling new handshake requests.
        self._nixl_handshake_listener_t: threading.Thread | None = None
        self._stop_event = threading.Event()
        # Payloads the listener serves; a republish after a wake-up updates them.
        self._handshake_data: dict[tuple[int, int], bytes] = {}
        self._registration_generation = 0

        # Requests that need to start recv/send.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        self._reqs_need_recv: dict[
            ReqId, tuple[Request, BlockIds, tuple[int, ...], bool]
        ] = {}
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

        # Blocks of each transfer group's sliding window (0 if none), used to
        # clip the local attention window.
        self.blocks_per_sw = [
            sliding_window_transfer_blocks(g) for g in kv_cache_config.transfer_groups
        ]

        # Trailing scratch slots that mamba managers co-allocate per request
        # for speculative decoding; None for non-SSM groups.
        self._ssm_spec_blocks = [
            g.manager_config.params.num_speculative_blocks
            if isinstance(g.manager_config.params, MambaManager.Params)
            else None
            for g in kv_cache_config.transfer_groups
        ]

        # Threshold to decide whether to compute kv cache locally
        # or pull from a remote node: minimum number of remote
        # tokens to amortize the xfer latencies
        self.kv_recompute_threshold: int = int(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "kv_recompute_threshold", 64
            )
        )
        # Opt-in: widen the backoff down to the last Mamba prefix-cache
        # checkpoint, see `_num_prefill_backoff_tokens`. Off by default because
        # the decoder then prefills the tail inside its decode steps. P and D
        # must agree on it (push mode's compatibility hash includes it).
        self._mamba_checkpoint_backoff = bool(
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

        self._init_pair_mode(vllm_config, kv_cache_config)

        if self.is_bidirectional_kv_xfer_enabled and self.kv_recompute_threshold > 0:
            logger.info(
                "Bidirectional KV transfer is enabled and the kv "
                "recompute threshold is set to %d tokens."
                "KV blocks on D are released after a TTL of %d seconds.",
                self.kv_recompute_threshold,
                self.decoder_kv_blocks_ttl,
            )

    def _init_pair_mode(
        self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
    ) -> None:
        """DCP pair mode (decoder, pull; kv_connector_extra_config
        `dcp_pair_exchange`): partner DCP ranks rewrite each pull's blocks
        into interleave-1 order once every rank has pulled them. Only a JSON
        true enables it, as in the worker, whose startup checks reject any
        other truthy value. A producer (kv_producer or kv_both) ignores it, as
        its workers do."""
        transfer_config = vllm_config.kv_transfer_config
        assert transfer_config is not None
        # Per-rank tokens per transfer block, as the worker computes it: the
        # LCM of the non-state transfer groups' block sizes. The engine's
        # cache_config.block_size is the smallest prefix-cacheable group's
        # block, which a smaller group (e.g. a slot-packed draft window) can
        # drag below the attention blocks that P and D pair and count.
        sizes = [
            group.block_size
            for group in kv_cache_config.transfer_groups
            if get_representative_spec_type(group) is not MambaSpec
            and not issubclass(group.manager_cls, CircularBufferManager)
        ]
        self._transfer_block_size = math.lcm(*sizes) if sizes else self.block_size
        self._pair_mode = (
            self._TRANSFER_MODE == "pull"
            and not transfer_config.is_kv_producer
            and transfer_config.get_from_extra_config("dcp_pair_exchange", False)
            is True
        )
        # The exchanged groups: the DCP-sharded attention groups, whose blocks
        # the pull matches by DCP position. Transfer-group indices, as in the
        # worker's read path.
        self._pair_groups: tuple[int, ...] = (
            tuple(
                i
                for i, group in enumerate(kv_cache_config.transfer_groups)
                if group.dcp_sharded
                and issubclass(get_representative_spec_type(group), AttentionSpec)
            )
            if self._pair_mode
            else ()
        )
        # Exchange plans, built at allocation. Ready once every rank finished
        # the pull, then emitted with the next step's connector metadata.
        self._pair_plans: dict[ReqId, list[PairUnit]] = {}
        self._pair_ready: dict[ReqId, list[PairUnit]] = {}
        # Deferred admission: a pulled request whose blocks need an exchange is
        # withheld from the scheduler's finished pulls (hidden) until the step
        # metadata carrying its exchange has been built, then released at the
        # start of the next schedule() (take_deferred_recving). The exchange
        # thus runs in a step that does not read the request's blocks, which
        # the D workers order before the next forward on the device, instead
        # of in front of the lockstep forward of the step that admits the
        # request. Only when one host can hold the whole DCP group (the
        # workers' one-host transports); otherwise deferring would only add a
        # step.
        self._pair_defer = self._pair_mode and (
            vllm_config.parallel_config.decode_context_parallel_size
            <= current_platform.device_count()
        )
        self._pair_hidden: set[ReqId] = set()
        self._pair_release: set[ReqId] = set()
        if self._pair_mode:
            logger.info(
                "NIXL DCP pair mode: partner ranks exchange the blocks of "
                "transfer groups %s after each pull from a prefiller with this "
                "DCP size over a power of two%s.",
                self._pair_groups,
                " (deferred admission)" if self._pair_defer else "",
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

    def on_new_request(self, request: "Request") -> None:
        """Track a request that may need heartbeats."""
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_decode"):
            self._truncate_request_for_prefill(request)

        # NOTE (NickLucche) This excludes request meant for P, ie heartbeats are
        # effectively disabled for Bidirectional KV transfer.
        if params is None or not params.get("do_remote_prefill"):
            return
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
        info.registration_generation = max(
            info.registration_generation,
            params.get("remote_registration_generation", 0),
        )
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

    def get_exchange_clipped_blocks(
        self,
        block_ids: BlockIds,
        clip_ssm: bool = True,
        num_tokens: int | None = None,
    ) -> BlockIds:
        """Clip a request's block lists down to the transferable blocks.

        Sliding-window groups keep only the in-window tail: the KV cache
        manager allocates blocks for the entire sequence length and cleans up
        out-of-window blocks only prior to the `request_finished_all_groups`
        hook.

        SSM groups keep only their state-bearing slot: the trailing
        speculative scratch slots and everything before the running state
        (null placeholders and the previous step's superseded state) go.

        Use this at every block-id exchange point. Pass `clip_ssm=False`
        for per-step partial lists (host-buffer save), where the SSM strip
        does not apply. Pass the computed `num_tokens` to drop speculative
        lookahead blocks first, so a window ends at the last computed token
        on both sides.
        """
        if len(block_ids) == 0:
            # No blocks to clip, e.g. a full prefix cache hit.
            return block_ids
        block_ids = self.kv_cache_config.select_transfer_block_ids(block_ids)
        if not self._is_hma_required:
            return block_ids
        # NOTE (NickLucche) This logic is currently handled at the connector level
        # because offloading connectors might want to receive the whole sequence even
        # for SWA groups. We will abstract this logic once the interface is more stable
        assert len(block_ids) == len(self.blocks_per_sw), (
            "Number of KV cache groups must match"
        )
        clipped = []
        for i, blocks in enumerate(block_ids):
            if n_sw := self.blocks_per_sw[i]:
                if num_tokens:
                    block_size = self.kv_cache_config.transfer_groups[i].block_size
                    blocks = blocks[: cdiv(num_tokens, block_size)]
                blocks = blocks[-n_sw:]
            elif (
                clip_ssm
                and blocks
                and (n_spec_blocks := self._ssm_spec_blocks[i]) is not None
            ):
                blocks = clip_ssm_state_blocks(blocks, n_spec_blocks)
            clipped.append(blocks)
        return tuple(clipped)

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

    def _prefill_backoff(self) -> int:
        """Trailing prompt tokens the prefiller must not compute; the decoder
        recomputes them locally.

        Mamba needs h(N-1) so the decoder can derive h(N) itself. DSV41's sliding
        window under bounded replay is not replayed after a P/D load, so it must
        be laid out for the token the decoder recomputes. Multi-module
        MTP needs to keep its whole lookahead window off of the prefiller, which
        would otherwise embed the unverified drafts in the MTP layer's KV cache. The
        decoder would never rebuild them, because the update is sized by the rejection
        count, which is zero for the first decode.
        """
        return max(
            1 if self._has_mamba or self._bounded_replay else 0,
            self.vllm_config.num_reprefillable_tokens,
        )

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        self._kv_cache_manager = kv_cache_manager

    def _num_prefill_backoff_tokens(self, num_prompt_tokens: int) -> int:
        """Trailing prompt tokens the prefiller skips and the decoder
        recomputes: `_prefill_backoff()`. With `mamba_checkpoint_backoff`, it
        is widened for a prefix-cached Mamba model down to the last checkpoint
        a local prefill would cache. P then backs off up to one block and sends
        a state that sits on a checkpoint; D recomputes the tail and caches
        that state, so later D-local turns of the conversation hit it. Without
        it, D holds no prefix-cached state for the prompt, but its steps stay
        decode-only."""
        backoff = self._prefill_backoff()
        if backoff and num_prompt_tokens <= backoff:
            return 0
        if not self._mamba_checkpoint_backoff:
            return backoff
        # A prefill of n tokens checkpoints at or below n - 1; shift n so the
        # cut also clears a wider backoff window (multi-module MTP).
        checkpoint = self._kv_cache_manager.get_state_checkpoint_tokens(
            num_prompt_tokens - backoff + 1
        )
        if checkpoint > 0:
            return num_prompt_tokens - checkpoint
        return backoff

    def _get_remote_prefill_token_count(self, request: "Request") -> int:
        """D-side only. The number of prompt tokens to load from the prefiller:
        the prompt minus `_num_prefill_backoff_tokens()`, mirroring P's cut.

        In pull mode P also reports its count in `remote_num_tokens`, which
        wins when the two sides disagree (e.g. a heterogeneous P that cuts at
        a different Mamba checkpoint); that only costs a prefix-cache entry.
        Push mode registers D's blocks before P finishes, so it relies on the
        mirrored cut alone."""
        num_prompt_tokens = len(request.prompt_token_ids or [])
        backoff = self._prefill_backoff()
        max_tokens = (
            num_prompt_tokens - backoff
            if backoff and num_prompt_tokens > backoff
            else num_prompt_tokens
        )
        if request.skip_reading_external_kv:
            # P doesn't truncate these, see `_truncate_request_for_prefill`.
            return max_tokens
        expected = num_prompt_tokens - self._num_prefill_backoff_tokens(
            num_prompt_tokens
        )
        params = request.kv_transfer_params or {}
        remote_num_tokens = params.get("remote_num_tokens")
        if not remote_num_tokens or remote_num_tokens == expected:
            return expected
        if remote_num_tokens <= max_tokens or not self._has_mamba:
            # Attention KV is valid for any prefix of what P computed, and a
            # recurrent state is valid exactly at P's count.
            logger.warning_once(
                "Prefiller stopped at %d of %d prompt tokens, but this decoder "
                "expected %d; outputs are correct but the transferred state may "
                "not be prefix-cached. Check that P and D run the same vLLM "
                "version, block size, speculative config and "
                "mamba_checkpoint_backoff setting.",
                remote_num_tokens,
                num_prompt_tokens,
                expected,
            )
            return min(remote_num_tokens, max_tokens)
        # The recurrent state sits past the tokens this decoder must recompute
        # and can't be rewound.
        logger.warning_once(
            "Prefiller computed %d of %d prompt tokens, more than this decoder "
            "can load (%d) for a recurrent model; recomputing the prompt "
            "locally. Check that P and D agree on the speculative config.",
            remote_num_tokens,
            num_prompt_tokens,
            max_tokens,
        )
        return 0

    def _truncate_request_for_prefill(self, request: "Request") -> None:
        """P-side only: drop the trailing `_num_prefill_backoff_tokens()`
        prompt tokens so the prefiller stops short of what the decoder
        recomputes locally. For Mamba that is the single token needed to yield
        h(N-1), or the tail past a prefix-cache checkpoint; for multi-module
        MTP it is the drafter's whole lookahead window.

        Guarded by `_p_side_truncated` to avoid repeated truncation if the
        request is preempted and rescheduled."""
        backoff = self._num_prefill_backoff_tokens(request.num_prompt_tokens)
        params = request.kv_transfer_params
        if (
            backoff
            and params is not None
            # Guard against repeated truncation after preemption/reschedule.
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
            clipped_block_id_groups = self.get_exchange_clipped_blocks(
                new_block_id_groups, clip_ssm=False
            )
            meta.add_new_req_to_save(
                request_id=req_id,
                local_block_ids=clipped_block_id_groups,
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
        for req_id, (
            req,
            block_ids,
            cached,
            awaiting_kvs,
        ) in self._reqs_need_recv.items():
            assert req.kv_transfer_params is not None
            meta.add_new_req_to_recv(
                request_id=req_id,
                local_block_ids=block_ids,
                kv_transfer_params=req.kv_transfer_params,
                local_num_computed_blocks=cached,
                awaiting_kvs=awaiting_kvs,
            )

        if self.use_host_buffer:
            self._build_save_meta(meta, scheduler_output)
        if _K31_PULL_EARLY_FENCE:
            self._k31_set_recv_fences(meta, scheduler_output)

        meta.reqs_to_send = self._reqs_need_send
        if self.__dict__.get("_k31_hdcp_send"):
            meta.k31_hdcp_cksum, self._k31_hdcp_send = self._k31_hdcp_send, {}
        # Clock reference for reqs_to_send: deadlines above are in this
        # process's perf_counter domain; workers (possibly on other nodes,
        # where perf_counter has a different epoch) rebase against this.
        meta.scheduler_clock = time.perf_counter()
        meta.reqs_in_batch = self._reqs_in_batch
        meta.reqs_not_processed = self._reqs_not_processed
        if self._pair_mode and self._pair_ready:
            # This step is the first that can promote these requests, so every
            # rank exchanges their blocks before any forward reads them.
            meta.reqs_to_pair_exchange, self._pair_ready = self._pair_ready, {}
            if self._pair_defer:
                # Their exchange is queued with this step; the next schedule()
                # may admit them (see take_deferred_recving).
                self._pair_release.update(
                    r for r in meta.reqs_to_pair_exchange if r in self._pair_hidden
                )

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

    @staticmethod
    def _k31_set_recv_fences(
        meta: NixlConnectorMetadata, scheduler_output: SchedulerOutput
    ) -> None:
        """VLLM_K31_PULL_EARLY_FENCE: let this step's pulls wait for the fence
        of the oldest step not yet processed instead of this step's own fence.

        With overlapping batches the scheduler returns a request's blocks to the
        pool only after the outputs of every step that ran it were processed
        (Scheduler.defer_block_free), and blocks a pull writes are not zeroed by
        the worker (skip_zeroing_group_ids). So all earlier GPU work on the
        pull's blocks was enqueued before the oldest unprocessed step, whose
        pre-forward event is usually done already when this step launches: the
        READ posts at once instead of one step later (port of the Mooncake
        store's start_loads_early fence, load_start.py). A pull into a block
        that this step's copy-on-write copy writes keeps its own step's fence.
        """
        meta.k31_step_seq = scheduler_output.step_seq
        fence_seq = scheduler_output.oldest_unprocessed_step_seq
        if fence_seq is None or not meta.reqs_to_recv:
            return
        cow_dst = {
            c.dst_block_id for c in (scheduler_output.kv_cache_block_copies or ())
        }
        for req_id, req_meta in meta.reqs_to_recv.items():
            if cow_dst and any(
                b in cow_dst for group in req_meta.local_block_ids for b in group
            ):
                continue
            meta.k31_recv_fence_seq[req_id] = fence_seq

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        """Stop heartbeating for requests whose KV transfer completed."""
        withheld = []
        for req_id in connector_output.finished_recving or ():
            self._stop_heartbeat(req_id)
            # A pull completes once, on every rank. A failed pull drops its
            # plan: the request recomputes from token 0 or fails. A pull
            # re-reported by take_deferred_recving has no plan left.
            if (
                self._pair_mode
                and (units := self._pair_plans.pop(req_id, None))
                and req_id not in connector_output.failed_recving
            ):
                self._pair_ready[req_id] = units
                if self._pair_defer:
                    withheld.append(req_id)
        if withheld:
            # The scheduler sees these pulls finish once their exchange is
            # queued (take_deferred_recving), not now. In place: MultiConnector
            # passes the same output to every child.
            assert connector_output.finished_recving is not None
            connector_output.finished_recving.difference_update(withheld)
            self._pair_hidden.update(withheld)

    def take_deferred_recving(self) -> set[ReqId]:
        """Pulls to report finished now: withheld ones whose exchange went out
        with the last built step metadata, or whose request finished first
        (the scheduler frees their blocks on this report)."""
        if not self._pair_mode or not self._pair_release:
            return set()
        ready, self._pair_release = self._pair_release, set()
        self._pair_hidden -= ready
        return ready

    def _drop_pair_state(self, req_id: ReqId) -> None:
        """Pair mode, a finished request: its blocks are freed when its pull
        ends, or at once, so its exchange must not run. A withheld pull is
        reported at the next schedule() so the scheduler frees the blocks it
        kept for the unfinished pull."""
        if not self._pair_mode:
            return
        self._pair_plans.pop(req_id, None)
        self._pair_ready.pop(req_id, None)
        if req_id in self._pair_hidden:
            self._pair_release.add(req_id)

    def has_pending_push_work(self) -> bool:
        return False

    ############################################################
    # Abstract methods that subclasses must implement
    ############################################################

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        raise NotImplementedError

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        raise NotImplementedError

    def request_finished(
        self,
        request: "Request",
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        raise NotImplementedError
