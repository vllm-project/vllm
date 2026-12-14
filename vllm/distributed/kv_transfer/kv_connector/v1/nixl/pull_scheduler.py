# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific scheduler-side logic for the NIXL connector."""

import time
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.handoff.interface import (
    GPUBlocks,
    IncomingTransfer,
    OutgoingTransfer,
    RequestInfo,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    kv_lease_extension,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


class NixlPullConnectorScheduler(NixlBaseConnectorScheduler):
    """Pull-specific scheduler logic (READ-based KV transfer)."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)

    def incoming(self, request: RequestInfo) -> IncomingTransfer | None:
        """A decode reads its prompt's KV from the prefill. With bidirectional
        KV transfer, a prefill also reads the KV of an earlier turn from the
        decode that produced it, if there are enough tokens to amortize the
        transfer latency."""
        params = request.kv_transfer_params
        has_remote_blocks = bool(params.get("remote_block_ids")) and all(
            p in params
            for p in (
                "remote_engine_id",
                "remote_request_id",
                "remote_host",
                "remote_port",
            )
        )
        if params.get("do_remote_prefill"):
            if not has_remote_blocks:
                logger.warning(
                    "Got invalid KVTransferParams: %s. This "
                    "request will not utilize KVTransfer",
                    params,
                )
                return None
            self._track_heartbeat(request)
            return IncomingTransfer(params.get("remote_num_tokens"))
        if (
            params.get("do_remote_decode")
            and self.is_bidirectional_kv_xfer_enabled
            and not self.use_host_buffer
            and has_remote_blocks
        ):
            return IncomingTransfer(
                params.get("remote_num_tokens") or 0,
                min_tokens=self.kv_recompute_threshold,
            )
        return None

    def load(self, request: RequestInfo, num_tokens: int, blocks: GPUBlocks) -> None:
        # Where each group's blocks start in the request, per KV cache group;
        # the worker lines up its DCP slice with the remote's from it.
        first_blocks = [0] * len(self.kv_cache_config.kv_cache_groups)
        for group in blocks:
            first_blocks[group.group_id] = group.first_block
        # No blocks: a full local prefix hit, or a request that finished
        # first. The worker then only notifies the remote to free its blocks.
        self._reqs_need_recv[request.request_id] = (
            request,
            tuple(group.block_ids for group in blocks),
            tuple(first_blocks),
            # Parked in WAITING_FOR_REMOTE_KVS only when there is
            # something to pull; a full local hit stays RUNNING.
            num_tokens > 0,
        )

    def outgoing(
        self, request: RequestInfo, num_tokens: int, blocks: GPUBlocks
    ) -> OutgoingTransfer | None:
        params = request.kv_transfer_params
        is_p_node = bool(params.get("do_remote_decode"))
        if not is_p_node and not self.is_bidirectional_kv_xfer_enabled:
            return None
        block_ids = tuple(group.block_ids for group in blocks)
        blocks_expiry_time = None
        if any(block_ids):
            # P blocks: the initial lease, extended by heartbeats. For blocks
            # pinned on D, use a simpler timeout for now instead of a lease
            # mechanism as turn2 request is client-driven.
            ttl = self._kv_lease_duration if is_p_node else self.decoder_kv_blocks_ttl
            logger.debug(
                "NIXLConnector request_finished(%s) waiting for %d seconds "
                "before releasing blocks",
                request.request_id,
                ttl,
            )
            # Lets the consumer decline reads of recycled blocks.
            blocks_expiry_time = time.perf_counter() + ttl
            self._reqs_need_send[request.request_id] = blocks_expiry_time
        else:
            num_tokens = 0
        return OutgoingTransfer(
            dict(
                do_remote_prefill=is_p_node,
                do_remote_decode=not is_p_node,
                remote_block_ids=block_ids,
                remote_engine_id=self.engine_id,
                remote_request_id=request.request_id,
                remote_host=self.side_channel_host,
                remote_port=self.side_channel_port,
                tp_size=self.transfer_tp_size,
                dcp_size=self.vllm_config.parallel_config.decode_context_parallel_size,
                pp_size=self.vllm_config.parallel_config.pipeline_parallel_size,
                remote_num_tokens=num_tokens,
                remote_blocks_expiry_time=blocks_expiry_time,
                # Heartbeat renewal amount; turn-2 D blocks have a fixed TTL.
                remote_lease_extension=(
                    kv_lease_extension(self._kv_lease_duration) if is_p_node else None
                ),
                remote_registration_generation=self._registration_generation,
                transfer_mode=self._TRANSFER_MODE,
            )
        )
