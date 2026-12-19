# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific scheduler-side logic for the NIXL connector."""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, yield_req_data
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    kv_lease_extension,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

_REMOTE_FIELDS = ("remote_engine_id", "remote_request_id", "remote_host", "remote_port")


@dataclass
class _HostStaging:
    """Track which rows survive a successful READ until the first forward."""

    request: "Request"
    blocks: tuple["KVCacheBlock", ...]
    ready: set[int]
    table: list[int] = field(default_factory=list)

    def invalidate(self) -> None:
        # The next full table may reuse IDs with different contents.
        self.blocks = ()
        self.ready.clear()
        self.table.clear()


class NixlPullConnectorScheduler(NixlBaseConnectorScheduler):
    """Pull-specific scheduler logic (READ-based KV transfer)."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # Only live bidirectional requests need the full table across steps.
        self._host_staging: dict[str, _HostStaging] = {}
        # Keep hints across interleaved turns without retaining requests or leases.
        self._recent_host_prefixes: deque[dict[int, bytes]] = deque(maxlen=8)
        if self._bidirectional_host:
            if vllm_config.scheduler_config.async_scheduling:
                raise ValueError(
                    "Bidirectional host staging requires async scheduling disabled."
                )
            pc = vllm_config.parallel_config
            if (
                not current_platform.is_cuda()
                or len(kv_cache_config.kv_cache_groups) != 1
                or len(kv_cache_config.transfer_groups) != 1
                or self._bounded_replay
                or kv_cache_config.transfer_groups[0].manager_cls
                is not FullAttentionManager
                or vllm_config.speculative_config is not None
                or pc.tensor_parallel_size != 1
                or pc.pipeline_parallel_size != 1
                or pc.decode_context_parallel_size != 1
                or pc.prefill_context_parallel_size != 1
            ):
                raise NotImplementedError(
                    "Bidirectional NIXL host staging requires CUDA, one full-attention "
                    "group per engine, no sharding and no speculative decoding."
                )

    @property
    def _bidirectional_host(self) -> bool:
        return self.use_host_buffer and self.is_bidirectional_kv_xfer_enabled

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        """For remote prefill, pull all prompt blocks from remote
        asynchronously relative to engine execution.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the
              external KV cache beyond what is already computed.
            * true if the external KV cache tokens will be loaded
              asynchronously (between scheduler steps).

        """
        params = request.kv_transfer_params
        logger.debug(
            "NIXLConnector get_num_new_matched_tokens: "
            "num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if params is not None and params.get("do_remote_prefill"):
            # Remote prefill: get all prompt blocks from remote.
            actual = self._get_remote_prefill_token_count(request)
            count = actual - num_computed_tokens
            if count > 0:
                return count, True

        if (
            params is not None
            and params.get("do_remote_decode")
            and params.get("remote_block_ids")
            # A resumed host request has already consumed its remote lease.
            and not (
                self._bidirectional_host and params.get("_remote_blocks_processed")
            )
            and all(p in params for p in _REMOTE_FIELDS)
        ):
            # Decode node has kv blocks for part of prefill request, so, provide them
            # as an external token count to scheduler.
            # The tokens will be loaded if not already present
            # in the prefill node local cache
            remote_num_tokens = params.get("remote_num_tokens") or 0
            if (
                self._bidirectional_host
                and remote_num_tokens > request.num_prompt_tokens
            ):
                # The worker pairs the *tail* of the remote table with the
                # uncached suffix. A shorter follow-up would shift positions.
                # Let allocation send a release without reading any rows.
                return 0, False
            count = (
                min(remote_num_tokens, request.num_prompt_tokens) - num_computed_tokens
            )
            if count > 0:
                # Check kv_recompute_threshold: skip pull if
                # remote tokens are below the threshold.
                if (
                    self.kv_recompute_threshold > 0
                    and count < self.kv_recompute_threshold
                ):
                    logger.debug(
                        "Skipping remote pull for %s: %d remote tokens < threshold %d",
                        request.request_id,
                        count,
                        self.kv_recompute_threshold,
                    )
                    return 0, False
                return count, True

        # No remote prefill for this request.
        return 0, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        params = request.kv_transfer_params
        logger.debug(
            "NIXLConnector update_state_after_alloc: "
            "num_external_tokens=%s, kv_transfer_params=%s",
            num_external_tokens,
            params,
        )

        if not params:
            return

        if params.get("do_remote_decode") or (
            params.get("do_remote_prefill") and self.is_bidirectional_kv_xfer_enabled
        ):
            self._reqs_in_batch.add(request.request_id)
        if (
            self.use_host_buffer
            and params.get("do_remote_decode")
            and not self.is_bidirectional_kv_xfer_enabled
        ):
            self._reqs_need_save[request.request_id] = request
            return
        if params.get("do_remote_prefill") or (
            params.get("do_remote_decode")
            and self.is_bidirectional_kv_xfer_enabled
            and not params.get("_remote_blocks_processed")
        ):
            if params.get("remote_block_ids"):
                if all(p in params for p in _REMOTE_FIELDS):
                    # If remote_blocks and num_external_tokens = 0, we have
                    # a full prefix cache hit on the local node. We need to call
                    # send_notif in _read_blocks to free the memory on the remote node.

                    unhashed_local_block_ids: BlockIds = (
                        blocks.get_unhashed_block_ids_all_groups()
                        if num_external_tokens > 0
                        else ()
                    )
                    local_block_ids = self.get_exchange_clipped_blocks(
                        unhashed_local_block_ids
                    )
                    # Blocks covered by the local prefix cache, per KV cache group.
                    # Each count fixes where that group's DCP slice starts, which the
                    # worker needs to line up with the remote's slice.
                    local_num_computed_blocks = blocks.get_num_hashed_blocks_per_group()

                    if self._bidirectional_host:
                        # READ writes directly to the staging rows. An APC hit
                        # can skip staging only for an unchanged full row.
                        ready = set(local_block_ids[0]) if local_block_ids else set()
                        rows = tuple(blocks.blocks[0])
                        for i, block in enumerate(rows):
                            if (
                                block.block_hash is not None
                                and block.block_hash_num_tokens
                                == (i + 1) * self.block_size
                                and any(
                                    prefix.get(block.block_id) is block.block_hash
                                    for prefix in reversed(self._recent_host_prefixes)
                                )
                            ):
                                ready.add(block.block_id)
                        self._host_staging[request.request_id] = _HostStaging(
                            request, rows, ready
                        )
                    self._reqs_need_recv[request.request_id] = (
                        request,
                        local_block_ids,
                        local_num_computed_blocks,
                        # Parked in WAITING_FOR_REMOTE_KVS only when there is
                        # something to pull; a full local hit stays RUNNING.
                        num_external_tokens > 0,
                    )

                else:
                    logger.warning(
                        "Got invalid KVTransferParams: %s. This "
                        "request will not utilize KVTransfer",
                        params,
                    )
            else:
                assert num_external_tokens == 0
            # Only trigger 1 KV transfer per request.
            params["do_remote_prefill"] = False
            params["_remote_blocks_processed"] = True

        # A first-turn P also publishes its prefix, without a preceding READ.
        if (
            self._bidirectional_host
            and params.get("do_remote_decode")
            and request.request_id not in self._host_staging
        ):
            self._host_staging[request.request_id] = _HostStaging(request, (), set())

    def _build_save_meta(
        self,
        meta: "NixlConnectorMetadata",
        scheduler_output: "SchedulerOutput",
    ) -> None:
        if not self.is_bidirectional_kv_xfer_enabled:
            return super()._build_save_meta(meta, scheduler_output)
        if scheduler_output.preempted_req_ids:
            self._recent_host_prefixes.clear()
            for rid in scheduler_output.preempted_req_ids:
                if (state := self._host_staging.get(rid)) is not None:
                    state.invalidate()
        if not self._host_staging:
            return
        for req_id, groups, full in yield_req_data(scheduler_output):
            state = self._host_staging.get(req_id)
            if state is None:
                continue
            req, table, incoming = state.request, state.table, state.ready
            start = req.num_computed_tokens
            end = start + scheduler_output.num_scheduled_tokens[req_id]
            first = start // self.block_size
            stop = (end + self.block_size - 1) // self.block_size
            if full:
                assert groups is not None
                if req.has_failed_kv_load:
                    # A failed READ may have released the original allocation.
                    state.invalidate()
                table[:] = groups[0]
                dirty = [b for b in table[:first] if b not in incoming]
                # A future resume may reuse physical IDs with new contents.
                incoming.clear()
            else:
                if groups:
                    table.extend(groups[0])
                dirty = []
            # A new chunk or decode step can overwrite a partial row without
            # allocating a new block. Stage every row touched by this forward.
            assert stop <= len(table)
            dirty.extend(table[first:stop])
            if dirty:
                assert req.kv_transfer_params is not None
                meta.add_new_req_to_save(req_id, (dirty,), req.kv_transfer_params)

    def request_finished(
        self,
        request: "Request",
        block_ids: "BlockIds",
    ) -> tuple[bool, dict[str, Any] | None]:
        """Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """
        from vllm.v1.request import RequestStatus

        staging = self._host_staging.pop(request.request_id, None)

        params = request.kv_transfer_params
        logger.debug(
            "NIXLConnector request_finished(%s), request_status=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            request.status,
            params,
        )
        if not params:
            return False, None

        is_p_node = bool(params.get("do_remote_decode"))
        is_d_node = not is_p_node

        # Stop heartbeating for aborted requests that never reached finished_recving:
        # normal path cleans up in update_connector_output.
        self._stop_heartbeat(request.request_id)

        unstarted_pull = (
            self._bidirectional_host
            and is_p_node
            and request.status
            in (RequestStatus.FINISHED_ABORTED, RequestStatus.FINISHED_ERROR)
            and not params.get("_remote_blocks_processed")
            and params.get("remote_block_ids")
            and all(params.get(key) for key in _REMOTE_FIELDS)
        )
        if params.get("do_remote_prefill") or unstarted_pull:
            # An unscheduled D owes P a release. Likewise, routing a follow-up
            # to P consumes D's one-shot export even if P never starts its READ.
            # An empty receive only notifies the peer, without awaiting KV.
            self._reqs_need_recv[request.request_id] = (request, [], (), False)
            params["do_remote_prefill"] = False
            return False, None

        if is_d_node and not self.is_bidirectional_kv_xfer_enabled:
            return False, None

        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            # Also include the case of a P/D Prefill request with immediate
            # block free (eg abort). Stop tracking this request.
            self._reqs_not_processed.add(request.request_id)
            # Clear _reqs_need_save if a request is aborted as partial prefill.
            self._reqs_need_save.pop(request.request_id, None)
            return False, None

        if self._bidirectional_host and staging is None:
            # Local-only requests have no staged KV or remote reader. Also
            # retire any invalid transfers already registered with the worker.
            if params.get("_remote_blocks_processed"):
                self._reqs_not_processed.add(request.request_id)
            return False, None

        if is_d_node and staging is not None and block_ids:
            # Only a completed request can seed this hint. Retain hash
            # objects themselves, never an object ID or just a physical ID.
            # Partial blocks and changed allocations must be copied again.
            complete = request.num_computed_tokens // self.block_size
            prefix: dict[int, bytes] = {
                b.block_id: b.block_hash
                for i, (b, used, exported) in enumerate(
                    zip(staging.blocks, staging.table, block_ids[0])
                )
                if i < complete
                and b.block_id == used == exported
                and b.block_hash is not None
                and b.block_hash_num_tokens == (i + 1) * self.block_size
            }
            self._recent_host_prefixes.append(prefix)
        # TODO: check whether block_ids actually ever be 0. If not we could
        # remove the conditional below
        delay_free_blocks = any(len(group) > 0 for group in block_ids)
        remote_num_tokens = 0
        blocks_expiry_time = None
        if delay_free_blocks:
            # Prefill request on remote. It will be read from D upon completion
            request_kv_blocks_ttl = self._kv_lease_duration
            if is_d_node:
                # For blocks pinned on D, use a simpler timeout for now instead of a
                # lease mechanism as turn2 request is client-driven.
                request_kv_blocks_ttl = self.decoder_kv_blocks_ttl
            logger.debug(
                "NIXLConnector request_finished(%s) waiting for %d seconds "
                "before releasing blocks",
                request.request_id,
                request_kv_blocks_ttl,
            )
            # Lets the consumer decline reads of recycled blocks. P blocks: the
            # initial lease, extended by heartbeats; D blocks: the turn-2 TTL.
            blocks_expiry_time = time.perf_counter() + request_kv_blocks_ttl
            self._reqs_need_send[request.request_id] = blocks_expiry_time
            # NOTE HMA will "mark" empty/null blocks in groups with 0s (eg SWA ones),
            # trimming down after allocating for the whole sequence length. Empty
            # blocks are always at the start of the list.
            # Here we "unpad" blocks to send the actual remote blocks to be read.
            block_ids = self.get_exchange_clipped_blocks(block_ids)

            remote_num_tokens = request.num_computed_tokens

        return delay_free_blocks, dict(
            do_remote_prefill=is_p_node,
            do_remote_decode=is_d_node,
            remote_block_ids=block_ids,
            remote_engine_id=self.engine_id,
            remote_request_id=request.request_id,
            remote_host=self.side_channel_host,
            remote_port=self.side_channel_port,
            tp_size=self.transfer_tp_size,
            dcp_size=self.vllm_config.parallel_config.decode_context_parallel_size,
            pp_size=self.vllm_config.parallel_config.pipeline_parallel_size,
            remote_num_tokens=remote_num_tokens,
            remote_blocks_expiry_time=blocks_expiry_time,
            # Heartbeat renewal amount; turn-2 D blocks have a fixed TTL.
            remote_lease_extension=(
                kv_lease_extension(self._kv_lease_duration) if is_p_node else None
            ),
            remote_registration_generation=self._registration_generation,
            transfer_mode=self._TRANSFER_MODE,
        )
