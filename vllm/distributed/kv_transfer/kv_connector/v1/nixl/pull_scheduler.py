# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific scheduler-side logic for the NIXL connector."""

import os
import time
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.dcp_pair_exchange import (
    NixlPairModeError,
    check_pair_coverage,
    expand_sub_block_ids,
    pair_units,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    get_representative_spec_type,
    kv_lease_extension,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import AttentionSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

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
            and all(
                p in params
                for p in (
                    "remote_engine_id",
                    "remote_request_id",
                    "remote_host",
                    "remote_port",
                )
            )
        ):
            # Decode node has kv blocks for part of prefill request, so, provide them
            # as an external token count to scheduler.
            # The tokens will be loaded if not already present
            # in the prefill node local cache
            remote_num_tokens = params.get("remote_num_tokens") or 0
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
        if self.use_host_buffer and params.get("do_remote_decode"):
            # NOTE: when accelerator is not directly supported by Nixl,
            # prefilled blocks need to be saved to host memory before transfer.
            self._reqs_need_save[request.request_id] = request
        elif params.get("do_remote_prefill") or (
            params.get("do_remote_decode")
            and self.is_bidirectional_kv_xfer_enabled
            and not params.get("_remote_blocks_processed")
        ):
            if params.get("remote_block_ids"):
                if all(
                    p in params
                    for p in (
                        "remote_engine_id",
                        "remote_request_id",
                        "remote_host",
                        "remote_port",
                    )
                ):
                    # If remote_blocks and num_external_tokens = 0, we have
                    # a full prefix cache hit on the local node. We need to call
                    # send_notif in _read_blocks to free the memory on the remote node.

                    unhashed_local_block_ids: BlockIds = (
                        self._unhashed_window_block_ids(
                            blocks, params.get("remote_num_tokens")
                        )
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
                    if self._pair_mode and params.get("do_remote_prefill"):
                        self._expand_sub_blocks(params)
                        if num_external_tokens > 0:
                            self._plan_pair_exchange(
                                request,
                                local_block_ids,
                                local_num_computed_blocks,
                            )

                    # Get unhashed blocks to pull from remote. Mind that a full prefix
                    # cache hit is indicated with an empty list.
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

    def _unhashed_window_block_ids(
        self, blocks: "KVCacheBlocks", remote_num_tokens: int | None
    ) -> list[list[int]]:
        """The blocks to load (`get_unhashed_block_ids_all_groups`), with each
        sliding-window group's list ending at the block of the prefiller's last
        computed token `remote_num_tokens - 1`.

        The allocation also holds the speculative lookahead slots, which can
        open one more block past that token. The prefiller drops its lookahead
        blocks before sending (`get_exchange_clipped_blocks`) and the worker
        pairs window blocks from the end, so a local list ending one block
        later would shift every window block by one.
        """
        block_ids = blocks.get_unhashed_block_ids_all_groups()
        if not remote_num_tokens or not self._is_hma_required:
            return block_ids
        config = self.kv_cache_config
        window_groups = {
            group_id
            for group_id, n_sw in zip(
                config.transfer_group_ids, self.blocks_per_sw, strict=True
            )
            if n_sw
        }
        if not window_groups:
            return block_ids
        trimmed = []
        for g, (ids, group_blocks) in enumerate(
            zip(block_ids, blocks.blocks, strict=True)
        ):
            if g in window_groups:
                block_size = config.kv_cache_groups[g].block_size
                # Unhashed blocks are the table's tail: drop those past the end.
                past_end = len(group_blocks) - cdiv(remote_num_tokens, block_size)
                if past_end > 0:
                    unhashed_past_end = sum(
                        block.block_hash is None and not block.is_null
                        for block in group_blocks[len(group_blocks) - past_end :]
                    )
                    ids = ids[: len(ids) - unhashed_past_end]
            trimmed.append(ids)
        return trimmed

    def _expand_sub_blocks(self, params: dict[str, Any]) -> None:
        """DCP pair mode: view a prefiller's per-rank blocks, `X` times the
        local ones (a packed hybrid block scales with the per-rank state page,
        so a TP1 prefiller has 4x the tokens per block of a TP4 decoder), as `X`
        local-sized sub-blocks each, so the read map and the exchange plan
        work at the local block. The worker reads sub-block `q` of block `b`
        as flat id `X b + q` (`_sub_block_remote_meta`)."""
        remote_block_size = params.get("block_size")
        block_size = self._transfer_block_size
        if (
            params.get("remote_sub_blocks") is not None
            or remote_block_size is None
            or remote_block_size <= block_size
            or remote_block_size % block_size
        ):
            return
        remote_num_tokens = params.get("remote_num_tokens")
        if remote_num_tokens is None:
            # The tail cannot be trimmed: leave the ids unexpanded, so the
            # worker fails the request on the sub-block skew.
            return
        sub_blocks = remote_block_size // block_size
        remote_dcp_size = params.get("dcp_size") or 1
        groups = self.kv_cache_config.transfer_groups
        if (num_remote := len(params["remote_block_ids"])) != len(groups):
            # Packed hybrid caches split the state groups into a TP-dependent
            # number of groups: P/D configuration skew.
            raise NixlPairModeError(
                f"DCP pair exchange: the prefiller sent {num_remote} KV cache "
                f"groups, this decoder has {len(groups)}; set the same "
                "--packed-kv-state-groups on both"
            )
        # State groups pair by state; slot-packed groups (blocks_per_pool_block
        # > 1) hold their own token count per block on both sides: neither is
        # split.
        params["remote_block_ids"] = [
            ids
            if not issubclass(get_representative_spec_type(group), AttentionSpec)
            or getattr(group, "blocks_per_pool_block", 1) > 1
            else expand_sub_block_ids(
                ids,
                sub_blocks,
                remote_num_tokens,
                block_size * (remote_dcp_size if group.dcp_sharded else 1),
            )
            for ids, group in zip(params["remote_block_ids"], groups, strict=True)
        ]
        params["remote_sub_blocks"] = sub_blocks

    def _plan_pair_exchange(
        self,
        request: "Request",
        local_block_ids: BlockIds,
        local_num_computed_blocks: tuple[int, ...],
    ) -> None:
        """DCP pair mode: record the blocks partner ranks exchange once every
        rank has pulled `request` from a prefiller with this DCP size over a
        power of two (one exchange stage per factor of 2).

        Raises:
            NixlPairModeError: The prefiller did not advertise its DCP size, or
                computed fewer tokens or blocks than this decoder loads. That
                is P/D configuration skew, so it stops the engine instead of
                leaving rows unexchanged or zero-filling the tail.

        """
        params = request.kv_transfer_params
        assert params is not None
        remote_dcp_size = params.get("dcp_size")
        if remote_dcp_size is None:
            # The workers pair by the handshake's DCP size; without this one,
            # a pair-mode pull would go unexchanged.
            raise NixlPairModeError(
                "DCP pair exchange: the prefiller of request "
                f"{request.request_id} did not advertise its DCP size"
            )
        dcp_size = self.vllm_config.parallel_config.decode_context_parallel_size
        ratio, rest = divmod(dcp_size, remote_dcp_size)
        if rest or ratio < 2 or ratio & (ratio - 1):
            # An equal DCP size needs no exchange; the handshake rejects
            # ratios other than powers of two.
            return
        remote_block_ids = params["remote_block_ids"]
        check_pair_coverage(
            self._get_remote_prefill_token_count(request),
            params.get("remote_num_tokens"),
            remote_block_ids,
            self._pair_groups,
            remote_block_tokens=self._transfer_block_size * remote_dcp_size,
        )
        if units := pair_units(
            local_block_ids,
            local_num_computed_blocks,
            remote_block_ids,
            self._pair_groups,
            ratio=ratio,
            remote_dcp_size=remote_dcp_size,
        ):
            self._pair_plans[request.request_id] = units

    def request_finished(
        self,
        request: "Request",
        block_ids: "BlockIds",
    ) -> tuple[bool, dict[str, Any] | None]:
        """Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """
        from vllm.v1.request import RequestStatus

        # Before any early return (DCP pair mode only).
        self._drop_pair_state(request.request_id)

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

        if params.get("do_remote_prefill"):
            # If do_remote_prefill is still True when the request is finished,
            # update_state_after_alloc must not have been called (the request
            # must have been aborted before it was scheduled, e.g. via the
            # abort_immediately path used to clean up KV-transfer requests
            # rejected at the D-side serving layer).
            # To avoid stranding the prefill blocks in the prefill instance,
            # we must add empty block_ids to _reqs_need_recv so that our
            # worker side will notify and free blocks in the prefill instance.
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
            remote_num_tokens = request.num_computed_tokens
            # Drop speculative lookahead blocks past the computed tokens before
            # clipping a window, so it ends at the last computed token.
            block_ids = self.get_exchange_clipped_blocks(
                block_ids, num_tokens=remote_num_tokens
            )
            if is_p_node and os.environ.get("VLLM_K31_HDCP_CKSUM"):
                self.__dict__.setdefault("_k31_hdcp_send", {})[request.request_id] = (
                    [list(group) for group in block_ids],
                    remote_num_tokens,
                )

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
            # Per-rank tokens per transfer block, for a pair-mode decoder with
            # smaller blocks (_expand_sub_blocks).
            block_size=self._transfer_block_size or self.block_size,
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
