# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side Mooncake P2P KV connector (zero ZMQ / data-plane imports)."""

import time
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    ForwardAnchoredSends,
    clip_ssm_state_blocks,
    sliding_window_transfer_blocks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    MooncakeConnectorConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    LeaseHeartbeat,
    MooncakeConnectorMetadata,
    PushReqMeta,
    ReqId,
    TransferId,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


class MooncakeConnectorScheduler:
    """Implementation of Scheduler side methods."""

    @property
    def _layerwise(self) -> bool:
        return self.connector_config.layerwise

    @property
    def _kv_lease_duration(self) -> float | None:
        return self.connector_config.kv_lease_duration

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
        *,
        connector_config: MooncakeConnectorConfig,
        enable_far: bool = True,
    ):
        self.connector_config = connector_config
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        self.kv_cache_config = kv_cache_config

        assert vllm_config.kv_transfer_config
        self.is_kv_producer: bool = (
            vllm_config.kv_transfer_config.kv_role == "kv_producer"
        )
        self.is_kv_consumer: bool = (
            vllm_config.kv_transfer_config.kv_role == "kv_consumer"
        )
        logger.info("Initializing Mooncake Transfer Engine Scheduler %s", engine_id)

        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not issubclass(g.manager_cls, FullAttentionManager)
                for g in kv_cache_config.transfer_groups
            )
        )
        # Set by `bind_kv_cache_manager`, see `_num_prefill_backoff_tokens`.
        self._kv_cache_manager: KVCacheManager | None = None
        # GDN is represented as a MambaSpec in vLLM. This Mooncake MambaSpec
        # path is currently tested with GDN; Mamba2 is not validated yet.
        self._has_mamba = kv_cache_config.has_mamba_layers
        self._bounded_replay = any(
            g.prefix_replay_tokens > 0 for g in kv_cache_config.kv_cache_groups
        )

        # Requests that need to start recv/send.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        self._reqs_need_recv: dict[ReqId, tuple[Request, list[list[int]], int]] = {}
        self._reqs_need_send: dict[ReqId, tuple[Request, list[list[int]]]] = {}
        # Reqs to remove from processed set because they're not to send after
        # remote prefill or aborted.
        self._reqs_not_processed: set[TransferId] = set()
        self._reqs_to_commit: set[TransferId] = set()
        self.far = ForwardAnchoredSends(
            kv_cache_config,
            enabled=enable_far
            and self.is_kv_producer
            and not self._layerwise
            and not vllm_config.kv_transfer_config.enable_kv_checksum
            and current_platform.is_cuda_alike(),
        )

        # D side: requests whose KV P still holds under a lease, from arrival
        # until the pull settles. A request can wait in the queue for longer
        # than the lease, so renewal cannot wait until it is scheduled.
        self._lease_reqs: dict[ReqId, tuple[EngineId, str, TransferId]] = {}
        self._last_heartbeat_time = 0.0

        self.blocks_per_sw = [
            sliding_window_transfer_blocks(g) for g in kv_cache_config.transfer_groups
        ]
        # Precompute only transfer groups that need block clipping on hot path.
        self._sw_clip_groups: tuple[tuple[int, int], ...] = (
            tuple((i, n) for i, n in enumerate(self.blocks_per_sw) if n)
            if self._is_hma_required
            else ()
        )
        sw_indices = {i for i, _ in self._sw_clip_groups}
        self._mamba_clip_groups: tuple[tuple[int, int], ...] = (
            tuple(
                (i, group.manager_config.params.num_speculative_blocks)
                for i, group in enumerate(kv_cache_config.transfer_groups)
                if i not in sw_indices
                and isinstance(group.manager_config.params, MambaManager.Params)
            )
            if (self._layerwise and self._has_mamba)
            else ()
        )
        if self._layerwise:
            self._prefill_requests: dict[str, Request] = {}
            self._pending_layerwise_sends: set[str] = set()
            self._aborted_layerwise_reqs: dict[ReqId, TransferId] = {}
            self._completed_layerwise_sends: set[str] = set()

    def get_exchange_clipped_blocks(
        self,
        block_ids: tuple[list[int], ...] | list[list[int]],
    ) -> list[list[int]]:
        """Clip sliding windows and keep only the running state on layerwise D."""
        if len(block_ids) == 0:
            return []
        if len(block_ids) == len(self.kv_cache_config.transfer_group_ids):
            selected = list(block_ids)
        else:
            selected = list(self.kv_cache_config.select_transfer_block_ids(block_ids))
        for i, n_sw in self._sw_clip_groups:
            selected[i] = selected[i][-n_sw:]
        for i, num_spec in self._mamba_clip_groups:
            selected[i] = clip_ssm_state_blocks(selected[i], num_spec)
        return selected

    @staticmethod
    def _remote_prefill_route(
        params: dict[str, Any] | None,
    ) -> tuple[EngineId, str, TransferId] | None:
        """Return (remote_engine_id, remote_bootstrap_addr, transfer_id) if valid."""
        if not params or not params.get("do_remote_prefill"):
            return None
        remote_engine_id = params.get("remote_engine_id")
        remote_bootstrap_addr = params.get("remote_bootstrap_addr")
        transfer_id = params.get("transfer_id")
        if remote_engine_id and remote_bootstrap_addr and transfer_id:
            return remote_engine_id, remote_bootstrap_addr, transfer_id
        return None

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        self._kv_cache_manager = kv_cache_manager

    def can_preempt(self, request_id: str) -> bool:
        return self.far.can_preempt(request_id)

    def _prefill_backoff(self) -> int:
        """Trailing prompt tokens the prefiller must not compute; the decoder
        recomputes them locally."""
        return max(
            1 if self._has_mamba or self._bounded_replay else 0,
            self.vllm_config.num_reprefillable_tokens,
        )

    def _num_prefill_backoff_tokens(self, num_prompt_tokens: int) -> int:
        """Trailing prompt tokens the prefiller skips and the decoder
        recomputes: `_prefill_backoff()`. With `mamba_checkpoint_backoff`, it
        is widened for a prefix-cached Mamba model down to the last checkpoint
        a local prefill would cache. Without it, D holds no prefix-cached
        state for the prompt, but its steps stay decode-only."""
        backoff = self._prefill_backoff()
        if backoff and num_prompt_tokens <= backoff:
            return 0
        # Both peers opt in to prefill the tail from the last Mamba checkpoint.
        if not self.connector_config.mamba_checkpoint_backoff:
            return backoff
        if self._kv_cache_manager is not None:
            checkpoint = self._kv_cache_manager.get_state_checkpoint_tokens(
                num_prompt_tokens - backoff + 1
            )
            if checkpoint > 0:
                return num_prompt_tokens - checkpoint
        return backoff

    def _get_remote_prefill_token_count(self, request: "Request") -> int:
        """D-side only. The number of prompt tokens to load from the prefiller:
        the prompt minus `_num_prefill_backoff_tokens()`, mirroring P's cut.

        If `remote_num_tokens` is provided in `kv_transfer_params` and
        disagrees with the mirrored cut, follow it unless a recurrent state
        sits past what this decoder must recompute."""
        num_prompt_tokens = len(request.prompt_token_ids or [])
        backoff = self._prefill_backoff()
        max_tokens = (
            num_prompt_tokens - backoff
            if backoff and num_prompt_tokens > backoff
            else num_prompt_tokens
        )
        if request.skip_reading_external_kv:
            return max_tokens
        expected = num_prompt_tokens - self._num_prefill_backoff_tokens(
            num_prompt_tokens
        )
        params = request.kv_transfer_params or {}
        remote_num_tokens = params.get("remote_num_tokens")
        if not remote_num_tokens or remote_num_tokens == expected:
            return expected
        if remote_num_tokens <= max_tokens or not self._has_mamba:
            logger.warning_once(
                "Prefiller stopped at %d of %d prompt tokens, but this decoder "
                "expected %d; outputs are correct but the transferred state may "
                "not be prefix-cached. Check that P and D run the same vLLM "
                "version, block size and speculative config.",
                remote_num_tokens,
                num_prompt_tokens,
                expected,
            )
            return min(remote_num_tokens, max_tokens)
        logger.warning_once(
            "Prefiller computed %d of %d prompt tokens, more than this decoder "
            "can load (%d) for a recurrent model; recomputing the prompt "
            "locally. Check that P and D agree on the speculative config.",
            remote_num_tokens,
            num_prompt_tokens,
            max_tokens,
        )
        return 0

    def _truncate_mamba_request_for_prefill(self, request: "Request") -> None:
        """P-side only: drop the trailing `_num_prefill_backoff_tokens()`
        prompt tokens so the prefiller stops short of what the decoder
        recomputes locally. For Mamba that is the single token needed to yield
        h(N-1), or the tail past a prefix-cache checkpoint.

        Guarded by `_p_side_truncated` to avoid repeated truncation if the
        request is preempted and rescheduled."""
        backoff = self._num_prefill_backoff_tokens(request.num_prompt_tokens)
        params = request.kv_transfer_params
        if (
            backoff
            and params is not None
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

    def on_new_request(self, request: "Request") -> None:
        params = request.kv_transfer_params
        if (
            params is not None
            and params.get("do_remote_decode")
            and self._prefill_backoff() > 0
        ):
            self._truncate_mamba_request_for_prefill(request)

        route = self._remote_prefill_route(params)
        if self._kv_lease_duration is not None and route is not None:
            self._lease_reqs[request.request_id] = route

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        # Failed pulls are reported here too.
        for req_id in connector_output.finished_recving or ():
            self._lease_reqs.pop(req_id, None)

        if not self._layerwise or not self.is_kv_producer:
            return
        # The executor aggregates ranks; defer early reports until request finish.
        for req_id in connector_output.finished_sending or ():
            request = self._prefill_requests.get(req_id)
            if req_id in self._pending_layerwise_sends or (
                request is not None and not request.is_finished()
            ):
                self._completed_layerwise_sends.add(req_id)
        finished = self._pending_layerwise_sends & self._completed_layerwise_sends
        self._pending_layerwise_sends.difference_update(finished)
        self._completed_layerwise_sends.difference_update(finished)
        connector_output.finished_sending = finished or None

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
            "MooncakeConnector get_num_new_matched_tokens: "
            "num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if not params:
            return 0, False

        if self._remote_prefill_route(params) is not None:
            # Remote prefill: get all prompt blocks from remote.
            assert not self.is_kv_producer
            count = self._get_remote_prefill_token_count(request) - num_computed_tokens
            if count > 0:
                return count, True

        # No remote prefill for this request.
        return 0, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector update_state_after_alloc: "
            "req_id=%s num_external_tokens=%s, kv_transfer_params=%s",
            request.request_id,
            num_external_tokens,
            params,
        )

        if not params:
            return

        if params.get("do_remote_prefill"):
            if self._remote_prefill_route(params) is not None:
                assert not self.is_kv_producer
                # Zero means no load, including when MultiConnector chose
                # another connector. Still notify P to release its blocks.
                unhashed_block_ids = (
                    blocks.get_unhashed_block_ids_all_groups()
                    if num_external_tokens > 0
                    else ()
                )
                local_block_ids = self.get_exchange_clipped_blocks(unhashed_block_ids)
                self._reqs_need_recv[request.request_id] = (
                    request,
                    local_block_ids,
                    num_external_tokens,
                )
                if not any(local_block_ids):
                    # This pull only releases P's blocks and never reaches
                    # finished_recving, so stop renewing the lease now.
                    self._lease_reqs.pop(request.request_id, None)
                # Only trigger 1 KV transfer per request once Mooncake claims it.
                params["do_remote_prefill"] = False
            elif not self.is_kv_producer:
                logger.warning(
                    "Got invalid KVTransferParams: %s. This "
                    "request will not utilize KVTransfer",
                    params,
                )

        elif params.get("do_remote_decode"):
            assert not self.is_kv_consumer
            if not params.get("transfer_id"):
                logger.warning("Missing transfer_id in kv_transfer_params from router!")
            elif self._layerwise:
                if (
                    request.sampling_params is None
                    or request.sampling_params.max_tokens != 1
                ):
                    raise ValueError("Layerwise requires one P output token")
                self._prefill_requests[request.request_id] = request
            else:
                # Add an empty list to worker to create event.
                self._reqs_need_send[request.request_id] = (request, [])
                self.far.track(request)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = MooncakeConnectorMetadata()

        # Loop through scheduled reqs and convert to PullReqMeta.
        if not self.is_kv_producer:
            for req_id, pending_recv in self._reqs_need_recv.items():
                req, block_ids, num_external_tokens = pending_recv
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    num_external_tokens=num_external_tokens,
                )
            self._reqs_need_recv.clear()

            # Renew every lease in one message per P engine, every
            # kv_lease_duration / 6 seconds (as NixlConnector does).
            now = time.perf_counter()
            if (
                self._lease_reqs
                and self._kv_lease_duration is not None
                and now - self._last_heartbeat_time >= self._kv_lease_duration / 6
            ):
                self._last_heartbeat_time = now
                for engine_id, bootstrap_addr, transfer_id in self._lease_reqs.values():
                    heartbeat = meta.lease_heartbeats.get(engine_id)
                    if heartbeat is None:
                        heartbeat = meta.lease_heartbeats[engine_id] = LeaseHeartbeat(
                            remote_bootstrap_addr=bootstrap_addr, transfer_ids=[]
                        )
                    heartbeat.transfer_ids.append(transfer_id)

        if not self.is_kv_consumer:
            for req_id, (req, block_ids) in self._reqs_need_send.items():
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    load_remote_cache=False,
                )
            self._reqs_need_send.clear()
            # Sent to D on the MooncakeXferResponse that reports the transfer.
            meta.kv_checksums = scheduler_output.kv_checksums_to_send or {}
            for req, prompt_blocks in self.far.arm(
                scheduler_output, self._kv_cache_manager
            ):
                assert req.kv_transfer_params is not None
                meta.reqs_to_arm[req.request_id] = (
                    req.kv_transfer_params["transfer_id"],
                    self.get_exchange_clipped_blocks(prompt_blocks),
                )
            meta.reqs_to_commit, self._reqs_to_commit = self._reqs_to_commit, set()
            meta.reqs_not_processed = self._reqs_not_processed
            self._reqs_not_processed = set()

        if self._layerwise and self.is_kv_producer:
            self._build_layerwise_meta(meta, scheduler_output)
        return meta

    def request_finished(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector request_finished, req_id=%s, request_status=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            request.status,
            params,
        )
        self._lease_reqs.pop(request.request_id, None)
        if not params or not params.get("transfer_id"):
            return False, None

        if self._remote_prefill_route(params) is not None:
            # If do_remote_prefill is still True when the request is finished,
            # update_state_after_alloc must not have been called (the request
            # must have been aborted before it was scheduled).
            # To avoid stranding the prefill blocks in the prefill instance,
            # we must add empty block_ids to _reqs_need_recv so that our
            # worker side will notify and free blocks in the prefill instance.
            assert not self.is_kv_producer
            self._reqs_need_recv[request.request_id] = (request, [], 0)
            params["do_remote_prefill"] = False
            return False, None

        if not params.get("do_remote_decode"):
            return False, None

        assert not self.is_kv_consumer

        was_armed = self.far.finish(request)
        if request.status != RequestStatus.FINISHED_LENGTH_CAPPED:
            # Cancel the handoff; layerwise sends may still read these blocks.
            self._reqs_not_processed.add(params["transfer_id"])
            if (
                self._layerwise
                and request.request_id in self._completed_layerwise_sends
            ):
                # Every rank already finished; an empty step may carry no output
                # to trigger update_connector_output again.
                self._completed_layerwise_sends.remove(request.request_id)
                return False, None
            if self._layerwise and any(block_ids):
                # Keep aborted sources allocated until the worker drains sends.
                self._pending_layerwise_sends.add(request.request_id)
                self._aborted_layerwise_reqs[request.request_id] = params["transfer_id"]
                return True, None
            if self._layerwise:
                self._completed_layerwise_sends.discard(request.request_id)
            return was_armed, None
        if was_armed:
            # The worker holds the armed send's completion until committed.
            self._reqs_to_commit.add(params["transfer_id"])
            return True, None

        # TODO: check whether block_ids actually ever be 0. If not we could
        # remove the conditional below
        delay_free_blocks = any(len(group) > 0 for group in block_ids)

        if delay_free_blocks:
            if self._layerwise:
                self._pending_layerwise_sends.add(request.request_id)
            self._reqs_need_send[request.request_id] = (
                request,
                list(self.kv_cache_config.select_transfer_block_ids(block_ids))
                if self._layerwise
                else self.get_exchange_clipped_blocks(block_ids),
            )

        return delay_free_blocks, None

    def _build_layerwise_meta(
        self, meta: MooncakeConnectorMetadata, scheduler_output: SchedulerOutput
    ) -> None:
        if scheduler_output.preempted_req_ids:
            # Reject before dispatch: a reset can also reuse D's destination.
            raise RuntimeError("Layerwise preemption recovery is not supported")
        meta.aborted_reqs = self._aborted_layerwise_reqs
        self._aborted_layerwise_reqs = {}
        meta.finished_req_ids = set(scheduler_output.finished_req_ids)
        meta.preempted_req_ids = set(scheduler_output.preempted_req_ids or ())
        for req_id in meta.finished_req_ids:
            self._prefill_requests.pop(req_id, None)
        snapshots = []
        for req_id, scheduled in scheduler_output.num_scheduled_tokens.items():
            request = self._prefill_requests.get(req_id)
            if request is None:
                continue
            computed = request.num_computed_tokens
            if computed >= request.num_prompt_tokens:
                continue
            block_state = scheduler_output.kv_connector_block_state
            blocks = block_state.get_block_ids(req_id) if block_state else None
            if blocks is None:
                raise RuntimeError("Layerwise requires scheduler block state")
            assert request.kv_transfer_params is not None
            snapshots.append(
                PushReqMeta(
                    req_id,
                    request.kv_transfer_params["transfer_id"],
                    tuple(
                        tuple(group)
                        for group in self.kv_cache_config.select_transfer_block_ids(
                            blocks
                        )
                    ),
                    computed + scheduled,
                    request.num_prompt_tokens,
                    num_computed_tokens=computed,
                )
            )
        meta.requests = tuple(snapshots)
        # P hooks require initialization before forward, including empty steps
        # that retire old state. D retains the original load scheduling policy.
        scheduler_output.has_sync_kv_loads = True
