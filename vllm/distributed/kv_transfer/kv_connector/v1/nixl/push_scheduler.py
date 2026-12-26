# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push-specific scheduler-side logic for the NIXL connector.

In push mode, scheduler-side responsibilities are:

* D side (decode): on `update_state_after_alloc`, stash registration data
  (D's identity + locally allocated block IDs) into
  `_push_pending_registrations`. The D worker drains it from
  `meta.push_registrations` next step and sends a NIXL notification to the
  P worker (no scheduler-level networking).
* P side (prefill): on `request_finished`, stash the finished block IDs
  into `_finished_request_blocks` for the lease, and into
  `_newly_finished_push_blocks` so the P worker picks them up via
  `meta.push_finished_blocks` and matches against any D registrations
  it already received via NIXL notifications.
* P side with pipeline parallelism: the step after a request's last prefill
  chunk is scheduled announces its blocks early (see
  `_build_early_announce_meta`), so each PP stage can WRITE once D registers
  instead of when that step reaches it after the request finished.
* Both sides: `has_pending_push_work` keeps the engine main loop stepping
  while pushes are in flight. `update_connector_output` cleans up
  `_finished_request_blocks` once the WRITE completes.

A soft per-registration watchdog on the D scheduler fails requests that have
been registered but not fulfilled within a configurable timeout.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1 import k31_push_f1
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
    ReqId,
    TransferId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import get_transfer_id
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


class NixlPushConnectorScheduler(NixlBaseConnectorScheduler):
    """Push-specific scheduler logic (WRITE-based KV transfer).

    All P2P communication is deferred to the worker level via NIXL
    notifications. The scheduler communicates with workers only through
    the standard `build_connector_meta` / `update_connector_output`
    hooks.
    """

    _TRANSFER_MODE: str = "push"

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        if self.is_bidirectional_kv_xfer_enabled:
            raise NotImplementedError(
                "Bidirectional KV transfer is not supported for NIXL push connector."
            )

        # D-side: registration data to pass to D workers via metadata on
        # the next ``build_connector_meta`` call.
        self._push_pending_registrations: dict[ReqId, dict[str, Any]] = {}

        # D-side: track the wall-clock deadline for each registered request
        # to detect "registered but never fulfilled" failures (e.g. the P
        # node disappeared after registration). Keyed by D request_id.
        self._push_registration_deadlines: dict[ReqId, float] = {}

        # P-side: block IDs for finished requests, kept for the lease and
        # used to drive ``has_pending_push_work``.
        self._finished_request_blocks: dict[ReqId, BlockIds] = {}
        # P-side: newly finished blocks to ship to P workers on next step, and
        # the router's transfer_id of those that have one.
        self._newly_finished_push_blocks: dict[ReqId, BlockIds] = {}
        self._newly_finished_transfer_ids: dict[ReqId, TransferId] = {}

        # P-side early announcement. A stage gets a step's metadata when it
        # runs that step, so blocks shipped at request_finished reach stage s
        # about s stage-steps after the last stage sampled. Shipping them with
        # the step after the last prefill chunk lets every stage fence on its
        # own copy of that chunk and be ready when D registers.
        assert vllm_config.kv_transfer_config is not None
        self._early_announce: bool = (
            bool(
                vllm_config.kv_transfer_config.get_from_extra_config(
                    "push_early_announce",
                    vllm_config.parallel_config.pipeline_parallel_size > 1,
                )
            )
            and not self.use_host_buffer
        )
        if self._early_announce:
            logger.info(
                "NixlPushConnector: announcing prefill blocks on the step after "
                "their last chunk."
            )
        if vllm_config.kv_transfer_config.kv_role != "kv_consumer":
            k31_push_f1.log_boot("scheduler")
        # Prefill-only requests (max_tokens == 1) that may be announced early.
        self._early_candidates: dict[ReqId, Request] = {}
        # Requests whose last prefill chunk is in the step just built.
        self._early_pending: dict[ReqId, Request] = {}
        # Requests announced early -> the announced (clipped) blocks.
        self._early_announced: dict[ReqId, BlockIds] = {}
        # Early announcements to withdraw on the next step.
        self._early_revoked: set[ReqId] = set()

        # Soft watchdog timeout (seconds) for D-side registrations that
        # never receive a push completion. Defaults to the existing
        # decoder KV blocks TTL so behaviour matches the lease.
        assert vllm_config.kv_transfer_config is not None
        self._push_registration_timeout: float = float(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "push_registration_timeout",
                self.decoder_kv_blocks_ttl,
            )
        )

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        """In push mode, D doesn't pull — it registers blocks and waits.

        However, we still need to handle the do_remote_prefill case where D
        needs to know how many tokens will be pushed.
        """
        params = request.kv_transfer_params
        logger.debug(
            "NixlPushConnector get_num_new_matched_tokens: "
            "num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if params is None or not params.get("do_remote_prefill"):
            return 0, False

        actual = self._get_remote_prefill_token_count(request)
        count = actual - num_computed_tokens
        if count > 0:
            return count, True
        return 0, False

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ):
        """In push mode, D stores registration data for the worker to send
        to P via NIXL notification (deferred to `build_connector_meta`).
        """
        params = request.kv_transfer_params
        logger.debug(
            "NixlPushConnector update_state_after_alloc: "
            "num_external_tokens=%s, kv_transfer_params=%s",
            num_external_tokens,
            params,
        )

        if not params:
            return

        # P side: track the request as in-batch so the lease accounting
        # matches what the worker expects on the next step.
        if params.get("do_remote_decode"):
            self._reqs_in_batch.add(request.request_id)
            # Later tokens would change the blocks after the early announcement.
            if self._early_announce and request.max_tokens == 1:
                self._early_candidates[request.request_id] = request

        # P side with host-buffer offload: defer save to the worker.
        if self.use_host_buffer and params.get("do_remote_decode"):
            self._reqs_need_save[request.request_id] = request
            return

        # D side: only act on the first call (``do_remote_prefill`` is
        # unset on re-entry by the marker below).
        if not params.get("do_remote_prefill"):
            return

        if num_external_tokens <= 0:
            # Nothing to receive: full prefix-cache hit on D, no
            # registration to stage.
            return

        # First-pass D path: stash registration data the worker will
        # ship to P on the next ``build_connector_meta`` cycle.
        logger.debug(
            "KV PUSH mode: D node storing registration for request %s",
            request.request_id,
        )
        local_block_ids: BlockIds = blocks.get_unhashed_block_ids_all_groups()
        local_block_ids = self.get_exchange_clipped_blocks(local_block_ids)

        # ``remote_*`` fields are P's coordinates (from D's perspective).
        # ``decode_*`` fields are D's own info that P needs for the
        # reverse handshake before WRITE-ing.
        self._push_pending_registrations[request.request_id] = {
            "request_id": request.request_id,
            # None: the router set none, P pairs by base request id.
            "transfer_id": get_transfer_id(params),
            "decode_engine_id": self.engine_id,
            "decode_host": self.side_channel_host,
            "decode_port": self.side_channel_port,
            "decode_tp_size": (self.vllm_config.parallel_config.tensor_parallel_size),
            "decode_pp_size": (self.vllm_config.parallel_config.pipeline_parallel_size),
            "local_block_ids": local_block_ids,
            "remote_engine_id": params["remote_engine_id"],
            "remote_host": params["remote_host"],
            "remote_port": params["remote_port"],
            "remote_tp_size": params["tp_size"],
            "remote_pp_size": params.get("pp_size", 1),
        }
        self._push_registration_deadlines[request.request_id] = (
            time.perf_counter() + self._push_registration_timeout
        )
        # In push mode D doesn't know P's blocks; P determines them
        # from the registration. We still track the request as
        # needing recv so the engine waits for P's WRITE completion.
        # ``remote_block_ids`` is also seeded to an empty tuple so the
        # base scheduler's ``add_new_req_to_recv`` can build the
        # ReqMeta without a KeyError — the actual remote block IDs are
        # learned by P over the NIXL handshake at WRITE time.
        params["remote_block_ids"] = ()
        self._reqs_need_recv[request.request_id] = (request, local_block_ids, (), False)

        # Mark as processed so a re-entry (e.g. preemption + reschedule)
        # doesn't re-stage the registration.
        params["do_remote_prefill"] = False

    def request_finished(
        self,
        request: Request,
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Push-mode request_finished: stores blocks for workers."""
        from vllm.v1.request import RequestStatus

        params = request.kv_transfer_params
        logger.debug(
            "NixlPushConnector request_finished(%s), request_status=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            request.status,
            params,
        )
        if not params:
            return False, None

        is_p_node = bool(params.get("do_remote_decode"))

        self._early_candidates.pop(request.request_id, None)
        self._early_pending.pop(request.request_id, None)
        early_blocks = self._early_announced.pop(request.request_id, None)

        self._stop_heartbeat(request.request_id)
        # Drop any pending registration deadline; the request either
        # completed or was cancelled.
        self._push_registration_deadlines.pop(request.request_id, None)

        if params.get("do_remote_prefill"):
            # ``do_remote_prefill`` is still set, which means
            # ``update_state_after_alloc`` never ran (it would have
            # flipped this flag to False). The request was aborted
            # before it could be scheduled — e.g. rejected at the D
            # serving layer via abort_immediately. To keep P from
            # stranding the prefill blocks, we still register an empty
            # recv so the worker emits a notif that lets P free them.
            # Seed remote_block_ids so add_new_req_to_recv won't KeyError.
            params["remote_block_ids"] = ()
            self._reqs_need_recv[request.request_id] = (request, [], (), False)
            params["do_remote_prefill"] = False
            return False, None

        # Push connector only acts on the P-side terminal path; D-side
        # finishing without a remote prefill is a no-op.
        if not is_p_node:
            return False, None

        if request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            # The P worker also drops any early-announced blocks on this.
            self._reqs_not_processed.add(request.request_id)
            self._reqs_need_save.pop(request.request_id, None)
            return False, None

        delay_free_blocks = any(len(group) > 0 for group in block_ids)
        remote_num_tokens = 0
        if delay_free_blocks:
            logger.debug(
                "NixlPushConnector request_finished(%s) waiting for %d seconds "
                "before releasing blocks",
                request.request_id,
                self._kv_lease_duration,
            )
            self._reqs_need_send[request.request_id] = (
                time.perf_counter() + self._kv_lease_duration
            )

            block_ids = self.get_exchange_clipped_blocks(block_ids)
            remote_num_tokens = request.num_computed_tokens

            # Store finished blocks for worker-level matching with D
            # registrations (via NIXL notifications).
            self._finished_request_blocks[request.request_id] = block_ids
            if early_blocks != block_ids:
                if early_blocks is not None:
                    logger.warning(
                        "NixlPushConnector: blocks of %s changed after their "
                        "early announcement; re-announcing.",
                        request.request_id,
                    )
                self._newly_finished_push_blocks[request.request_id] = block_ids
                if (transfer_id := get_transfer_id(params)) is not None:
                    self._newly_finished_transfer_ids[request.request_id] = (
                        transfer_id
                    )
        elif early_blocks is not None:
            self._early_revoked.add(request.request_id)

        return delay_free_blocks, dict(
            do_remote_prefill=True,
            do_remote_decode=False,
            remote_block_ids=block_ids,
            remote_engine_id=self.engine_id,
            remote_request_id=request.request_id,
            remote_host=self.side_channel_host,
            remote_port=self.side_channel_port,
            tp_size=self.transfer_tp_size,
            dcp_size=self.vllm_config.parallel_config.decode_context_parallel_size,
            pp_size=self.vllm_config.parallel_config.pipeline_parallel_size,
            remote_num_tokens=remote_num_tokens,
            transfer_mode=self._TRANSFER_MODE,
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = super().build_connector_meta(scheduler_output)
        assert isinstance(meta, NixlConnectorMetadata)

        # Watchdog: any D-side registration whose deadline has passed without
        # a corresponding push completion is treated as failed and cleaned up.
        # The corresponding request is already tracked via _reqs_need_recv;
        # the engine layer will eventually time it out via the lease, but we
        # at least drop the stale registration so we don't keep retrying.
        now = time.perf_counter()
        # Deadlines are inserted in non-decreasing order (monotonic clock +
        # constant timeout, armed once per request), and dict insertion order
        # is preserved across key deletions, so we can stop at the first
        # not-yet-expired entry instead of scanning the whole dict.
        expired = []
        for rid, deadline in self._push_registration_deadlines.items():
            if deadline > now:
                break
            expired.append(rid)
        for rid in expired:
            self._push_registration_deadlines.pop(rid, None)
            # Avoid resending a registration that already timed out.
            self._push_pending_registrations.pop(rid, None)
            logger.warning(
                "NixlPushConnector: registration for request %s timed out "
                "after %.1fs without a push completion",
                rid,
                self._push_registration_timeout,
            )

        # D side: package pending registrations for D workers to send out.
        if self._push_pending_registrations:
            meta.push_registrations = dict(self._push_pending_registrations)
            self._push_pending_registrations.clear()

        if self._early_announce:
            self._build_early_announce_meta(meta, scheduler_output)

        # P side: package newly finished blocks for P workers to match against
        # any D registrations they have received via NIXL notifications.
        if self._newly_finished_push_blocks:
            meta.push_finished_blocks.update(self._newly_finished_push_blocks)
            self._newly_finished_push_blocks.clear()
            meta.push_finished_transfer_ids.update(self._newly_finished_transfer_ids)
            self._newly_finished_transfer_ids.clear()
            # Their KV checksums, sent with the WRITE's completion notif.
            meta.push_finished_kv_checksums = (
                scheduler_output.kv_checksums_to_send or {}
            )

        if k31_push_f1.ENABLED and meta.push_finished_blocks:
            # Decided on the scheduler's clock, so every PP stage's worker takes
            # the same arm for a request.
            now = time.time()
            meta.k31_f1_reqs = {
                r for r in meta.push_finished_blocks if k31_push_f1.f1_on(r, now)
            }

        return meta

    def _build_early_announce_meta(
        self, meta: NixlConnectorMetadata, scheduler_output: SchedulerOutput
    ) -> None:
        """Announce the blocks of requests whose last prefill chunk was in the
        previous step.

        A worker fences an announced request's WRITEs on the event recorded
        before the forward of the step that carries the announcement, which on
        each PP stage covers its part of the previous step (drafter included),
        so the pushed bytes are the ones a request_finished announcement would
        push. D registers only after the request finished, so no WRITE starts
        before then.
        """
        from vllm.v1.request import RequestStatus

        for req_id in scheduler_output.preempted_req_ids or ():
            self._early_pending.pop(req_id, None)
            if self._early_announced.pop(req_id, None) is not None:
                self._early_revoked.add(req_id)
        if self._early_revoked:
            meta.push_revoked_blocks = self._early_revoked
            self._early_revoked = set()

        kv_cache_manager = getattr(self, "_kv_cache_manager", None)
        if kv_cache_manager is not None:
            for req_id, request in self._early_pending.items():
                if (
                    request.status != RequestStatus.RUNNING
                    or request.num_computed_tokens < request.num_prompt_tokens
                ):
                    continue
                block_ids = self.get_exchange_clipped_blocks(
                    kv_cache_manager.get_block_ids_for_computed_tokens(
                        request_id=req_id,
                        num_computed_tokens=request.num_computed_tokens,
                    )
                )
                if not any(len(group) > 0 for group in block_ids):
                    continue
                self._early_announced[req_id] = block_ids
                meta.push_finished_blocks[req_id] = block_ids
                params = request.kv_transfer_params or {}
                if (transfer_id := get_transfer_id(params)) is not None:
                    meta.push_finished_transfer_ids[req_id] = transfer_id
                logger.debug("NixlPushConnector: announced %s early", req_id)
        self._early_pending.clear()

        # num_computed_tokens is advanced after this hook.
        for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            cand = self._early_candidates.get(req_id)
            if (
                cand is not None
                and cand.num_computed_tokens + num_tokens >= cand.num_prompt_tokens
            ):
                self._early_pending[req_id] = cand

    def has_pending_push_work(self) -> bool:
        # Keep the engine main loop alive while we have:
        # - finished P blocks awaiting WRITE completion, or
        # - pending D registrations the worker has not yet shipped, or
        # - newly finished blocks not yet shipped to P workers.
        return bool(self._finished_request_blocks or self._push_pending_registrations)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        """Clean up finished request blocks after push completes."""
        super().update_connector_output(connector_output)
        for req_id in connector_output.finished_sending or ():
            self._finished_request_blocks.pop(req_id, None)
        # On D side, finished_recving means the push completed; clear the
        # watchdog so we don't trip an expiration on a fulfilled request.
        for req_id in connector_output.finished_recving or ():
            self._push_registration_deadlines.pop(req_id, None)
