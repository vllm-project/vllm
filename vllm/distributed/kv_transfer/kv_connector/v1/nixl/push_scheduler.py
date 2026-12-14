# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push-specific scheduler-side logic for the NIXL connector.

In push mode, scheduler-side responsibilities are:

* D side (decode): on `load`, stash registration data
  (D's identity + locally allocated block IDs) into
  `_push_pending_registrations`. The D worker drains it from
  `meta.push_registrations` next step and sends a NIXL notification to the
  P worker (no scheduler-level networking).
* P side (prefill): on `outgoing`, stash the finished block IDs
  into `_finished_request_blocks` for the lease, and into
  `_newly_finished_push_blocks` so the P worker picks them up via
  `meta.push_finished_blocks` and matches against any D registrations
  it already received via NIXL notifications.
* Both sides: `has_pending_push_work` keeps the engine main loop stepping
  while pushes are in flight. `update_connector_output` cleans up
  `_finished_request_blocks` once the WRITE completes.

A soft per-registration watchdog on the D scheduler fails requests that have
been registered but not fulfilled within a configurable timeout.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.handoff.interface import (
    GPUBlocks,
    IncomingTransfer,
    OutgoingTransfer,
    RequestInfo,
)
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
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
        # P-side: newly finished blocks (and their transfer_id) to ship to P
        # workers on next step.
        self._newly_finished_push_blocks: dict[ReqId, tuple[BlockIds, TransferId]] = {}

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

    def incoming(self, request: RequestInfo) -> IncomingTransfer | None:
        """In push mode, D doesn't pull: it registers its blocks with P and
        waits for P to write them."""
        params = request.kv_transfer_params
        if not params.get("do_remote_prefill"):
            return None
        if get_transfer_id(params) is None:
            # P can't pair with this request, so prefill it locally.
            logger.warning_once(
                "Push mode: router did not set transfer_id in "
                "kv_transfer_params; prefilling locally on D. Upgrade the "
                "router to one that sets transfer_id on both requests."
            )
            logger.debug(
                "Missing transfer_id, prefilling %s locally", request.request_id
            )
            params["do_remote_prefill"] = False
            return None
        self._track_heartbeat(request)
        return IncomingTransfer(params.get("remote_num_tokens"))

    def load(self, request: RequestInfo, num_tokens: int, blocks: GPUBlocks) -> None:
        """D stores registration data for the worker to send to P via NIXL
        notification (deferred to `build_connector_meta`)."""
        params = request.kv_transfer_params
        # In push mode D doesn't know P's blocks; P determines them from the
        # registration. ``remote_block_ids`` is seeded to an empty tuple so
        # the base scheduler's ``add_new_req_to_recv`` can build the ReqMeta
        # without a KeyError: the actual remote block IDs are learned by P
        # over the NIXL handshake at WRITE time.
        params["remote_block_ids"] = ()
        if not num_tokens:
            # Nothing to receive: a full prefix-cache hit on D, or a request
            # that finished first. No registration to stage.
            self._reqs_need_recv[request.request_id] = (request, (), (), False)
            return
        logger.debug(
            "KV PUSH mode: D node storing registration for request %s",
            request.request_id,
        )
        local_block_ids = tuple(group.block_ids for group in blocks)
        # ``remote_*`` fields are P's coordinates (from D's perspective).
        # ``decode_*`` fields are D's own info that P needs for the
        # reverse handshake before WRITE-ing.
        self._push_pending_registrations[request.request_id] = {
            "request_id": request.request_id,
            "transfer_id": params["transfer_id"],
            "decode_engine_id": self.engine_id,
            "decode_host": self.side_channel_host,
            "decode_port": self.side_channel_port,
            "decode_tp_size": (self.vllm_config.parallel_config.tensor_parallel_size),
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
        # Tracked as needing recv so the engine waits for P's WRITE completion.
        self._reqs_need_recv[request.request_id] = (request, local_block_ids, (), False)

    def request_finished(
        self,
        request: Request,
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        # Drop any pending registration deadline; the request either
        # completed or was cancelled.
        self._push_registration_deadlines.pop(request.request_id, None)
        return super().request_finished(request, block_ids)

    def outgoing(
        self, request: RequestInfo, num_tokens: int, blocks: GPUBlocks
    ) -> OutgoingTransfer | None:
        """P stores the finished blocks for its workers to write once D
        registers."""
        params = request.kv_transfer_params
        # Push connector only acts on the P-side terminal path.
        if not params.get("do_remote_decode"):
            return None
        # Without a transfer_id no D can pair with this request.
        transfer_id = get_transfer_id(params)
        if transfer_id is None:
            logger.warning_once(
                "Push mode: router did not set transfer_id in "
                "kv_transfer_params; P drops its prefilled KV and D "
                "has to prefill again. Upgrade the router to one that "
                "sets transfer_id on both requests."
            )
            logger.debug(
                "Missing transfer_id, not pushing KV for %s", request.request_id
            )
            self._reqs_not_processed.add(request.request_id)
            self._reqs_need_save.pop(request.request_id, None)
            return None

        block_ids = tuple(group.block_ids for group in blocks)
        if any(block_ids):
            logger.debug(
                "NixlPushConnector request_finished(%s) waiting for %d seconds "
                "before releasing blocks",
                request.request_id,
                self._kv_lease_duration,
            )
            self._reqs_need_send[request.request_id] = (
                time.perf_counter() + self._kv_lease_duration
            )
            # Store finished blocks for worker-level matching with D
            # registrations (via NIXL notifications).
            self._finished_request_blocks[request.request_id] = block_ids
            self._newly_finished_push_blocks[request.request_id] = (
                block_ids,
                transfer_id,
            )
        else:
            num_tokens = 0

        return OutgoingTransfer(
            dict(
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
                remote_num_tokens=num_tokens,
                transfer_mode=self._TRANSFER_MODE,
            )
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

        # P side: package newly finished blocks for P workers to match against
        # any D registrations they have received via NIXL notifications.
        if self._newly_finished_push_blocks:
            meta.push_finished_blocks = dict(self._newly_finished_push_blocks)
            self._newly_finished_push_blocks.clear()
            # Their KV checksums, sent with the WRITE's completion notif.
            meta.push_finished_kv_checksums = (
                scheduler_output.kv_checksums_to_send or {}
            )

        return meta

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
