# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push-specific (WRITE) worker-side logic for the NIXL connector.

A dedicated `nixl-push-writer` thread owns all push-related NIXL ops:
calls `get_new_notifs` (routing PUSH_REG internally; HB / completion
notifs are forwarded to the engine main thread), sends PUSH_REG via
`send_notif`, matches D registrations with P finished blocks, and
issues WRITE transfers via `make_prepped_xfer` / `transfer`.

The engine main thread feeds the writer through queues:
`_reg_send_inbox` (D-side regs to send), `_finished_blocks_inbox`
(P-side blocks from metadata) and `_pending_completion_notifs`
(non-PUSH_REG notifs forwarded back for HB / completion accounting).
The handshake-completion callback feeds `_deferred_push_inbox` with
matched pushes whose P→D handshake has finished so the writer can
(re-)issue the WRITE without ever blocking on the network.

Wake model: the writer self-polls every
`_PUSH_WRITER_POLL_INTERVAL_MS` only while it has unmatched
`_push_finished_blocks` (i.e. P-side blocks waiting for a D PUSH_REG
notif that has no other wake source). All other progress is
event-driven: the engine main thread sets `_push_writer_wake` from
`start_load_kv` (when handing it new work) and from `get_finished`
(so each engine step gives the writer a chance to drain NIXL notifs);
the handshake-completion callback sets the same event after a deferred
PUSH_REG send or a deferred push WRITE has been queued. When a request's
lease expires (the base worker reports it via `done_sending`) or the WRITE completes,
`get_finished` enqueues an eviction onto `_evict_finished_inbox` so
the writer drops any leftover `_push_finished_blocks` /
`_pending_d_registrations` and stops self-polling.

K31 push recovery (`VLLM_K31_PUSH_RECOVER`, default on, "0" = off): see the
block comment above `_K31_PUSH_RECOVER` and `_K31RegState`.
"""

import os
import queue
import threading
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any

import msgspec

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1 import k31_push_f1, step_fence
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import k31_harden
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
    _is_remote_disconnect,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    HB_NOTIF_PREFIX,
    KV_CHECKSUM_NOTIF_PREFIX,
    PUSH_REG_NOTIF_PREFIX,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    RemoteMeta,
    ReqId,
    ReqMeta,
    TransferHandle,
    TransferId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    ReadSpec,
    _is_attention_spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import get_base_request_id
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews

logger = init_logger(__name__)

# Writer-thread poll cadence while there is in-flight push state. When
# fully idle, the writer blocks on a wake event signalled by the engine
# main thread (start_load_kv / get_finished). Smaller -> lower latency
# while active, slightly more CPU.
_PUSH_WRITER_POLL_INTERVAL_MS = 1.0
# Interval (s) between warnings about expired leases held for in-flight WRITEs.
_HELD_LEASE_WARNING_INTERVAL_S = 30.0

# --- K31 push recovery ------------------------------------------------------ #
# VLLM_K31_PUSH_RECOVER (default on, "0" restores the old behaviour).
#
# Incident (12-11 runs oursA3/A4): an RDMA fabric fault made NIXL/UCX endpoints
# fail with NIXL_ERR_REMOTE_DISCONNECT. Push mode had no recovery: the dead
# endpoints stayed registered, every later PUSH_REG (D) and WRITE (P) to that
# peer failed, D kept the requests in WAITING_FOR_REMOTE_KVS forever (holding
# their blocks and heartbeating P's leases alive), P kept the blocks pinned,
# and the deployment deadlocked. With recovery on:
#
# * Peer invalidation, per remote engine on this worker only (the agent pair
#   that failed; other peers are untouched): any failed WRITE / PUSH_REG /
#   heartbeat marks the engine dead. P drops its NIXL state once no WRITE to
#   it is being submitted or is outstanding; D drops its notif-only agents
#   (engine info kept). The next push / PUSH_REG re-handshakes, which creates
#   fresh endpoints. Repeat invalidations back off (1 s doubling to 30 s), as
#   the pull path's VLLM_NIXL_RELEASE_FAILED_PEER does.
# * P: a WRITE that never reached the wire (handshake or descriptor prep
#   failed) is retried to those D ranks only, after the re-handshake, at most
#   VLLM_K31_PUSH_RECOVER_RETRIES times. A WRITE that was posted and failed is
#   never re-written: its completion notif may still have reached D, which
#   may then already be decoding in those blocks. Such a request (or one D
#   cancelled, or one out of retries) is released at once (no wait for the
#   lease) once none of its WRITEs is being submitted or outstanding, and P
#   sends D a PUSH_ABORT ("this worker will not write this request again").
# * D: a PUSH_REG is re-sent to the P ranks it missed only, after the
#   re-handshake, at most VLLM_K31_PUSH_RECOVER_RETRIES times. Then the receive
#   fails (kv_load_failure_policy, exactly as a failed pull read): at once if
#   no P worker can write into its blocks (no rank got the PUSH_REG and each P
#   rank writes only to this D rank); else D sends PUSH_CANCEL to the P ranks
#   that got it and fails the receive once each of them has either completed
#   its WRITE or answered with PUSH_ABORT, so no WRITE can land in blocks the
#   scheduler has freed. A PUSH_ABORT from a producer also fails the receive
#   once every expected producer has completed or aborted.
# * Completion notifs are counted once per sender, so a duplicate can never
#   make D finish early.
# Counters (cumulative, logged every 30 s while they change) and per-event
# warnings (rate limited) use the "NIXL push recovery" prefix.
_K31_PUSH_RECOVER = os.environ.get("VLLM_K31_PUSH_RECOVER", "1") != "0"
_K31_RECOVER_RETRIES = max(0, int(os.environ.get("VLLM_K31_PUSH_RECOVER_RETRIES", "6")))
_K31_RECOVER_MIN_BACKOFF_S = 1.0
_K31_RECOVER_MAX_BACKOFF_S = 30.0
_K31_RECOVER_LOG_INTERVAL_S = 30.0
_K31_RECOVER_EVENT_LOG_INTERVAL_S = 5.0
# How long P remembers a cancelled request (to drop a late announcement).
_K31_CANCEL_TTL_S = 600.0
_K31_PX_SEND_ATTEMPTS = 3
# How long P keeps trying to deliver a PUSH_ABORT while the D engine is dead or
# being re-handshaked. D's own bound (the recv watchdog's quarantine, 185 s with
# the R2 recipe) ends its wait otherwise; delivering the abort ends it sooner.
_K31_PX_DEADLINE_S = float(os.environ.get("VLLM_K31_PUSH_ABORT_DEADLINE_S", "150"))
# D -> P: PUSH_CANCEL + msgpack({request_id (D's), decode_engine_id, decode_*}).
K31_PUSH_CANCEL_PREFIX = b"K31PC:"
# P -> D: PUSH_ABORT + "<D request id>:<P world size>".
K31_PUSH_ABORT_PREFIX = b"K31PX:"


def _k31_name(agent: Any) -> str:
    return agent.decode() if isinstance(agent, bytes) else str(agent)


# P: (req_id, blocks, registration, D ranks or None for all, not_before).
_K31Retry = tuple[str, BlockIds, dict[str, Any], set[Any] | None, float]


@dataclass
class _K31RegState:
    """D writer: delivery state of one request's PUSH_REG."""

    engine_id: str
    # P ranks the PUSH_REG reached, and their agent names.
    delivered: dict[Any, str] = field(default_factory=dict)
    # P ranks whose send raised: it may still have reached them (an RC
    # transport error can lose the ACK of a delivered message), so they count
    # as reached when deciding whether a P WRITE can still land.
    maybe: dict[Any, str] = field(default_factory=dict)
    # P ranks it must still reach.
    missing: set[Any] = field(default_factory=set)
    # Every rank / agent it was addressed to.
    agents: dict[Any, str] = field(default_factory=dict)
    attempts: int = 0
    next_try: float = 0.0


class NixlPushConnectorWorker(NixlBaseConnectorWorker):
    """Push-specific (WRITE) worker logic. See module docstring."""

    # Distinguishes push from pull in the NIXL compatibility hash.
    _TRANSFER_MODE: str = "push"

    # With UCX worker threads, posting a large WRITE waits on them.
    _DEFAULT_NUM_THREADS: int = 0

    _supports_pp_hma = True

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        if vllm_config.cache_config.kv_cache_host_pinned:
            # Pushes write into the decoder's recycled blocks zero-copy too: only
            # the pull mode has been validated with a host-pinned KV cache.
            raise ValueError(
                "kv_cache_host_pinned is not supported with the NIXL push mode yet."
            )
        super().__init__(vllm_config, engine_id, kv_cache_config)

        # Heartbeat handshakes to a PP-sharded producer must be notif-only,
        # like the PUSH_REG path.
        self._hb_handshake_notif_only = True

        # Push-specific state.
        # P-side: outgoing WRITE handles awaiting completion, keyed by
        # request_id. Mutated by writer (submit) and main thread
        # (``_pop_done_transfers``); guarded by
        # ``_sending_transfers_lock``.
        self._sending_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        self._send_failures: set[ReqId] = set()
        self._sending_transfers_lock = threading.Lock()

        # Writer-thread owned matching state.
        # P-side: finished request blocks received from scheduler metadata
        # that have not yet been matched with an incoming D registration.
        self._push_finished_blocks: dict[ReqId, BlockIds] = {}
        # P-side: the router's transfer_id of finished requests (absent when
        # the router set none: those pair by base request id), and their KV
        # checksums, sent on their WRITE completion notifs. The main thread
        # sets both before queueing the blocks; the writer drops them on
        # eviction.
        self._push_transfer_ids: dict[ReqId, TransferId] = {}
        self._push_kv_checksums: dict[ReqId, bytes] = {}
        # P-side: D registrations received via NIXL notification that have
        # not yet been matched with a finished P request.
        self._pending_d_registrations: dict[ReqId, dict[str, Any]] = {}
        # Requests being submitted or with WRITEs in flight -> destination
        # engine. Guarded by ``_sending_transfers_lock``.
        self._inflight_pushes: dict[ReqId, EngineId] = {}
        self._next_held_lease_check = 0.0
        # Step fences (step_fence): the main thread adds, the writer pops. D: a
        # PUSH_REG leaves once its event is done (held ones wait in
        # `_fenced_regs`). P: a request's WRITEs wait for its event.
        self._reg_fences: dict[ReqId, Any] = {}
        self._fenced_regs: list[tuple[str, dict[str, Any]]] = []
        self._push_fences: dict[ReqId, Any] = {}
        # K31 VLLM_K31_PUSH_F1 (P): requests on the F1 path (main thread adds,
        # writer discards; both under _sending_transfers_lock). Writer-only:
        # WRITE handles the probe saw done, whether an F1 WRITE is still in
        # flight, and pushes held (not blocked) on a pending source fence.
        self._k31_f1_reqs: set[ReqId] = set()
        self._k31_f1_done_h: set[int] = set()
        self._k31_f1_pending = False
        self._k31_src_held: list[tuple[str, BlockIds, dict[str, Any]]] = []
        self._k31_src_held_t0: dict[ReqId, float] = {}
        if self.kv_transfer_config.kv_role != "kv_consumer":
            k31_push_f1.log_boot("worker")

        # Cross-thread channels.
        self._reg_send_inbox: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        # ``None`` blocks withdraw the request's earlier entry.
        self._finished_blocks_inbox: queue.Queue[tuple[str, BlockIds | None]] = (
            queue.Queue()
        )
        self._pending_completion_notifs: queue.Queue[bytes] = queue.Queue()
        # D-side, main thread: KV checksums received on completion notifs,
        # reported by the get_transfer_results that drains the notifs.
        self._received_kv_checksums: dict[ReqId, bytes] = {}
        # Main thread → writer: req_ids whose lease has expired or whose
        # WRITE has completed. Writer drops them from
        # ``_push_finished_blocks`` so an unmatched entry doesn't keep the
        # writer busy-polling forever.
        self._evict_finished_inbox: queue.Queue[str] = queue.Queue()
        # Handshakes that have just completed and are ready for the WRITE on wthread
        self._deferred_push_inbox = queue.Queue[tuple[str, BlockIds, dict[str, Any]]]()

        # Wake signal from engine main thread (start_load_kv / get_finished).
        # Writer self-polls at _PUSH_WRITER_POLL_INTERVAL_MS while it has
        # active in-flight state; otherwise it blocks until signalled.
        self._push_writer_wake = threading.Event()

        self._push_writer_stop = threading.Event()
        self._push_writer_thread: threading.Thread | None = None

        self._k31_init_recover_state()

    def _k31_init_recover_state(self) -> None:
        """K31 push recovery state (see `_K31_PUSH_RECOVER`)."""
        # Leaf lock (never held while taking another lock): dead engines,
        # backoff, D fates, stats.
        self._k31_lock = threading.Lock()
        # P: dead D engines -> time their NIXL state may be dropped.
        self._k31_dead_d: dict[EngineId, float] = {}
        # D: dead P engines -> time their notif agents may be dropped.
        self._k31_dead_p: dict[EngineId, float] = {}
        # Engine -> (backoff, release time), kept across drops for back-off.
        self._k31_backoff: dict[EngineId, tuple[float, float]] = {}
        # P, guarded by ``_sending_transfers_lock``: push arguments, D ranks
        # whose WRITE never reached the wire, retries, D ranks a retry writes,
        # requests to release (cancelled / failed / out of retries) and the D
        # request each PUSH_ABORT goes to.
        self._k31_push_args: dict[ReqId, tuple[BlockIds, dict[str, Any]]] = {}
        self._k31_failed_ranks: dict[ReqId, set[Any]] = {}
        self._k31_push_attempts: dict[ReqId, int] = {}
        self._k31_only_ranks: dict[ReqId, set[Any]] = {}
        self._k31_p_release_pending: set[ReqId] = set()
        self._k31_px_info: dict[ReqId, dict[str, Any]] = {}
        # P writer: D request ids (exact, never the base id: a client retry
        # reuses the base id) D cancelled -> (time, cancel payload).
        self._k31_cancelled: dict[str, tuple[float, dict[str, Any]]] = {}
        # P, guarded by ``_sending_transfers_lock``: requests whose WRITE was
        # released by the in-flight timeout. A released handle does not stop a
        # posted RDMA WRITE, so D is not told (no PUSH_ABORT); D's quarantine
        # decides when its blocks are free.
        self._k31_p_no_abort: set[ReqId] = set()
        # P writer: base ids of cancels that matched no P request here yet
        # (D cancelled before P finished) -> (time, payload). Consumed by the
        # first announcement of that base id.
        self._k31_cancelled_unseen: dict[str, tuple[float, dict[str, Any]]] = {}
        self._k31_next_cancel_gc = 0.0
        # P: retries (main / callbacks -> writer) and pushes held for a dead
        # engine: (req_id, blocks, registration, not_before).
        # ranks None = every rank.
        self._k31_retry_inbox: queue.Queue[_K31Retry] = queue.Queue()
        self._k31_retry_held: list[_K31Retry] = []
        # P: PUSH_ABORTs to send (main -> writer), and ones held for a
        # handshake: (info, attempt, not_before).
        self._k31_px_inbox: queue.Queue[dict[str, Any]] = queue.Queue()
        self._k31_px_held: list[tuple[dict[str, Any], int, float]] = []
        # D writer: PUSH_REG delivery state; re-sends (any thread -> writer)
        # and re-sends held for backoff / a dead engine.
        self._k31_reg_state: dict[ReqId, _K31RegState] = {}
        self._k31_reg_retry_inbox: queue.Queue[tuple[str, dict[str, Any]]] = (
            queue.Queue()
        )
        self._k31_reg_held: list[tuple[str, dict[str, Any]]] = []
        # D writer: PUSH_CANCELs not yet delivered (engine dead / re-handshake):
        # (req_id, registration, message, agent names left, first try).
        self._k31_d_cancel_held: list[
            tuple[str, dict[str, Any], bytes, set[str], float]
        ] = []
        # D main thread: completion / PUSH_ABORT senders per request, expected
        # producer count, and (under ``_k31_lock``) the agents that must
        # complete or abort before a given-up receive may fail.
        self._k31_done_senders: dict[ReqId, set[str]] = {}
        self._k31_px_senders: dict[ReqId, set[str]] = {}
        self._k31_expected: dict[ReqId, int] = {}
        self._k31_d_must_confirm: dict[ReqId, set[str]] = {}
        self._k31_d_fate_inbox: queue.Queue[str] = queue.Queue()
        # [KV-harden] D writer -> main thread: ("fail" | "abandon", req_id),
        # applied through the recv watchdog, which is main-thread only.
        self._k31_d_wd_inbox: queue.Queue[tuple[str, str]] = queue.Queue()
        self._k31_next_d_gc = 0.0
        # Counters and rate-limited logging.
        self._k31_stats: dict[str, int] = defaultdict(int)
        self._k31_stats_logged: dict[str, int] = {}
        self._k31_next_stats_log = 0.0
        self._k31_next_event_log: dict[str, float] = {}
        self._k31_suppressed: dict[str, int] = defaultdict(int)

    def _validate_remote_parallel_config(
        self, agent_metadata: NixlAgentMetadata
    ) -> None:
        super()._validate_remote_parallel_config(agent_metadata)
        local = (self.block_size, self._physical_blocks_per_logical_kv_block)
        remote = (
            agent_metadata.block_size,
            agent_metadata.physical_blocks_per_logical_kv_block,
        )
        if local != remote:
            raise NotImplementedError(
                "NixlPushConnector requires identical P/D block sizes. Kernel "
                "block size and kernel blocks per logical block: local "
                f"{local}, remote engine {agent_metadata.engine_id} {remote}."
            )

    # --- Lifecycle ----------------------------------------------------- #

    def register_kv_caches(self, kv_caches: "KVCacheViews"):
        super().register_kv_caches(kv_caches)
        if self._mixed_mem_types:
            raise NotImplementedError(
                "NixlPushConnector does not support mixed-memory KV caches"
            )
        if self._push_writer_thread is None:
            self._push_writer_thread = threading.Thread(
                target=self._push_writer_loop,
                daemon=True,
                name="nixl-push-writer",
            )
            self._push_writer_thread.start()
            logger.info("nixl-push-writer thread started (rank=%d)", self.tp_rank)

    def _validate_remote_agent_handshake(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_size: int,
        remote_dcp_size: int = 1,
        local_region_ids: Sequence[int] | None = None,
    ) -> None:
        super()._validate_remote_agent_handshake(
            nixl_agent_meta, remote_tp_size, remote_dcp_size, local_region_ids
        )
        assert self.transfer_topo is not None
        if self.dcp_size != remote_dcp_size:
            # Equal shards pair rank to rank and block to block, like no DCP.
            raise NotImplementedError(
                "NIXL push mode requires the same DCP size on both sides: "
                f"local={self.dcp_size}, remote={remote_dcp_size}."
            )
        if (
            self._head_sharded_draft_regions
            and self.transfer_topo.tp_size != remote_tp_size
        ):
            raise NotImplementedError(
                "NIXL push mode does not support a head-sharded draft's KV "
                "under an MLA target with heterogeneous TP. Use pull mode."
            )

    def shutdown(self) -> None:
        self._push_writer_stop.set()
        # Unblock the writer if it's waiting in the no-active-state branch.
        self._push_writer_wake.set()
        if self._push_writer_thread is not None:
            self._push_writer_thread.join(timeout=2)
            self._push_writer_thread = None
        with self._sending_transfers_lock:
            for handles in self._sending_transfers.values():
                for handle in handles:
                    self.nixl_wrapper.release_xfer_handle(handle)
            self._sending_transfers.clear()
            self._send_failures.clear()
            self._inflight_pushes.clear()
        super().shutdown()

    # --- Engine-main-thread entry point -------------------------------- #

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Pre-process metadata; defer NIXL ops to the writer thread."""
        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            # Replicated-KV PCP: rank 0 pushes. Report this rank's sends as
            # done, as the pull worker does, so the aggregation completes.
            self._replicated_pcp_done_sending.update(metadata.reqs_to_send)
            self._step_housekeeping()
            return

        # D-side: track reqs waiting for P to push.
        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids, self._physical_blocks_per_logical_kv_block
            )
            assert meta.remote is not None
            remote_engine_id = meta.remote.engine_id
            # Update last activity from this remote (same as pull), but only for
            # an already-connected engine so we never leave an _engine_last_active
            # entry without a _remote_agents entry (breaks _cleanup_remote_engine).
            if remote_engine_id in self._remote_agents:
                self._engine_last_active[remote_engine_id] = time.perf_counter()

            logger.debug(
                "start_load_kv (push) for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            self._recving_metadata[req_id] = meta
            # [KV-harden] Bound the wait of recvs that hold blocks; a
            # blockless one only stands in for an aborted request.
            if any(meta.local_block_ids):
                self._k31h_recv_wd().track(req_id)

        # --- D-side: registrations to send to P via NIXL ---
        if metadata.push_registrations:
            for req_id, reg_data in metadata.push_registrations.items():
                self._reg_fences[req_id] = step_fence.current_event()
                self._reg_send_inbox.put((req_id, reg_data))
            self._push_writer_wake.set()

        # Batch + lease tracking (same as pull).
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            assert req_id not in self._reqs_to_send
            # Drop blocks announced before the request was aborted.
            self._evict_finished_inbox.put(req_id)
            if _K31_PUSH_RECOVER:
                with self._sending_transfers_lock:
                    self._k31_p_forget_locked(req_id)
        # Rebase scheduler-clock deadlines onto this worker's clock — see the
        # equivalent block in pull_worker.start_load_kv for the rationale.
        now_local = time.perf_counter()
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                if metadata.scheduler_clock:
                    expiration_time = now_local + (
                        expiration_time - metadata.scheduler_clock
                    )
                # [KV-harden] begin: heartbeats cannot hold P's blocks forever.
                lease_cap = self._k31h_lease()
                lease_cap.arm(req_id)
                expiration_time = lease_cap.clamp(req_id, expiration_time)
                # [KV-harden] end
                self._reqs_to_send[req_id] = expiration_time

        # Heartbeats still leave from the main thread (base worker behaviour).
        self._send_heartbeats(metadata)

        # --- P-side: newly finished blocks awaiting a D registration match ---
        # After lease tracking, so the writer can tell a released request.
        # Withdrawals go first, through the same queue, so a later
        # announcement of the same request survives them.
        for req_id in metadata.push_revoked_blocks:
            self._finished_blocks_inbox.put((req_id, None))
        if metadata.push_finished_blocks:
            f1_reqs = metadata.k31_f1_reqs if k31_push_f1.ENABLED else ()
            if f1_reqs:
                with self._sending_transfers_lock:
                    self._k31_f1_reqs.update(
                        r for r in f1_reqs if r in metadata.push_finished_blocks
                    )
            for req_id, block_ids in metadata.push_finished_blocks.items():
                if k31_push_f1.ENABLED:
                    # F1 (a): fence on the step after the request's last step.
                    self._push_fences[req_id] = k31_push_f1.src_fence_event(
                        req_id, req_id in f1_reqs
                    )
                else:
                    self._push_fences[req_id] = step_fence.current_event()
                if transfer_id := metadata.push_finished_transfer_ids.get(req_id):
                    self._push_transfer_ids[req_id] = transfer_id
                checksums = metadata.push_finished_kv_checksums.get(req_id)
                if checksums is not None:
                    self._push_kv_checksums[req_id] = checksums
                self._finished_blocks_inbox.put((req_id, block_ids))
            self._push_writer_wake.set()

        self._step_housekeeping()

    # --- Writer thread ------------------------------------------------- #

    def _push_writer_loop(self) -> None:
        sleep_s = _PUSH_WRITER_POLL_INTERVAL_MS / 1000.0

        while not self._push_writer_stop.is_set():
            try:
                # 0. F1: pushes held on their source fence, in arrival order.
                if self._k31_src_held:
                    held_p, self._k31_src_held = self._k31_src_held, []
                    for rid, blocks, rd in held_p:
                        self._do_start_push_kv(rid, blocks, rd)
                # 0b. K31 push recovery: re-sends, re-pushes and PUSH_ABORTs.
                if _K31_PUSH_RECOVER:
                    self._k31_writer_step()
                # 1. D registrations to send, held ones first.
                held, self._fenced_regs = self._fenced_regs, []
                for rid, rd in held:
                    self._send_registration_when_fenced(rid, rd)
                while True:
                    try:
                        rid, rd = self._reg_send_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._send_registration_when_fenced(rid, rd)

                # 2. Deferred P→D pushes whose handshake just completed; do xfer now
                while True:
                    try:
                        rid, blocks, rd = self._deferred_push_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._do_start_push_kv(rid, blocks, rd)

                # 3. P-side finished blocks; match against pending regs.
                while True:
                    try:
                        rid, fin_blocks = self._finished_blocks_inbox.get_nowait()
                    except queue.Empty:
                        break
                    if fin_blocks is None:
                        # Keep the fence (and transfer_id, checksums): a later
                        # announcement may have set it.
                        self._push_finished_blocks.pop(rid, None)
                        continue
                    matched = self._pop_matching_registration(rid)
                    if matched is not None:
                        # A live registration (a cancelled one was dropped;
                        # _do_start_push_kv checks its exact D id).
                        self._do_start_push_kv(rid, fin_blocks, matched)
                    elif _K31_PUSH_RECOVER and (
                        cancelled := self._k31_cancelled_unseen.pop(
                            get_base_request_id(rid), None
                        )
                    ):
                        # D cancelled before P finished (early PUSH_REG): the
                        # first announcement of that base id is that request.
                        # One-shot, so a later retry with the same base id is
                        # pushed normally.
                        with self._sending_transfers_lock:
                            self._k31_p_mark_release_locked(
                                rid, "D cancelled it before it was announced", cancelled[1]
                            )
                    else:
                        self._push_finished_blocks[rid] = fin_blocks

                # 3b. Evict finished blocks for requests that have either
                # completed (WRITE acknowledged) or whose lease expired
                # without a D registration.  Drop pending registrations
                # for the same reason so we don't leak state.
                while True:
                    try:
                        rid = self._evict_finished_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._push_finished_blocks.pop(rid, None)
                    self._push_transfer_ids.pop(rid, None)
                    self._push_kv_checksums.pop(rid, None)
                    self._pending_d_registrations.pop(rid, None)
                    self._push_fences.pop(rid, None)
                    if k31_push_f1.ENABLED:
                        with self._sending_transfers_lock:
                            self._k31_f1_reqs.discard(rid)

                # 4. NIXL notifs: route PUSH_REG; forward the rest.
                for agent, notifs in self.nixl_wrapper.get_new_notifs().items():
                    for notif in notifs:
                        if notif.startswith(PUSH_REG_NOTIF_PREFIX):
                            self._handle_push_reg_notif(notif)
                        elif not _K31_PUSH_RECOVER:
                            self._pending_completion_notifs.put(notif)
                        elif notif.startswith(K31_PUSH_CANCEL_PREFIX):
                            self._k31_handle_cancel(agent, notif)
                        else:
                            # The sender lets D count each producer once.
                            self._pending_completion_notifs.put(
                                (_k31_name(agent), notif)
                            )

                self._k31h_sweep_pending_regs()  # [KV-harden]

                # 5. F1 (b): probe F1 WRITEs so NIXL sends each completion
                # notif as soon as the WRITE is done.
                if k31_push_f1.PROBE and (self._k31_f1_reqs or self._k31_f1_pending):
                    self._k31_f1_probe()
            except Exception:
                logger.exception("nixl-push-writer error; continuing")

            # Self-poll only while there is no other wake source: P-side
            # finished blocks waiting for a D PUSH_REG match. All other
            # progress is event-driven (see module docstring).
            if (
                self._push_finished_blocks
                or self._fenced_regs
                or self._k31_src_held
                or self._k31_f1_pending
                or self._k31_retry_held
                or self._k31_reg_held
                or self._k31_px_held
            ):
                self._push_writer_stop.wait(timeout=sleep_s)
            else:
                self._push_writer_wake.wait()
                self._push_writer_wake.clear()

    def _k31_f1_probe(self) -> None:
        """VLLM_K31_PUSH_F1 (b), writer thread: check_xfer_state on every
        not-yet-seen-done WRITE of an F1 request.

        NIXL's UCX backend posts a WRITE's completion notif from
        check_xfer_state once the WRITE is complete; without this the notif
        waits for the main thread's next poll (~1 P step). Runs under
        _sending_transfers_lock, which the main thread holds for its own poll,
        so a handle is never checked by two threads at once. The main thread
        still releases the handles, records stats, handles failures and
        reports finished_sending.
        """
        pending = False
        n_done = 0
        with self._sending_transfers_lock:
            cur: set[int] = set()
            for rid in self._k31_f1_reqs:
                for handle in self._sending_transfers.get(rid) or ():
                    cur.add(handle)
                    if handle in self._k31_f1_done_h:
                        continue
                    try:
                        state = self.nixl_wrapper.check_xfer_state(handle)
                    except Exception:
                        # The main thread's poll sees the same error.
                        state = "ERR"
                    if state == "PROC":
                        pending = True
                    else:
                        self._k31_f1_done_h.add(handle)
                        n_done += state == "DONE"
            self._k31_f1_done_h &= cur
        self._k31_f1_pending = pending
        k31_push_f1.maybe_log_stats(n_done)

    def _send_registration_when_fenced(self, rid: str, rd: dict[str, Any]) -> None:
        # [KV-harden] begin: an abandoned request's blocks are not offered.
        if self._k31h_recv_wd().is_abandoned(rid):
            self._reg_fences.pop(rid, None)
            if _K31_PUSH_RECOVER:
                self._k31_reg_state.pop(rid, None)  # No further re-sends.
            return
        # [KV-harden] end
        # P may WRITE into these blocks only once the GPU work of the steps
        # before the one that allocated them is done.
        if not step_fence.done(self._reg_fences.get(rid)):
            self._fenced_regs.append((rid, rd))
            return
        self._reg_fences.pop(rid, None)
        self._send_registration_to_p(rid, rd)

    def _handle_push_reg_notif(self, notif: bytes) -> None:
        try:
            reg_data = msgspec.msgpack.decode(notif[len(PUSH_REG_NOTIF_PREFIX) :])
        except Exception:
            logger.exception("Failed to decode PUSH_REG notification payload")
            return
        rid = reg_data.get("request_id") if isinstance(reg_data, dict) else None
        if not isinstance(rid, str):
            logger.warning("PUSH_REG notif missing request_id; dropping")
            return

        if _K31_PUSH_RECOVER and self._k31_is_cancelled(rid):
            self._k31_stat("p_reg_after_cancel_dropped")
            return
        transfer_id = reg_data.get("transfer_id") or None
        if transfer_id is not None and not isinstance(transfer_id, str):
            logger.warning("PUSH_REG for %s has a bad transfer_id; dropping", rid)
            return
        match = self._pop_matching_finished_blocks(rid, transfer_id)
        if match is not None:
            fin_id, blocks = match
            self._do_start_push_kv(fin_id, blocks, reg_data)
        else:
            self._pending_d_registrations[rid] = reg_data
            self._k31h_reg_arrival()[rid] = time.perf_counter()  # [KV-harden]

    # --- D-side registration send (writer thread) ---------------------- #

    def _send_registration_to_p(
        self,
        req_id: str,
        reg_data: dict[str, Any],
    ) -> None:
        """Handshake (if needed) then send PUSH_REG. `send_notif` always
        executes on the writer; the handshake runs on the background executor
        and the request is re-queued onto `_reg_send_inbox` once it
        completes (at which point `_ensure_handshake` returns `None` and we
        send directly)."""
        remote_pp_size = reg_data.get("remote_pp_size", 1)
        if self.pp_size > 1 and remote_pp_size != self.pp_size:
            # Stages pair one to one only with the same PP size on both sides.
            self._log_failure(
                failure_type="push_reg_pp_mismatch",
                req_id=req_id,
                msg=f"Decode PP {self.pp_size} needs prefill PP {self.pp_size}, "
                f"got {remote_pp_size}.",
            )
            self._failed_recv_reqs.put(req_id)
            return
        fut = self._ensure_handshake(
            reg_data["remote_engine_id"],
            reg_data["remote_host"],
            reg_data["remote_port"],
            reg_data["remote_tp_size"],
            pp_size=remote_pp_size,
            # D only ever sends PUSH_REG notifs to P and never reads or writes
            # P's memory in push mode, so it never needs the transfer
            # descriptors set up by the full add_remote_agent path.
            notif_agents_only=True,
        )
        if fut is None:
            self._do_send_reg_notif(req_id, reg_data)
            return

        def _on_handshake(
            f: Future[tuple[dict[tuple[int, int], str], float]],
            rid: str = req_id,
            rd: dict[str, Any] = reg_data,
        ) -> None:
            try:
                f.result()
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_handshake_failed", req_id=rid, error=e
                )
                if _K31_PUSH_RECOVER:
                    # Not sent to any rank this attempt: retry, or fail.
                    self._k31_reg_retry_inbox.put((rid, rd))
                    self._push_writer_wake.set()
                    return
                self._failed_recv_reqs.put(rid)
                return
            # Re-queue for the writer to send now that the handshake is done.
            self._reg_send_inbox.put((rid, rd))
            # Wake the writer so it sends the PUSH_REG promptly even if
            # otherwise parked.
            self._push_writer_wake.set()

        fut.add_done_callback(_on_handshake)

    def _do_send_reg_notif(self, req_id: str, reg_data: dict[str, Any]) -> None:
        engine_id = reg_data["remote_engine_id"]
        notif_msg = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg_data)
        # _remote_agents is mutated on other threads; snapshot under the lock.
        with self._handshake_lock:
            agents = dict(self._remote_agents.get(engine_id) or {})
        if not agents:
            logger.error(
                "No remote agents for engine %s; cannot send registration for %s",
                engine_id,
                req_id,
            )
            self.xfer_stats.record_failed_notification()
            if _K31_PUSH_RECOVER:
                # Dropped meanwhile (dead or evicted): re-handshake and retry.
                self._k31_d_reg_after_send(req_id, reg_data, {}, {}, set(), None)
                return
            self._failed_recv_reqs.put(req_id)
            return
        # [KV-harden] begin: never offer the blocks of an abandoned request,
        # and record whether P may have them (see k31_harden.RecvWatchdog).
        wd = self._k31h_recv_wd()
        if not wd.begin_send(req_id):
            logger.warning(
                "[KV-harden] not sending PUSH_REG for abandoned request %s", req_id
            )
            if _K31_PUSH_RECOVER:
                self._k31_reg_state.pop(req_id, None)
            return
        # [KV-harden] end
        st = self._k31_reg_state.get(req_id) if _K31_PUSH_RECOVER else None
        sent: dict[Any, str] = {}
        missed: set[Any] = set()
        last_error: BaseException | None = None
        try:
            for rank, agent_name in agents.items():
                if st is not None and st.missing and rank not in st.missing:
                    continue  # Already has it: a second copy would push twice.
                try:
                    self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_msg)
                    sent[rank] = _k31_name(agent_name)
                except Exception as e:
                    # With recovery on, the traceback is rate limited (the A3
                    # fault logged ~600 per minute); every failure is counted.
                    if not _K31_PUSH_RECOVER or self._k31_log_ok(
                        "push_reg_notif_failed"
                    ):
                        self._log_failure(
                            failure_type="push_reg_notif_failed",
                            req_id=req_id,
                            error=e,
                            remote_rank=rank,
                        )
                    self.xfer_stats.record_failed_notification()
                    missed.add(rank)
                    last_error = e
                    # Earlier registrations may still trigger WRITEs into D's
                    # blocks. Keep the receive pending until those writes are
                    # finished (push recovery or the D recv watchdog ends it).
        finally:
            # [KV-harden] P may hold the registration if this attempt or an
            # earlier one was posted to any rank: a send that raised may still
            # have reached P (lost ACK), so only "nothing posted" is not.
            wd.end_send(
                req_id,
                bool(sent)
                or bool(missed)
                or (st is not None and bool(st.delivered or st.maybe)),
            )
        if _K31_PUSH_RECOVER and (missed or st is not None):
            self._k31_d_reg_after_send(
                req_id, reg_data, agents, sent, missed, last_error
            )
        if _K31_PUSH_RECOVER and sent and not missed:
            self._k31_note_success(engine_id)
        logger.debug(
            "Sent PUSH_REG for %s to engine %s (%dB)", req_id, engine_id, len(notif_msg)
        )

    # --- K31 push recovery: shared helpers ------------------------------ #

    def _k31_stat(self, key: str, n: int = 1) -> None:
        with self._k31_lock:
            self._k31_stats[key] += n

    def _k31_log_ok(self, key: str) -> bool:
        """Whether a (rate-limited) per-failure log line may be printed now."""
        now = time.perf_counter()
        with self._k31_lock:
            if now < self._k31_next_event_log.get(key, 0.0):
                self._k31_suppressed[key] += 1
                return False
            self._k31_next_event_log[key] = now + _K31_RECOVER_EVENT_LOG_INTERVAL_S
            self._k31_suppressed.pop(key, None)
        return True

    def _k31_event(self, key: str, msg: str, *args: Any) -> None:
        """Rate-limited (per key) warning for one recovery event."""
        now = time.perf_counter()
        with self._k31_lock:
            if now < self._k31_next_event_log.get(key, 0.0):
                self._k31_suppressed[key] += 1
                return
            self._k31_next_event_log[key] = now + _K31_RECOVER_EVENT_LOG_INTERVAL_S
            n = self._k31_suppressed.pop(key, 0)
        if n:
            logger.warning(
                "NIXL push recovery: " + msg + " (+%d similar in the last %.0fs)",
                *args,
                n,
                _K31_RECOVER_EVENT_LOG_INTERVAL_S,
            )
        else:
            logger.warning("NIXL push recovery: " + msg, *args)

    def _k31_maybe_log_stats(self) -> None:
        now = time.perf_counter()
        if now < self._k31_next_stats_log:
            return
        with self._k31_lock:
            stats = dict(self._k31_stats)
        if stats == self._k31_stats_logged:
            return
        self._k31_next_stats_log = now + _K31_RECOVER_LOG_INTERVAL_S
        self._k31_stats_logged = stats
        logger.warning(
            "NIXL push recovery counters (cumulative, rank %d): %s",
            self.tp_rank,
            ", ".join(f"{k}={v}" for k, v in sorted(stats.items())),
        )

    def _k31_mark_dead(
        self,
        table: dict[EngineId, float],
        engine_id: EngineId,
        why: str,
        error: BaseException | None,
    ) -> None:
        """Any thread: schedule the release of one remote engine's NIXL state
        on this worker (re-handshaked on next use). Repeats within the max
        backoff of the previous release double the delay (1 s .. 30 s)."""
        now = time.perf_counter()
        with self._k31_lock:
            if engine_id in table:
                return
            for eid, (_, release_at) in list(self._k31_backoff.items()):
                if now - release_at > _K31_RECOVER_MAX_BACKOFF_S:
                    del self._k31_backoff[eid]
            prev = self._k31_backoff.get(engine_id)
            backoff = 0.0
            if prev is not None:
                backoff = min(
                    max(2 * prev[0], _K31_RECOVER_MIN_BACKOFF_S),
                    _K31_RECOVER_MAX_BACKOFF_S,
                )
            self._k31_backoff[engine_id] = (backoff, now + backoff)
            table[engine_id] = now + backoff
            self._k31_stats["engines_invalidated"] += 1
            if _is_remote_disconnect(error):
                self._k31_stats["remote_disconnects"] += 1
        self._k31_event(
            "invalidate",
            "remote engine %s on rank %d: %s (%s); re-handshaking%s.",
            engine_id,
            self.tp_rank,
            why,
            type(error).__name__ if error is not None else "no error",
            f" after a {backoff:.0f}s backoff" if backoff else "",
        )

    def _k31_note_success(self, engine_id: EngineId | None) -> None:
        """Any thread: traffic to the engine worked after its last release, so
        the next failure starts again from no backoff. Without this, faults
        spread out in time (a flapping link, 5% random faults in the GPU fault
        test) kept the backoff at 30 s and the engine dead most of the time.
        Free on the healthy path: the dict is empty unless an engine failed."""
        if not self._k31_backoff or engine_id not in self._k31_backoff:
            return
        with self._k31_lock:
            if engine_id not in self._k31_dead_d and engine_id not in self._k31_dead_p:
                self._k31_backoff.pop(engine_id, None)

    @staticmethod
    def _k31_px_payload(reg_data: dict[str, Any]) -> dict[str, Any]:
        """The D request and engine a PUSH_ABORT / PUSH_CANCEL refers to."""
        return {
            "request_id": reg_data["request_id"],
            "decode_engine_id": reg_data["decode_engine_id"],
            "decode_host": reg_data["decode_host"],
            "decode_port": reg_data["decode_port"],
            "decode_tp_size": reg_data["decode_tp_size"],
            "decode_pp_size": reg_data.get("decode_pp_size", 1),
        }

    # --- K31 push recovery: D side -------------------------------------- #

    def _on_heartbeat_send_failed(
        self, engine_id: EngineId, agent_name: str, error: BaseException
    ) -> None:
        if not _K31_PUSH_RECOVER:
            return
        self._k31_stat("d_heartbeat_failed")
        self._k31_mark_dead(self._k31_dead_p, engine_id, "heartbeat failed", error)

    def _k31_d_sole_consumer(self, reg_data: dict[str, Any]) -> bool:
        """Whether each P rank writes only into this D rank (P TP >= D TP), so
        a P rank that this worker's PUSH_REG did not reach cannot write here."""
        return self._k31_d_sole_for_tp(reg_data["remote_tp_size"])

    def _k31_d_sole_for_tp(self, remote_tp_size: Any) -> bool:
        """Unknown topology counts as not sole (the safe answer)."""
        topo = getattr(self, "transfer_topo", None)
        if topo is None:
            return False
        try:
            ratio = int(topo.tp_ratio(int(remote_tp_size)))
        except Exception:
            return False
        return ratio == 1 or ratio < 0

    def _k31h_needs_quarantine(self, req_id: ReqId) -> bool:
        """[KV-harden] D TP > P TP: a P rank writes every D rank it pairs
        with on any one D rank's PUSH_REG (replicated MLA latent), so whether
        this rank's own PUSH_REG reached P says nothing. An abandoned recv
        then waits for the quarantine, unless every P rank confirms first
        (push recovery's PUSH_CANCEL / PUSH_ABORT fence)."""
        meta = self._recving_metadata.get(req_id)
        if meta is None:
            return False
        return not self._k31_d_sole_for_tp(meta.tp_size)

    def _k31_d_reg_after_send(
        self,
        req_id: str,
        reg_data: dict[str, Any],
        agents: dict[Any, str],
        sent: dict[Any, str],
        missed: set[Any],
        error: BaseException | None,
    ) -> None:
        """D writer: account one PUSH_REG attempt. ``agents`` empty = nothing
        was sent (no agents, or the handshake failed)."""
        engine_id = reg_data["remote_engine_id"]
        st = self._k31_reg_state.get(req_id)
        if st is None:
            st = self._k31_reg_state[req_id] = _K31RegState(engine_id=engine_id)
        if agents:
            st.agents.update({r: _k31_name(a) for r, a in agents.items()})
            st.delivered.update(sent)
            st.maybe.update({r: st.agents[r] for r in missed if r in st.agents})
            st.missing = set(missed)
            if not missed:
                del self._k31_reg_state[req_id]
                if st.attempts:
                    self._k31_stat("d_reg_recovered")
                    self._k31_event(
                        "d_reg_recovered",
                        "PUSH_REG for %s reached every P rank of engine %s after "
                        "%d retries.",
                        req_id,
                        engine_id,
                        st.attempts,
                    )
                return
            self._k31_mark_dead(
                self._k31_dead_p, engine_id, f"PUSH_REG for {req_id} failed", error
            )
        self._k31_stat("d_reg_failed_sends")
        if req_id not in self._recving_metadata:
            del self._k31_reg_state[req_id]  # Finished or aborted meanwhile.
            return
        if st.attempts < _K31_RECOVER_RETRIES:
            st.attempts += 1
            st.next_try = time.perf_counter() + (
                0.0
                if st.attempts == 1
                else min(
                    _K31_RECOVER_MIN_BACKOFF_S * 2 ** (st.attempts - 2),
                    _K31_RECOVER_MAX_BACKOFF_S,
                )
            )
            self._k31_reg_held.append((req_id, reg_data))
            self._k31_stat("d_reg_retries")
            self._k31_event(
                "d_reg_retry",
                "PUSH_REG for %s missed %s of P engine %s; re-sending to those "
                "ranks after a fresh handshake (attempt %d of %d).",
                req_id,
                sorted(map(str, st.missing)) if st.missing else "every rank",
                engine_id,
                st.attempts,
                _K31_RECOVER_RETRIES,
            )
            return
        self._k31_d_give_up(req_id, reg_data, st)

    def _k31_d_give_up(
        self, req_id: str, reg_data: dict[str, Any], st: _K31RegState
    ) -> None:
        """D writer: PUSH_REG retries spent. Fail the receive (the configured
        kv_load_failure_policy) as soon as no P worker can still write into
        its blocks."""
        self._k31_reg_state.pop(req_id, None)
        engine_id = st.engine_id
        # A send that raised may have reached P (lost ACK): only ranks that no
        # attempt was ever posted to are known not to hold the PUSH_REG.
        delivered = set(st.delivered.values()) | set(st.maybe.values())
        sole = self._k31_d_sole_consumer(reg_data)
        if sole and not delivered:
            self._k31_stat("d_requests_failed")
            self._k31_event(
                "d_fail",
                "failing receive %s: its PUSH_REG was never posted to a P rank of "
                "engine %s in %d retries (kv_load_failure_policy applies).",
                req_id,
                engine_id,
                st.attempts,
            )
            # [KV-harden] Through the watchdog, so late events for it are
            # dropped and its heartbeats stop.
            self._k31_d_wd_inbox.put(("fail", req_id))
            return
        # Ranks that may write here must confirm first: those that got the
        # PUSH_REG, or (another D rank may have reached them) every rank.
        must = delivered if sole else delivered | set(st.agents.values())
        cancel = K31_PUSH_CANCEL_PREFIX + msgspec.msgpack.encode(
            self._k31_px_payload(reg_data)
        )
        pending = self._k31_d_send_cancel(engine_id, cancel, set(must))
        if pending:
            # Engine dead or being re-handshaked: re-send from the writer step
            # until delivered or VLLM_K31_PUSH_ABORT_DEADLINE_S passes.
            self._k31_d_cancel_held.append(
                (req_id, reg_data, cancel, pending, time.perf_counter())
            )
        self._k31_stat("d_receives_cancelled")
        self._k31_event(
            "d_cancel",
            "giving up receive %s from P engine %s after %d retries; failing it "
            "once P ranks %s have completed or aborted their WRITEs.",
            req_id,
            engine_id,
            st.attempts,
            sorted(must),
        )
        if must:
            with self._k31_lock:
                self._k31_d_must_confirm[req_id] = set(must)
            self._k31_d_fate_inbox.put(req_id)
        # [KV-harden] Abandon it now: its heartbeats stop, so P's lease
        # lapses, and no PUSH_REG is sent for it again. If some rank never
        # confirms (PUSH_ABORT undeliverable), the watchdog's quarantine fails
        # it once no P WRITE can still land; with no rank to confirm, it fails
        # at once or after that quarantine.
        self._k31_d_wd_inbox.put(("abandon", req_id))

    def _k31_d_send_cancel(
        self, engine_id: EngineId, cancel: bytes, pending: set[str]
    ) -> set[str]:
        """D writer: PUSH_CANCEL to the agents named in ``pending``; return the
        names it could not reach (absent, engine dead, or the send failed)."""
        with self._k31_lock:
            if engine_id in self._k31_dead_p:
                return pending
        with self._handshake_lock:
            agents = dict(self._remote_agents.get(engine_id) or {})
        left = set(pending)
        for agent_name in agents.values():
            name = _k31_name(agent_name)
            if name not in left:
                continue
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=cancel)
                self._k31_stat("d_cancels_sent")
                left.discard(name)
            except Exception as e:
                # Its WRITE or its own failure handling still ends the wait.
                self._k31_stat("d_cancel_send_failed")
                self._k31_mark_dead(self._k31_dead_p, engine_id, "PUSH_CANCEL failed", e)
                break
        return left

    def _k31_d_on_abort(self, sender: str | None, notif: bytes) -> str | None:
        """D main thread: a producer will not write this request (again)."""
        try:
            req_id, tp_size = notif[len(K31_PUSH_ABORT_PREFIX) :].decode().rsplit(
                ":", 1
            )
            producer_tp = int(tp_size)
        except Exception:
            logger.warning("Malformed PUSH_ABORT notif %r; dropping.", notif[:64])
            return None
        meta = self._recving_metadata.get(req_id)
        if meta is None:
            self._k31_stat("d_aborts_ignored")
            return None
        self._k31_stat("d_aborts_received")
        self._k31_px_senders.setdefault(req_id, set()).add(sender or "?")
        self._k31_expected.setdefault(req_id, self._k31_expected_notifs(meta, producer_tp))
        return req_id

    def _k31_expected_notifs(self, meta: ReqMeta, producer_tp: int) -> int:
        # Same count as _get_new_notifs: pp stages x producers per consumer.
        producers_per_consumer = max(1, producer_tp // self.world_size)
        num_stages = 1 if meta.pp_size == self.pp_size else meta.pp_size
        return num_stages * producers_per_consumer

    def _k31_d_forget(self, req_id: str) -> None:
        self._k31_done_senders.pop(req_id, None)
        self._k31_px_senders.pop(req_id, None)
        self._k31_expected.pop(req_id, None)
        with self._k31_lock:
            self._k31_d_must_confirm.pop(req_id, None)

    def _k31_d_check_fates(self, touched: set[str]) -> None:
        """D main thread: fail receives that can no longer complete once no
        producer can still write into their blocks."""
        while True:
            try:
                touched.add(self._k31_d_fate_inbox.get_nowait())
            except queue.Empty:
                break
        # [KV-harden] begin: writer-thread decisions, applied here.
        while True:
            try:
                action, rid = self._k31_d_wd_inbox.get_nowait()
            except queue.Empty:
                break
            if rid not in self._recving_metadata:
                continue
            if action == "fail":
                self._k31_d_forget(rid)
                self._k31_d_fail_recv(rid)
            elif not self._k31h_recv_wd().is_abandoned(rid):
                self._k31h_abandon_recv(rid, why="push recovery gave up on it")
        # [KV-harden] end
        now = time.perf_counter()
        if now >= self._k31_next_d_gc:
            self._k31_next_d_gc = now + _K31_RECOVER_LOG_INTERVAL_S
            with self._k31_lock:
                touched.update(self._k31_d_must_confirm)
            touched.update(self._k31_done_senders)
            touched.update(self._k31_px_senders)
        if not touched:
            return
        with self._k31_lock:
            musts = {
                r: set(m) for r, m in self._k31_d_must_confirm.items() if r in touched
            }
        for req_id in touched:
            if (
                req_id not in self._recving_metadata
                or req_id in self._recving_transfers
            ):
                self._k31_d_forget(req_id)
                continue
            signalled = self._k31_done_senders.get(req_id, set()) | (
                aborted := self._k31_px_senders.get(req_id, set())
            )
            must = musts.get(req_id)
            expected = self._k31_expected.get(req_id)
            if must is not None and must <= signalled:
                why = "every P rank that got its PUSH_REG completed or aborted"
            elif aborted and expected is not None and len(signalled) >= expected:
                why = "a producer aborted and every producer has completed or aborted"
            else:
                continue
            self._k31_d_forget(req_id)
            self._k31_stat("d_requests_failed")
            self._k31_event(
                "d_fail",
                "failing receive %s: %s (kv_load_failure_policy applies).",
                req_id,
                why,
            )
            self._k31_d_fail_recv(req_id)  # [KV-harden]

    def _k31_d_fail_recv(self, req_id: str) -> None:
        """D main thread: report the receive failed now (no P WRITE can still
        land in its blocks). Recorded in the watchdog so late events for it
        (PUSH_REG re-sends, ready handshakes) are dropped."""
        self._k31h_recv_wd().mark_failed(req_id)
        self.consumer_notification_counts_by_req.pop(req_id, None)
        self._failed_recv_reqs.put(req_id)

    def _k31_d_drop_ready_engines(self) -> None:
        """D main thread: drop the agents of dead P engines whose backoff has
        elapsed, so the next PUSH_REG / heartbeat re-handshakes. Engine info
        (transfer_topo) stays: receives from the engine are still pending."""
        now = time.perf_counter()
        with self._k31_lock:
            ready = [e for e, t in self._k31_dead_p.items() if t <= now]
        for engine_id in ready:
            with self._handshake_lock:
                agents = self._remote_agents.pop(engine_id, None)
                if agents is not None:
                    # An entry without agents breaks the TTL eviction; the
                    # handshake re-adds both. The clock offset stays.
                    self._engine_last_active.pop(engine_id, None)
                stages = self._remote_stages.pop(engine_id, {})
            with self._k31_lock:
                self._k31_dead_p.pop(engine_id, None)
                if agents:
                    self._k31_stats["d_rehandshakes"] += 1
            # Descriptor lists (a full handshake from a heartbeat) go first.
            for stage in stages.values():
                for handle in stage.xfer_side_handles.values():
                    try:
                        self.nixl_wrapper.release_dlist_handle(handle)
                    except Exception:
                        logger.warning("Releasing a dlist handle failed", exc_info=True)
            for agent_name in (agents or {}).values():
                try:
                    self.nixl_wrapper.remove_remote_agent(agent_name)
                except Exception:
                    logger.warning(
                        "Removing NIXL agent %s failed", agent_name, exc_info=True
                    )
            if agents:
                self._k31_event(
                    "d_drop",
                    "dropped the agents of P engine %s on rank %d; the next "
                    "PUSH_REG re-handshakes.",
                    engine_id,
                    self.tp_rank,
                )

    def _step_housekeeping(self) -> None:
        super()._step_housekeeping()
        if _K31_PUSH_RECOVER:
            self._k31_d_drop_ready_engines()
            self._k31_maybe_log_stats()

    # --- K31 push recovery: P side -------------------------------------- #

    def _k31_is_cancelled(self, d_req_id: str) -> bool:
        """Whether D cancelled this exact D request id (a PUSH_REG's or a
        registration's ``request_id``)."""
        return d_req_id in self._k31_cancelled

    def _k31_p_forget_locked(self, req_id: str) -> None:
        # Under ``_sending_transfers_lock``.
        if req_id not in self._k31_p_release_pending:
            self._k31_p_no_abort.discard(req_id)
        self._k31_push_args.pop(req_id, None)
        self._k31_failed_ranks.pop(req_id, None)
        self._k31_push_attempts.pop(req_id, None)
        self._k31_only_ranks.pop(req_id, None)

    def _k31_p_mark_release_locked(
        self, req_id: str, why: str, info: dict[str, Any] | None = None
    ) -> None:
        """Under ``_sending_transfers_lock``: release the request (main thread)
        once none of its WRITEs is being submitted or outstanding, then send
        PUSH_ABORT to D."""
        if info is None and (args := self._k31_push_args.get(req_id)) is not None:
            info = self._k31_px_payload(args[1])
        if info is not None:
            self._k31_px_info.setdefault(req_id, info)
        if req_id in self._k31_p_release_pending:
            return
        self._k31_p_release_pending.add(req_id)
        with self._k31_lock:
            self._k31_stats["p_release_requests"] += 1
        self._k31_event(
            "p_release",
            "releasing push request %s (%s) as soon as no WRITE of it is in "
            "flight; D is told with PUSH_ABORT.",
            req_id,
            why,
        )

    def _k31_p_retry_locked(self, req_id: str, ranks: set[Any] | None, why: str) -> bool:
        """Under ``_sending_transfers_lock``: push again to ``ranks`` (None =
        all), whose WRITE never reached the wire. False when the request is
        released instead (or already was)."""
        if req_id not in self._reqs_to_send and req_id not in self._reqs_to_process:
            self._k31_p_forget_locked(req_id)
            return False
        args = self._k31_push_args.get(req_id)
        n = self._k31_push_attempts.get(req_id, 0)
        if (
            req_id in self._k31_p_release_pending
            or args is None
            or n >= _K31_RECOVER_RETRIES
        ):
            self._send_failures.add(req_id)
            self._k31_p_mark_release_locked(req_id, f"{why}; no retry left")
            return False
        self._k31_push_attempts[req_id] = n + 1
        delay = (
            0.0
            if n == 0
            else min(_K31_RECOVER_MIN_BACKOFF_S * 2 ** (n - 1), _K31_RECOVER_MAX_BACKOFF_S)
        )
        self._k31_retry_inbox.put(
            (req_id, args[0], args[1], ranks, time.perf_counter() + delay)
        )
        with self._k31_lock:
            self._k31_stats["p_push_retries"] += 1
        self._k31_event(
            "p_retry",
            "pushing %s again to D ranks %s (%s; attempt %d of %d).",
            req_id,
            sorted(map(str, ranks)) if ranks else "all",
            why,
            n + 1,
            _K31_RECOVER_RETRIES,
        )
        self._push_writer_wake.set()
        return True

    def _k31_p_drop_ready_engines(self, now: float) -> None:
        """P writer: drop the NIXL state of dead D engines whose backoff has
        elapsed once no WRITE to them is being submitted or outstanding."""
        with self._k31_lock:
            ready = [e for e, t in self._k31_dead_d.items() if t <= now]
        if not ready:
            return
        with self._sending_transfers_lock:
            busy = set(self._inflight_pushes.values())
            for engine_id in ready:
                if engine_id in busy:
                    continue
                with self._handshake_lock:
                    present = engine_id in self._remote_agents
                if present:
                    try:
                        self._cleanup_remote_engine(engine_id, log_eviction=False)
                    except Exception:
                        # Its endpoints may still be open: keep the engine
                        # dead (PUSH_ABORTs stay held, so D's quarantine ends
                        # its waits) and try again after the max backoff.
                        logger.exception("Dropping dead D engine %s failed", engine_id)
                        with self._k31_lock:
                            self._k31_dead_d[engine_id] = now + _K31_RECOVER_MAX_BACKOFF_S
                            self._k31_stats["p_drop_failed"] += 1
                        continue
                with self._k31_lock:
                    self._k31_dead_d.pop(engine_id, None)
                    if present:
                        self._k31_stats["p_rehandshakes"] += 1
                if present:
                    self._k31_event(
                        "p_drop",
                        "dropped D engine %s on rank %d; the next push "
                        "re-handshakes.",
                        engine_id,
                        self.tp_rank,
                    )

    def _k31_p_after_poll_locked(
        self, done_pushing: set[str], failed_pushing: set[str]
    ) -> None:
        """P main thread, under ``_sending_transfers_lock``, after polling the
        WRITE handles: a posted WRITE that failed releases its request (never
        re-written); a drained request with ranks whose WRITE never reached
        the wire is pushed again to those ranks only."""
        for req_id in failed_pushing:
            if (engine_id := self._inflight_pushes.get(req_id)) is not None:
                self._k31_mark_dead(
                    self._k31_dead_d, engine_id, f"WRITE for {req_id} failed", None
                )
            with self._k31_lock:
                self._k31_stats["p_writes_failed"] += 1
            self._k31_p_mark_release_locked(req_id, "a posted WRITE failed")
        for req_id in list(done_pushing):
            if req_id in self._send_failures or req_id in failed_pushing:
                # Incl. a post (`transfer`) failure beside WRITEs that drained.
                self._k31_p_mark_release_locked(req_id, "a posted WRITE failed")
                continue
            ranks = self._k31_failed_ranks.pop(req_id, None)
            if ranks:
                if self._k31_p_retry_locked(req_id, ranks, "WRITE descriptors failed"):
                    # Not done: held for its retry (no WRITE in flight, so the
                    # lease reaper may still release it).
                    done_pushing.discard(req_id)
                    self._inflight_pushes.pop(req_id, None)
                continue
            self._k31_note_success(self._inflight_pushes.get(req_id))
            if self._k31_push_attempts.pop(req_id, None):
                with self._k31_lock:
                    self._k31_stats["p_pushes_recovered"] += 1

    def _k31_p_take_releases_locked(self, px_out: list[dict[str, Any]]) -> set[str]:
        """P main thread, under ``_sending_transfers_lock``: requests to release
        now. The fence: none of their WRITEs is being submitted or outstanding
        (``_inflight_pushes`` covers both), so no released block is still
        being read by a WRITE."""
        released: set[str] = set()
        for req_id in list(self._k31_p_release_pending):
            if req_id in self._inflight_pushes:
                continue
            self._k31_p_release_pending.discard(req_id)
            info = self._k31_px_info.pop(req_id, None)
            if req_id in self._k31_p_no_abort:
                # A WRITE of it was only released, not known stopped.
                self._k31_p_no_abort.discard(req_id)
                if info is not None:
                    with self._k31_lock:
                        self._k31_stats["p_aborts_withheld_write_timeout"] += 1
            elif info is not None:
                px_out.append(info)
            if req_id in self._reqs_to_send or req_id in self._reqs_to_process:
                released.add(req_id)
            self._k31_p_forget_locked(req_id)
        if released:
            with self._k31_lock:
                self._k31_stats["p_requests_released"] += len(released)
        return released

    def _k31_handle_cancel(self, agent: Any, notif: bytes) -> None:
        """P writer: D gave up on a request. Never write it again, release it
        once none of its WRITEs is in flight, and answer with PUSH_ABORT."""
        try:
            payload = msgspec.msgpack.decode(notif[len(K31_PUSH_CANCEL_PREFIX) :])
            d_req_id = payload["request_id"]
            assert isinstance(d_req_id, str)
            payload["decode_engine_id"]  # noqa: B018 (checked here)
        except Exception:
            logger.warning("Malformed PUSH_CANCEL notif; dropping.", exc_info=True)
            return
        self._k31_stat("p_cancels_received")
        base = get_base_request_id(d_req_id)
        # Keyed by the exact D request id: a retry of the same client request
        # (same base id) within the TTL is a different D request.
        self._k31_cancelled[d_req_id] = (time.perf_counter(), payload)
        self._pending_d_registrations.pop(d_req_id, None)
        req_ids = {
            r for r in self._push_finished_blocks if get_base_request_id(r) == base
        }
        for r in req_ids:
            del self._push_finished_blocks[r]
        with self._sending_transfers_lock:
            # Announced (leased), started (incl. held for a handshake or a
            # retry) or with WRITEs in flight. Pushes not started yet (F1 fence
            # holds, deferred handshakes) see the cancelled mark in
            # _do_start_push_kv. A P request already matched to a registration
            # matches only if that registration is this D request.
            def _matches(r: str) -> bool:
                if get_base_request_id(r) != base:
                    return False
                args = self._k31_push_args.get(r)
                return args is None or args[1].get("request_id") == d_req_id

            same_base = {
                r
                for r in (
                    *self._reqs_to_send,
                    *self._k31_push_args,
                    *self._inflight_pushes,
                )
                if get_base_request_id(r) == base
            }
            req_ids.update(r for r in same_base if _matches(r))
            for r in req_ids:
                self._k31_p_mark_release_locked(r, "D cancelled it", payload)
        if not req_ids:
            # Nothing announced or in flight here: answer now, and release the
            # request without a WRITE if P announces it later (only when no
            # request of this base id is here at all: one matched to another
            # D request means this cancel is for an older attempt).
            if not same_base:
                self._k31_cancelled_unseen[base] = (time.perf_counter(), payload)
            self._k31_send_px(payload, 0)

    def _k31_send_px(self, info: dict[str, Any], attempt: int) -> None:
        """P writer: PUSH_ABORT to the D engine's ranks this worker writes.

        ``attempt`` counts sends that reached the wire and failed. While the
        engine is dead (backoff) or has no agents yet (re-handshake), the abort
        is held without using an attempt, up to _K31_PX_DEADLINE_S: the engine
        is usually dead exactly when an abort is needed (fault in tests: 3
        quick attempts against a dead engine left D waiting for its watchdog).
        """
        engine_id = info["decode_engine_id"]
        now = time.perf_counter()
        t0 = info.setdefault("_k31_px_t0", now)
        msg = K31_PUSH_ABORT_PREFIX + f"{info['request_id']}:{self.world_size}".encode()
        with self._k31_lock:
            dead = engine_id in self._k31_dead_d
        with self._handshake_lock:
            agents = list((self._remote_agents.get(engine_id) or {}).values())
        sent = 0
        tried = not dead and bool(agents)
        for agent_name in agents if tried else []:
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=msg)
                sent += 1
            except Exception as e:
                self._k31_mark_dead(
                    self._k31_dead_d, engine_id, "PUSH_ABORT failed", e
                )
        if sent:
            self._k31_stat("p_aborts_sent")
            if now - t0 > 1.0:
                self._k31_stat("p_aborts_sent_late")
            return
        if tried:
            attempt += 1
        if attempt >= _K31_PX_SEND_ATTEMPTS or now - t0 > _K31_PX_DEADLINE_S:
            self._k31_stat("p_aborts_unsent")
            self._k31_event(
                "p_abort_unsent",
                "could not tell D engine %s that request %s will not be written; "
                "D's own failure handling ends its wait.",
                engine_id,
                info["request_id"],
            )
            return
        if not dead and not agents:
            try:
                self._ensure_handshake(
                    engine_id,
                    info["decode_host"],
                    info["decode_port"],
                    info["decode_tp_size"],
                    pp_size=info.get("decode_pp_size", 1),
                )
            except Exception:
                logger.debug("PUSH_ABORT handshake failed", exc_info=True)
        delay = (
            min(_K31_RECOVER_MIN_BACKOFF_S * 2 ** (attempt - 1), _K31_RECOVER_MAX_BACKOFF_S)
            if tried
            else min(_K31_RECOVER_MIN_BACKOFF_S, 1.0)
        )
        self._k31_px_held.append((info, attempt, now + delay))

    def _k31_writer_step(self) -> None:
        """Writer thread: drive re-sends (D), re-pushes and PUSH_ABORTs (P)."""
        now = time.perf_counter()
        # D: PUSH_REGs whose handshake failed (nothing was sent).
        while True:
            try:
                rid, rd = self._k31_reg_retry_inbox.get_nowait()
            except queue.Empty:
                break
            self._k31_d_reg_after_send(rid, rd, {}, {}, set(), None)
        if self._k31_reg_held:
            held_regs, self._k31_reg_held = self._k31_reg_held, []
            for rid, rd in held_regs:
                st = self._k31_reg_state.get(rid)
                if st is None or rid not in self._recving_metadata:
                    self._k31_reg_state.pop(rid, None)
                    continue
                with self._k31_lock:
                    dead = st.engine_id in self._k31_dead_p
                if dead or now < st.next_try:
                    self._k31_reg_held.append((rid, rd))
                    continue
                self._send_registration_to_p(rid, rd)
        # D: PUSH_CANCELs held for a dead / re-handshaking engine.
        if self._k31_d_cancel_held:
            held_c, self._k31_d_cancel_held = self._k31_d_cancel_held, []
            for rid, rd, msg, left, t0 in held_c:
                if rid not in self._recving_metadata:
                    continue
                eid = rd["remote_engine_id"]
                left = self._k31_d_send_cancel(eid, msg, left)
                if not left:
                    continue
                with self._k31_lock:
                    dead = eid in self._k31_dead_p
                with self._handshake_lock:
                    present = eid in self._remote_agents
                if not dead and not present:
                    # Its heartbeats are stripped, so nothing else may
                    # re-handshake this engine: do it here (background).
                    try:
                        self._ensure_handshake(
                            eid,
                            rd["remote_host"],
                            rd["remote_port"],
                            rd["remote_tp_size"],
                            pp_size=rd.get("remote_pp_size", 1),
                            notif_agents_only=True,
                        )
                    except Exception:
                        logger.debug("PUSH_CANCEL handshake failed", exc_info=True)
                    left = self._k31_d_send_cancel(eid, msg, left)  # if it was quick
                    if not left:
                        continue
                if now - t0 > _K31_PX_DEADLINE_S:
                    self._k31_stat("d_cancels_unsent")
                    continue  # The watchdog quarantine ends the wait.
                self._k31_d_cancel_held.append((rid, rd, msg, left, t0))
        # P: drop dead engines, then re-push.
        self._k31_p_drop_ready_engines(now)
        while True:
            try:
                self._k31_retry_held.append(self._k31_retry_inbox.get_nowait())
            except queue.Empty:
                break
        if self._k31_retry_held:
            held_push, self._k31_retry_held = self._k31_retry_held, []
            for item in held_push:
                rid, blocks, rd, ranks, not_before = item
                with self._k31_lock:
                    dead = rd["decode_engine_id"] in self._k31_dead_d
                if dead or now < not_before:
                    self._k31_retry_held.append(item)
                    continue
                if ranks:
                    with self._sending_transfers_lock:
                        self._k31_only_ranks[rid] = set(ranks)
                self._do_start_push_kv(rid, blocks, rd)
        # P: PUSH_ABORTs.
        while True:
            try:
                self._k31_px_held.append((self._k31_px_inbox.get_nowait(), 0, 0.0))
            except queue.Empty:
                break
        if self._k31_px_held:
            held_px, self._k31_px_held = self._k31_px_held, []
            for info, attempt, not_before in held_px:
                if now < not_before:
                    self._k31_px_held.append((info, attempt, not_before))
                else:
                    self._k31_send_px(info, attempt)
        if (
            self._k31_cancelled or self._k31_cancelled_unseen
        ) and now >= self._k31_next_cancel_gc:
            self._k31_next_cancel_gc = now + 60.0
            for table in (self._k31_cancelled, self._k31_cancelled_unseen):
                for key, (t, _) in list(table.items()):
                    if now - t > _K31_CANCEL_TTL_S:
                        del table[key]

    # --- Matching helpers --------------------------------------------- #

    @staticmethod
    def _pairing_key(
        request_id: str, transfer_id: TransferId | None
    ) -> tuple[bool, str]:
        """What P and D requests pair on: the router's transfer_id, else the
        request id without its random suffix."""
        if transfer_id is not None:
            return True, transfer_id
        return False, get_base_request_id(request_id)

    def _pop_matching_registration(self, request_id: str) -> dict[str, Any] | None:
        """Pop the D-side registration matching *request_id*.

        Without transfer_ids, the exact key first. Then a registration with
        the same pairing key. No match leaves the request unmatched (push not
        started).
        """
        transfer_id = self._push_transfer_ids.get(request_id)
        data = self._pending_d_registrations.get(request_id)
        if transfer_id is None and data is not None and not data.get("transfer_id"):
            return self._pending_d_registrations.pop(request_id)
        key = self._pairing_key(request_id, transfer_id)
        for reg_id, reg in list(self._pending_d_registrations.items()):
            if self._pairing_key(reg_id, reg.get("transfer_id") or None) == key:
                return self._pending_d_registrations.pop(reg_id)
        return None

    def _pop_matching_finished_blocks(
        self, request_id: str, transfer_id: TransferId | None = None
    ) -> tuple[str, BlockIds] | None:
        """Pop the P-side finished blocks matching a D registration.

        Same lookup as `_pop_matching_registration`.
        """
        if transfer_id is None and request_id not in self._push_transfer_ids:
            blocks = self._push_finished_blocks.pop(request_id, None)
            if blocks is not None:
                return request_id, blocks
        key = self._pairing_key(request_id, transfer_id)
        for fin_id in list(self._push_finished_blocks):
            if self._pairing_key(fin_id, self._push_transfer_ids.get(fin_id)) == key:
                return fin_id, self._push_finished_blocks.pop(fin_id)
        return None

    # --- WRITE transfer logic (writer thread) ------------------------- #

    def _reap_expired_send_leases(self, done_sending: set[str]) -> None:
        with self._sending_transfers_lock:
            super()._reap_expired_send_leases(done_sending)
        now = time.perf_counter()
        if now < self._next_held_lease_check:
            return
        self._next_held_lease_check = now + _HELD_LEASE_WARNING_INTERVAL_S
        # Expired leases left after reaping are held for in-flight WRITEs.
        held = [(t, r) for r, t in self._reqs_to_send.items() if now >= t]
        if held:
            expires, req_id = min(held)
            logger.warning(
                "%d expired KV lease(s) held until their in-flight WRITEs end; "
                "the oldest, request %s, expired %.0fs ago.",
                len(held),
                req_id,
                now - expires,
            )

    def _has_inflight_send(self, req_id: str) -> bool:
        # Called by the reaper above, under ``_sending_transfers_lock``.
        return req_id in self._inflight_pushes

    def _evict_stale_engines(self) -> None:
        # The writer and engine threads both start handshakes. The lock
        # serializes their evictions and keeps a push from starting meanwhile.
        with self._sending_transfers_lock:
            super()._evict_stale_engines()

    def _engines_with_inflight_transfers(self) -> set[EngineId]:
        # Called by the eviction above, under ``_sending_transfers_lock``.
        busy = super()._engines_with_inflight_transfers()
        return busy | set(self._inflight_pushes.values())

    def _do_start_push_kv(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        registration_data: dict[str, Any],
    ) -> None:
        # Writer thread: the finishing step's GPU work may still write the blocks.
        fence = self._push_fences.pop(request_id, None)
        if k31_push_f1.ENABLED and fence is not None:
            if not fence.query():
                # F1: hold the push (re-driven by the writer loop every ~1 ms)
                # instead of blocking the writer on it.
                self._push_fences[request_id] = fence
                self._k31_src_held.append(
                    (request_id, local_block_ids, registration_data)
                )
                self._k31_src_held_t0.setdefault(request_id, time.perf_counter())
                return
            t_held = self._k31_src_held_t0.pop(request_id, None)
            if t_held is not None:
                k31_push_f1.stat("f1_hold_n")
                k31_push_f1.stat("f1_hold_s", time.perf_counter() - t_held)
        if fence is not None:
            fence.synchronize()
        with self._sending_transfers_lock:
            # Released requests have left both; their blocks may be reused.
            if (
                request_id not in self._reqs_to_send
                and request_id not in self._reqs_to_process
            ):
                logger.warning("Not pushing KV for %s: already released.", request_id)
                if _K31_PUSH_RECOVER:
                    self._k31_p_forget_locked(request_id)
                return
            engine_id = registration_data["decode_engine_id"]
            if _K31_PUSH_RECOVER:
                d_req_id = registration_data.get("request_id")
                if isinstance(d_req_id, str) and self._k31_is_cancelled(d_req_id):
                    self._k31_p_mark_release_locked(
                        request_id, "D cancelled it", self._k31_cancelled[d_req_id][1]
                    )
                if request_id in self._k31_p_release_pending:
                    # Cancelled or failed: never write it again.
                    self._k31_only_ranks.pop(request_id, None)
                    return
                with self._k31_lock:
                    dead = engine_id in self._k31_dead_d
                if dead:
                    # Wait for the dead engine to be dropped and re-handshaked.
                    self._k31_retry_held.append(
                        (request_id, local_block_ids, registration_data, None, 0.0)
                    )
                    return
                self._k31_push_args[request_id] = (local_block_ids, registration_data)
            self._inflight_pushes[request_id] = engine_id
            self._k31h_writes().started(request_id)  # [KV-harden]
        try:
            self._start_push_kv(request_id, local_block_ids, registration_data)
        finally:
            with self._sending_transfers_lock:
                if not self._sending_transfers.get(request_id):
                    self._inflight_pushes.pop(request_id, None)
                    self._k31h_writes().forget(request_id)  # [KV-harden]
                    if _K31_PUSH_RECOVER:
                        # No WRITE of it is outstanding: decide its fate now.
                        if request_id in self._send_failures:
                            self._k31_p_mark_release_locked(
                                request_id, "WRITE submission failed"
                            )
                        elif ranks := self._k31_failed_ranks.pop(request_id, None):
                            self._k31_p_retry_locked(
                                request_id, ranks, "WRITE descriptors failed"
                            )

    def _start_push_kv(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        registration_data: dict[str, Any],
    ) -> None:
        """Start push-based KV transfer from P worker to D node.

        The P→D handshake runs on the base worker's background executor.
        If it isn't ready yet we register a completion callback, defer the
        WRITE, and re-drive this request via `_deferred_push_inbox` once
        the handshake resolves -- so the writer thread never blocks on the
        network (mirrors `_send_registration_to_p`).
        """
        if not local_block_ids:
            logger.warning("No local blocks to push for request %s", request_id)
            return

        # ``local_block_ids`` are P's logical block IDs; ``remote_block_ids``
        # (D's, from the PUSH_REG notif) are also logical.
        decode_engine_id = registration_data["decode_engine_id"]
        remote_block_ids = registration_data["local_block_ids"]
        decode_request_id = registration_data["request_id"]
        decode_pp_size = registration_data.get("decode_pp_size", 1)
        if decode_pp_size not in (1, self.pp_size):
            raise NotImplementedError(
                f"Prefill PP {self.pp_size} cannot push to decode PP {decode_pp_size}; "
                "a pipeline-parallel decode needs the same PP size."
            )

        # Runs on the background executor; defer the WRITE until it's ready.
        fut = self._ensure_handshake(
            decode_engine_id,
            registration_data["decode_host"],
            registration_data["decode_port"],
            registration_data["decode_tp_size"],
            pp_size=decode_pp_size,
        )
        if fut is not None:

            def _on_handshake(
                f: Future[tuple[dict[tuple[int, int], str], float]],
                rid: str = request_id,
                blocks: BlockIds = local_block_ids,
                rd: dict[str, Any] = registration_data,
            ) -> None:
                if (e := f.exception()) is not None:
                    # The engine reclaims the blocks via the TTL so we dont free here
                    self._log_failure(
                        failure_type="push_handshake_failed", req_id=rid, error=e
                    )
                    if _K31_PUSH_RECOVER:
                        # Nothing was written: push again, or release now.
                        self._k31_stat("p_handshakes_failed")
                        with self._sending_transfers_lock:
                            self._k31_p_retry_locked(rid, None, "handshake failed")
                    return
                self._deferred_push_inbox.put((rid, blocks, rd))
                self._push_writer_wake.set()

            fut.add_done_callback(_on_handshake)
            return
        # Keep the engine alive while it is actively receiving pushes, mirroring
        # how pull-mode transfers touch _engine_last_active in start_load_kv.
        self._engine_last_active[decode_engine_id] = time.perf_counter()

        logical_local = self._as_grouped_block_ids(local_block_ids)
        logical_remote = self._as_grouped_block_ids(remote_block_ids)
        physical_local = self._logical_to_kernel_block_ids(
            logical_local, self._physical_blocks_per_logical_kv_block
        )

        push_meta = ReqMeta(
            local_block_ids=logical_local,
            local_physical_block_ids=physical_local,
            tp_size=self.world_size,
            remote=RemoteMeta(
                block_ids=logical_remote,
                host="",
                port=0,
                engine_id=decode_engine_id,
                request_id=decode_request_id,
            ),
        )

        t0 = time.perf_counter()
        self._xfer_blocks_for_req(req_id=request_id, meta=push_meta)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > 200.0:
            logger.warning(
                "_do_start_push_kv for %s took %.1fms (slow NIXL submission)",
                request_id,
                elapsed_ms,
            )

    @staticmethod
    def _as_grouped_block_ids(block_ids: BlockIds) -> BlockIds:
        """Normalise a sequence of block IDs to a tuple-of-groups shape.

        `BlockIds` is canonically a tuple of per-group lists, but some
        registration payloads collapse a single-group case to a flat
        list. Re-wrap that case so downstream group-aware helpers see a
        consistent shape."""
        if block_ids and not isinstance(block_ids[0], (list, tuple)):
            return (list(block_ids),)
        return block_ids

    def _xfer_blocks_for_req(self, req_id: str, meta: ReqMeta):
        """Issue WRITE transfers to one or more remote TP ranks."""
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)

        # Expand D's logical IDs using the ratio learned during the
        # NIXL handshake. ``meta`` is freshly built by
        # ``_do_start_push_kv`` so mutating it here is safe.
        meta.remote.block_ids = self._logical_to_kernel_block_ids(
            meta.remote.block_ids,
            remote_info.remote_physical_blocks_per_logical,
        )
        remote_block_ids = meta.remote.block_ids
        local_block_ids = meta.local_physical_block_ids
        if not self._single_remote_stage(engine_id).pairs.groups_match:
            raise NotImplementedError(
                "NixlPushConnector does not support different producer and "
                "consumer cache-group layouts"
            )

        # MLA latent is replicated across D's TP ranks: the tp-mapping
        # collapses it to one rank (fine for reads), but push must WRITE every
        # D rank or the rest decode stale KV. For hybrid MLA+SSM the sharded
        # SSM state already targets every covered D rank, so only the
        # attention groups need widening; pure MLA writes to all handshaked
        # ranks (only the dst differs per rank).
        replicate_attn = self.use_mla and tp_ratio < 0
        if replicate_attn and not self._has_mamba:
            assert len(plan.all_source_ranks) == 1
            write_ranks = sorted(self._single_remote_stage(engine_id).xfer_side_handles)
        else:
            write_ranks = list(plan.all_source_ranks)

        num_groups = len(local_block_ids)

        def group_ids(block_ids: BlockIds, rank: int) -> BlockIds:
            return [
                list(block_ids[g])
                if (self._is_csa_linear and tp_ratio < 0)
                or (replicate_attn and _is_attention_spec(self._group_spec_types[g]))
                or rank in plan.source_ranks_per_group[g]
                else []
                for g in range(num_groups)
            ]

        read_specs = [
            ReadSpec(
                remote_rank=rank,
                local_block_ids=group_ids(local_block_ids, rank),
                remote_block_ids=group_ids(remote_block_ids, rank),
            )
            for rank in write_ranks
        ]

        only_ranks = None
        if _K31_PUSH_RECOVER:
            with self._sending_transfers_lock:
                only_ranks = self._k31_only_ranks.pop(req_id, None)

        handles: list[int] = []
        for i, spec in enumerate(read_specs):
            if only_ranks is not None and spec.remote_rank not in only_ranks:
                continue  # Has its KV already (retry after a failed prep).
            remote_block_size = remote_info.remote_block_size
            logger.debug(
                "Remote agent %s available, calling _xfer_blocks"
                " on remote rank %s with remote block size %s for req %s",
                meta.remote.engine_id,
                spec.remote_rank,
                remote_block_size,
                req_id,
            )
            if tp_ratio < 0 and (not self.use_mla or len(plan.all_source_ranks) > 1):
                # Multiple targets: write each rank its chunk of local memory.
                # Hybrid MLA+SSM also lands here: its split handles replicate
                # the attention descriptors and chunk only the SSM state.
                split_key = (tp_ratio, remote_block_size)
                local_xfer_side_handle = self.src_xfer_handles_by_tp_ratio[split_key][i]
            else:
                local_xfer_side_handle = self.src_xfer_handles_by_block_size[
                    remote_block_size
                ]

            remote_xfer_side_handle = self._single_remote_stage(
                meta.remote.engine_id
            ).xfer_side_handles[spec.remote_rank]

            handle = self._xfer_blocks(
                read_spec=spec,
                request_id=req_id,
                dst_engine_id=meta.remote.engine_id,
                remote_request_id=meta.remote.request_id,
                local_xfer_side_handle=local_xfer_side_handle,
                remote_xfer_side_handle=remote_xfer_side_handle,
            )
            if handle is not None:
                handles.append(handle)

        # Publish all the request's WRITE handles in one locked update: a
        # partial set would let ``_pop_done_transfers`` finish the request
        # early, then double-report it as the remaining writes land.
        if handles:
            with self._sending_transfers_lock:
                self._sending_transfers[req_id].extend(handles)

    def _xfer_blocks(
        self,
        read_spec: ReadSpec,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        local_xfer_side_handle: int,
        remote_xfer_side_handle: int,
    ) -> int | None:
        """Post a WRITE point-to-point xfer request.

        Returns the in-flight transfer handle (so the caller can track all of
        a request's handles atomically), or `None` if nothing was submitted.
        """
        assert self.transfer_topo is not None
        remote_rank = read_spec.remote_rank
        local_block_ids = read_spec.local_block_ids
        remote_block_ids = read_spec.remote_block_ids

        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)

        # The notif D receives when the WRITE completes, with the request's KV
        # checksums if the scheduler sent any.
        if (checksums := self._push_kv_checksums.get(request_id)) is not None:
            notif_id = KV_CHECKSUM_NOTIF_PREFIX + msgspec.msgpack.encode(
                (remote_request_id, self.world_size, checksums)
            )
        else:
            notif_id = f"{remote_request_id}:{self.world_size}".encode()

        if len(local_block_ids) == 0:
            logger.warning("No blocks to push for request %s", request_id)
            return None

        # Prefix caching: D allocated only uncached blocks, so on a partial hit it
        # sends fewer than P's. End-trim P's blocks to that same suffix so we WRITE only
        # the uncomputed tail into D's slots. Runs on kernel ids, post-expansion.
        remote_block_ids, local_block_ids = self._apply_prefix_caching(
            decode_block_ids=remote_block_ids,
            prefill_block_ids=local_block_ids,
            decode_physical_per_logical=remote_info.remote_physical_blocks_per_logical,
            prefill_physical_per_logical=self._physical_blocks_per_logical_kv_block,
        )

        local_block_ids = list(local_block_ids)
        remote_block_ids = list(remote_block_ids)
        assert len(local_block_ids) == len(remote_block_ids), (
            f"push group-count mismatch for {request_id}: {len(local_block_ids)} "
            f"local vs {len(remote_block_ids)} remote groups"
        )
        for i in range(len(local_block_ids)):
            assert len(local_block_ids[i]) == len(remote_block_ids[i]), (
                f"push block-count mismatch for {request_id} group {i}: "
                f"{len(local_block_ids[i])} local vs "
                f"{len(remote_block_ids[i])} remote blocks"
            )

        # Get descs ids. Pair k writes local region pairs.local[k] into remote
        # region pairs.remote[k] at its cache group's blocks.
        stage = self._single_remote_stage(dst_engine_id)
        pairs = stage.pairs
        remote_block_descs_ids = self._compute_desc_ids(
            block_ids=remote_block_ids,
            dst_num_blocks=self.dst_num_blocks[dst_engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=remote_info.remote_physical_blocks_per_logical,
            region_num_blocks=stage.region_num_blocks,
            pairs=(pairs.remote, pairs.group),
            ssm_regions=pairs.remote_ssm_regions,
        )
        local_block_descs_ids = self._compute_desc_ids(
            block_ids=local_block_ids,
            dst_num_blocks=self.dst_num_blocks[self.engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
            region_num_blocks=self.region_num_blocks,
            pairs=(pairs.local, pairs.group),
        )

        assert len(local_block_descs_ids) == len(remote_block_descs_ids)

        handle = None
        try:
            handle = self.nixl_wrapper.make_prepped_xfer(
                "WRITE",
                local_xfer_side_handle,
                local_block_descs_ids,
                remote_xfer_side_handle,
                remote_block_descs_ids,
                notif_msg=notif_id,
            )
            self.nixl_wrapper.transfer(handle)
            # Caller tracks the handle (atomically with the request's other
            # writes) so P can free blocks once all of them are done.
            return handle
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Push WRITE submission failed; releasing handle",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            # On the P side this WRITE failure is purely outbound; we
            # don't have a ``_recving_metadata`` entry to invalidate, so
            # we just release the handle and let the engine reschedule
            # via the lease / watchdog.
            with self._sending_transfers_lock:
                if _K31_PUSH_RECOVER and handle is None:
                    # Nothing of it was posted: this rank can be written again.
                    self._k31_failed_ranks.setdefault(request_id, set()).add(
                        remote_rank
                    )
                else:
                    self._send_failures.add(request_id)
            if _K31_PUSH_RECOVER:
                self._k31_stat("p_write_submit_failed")
                self._k31_mark_dead(
                    self._k31_dead_d, dst_engine_id, "WRITE submission failed", e
                )
            if not self._handle_failed_transfer(request_id, handle):
                return handle
            return None

    # --- Notification handling on engine main thread ------------------ #

    def _get_new_notifs(self) -> set[str]:
        """Drain HB / completion notifs forwarded by the writer thread.

        The writer owns `nixl_wrapper.get_new_notifs` for push; PUSH_REG
        notifs are handled there. P learns of finished pushes from its WRITE
        handles, so this never reports finished sends.
        """
        touched: set[str] = set()
        while True:
            try:
                item = self._pending_completion_notifs.get_nowait()
            except queue.Empty:
                break
            # With push recovery on, the writer forwards (sender, notif).
            sender, notif = item if isinstance(item, tuple) else (None, item)
            if notif.startswith(K31_PUSH_ABORT_PREFIX):
                if (aborted := self._k31_d_on_abort(sender, notif)) is not None:
                    touched.add(aborted)
                continue

            if notif.startswith(KV_CHECKSUM_NOTIF_PREFIX):
                try:
                    req_id, tp_size, checksums = msgspec.msgpack.decode(
                        notif[len(KV_CHECKSUM_NOTIF_PREFIX) :],
                        type=tuple[str, int, bytes],
                    )
                except msgspec.DecodeError:
                    logger.exception("Failed to decode a KV checksum notif")
                    continue
                if req_id in self._recving_metadata:
                    self._received_kv_checksums[req_id] = checksums
            else:
                msg = notif.decode("utf-8")
                if msg.startswith(HB_NOTIF_PREFIX):
                    self._handle_heartbeat(msg[len(HB_NOTIF_PREFIX) :])
                    continue

                req_id, tp_size = msg.rsplit(":", 1)

            if (meta := self._recving_metadata.get(req_id)) is None:
                # The lease may have expired before the notif arrived.
                self.xfer_stats.record_notification_after_expiry()
                logger.error(
                    "Unrecognized request %s notif (may have expired).", req_id
                )
                continue
            # Consumer waits for one notif per producer rank writing
            # here: pp_size stages * producers-per-consumer (>1 when
            # producer TP > consumer TP; tp_size is the producer TP).
            # With equal PP sizes only the paired stage writes here.
            producers_per_consumer = max(1, int(tp_size) // self.world_size)
            num_stages = 1 if meta.pp_size == self.pp_size else meta.pp_size
            expected_notifs = num_stages * producers_per_consumer
            if _K31_PUSH_RECOVER and sender is not None:
                # Count each producer once: a duplicate notif must never stand
                # in for a producer whose WRITE has not landed.
                senders = self._k31_done_senders.setdefault(req_id, set())
                if sender in senders:
                    self._k31_stat("d_duplicate_notifs_ignored")
                    continue
                senders.add(sender)
                self._k31_expected[req_id] = expected_notifs
                self.consumer_notification_counts_by_req[req_id] = len(senders)
            else:
                self.consumer_notification_counts_by_req[req_id] += 1
            if self.consumer_notification_counts_by_req[req_id] < expected_notifs:
                touched.add(req_id)
                continue
            del self.consumer_notification_counts_by_req[req_id]
            if _K31_PUSH_RECOVER:
                self._k31_d_forget(req_id)
            # P drove the transfer (we own no NIXL handle), so
            # materialise an empty ``_recving_transfers`` entry for
            # ``_pop_done_transfers`` to report done.
            self._recving_transfers.setdefault(req_id, [])
        if _K31_PUSH_RECOVER:
            self._k31_d_check_fates(touched)
        return set()

    def get_transfer_results(self) -> KVConnectorTransferResults:
        # Engine main thread asking for completions: also wake the writer
        # so it gets a chance to drain NIXL notifs (heartbeats, completion
        # notifs, late PUSH_REGs) even if it had been parked.
        self._push_writer_wake.set()

        results = super().get_transfer_results()
        done_sending = results.finished_sending

        # ``_pop_done_transfers`` mutates ``_sending_transfers``; the
        # writer thread also appends to it, so guard the pop.
        px_out: list[dict[str, Any]] = []
        with self._sending_transfers_lock:
            # [KV-harden] WRITEs in flight past VLLM_K31_P_WRITE_TIMEOUT_S.
            timed_out = self._k31h_release_stuck_writes()
            done_pushing, failed_pushing = self._pop_done_transfers(
                self._sending_transfers
            )
            done_pushing |= timed_out  # [KV-harden]
            if _K31_PUSH_RECOVER:
                # [KV-harden] A WRITE released by the timeout failed after it
                # was posted: release the request, never re-write it, and do
                # not tell D (the WRITE may still be landing).
                self._k31_p_no_abort.update(timed_out)
                self._k31_p_after_poll_locked(done_pushing, failed_pushing | timed_out)
            for req_id in done_pushing:
                self._inflight_pushes.pop(req_id, None)
                self._k31h_writes().forget(req_id)  # [KV-harden]
            # Remember failures until the final sibling WRITE completes.
            self._send_failures.update(failed_pushing)
            # [KV-harden] Pushes that failed and have no WRITE left.
            failed_done = done_pushing & self._send_failures
            successful = {
                req_id
                for req_id in done_pushing - self._send_failures
                if req_id in self._reqs_to_send or req_id in self._reqs_to_process
            }
            released: set[str] = set()
            if _K31_PUSH_RECOVER:
                released = self._k31_p_take_releases_locked(px_out)
            self._send_failures.difference_update(done_pushing | done_sending | released)
        # [KV-harden] begin: a failed push frees its blocks after a short
        # grace instead of whenever D's heartbeats stop (push recovery, when on,
        # releases it at once once its WRITEs end).
        lease_cap = self._k31h_lease()
        for req_id in failed_done - done_sending - released:
            lease_cap.push_failed(req_id, self._reqs_to_send)
        # [KV-harden] end
        # Expired requests were already reported, even if their WRITEs finish later.
        done_pushing = successful | released
        for req_id in done_pushing:
            self._reqs_to_send.pop(req_id, None)
            self._reqs_to_process.discard(req_id)
            done_sending.add(req_id)
        if _K31_PUSH_RECOVER:
            if done_sending:
                with self._sending_transfers_lock:
                    for req_id in done_sending:
                        self._k31_p_forget_locked(req_id)
            for info in px_out:
                self._k31_px_inbox.put(info)
        for req_id in done_sending:
            lease_cap.forget(req_id)  # [KV-harden]
        self._k31h_log_p_stats()  # [KV-harden]

        # Tell the writer to drop any state it still holds for any
        # request that just finished (push completed) or expired
        # (lease ran out without a D registration ever arriving).
        for req_id in done_sending:
            self._evict_finished_inbox.put(req_id)
        if done_sending:
            self._push_writer_wake.set()

        results.kv_checksums = self._received_kv_checksums
        self._received_kv_checksums = {}
        return results

    # [KV-harden] begin: P/D safety nets (k31_harden.py).
    def _k31h_lease(self) -> k31_harden.LeaseCap:
        cap = getattr(self, "_k31h_lease_cap", None)
        if cap is None:
            cap = self._k31h_lease_cap = k31_harden.LeaseCap()
        return cap

    def _k31h_writes(self) -> k31_harden.WriteTimer:
        timer = getattr(self, "_k31h_write_timer", None)
        if timer is None:
            timer = self._k31h_write_timer = k31_harden.WriteTimer()
        return timer

    def _k31h_reg_arrival(self) -> dict[str, float]:
        """Writer thread: when each unmatched D registration arrived."""
        arrivals = getattr(self, "_k31h_reg_t", None)
        if arrivals is None:
            arrivals = self._k31h_reg_t = {}
        return arrivals

    def _handle_heartbeat(self, payload: str) -> None:
        super()._handle_heartbeat(payload)
        # [KV-harden] A heartbeat cannot extend a lease past its cap.
        lease_cap = self._k31h_lease()
        for req_id in payload.split(","):
            if req_id in self._reqs_to_send:
                self._reqs_to_send[req_id] = lease_cap.clamp(
                    req_id, self._reqs_to_send[req_id]
                )

    def _k31h_release_stuck_writes(self) -> set[str]:
        """Under `_sending_transfers_lock`. Release the WRITE handles of pushes
        in flight past VLLM_K31_P_WRITE_TIMEOUT_S. A request all of whose
        handles released is returned as done and remembered as failed. A
        handle that fails to release is kept, and the request stays leased."""
        timer = self._k31h_writes()
        done: set[str] = set()
        for req_id in timer.expired():
            handles = self._sending_transfers.get(req_id)
            if not handles:
                timer.forget(req_id)
                continue
            kept = [h for h in handles if not self._try_release_xfer_handle(req_id, h)]
            if kept:
                timer.n_release_failed += 1
                self._sending_transfers[req_id] = kept
                continue
            timer.n_timed_out += 1
            logger.warning(
                "[KV-harden] push of %s to %s did not finish within %.0f s; "
                "released its %d WRITE(s) and treating it as failed.",
                req_id,
                self._inflight_pushes.get(req_id, "?"),
                timer.timeout_s,
                len(handles),
            )
            del self._sending_transfers[req_id]
            self._send_failures.add(req_id)
            timer.forget(req_id)
            done.add(req_id)
        return done

    def _k31h_sweep_pending_regs(self) -> None:
        """Writer thread: drop D registrations that never matched finished
        blocks (e.g. P released the request before D registered). D's recv
        watchdog resolves the request on its side."""
        arrivals = self._k31h_reg_arrival()
        if not arrivals:
            return
        now = time.perf_counter()
        if now < getattr(self, "_k31h_next_reg_sweep", 0.0):
            return
        self._k31h_next_reg_sweep = now + 10.0
        ttl = k31_harden.KV_LEASE_MAX_S if k31_harden.KV_LEASE_MAX_S > 0 else 600.0
        dropped = 0
        for rid in list(arrivals):
            if rid not in self._pending_d_registrations:
                del arrivals[rid]
            elif now - arrivals[rid] > ttl:
                del arrivals[rid]
                del self._pending_d_registrations[rid]
                dropped += 1
        if dropped:
            logger.warning(
                "[KV-harden] dropped %d D registration(s) unmatched for over "
                "%.0f s",
                dropped,
                ttl,
            )

    def _k31h_log_p_stats(self) -> None:
        stats = getattr(self, "_k31h_stats", None)
        if stats is None:
            return
        lease_cap = self._k31h_lease()
        timer = self._k31h_writes()
        stats.maybe_log(
            "P push leases",
            heartbeat_extensions_capped=lease_cap.n_capped,
            failed_push_leases_shortened=lease_cap.n_shortened,
            writes_timed_out=timer.n_timed_out,
            write_release_failures=timer.n_release_failed,
        )

    def k31h_abandon(self, req_id: str) -> None:
        """Main thread, D side: start abandoning the recv of `req_id` now,
        whatever its age (for the push lane's fallback). It is reported failed
        once P can no longer write into its blocks."""
        if req_id in self._recving_metadata:
            self._k31h_abandon_recv(req_id)

    def k31h_fail_now(self, req_id: str) -> None:
        """Main thread, D side: report the recv failed at the next poll. Call
        only when no WRITE from P can still land in its blocks."""
        if req_id in self._recving_metadata:
            self._k31h_abandon_recv(req_id)
            self._k31h_recv_wd().defer(req_id, 0.0)

    # [KV-harden] end
