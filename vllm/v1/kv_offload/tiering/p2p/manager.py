# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""P2PSecondaryTierManager: Secondary tier for P2P KV cache sharing.

Owns transports and a single bidirectional P2PSession per remote peer.
"""

from __future__ import annotations

import contextlib
import sys
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from typing_extensions import override

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_none_hash_seed
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    OffloadPolicy,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    SecondaryTierRequestContext,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.deferred_setup import DeferredPrimaryRegionSetup
from vllm.v1.kv_offload.tiering.p2p.control import ControlTransport, ZmqTransport
from vllm.v1.kv_offload.tiering.p2p.data import DataTransport, NixlTransport
from vllm.v1.kv_offload.tiering.p2p.session import P2PSession
from vllm.v1.kv_offload.tiering.p2p.session.protocol import (
    TYPE_KEY,
    ConnectMsg,
    DisconnectMsg,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec
    from vllm.v1.kv_offload.tiering.base import ParentManager
    from vllm.v1.kv_offload.tiering.p2p.control.base import ControlConnection

logger = init_logger(__name__)

# Reap unbound store batches that have been parked without a FetchMsg
# binding them to a session for longer than this. Protects against the
# prefiller buffering blocks for a decoder that never asks (decoder died,
# network partition, lost kv_request_id). Applies only while a batch is
# unbound: binding hands it to the session, which times the job out under
# _STORE_TIMEOUT_S instead.
# Overridable per tier via the ``unbound_store_timeout_s`` config key.
_UNBOUND_STORE_TIMEOUT_S = 60.0

# How long a reaped kv_request_id is remembered so a fetch that arrives
# after the reap can be rejected immediately. Must exceed the consumer's
# longer load timeout (session.client._PD_LOAD_TIMEOUT_S): past that the
# consumer has already given up on its own, so there is nobody left to reject.
_REAPED_ID_RETENTION_S = 60.0

# Time we wait during shutdown for inflight transfers to drain via
# cancel(mode="wait") before falling back to mode="immediate". Bounded
# so a wedged peer can't hang shutdown.
_SHUTDOWN_DRAIN_TIMEOUT_S = 3.0

# Sleep between iterations of the bounded drain loops in drain_jobs() and
# _drain_inflight_for_shutdown(). Short enough to keep latency low, long
# enough to avoid busy-spinning the scheduler thread.
_DRAIN_SLEEP_S = 0.001

# Longest a reaped session's still-running transfer keeps its source pins.
# NIXL may never report a wedged transfer terminal, and a hold without a
# bound would look like a full cache; past this the handle is released.
# The peer cannot reconnect while it holds retained transfers (see
# _retained_peer), so this also bounds how long it stays unreachable.
_RETAINED_HOLD_CAP_S = 30.0

# Idle sessions are only reaped when remaining capacity is at most this
# many slots. Session setup is expensive; below this headroom, keep idle
# peers so a later burst does not pay handshake again.
_IDLE_REAP_HEADROOM = 8

# Reconnect backoff after a session ends on a data-plane fault, as for
# NixlConnector's invalid peers: the first fault reconnects at once; a
# repeat within the max of the previous wait expiring doubles the wait.
# Expiry is by time alone: no successful transfer is required, so a peer
# that is merely idle for the max starts over at an immediate reconnect.
_RECONNECT_MIN_BACKOFF_S = 1.0
_RECONNECT_MAX_BACKOFF_S = 60.0


def _remote_prefiller_params(kv_params: dict | None) -> dict | None:
    """Return the `remote_prefiller` sub-dict, or None if absent.

    Set on decoder requests to name the remote prefiller they pull from;
    carries kv_request_id, remote_host, remote_port.
    """
    if not isinstance(kv_params, dict):
        return None
    val = kv_params.get("remote_prefiller")
    return val if isinstance(val, dict) else None


def _remote_decoder_params(kv_params: dict | None) -> dict | None:
    """Return the `remote_decoder` sub-dict, or None if absent or null.

    Set on prefiller requests to name the remote decoder they serve;
    carries kv_request_id. A present but non-dict value is treated as an
    empty dict so submit_store fails closed instead of storing locally.
    """
    if not isinstance(kv_params, dict):
        return None
    val = kv_params.get("remote_decoder")
    if val is None:
        return None
    return val if isinstance(val, dict) else {}


def _remote_kv_source_params(kv_params: dict | None) -> dict | None:
    """Return the `remote_kv_source` sub-dict, or None if absent.

    Set on symmetric-P2P consumer requests to name the remote source they
    pull from; carries kv_request_id, remote_host, remote_port.
    """
    if not isinstance(kv_params, dict):
        return None
    val = kv_params.get("remote_kv_source")
    return val if isinstance(val, dict) else None


def _peer_id_from_params(role_params: dict) -> str | None:
    """Build `host:port` peer_id from a role-scoped sub-dict, or None."""
    host = role_params.get("remote_host")
    port = role_params.get("remote_port")
    if host and port:
        return f"{host}:{port}"
    return None


def _request_id_from_params(role_params: dict) -> str | None:
    request_id = role_params.get("kv_request_id")
    return request_id if isinstance(request_id, str) and request_id else None


@dataclass(frozen=True, slots=True)
class P2PSourceInfo:
    """Consumer side: this request fetches from a remote (prefiller or peer)."""

    kv_request_id: str
    peer_id: str
    do_probe: bool  # False for remote_prefiller (PD), True for remote_kv_source


@dataclass(frozen=True, slots=True)
class P2PDestInfo:
    """Producer side: a remote fetches this request's blocks from us.

    `kv_request_id` is None when the `remote_decoder` block is present
    but malformed (no id); the block's presence still marks the request as
    remote-decode, so submit_store must fail rather than store locally.
    """

    kv_request_id: str | None


def _parse_source(kv_params: dict | None) -> P2PSourceInfo | None:
    """Parse the consumer sub-dict (PD `remote_prefiller` or symmetric
    `remote_kv_source`) into a `P2PSourceInfo`, or None if absent/incomplete."""
    role = _remote_prefiller_params(kv_params)
    do_probe = False
    if role is None:
        role = _remote_kv_source_params(kv_params)
        do_probe = True
    if not role:
        return None
    peer_id = _peer_id_from_params(role)
    kv_request_id = _request_id_from_params(role)
    if peer_id is None or kv_request_id is None:
        return None
    return P2PSourceInfo(
        kv_request_id=kv_request_id,
        peer_id=peer_id,
        do_probe=do_probe,
    )


def _parse_dest(kv_params: dict | None) -> P2PDestInfo | None:
    """Parse the producer `remote_decoder` sub-dict into a `P2PDestInfo`,
    or None if the block is absent (not a remote-decode request)."""
    role = _remote_decoder_params(kv_params)
    if role is None:
        return None
    return P2PDestInfo(kv_request_id=_request_id_from_params(role))


@dataclass(slots=True)
class _FetchingRequest:
    """An unfinished consumer-side request, kept for its per-key lookups."""

    source: P2PSourceInfo
    # Session bound at admission, or None if session admission failed.
    session: P2PSession | None = None
    # Retained across decoder preemptions.
    pd_fetch_submitted: bool = False


@dataclass(slots=True)
class _UnboundStoreBatch:
    """A submit_store batch parked at the manager before any peer has fetched.

    Indexed by kv_request_id only — the prefiller no longer learns the peer
    identity at store time. When a FetchMsg(kv_request_id) arrives on some
    session, the manager binds the kv_request_id to that session and replays
    every parked batch into ServerRole via session.add_stored_blocks.
    """

    job_id: int
    keys: list[OffloadKey]
    block_ids: Sequence[int]
    submitted_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True, slots=True)
class _LoadSentinel:
    marker: bytes
    keys: tuple[OffloadKey, ...]
    block_ids: tuple[int, ...]
    is_promotion: bool


def _sentinel_spans(
    row: memoryview, marker: bytes
) -> tuple[slice, slice, bytes] | None:
    """Return matching start/end sentinel spans for one destination chunk."""
    row_len = len(row)
    if row_len == 0:
        return None
    marker_len = min(len(marker), max(1, row_len // 2))
    return (
        slice(0, marker_len),
        slice(row_len - marker_len, row_len),
        marker[:marker_len],
    )


class P2PSecondaryTierManager(DeferredPrimaryRegionSetup):
    """Secondary tier for P2P KV cache sharing.

    A single P2PSession per remote peer handles both client-role (loading
    blocks from the peer) and server-role (serving blocks to the peer)
    over the same control connection.

    Never entered concurrently: every public method runs under the tiering
    manager's `lock`, held either by the scheduler thread for the length of
    a step or by the tier-poll thread for the length of one round. Peers are
    not driven by the engine, so this tier sets `tolerates_off_thread_polling`
    to be serviced from that thread too; without it a peer's lookup or fetch
    waits for a step boundary, which on a saturated rank can be seconds.

    `has_pending_work()` reports peer-originated work, not idle polling,
    so a peer-only engine can pause and shut down. The tiering manager keeps
    the engine ticking when the tier-poll thread is off or another secondary
    tier exists.
    """

    cache_hit_source: ClassVar[CacheHitSource] = CacheHitSource.P2P
    tolerates_off_thread_polling: ClassVar[bool] = True

    def __init__(
        self,
        offloading_spec: OffloadingSpec,
        parent_ctx: ParentContext,
        tier_type: str = "p2p",
        host: str | None = None,
        port: int | None = None,
        backends: list[str] | None = None,
        num_threads: int = 4,
        ucx_backend_params: dict[str, Any] | None = None,
        unbound_store_timeout_s: float = _UNBOUND_STORE_TIMEOUT_S,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
        **kwargs: Any,
    ) -> None:
        """Initialize the P2P secondary tier manager.

        All keyword arguments after `parent_ctx` come from the
        `secondary_tiers` entry in `kv_connector_extra_config`. See
        `docs/features/kv_offloading_usage.md` for the user-facing
        configuration reference.

        Args:
            offloading_spec: Owning `OffloadingSpec` (provides normalized
                model, parallel, and cache layout configuration).
            parent_ctx: Handles into the composing tiering manager; the NIXL
                agent registers the primary tier's KV buffer for RDMA.
            tier_type: Tier identifier (defaults to `"p2p"`).
            host: Address the ZMQ control socket binds to, used verbatim
                as both the bind address and the identity peers dial back
                (mirrors the NIXL connector's `VLLM_NIXL_SIDE_CHANNEL_HOST`;
                no auto-detection). Defaults to
                `VLLM_P2P_SIDE_CHANNEL_HOST` (`localhost`) when not set;
                must be set to the node's routable IP for cross-host P2P so
                remote peers can reach the socket.
            port: Base port for the ZMQ control socket. Must be
                reachable from peers. Defaults to
                `VLLM_P2P_SIDE_CHANNEL_PORT` (`5710`) when not set.
                The bound port is `base + data_parallel_index` so each
                DP replica gets a distinct port (one socket per replica,
                like NIXL); for DP=1 the offset is 0.
            backends: NIXL transport backends (e.g. `["UCX"]`,
                `["MOONCAKE"]`, `["LIBFABRIC"]`). Defaults to
                `["UCX"]`. When any non-UCX backend is requested, the
                NIXL agent is initialized with `backends=...`;
                otherwise it falls back to a UCX-only agent with
                `num_threads` threads.
            num_threads: NIXL agent worker threads for the UCX-only
                branch. Must be a positive integer; unused when
                `backends` contains a non-UCX entry.
            ucx_backend_params: Extra init params for the UCX backend,
                mirroring NixlConnector's `ucx_backend_params` (e.g.
                `{"ucx_error_handling_mode": "none"}`). UCX-only branch:
                rejected when `backends` contains a non-UCX entry. The
                transport-owned keys `engine_config`, `num_threads` and
                `num_workers` are rejected. The effective
                `ucx_error_handling_mode` is declared as a connect-compat
                field verified during the handshake, like the hash seed —
                set it identically on all peers or nowhere.
            unbound_store_timeout_s: Seconds a producer holds stored blocks
                for a consumer that has not fetched them yet, before
                `_reap_unbound_stores` drops them. Raise it for
                deployments whose prefills outlast the default; the blocks
                keep primary-tier slots pinned for the whole window.
            access_mode: Direction(s) in which this tier may transfer data.
                `read` fetches blocks from peers but never stages local
                blocks for them; `write` stages blocks for peers but never
                fetches. The tiering manager skips the directions the mode
                disables.
            **kwargs: Reserved for future tier-specific options.

        Raises:
            ValueError: If `unbound_store_timeout_s` is not a positive
                finite number, if `port` is not an integer in 1-65535,
                before or after the `data_parallel_index` offset, or if
                `num_threads` is not a positive integer.

        """
        backpressure_detector = kwargs.pop("backpressure_detector", None)
        if backpressure_detector is not None:
            # The generic (store-latency) detector is unreliable for P2P: in
            # PD mode dropping a store can leave the decoder waiting until the
            # load timeout instead of failing fast, and rendezvous time makes
            # store latency a poor pressure signal. Reject it until a
            # P2P-specific fail-fast path exists.
            raise ValueError(
                "Backpressure is not supported for the P2P secondary tier. "
                "The generic store-latency detector cannot fail fast in PD "
                "mode and rendezvous time makes store latency an unreliable "
                "pressure signal. Remove the 'backpressure' config from the "
                "p2p tier."
            )
        super().__init__(
            offloading_spec,
            parent_ctx,
            tier_type,
            access_mode=access_mode,
        )
        if self.access_mode.can_write and any(
            t is not StoreTrigger.ON_COMPUTE for t in offloading_spec.store_triggers
        ):
            raise ValueError(
                "A writable P2P secondary tier only supports "
                "store_trigger='on_compute'; set 'access_mode': 'read' on the "
                "p2p tier or use store_trigger='on_compute'."
            )
        # bool is an int subclass; reject non-numeric values (including quoted numbers).
        if (
            isinstance(unbound_store_timeout_s, bool)
            or not isinstance(unbound_store_timeout_s, (int, float))
            or not (0 < unbound_store_timeout_s <= sys.float_info.max)
        ):
            raise ValueError(
                f"unbound_store_timeout_s must be a positive finite number, got "
                f"{unbound_store_timeout_s!r}"
            )
        self._unbound_store_timeout_s = float(unbound_store_timeout_s)

        # Block hashes chain from NONE_HASH (see v1/core/kv_cache_utils.py).
        # Peers whose algorithms or seeds differ compute different hashes for
        # identical content, so lookups silently miss and no KV crosses the
        # wire. The seed and the hash of a reference block are advertised and
        # verified against each peer during the handshake, so a mismatch is
        # rejected loudly instead of degrading silently. The seed is resolved
        # lazily in _get_hash_seed: this tier is built before init_none_hash
        # runs, and a non-cryptographic hash algorithm seeds NONE_HASH
        # randomly, so the value is only known afterwards.
        self._hash_seed: str | None = None
        hash_fn = get_hash_fn_by_name(offloading_spec.config.cache.hash_algo)
        self._reference_hash = hash_fn(ConnectMsg.REFERENCE_BLOCK)
        if host is None:
            host = envs.VLLM_P2P_SIDE_CHANNEL_HOST
        if port is None:
            port = envs.VLLM_P2P_SIDE_CHANNEL_PORT
        # One control socket per DP replica: offset the base by the global
        # data-parallel index so replicas on a host don't collide (mirrors
        # NIXL). For DP=1 the index is 0, leaving the base port unchanged.
        dp_index = offloading_spec.config.parallel.data_parallel_index
        # bool is an int subclass, so compare the exact type.
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"port must be an integer in 1-65535, got {port!r}")
        if not 1 <= port + dp_index <= 65535:
            raise ValueError(
                "port + data_parallel_index must be in 1-65535, got "
                f"{port} + {dp_index}"
            )
        if type(num_threads) is not int or num_threads <= 0:
            raise ValueError(
                f"num_threads must be a positive integer, got {num_threads!r}"
            )
        port += dp_index
        # Two decoupled identities:
        #   _local_id (``host:port``): the ZMQ control identity that peers
        #     dial back, used verbatim (the socket binds this host/port and
        #     the address is parsed back into host:port by the remote).
        #   _nixl_agent_name (uuid4): the NIXL agent name. It is never dialed
        #     — it travels opaquely inside the agent metadata blob — so it
        #     only needs to be globally unique. A per-process uuid guarantees
        #     that even for peers sharing a host:port (mirrors the NIXL
        #     connector; avoids the "remote agent name equals local" reject).
        self._local_id = f"{host}:{port}"
        self._nixl_agent_name = str(uuid.uuid4())

        config_fields = FileMapper.from_offloading_spec(
            root_dir="",
            offloading_spec=offloading_spec,
            blocks_per_file=offloading_spec.blocks_per_chunk,
            parallel_agnostic=True,
        ).get_run_config()
        self._control: ControlTransport = ZmqTransport(self._local_id, host, port)
        self._data: DataTransport

        def init_data() -> None:
            try:
                self._data = NixlTransport(
                    self._nixl_agent_name,
                    self._primary_kv_view,
                    config_fields=config_fields,
                    backends=backends,
                    num_threads=num_threads,
                    ucx_backend_params=ucx_backend_params,
                )
            except Exception:
                self._control.close()
                raise

        self._init_region(init_data)

        self._sessions: dict[str, P2PSession] = {}
        # peer_id → (backoff, retry_at); see _schedule_reconnect_backoff.
        self._reconnect_backoff: dict[str, tuple[float, float]] = {}
        # peer_id → data-plane faults over this process's lifetime. Unlike
        # the backoff it never expires, so the peer-down log shows a peer
        # that keeps faulting under traffic too sparse to escalate.
        self._data_plane_faults: dict[str, int] = {}
        # kv_request_id → session, set when the bound session has received
        # FetchMsg for that id. submit_store after binding routes directly
        # to the session; before binding, batches are parked in
        # _unbound_stores below. Stays in sync with _sessions: entries
        # pointing to a reaped session are purged in _reap_dead_sessions.
        self._kv_to_session: dict[str, P2PSession] = {}
        # kv_request_id → consuming request ids. A peer response names
        # requests whose lookup the parent refreshes; several requests may
        # share one kv_request_id.
        self._kv_to_req_ids: dict[str, set[str]] = {}
        # kv_request_id → list of batches submit_store'd before any peer
        # asked for that id. Drained into a session by _on_session_fetch
        # when the corresponding FetchMsg arrives, or surfaced as failures
        # by _reap_unbound_stores after _unbound_store_timeout_s.
        self._unbound_stores: dict[str, list[_UnboundStoreBatch]] = {}
        # Skipped prefills need a full rejection window after registration.
        self._skipped_prefill_ids: set[str] = set()
        # Reject fetches and stores for these IDs until _REAPED_ID_RETENTION_S.
        self._reaped_stores: dict[str, float] = {}

        self._finished_jobs: list[JobResult] = []
        # Engine req_ids that hit a transport/session failure; lookup() and
        # submit_load() reject them so the request falls back to local prefill
        # without affecting other requests that share a kv_request_id.
        self._failed_req_ids: set[str] = set()
        # req_id -> consumer-side request, from on_new_request until
        # on_request_finished. A req_id is assumed unique for the lifetime of
        # its request.
        self._fetching: dict[str, _FetchingRequest] = {}
        # Load job_id -> owning engine req_id, populated on submit_load and
        # popped when the load settles (poll / session close) so a failed load
        # only marks its owning engine request even if two live requests share
        # (session, kv_request_id).
        self._load_job_to_req_id: dict[int, str] = {}
        # Load jobs whose destination chunks are guarded by random sentinels.
        self._load_sentinels: dict[int, _LoadSentinel] = {}
        # peer_id -> destination-sentinel failures over this process's lifetime.
        self._destination_validation_failures: dict[str, int] = {}
        # Synthetic lookup ctxs from reaped sessions still owing a
        # ``parent.on_request_finished`` (the session's failed_serves). The
        # dead session had no parent handle at teardown; these are flushed
        # at the top of the next ``serve_external_requests`` where the
        # handle is valid.
        self._failed_serve_ctxs: list[ReqContext] = []
        # Reaped sessions whose queued demands are not reported yet.
        self._reaped_sessions: list[P2PSession] = []
        # transfer_id → (peer_id, store job_ids, retained_at) for transfers
        # of reaped sessions that may still be writing; see _poll_retained.
        self._retained: dict[int, tuple[str, frozenset[int], float]] = {}
        self._retained_force_released = 0

    # ------------------------------------------------------------------
    # SecondaryTierManager interface
    # ------------------------------------------------------------------

    @override
    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
    ) -> Sequence[LookupResult]:
        if not self._request_is_ready(req_context):
            return [LookupResult.MISS] * len(keys)
        request = self._fetching.get(req_context.req_id)
        if request is None or req_context.req_id in self._failed_req_ids:
            return [LookupResult.MISS] * len(keys)
        source = request.source

        # Symmetric-P2P consumer (``remote_kv_source`` sub-dict): probe the
        # peer asynchronously. First call registers the (kv_request_id,
        # key) entry and returns RETRY; flush_pending_lookups()
        # in on_schedule_end batches the LookupMsg; a later step's
        # lookup() returns HIT/MISS once LookupRespMsg has arrived.
        # Until the peer acks the handshake, prefill locally rather than wait
        # up to VLLM_P2P_HANDSHAKE_TIMEOUT_S on a peer that may be gone.
        if source.do_probe:
            session = self._sessions.get(source.peer_id)
            if session is None or session is not request.session or not session.ready:
                return [LookupResult.MISS] * len(keys)
            results: list[LookupResult] = []
            for key in keys:
                result = session.register_lookup(source.kv_request_id, key)
                if result is True:
                    results.append(LookupResult.HIT)
                elif result is False:
                    results.append(LookupResult.MISS)
                else:
                    results.append(LookupResult.RETRY)
            return results

        # PD stores bind to round 0. A later fetch after preemption or partial
        # promotion cannot be supplied and would wait out the PD load timeout.
        if request.pd_fetch_submitted or request.session is None:
            return [LookupResult.MISS] * len(keys)
        return [LookupResult.HIT] * len(keys)

    @override
    def on_new_request(self, req_context: ReqContext) -> SecondaryTierRequestContext:
        """Parse kv_transfer_params and open the outbound session.

        On the consumer side (`remote_prefiller` for PD or
        `remote_kv_source` for symmetric P2P), keep the routing state for
        the later lookups and open a session toward the producer at
        remote_host:remote_port so submit_load can issue FetchMsg as soon
        as it fires. On the prefiller side, sessions are created when the
        consumer's inbound connection arrives in _accept_new_peers —
        submit_store no longer pre-creates anything.

        Producer-leg requests (`remote_decoder` present) ask for
        REQUEST_LEVEL: the peer needs every block of the request, not just
        the ones this request computed.

        Requests without a `remote_decoder` opt out of cascades of newly
        stored primary chunks, since there is no destination to receive them.
        """
        source = _parse_source(req_context.kv_transfer_params)
        if source is not None:
            self._kv_to_req_ids.setdefault(source.kv_request_id, set()).add(
                req_context.req_id
            )
        context = super().on_new_request(req_context)
        if not context.receives_stores:
            dest = _parse_dest(req_context.kv_transfer_params)
            if dest is not None and dest.kv_request_id and not self._init_failed:
                self._skipped_prefill_ids.add(dest.kv_request_id)
            return context
        if source is not None:
            session = self._get_or_create_session(source.peer_id)
            self._fetching[req_context.req_id] = _FetchingRequest(
                source, session=session
            )
            if session is None:
                self._failed_req_ids.add(req_context.req_id)
        dest = _parse_dest(req_context.kv_transfer_params)
        if dest is not None and dest.kv_request_id:
            return SecondaryTierRequestContext(policy=OffloadPolicy.REQUEST_LEVEL)
        return SecondaryTierRequestContext(receives_stores=dest is not None)

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        """Cancels pending loads and prunes session-scoped state.

        Consumer side (`remote_prefiller` for PD or `remote_kv_source`
        for symmetric-P2P): looks up the session by peer_id because the
        producer's address is what addresses the client-role load to
        cancel; also drops any pending symmetric-P2P lookup state via
        `session.finish_request`.
        A PD consumer that never fetched sends a terminal empty fetch to
        release the prefiller's unused stores.
        Prefiller side (`remote_decoder` set): looks up via kv_request_id
        because peer_id is no longer carried on store-time
        kv_transfer_params; if a session has bound the id, finish it. If
        no session has bound the id yet, this is a no-op: parked batches
        in `_unbound_stores` are left in place and cleaned up only by
        `_reap_unbound_stores` after `_unbound_store_timeout_s`.

        A PD prefiller request may carry both roles: `remote_kv_source`
        (pull cached blocks from a P2P source) and `remote_decoder` (serve
        the decoder). Each role is finished independently, on its own
        session. Both roles may share one session when the source and the
        decoder are the same node; that session is then finished once per
        distinct kv_request_id.
        """
        if not self._finish_request(req_context):
            return
        self._failed_req_ids.discard(req_context.req_id)
        request = self._fetching.pop(req_context.req_id, None)
        source = _parse_source(req_context.kv_transfer_params)
        dest = _parse_dest(req_context.kv_transfer_params)
        source_id = source.kv_request_id if source is not None else None
        dest_id = dest.kv_request_id if dest is not None else None
        if source_id is not None:
            source_req_ids = self._kv_to_req_ids.get(source_id)
            if source_req_ids is not None:
                source_req_ids.discard(req_context.req_id)
                if not source_req_ids:
                    del self._kv_to_req_ids[source_id]
        if source_id is None and dest_id is None:
            return

        source_session = None
        if source is not None:
            candidate = self._sessions.get(source.peer_id)
            if (
                candidate is not None
                and (request is None or request.session is candidate)
                and not self._has_active_sibling(candidate, source.kv_request_id)
            ):
                source_session = candidate
                # A submitted PD fetch closes its own round; symmetric
                # consumers send their terminal via ClientRole.finish.
                source_session.finish_request(
                    source.kv_request_id,
                    notify_peer=not source.do_probe
                    and not (request is not None and request.pd_fetch_submitted),
                )

        if dest_id is not None:
            # Prefiller-side finish: identify the session via kv_request_id.
            dest_session = self._kv_to_session.pop(dest_id, None)
            # Same node as source and decoder (e.g. multi-turn with fixed
            # P/D, P pulls the previous turn back from D): both roles share
            # one session, and finish_request above already finished the
            # server role for this id.
            if dest_session is not None and not (
                dest_session is source_session and dest_id == source_id
            ):
                dest_session.finish_request(dest_id)

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        if not self._request_is_ready(job_metadata.req_context):
            self._finished_jobs.append(
                JobResult(job_id=job_metadata.job_id, success=False)
            )
            return
        job_id = job_metadata.job_id
        keys = list(job_metadata.keys)
        block_ids = job_metadata.chunk_ids.tolist()

        assert len(keys) == len(block_ids)

        dest = _parse_dest(job_metadata.req_context.kv_transfer_params)
        logger.debug(
            "P2P %s: submit_store ENTRY job_id=%d blocks=%d "
            "remote_decoder=%s kv_request_id=%s",
            self._local_id,
            job_id,
            len(block_ids),
            dest is not None,
            dest.kv_request_id if dest is not None else None,
        )
        # Absent ``remote_decoder`` block => not a remote-decode request:
        # succeed locally without parking. An empty/malformed dict is still
        # a remote-decode signal and must fail the missing-id check below.
        if dest is None:
            self._finished_jobs.append(JobResult(job_id=job_id, success=True))
            return

        kv_request_id = dest.kv_request_id
        if not kv_request_id:
            logger.warning(
                "P2P %s: submit_store missing kv_request_id",
                self._local_id,
            )
            self._finished_jobs.append(JobResult(job_id=job_id, success=False))
            return

        # This id's earlier batches were already reaped, so the consumer has
        # either given up or will be rejected by the fetch path. Parking more
        # would pin primary-tier slots for another full timeout on blocks
        # nobody can fetch, so fail the job now — a prefill that outran the
        # timeout falls back to local recompute on the decoder either way.
        if kv_request_id in self._reaped_stores:
            logger.warning(
                "P2P %s: submit_store for reaped kv_request_id=%s job_id=%d "
                "— failing without parking",
                self._local_id,
                kv_request_id,
                job_id,
            )
            self._finished_jobs.append(JobResult(job_id=job_id, success=False))
            return

        # Fast path: a session has already received FetchMsg for this id,
        # so we can route the batch straight into its ServerRole.
        session = self._kv_to_session.get(kv_request_id)
        if session is not None:
            session.add_stored_blocks(kv_request_id, keys, block_ids, job_id)
            return

        # No session bound yet — park the batch keyed by kv_request_id.
        # _on_session_fetch drains it on the first FetchMsg; if no peer
        # ever asks, _reap_unbound_stores surfaces the job as failed.
        self._unbound_stores.setdefault(kv_request_id, []).append(
            _UnboundStoreBatch(
                job_id=job_id,
                keys=keys,
                block_ids=block_ids,
            )
        )
        logger.debug(
            "P2P %s: parked submit_store kv_request_id=%s job_id=%d blocks=%d",
            self._local_id,
            kv_request_id,
            job_id,
            len(block_ids),
        )

    def _write_load_sentinels(
        self,
        job_id: int,
        keys: Iterable[OffloadKey],
        block_ids: Iterable[int],
        *,
        is_promotion: bool,
    ) -> None:
        keys_tuple = tuple(keys)
        block_ids_tuple = tuple(int(block_id) for block_id in block_ids)
        if len(keys_tuple) != len(block_ids_tuple):
            raise ValueError(
                f"load job {job_id} has {len(keys_tuple)} keys for "
                f"{len(block_ids_tuple)} destination chunks"
            )
        if len(set(block_ids_tuple)) != len(block_ids_tuple):
            raise ValueError(
                f"load job {job_id} contains duplicate destination block ids"
            )

        guarded_by = {
            block_id: owner_job_id
            for owner_job_id, existing in self._load_sentinels.items()
            for block_id in existing.block_ids
        }
        overlaps = [
            (block_id, guarded_by[block_id])
            for block_id in block_ids_tuple
            if block_id in guarded_by
        ]
        if overlaps:
            block_id, owner_job_id = overlaps[0]
            raise RuntimeError(
                f"load job {job_id} targets destination block {block_id}, "
                f"already guarded by load job {owner_job_id}"
            )

        primary_kv_view = self._primary_kv_view.cast("B")
        num_blocks = len(primary_kv_view) // self._block_size_bytes
        invalid_blocks = [
            block_id
            for block_id in block_ids_tuple
            if block_id < 0 or block_id >= num_blocks
        ]
        if invalid_blocks:
            raise ValueError(
                f"load job {job_id} targets out-of-range destination blocks "
                f"{invalid_blocks[:4]} for {num_blocks} primary blocks"
            )

        sentinel = _LoadSentinel(
            marker=uuid.uuid4().bytes,
            keys=keys_tuple,
            block_ids=block_ids_tuple,
            is_promotion=is_promotion,
        )
        for block_id in sentinel.block_ids:
            start = block_id * self._block_size_bytes
            row = primary_kv_view[start : start + self._block_size_bytes]
            spans = _sentinel_spans(row, sentinel.marker)
            assert spans is not None
            start_span, end_span, marker = spans
            row[start_span] = marker
            row[end_span] = marker
        self._load_sentinels[job_id] = sentinel

    def _remaining_load_sentinels(
        self, sentinel: _LoadSentinel
    ) -> tuple[OffloadKey, ...]:
        """Return keys whose destination chunk still contains a sentinel."""
        remaining: set[OffloadKey] = set()
        primary_kv_view = self._primary_kv_view.cast("B")
        for key, block_id in zip(sentinel.keys, sentinel.block_ids, strict=True):
            start = block_id * self._block_size_bytes
            row = primary_kv_view[start : start + self._block_size_bytes]
            spans = _sentinel_spans(row, sentinel.marker)
            if spans is None:
                remaining.add(key)
                continue
            start_span, end_span, marker = spans
            if bytes(row[start_span]) == marker or bytes(row[end_span]) == marker:
                remaining.add(key)
        return tuple(remaining)

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        if not self._request_is_ready(job_metadata.req_context):
            self._finished_jobs.append(
                JobResult(job_id=job_metadata.job_id, success=False)
            )
            return
        job_id = job_metadata.job_id
        if not job_metadata.materialize():
            # Allocation / Materialization failed.
            self._finished_jobs.append(JobResult(job_id=job_id, success=True))
            return
        keys = list(job_metadata.keys)
        block_ids = job_metadata.chunk_ids.tolist()

        source = _parse_source(job_metadata.req_context.kv_transfer_params)
        logger.debug(
            "P2P %s: submit_load ENTRY job_id=%d blocks=%d kv_request_id=%s peer=%s",
            self._local_id,
            job_id,
            len(block_ids),
            source.kv_request_id if source is not None else None,
            source.peer_id if source is not None else None,
        )
        if source is None:
            logger.debug(
                "P2P %s: submit_load job_id=%d FAILED missing consumer params",
                self._local_id,
                job_id,
            )
            self._finished_jobs.append(JobResult(job_id=job_id, success=False))
            return

        kv_request_id = source.kv_request_id
        peer_id = source.peer_id

        if not keys:
            logger.debug(
                "P2P %s: submit_load job_id=%d short-circuit success (no keys)",
                self._local_id,
                job_id,
            )
            self._finished_jobs.append(JobResult(job_id=job_id, success=True))
            return

        req_id = job_metadata.req_context.req_id
        request = self._fetching.get(req_id)
        if req_id in self._failed_req_ids:
            logger.debug(
                "P2P %s: submit_load job_id=%d FAILED req_id=%s already failed",
                self._local_id,
                job_id,
                req_id,
            )
            self._finished_jobs.append(JobResult(job_id=job_id, success=False))
            return

        session = self._sessions.get(peer_id)
        if session is None or (request is not None and request.session is not session):
            logger.warning(
                "P2P %s: submit_load job_id=%d NO SESSION for peer=%s",
                self._local_id,
                job_id,
                peer_id,
            )
            self._finished_jobs.append(JobResult(job_id=job_id, success=False))
            self._failed_req_ids.add(req_id)
            return
        logger.debug(
            "P2P %s: submit_load job_id=%d -> request_blocks peer=%s "
            "kv_request_id=%s blocks=%d session_ready=%s",
            self._local_id,
            job_id,
            peer_id,
            kv_request_id,
            len(block_ids),
            session.ready,
        )
        self._write_load_sentinels(
            job_id,
            keys,
            block_ids,
            is_promotion=job_metadata.is_promotion,
        )
        self._load_job_to_req_id[job_id] = req_id
        try:
            session.request_blocks(job_id, kv_request_id, keys, block_ids)
        except Exception:
            self._load_job_to_req_id.pop(job_id, None)
            self._load_sentinels.pop(job_id, None)
            raise
        if request is not None and not source.do_probe:
            request.pd_fetch_submitted = True

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        # Drive one polling sweep, then hand off whatever has accumulated. The
        # engine calls this once per step (and keeps stepping while
        # has_pending_work() is True); the tier-poll thread calls it between
        # steps, so a peer is not left waiting for a step boundary.
        self._poll_once()
        result = self._finished_jobs
        self._finished_jobs = []
        return result

    @override
    def has_pending_work(self) -> bool:
        # Idle polling is excluded, or the engine could never go idle; the
        # tiering manager keeps it ticking when the tier-poll thread is off.
        return bool(
            self._finished_jobs
            or self._failed_serve_ctxs
            or self._unbound_stores
            or any(s.has_pending_work for s in self._sessions.values())
        )

    @override
    def drain_jobs(self) -> None:
        """Block until every submitted load/store job has completed or failed.

        Fail stores still waiting for a fetch, then poll until no session has
        outstanding inbound loads or in-flight outbound stores, and no reaped session's
        transfer is still retained (bounded by its hold cap). Mid-flight
        transfers are NOT cancelled — the caller
        (`TieringOffloadingManager.reset_cache`) needs the primary
        memoryview to be quiescent, not aborted. Results
        accumulate in `_finished_jobs` and are surfaced by the next
        `get_finished_jobs()` call.

        Inbound loads are aborted up front rather than waited out: a peer
        that never writes would otherwise block the reset for the full load
        timeout. Each is failed at once with a deferred release and stays
        pending until its AbortAck, or until a missed AbortAck disconnects
        the session and the reap's close() sets the event, so every event
        is set on return.
        """
        if not self.is_ready():
            return
        start = time.monotonic()
        self._reap_unbound_stores(force=True)
        self._kv_to_session.clear()
        for session in self._sessions.values():
            self._drain_session_stores(session)
            session.abort_loads()

        warned = False
        while True:
            self._poll_once(draining=True)
            pending = bool(self._retained) or any(
                s.has_pending_work for s in self._sessions.values()
            )
            if not pending:
                return
            if not warned and time.monotonic() - start > 5.0:
                logger.warning(
                    "P2PSecondaryTierManager.drain_jobs: still draining "
                    "after 5s; a stuck transfer will block the engine.",
                )
                warned = True
            time.sleep(_DRAIN_SLEEP_S)

    def _drain_session_stores(
        self, session: P2PSession, kv_request_ids: Iterable[str] | None = None
    ) -> None:
        result = session.drain_stores(kv_request_ids)
        self._finished_jobs.extend(
            JobResult(store.job_id, success=store.success) for store in result.stores
        )
        now = time.monotonic()
        for kid in result.reaped_pd_ids:
            self._reaped_stores[kid] = now
            self._kv_to_session.pop(kid, None)

    @override
    def serve_external_requests(self, parent: ParentManager) -> None:
        """Serve inbound peer lookups against the tiering manager.

        Called once per scheduler step (before this tier's
        `on_schedule_end`) with a `parent` handle valid only for the
        duration of the call — the sole window in which the P2P server
        role may query the tiering manager. First release bookkeeping for
        the failed serves left by a reaped session, then let every live
        session resolve its enqueued inbound LookupMsgs and report the
        outbound probes this sweep resolved.
        """
        if self._failed_serve_ctxs:
            for ctx in self._failed_serve_ctxs:
                parent.on_request_finished(ctx)
            self._failed_serve_ctxs = []
        for session in self._sessions.values():
            session.serve_external_requests(parent)
        # Outbound probes resolved by this sweep; ask the manager to refresh
        # each affected request. The handle is valid for this call only.
        for session in self._sessions.values():
            for kv_request_id in session.take_resolved_lookups():
                for req_id in self._kv_to_req_ids.get(kv_request_id, ()):
                    parent.refresh_request(req_id)

    @override
    def report_demand(self, parent: ParentManager) -> None:
        for session in (*self._reaped_sessions, *self._sessions.values()):
            session.report_demand(parent)
        self._reaped_sessions.clear()

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        # Flush any p2p lookups aggregated during this step.
        # One LookupMsg per (peer, kv_request_id) with unsent entries;
        # send-gating happens inside the session if not yet ready.
        for session in self._sessions.values():
            session.flush_pending_lookups()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_hash_seed(self) -> str:
        """The seed NONE_HASH was derived from, resolved on first session."""
        if self._hash_seed is None:
            self._hash_seed = get_none_hash_seed()
        return self._hash_seed

    def _get_or_create_session(self, peer_id: str) -> P2PSession | None:
        """Return the existing session for peer_id, or open one outbound.

        Consumer-side helper for on_new_request: when `remote_prefiller`
        (PD) or `remote_kv_source` (symmetric P2P) is set, the consumer
        must reach the producer at peer_id. If we already have a session
        toward that peer (from a prior load or a peer-initiated inbound),
        reuse it; otherwise open an outbound ControlConnection and build a
        connected session.

        Returns None if the session could not be created (capacity
        exceeded or transport error).
        """
        session = self._sessions.get(peer_id)
        if session is not None:
            return session
        if self._reconnect_wait(peer_id) > 0 or self._retained_peer(peer_id):
            return None

        max_peers = envs.VLLM_P2P_MAX_PEERS
        if len(self._sessions) >= max_peers:
            logger.warning(
                "P2P %s: rejecting outbound peer %s — session limit "
                "reached (%d/%d). Set VLLM_P2P_MAX_PEERS to increase.",
                self._local_id,
                peer_id,
                len(self._sessions),
                max_peers,
            )
            return None

        conn = None
        try:
            conn = self._control.connect(peer_id)
            session = P2PSession(
                peer_id=peer_id,
                local_id=self._local_id,
                transport=self._data,
                local_block_len=self._data.block_len,
                local_hash_seed=self._get_hash_seed(),
                local_reference_hash=self._reference_hash,
                conn=conn,
            )
        except Exception:
            logger.exception(
                "P2P %s: failed to open connection to %s",
                self._local_id,
                peer_id,
            )
            if conn is not None:
                conn.close()
            return None

        self._sessions[peer_id] = session
        return session

    def _accept_new_peers(self, new_connections: Sequence[ControlConnection]) -> None:
        max_peers = envs.VLLM_P2P_MAX_PEERS
        for conn in new_connections:
            logger.info(
                "P2P %s: accepting incoming connection from %s",
                self._local_id,
                conn.peer_id,
            )
            if len(self._sessions) >= max_peers:
                logger.warning(
                    "P2P %s: rejecting inbound peer %s — session limit "
                    "reached (%d/%d). Set VLLM_P2P_MAX_PEERS to increase.",
                    self._local_id,
                    conn.peer_id,
                    len(self._sessions),
                    max_peers,
                )
                conn.close()
                continue
            wait = self._reconnect_wait(conn.peer_id)
            if wait > 0:
                logger.info(
                    "P2P %s: rejecting inbound peer %s — reconnect backoff "
                    "after a data-plane fault (%.1fs left)",
                    self._local_id,
                    conn.peer_id,
                    wait,
                )
                # Tell the peer, so its lookups fall back now rather than
                # at the handshake deadline.
                with contextlib.suppress(Exception):
                    conn.send({TYPE_KEY: DisconnectMsg.TYPE})
                conn.close()
                continue
            if self._retained_peer(conn.peer_id):
                logger.info(
                    "P2P %s: rejecting inbound peer %s — its reaped "
                    "session's transfers are still running",
                    self._local_id,
                    conn.peer_id,
                )
                with contextlib.suppress(Exception):
                    conn.send({TYPE_KEY: DisconnectMsg.TYPE})
                conn.close()
                continue
            try:
                existing = self._sessions.get(conn.peer_id)
                if existing is not None:
                    raise ValueError(f"duplicate connection from {conn.peer_id}")
                self._sessions[conn.peer_id] = P2PSession(
                    peer_id=conn.peer_id,
                    local_id=self._local_id,
                    transport=self._data,
                    local_block_len=self._data.block_len,
                    local_hash_seed=self._get_hash_seed(),
                    local_reference_hash=self._reference_hash,
                    conn=conn,
                )
                logger.info(
                    "P2P %s: created connected session for %s",
                    self._local_id,
                    conn.peer_id,
                )
            except (ValueError, KeyError, TypeError, AssertionError) as exc:
                logger.error("P2P %s: rejecting peer: %s", self._local_id, exc)
                conn.close()

    def _reap_dead_sessions(self) -> None:
        # Reap connected sessions whose connection died — peer is gone.
        # Stranded prefiller-side stores are no longer tracked through a
        # session (they live in _unbound_stores keyed by kv_request_id);
        # _reap_unbound_stores handles their timeout independently.
        dead: list[str] | None = None
        for pid, s in self._sessions.items():
            if s.connected and not s.alive:
                if dead is None:
                    dead = []
                dead.append(pid)
        if dead is None:
            return
        for pid in dead:
            session = self._sessions.pop(pid)
            self._reaped_sessions.append(session)
            # Purge any kv_request_id → session entries pointing at this
            # session so subsequent submit_stores fall back to the unbound
            # path (which will time out into failure if no peer rebinds).
            stale_kv_ids = [
                kid for kid, s in self._kv_to_session.items() if s is session
            ]
            for kid in stale_kv_ids:
                del self._kv_to_session[kid]
            close_result = session.close()
            for job_id in close_result.failed_jobs:
                self._load_job_to_req_id.pop(job_id, None)
                self._load_sentinels.pop(job_id, None)
                self._finished_jobs.append(JobResult(job_id=job_id, success=False))
            for sr in close_result.stores:
                self._finished_jobs.append(
                    JobResult(job_id=sr.job_id, success=sr.success)
                )
            self._retain(pid, close_result.retained)
            # Fail every live client-side request bound to the dead session so
            # lookup()/submit_load() return MISS/failed instead of retrying or
            # attaching to a replacement session later opened for the same peer.
            self._fail_requests_for_session(session)
            # Release the TieringManager's per-request bookkeeping for the
            # dead session's synthetic lookups on the next serve_external_requests.
            self._failed_serve_ctxs.extend(close_result.failed_serves)
            self._data.remove_remote_peer(pid)
            fault_info = ""
            if session.data_plane_fault is not None:
                faults = self._data_plane_faults.get(pid, 0) + 1
                self._data_plane_faults[pid] = faults
                fault_info = f"; data-plane fault #{faults}"
                backoff = self._schedule_reconnect_backoff(pid)
                if backoff:
                    fault_info += f"; reconnect backoff {backoff:.0f}s"
            logger.warning(
                "P2P %s: peer %s down (%s)%s",
                self._local_id,
                pid,
                session.death_reason,
                fault_info,
            )

    def _has_active_sibling(
        self,
        session: P2PSession,
        kv_request_id: str,
    ) -> bool:
        """True if another non-failed live request uses *(session, kv_request_id)*."""
        return any(
            req.session is session
            and req.source.kv_request_id == kv_request_id
            and req_id not in self._failed_req_ids
            for req_id, req in self._fetching.items()
        )

    def _fail_requests_for_session(
        self,
        session: P2PSession,
        kv_request_id: str | None = None,
    ) -> None:
        """Mark live engine requests bound to *session* as failed.

        When *kv_request_id* is given (e.g. a failed load on a live session),
        only live requests with that transfer ID are failed. When omitted
        (session teardown), every live request bound to *session* is failed.
        """
        for req_id, req in self._fetching.items():
            if req.session is session and (
                kv_request_id is None or req.source.kv_request_id == kv_request_id
            ):
                self._failed_req_ids.add(req_id)

    def _retain(self, peer_id: str, retained: dict[int, frozenset[int]]) -> None:
        """Hold a reaped session's still-running transfers and their pins."""
        if not retained:
            return
        now = time.monotonic()
        for tid, job_ids in retained.items():
            self._retained[tid] = (peer_id, job_ids, now)
        logger.warning(
            "P2P %s: peer %s reaped with %d transfers still running; holding "
            "their source pins until they stop (at most %.0fs)",
            self._local_id,
            peer_id,
            len(retained),
            _RETAINED_HOLD_CAP_S,
        )

    def _poll_retained(self) -> None:
        """Unpin retained transfers once they stop, or at the hold cap.

        A store job is failed only once no retained transfer reads it.
        """
        if not self._retained:
            return
        released = list(self._data.poll_retired())
        deadline = time.monotonic() - _RETAINED_HOLD_CAP_S
        expired = [
            tid
            for tid, (_, _, retained_at) in self._retained.items()
            if retained_at <= deadline and tid not in released
        ]
        if expired:
            self._data.force_release_retired(expired)
            self._retained_force_released += len(expired)
            logger.error(
                "P2P %s: %d transfers of reaped peers still running after "
                "%.0fs; releasing their handles and source pins anyway "
                "(%d so far)",
                self._local_id,
                len(expired),
                _RETAINED_HOLD_CAP_S,
                self._retained_force_released,
            )
        jobs: set[int] = set()
        for tid in (*released, *expired):
            entry = self._retained.pop(tid, None)
            if entry is not None:
                jobs |= entry[1]
        for job_id in jobs - self._retained_job_ids():
            self._finished_jobs.append(JobResult(job_id=job_id, success=False))

    def _retained_job_ids(self) -> set[int]:
        return {jid for _, job_ids, _ in self._retained.values() for jid in job_ids}

    def _retained_peer(self, peer_id: str) -> bool:
        """Whether a reaped session of *peer_id* still has running transfers.

        Its registration stays until they stop. A new session would load
        the peer's NIXL agent again under the same name: NIXL keeps the old
        UCX endpoints, possibly failed, and the old registration's release
        removes the agent under the new one. So the peer stays out until
        the transfers stop, at most _RETAINED_HOLD_CAP_S.
        """
        return any(pid == peer_id for pid, _, _ in self._retained.values())

    def _schedule_reconnect_backoff(self, peer_id: str) -> float:
        """Record a data-plane fault for *peer_id*; return its reconnect wait.

        The wait doubles (1 s up to the max) when the previous fault's wait
        expired less than the max ago, and is 0 otherwise. Only time is
        checked, not whether any transfer succeeded in between.
        """
        now = time.monotonic()
        for pid, (_, retry_at) in list(self._reconnect_backoff.items()):
            if now - retry_at > _RECONNECT_MAX_BACKOFF_S:
                del self._reconnect_backoff[pid]
        prev = self._reconnect_backoff.get(peer_id)
        backoff = 0.0
        if prev is not None:
            backoff = min(
                max(2 * prev[0], _RECONNECT_MIN_BACKOFF_S), _RECONNECT_MAX_BACKOFF_S
            )
        self._reconnect_backoff[peer_id] = (backoff, now + backoff)
        return backoff

    def _reconnect_wait(self, peer_id: str) -> float:
        entry = self._reconnect_backoff.get(peer_id)
        return 0.0 if entry is None else entry[1] - time.monotonic()

    def _reap_unbound_stores(self, *, force: bool = False) -> None:
        """Time out submit_store batches that no peer has ever fetched.

        Walks `_unbound_stores` for entries whose oldest batch is older
        than `_unbound_store_timeout_s`. Drops the kv_request_id, surfaces
        every batched job as failed, and records the id in `_reaped_stores`
        so a late inbound FetchMsg is rejected in one round trip and a late
        `submit_store` fails instead of re-parking under the reaped id.

        Also expires `_reaped_stores` entries whose consumer can no longer
        be waiting, which is why this runs before the empty check below.
        """
        now = time.monotonic()
        if self._reaped_stores:
            retention_deadline = now - _REAPED_ID_RETENTION_S
            for kid in [
                kid
                for kid, reaped_at in self._reaped_stores.items()
                if reaped_at <= retention_deadline
            ]:
                del self._reaped_stores[kid]

        if not self._unbound_stores:
            return
        deadline = now - self._unbound_store_timeout_s
        expired: list[str] | None = None
        for kid, batches in self._unbound_stores.items():
            # Batches are appended in arrival order, so the head is oldest.
            if batches and (force or batches[0].submitted_at <= deadline):
                if expired is None:
                    expired = []
                expired.append(kid)
        if expired is None:
            return
        for kid in expired:
            batches = self._unbound_stores.pop(kid)
            self._reaped_stores[kid] = now
            for batch in batches:
                self._finished_jobs.append(
                    JobResult(job_id=batch.job_id, success=False)
                )
            if not force:
                logger.warning(
                    "P2P %s: unbound store kv_request_id=%s timed out after %.0fs "
                    "without a fetch — failing %d job(s)",
                    self._local_id,
                    kid,
                    self._unbound_store_timeout_s,
                    len(batches),
                )

    def _reap_idle_sessions(self) -> None:
        """Evict idle sessions when remaining peer slots are scarce.

        A session is idle when it has no pending work and its last activity
        timestamp exceeds `VLLM_P2P_IDLE_TIMEOUT_S`. Eviction runs only
        when `len(_sessions) >= VLLM_P2P_MAX_PEERS - _IDLE_REAP_HEADROOM`
        so a quiet but healthy mesh is not torn down. Uses the same
        teardown path as `_reap_dead_sessions`.
        """
        idle_timeout = envs.VLLM_P2P_IDLE_TIMEOUT_S
        if idle_timeout <= 0:
            return
        max_peers = envs.VLLM_P2P_MAX_PEERS
        headroom = min(_IDLE_REAP_HEADROOM, max(0, max_peers - 1))
        if len(self._sessions) < max_peers - headroom:
            return
        deadline = time.monotonic() - idle_timeout
        idle: list[str] | None = None
        for pid, s in self._sessions.items():
            if not s.has_pending_work and s.last_activity_at <= deadline:
                if idle is None:
                    idle = []
                idle.append(pid)
        if idle is None:
            return
        for pid in idle:
            session = self._sessions.pop(pid)
            self._reaped_sessions.append(session)
            stale_kv_ids = [
                kid for kid, s in self._kv_to_session.items() if s is session
            ]
            for kid in stale_kv_ids:
                del self._kv_to_session[kid]
            close_result = session.close()
            for job_id in close_result.failed_jobs:
                self._load_job_to_req_id.pop(job_id, None)
                self._load_sentinels.pop(job_id, None)
                self._finished_jobs.append(JobResult(job_id=job_id, success=False))
            for sr in close_result.stores:
                self._finished_jobs.append(
                    JobResult(job_id=sr.job_id, success=sr.success)
                )
            self._retain(pid, close_result.retained)
            self._fail_requests_for_session(session)
            self._failed_serve_ctxs.extend(close_result.failed_serves)
            self._data.remove_remote_peer(pid)
            logger.info(
                "P2P %s: evicted idle peer %s (idle > %ds)",
                self._local_id,
                pid,
                idle_timeout,
            )

    # ------------------------------------------------------------------
    # Polling
    # ------------------------------------------------------------------

    def _poll_once(self, *, draining: bool = False) -> None:
        """One sweep of the polling work.

        Drains the control transport, polls every session, accumulates
        their results into `_finished_jobs`, and reaps any dead sessions.
        Runs under the tiering manager's lock, on the scheduler thread or on
        the tier-poll thread.
        """
        if not self.is_ready():
            if self._init_failed:
                self._skipped_prefill_ids.clear()
            return
        if self._skipped_prefill_ids:
            now = time.monotonic()
            for kid in self._skipped_prefill_ids:
                self._reaped_stores[kid] = now
            self._skipped_prefill_ids.clear()
        new_connections = self._control.poll()
        if new_connections:
            logger.info(
                "P2P %s: _poll_once got %d new connection(s): %s",
                self._local_id,
                len(new_connections),
                [c.peer_id for c in new_connections],
            )

        for session in self._sessions.values():
            result = session.poll()
            for lr in result.loads:
                owner_req_id = self._load_job_to_req_id.pop(lr.job_id, None)
                sentinel = self._load_sentinels.pop(lr.job_id, None)
                success = lr.success
                successful_keys = lr.successful_keys
                if sentinel is not None:
                    claimed_keys = sentinel.keys if success else (successful_keys or ())
                    remaining = set(self._remaining_load_sentinels(sentinel))
                    failed_keys = tuple(key for key in claimed_keys if key in remaining)
                    if failed_keys:
                        if success and sentinel.is_promotion:
                            failed_set = set(failed_keys)
                            clean_keys = tuple(
                                dict.fromkeys(
                                    key
                                    for key in sentinel.keys
                                    if key not in failed_set
                                )
                            )
                            successful_keys = clean_keys or None
                        elif successful_keys is not None:
                            failed_set = set(failed_keys)
                            clean_keys = tuple(
                                dict.fromkeys(
                                    key
                                    for key in successful_keys
                                    if key not in failed_set
                                )
                            )
                            successful_keys = clean_keys or None
                        peer_failures = (
                            self._destination_validation_failures.get(
                                session.peer_id, 0
                            )
                            + 1
                        )
                        self._destination_validation_failures[session.peer_id] = (
                            peer_failures
                        )
                        logger.error(
                            "P2P %s: load job_id=%d peer=%s kv_request_id=%s "
                            "completed with destination sentinels intact for "
                            "%d key(s) (peer destination-validation failures=%d)",
                            self._local_id,
                            lr.job_id,
                            session.peer_id,
                            lr.kv_request_id,
                            len(failed_keys),
                            peer_failures,
                        )
                        success = False
                self._finished_jobs.append(
                    JobResult(
                        job_id=lr.job_id,
                        success=success,
                        successful_keys=successful_keys,
                        deferred_release=lr.deferred_release,
                    )
                )
                # A mismatch is scoped to this load: the control plane is still
                # healthy, so do not force a whole-peer reconnect backoff. The
                # generic promotion-failure metric records the failed JobResult.
                # If the engine request already finished, on_request_finished()
                # removed it; there is no live lookup state left to suppress.
                if not success and not successful_keys and not lr.request_finished:
                    if owner_req_id is not None:
                        if owner_req_id in self._fetching:
                            self._failed_req_ids.add(owner_req_id)
                    else:
                        self._fail_requests_for_session(
                            session, kv_request_id=lr.kv_request_id
                        )
            for sr in result.stores:
                self._finished_jobs.append(
                    JobResult(job_id=sr.job_id, success=sr.success)
                )
            if draining:
                if result.new_fetch_ids:
                    self._drain_session_stores(session, result.new_fetch_ids)
                continue
            # Bind kv_request_id → session for any FetchMsg this tick and
            # replay any submit_store batches parked while no peer was
            # asking. ServerRole.on_fetch already recorded the demand
            # inline in dispatch, so the replayed add_stored_blocks calls
            # match that demand and submit transfers immediately.
            for kv_request_id in result.new_fetch_ids:
                if kv_request_id in result.terminal_fetch_ids:
                    self._reaped_stores[kv_request_id] = time.monotonic()
                    self._kv_to_session.pop(kv_request_id, None)
                    for batch in self._unbound_stores.pop(kv_request_id, ()):
                        self._finished_jobs.append(
                            JobResult(job_id=batch.job_id, success=False)
                        )
                    continue
                if kv_request_id in self._reaped_stores:
                    # This id's blocks were already reaped, so no
                    # submit_store will ever satisfy the demand on_fetch
                    # just recorded. Finalize the round now: the peer gets
                    # TransferDoneMsg(success=False) on this tick and falls
                    # back to local prefill, instead of parking until its
                    # own load timeout expires. The id is deliberately left
                    # unbound so any later submit_store keeps taking the
                    # reject path. Batches re-parked between the reap and the
                    # retention prune are failed here rather than left to a
                    # second reap, which would pin their slots for another
                    # full timeout.
                    session.finish_request(kv_request_id)
                    for batch in self._unbound_stores.pop(kv_request_id, ()):
                        self._finished_jobs.append(
                            JobResult(job_id=batch.job_id, success=False)
                        )
                    continue
                self._kv_to_session[kv_request_id] = session
                for batch in self._unbound_stores.pop(kv_request_id, ()):
                    session.add_stored_blocks(
                        kv_request_id, batch.keys, batch.block_ids, batch.job_id
                    )

        self._reap_dead_sessions()
        # After the reap: a reconnecting peer's new connection replaces the
        # session its old one fed, which the transport has just marked dead.
        self._accept_new_peers(new_connections)
        self._reap_unbound_stores()
        self._reap_idle_sessions()
        self._poll_retained()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @override
    def shutdown(self) -> None:
        super().shutdown()
        self._skipped_prefill_ids.clear()
        if not self.is_ready():
            self._control.close()
            self._load_sentinels.clear()
            return
        self._drain_inflight_for_shutdown()
        for session in self._sessions.values():
            # Orphan ctxs from close() are intentionally dropped: the manager
            # is being torn down, so there is no next serve_external_requests
            # to flush them and no TieringManager left to release.
            session.close()
        self._sessions.clear()
        self._kv_to_session.clear()
        self._fetching.clear()
        self._load_job_to_req_id.clear()
        self._load_sentinels.clear()
        self._failed_req_ids.clear()
        # Surface buffered store jobs as failed so the engine doesn't
        # leak them; the manager is going away after this call.
        for batches in self._unbound_stores.values():
            for batch in batches:
                self._finished_jobs.append(
                    JobResult(job_id=batch.job_id, success=False)
                )
        self._unbound_stores.clear()
        self._reaped_stores.clear()
        # The drain above already waited on retained transfers too, and
        # _data.close() releases whatever is left.
        for job_id in self._retained_job_ids():
            self._finished_jobs.append(JobResult(job_id=job_id, success=False))
        self._retained.clear()
        self._control.close()
        self._data.close()

    def _drain_inflight_for_shutdown(self) -> None:
        """Best-effort drain of inflight transfers before closing _data.

        Collects inflight transfer_ids from each session, repeatedly calls
        _data.cancel(..., mode="wait") and _data.poll() so handles can
        surface as done/failed. Unlike session._drain_abort, which never
        force-releases, it falls back to mode="immediate" once
        _SHUTDOWN_DRAIN_TIMEOUT_S elapses: the engine is exiting, and a
        wedged peer must not hang shutdown.
        """
        ids = [tid for s in self._sessions.values() for tid in s.inflight_transfer_ids]
        ids.extend(self._retained)
        if not ids:
            return
        deadline = time.monotonic() + _SHUTDOWN_DRAIN_TIMEOUT_S
        still: list[int] = ids
        while still and time.monotonic() < deadline:
            still = list(self._data.cancel(still, mode="wait"))
            if not still:
                break
            # poll() advances NIXL handle state so the next wait-cancel
            # has a chance to release the handles.
            self._data.poll()
            time.sleep(_DRAIN_SLEEP_S)
        if still:
            logger.warning(
                "P2P %s: shutdown drain timed out after %.1fs with %d "
                "transfers still inflight — force-cancelling",
                self._local_id,
                _SHUTDOWN_DRAIN_TIMEOUT_S,
                len(still),
            )
            self._data.cancel(still, mode="immediate")
