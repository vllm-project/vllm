# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Producer-side lookup-and-pin for peer prefix reads over NIXL.

A peer asks "do you hold this prefix?" by block hash. A hit is pinned in the
KV cache manager (`KVCacheManager.lookup_and_pin`) and handed out as a pseudo
request: it gets an id, a lease and an entry in `reqs_to_send`, exactly like
a finished prefill, so the worker's existing read-done and lease-expiry
machinery reports when the blocks can be released.

Everything here runs on the scheduler thread.
"""

import math
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    LookupPinReply,
    LookupPinRequest,
    PeerMissReason,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    kv_lease_extension,
)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_manager import DetachedBlocks, PrefixPin, PrefixPinMiss

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        PeerLookupStats,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.peer_stage import (
        PeerStageSource,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import BlockHash

logger = init_logger(__name__)

PEER_PIN_ID_PREFIX = "peer-pin-"
_MAX_RELEASED_IDS = 4096

# Hash algorithms whose seed is random per process unless PYTHONHASHSEED is set
# (see ``init_none_hash``): block hashes do not match across processes.
_PROCESS_SEEDED_HASH_ALGOS = frozenset({"xxhash", "xxhash_cbor"})

# Time kept back from B's reply budget for the fence, the reply's trip to B and
# B's poll interval.
STAGE_MARGIN_S = 0.2
# CPU-to-GPU copy rate per worker, until measured otherwise (M0: about 24 GB/s).
DEFAULT_COPY_BANDWIDTH = 20e9
_STEP_EMA_ALPHA = 0.3
# A gap between two steps longer than this is the engine idling, not a step.
_IDLE_GAP_S = 2.0

_MISS_REASONS = {
    PrefixPinMiss.NONE: PeerMissReason.NONE,
    PrefixPinMiss.NOT_CACHED: PeerMissReason.NOT_CACHED,
    PrefixPinMiss.EVICTED: PeerMissReason.EVICTED,
    PrefixPinMiss.REFUSED: PeerMissReason.PIN_REFUSED,
    PrefixPinMiss.UNSUPPORTED: PeerMissReason.IDENTITY_MISMATCH,
}


def trim_miss_reason(reply_budget_s: float | None) -> PeerMissReason:
    """The miss reason for a pin cut short because staging was too slow.

    `stage_timeout` only goes to a consumer that sent `reply_budget_s`: older
    ones cannot decode it and get `pin_refused`.
    """
    if reply_budget_s is None:
        return PeerMissReason.PIN_REFUSED
    return PeerMissReason.STAGE_TIMEOUT


def hashes_not_reproducible(hash_algo: str) -> bool:
    """Whether block hashes of `hash_algo` differ between processes here."""
    return (
        hash_algo in _PROCESS_SEEDED_HASH_ALGOS
        and os.environ.get("PYTHONHASHSEED") is None
    )


def miss_reply(reason: PeerMissReason, lookup_id: str | None = None) -> LookupPinReply:
    return LookupPinReply(
        hit_tokens=0,
        remote_block_ids=[],
        remote_request_id="",
        miss_reason=reason,
        lookup_id=lookup_id,
    )


@dataclass
class _PendingPin:
    token: Any
    pin: PrefixPin
    pin_id: str
    # Echoed in the reply.
    lookup_id: str | None
    # The pin may be exposed once this many steps have been processed.
    fence: int
    lease: float
    created_at: float
    num_requested: int = 0
    # B's reply budget; None from a consumer that predates it.
    reply_budget_s: float | None = None
    # A copy into the pin's staged blocks is in flight: not ready to ship.
    staging: bool = False
    stage_started: float = 0.0
    stage_deadline: float = field(default=math.inf)
    # Cut back to the GPU run after a failed or late copy.
    trimmed: bool = False


@dataclass
class _DrainingStage:
    """Staged blocks taken off a pin while their copy may still be writing."""

    blocks: DetachedBlocks
    started: float


@dataclass
class _ShippedPin:
    pin: PrefixPin
    pin_id: str


class PeerPinServer:
    """Answers peer lookups by pinning cached prefixes until the peer is done.

    Lifecycle of a hit: `serve` pins it and holds it as pending. A block is
    registered in the prefix cache when its step is scheduled, before the GPU
    wrote its KV, and a remote RDMA read is not ordered against that write. So
    the pin is only exposed (`take_new_sends` ships it and readies its reply)
    once every step scheduled before the lookup has been processed. It then
    lives in `reqs_to_send` like any finished prefill, until the worker
    reports it in `finished_sending` (read done, or lease expiry).

    CPU staging (`peer_stage`, see docs/design/nixl_peer_lookup_pin.md): when
    the GPU run stops short, blocks A holds only in its CPU offload tier are
    copied into fresh GPU blocks (a `PeerStageSource`). A staged pin ships when
    the fence has passed and the copy succeeded. If the copy is late or fails,
    the pin is cut back to the blocks before the first staged one, and shipped
    anyway. Staged blocks are never freed while a copy may still write them.

    Step accounting: the owner calls `on_step_scheduled` once per
    `build_connector_meta` and `on_step_processed` once per
    `update_from_output`. These run once per scheduled step, in order.
    """

    def __init__(
        self,
        kv_cache_manager: "KVCacheManager",
        block_size: int,
        hash_algo: str,
        lease_duration: float,
        max_pinned_fraction: float,
        min_free_fraction: float,
        clock: Callable[[], float] = time.perf_counter,
        max_pending_seconds: float | None = None,
        peer_stage: bool = False,
        peer_stage_max_fraction: float = 0.10,
        peer_stage_deadline: float = 1.5,
        peer_stage_recompute_tokens_per_s: float = 10000.0,
        stage_source: "PeerStageSource | None" = None,
        stats: "PeerLookupStats | None" = None,
        copy_bandwidth: float = DEFAULT_COPY_BANDWIDTH,
    ):
        self._manager = kv_cache_manager
        self._block_size = block_size
        self._hash_algo = hash_algo
        self._lease_duration = lease_duration
        self._clock = clock
        # A pin that has not shipped by then is released and refused, so a
        # stalled step cannot hold blocks for a peer that gave up waiting.
        self._max_pending_seconds = max_pending_seconds
        self._peer_stage = peer_stage
        self._peer_stage_max_fraction = peer_stage_max_fraction
        self._peer_stage_deadline = peer_stage_deadline
        self._peer_stage_recompute_tokens_per_s = peer_stage_recompute_tokens_per_s
        self._stage_source = stage_source
        self._copy_bandwidth = copy_bandwidth
        if stats is None:
            from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (  # noqa: E501
                PeerLookupStats,
            )

            stats = PeerLookupStats()
        self.stats = stats
        # Seconds between consecutive scheduled steps, smoothed. A gap longer
        # than _IDLE_GAP_S means the engine idled, so it ends the busy streak
        # (the average is dropped) instead of joining it: an idle engine steps
        # fast, and a stale busy average would make it skip staging for nothing.
        self._step_ema: float | None = None
        self._last_step_time: float | None = None
        pool = kv_cache_manager.block_pool
        self._num_gpu_blocks: int = pool.num_gpu_blocks
        self._max_pinned_blocks = int(max_pinned_fraction * self._num_gpu_blocks)
        self._min_free_blocks = math.ceil(min_free_fraction * self._num_gpu_blocks)
        # A miss is EVICTED rather than NOT_CACHED if the hash was dropped
        # recently; remembering as many hashes as the pool has blocks is enough.
        pool.enable_evicted_hash_tracking(self._num_gpu_blocks)

        self._compat_hash: str | None = None
        self._owner_thread: int | None = None
        self._warned_unseeded = False
        self._steps_scheduled = 0
        self._steps_processed = 0
        self._pending: dict[str, _PendingPin] = {}
        self._shipped: dict[str, _ShippedPin] = {}
        # Staged blocks of released or trimmed pins, by stage id, until the
        # copy reports: it may still be writing them.
        self._draining: dict[str, _DrainingStage] = {}
        self._ready: deque[tuple[Any, LookupPinReply]] = deque()
        # Recently released pin ids, so a repeated report of one is dropped
        # here instead of reaching the scheduler's "known request" assert.
        self._released: OrderedDict[str, None] = OrderedDict()
        self.num_revoked_after_reply = 0

    # ------------------------------------------------------------------
    def _check_thread(self) -> None:
        ident = threading.get_ident()
        if self._owner_thread is None:
            self._owner_thread = ident
        assert self._owner_thread == ident, (
            "PeerPinServer must only be used from the scheduler thread"
        )

    @property
    def num_pending(self) -> int:
        return len(self._pending)

    @property
    def num_shipped(self) -> int:
        return len(self._shipped)

    def can_serve(self) -> bool:
        """Whether a lookup can ever hit here: the layout can be pinned and block
        hashes are reproducible by peers. False means every lookup is refused."""
        return self._manager.supports_prefix_pinning() and not hashes_not_reproducible(
            self._hash_algo
        )

    def set_compatibility_hash(self, compat_hash: str) -> None:
        self._check_thread()
        self._compat_hash = compat_hash

    def set_stage_source(self, source: "PeerStageSource | None") -> None:
        self._stage_source = source

    @property
    def stage_enabled(self) -> bool:
        source = self._stage_source
        return self._peer_stage and source is not None and source.can_stage

    # ------------------------------------------------------------------
    def _identity_mismatch(self, request: LookupPinRequest) -> str | None:
        identity = request.identity
        if self._compat_hash is None:
            return "local compatibility hash is not known yet"
        if identity.compatibility_hash != self._compat_hash:
            return "compatibility hash differs"
        if identity.block_size != self._block_size:
            return f"block size {identity.block_size} != {self._block_size}"
        if identity.hash_algo != self._hash_algo:
            return f"hash algo {identity.hash_algo} != {self._hash_algo}"
        if hashes_not_reproducible(self._hash_algo):
            if not self._warned_unseeded:
                self._warned_unseeded = True
                logger.warning(
                    "Refusing peer prefix lookups: hash algo %s is seeded per "
                    "process because PYTHONHASHSEED is unset, so block hashes "
                    "do not match across engines. Set PYTHONHASHSEED to a "
                    "shared value or use sha256.",
                    self._hash_algo,
                )
            return "local block hashes are not reproducible across processes"
        return None

    def serve(
        self,
        token: Any,
        request: LookupPinRequest,
        received_at: float | None = None,
    ) -> None:
        """Handle one lookup. The reply comes out of `take_ready_replies`.

        `received_at` is when the listener got it (this server's clock); B's
        reply budget runs from about then, not from this call.
        """
        self._check_thread()
        mismatch = self._identity_mismatch(request)
        if mismatch is not None:
            logger.debug("Peer lookup refused: %s", mismatch)
            self._ready.append(
                (token, miss_reply(PeerMissReason.IDENTITY_MISMATCH, request.lookup_id))
            )
            return

        budget = self._max_pinned_blocks - self._manager.num_peer_held_blocks
        if budget <= 0:
            self._ready.append(
                (token, miss_reply(PeerMissReason.PIN_REFUSED, request.lookup_id))
            )
            return

        pin = self._manager.lookup_and_pin(
            cast("list[BlockHash]", request.block_hashes),
            max_blocks=budget,
            min_free_blocks=self._min_free_blocks,
        )
        pin_id = f"{PEER_PIN_ID_PREFIX}{uuid.uuid4().hex}"
        # Ids travel in "<id>:<n>" notifs and comma-separated heartbeats.
        assert ":" not in pin_id and "," not in pin_id
        now = self._clock()
        created_at = now if received_at is None else received_at
        stage_deadline = self._stage(pin, pin_id, request, budget, created_at, now)
        if pin.num_blocks == 0:
            reason = _MISS_REASONS[pin.miss]
            self._manager.release_pin(pin)
            logger.debug("Peer lookup_pin missed: %s", reason.value)
            self._ready.append((token, miss_reply(reason, request.lookup_id)))
            return

        requested = request.lease_duration
        lease = (
            self._lease_duration
            if not requested or requested <= 0
            else min(requested, self._lease_duration)
        )
        self._pending[pin_id] = _PendingPin(
            token=token,
            pin=pin,
            pin_id=pin_id,
            lookup_id=request.lookup_id,
            fence=self._steps_scheduled + 1,
            lease=lease,
            created_at=created_at,
            num_requested=len(request.block_hashes),
            reply_budget_s=request.reply_budget_s,
            staging=stage_deadline is not None,
            stage_started=now,
            stage_deadline=stage_deadline if stage_deadline is not None else math.inf,
        )

    # ------------------------------------------------------------------
    # CPU staging
    # ------------------------------------------------------------------
    def _num_staged_blocks(self) -> int:
        """Staged blocks held now: in pins, and in flight after a trim."""
        return (
            sum(len(p.pin.staged) for p in self._pending.values())
            + sum(len(p.pin.staged) for p in self._shipped.values())
            + self._manager.num_draining_blocks
        )

    def _step_interval(self, now: float) -> float:
        if (
            self._step_ema is None
            or self._last_step_time is None
            or now - self._last_step_time > _IDLE_GAP_S
        ):
            return 0.0
        return self._step_ema

    def _skip_stage(self, pin_id: str, reason: str, est_s: float) -> None:
        self.stats.stage_trimmed["skipped"] = (
            self.stats.stage_trimmed.get("skipped", 0) + 1
        )
        logger.debug(
            "Peer stage skipped: pin=%s reason=%s est_s=%.3f", pin_id, reason, est_s
        )

    def _stage(
        self,
        pin: PrefixPin,
        pin_id: str,
        request: LookupPinRequest,
        budget: int,
        created_at: float,
        now: float,
    ) -> float | None:
        """Extend `pin` with what A holds only on CPU, by a copy into fresh blocks.

        Returns the deadline of the copy if one was submitted, else None, and
        the pin stays as `lookup_and_pin` left it (apart from blocks pinned in
        place after a staged run).
        """
        source = self._stage_source
        hashes = cast("list[BlockHash]", request.block_hashes)
        first = pin.num_blocks
        if (
            not self.stage_enabled
            or source is None
            or pin.miss not in (PrefixPinMiss.NOT_CACHED, PrefixPinMiss.EVICTED)
            or first >= len(hashes)
        ):
            return None
        reply_budget = request.reply_budget_s
        deadline_s = self._peer_stage_deadline
        if reply_budget is not None:
            deadline_s = min(deadline_s, reply_budget - STAGE_MARGIN_S)
        # The budget started when the lookup arrived; time already spent in the
        # inbox is gone.
        deadline_s_left = created_at + deadline_s - now
        if deadline_s_left <= 0:
            self._skip_stage(pin_id, "reply_budget", 0.0)
            return None
        max_staged = (
            int(self._peer_stage_max_fraction * self._num_gpu_blocks)
            - self._num_staged_blocks()
        )
        num_positions = min(len(hashes) - first, budget - first)
        if max_staged <= 0 or num_positions <= 0:
            self.stats.stage_trimmed["budget"] = (
                self.stats.stage_trimmed.get("budget", 0) + 1
            )
            return None

        pool = self._manager.block_pool
        gpu_cached = [
            pool.get_cached_block(h, [0]) is not None
            for h in hashes[first : first + num_positions]
        ]
        plan = source.plan_peer_stage(pin_id, hashes, first, gpu_cached, max_staged)
        if plan is None:
            return None
        if plan.num_staged == 0:
            source.abandon_peer_stage(plan)
            return None

        # Two steps (the copy waits for the forward pass in flight, then its
        # report trails by one step) plus the copy itself.
        est_s = 2 * self._step_interval(now) + plan.staged_bytes / self._copy_bandwidth
        rate = self._peer_stage_recompute_tokens_per_s
        skip_reason = None
        if est_s > deadline_s_left:
            skip_reason = "deadline"
        elif rate > 0 and est_s > plan.num_staged * self._block_size / rate:
            # B recomputes these tokens faster than they would be staged.
            skip_reason = "recompute"
        if skip_reason is not None:
            self._skip_stage(pin_id, skip_reason, est_s)
            source.abandon_peer_stage(plan)
            return None

        entries = [
            None if staged else block_hash
            for staged, block_hash in zip(plan.stage, hashes[first:])
        ]
        capped = len(entries) < len(hashes) - first and (
            first + len(entries) == budget or plan.stop_reason == "cap"
        )
        added = self._manager.extend_pin(
            pin, entries, min_free_blocks=self._min_free_blocks, capped=capped
        )
        if added != len(entries):
            if added is None:
                self.stats.stage_trimmed["alloc"] = (
                    self.stats.stage_trimmed.get("alloc", 0) + 1
                )
            else:
                # A block meant to be pinned in place stopped being cached.
                self._manager.free_detached(self._manager.detach_staged(pin))
            source.abandon_peer_stage(plan)
            return None
        total = pin.num_blocks
        if total < len(hashes) and pin.miss is PrefixPinMiss.NONE:
            # The plan stopped at a block that is in neither tier.
            pin.miss = (
                PrefixPinMiss.EVICTED
                if pool.was_evicted(hashes[total], kv_cache_group_id=0)
                else PrefixPinMiss.NOT_CACHED
            )
        source.submit_peer_stage(plan, [b.block_id for b in pin.staged])
        self.stats.staged_blocks += plan.num_staged
        logger.debug(
            "Peer stage submitted: pin=%s staged=%d in_place=%d deadline_s=%.3f",
            pin_id,
            plan.num_staged,
            len(plan.stage) - plan.num_staged,
            deadline_s,
        )
        return created_at + deadline_s

    def _release(self, pin: PrefixPin, stage_id: str) -> None:
        """Release `pin`; staged blocks a copy may still write wait in
        `_draining` until it reports."""
        detached = self._manager.release_pin(pin)
        if detached.staged:
            self._draining[stage_id] = _DrainingStage(detached, self._clock())

    def _trim_to_gpu_run(
        self, pending: _PendingPin, reason: str, in_flight: bool
    ) -> None:
        """Cut a pending pin back to the positions before its first staged block.

        Later in-place pins are freed at once. Staged blocks are freed now if
        the copy is done (`in_flight` False), else they wait in `_draining`
        for its report. The pin then ships on the fence alone; if nothing was
        kept it is answered as a miss right away.
        """
        pin = pending.pin
        detached = self._manager.detach_staged(pin)
        self._manager.free_detached(detached, in_place_only=True)
        if in_flight and detached.staged:
            self._draining[pending.pin_id] = _DrainingStage(
                detached, pending.stage_started
            )
        else:
            self._manager.free_detached(detached)
        pending.staging = False
        pending.trimmed = True
        self.stats.stage_trimmed[reason] = self.stats.stage_trimmed.get(reason, 0) + 1
        logger.debug(
            "Peer stage trimmed: pin=%s reason=%s kept_blocks=%d",
            pending.pin_id,
            reason,
            pin.num_blocks,
        )
        if pin.num_blocks == 0:
            del self._pending[pending.pin_id]
            self._manager.release_pin(pin)
            self._ready.append(
                (
                    pending.token,
                    miss_reply(
                        trim_miss_reason(pending.reply_budget_s), pending.lookup_id
                    ),
                )
            )

    def on_stage_results(self, results: dict[str, bool]) -> None:
        """Take the copy results (`stage id -> success`) from the stage source."""
        self._check_thread()
        for stage_id, ok in results.items():
            pending = self._pending.get(stage_id)
            if pending is not None and pending.staging:
                seconds = self._clock() - pending.stage_started
                self.stats.stage_seconds.append(seconds)
                logger.debug(
                    "Peer stage done: pin=%s ok=%s seconds=%.3f",
                    stage_id,
                    ok,
                    seconds,
                )
                if ok:
                    self._manager.mark_staged_written(pending.pin)
                    pending.staging = False
                else:
                    self._trim_to_gpu_run(pending, "failed", in_flight=False)
                continue
            draining = self._draining.pop(stage_id, None)
            if draining is None:
                logger.debug("Ignoring a stage result for unknown pin %s", stage_id)
                continue
            seconds = self._clock() - draining.started
            self.stats.stage_seconds.append(seconds)
            logger.debug(
                "Peer stage done: pin=%s ok=%s seconds=%.3f", stage_id, ok, seconds
            )
            self._manager.free_detached(draining.blocks)
        self.stats.stage_draining_blocks = self._manager.num_draining_blocks

    # ------------------------------------------------------------------
    def on_step_scheduled(self) -> None:
        self._check_thread()
        self._steps_scheduled += 1
        now = self._clock()
        gap = None if self._last_step_time is None else now - self._last_step_time
        self._last_step_time = now
        if gap is None or gap > _IDLE_GAP_S:
            self._step_ema = None
        elif self._step_ema is None:
            self._step_ema = gap
        else:
            self._step_ema += _STEP_EMA_ALPHA * (gap - self._step_ema)

    def on_step_processed(self) -> None:
        self._check_thread()
        self._steps_processed += 1

    def take_new_sends(self) -> dict[str, float]:
        """Ship the pins whose fence has passed; returns `{pin_id: expiry}`.

        The caller adds them to `reqs_to_send` and `reqs_in_batch` of the
        metadata it is building, so the worker learns each id in the same step
        its reply leaves.
        """
        self._check_thread()
        sends: dict[str, float] = {}
        now = self._clock()
        # Before the ship loop, so a pin cut here still ships in this step if
        # its fence has passed.
        # A trim a step from now would reply too late for B: cut when the
        # deadline falls within one step interval (0 on an idle engine).
        step = self._step_interval(now)
        for late in [
            p
            for p in self._pending.values()
            if p.staging and now + step >= p.stage_deadline
        ]:
            self._trim_to_gpu_run(late, "deadline", in_flight=True)
        if self._max_pending_seconds is not None and self._pending:
            for pin_id in [
                pid
                for pid, p in self._pending.items()
                if now - p.created_at > self._max_pending_seconds
            ]:
                timed_out = self._pending.pop(pin_id)
                self._release(timed_out.pin, pin_id)
                logger.warning(
                    "Peer pin %s was not shipped within %.1fs; releasing it.",
                    pin_id,
                    self._max_pending_seconds,
                )
                self._ready.append(
                    (
                        timed_out.token,
                        miss_reply(PeerMissReason.PIN_REFUSED, timed_out.lookup_id),
                    )
                )
        for pin_id in [
            pid
            for pid, p in self._pending.items()
            if p.fence <= self._steps_processed and not p.staging
        ]:
            pending = self._pending.pop(pin_id)
            pin = pending.pin
            expiry = now + pending.lease
            self._shipped[pin_id] = _ShippedPin(pin, pin_id)
            sends[pin_id] = expiry
            logger.debug(
                "Peer lookup_pin pinned %d of %d blocks as %s",
                pin.num_blocks,
                pending.num_requested,
                pin_id,
            )
            miss = (
                trim_miss_reason(pending.reply_budget_s)
                if pending.trimmed
                else _MISS_REASONS[pin.miss]
            )
            self._ready.append(
                (
                    pending.token,
                    LookupPinReply(
                        hit_tokens=pin.num_tokens,
                        remote_block_ids=[list(group) for group in pin.get_block_ids()],
                        remote_request_id=pin_id,
                        miss_reason=miss,
                        remote_blocks_expiry_time=expiry,
                        remote_lease_extension=kv_lease_extension(int(pending.lease)),
                        lookup_id=pending.lookup_id,
                    ),
                )
            )
        self.stats.stage_draining_blocks = self._manager.num_draining_blocks
        return sends

    def take_ready_replies(self) -> list[tuple[Any, LookupPinReply]]:
        self._check_thread()
        replies = list(self._ready)
        self._ready.clear()
        return replies

    # ------------------------------------------------------------------
    def on_finished_sending(self, ids: set[str]) -> set[str]:
        """Release the pins named in `ids`; returns `ids` without them."""
        self._check_thread()
        # Match on the pins this server shipped, not on the id prefix: request
        # ids can come from clients, and one that happens to start with the
        # prefix must still reach the scheduler, or its blocks would leak.
        rest: set[str] = set()
        for req_id in ids:
            shipped = self._shipped.pop(req_id, None)
            if shipped is not None:
                self._release(shipped.pin, req_id)
                self._released[req_id] = None
                if len(self._released) > _MAX_RELEASED_IDS:
                    self._released.popitem(last=False)
            elif req_id in self._released:
                logger.debug("Ignoring a repeated finished_sending for %s", req_id)
            else:
                rest.add(req_id)
        return rest

    def on_invalid_blocks(self, block_ids: set[int]) -> None:
        """Revoke pins holding blocks whose KV load failed."""
        self._check_thread()
        if not block_ids or not (self._pending or self._shipped):
            return
        for pin in self._manager.pins_holding(block_ids):
            pending_id = next(
                (pid for pid, p in self._pending.items() if p.pin is pin), None
            )
            if pending_id is not None:
                pending = self._pending.pop(pending_id)
                self._release(pin, pending_id)
                self._ready.append(
                    (
                        pending.token,
                        miss_reply(PeerMissReason.NOT_CACHED, pending.lookup_id),
                    )
                )
                continue
            if any(s.pin is pin for s in self._shipped.values()):
                # The peer may be reading already; it cannot be recalled from
                # here. Keep the pin until the worker is done with it.
                self.num_revoked_after_reply += 1
                logger.warning(
                    "KV blocks of an already-served peer pin failed to load; "
                    "the peer may read invalid KV."
                )

    def has_pending_work(self) -> bool:
        """Whether the engine must keep stepping for this server.

        Shipped pins count: the worker reports a pin's read-done notification
        or lease expiry only from inside a step, so an idle engine would hold
        the pin forever. Stock sends stay alive the same way, as finished
        requests still in `Scheduler.requests`. So do pending pins with a
        copy in flight and staged blocks draining: the copy's report also
        arrives only with a step.
        """
        return bool(self._pending or self._ready or self._shipped or self._draining)
