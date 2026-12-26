# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31 DPLB3 + D-GATE for the Python data-parallel engine-core client.

Python twin of the Rust frontend's opt-in D-pool admission policy
(rust/src/engine-core-client/src/client/{k31_dlb.rs,state.rs,imp.rs}). It serves the
same policy when the engine is driven in-process by ``AsyncLLM`` instead of
the Rust frontend, e.g. a ``dynamo.vllm`` decode worker (one Dynamo worker for
the whole DEP pool, internal DP load balancing): Dynamo's ``least-loaded``
router never pins a DP rank, so the rank is picked here.

Same environment variables and semantics as the Rust frontend (one of the two
runs per engine: with ``VLLM_USE_RUST_FRONTEND=1`` this client is not used):

- ``VLLM_K31_DP_LB=mix[:<wr>:<land>[:<bs>[:<size_ref>[:<cap>]]]]`` (DPLB f1 /
  DPLB3; R2: ``mix:96:8:0:17:0``), or ``count`` / ``lr`` / ``0`` / unset = the
  count policy (min ``max(inflight, running + waiting + admitted since the
  snapshot)``, ties to the lowest rank). Mix: the engine minimising
  ``kv_used + pending + wr * routing_score`` (f1), or with ``size_ref`` > 0
  ``b * (kv_used + pending) + wr * size_ref * routing_score`` with ``b`` the
  admission's own blocks (DPLB3); ``cap`` restricts the pick to engines with
  ``routing_score <= ceil(mean) + cap``; ties uniformly random.
- ``VLLM_K31_DP_LB_HOLD_MS`` (default 500): an admission's blocks count as
  ``pending`` until a snapshot of its engine arrives this long after it.
- ``VLLM_K31_DP_LB_GATE=<G>``: admit to an engine only if ``kv_used + promised
  + b + G <= kv_total``; else wait at the frontend (FIFO); only the head is
  re-checked, on every snapshot / output / finish (and at its max wait). A
  promise is released at the engine's allocation ack
  (``SchedulerStats.k31_alloc_ids``, engine ``VLLM_K31_DGATE_ACK=1``), else at
  the next snapshot after the request's first output, else at finish / abort.
  A request aborted while gated never reaches an engine; if its prefill ran
  remotely the client submits a pre-aborted twin so P frees its blocks now.
- ``VLLM_K31_DP_LB_GATE_MAX_WAIT_MS`` (default 30000): admitted ungated after.
- ``VLLM_K31_DP_LB_GATE_LOG_S`` (default 30): gate summary log interval.

Not ported here (observability / A-B tooling of the Rust frontend):
``VLLM_K31_DP_LB_LOG`` decision log, ``VLLM_K31_DLB_COST`` / ``_TOGGLE`` /
``_AB_PERIOD_S``.

Length-blind: the only request input is the prompt's token count; no sampling
parameter (``max_tokens``, ``min_tokens``, ``ignore_eos``) reaches a decision.
Inputs otherwise: per-engine scheduler snapshots (running, waiting,
``kv_cache_usage``), the handshake's ``num_gpu_blocks`` / ``block_size``, this
client's admissions and the engine's allocation acks (request ids).
"""

from __future__ import annotations

import asyncio
import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

def env_enabled() -> bool:
    """Cheap pre-check: is any K31 DPLB / D-GATE knob set (values are
    validated by `K31DpLb.from_env`)."""
    return any(
        (os.environ.get(name) or "").strip()
        for name in ("VLLM_K31_DP_LB", "VLLM_K31_DP_LB_GATE")
    )


@dataclass(frozen=True)
class MixPolicy:
    wr: int = 8
    land: int = 8
    bs: int = 0
    size_ref: int = 0
    cap: int | None = None


MIX_SYNTAX = "mix[:<wr>:<land>[:<bs>[:<size_ref>[:<cap>]]]]"


def parse_policy(raw: str | None) -> MixPolicy | None:
    """``None`` = count policy. Raises ValueError on a malformed value."""
    raw = (raw or "").strip()
    if raw in ("", "0", "count") or raw.lower() in ("off", "lr"):
        return None
    if not raw.startswith("mix"):
        raise ValueError(
            f"only {MIX_SYNTAX} or count is served by the Python client, got {raw!r}"
        )
    rest = raw[3:].strip()
    if not rest:
        return MixPolicy()
    if not rest.startswith(":"):
        raise ValueError(f"expected {MIX_SYNTAX!r}, got {raw!r}")
    try:
        fields = [int(f.strip()) for f in rest[1:].split(":")]
    except ValueError as e:
        raise ValueError(f"bad integer in {raw!r}") from e
    if not 2 <= len(fields) <= 5 or any(f < 0 for f in fields):
        raise ValueError(f"expected {MIX_SYNTAX!r}, got {raw!r}")
    wr, land, *more = fields
    bs = more[0] if len(more) > 0 else 0
    size_ref = more[1] if len(more) > 1 else 0
    cap = more[2] if len(more) > 2 else None
    return MixPolicy(wr, land, bs, size_ref, cap)


def admission_blocks(land: int, bs: int, engine_bs: int, prompt_len: int) -> int:
    bs = bs if bs > 0 else max(engine_bs, 1)
    return -(-prompt_len // bs) + land


def mix_score_sized(
    wr: int, size_ref: int, req_blocks: int, kv_committed: int, routing_score: int
) -> int:
    if size_ref == 0:
        return kv_committed + wr * routing_score
    return max(req_blocks, 1) * kv_committed + wr * size_ref * routing_score


def row_limit(cap: int | None, scores: list[int]) -> int | None:
    if cap is None:
        return None
    return -(-sum(scores) // max(len(scores), 1)) + cap


def gate_room(
    kv_total: int, kv_used: int | None, promised: int, blocks: int, reserve: int
) -> bool:
    """``kv_used + promised + blocks + reserve <= kv_total``; an engine of
    unknown size always has room, and an admission too large for an empty
    engine with the reserve is checked without it (the FIFO head never blocks
    forever)."""
    if kv_total == 0:
        return True
    if blocks + reserve > kv_total:
        reserve = 0
    return (kv_used or 0) + promised + blocks + reserve <= kv_total


@dataclass
class _Engine:
    kv_total: int = 0
    block_size: int = 0
    inflight: int = 0
    # (waiting, running) of the latest snapshot.
    snapshot: tuple[int, int] | None = None
    admitted_since_stats: int = 0
    generation: int = 0
    kv_used: int | None = None
    # (admitted at, seq, blocks), oldest first.
    pending: deque[tuple[float, int, int]] = field(default_factory=deque)
    pending_blocks: int = 0
    promised: int = 0
    acks: bool = False
    # Requests whose first output arrived: released at the next snapshot.
    out_release: list[str] = field(default_factory=list)
    # Tracked requests holding a promise with no output seen yet.
    awaiting_out: int = 0

    def routing_score(self) -> int:
        if self.snapshot is None:
            return self.inflight
        waiting, running = self.snapshot
        return max(self.inflight, running + waiting + self.admitted_since_stats)

    def mix_kv(self, max_total: int) -> int:
        deficit = max(max_total - self.kv_total, 0) if self.kv_total > 0 else 0
        return (self.kv_used or 0) + deficit + self.pending_blocks


@dataclass(eq=False)
class _GateWaiter:
    request_id: str
    prompt_len: int
    start: float
    future: asyncio.Future[bool]
    cancelled: bool = False
    waited: float = 0.0
    forced: bool = False


@dataclass
class _Tracked:
    engine: int
    generation: int | None
    pending_seq: int | None
    gate_blocks: int
    out_seen: bool = False


class K31DpLb:
    """Per-client admission state over the client's engines (index order)."""

    def __init__(
        self,
        engines: list[tuple[int, int]],
        mix: MixPolicy | None,
        hold_s: float = 0.5,
        gate: int | None = None,
        gate_max_wait_s: float = 30.0,
        gate_log_s: float = 30.0,
        seed: int | None = None,
    ):
        """``engines``: (num_gpu_blocks, block_size) per engine, index order."""
        self.mix = mix
        # Pending / promise accounting uses the mix parameters (defaults if
        # the policy is count), as the Rust frontend.
        self._acct = mix or MixPolicy()
        self.gate = gate if gate else None
        self.track = mix is not None or self.gate is not None
        self.hold_s = hold_s
        self.gate_max_wait_s = gate_max_wait_s
        self.gate_log_s = gate_log_s
        self.engines = [
            _Engine(kv_total=max(n - 1, 0), block_size=bs) for n, bs in engines
        ]
        self.kv_max_total = max((e.kv_total for e in self.engines), default=0)
        self.requests: dict[str, _Tracked] = {}
        self._rng = random.Random(seed)
        self._next_seq = 0
        # Gate FIFO (head first), waiters by request id, the request released
        # from the head whose admission is not recorded yet (blocks the FIFO),
        # and the head's max-wait timer.
        self._queue: deque[_GateWaiter] = deque()
        self._waiting: dict[str, _GateWaiter] = {}
        self._released: str | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._timer_for: _GateWaiter | None = None
        # Gate admissions routed with the room filter (request id -> forced).
        self.gate_admitted: dict[str, bool] = {}
        self._stats_reset(time.monotonic())

    @classmethod
    def from_env(cls, engines: list[tuple[int, int]]) -> K31DpLb | None:
        def var(name: str) -> str | None:
            v = os.environ.get(name)
            return v if v is not None and v.strip() else None

        try:
            mix = parse_policy(var("VLLM_K31_DP_LB"))
        except ValueError as e:
            logger.warning("VLLM_K31_DP_LB ignored (%s); using the count policy", e)
            mix = None
        gate = None
        if (raw := var("VLLM_K31_DP_LB_GATE")) is not None:
            try:
                gate = int(raw.strip()) or None
            except ValueError:
                logger.warning("VLLM_K31_DP_LB_GATE=%r ignored; gate off", raw)
        if mix is None and gate is None:
            return None

        def num(name: str, default: float, scale: float) -> float:
            raw = var(name)
            try:
                value = float(raw.strip()) if raw is not None else None
            except ValueError:
                value = None
            if value is None or not math.isfinite(value) or value < 0:
                return default
            return value * scale

        self = cls(
            engines,
            mix,
            hold_s=num("VLLM_K31_DP_LB_HOLD_MS", 0.5, 1e-3),
            gate=gate,
            gate_max_wait_s=num("VLLM_K31_DP_LB_GATE_MAX_WAIT_MS", 30.0, 1e-3),
            gate_log_s=num("VLLM_K31_DP_LB_GATE_LOG_S", 30.0, 1.0) or 30.0,
        )
        logger.info(
            "k31 DPLB admission policy (Python DP client, %d engines): %s, "
            "hold_ms=%d, kv_total=%s, block_size=%s",
            len(self.engines),
            mix if mix is not None else "count",
            round(self.hold_s * 1e3),
            sorted({e.kv_total for e in self.engines}),
            sorted({e.block_size for e in self.engines}),
        )
        if self.gate is not None:
            logger.info(
                "k31 D-GATE admission reserve ON (Python DP client): admit iff "
                "kv_used + promised + b + G <= kv_total; G=%d land=%d bs=%d "
                "max_wait_ms=%d log_s=%.0f; promise released at engine alloc ack "
                "(k31_alloc_ids), else first output, else finish",
                self.gate,
                self._acct.land,
                self._acct.bs,
                round(self.gate_max_wait_s * 1e3),
                self.gate_log_s,
            )
        return self

    # ---- routing ---------------------------------------------------------

    def _blocks(self, engine: _Engine, prompt_len: int) -> int:
        return admission_blocks(
            self._acct.land, self._acct.bs, engine.block_size, prompt_len
        )

    def room(self, prompt_len: int) -> list[bool]:
        reserve = self.gate or 0
        return [
            gate_room(e.kv_total, e.kv_used, e.promised, self._blocks(e, prompt_len),
                      reserve)
            for e in self.engines
        ]

    def choose(self, prompt_len: int, gate_filter: bool) -> int:
        room = self.room(prompt_len) if gate_filter else None
        if room is not None and not any(room):
            room = None
        engines = self.engines
        scores = [e.routing_score() for e in engines]
        eligible = [room is None or room[i] for i in range(len(engines))]
        mix = self.mix
        if mix is None:
            best, best_score = -1, 0
            for i, s in enumerate(scores):
                if eligible[i] and (best < 0 or s < best_score):
                    best, best_score = i, s
            return best
        limit = row_limit(mix.cap, scores)
        cap_applies = limit is None or room is None or any(
            eligible[i] and scores[i] <= limit for i in range(len(engines))
        )
        best, best_score, ties = -1, 0, 0
        for i, engine in enumerate(engines):
            if not eligible[i]:
                continue
            if limit is not None and cap_applies and scores[i] > limit:
                continue
            req_blocks = self._blocks(engine, prompt_len) if mix.size_ref > 0 else 1
            score = mix_score_sized(
                mix.wr,
                mix.size_ref,
                req_blocks,
                engine.mix_kv(self.kv_max_total),
                scores[i],
            )
            if best < 0 or score < best_score:
                best, best_score, ties = i, score, 1
            elif score == best_score:
                ties += 1
                if self._rng.randrange(ties) == 0:
                    best = i
        return best

    def admit(
        self,
        request_id: str,
        prompt_len: int,
        pinned: int | None = None,
        now: float | None = None,
    ) -> int:
        """Pick (unless ``pinned``) and record one admission; returns the
        engine index."""
        if pinned is not None:
            index = pinned
        else:
            index = self.choose(prompt_len, request_id in self.gate_admitted)
        self.gate_admitted.pop(request_id, None)
        engine = self.engines[index]
        engine.inflight += 1
        generation = None
        if engine.snapshot is not None:
            engine.admitted_since_stats += 1
            generation = engine.generation
        pending_seq = None
        if self.track:
            pending_seq = self._next_seq
            self._next_seq += 1
            blocks = self._blocks(engine, prompt_len)
            engine.pending.append(
                (time.monotonic() if now is None else now, pending_seq, blocks)
            )
            engine.pending_blocks += blocks
        gate_blocks = 0
        if self.gate is not None:
            gate_blocks = self._blocks(engine, prompt_len)
            engine.promised += gate_blocks
            engine.awaiting_out += 1
        self.requests[request_id] = _Tracked(index, generation, pending_seq, gate_blocks)
        if self._released == request_id:
            # Its promise is recorded: the next FIFO head may fit too.
            self.released_done(request_id)
        return index

    # ---- engine feedback -------------------------------------------------

    def _release(self, tracked: _Tracked, why: str) -> None:
        if tracked.gate_blocks == 0:
            return
        engine = self.engines[tracked.engine]
        engine.promised = max(engine.promised - tracked.gate_blocks, 0)
        tracked.gate_blocks = 0
        if not tracked.out_seen:
            tracked.out_seen = True
            engine.awaiting_out -= 1
        self._stats[why] += 1

    def wants_outputs(self, index: int) -> bool:
        return self.gate is not None and self.engines[index].awaiting_out > 0

    def on_output(self, index: int, request_id: str) -> None:
        """A non-final output of a request on engine ``index`` (gate fallback:
        the first output follows the allocation)."""
        tracked = self.requests.get(request_id)
        if tracked is None or tracked.out_seen or tracked.engine != index:
            return
        tracked.out_seen = True
        engine = self.engines[index]
        engine.awaiting_out -= 1
        if tracked.gate_blocks > 0:
            engine.out_release.append(request_id)

    def remove(self, request_id: str) -> None:
        """Finished or aborted."""
        tracked = self.requests.pop(request_id, None)
        if tracked is None:
            return
        engine = self.engines[tracked.engine]
        engine.inflight -= 1
        if tracked.generation is not None and tracked.generation == engine.generation:
            engine.admitted_since_stats -= 1
        if tracked.pending_seq is not None:
            for k, (_, seq, blocks) in enumerate(engine.pending):
                if seq == tracked.pending_seq:
                    del engine.pending[k]
                    engine.pending_blocks -= blocks
                    break
        if tracked.gate_blocks > 0:
            engine.promised = max(engine.promised - tracked.gate_blocks, 0)
            self._stats["end"] += 1
        if not tracked.out_seen and self.gate is not None:
            engine.awaiting_out -= 1

    def apply_stats(self, index: int, stats: Any, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        engine = self.engines[index]
        engine.snapshot = (int(stats.num_waiting_reqs), int(stats.num_running_reqs))
        engine.admitted_since_stats = 0
        engine.generation += 1
        if self.track:
            usage = float(stats.kv_cache_usage)
            if engine.kv_total > 0 and math.isfinite(usage):
                used = round(usage * engine.kv_total)
                engine.kv_used = min(max(used, 0), engine.kv_total)
            while engine.pending and now - engine.pending[0][0] >= self.hold_s:
                engine.pending_blocks -= engine.pending.popleft()[2]
        if self.gate is not None:
            acks = getattr(stats, "k31_alloc_ids", None)
            engine.acks |= acks is not None
            out, engine.out_release = engine.out_release, []
            for request_id in acks or ():
                tracked = self.requests.get(request_id)
                if tracked is not None and tracked.engine == index:
                    self._release(tracked, "ack")
            for request_id in out:
                tracked = self.requests.get(request_id)
                if tracked is not None:
                    self._release(tracked, "output")
            self._maybe_log(now)

    # ---- gate ------------------------------------------------------------
    #
    # Only the FIFO head is ever checked: ``wake()`` (every snapshot, output
    # batch and finish) runs one synchronous room check of the head and, if it
    # fits, resolves that waiter's own future. Non-head waiters sleep on their
    # future until they are released or cancelled (no polling, no per-wake
    # task). One loop timer per head covers the max-wait escape. A released
    # head blocks the FIFO until its admission is recorded (``admit``), so the
    # next head is checked against the released request's promise.

    def wake(self) -> None:
        if self.gate is not None and (self._queue or self._released is not None):
            self._advance()

    def _advance(self) -> None:
        if self._released is not None:
            return
        queue = self._queue
        while queue:
            w = queue[0]
            if w.cancelled or w.future.done():
                queue.popleft()
                continue
            now = time.monotonic()
            waited = now - w.start
            force = waited >= self.gate_max_wait_s
            if not (force or any(self.room(w.prompt_len))):
                self._arm_timer(w, w.start + self.gate_max_wait_s - now)
                return
            queue.popleft()
            self._cancel_timer()
            w.waited, w.forced = waited, force
            self._released = w.request_id
            w.future.set_result(True)
            return
        self._cancel_timer()

    def _arm_timer(self, w: _GateWaiter, delay: float) -> None:
        if self._timer_for is w:
            return
        self._cancel_timer()
        self._timer = w.future.get_loop().call_later(max(delay, 0.0), self._on_timer)
        self._timer_for = w

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = None
        self._timer_for = None

    def _on_timer(self) -> None:
        self._timer = None
        self._timer_for = None
        self._advance()

    def released_done(self, request_id: str) -> None:
        """The gate-released request was admitted or dropped: unblock the
        FIFO (no-op if ``admit`` already did)."""
        if self._released == request_id:
            self._released = None
            self._advance()

    def cancel(self, request_id: str) -> bool:
        """Mark a request waiting at the gate (or released but not yet
        admitted) as aborted; True if it was."""
        w = self._waiting.get(request_id)
        if w is None:
            return False
        w.cancelled = True
        if not w.future.done():
            w.future.set_result(False)
        self._advance()
        return True

    def _record_admission(
        self, request_id: str, waited: float, force: bool, prompt_len: int
    ) -> None:
        self.gate_admitted[request_id] = force
        st = self._stats
        st["admitted"] += 1
        st["gated"] += int(waited > 0)
        st["waits"].append(waited)
        if force:
            st["forced"] += 1
            logger.warning(
                "k31 D-GATE: max wait reached; admitted ungated "
                "(request %s, wait %.1f s, prompt %d)",
                request_id,
                waited,
                prompt_len,
            )

    async def wait_gate(self, request_id: str, prompt_len: int) -> bool:
        """Wait (FIFO) until some engine has room for this prompt under the
        reserve, or the max wait passed. False if aborted while waiting.

        On True the caller must route the request (``admit``) before its next
        await; the fast path (empty FIFO, room now) does not suspend."""
        if not self._queue and self._released is None:
            force = 0.0 >= self.gate_max_wait_s
            if force or any(self.room(prompt_len)):
                self._record_admission(request_id, 0.0, force, prompt_len)
                return True
        w = _GateWaiter(
            request_id,
            prompt_len,
            time.monotonic(),
            asyncio.get_running_loop().create_future(),
        )
        self._queue.append(w)
        self._waiting[request_id] = w
        ok = False
        try:
            if len(self._queue) == 1:
                self._advance()
            ok = await w.future and not w.cancelled
            if ok:
                self._record_admission(request_id, w.waited, w.forced, prompt_len)
            return ok
        finally:
            self._waiting.pop(request_id, None)
            w.cancelled = w.cancelled or not ok
            if not w.future.done():
                w.future.cancel()
            if not ok:
                if self._released == request_id:
                    self._released = None
                try:
                    self._queue.remove(w)
                except ValueError:
                    pass
                self._advance()

    def _stats_reset(self, now: float) -> None:
        self._stats: dict[str, Any] = {
            "since": now,
            "admitted": 0,
            "gated": 0,
            "forced": 0,
            "waits": [],
            "ack": 0,
            "output": 0,
            "end": 0,
        }

    def _maybe_log(self, now: float) -> None:
        st = self._stats
        if self.gate is None or now - st["since"] < self.gate_log_s:
            return
        waits = sorted(st["waits"])

        def q(p: float) -> float:
            if not waits:
                return 0.0
            return waits[min(max(math.ceil(len(waits) * p), 1), len(waits)) - 1]

        promised = [e.promised for e in self.engines]
        logger.info(
            "k31 D-GATE summary: interval_s=%.1f admitted=%d gated=%d forced=%d "
            "wait_mean_s=%.4f wait_p99_s=%.4f wait_max_s=%.4f queue=%d "
            "promised_sum=%d promised_max=%d ack_engines=%d rel_ack=%d "
            "rel_output=%d rel_end=%d",
            now - st["since"],
            st["admitted"],
            st["gated"],
            st["forced"],
            sum(waits) / max(len(waits), 1),
            q(0.99),
            waits[-1] if waits else 0.0,
            len(self._queue),
            sum(promised),
            max(promised, default=0),
            sum(e.acks for e in self.engines),
            st["ack"],
            st["output"],
            st["end"],
        )
        self._stats_reset(now)
