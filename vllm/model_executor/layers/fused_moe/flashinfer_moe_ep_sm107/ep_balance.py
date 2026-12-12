# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EP (MoE) balance log of the SM107 MegaMoE, host side (opt-in).

With the EP-BALANCE patch (part of the patched FlashInfer), the dedup router's
waiting warp writes, on one MegaMoE call in ``PERIOD`` (call ids are per session,
1-based), the GLOBAL per-expert token counts of that call and a %globaltimer stamp
into a slot of its session's DEVICE-memory ring; the GenPhase helper CTA writes this
rank's local counts the same way. The kernels read the ring address from a
workspace word, and 0 (the default) disables the writes, so nothing changes until a
caller turns the log on with :func:`enable` before the MegaMoE sessions are built.

Kernels use gpu-scope stores and no fence. :meth:`EpBalanceRing.drain` takes the
slots copied out (asynchronously, on the ring's own stream, never waiting for the
GPU) by the previous drain when the call id and the checksum agree, issues the next
copy, and returns per-call summaries: per-EP-rank token load, max / mean over ranks
and the active experts per rank (the decode MegaMoE cost variable). A profiler or
bench drains every ring with :func:`drain_all` (rank 0 is enough for global records:
every rank sees the global counts) and merges the local decode records of all ranks
with :func:`merge_local`.

Assumptions: experts are owned contiguously, rank r holds experts
[r * experts_per_rank, (r + 1) * experts_per_rank) (static placement); a session's
calls cycle through the model's MoE layers in order, so layer = (call - 1) %
moe_layers once :func:`enable` set the count. The device cost is one sampled slot of
stores per ``PERIOD`` calls, the host cost one small device-to-host copy per ring
per drain.
"""

from __future__ import annotations

import functools
import threading
from types import SimpleNamespace
from typing import Any

import torch

_lock = threading.Lock()
_rings: list[EpBalanceRing] = []
_moe_layers = 0
_enabled = False
RESCAN_EVERY = 64  # drains without progress between full scans (call-id reset)
WINDOW = 4  # slots copied per drain (decode: ~1.4 sampled calls per ring per step)

# The device layout (FlashInfer genphase ``common.ep_balance_layout``, pure Python).
_LAYOUT_NAMES = {
    "HEADER_WORDS": "EPBAL_HEADER_WORDS",
    "MAX_EXPERTS": "EPBAL_MAX_EXPERTS",
    "PERIOD": "EPBAL_PERIOD",
    "SHIFT": "EPBAL_SHIFT",
    "SLOT_WORDS": "EPBAL_SLOT_WORDS",
    "SLOTS": "EPBAL_SLOTS",
}


@functools.cache
def _layout() -> SimpleNamespace:
    """The ring layout of the installed patched FlashInfer."""
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107_patches import (
        import_sm107_megamoe_module,
    )

    mod = import_sm107_megamoe_module("genphase", "common.ep_balance_layout")
    out = {name: getattr(mod, src) for name, src in _LAYOUT_NAMES.items()}
    return SimpleNamespace(**out, epbal_checksum=mod.epbal_checksum)


def __getattr__(name: str) -> Any:
    if name in _LAYOUT_NAMES or name == "epbal_checksum":
        return getattr(_layout(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def enable(moe_layers: int) -> None:
    """Turn the log on for the sessions built from now on; ``moe_layers`` is the MoE
    layer count of the model (layer index of each record)."""
    global _enabled, _moe_layers
    _layout()  # fail early without the EP-BALANCE patch
    _enabled = True
    _moe_layers = int(moe_layers)


def enabled() -> bool:
    return _enabled


class EpBalanceRing:
    """One MegaMoE session's ring (sessions keep separate call ids), in device memory.

    The host never waits for the GPU: each drain issues an asynchronous copy of the
    next WINDOW slots (or of the whole ring for a resync) on the ring's own stream,
    records an event, and takes the data at a later drain once the event has
    completed (copy engines can be busy with bulk KV traffic; a small D2H must not
    block the worker thread)."""

    def __init__(
        self, tag: str, device: torch.device | str | int | None = None
    ) -> None:
        L = _layout()
        self.tag = tag
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        words = L.SLOTS * L.SLOT_WORDS
        self.buffer = torch.zeros(words, dtype=torch.int32, device=device)
        self._host = torch.zeros(words, dtype=torch.int32, pin_memory=True)
        # copy-outs never wait for (or block) the compute stream
        self._stream = torch.cuda.Stream(device=device)
        self._event = torch.cuda.Event()
        # ("window", first slot) or ("scan", 0) in flight
        self._pending: tuple[str, int] | None = None
        self._last = 0  # last call id drained
        self._idle = 0  # drains without progress
        self.lost = 0  # sampled calls overwritten before they were drained

    @property
    def address(self) -> int:
        """Device address of slot 0."""
        return self.buffer.data_ptr()

    def _issue(self, kind: str, first: int) -> None:
        """Copy WINDOW slots from ``first`` (wrapping), or the whole ring, to the host
        staging on the ring's stream. The copy races the kernels by design: the
        checksum rejects a slot whose stores were still landing."""
        L = _layout()
        with torch.cuda.stream(self._stream):
            if kind == "scan":
                self._host.copy_(self.buffer, non_blocking=True)
            else:
                for k in range(WINDOW):
                    i = (first + k) % L.SLOTS
                    lo, hi = i * L.SLOT_WORDS, (i + 1) * L.SLOT_WORDS
                    self._host[lo:hi].copy_(self.buffer[lo:hi], non_blocking=True)
            self._event.record(self._stream)
        self._pending = (kind, first)

    def _host_slot(self, i: int) -> list[int]:
        w = _layout().SLOT_WORDS
        return self._host[i * w : (i + 1) * w].tolist()

    def drain(self) -> list[dict]:
        """Summaries of the calls completed since the last drain, in call order (from
        the copy issued by an earlier drain; then the next copy is issued). The next
        sampled call has id last + PERIOD in slot ((last >> SHIFT) + 1) % SLOTS. A
        lapped slot (a newer call) is taken and the skipped calls are counted as
        lost; after RESCAN_EVERY drains without progress the whole ring is copied and
        scanned, which resyncs after a call-id reset (session re-carve)."""
        if torch.cuda.is_current_stream_capturing():
            return []
        L = _layout()
        out: list[dict] = []
        if self._pending is not None:
            if not self._event.query():
                return out  # copy still in flight: take it next time
            kind, first = self._pending
            self._pending = None
            if kind == "scan":
                self._resync()
            else:
                for k in range(WINDOW):
                    i = (first + k) % L.SLOTS
                    if i != ((self._last >> L.SHIFT) + 1) % L.SLOTS:
                        break
                    w = self._host_slot(i)
                    call = w[0]
                    # nothing new, or still landing
                    if call <= self._last or not slot_complete(w):
                        break
                    self.lost += max(0, (call - self._last) // L.PERIOD - 1)
                    self._last = call
                    out.append(self._record(w))
                if out:
                    self._idle = 0
                else:
                    self._idle += 1
        if self._idle >= RESCAN_EVERY:
            self._idle = 0
            self._issue("scan", 0)
        else:
            self._issue("window", ((self._last >> L.SHIFT) + 1) % L.SLOTS)
        return out

    def _resync(self) -> None:
        L = _layout()
        sw = L.SLOT_WORDS
        calls = [int(self._host[i * sw]) for i in range(L.SLOTS)]
        stamps = [
            (int(self._host[i * sw + 1]) & 0xFFFFFFFF)
            | ((int(self._host[i * sw + 2]) & 0xFFFFFFFF) << 32)
            for i in range(L.SLOTS)
        ]
        newest = max(range(L.SLOTS), key=lambda i: stamps[i] if calls[i] > 0 else -1)
        if 0 < calls[newest] < self._last:
            # the most recently written slot holds an older id: the session
            # restarted its call ids
            self._last = calls[newest] - L.PERIOD
        else:
            newer = sorted(c for c in calls if c > self._last)
            if newer and newer[0] > self._last + L.PERIOD:
                # stuck behind a skipped slot: jump to the oldest newer
                self.lost += max(0, (newer[0] - self._last) // L.PERIOD - 1)
                self._last = newer[0] - L.PERIOD

    def _record(self, w: list[int]) -> dict:
        r = summarize(w)
        r["session"] = self.tag
        r["layer"] = (r["call"] - 1) % _moe_layers if _moe_layers else -1
        r["lost"] = self.lost
        return r


def slot_complete(w: list[int]) -> bool:
    """Records are written without a fence (and copied out while kernels run), so a
    slot is complete only when word 7 matches the position-weighted checksum of its
    call id and counts (a record whose counts are still landing, or that mixes two
    calls of the same size with equal sums, fails)."""
    L = _layout()
    entries = w[3]
    if not 0 < entries <= L.MAX_EXPERTS:
        return False
    counts = w[L.HEADER_WORDS : L.HEADER_WORDS + entries]
    return w[7] == L.epbal_checksum(w[0], counts)


def summarize(w: list[int]) -> dict:
    """One slot -> per-EP-rank loads (experts are owned contiguously: rank r has
    [r * epr, (r + 1) * epr)).

    Global record (word 6 == 0, dedup router / prefill): every expert's count, so
    per-rank loads and max / mean. Local record (word 6 == local_rank + 1, GenPhase /
    decode): this rank's experts only; ``rank_loads`` holds this rank's load and
    ``max_over_mean`` is -1 (:func:`merge_local` merges the ranks' records by call
    id). ``active_per_rank``: experts with at least one token, per EP rank ([this
    rank] for a local record)."""
    hw = _layout().HEADER_WORDS
    t_ready = (w[1] & 0xFFFFFFFF) | ((w[2] & 0xFFFFFFFF) << 32)
    entries, world, epr, local = w[3], w[4], w[5], w[6]
    sizes = w[hw : hw + entries]
    if local > 0:
        loads, mm = [sum(sizes)], -1.0
        active = [sum(1 for c in sizes if c > 0)]
    else:
        slices = (
            [sizes[r * epr : (r + 1) * epr] for r in range(world)]
            if world and epr
            else []
        )
        loads = [sum(x) for x in slices]
        active = [sum(1 for c in x if c > 0) for x in slices]
        mean = sum(loads) / len(loads) if loads else 0.0
        mm = (max(loads) / mean) if mean > 0 else 0.0
    return {
        "call": w[0],
        "t_ready_ns": t_ready,
        "world": world,
        "experts_per_rank": epr,
        "local_rank": local - 1,
        "routes": sum(sizes),
        "rank_loads": loads,
        "max_over_mean": mm,
        "expert_max": max(sizes) if sizes else 0,
        # active experts (tokens > 0) per rank: the decode MegaMoE cost variable
        # (weight streaming, ~+1.17 us per active expert per layer).
        "active_per_rank": active,
    }


def merge_local(records_by_rank: list[list[dict]]) -> list[dict]:
    """Merge local (decode) records of all ranks by (session, call): per-rank loads,
    routes and max / mean."""
    by_call: dict = {}
    for recs in records_by_rank:
        for r in recs:
            if r["local_rank"] >= 0:
                key = (r.get("session"), r["call"])
                by_call.setdefault(key, {})[r["local_rank"]] = r
    out = []
    items = sorted(by_call.items(), key=lambda kv: (str(kv[0][0]), kv[0][1]))
    for (session, call), ranks in items:
        world = next(iter(ranks.values()))["world"]
        loads = [ranks[r]["routes"] if r in ranks else None for r in range(world)]
        active = [
            ranks[r]["active_per_rank"][0] if r in ranks else None for r in range(world)
        ]
        have = [x for x in loads if x is not None]
        act = [x for x in active if x is not None]
        mean = sum(have) / len(have) if have else 0.0
        out.append(
            {
                "session": session,
                "call": call,
                "rank_loads": loads,
                "complete": len(have) == world,
                "routes": sum(have),
                "max_over_mean": (max(have) / mean) if mean > 0 else 0.0,
                "expert_max": max((ranks[r]["expert_max"] for r in ranks), default=0),
                "active_per_rank": active,
                "active_busiest": max(act, default=0),
                "active_mean": (sum(act) / len(act)) if act else 0.0,
            }
        )
    return out


def new_ring(tag: str, device: torch.device | str | int | None = None) -> EpBalanceRing:
    """A ring for one session (before its first launch), on ``device``."""
    with _lock:
        ring = EpBalanceRing(tag, device)
        _rings.append(ring)
        return ring


def drain_all() -> list[dict]:
    out = []
    for ring in list(_rings):
        out.extend(ring.drain())
    return out
