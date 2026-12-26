# SPDX-License-Identifier: Apache-2.0
"""serving-engine opt-ins: KV admission guards for P/D decode instances.

All knobs are off unless their env var is set, and every policy is length-blind
(constant parameters, block counts, queue state; never max_tokens).

  VLLM_K31_ADMIT_HEADROOM=<frac>   keep <frac> of the KV pool free when admitting
      waiting requests and starting async KV loads (NIXL fetches), so RUNNING
      requests can still take the blocks they need at their next block boundary
      without preempting anyone. Implemented as the scheduler's watermark, except
      that a request that already holds its KV (a finished fetch being promoted)
      and needs no new block is never held back by it.
  VLLM_K31_FETCH_MAX_FRAC=<frac>   start no new async KV load while blocks held by
      async loads (in flight or finished and awaiting promotion) exceed <frac> of
      the pool.
  VLLM_K31_PREEMPT_GRACE=<steps>   a RUNNING decode row that cannot get a block
      is skipped (it keeps its blocks and resumes when blocks free up) for up to
      <steps> consecutive steps before the scheduler falls back to preemption.
      New admissions are held while any row is stalled, so freed blocks go to it.
      Bounded, so it cannot deadlock.
  VLLM_K31_PREEMPT_GRACE=inf     (CG-FIX) unbounded grace: a stalled decode row waits until a block frees up
      and is never preempted while any other running row on the rank can still be scheduled. Only when a step
      schedules no running row at all while rows are stalled (twice in a row: nothing can progress, so no block
      can free) does the scheduler preempt (counted as deadlock_break). On PD decode pools a preemption means a
      full-context local recompute fed by the leftover token budget, and under DP lockstep that row takes every
      rank off FULL decode graphs for its whole duration.
  VLLM_K31_PREEMPT_VICTIM=min_ctx  (CG-FIX) when a preemption is unavoidable, preempt the running request with the
      fewest computed tokens (cheapest recompute; length-blind: context only, never max_tokens) instead of the
      newest one (stock: running[-1], which on a PD decode pool is the request that just paid P prefill + transfer).
  VLLM_K31_ADMIT_AB=period:<s> | file:<path>   same-server A/B: the three knobs
      above act only during odd <s>-second wall-clock windows / while <path>
      exists (unset = always on).
  VLLM_K31_ADMIT_LOG_S=<s>         per-engine summary log interval (default 30).
"""

import os
import time

from vllm.logger import init_logger

logger = init_logger(__name__)


def _f(name: str) -> float:
    try:
        return float(os.environ.get(name, "") or 0.0)
    except ValueError:
        return 0.0


class K31Admission:
    def __init__(self, num_blocks: int, base_watermark_blocks: int):
        self.num_blocks = max(int(num_blocks), 1)
        self.base_watermark_blocks = base_watermark_blocks
        self.headroom_frac = _f("VLLM_K31_ADMIT_HEADROOM")
        self.fetch_max_frac = _f("VLLM_K31_FETCH_MAX_FRAC")
        g = os.environ.get("VLLM_K31_PREEMPT_GRACE", "").strip().lower()
        # CG-FIX: "inf" / "unbounded" = stall without bound (deadlock breaker in the scheduler).
        self.unbounded = g in ("inf", "unbounded")
        self.grace = (1 << 30) if self.unbounded else int(_f("VLLM_K31_PREEMPT_GRACE"))
        self.victim_min_ctx = os.environ.get("VLLM_K31_PREEMPT_VICTIM", "") == "min_ctx"
        self.ab = os.environ.get("VLLM_K31_ADMIT_AB", "")
        self.enabled = bool(
            self.headroom_frac or self.fetch_max_frac or self.grace or self.victim_min_ctx
        )
        self.headroom_blocks = int(self.headroom_frac * self.num_blocks)
        self.fetch_max_blocks = int(self.fetch_max_frac * self.num_blocks)
        self.log_s = _f("VLLM_K31_ADMIT_LOG_S") or 30.0
        self._on = True
        self._last_log = time.monotonic()
        # Counters per mode ("on"/"off"), reset at each log line.
        self.c: dict[str, dict[str, int]] = {}
        # Blocks newly allocated to each async KV load, by request id.
        self.fetch_blocks: dict[str, int] = {}
        if self.enabled:
            logger.info(
                "k31 admission: headroom %.3f (%d blocks of %d), fetch cap %.3f "
                "(%d blocks), preempt grace %s steps, victim %s, A/B %r",
                self.headroom_frac, self.headroom_blocks, self.num_blocks,
                self.fetch_max_frac, self.fetch_max_blocks,
                "unbounded (deadlock breaker)" if self.unbounded else self.grace,
                "min_ctx" if self.victim_min_ctx else "newest",
                self.ab or "always",
            )

    def active(self) -> bool:
        ab = self.ab
        if not self.enabled:
            return False
        if not ab:
            return True
        if ab.startswith("period:"):
            return int(time.time() // float(ab[7:])) % 2 == 1
        if ab.startswith("file:"):
            return os.path.exists(ab[5:])
        return True

    def begin_step(self, kv_cache_manager) -> bool:
        """Called at the top of schedule(); returns whether the guards are on."""
        on = self.active()
        self._on = on
        if self.headroom_frac:
            kv_cache_manager.watermark_blocks = (
                max(self.headroom_blocks, self.base_watermark_blocks)
                if on
                else self.base_watermark_blocks
            )
            kv_cache_manager.k31_watermark_skip_zero = on
        return on

    def count(self, key: str, n: int = 1) -> None:
        d = self.c.setdefault("on" if self._on else "off", {})
        d[key] = d.get(key, 0) + n

    def fetch_held_blocks(self, requests) -> int:
        """Blocks held by async KV loads still in WAITING_FOR_REMOTE_KVS."""
        total = 0
        stale = []
        for rid, n in self.fetch_blocks.items():
            r = requests.get(rid)
            if r is None or r.status.name != "WAITING_FOR_REMOTE_KVS":
                stale.append(rid)
            else:
                total += n
        for rid in stale:
            del self.fetch_blocks[rid]
        return total

    def admits_fetch(self, requests) -> bool:
        if not (self._on and self.fetch_max_blocks):
            return True
        ok = self.fetch_held_blocks(requests) < self.fetch_max_blocks
        if not ok:
            self.count("fetch_capped")
        return ok

    def would_log(self) -> bool:
        return time.monotonic() - self._last_log >= self.log_s

    def maybe_log(self, free_blocks: int, num_running: int, num_fetch: int) -> None:
        if not self.enabled or not self.would_log():
            return
        self._last_log = time.monotonic()
        logger.info(
            "k31 admission [%s]: %s | free %d/%d running %d fetching %d",
            "on" if self._on else "off",
            " ".join(
                f"{mode}:{','.join(f'{k}={v}' for k, v in sorted(d.items()))}"
                for mode, d in sorted(self.c.items())
            ) or "-",
            free_blocks, self.num_blocks, num_running, num_fetch,
        )
        self.c = {}
