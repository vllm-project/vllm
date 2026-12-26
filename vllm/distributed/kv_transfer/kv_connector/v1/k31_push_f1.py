# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`VLLM_K31_PUSH_F1`: the P -> D NIXL push off the P engine cycle (opt-in).

Uses the step fence (`step_fence.py`). Push producer (P) only; scheduling only: the same bytes are
written into the same D blocks.

(a) Last-touch source fence. A finished request's WRITEs wait for the
    pre-forward event of the step AFTER the last step that scheduled the
    request on this worker. That covers all GPU work that can write its blocks
    (its last chunk, that step's post-sample drafter) with the same stream
    semantics as the step fence. The step fence instead takes the pre-forward
    event of the step that DELIVERS the finished blocks, which also waits for
    the Q-1 unrelated batches in flight (Q = max_concurrent_batches): ~3-4 P
    stage periods on the last PP stage. The F1 event is never later than the
    step-fence event and falls back to it when unknown. Prefill-only requests
    that `push_early_announce` (default on under PP) already announces on
    the step after their last chunk get the same event either way.
(b) Writer-side completion probe. NIXL's UCX backend sends a WRITE's completion
    notif to D only from check_xfer_state once the WRITE is done, and only the
    main thread's per-step poll called it. The push writer now probes F1 WRITEs
    every ~1 ms (under `_sending_transfers_lock`, which the main thread's poll
    holds, so no handle is checked by two threads at once). Release, stats and
    finished_sending stay on the main thread.
With F1 on, the writer also holds a not-yet-done source fence without blocking
(re-checked every ~1 ms), so one request's fence cannot delay another's push.

Values: "0" (default: off) | "1" (every push) | "ab:<s>" (on in even windows
of <s> s of the P scheduler's wall clock) | "split:<n>" (on for
crc32(P request id) % n == 0). `VLLM_K31_PUSH_F1_SLACK=<k>` (default 0): use
the event k steps later than (a) picks. `VLLM_K31_PUSH_F1_PROBE=0`: drop (b).
"""

import collections
import os
import time
import zlib
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1 import step_fence
from vllm.logger import init_logger

logger = init_logger(__name__)


def _parse() -> tuple[str, float]:
    v = (os.environ.get("VLLM_K31_PUSH_F1", "0") or "0").strip().lower()
    if v in ("0", "off", "false"):
        return "off", 0.0
    if v.startswith("ab:"):
        return "ab", float(v[3:])
    if v.startswith("split:"):
        return "split", float(max(1, int(v[6:])))
    return "on", 0.0


MODE, ARG = _parse()
ENABLED = MODE != "off"
SLACK = max(0, int(os.environ.get("VLLM_K31_PUSH_F1_SLACK", "0") or 0))
PROBE = os.environ.get("VLLM_K31_PUSH_F1_PROBE", "1").strip() != "0"

_EVENTS_KEEP = 64  # pre-forward events kept per worker (Q is 4-5)
_LAST_KEEP_STEPS = 4096  # forget a request's last step after this many steps

_seq = 0
_events: "collections.OrderedDict[int, Any]" = collections.OrderedDict()
_last: "collections.OrderedDict[str, int]" = collections.OrderedDict()
STATS: dict[str, float] = {}


def stat(key: str, inc: float = 1) -> None:
    STATS[key] = STATS.get(key, 0) + inc


def f1_on(req_id: str, now: float | None = None) -> bool:
    """Scheduler side: whether this finished request's push takes the F1 path
    (decided on the scheduler's clock so every PP stage takes the same arm)."""
    if MODE == "on":
        return True
    if MODE == "ab":
        return int((time.time() if now is None else now) // ARG) % 2 == 0
    if MODE == "split":
        return zlib.crc32(str(req_id).encode()) % int(ARG) == 0
    return False


def note_step(req_ids) -> None:
    """Worker main thread, pre_forward, right after the step fence is recorded:
    keep this step's pre-forward event and, for each request it schedules,
    that this is its latest step."""
    global _seq
    if not ENABLED:
        return
    event = step_fence.current_event()
    if event is None:
        return
    _seq += 1
    _events[_seq] = event
    while len(_events) > _EVENTS_KEEP:
        _events.popitem(last=False)
    for req_id in req_ids:
        _last[req_id] = _seq
        _last.move_to_end(req_id)
    limit = _seq - _LAST_KEEP_STEPS
    while _last:
        req_id, seq = next(iter(_last.items()))
        if seq >= limit:
            break
        _last.popitem(last=False)


def src_fence_event(req_id: str, f1: bool) -> Any:
    """Worker main thread: the source fence of a request whose finished blocks
    this step delivered. F1: the pre-forward event of the step after its last
    scheduled step (when still kept); otherwise the step fence's own event."""
    seq = _last.pop(req_id, None)
    if f1:
        event = _events.get(seq + 1 + SLACK) if seq is not None else None
        if event is not None:
            stat("f1_fence")
            return event
        stat("f1_fallback")
    return step_fence.current_event()


def log_boot(role: str) -> None:
    if ENABLED:
        logger.info(
            "VLLM_K31_PUSH_F1: push off the P cycle (%s): mode=%s arg=%s "
            "slack=%d writer probe=%s step fence=%s",
            role,
            MODE,
            ARG,
            SLACK,
            PROBE,
            step_fence.enabled(),
        )


def maybe_log_stats(n_done: int) -> None:
    if not n_done:
        return
    stat("f1_probe_done", n_done)
    if STATS["f1_probe_done"] % 2000 < n_done:
        logger.info(
            "K31 F1 push: %s",
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in STATS.items()},
        )
