# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Short-prefill-first also reorders async_kv_waiting (CPU only).

With the Mooncake store's start_loads_when_full, new requests wait in
async_kv_waiting; the short-first policy must reorder that queue's head window
like `waiting` (the reference tree keeps those arrivals in `waiting` and reorders them).
"""

import time

from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.sched.short_prefill_first import MAX_WAIT_S, ShortPrefillFirst
from vllm.v1.request import RequestStatus


class _Req:
    def __init__(self, rid: str, num_tokens: int, computed: int = 0):
        self.request_id = rid
        self.num_tokens = num_tokens
        self.num_prompt_tokens = num_tokens
        self.num_computed_tokens = computed
        self.status = RequestStatus.WAITING
        self.arrival_time = time.time()


class _KV:
    @staticmethod
    def get_num_cached_tokens(request) -> int:
        return 0


class _Sched:
    def __init__(self):
        self.running = []
        self.kv_holding_waiting = FCFSRequestQueue()
        self.waiting = FCFSRequestQueue()
        self.async_kv_waiting = FCFSRequestQueue()
        self.policy = SchedulingPolicy.FCFS
        self.kv_cache_manager = _KV()
        self.connector = None


def _ids(queue):
    return [r.request_id for r in queue]


def test_async_kv_waiting_head_is_reordered():
    sched = _Sched()
    for rid, n in [("long1", 50_000), ("short1", 500), ("long2", 40_000)]:
        sched.async_kv_waiting.add_request(_Req(rid, n))
    blocked = _Req("partial", 100, computed=10)
    sched.async_kv_waiting.add_request(blocked)
    sched.async_kv_waiting.add_request(_Req("short2", 200))
    spf = ShortPrefillFirst(short_tokens=8192, reserve_fraction=0.25)
    reserve = spf.prepare_step(sched, token_budget=8192)
    # Shorts first (by uncached tokens), longs keep their order, the partially
    # computed request keeps its slot.
    assert _ids(sched.async_kv_waiting) == [
        "short2",
        "short1",
        "long1",
        "partial",
        "long2",
    ]
    # Without count_async_loads the async queue is reordered but not reserved.
    assert reserve == 0
    spf_async = ShortPrefillFirst(8192, 0.25, count_async_loads=True)
    assert spf_async.prepare_step(sched, token_budget=8192) == 700


def test_head_rank_prefers_short_head_across_queues():
    sched = _Sched()
    spf = ShortPrefillFirst(short_tokens=8192, reserve_fraction=0.25)
    long_head, short_head = _Req("long", 50_000), _Req("short", 100)
    assert spf.head_rank(sched, short_head) < spf.head_rank(sched, long_head)
    assert spf.head_rank(sched, _Req("p", 100, computed=5)) == 3


def test_aged_short_goes_ahead_of_shorter_arrivals():
    """The age bound covers short requests too: one that has waited MAX_WAIT_S
    is not passed by newer, shorter ones, and its tokens stay reserved."""
    sched = _Sched()
    aged_long, aged_short = _Req("aged_long", 50_000), _Req("aged_short", 900)
    for req in (aged_short, aged_long):
        req.arrival_time -= MAX_WAIT_S + 1
    waited = _Req("waited", 800)
    waited.arrival_time -= MAX_WAIT_S / 2
    for req in (waited, _Req("new1", 500), aged_long, aged_short, _Req("new2", 200)):
        sched.waiting.add_request(req)
    spf = ShortPrefillFirst(short_tokens=8192, reserve_fraction=0.5)
    reserve = spf.prepare_step(sched, token_budget=8192)
    # Aged requests keep queue order; a younger short is still by length.
    assert _ids(sched.waiting) == ["aged_long", "aged_short", "new2", "new1", "waited"]
    assert reserve == 900 + 800 + 500 + 200
    assert spf.head_rank(sched, aged_short) == 0
    # A newly arriving shorter request does not pass the aged ones either.
    sched.waiting.add_request(_Req("new3", 10))
    spf.prepare_step(sched, token_budget=8192)
    assert _ids(sched.waiting)[:3] == ["aged_long", "aged_short", "new3"]


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, fmt, *args):
        self.lines.append(fmt % args)


def test_stat_line_and_boot_text(monkeypatch):
    """Observability: the boot line's config text and the paced
    'k31 short-first on:steps=..' stat line (counters only)."""
    monkeypatch.setenv("VLLM_K31_PF_LOG_S", "0.000001")
    sched = _Sched()
    for rid, n in [("long1", 50_000), ("short1", 500), ("short2", 200)]:
        sched.waiting.add_request(_Req(rid, n))
    spf = ShortPrefillFirst(8192, 0.25, count_async_loads=True)
    assert spf.describe() == (
        "ShortFirstConfig(short_tokens=8192, reserve_frac=0.25, age_s=120.0, "
        "window=64), count_async_loads=True"
    )
    reserve = spf.prepare_step(sched, token_budget=8192)
    assert reserve == 700
    log = _Log()
    time.sleep(0.001)
    spf.record_step(reserve, 1, log)
    # 3 slots: [long1, short1, short2] -> [short2, short1, long1]: 2 moved.
    assert log.lines == ["k31 short-first on:steps=1,reserve_tok=700,reordered=2,cut=1"]
    # Counters reset after each line; off (log_s 0) logs nothing.
    spf.log_s = 0
    spf.record_step(0, 0, log)
    assert len(log.lines) == 1
