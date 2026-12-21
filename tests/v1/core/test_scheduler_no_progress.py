# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""No-progress preemption: a rank whose partially prefilled prompts all get
0-token chunks with the KV pool nearly full preempts its newest partial prefill
after Scheduler.NO_PROGRESS_PREEMPT_S, instead of scheduling nothing for good."""

from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler


def _partial_prefills(monkeypatch, usage):
    s = create_scheduler(
        model="facebook/opt-125m", max_num_batched_tokens=256, max_model_len=4096
    )
    for r in create_requests(num_requests=2, num_tokens=2048, max_tokens=1):
        s.add_request(r)
    out = s.schedule()
    assert sum(out.num_scheduled_tokens.values()) > 0
    monkeypatch.setattr(KVCacheManager, "usage", property(lambda self: usage))
    return s


def test_no_progress_preempts_newest_partial_prefill(monkeypatch):
    s = _partial_prefills(monkeypatch, 0.95)
    stuck = [
        r
        for r in s.running
        if 0 < r.num_computed_tokens < r.num_prompt_tokens
    ]
    if not stuck:  # computed tokens advance in schedule(); keep the test robust
        for r in s.running:
            r.num_computed_tokens = 128
        stuck = list(s.running)
    n_run = len(s.running)
    pre = []
    s._no_progress_preempt(100.0, pre)  # starts the clock
    assert pre == [] and len(s.running) == n_run
    s._no_progress_preempt(100.0 + s.NO_PROGRESS_PREEMPT_S / 2, pre)
    assert pre == []
    s._no_progress_preempt(100.0 + s.NO_PROGRESS_PREEMPT_S + 0.1, pre)
    assert len(pre) == 1 and pre[0] is stuck[-1]
    assert pre[0].status == RequestStatus.PREEMPTED and pre[0].num_computed_tokens == 0
    assert len(s.running) == n_run - 1


def test_no_progress_needs_a_full_pool(monkeypatch):
    s = _partial_prefills(monkeypatch, 0.5)
    for r in s.running:
        r.num_computed_tokens = 128
    pre = []
    s._no_progress_preempt(0.0, pre)
    s._no_progress_preempt(10.0, pre)
    assert pre == []
