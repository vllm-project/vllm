# SPDX-License-Identifier: Apache-2.0
"""opt-in KV admission guards (vllm/v1/core/sched/k31_admission.py)."""

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus


def _out(reqs, tok=1):
    return ModelRunnerOutput(
        req_ids=[r.request_id for r in reqs],
        sampled_token_ids=[[tok] for _ in reqs],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _two_full_requests(monkeypatch, grace):
    """10 usable blocks of 16 tokens; two 79-token prompts fill exactly 10 blocks, so
    both rows cross into a new block on their second decode step."""
    if grace:
        monkeypatch.setenv("VLLM_K31_PREEMPT_GRACE", str(grace))
    scheduler = create_scheduler(
        max_num_batched_tokens=200, block_size=16, num_blocks=11, enable_prefix_caching=False
    )
    reqs = create_requests(num_requests=2, num_tokens=79, block_size=16, max_tokens=64)
    for r in reqs:
        scheduler.add_request(r)
    out = scheduler.schedule()  # prefill both (5 blocks each, pool full)
    assert len(out.num_scheduled_tokens) == 2
    scheduler.update_from_output(out, _out(reqs))
    out = scheduler.schedule()  # first decode token: position 79 still in block 5
    scheduler.update_from_output(out, _out(reqs))
    return scheduler, reqs


def test_default_preempts(monkeypatch):
    monkeypatch.delenv("VLLM_K31_PREEMPT_GRACE", raising=False)
    scheduler, reqs = _two_full_requests(monkeypatch, 0)
    assert not scheduler._k31_adm.enabled
    scheduler.schedule()  # both need block 6: stock preempts the newest
    assert reqs[1].status == RequestStatus.PREEMPTED
    assert reqs[0].status == RequestStatus.RUNNING


@pytest.mark.parametrize("grace", [1, 3])
def test_grace_stalls_then_preempts(monkeypatch, grace):
    scheduler, reqs = _two_full_requests(monkeypatch, grace)
    assert scheduler._k31_adm.enabled and scheduler._k31_adm.grace == grace
    for step in range(grace):
        out = scheduler.schedule()
        # No preemption: both rows are skipped (no block), both keep their KV.
        assert all(r.status == RequestStatus.RUNNING for r in reqs), step
        assert out.total_num_scheduled_tokens == 0
        assert all(getattr(r, "_k31_stall", 0) == step + 1 for r in reqs)
        scheduler.update_from_output(out, _out([]))
    # Grace exhausted: the stock preemption makes room for the head row.
    out = scheduler.schedule()
    assert reqs[1].status == RequestStatus.PREEMPTED
    assert reqs[0].status == RequestStatus.RUNNING
    assert reqs[0].request_id in out.num_scheduled_tokens
    assert getattr(reqs[0], "_k31_stall", 0) == 0
    c = scheduler._k31_adm.c["on"]
    assert c["stall"] == 2 * grace and c["preempt_after_grace"] == 1


def test_grace_resolves_when_blocks_free(monkeypatch):
    scheduler, reqs = _two_full_requests(monkeypatch, 4)
    out = scheduler.schedule()  # both stalled
    assert out.total_num_scheduled_tokens == 0
    scheduler.update_from_output(out, _out([]))
    # reqs[1] finishes (e.g. client abort): its blocks free, reqs[0] resumes, no preemption.
    scheduler.finish_requests(reqs[1].request_id, RequestStatus.FINISHED_ABORTED)
    out = scheduler.schedule()
    assert reqs[0].request_id in out.num_scheduled_tokens
    assert reqs[0].status == RequestStatus.RUNNING and reqs[0].num_preemptions == 0
    assert scheduler._k31_adm.c["on"].get("stall_steps") == 1


def test_headroom_holds_admission(monkeypatch):
    monkeypatch.setenv("VLLM_K31_ADMIT_HEADROOM", "0.2")  # 2 of 11 blocks
    scheduler = create_scheduler(
        max_num_batched_tokens=400, block_size=16, num_blocks=11, enable_prefix_caching=False
    )
    a, b = create_requests(num_requests=2, num_tokens=64, block_size=16, max_tokens=8)
    scheduler.add_request(a)
    out = scheduler.schedule()  # 4 blocks (+lookahead), 6 free: admitted
    scheduler.update_from_output(out, _out([a]))
    scheduler.add_request(b)
    scheduler.schedule()
    # b needs 4-5 blocks; free ~5-6 < need + headroom 2 => held while a runs
    assert b.status == RequestStatus.WAITING
    assert scheduler.kv_cache_manager.watermark_blocks == 2


def test_unbounded_grace_breaks_deadlock(monkeypatch):
    # CG-FIX: VLLM_K31_PREEMPT_GRACE=inf stalls without bound while anything can progress; when two
    # consecutive steps schedule no running row (every row stalled: no block can ever free), it preempts.
    scheduler, reqs = _two_full_requests(monkeypatch, "inf")
    adm = scheduler._k31_adm
    assert adm.enabled and adm.unbounded and adm.grace >= 1 << 30
    for step in range(2):
        out = scheduler.schedule()
        assert out.total_num_scheduled_tokens == 0, step
        assert all(r.status == RequestStatus.RUNNING for r in reqs), step
        scheduler.update_from_output(out, _out([]))
    assert scheduler._k31_all_stalled_steps == 2
    out = scheduler.schedule()  # deadlock breaker: the stock victim (newest) makes room
    assert reqs[1].status == RequestStatus.PREEMPTED
    assert reqs[0].request_id in out.num_scheduled_tokens
    assert adm.c["on"]["deadlock_break"] == 1
    assert scheduler._k31_all_stalled_steps == 0


def test_unbounded_grace_never_preempts_when_blocks_free(monkeypatch):
    scheduler, reqs = _two_full_requests(monkeypatch, "inf")
    out = scheduler.schedule()  # both stalled once
    scheduler.update_from_output(out, _out([]))
    scheduler.finish_requests(reqs[1].request_id, RequestStatus.FINISHED_ABORTED)
    out = scheduler.schedule()
    assert reqs[0].request_id in out.num_scheduled_tokens and reqs[0].num_preemptions == 0
    assert "deadlock_break" not in scheduler._k31_adm.c.get("on", {})


@pytest.mark.parametrize("victim", ["", "min_ctx"])
def test_min_ctx_victim(monkeypatch, victim):
    # CG-FIX: VLLM_K31_PREEMPT_VICTIM=min_ctx preempts the request with the fewest computed tokens
    # (cheapest recompute) instead of the newest (stock running[-1]).
    monkeypatch.delenv("VLLM_K31_PREEMPT_GRACE", raising=False)
    if victim:
        monkeypatch.setenv("VLLM_K31_PREEMPT_VICTIM", victim)
    else:
        monkeypatch.delenv("VLLM_K31_PREEMPT_VICTIM", raising=False)
    # 8 usable blocks of 16: short (47 tok, 3 blocks) admitted first, long (79 tok, 5 blocks) second;
    # both cross into a new block on their second decode step with the pool full.
    scheduler = create_scheduler(
        max_num_batched_tokens=200, block_size=16, num_blocks=9, enable_prefix_caching=False
    )
    (short,) = create_requests(num_requests=1, num_tokens=47, block_size=16, max_tokens=64, req_ids=["short"])
    (long_,) = create_requests(num_requests=1, num_tokens=79, block_size=16, max_tokens=64, req_ids=["long"])
    for r in (short, long_):
        scheduler.add_request(r)
    out = scheduler.schedule()
    assert len(out.num_scheduled_tokens) == 2
    scheduler.update_from_output(out, _out([short, long_]))
    out = scheduler.schedule()
    scheduler.update_from_output(out, _out([short, long_]))
    out = scheduler.schedule()
    if victim:
        assert short.status == RequestStatus.PREEMPTED and long_.status == RequestStatus.RUNNING
        assert "long" in out.num_scheduled_tokens
    else:
        assert long_.status == RequestStatus.PREEMPTED and short.status == RequestStatus.RUNNING
        assert "short" in out.num_scheduled_tokens
