# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefetch job a tiering manager runs for a hint."""

from tests.v1.kv_offload.tiering.test_tiering_offloading import (
    _make_hint_tiering,
    to_keys,
)
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.base import JobResult

RETRY_STEP = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)


def finish_promotions(sec):
    """Let the fake tier materialize and finish every submitted promotion."""
    jobs = list(sec.submitted_loads)
    sec.submitted_loads.clear()
    for job in jobs:
        assert job.materialize()
        sec.finished_jobs.append(JobResult(job_id=job.job_id, success=True))
    return jobs


def promoted_keys(jobs):
    return {key for job in jobs for key in job.keys}


def test_prefetch_waits_out_a_retry_then_promotes_and_closes():
    mgr, sec = _make_hint_tiering(2)
    keys = to_keys([1, 2])
    sec.lookup_result = LookupResult.RETRY

    mgr.prefetch(keys, [16, 32])
    mgr.on_schedule_end(RETRY_STEP)

    # The tier has not answered yet: nothing is committed and the job waits.
    assert sec.submitted_loads == []
    assert list(mgr._prefetch_jobs) == ["kv-prefetch-1"]
    assert mgr.has_pending_work()

    sec.lookup_result = LookupResult.HIT
    mgr.on_schedule_end(RETRY_STEP)
    jobs = finish_promotions(sec)
    assert promoted_keys(jobs) == set(keys)
    assert mgr.has_pending_work()

    mgr.on_schedule_end(RETRY_STEP)

    assert mgr._prefetch_jobs == {}
    assert not mgr.has_pending_work()
    assert "kv-prefetch-1" not in mgr._req_state
    # What the hint warmed is now part of the primary tier for any request.
    ctx = ReqContext("next")
    mgr.on_new_request(ctx)
    assert [mgr.lookup(key, ctx) for key in keys] == [LookupResult.HIT] * 2


def test_prefetch_promotes_a_windowed_group_with_the_full_attention_group():
    mgr, sec = _make_hint_tiering(6)
    full = [make_offload_key(bytes([i]), 0) for i in range(4)]
    windowed = [make_offload_key(bytes([i]), 1) for i in (2, 3)]
    sec.lookup_result = LookupResult.HIT

    # Group 0 (full attention) names positions 8, 16, 24, 32; group 1
    # (sliding window) names only the last two chunks it loads, 16 and 32.
    mgr.prefetch(full + windowed, [8, 16, 24, 32, 16, 32])
    mgr.on_schedule_end(RETRY_STEP)

    jobs = finish_promotions(sec)
    assert promoted_keys(jobs) == set(full + windowed)
    mgr.on_schedule_end(RETRY_STEP)
    assert mgr._prefetch_jobs == {}
    assert not mgr.has_pending_work()


def test_prefetch_declines_the_whole_hint_when_a_chunk_is_gone():
    mgr, sec = _make_hint_tiering(6)
    full = [make_offload_key(bytes([i]), 0) for i in range(4)]
    windowed = [make_offload_key(bytes([i]), 1) for i in (2, 3)]
    sec.lookup = lambda key, ctx: (
        LookupResult.MISS if key == windowed[1] else LookupResult.HIT
    )

    mgr.prefetch(full + windowed, [8, 16, 24, 32, 16, 32])
    mgr.on_schedule_end(RETRY_STEP)

    # The hint names the keys one load to its end reads: a shorter prefix
    # would need window chunks the hint never named.
    assert sec.submitted_loads == []
    assert mgr._prefetch_jobs == {}
    assert not mgr.has_pending_work()


def test_prefetch_closes_when_no_chunk_is_servable():
    mgr, sec = _make_hint_tiering(2)

    mgr.prefetch(to_keys([1, 2]), [16, 32])
    mgr.on_schedule_end(RETRY_STEP)

    assert mgr._prefetch_jobs == {}
    assert "kv-prefetch-1" not in mgr._req_state
    assert sec.submitted_loads == []
    assert not mgr.has_pending_work()


def test_prefetch_closes_when_a_promotion_finishes_without_its_key():
    mgr, sec = _make_hint_tiering(2)
    keys = to_keys([1, 2])
    sec.lookup_result = LookupResult.HIT

    mgr.prefetch(keys, [16, 32])
    mgr.on_schedule_end(RETRY_STEP)
    jobs = list(sec.submitted_loads)
    sec.submitted_loads.clear()
    for job in jobs:
        assert job.materialize()
        sec.finished_jobs.append(JobResult(job_id=job.job_id, success=False))

    mgr.on_schedule_end(RETRY_STEP)

    # The chunks are still on the secondary tier; the hint gives up instead
    # of re-promoting the same prefix on every step.
    assert sec.lookup_result is LookupResult.HIT
    assert mgr._prefetch_jobs == {}
    assert not mgr.has_pending_work()


def test_reset_cache_closes_an_open_prefetch_job():
    mgr, sec = _make_hint_tiering(2)
    sec.lookup_result = LookupResult.RETRY

    mgr.prefetch(to_keys([1, 2]), [16, 32])
    mgr.on_schedule_end(RETRY_STEP)
    assert mgr._prefetch_jobs

    mgr.reset_cache()

    assert mgr._prefetch_jobs == {}
    assert "kv-prefetch-1" not in mgr._req_state
    assert not mgr.has_pending_work()
