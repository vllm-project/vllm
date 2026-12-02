# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill KV wedge: requests holding loaded KV while nothing runs
(SchedulerConfig.prefill_admission_invariant / kv_holding_liveness).

Kimi K3.1 P/D, EP32 C2048 prefill: a prefill rank froze with running
0, its pool held by remote loads (WAITING_FOR_REMOTE_KVS) and loaded WAITING
requests, 2 blocks free. Three defects, each reproduced here on a small CPU-only pool:

1. A load admission reserved the other in-flight prefills' remainders but not
   its own, so the newest load could never finish (admission invariant).
2. The waiting pass ended at the first KV-holding request that could not
   allocate, so loaded requests behind it (which fit) were never run and remote
   loads behind it were never checked for completion.
3. Waiting requests are never preempted: when the reservations undercount (as
   for hybrid groups) and nothing runs, nothing frees blocks.

Every test drives the scheduler until all requests finish (prefill-only,
max_tokens 1) and fails on a wedge. On a single full-attention group the
reservations are exact, so the tests model the served undercount (hybrid /
slot groups sharing the parent pool take blocks the per-request count does not
see) by taking free blocks out of the pool after admission (_steal).
"""

import pytest

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request, RequestStatus

from ..kv_connector.unit.utils import create_model_runner_output
from .utils import EOS_TOKEN_ID, create_scheduler, mock_kv

pytestmark = pytest.mark.cpu_test

BS = 16
MAX_STEPS = 40


def _req(rid: str, num_tokens: int, token: int, priority: int = 0, t: float = 0.0):
    init_none_hash(sha256)
    sp = SamplingParams(max_tokens=1)
    sp.update_from_generation_config({}, EOS_TOKEN_ID)
    return Request(
        request_id=rid,
        prompt_token_ids=[token] * num_tokens,
        sampling_params=sp,
        pooling_params=None,
        arrival_time=t,
        priority=priority,
        block_hasher=get_request_block_hasher(BS, sha256),
    )


def _scheduler(num_blocks: int, matched: dict[str, int], **kw):
    """Scheduler with an async connector whose hit is per request."""
    sched = create_scheduler(
        block_size=BS,
        num_blocks=num_blocks,
        max_num_seqs=16,
        max_num_batched_tokens=1024,
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=True),
        **kw,
    )

    def lookup(request, num_computed_tokens):
        ext = max(matched.get(request.request_id, 0) - num_computed_tokens, 0)
        return ext, ext > 0

    sched.connector.get_num_new_matched_tokens = lookup
    return sched


def _step(sched, loads_done: bool = True):
    """One engine step. Remote loads in flight at the step's start finish with
    its output (a healthy transfer)."""
    out = sched.schedule()
    done = {
        r.request_id
        for r in sched.requests.values()
        if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        and r.request_id not in sched.finished_recving_kv_req_ids
    }
    ran = [sched.requests[rid] for rid in out.num_scheduled_tokens]
    sched.update_from_output(
        out,
        create_model_runner_output(ran, finished_recving=done if loads_done else None),
    )
    return out


def _drain(sched, reqs, add_later=()):
    """Run until every request finished; return steps used. Raises on a wedge
    (no request scheduled for 5 steps in a row with work left)."""
    pending = list(add_later)
    idle = 0
    for step in range(MAX_STEPS):
        if all(r.is_finished() for r in reqs) and not pending:
            return step
        out = _step(sched)
        while pending and pending[0][0] <= step:
            sched.add_request(pending.pop(0)[1])
        idle = 0 if out.total_num_scheduled_tokens else idle + 1
        if idle >= 5 and not pending:
            states = {
                r.request_id: (r.status.name, r.num_computed_tokens) for r in reqs
            }
            free = sched.kv_cache_manager.block_pool.get_num_free_blocks()
            raise AssertionError(f"wedged: running 0, free {free}, {states}")
    raise AssertionError("did not finish")


def _set_fix(sched, invariant: bool, liveness: bool):
    # The scheduler's copies of prefill_admission_invariant / kv_holding_liveness.
    sched._admit_invariant = invariant
    sched._kv_liveness = liveness


def _steal(sched, n: int):
    """Take n free blocks out of the pool (held outside any request): the
    blocks other KV groups use beyond what the reservations counted."""
    pool = sched.kv_cache_manager.block_pool
    assert pool.get_num_free_blocks() >= n
    return pool.get_new_blocks(n)


def _blocked_head_case(liveness: bool):
    """B (higher priority) and S1, S2 start remote loads in one step; then 3
    blocks go to other groups. When the loads land, B's remainder (4) does not
    fit in the 3 free blocks; S1, S2 (1 each) do. Without the fix the pass ends
    at B: S1, S2 are never promoted or run and nothing frees blocks (wedge)."""
    # 16 usable blocks (one is the null block).
    matched = {"b": 2 * BS, "s1": 4 * BS, "s2": 4 * BS}
    sched = _scheduler(17, matched, scheduling_policy="priority")
    _set_fix(sched, invariant=True, liveness=liveness)
    b = _req("b", 6 * BS, 3, priority=0, t=0.0)
    s1 = _req("s1", 5 * BS, 1, priority=1, t=1.0)
    s2 = _req("s2", 5 * BS, 2, priority=1, t=2.0)
    for r in (b, s1, s2):
        sched.add_request(r)
    _step(sched, loads_done=False)  # all three loads start
    for r in (b, s1, s2):
        assert r.status == RequestStatus.WAITING_FOR_REMOTE_KVS, r.request_id
    assert sched.kv_cache_manager.block_pool.get_num_free_blocks() == 6
    _steal(sched, 3)
    return sched, [b, s1, s2]


def test_blocked_head_does_not_hide_loaded_requests():
    """Wedges without the fix. With the liveness fix S1, S2 run past B, finish,
    and free the blocks B needs."""
    sched, reqs = _blocked_head_case(liveness=True)
    _drain(sched, reqs)
    assert sched.num_liveness_released_reqs == 0


def test_remote_loads_behind_blocked_head_are_promoted():
    """Every remote load behind a blocked KV-holding head is checked for
    completion and run in the same pass (without the fix, none is reached)."""
    sched, reqs = _blocked_head_case(liveness=True)
    b, s1, s2 = reqs
    _step(sched)  # the loads land with this step's output
    out = _step(sched)  # B is the head and cannot allocate
    assert b.request_id not in out.num_scheduled_tokens
    for r in (s1, s2):
        assert r.status != RequestStatus.WAITING_FOR_REMOTE_KVS, r.request_id
        assert r.request_id in out.num_scheduled_tokens, r.request_id
    _drain(sched, reqs)


def test_blocked_head_liveness_off_wedges():
    """Control: the same case with the liveness fix off wedges."""
    sched, reqs = _blocked_head_case(liveness=False)
    with pytest.raises(AssertionError, match="wedged"):
        _drain(sched, reqs)


def _own_remainder_case(invariant: bool):
    """S1's load is in flight (remainder 2). B (higher priority, 8 blocks, 4
    to load) arrives. Without the invariant, B's full sequence is checked against
    all 8 free blocks (S1's remainder ignored) and B is admitted: B and S1
    need 6 blocks with 4 free. One block then goes to other groups; B, first in
    priority order, needs 4 with 3 free, and the pass ends there (wedge). The
    invariant refuses B until S1 has finished: free - S1's remainder = 6 < 8."""
    matched = {"s1": 8 * BS, "b": 4 * BS}
    sched = _scheduler(17, matched, scheduling_policy="priority")
    _set_fix(sched, invariant=invariant, liveness=False)
    s1 = _req("s1", 10 * BS, 1, priority=1, t=0.0)
    b = _req("b", 8 * BS, 2, priority=0, t=1.0)
    sched.add_request(s1)
    _step(sched, loads_done=False)  # S1 load starts
    assert s1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    sched.add_request(b)
    _step(sched, loads_done=False)  # B admitted (no fix) or held back (invariant)
    _steal(sched, 1)
    return sched, [s1, b]


def test_admission_invariant_reserves_own_remainder():
    """Without the invariant B is admitted beside S1's remainder (wedge)."""
    sched, reqs = _own_remainder_case(invariant=True)
    s1, b = reqs
    assert b.status == RequestStatus.WAITING
    assert b.num_computed_tokens == 0
    assert b not in sched._inflight_prefills
    _drain(sched, reqs)


def test_admission_invariant_off_wedges():
    """Control: with both fixes off, B is admitted and the pool wedges."""
    sched, reqs = _own_remainder_case(invariant=False)
    s1, b = reqs
    assert b.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    with pytest.raises(AssertionError, match="wedged"):
        _drain(sched, reqs)


def _undercount_case(liveness: bool):
    """L1, L2 load (remainder 2 each, both admitted under the invariant); then
    7 blocks go to other groups: 1 free, neither remainder fits, nothing runs.
    Skipping alone cannot help; only a release frees blocks."""
    matched = {"l1": 4 * BS, "l2": 4 * BS}
    sched = _scheduler(17, matched)
    _set_fix(sched, invariant=True, liveness=liveness)
    l1 = _req("l1", 6 * BS, 1, t=0.0)
    l2 = _req("l2", 6 * BS, 2, t=1.0)
    sched.add_request(l1)
    sched.add_request(l2)
    _step(sched, loads_done=False)
    assert l1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert l2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert sched.kv_cache_manager.block_pool.get_num_free_blocks() == 8
    _steal(sched, 7)
    return sched, [l1, l2]


def test_liveness_releases_loaded_waiting_when_nothing_runs():
    """Wedges without the fix. The fix releases the newest loaded request's
    blocks to the prefix cache; L1 runs, then L2 re-hits its cached prefix."""
    sched, reqs = _undercount_case(liveness=True)
    l1, l2 = reqs
    _drain(sched, reqs)
    assert sched.num_liveness_released_reqs >= 1
    assert sched.num_liveness_released_blocks >= 1
    # The released request was the newest one.
    assert l1.num_preemptions == 0


def test_liveness_off_reproduces_wedge():
    """Control: the same undercount with the liveness fix off wedges."""
    sched, reqs = _undercount_case(liveness=False)
    with pytest.raises(AssertionError, match="wedged"):
        _drain(sched, reqs)
