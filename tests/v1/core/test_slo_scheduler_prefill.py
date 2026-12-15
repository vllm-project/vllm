# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SLO scheduler's prefill sizing (`_choose_prefill`) and prefill forcing
(`_scan_overdue`), on a linear step cost: FIXED_MS a prefill step plus
PER_TOKEN_MS a prompt token."""

import math
from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.slo_scheduler import (
    BORROW_STEPS,
    MAX_STALL_STEPS,
    PREFILL_FIXED_SHARE,
    SLOScheduler,
    efficient_chunk,
    largest_within,
)

FIXED_MS = 20.0
PER_TOKEN_MS = 0.011
BUDGET_MS = 10.0
CAP_MS = 1000.0


def chunk_ms(tokens: int) -> float:
    return FIXED_MS + PER_TOKEN_MS * tokens if tokens > 0 else 0.0


def tokens_for(ms: float) -> int:
    return math.floor((ms - FIXED_MS) / PER_TOKEN_MS)


FLOOR = math.ceil((chunk_ms(1) / PREFILL_FIXED_SHARE - FIXED_MS) / PER_TOKEN_MS)


def make_scheduler(credit_ms: float = 0.0) -> SLOScheduler:
    s = object.__new__(SLOScheduler)
    s.token_ceiling = 65536
    s.decode_tokens_per_req = 6
    s.step_budget_ms = BUDGET_MS
    s.credit_ms = credit_ms
    s._chunk_ms = lambda num_decodes, tokens, num_prefills=1: chunk_ms(tokens)
    s._credit_cap = lambda num_decodes: CAP_MS
    return s


def test_largest_within_and_efficient_chunk():
    assert largest_within(chunk_ms, 50_000, chunk_ms(50_000)) == 50_000
    assert largest_within(chunk_ms, 50_000, FIXED_MS - 1) == 0
    assert largest_within(chunk_ms, 50_000, chunk_ms(1234)) == 1234
    assert efficient_chunk(chunk_ms, 50_000) == FLOOR
    assert efficient_chunk(chunk_ms, 1000) == 1000


def test_no_decodes_runs_everything_unreserved():
    s = make_scheduler(credit_ms=-CAP_MS)
    assert s._choose_prefill(0, [30_000, 50_000], forced=False) == (2, 65536, 0.0)


def test_waits_until_the_credit_and_borrow_cover_the_efficient_chunk():
    borrow = BORROW_STEPS * BUDGET_MS
    s = make_scheduler(credit_ms=chunk_ms(FLOOR) - borrow - 1.0)
    assert s._choose_prefill(2, [50_000], forced=False) == (0, 0, 0.0)
    s.credit_ms = chunk_ms(FLOOR) - borrow
    reqs, tokens, reserved = s._choose_prefill(2, [50_000], forced=False)
    assert (reqs, tokens) == (1, FLOOR)
    assert reserved == pytest.approx(chunk_ms(FLOOR))


def test_saved_credit_sends_a_bigger_chunk_up_to_the_stall_cap():
    borrow = BORROW_STEPS * BUDGET_MS
    s = make_scheduler(credit_ms=chunk_ms(8000) - borrow)
    assert s._choose_prefill(2, [50_000], forced=False)[1] == 8000
    s.credit_ms = CAP_MS
    assert s._choose_prefill(2, [50_000], forced=False)[1] == tokens_for(
        MAX_STALL_STEPS * BUDGET_MS
    )


def test_forced_borrows_the_cap_but_does_not_trickle_at_its_limit():
    s = make_scheduler(credit_ms=-CAP_MS + chunk_ms(FLOOR) - 1.0)
    assert s._choose_prefill(2, [50_000], forced=True) == (0, 0, 0.0)
    s.credit_ms = 0.0
    assert s._choose_prefill(2, [50_000], forced=True)[1] == tokens_for(
        MAX_STALL_STEPS * BUDGET_MS
    )


def test_small_pending_runs_whole_once_affordable():
    borrow = BORROW_STEPS * BUDGET_MS
    s = make_scheduler(credit_ms=chunk_ms(500) - borrow)
    assert s._choose_prefill(2, [300, 200], forced=False)[:2] == (2, 500)
    s.credit_ms -= 1.0
    assert s._choose_prefill(2, [300, 200], forced=False) == (0, 0, 0.0)


def test_a_chunk_just_short_of_a_request_end_finishes_it():
    borrow = BORROW_STEPS * BUDGET_MS
    first = 2 * FLOOR
    short = first - FLOOR // 8
    s = make_scheduler(credit_ms=chunk_ms(short) - borrow)
    assert s._choose_prefill(2, [first, 40_000], forced=False)[:2] == (1, first)
    far = first - FLOOR // 2
    s.credit_ms = chunk_ms(far) - borrow
    assert s._choose_prefill(2, [first, 40_000], forced=False)[:2] == (1, far)


def _overdue_scheduler(projections: list[float]) -> tuple[SLOScheduler, list[bool]]:
    s = object.__new__(SLOScheduler)
    s.slo = SimpleNamespace(ttft_s=4.0)
    s.theta_s = 2.0
    requests = [SimpleNamespace(request_id=str(i)) for i in range(len(projections))]
    s._awaiting_first_token = lambda: iter(requests)
    s._projected_ttft_s = lambda request, wall: projections[int(request.request_id)]
    s.accounts = {r.request_id: SimpleNamespace(ttft_counted=False) for r in requests}
    counted: list[bool] = []
    s._count_ttft = counted.append
    return s, counted


def test_forces_prefill_only_for_requests_that_can_still_meet_ttft():
    s, counted = _overdue_scheduler([1.0, 9.0, 12.0])
    assert s._scan_overdue() is False
    assert counted == [True, True]
    assert s._scan_overdue() is False
    assert counted == [True, True]

    s, counted = _overdue_scheduler([1.0, 3.0, 12.0])
    assert s._scan_overdue() is True
    assert counted == [True]
