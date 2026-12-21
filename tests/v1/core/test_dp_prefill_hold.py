# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
import random
import time

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from tests.v1.kv_connector.unit.utils import MockKVConfig
from vllm.v1.core.sched import dp_prefill_hold as dph
from vllm.v1.core.sched.dp_prefill_hold import PrefillHoldPolicy, _Cost3D, _RankRow
from vllm.v1.engine.llm_engine import LLMEngine
from vllm.v1.executor import Executor
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test

T = 15.0
T_DEC = 0.025
RANKS = 8
# Extra ms of a mixed step: fixed F, slowest-rank a * M, total b * S.
TRUTH = (15.0, 12.0, 3.0)
ALONE_TRUTH = (20.0, 15.0, 0.0)


def _row(
    *,
    done: float = 0.0,
    step_time: float | None = None,
    period: float = 0.0,
    done_tokens: float = 0.0,
    work: float = 0.0,
    x: float = 0.0,
    decodes: float = 0.0,
    queued: float = 0.0,
) -> _RankRow:
    """A row of a rank that steps with others, unless `step_time` is given."""
    if step_time is None:
        step_time = period
    return _RankRow(done, step_time, period, done_tokens, work, x, decodes, queued)


def _extra_ms(tokens: list[int], truth: tuple[float, float, float] = TRUTH) -> float:
    f, a, b = truth
    return f + a * max(tokens) / 1e3 + b * sum(tokens) / 1e3


def _measure(
    hold: PrefillHoldPolicy,
    rng: random.Random,
    steps: int,
    max_work: int = RANKS,
    truth: tuple[float, float, float] = TRUTH,
) -> None:
    """Feed `steps` measured mixed steps with 1 to `max_work` ranks prefilling."""
    for _ in range(steps):
        n_work = rng.randint(1, max_work)
        tokens = [rng.randint(256, 8192) if r < n_work else 0 for r in range(RANKS)]
        period = T_DEC + _extra_ms(tokens, truth) / 1e3 * rng.uniform(0.99, 1.01)
        hold.update(
            [_row(done=1, period=period, done_tokens=t, decodes=16) for t in tokens]
        )


def _warm(
    hold: PrefillHoldPolicy,
    rng: random.Random,
    max_work: int = RANKS,
    truth: tuple[float, float, float] = TRUTH,
) -> None:
    decode_only = [_row(done=1, period=T_DEC, decodes=16)] * RANKS
    for _ in range(4):  # 1 skipped + 3 cold-start samples for median
        hold.update(decode_only)
    _measure(hold, rng, 100, max_work, truth)


def _policy(max_wait: float = T) -> PrefillHoldPolicy:
    return PrefillHoldPolicy(
        max_wait, ttft_weight=1.0, token_budget=8192, input_budget=8192
    )


def _alone_step(tokens: int, scale: float = 1.0) -> list[_RankRow]:
    """A measured mixed step of an engine that steps alone, where `M == S`."""
    period = T_DEC + scale * _extra_ms([tokens], ALONE_TRUTH) / 1e3
    return [_row(done=1, period=period, done_tokens=tokens, decodes=16)]


def _warm_alone(hold: PrefillHoldPolicy, rng: random.Random) -> None:
    """`_warm` for an engine that steps alone."""
    for _ in range(4):
        hold.update([_row(done=1, period=T_DEC, decodes=16)])
    for _ in range(100):
        hold.update(_alone_step(rng.randint(256, 8192), rng.uniform(0.99, 1.01)))


def _one_rank_queued(
    period: float = T_DEC, x: float = 2048, decodes: float = 16
) -> list[_RankRow]:
    """2K tokens queued on one rank, `decodes` decodes on every rank."""
    busy = _row(period=period, decodes=decodes, work=1, x=x, queued=1)
    return [busy] + [_row(period=period, decodes=decodes)] * (RANKS - 1)


def test_cold_start_median_and_stall_recovery():
    """Cold-start median drops an initial compile spike; a single stall is
    rejected, while `_MAX_STALL_REJECTS` consecutive high steps adapt to a true
    regime shift."""
    hold = _policy()
    # First sync skipped; next 3 samples include a 0.5s compile spike.
    hold.update([_row(done=1, period=0.02, decodes=16)] * RANKS)
    hold.update([_row(done=1, period=0.50, decodes=16)] * RANKS)
    assert hold._t_dec == pytest.approx(0.50)
    # Sample 2 takes min, immediately dropping the compile spike.
    hold.update([_row(done=1, period=T_DEC, decodes=16)] * RANKS)
    assert hold._t_dec == pytest.approx(T_DEC)
    hold.update([_row(done=1, period=T_DEC, decodes=16)] * RANKS)
    assert hold._t_dec == pytest.approx(T_DEC)
    assert hold._t_dec_warm

    _measure(hold, random.Random(0), 80)
    t_dec = hold._t_dec
    cost_before = (hold._cost.f, hold._cost.a, hold._cost.b)

    # Single pure-decode stall is rejected.
    hold.update([_row(done=1, period=10.0, decodes=16)] * RANKS)
    assert hold._t_dec == t_dec

    # Single mixed-step stall is rejected.
    tokens = [8192] * RANKS
    mixed = lambda p: [
        _row(done=1, period=p, done_tokens=t, decodes=16) for t in tokens
    ]
    hold.update(mixed(10.0))
    assert (hold._cost.f, hold._cost.a, hold._cost.b) == cost_before

    # Consecutive high decode steps indicate a real regime shift and recover.
    for _ in range(dph._MAX_STALL_REJECTS):
        hold.update([_row(done=1, period=0.20, decodes=16)] * RANKS)
    assert hold._t_dec == pytest.approx(0.20)

    # Consecutive high mixed steps also force-accept instead of locking out.
    w_before = hold._cost.w
    for _ in range(dph._MAX_STALL_REJECTS):
        hold.update(mixed(5.0))
    assert hold._cost.w != w_before


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_non_finite_row_fails_open(bad_val: float):
    """Any NaN or Inf in gathered rows immediately releases and skips learning."""
    hold = _policy()
    _warm(hold, random.Random(0))
    assert hold.update(_one_rank_queued()) == "wait"
    assert hold.hold

    t_dec = hold._t_dec
    bad_rows = _one_rank_queued()
    bad_rows[0] = bad_rows[0]._replace(period=bad_val)
    assert hold.update(bad_rows) == "invalid"
    assert not hold.hold
    assert hold._t_dec == t_dec


def test_fit_restarts_after_warmup_spikes():
    """A fit that began on compile spikes predicts far more than steps cost;
    `_MAX_STALL_REJECTS` steps in a row that much shorter restart it, fewer
    do not."""
    hold = _policy()
    for _ in range(4):
        hold.update([_row(done=1, period=T_DEC, decodes=16)])
    for tokens in (8192, 1024, 2048):
        hold.update(_alone_step(tokens, scale=50.0))
    rng = random.Random(0)
    truth = _extra_ms([4000], ALONE_TRUTH)
    for _ in range(dph._MAX_STALL_REJECTS - 1):
        hold.update(_alone_step(rng.randint(256, 8192)))
    assert hold._cost.predict_ms(4.0, 4.0) > 2.0 * truth
    for _ in range(20):
        hold.update(_alone_step(rng.randint(256, 8192)))
    assert hold._cost.predict_ms(4.0, 4.0) == pytest.approx(truth, rel=0.1)


def test_steady_state_collinearity_and_elastic_ep_reset():
    """Repeated full-budget batches preserve learned (F, a, b) ratios instead of
    collapsing; changing rank count (Elastic EP) resets the cost model."""
    hold = _policy()
    _warm(hold, random.Random(0))
    assert hold._cost.has_3d
    f0, a0, b0 = hold._cost.f, hold._cost.a, hold._cost.b
    assert f0 > 0 and a0 > 0 and b0 > 0

    # Feed 2500 identical full batches (collinear M = 8, S = 64) until the old
    # variation decays away and _solve_3x3 goes ill-conditioned; ratios hold.
    full = [8192] * RANKS
    period = T_DEC + _extra_ms(full) / 1e3
    for _ in range(2500):
        hold.update(
            [_row(done=1, period=period, done_tokens=t, decodes=16) for t in full]
        )
    assert hold._cost.f > 0 and hold._cost.a > 0 and hold._cost.b > 0
    assert hold._cost.a / hold._cost.f == pytest.approx(a0 / f0, rel=0.15)
    assert hold._cost.b / hold._cost.f == pytest.approx(b0 / f0, rel=0.15)
    # In this collinear steady state, a 2x step-time shift rescales uniformly.
    period_2x = T_DEC + 2.0 * _extra_ms(full) / 1e3
    for _ in range(500):
        hold.update(
            [_row(done=1, period=period_2x, done_tokens=t, decodes=16) for t in full]
        )
    assert hold._cost.a / hold._cost.f == pytest.approx(a0 / f0, rel=0.15)
    assert hold._cost.predict_ms(8.192, 8 * 8.192) == pytest.approx(
        2.0 * _extra_ms(full), rel=0.1
    )

    # Elastic EP resize: rank count changes from 8 to 4 -> reset model.
    assert hold.update([_row(period=T_DEC, decodes=16)] * 4) == "cold"
    assert hold._cost.w == 0.0 and hold._t_dec is None


def test_ski_rental_holds_then_releases_and_ignores_non_amortizable_b():
    """Online Ski-Rental holds while accumulated rent < 0.5 * D * waste_s, then
    releases; purely non-amortizable `b * S` cost does not justify holding."""
    hold = _policy()
    _warm(hold, random.Random(0))
    assert hold.update(_one_rank_queued()) == "wait"
    assert hold.hold

    # Accumulate rent until Ski-Rental releases via "cost".
    reason = ""
    for _ in range(200):
        reason = hold.update(_one_rank_queued())
        if reason != "wait":
            break
    assert reason == "cost"
    assert not hold.hold

    # High ttft_weight releases immediately.
    hold.ttft_weight = 1e4
    assert hold.update(_one_rank_queued()) == "cost"

    # Pure b * S hardware (F = 0, a = 0, b = 10 ms/ktok): zero amortizable waste.
    b_only = _policy()
    _warm(b_only, random.Random(0), truth=(0.0, 0.0, 10.0))
    assert b_only.update(_one_rank_queued()) == "cost"


def test_max_wait_bounds_each_hold():
    """A hold ends via deadline once it has lasted `T`; the next hold starts
    from zero."""
    hold = _policy(1.0)
    _warm(hold, random.Random(0))
    hold.ttft_weight = 1e-9
    assert hold.update(_one_rank_queued()) == "wait"
    assert hold.update(_one_rank_queued(period=0.5)) == "wait"
    assert hold.update(_one_rank_queued(period=0.46)) == "wait"
    assert hold.update(_one_rank_queued(period=0.04)) == "deadline"
    assert not hold.hold
    assert hold.update(_one_rank_queued(period=5.0)) == "wait"


def test_async_released_step_is_not_time_held():
    """With async scheduling a released prefill step runs after the next hold
    has started: its period is neither time held nor rent."""
    hold = _policy(1.0)
    _warm(hold, random.Random(0))
    hold.ttft_weight = 1e-9
    assert hold.update(_one_rank_queued()) == "wait"
    mixed = [
        r._replace(done=1.0, done_tokens=r.x) for r in _one_rank_queued(period=0.6)
    ]
    assert hold.update(mixed) == "wait"
    assert hold.update(mixed) == "wait"
    assert hold._rent == 0.0
    # Decode-only time under the hold counts.
    assert hold.update(_one_rank_queued(period=0.6)) == "wait"
    assert hold._rent > 0.0
    assert hold.update(_one_rank_queued(period=0.6)) == "deadline"


def test_idle_n_avail_and_no_local_decode_boundaries():
    """Covers idle hold, n_avail == 0/1, and no_local_decode piggyback."""
    hold = _policy()
    _warm(hold, random.Random(0))

    # All ranks blocked (work=1, x=0) -> "blocked".
    all_blocked = [_row(period=T_DEC, decodes=16, work=1, x=0)] * RANKS
    assert hold.update(all_blocked) == "blocked"

    # Idle hold when 0.5 * D * amort_s > ttft_weight * t_dec.
    idle = [_row(period=T_DEC, decodes=16)] * RANKS
    assert hold.update(idle) == "idle"
    assert hold.hold

    # n_avail == 1 with no work uses F only; high weight turns idle into nothing.
    hold.ttft_weight = 1e4
    assert hold.update(idle) == "nothing"
    assert not hold.hold

    # Any rank with decodes=0 and runnable prefill forces piggyback release.
    hold.ttft_weight = 1.0
    rows = [_row(period=T_DEC, decodes=0, work=1, x=2048, queued=1)] + [
        _row(period=T_DEC, decodes=16)
    ] * (RANKS - 1)
    assert hold.update(rows) == "no_local_decode"
    assert not hold.hold


def _finish_step(scheduler, output, finished_recving: set[str] | None = None) -> None:
    """Complete a step, sampling a token for every request done prefilling."""
    req_ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[
                [] if scheduler.requests[r].is_prefill_chunk else [0] for r in req_ids
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            kv_connector_output=KVConnectorOutput(finished_recving=finished_recving)
            if finished_recving
            else None,
        ),
    )


def _hold_scheduler(max_wait: float = T, **kwargs):
    """A scheduler with the hold enabled, and its hold."""
    scheduler = create_scheduler(
        enable_prefill_hold=True,
        prefill_hold_max_wait=max_wait,
        data_parallel_size=2,
        **kwargs,
    )
    hold = scheduler.prefill_hold
    assert hold is not None
    return scheduler, hold


def test_scheduler_updates_the_hold_without_dp():
    """Without DP the scheduler updates the hold from its own row before each
    step and applies the decision in that step."""
    scheduler = create_scheduler(enable_prefill_hold=True)
    hold = scheduler.prefill_hold
    assert hold is not None and hold.local
    _warm_alone(hold.policy, random.Random(0))

    dec, new = create_requests(num_requests=2, num_tokens=8, req_ids=["d", "n"])
    scheduler.add_request(dec)
    _finish_step(scheduler, scheduler.schedule())
    scheduler.add_request(new)
    # A negligible TTFT weight holds the new prefill behind the decode.
    hold.policy.ttft_weight = 1e-9
    output = scheduler.schedule()
    assert set(output.num_scheduled_tokens) == {"d"} and hold.hold
    _finish_step(scheduler, output)
    hold.policy.ttft_weight = 1e4
    output = scheduler.schedule()
    assert "n" in output.num_scheduled_tokens and not hold.hold


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_idle_gap_after_eos_is_not_timed_as_a_step(monkeypatch, async_scheduling):
    """After a request stops on EOS the engine idles until the next one arrives
    (with async scheduling, once the step still in flight returns). That gap is
    in no step's duration, so it does not become the decode step time."""
    scheduler = create_scheduler(
        enable_prefill_hold=True, async_scheduling=async_scheduling
    )
    hold = scheduler.prefill_hold
    assert hold is not None
    first, second = create_requests(
        num_requests=2, num_tokens=8, stop_token_ids=[7], req_ids=["a", "b"]
    )
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    def finish(output, token: int, at: float) -> None:
        now[0] = at
        scheduler.update_from_output(
            output, ModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[token]])
        )

    scheduler.add_request(first)
    prefill = scheduler.schedule()
    in_flight = [scheduler.schedule()] if async_scheduling else []
    finish(prefill, 0, at=0.05)
    in_flight.append(scheduler.schedule())
    # 20 ms decode steps: the first samples EOS, with another in flight if async.
    for i, output in enumerate(in_flight):
        finish(output, 7 if i == 0 else 0, at=0.07 + 0.02 * i)
    assert not scheduler.has_unfinished_requests()

    now[0] = 100.0
    scheduler.add_request(second)
    scheduler.schedule()
    assert hold.policy._t_dec == pytest.approx(0.02)


def test_zero_2d_fit_learns_a_cost_from_collinear_batches():
    """A 2D fit of samples clipped to zero has no ratio to keep, so identical
    batches that start to cost time still raise it (as `F`)."""
    cost = _Cost3D()
    for m_ktok in (1.0, 2.0, 3.0, 4.0):
        cost.update(m_ktok, m_ktok, 0.0)
    for _ in range(2500):
        cost.update(8.0, 8.0, 0.0)
    assert cost.has_2d and cost.predict_ms(8.0, 8.0) == 0.0
    for _ in range(500):
        cost.update(8.0, 8.0, 30.0)
    assert cost.predict_ms(8.0, 8.0) == pytest.approx(30.0, rel=0.1)


def test_single_rank_collinear_batches_keep_2d_fit():
    """On one engine (M == S) the fit is 2D (F + a * M); sustained full batches
    keep its ratio instead of folding a * M into F, or refitting F from the few
    tokens their sizes differ by."""
    hold = _policy()
    rng = random.Random(0)
    _warm_alone(hold, rng)
    f_true, a_true, _ = ALONE_TRUTH
    cost = hold._cost
    assert cost.has_2d and not cost.has_3d and cost.b == 0.0
    assert cost.f == pytest.approx(f_true, rel=0.1)
    assert cost.a == pytest.approx(a_true, rel=0.1)

    f0, a0 = cost.f, cost.a
    for _ in range(2500):
        # Running decodes take a varying few tokens of the budget.
        hold.update(_alone_step(8192 - rng.randint(0, 64), rng.gauss(1.0, 0.015)))
    assert cost.f > 0 and cost.a / cost.f == pytest.approx(a0 / f0, rel=0.15)


def test_single_rank_full_batches_from_start_still_fit():
    """An engine whose batches are full from its first step has no fit from
    wider sizes to keep, so it keeps fitting (F, a) from the few tokens their
    sizes differ by: it neither calls all of the cost F nor stays on the fit of
    its first, slower steps."""
    hold = _policy()
    for _ in range(4):
        hold.update([_row(done=1, period=T_DEC, decodes=16)])
    rng = random.Random(0)
    for _ in range(20):
        tokens = 8192 - rng.randint(0, 64)
        hold.update([_row(done=1, period=T_DEC + 0.2, done_tokens=tokens, decodes=16)])
    for _ in range(1500):
        hold.update(_alone_step(8192 - rng.randint(0, 64)))
    f_true, a_true, _ = ALONE_TRUTH
    assert hold._cost.f == pytest.approx(f_true, rel=0.1)
    assert hold._cost.a == pytest.approx(a_true, rel=0.1)


@pytest.mark.timeout(120, method="thread")
def test_rejects_dp_in_an_in_process_engine():
    """Nothing syncs the hold across DP ranks without `DPEngineCoreProc`. Past
    a missing check, init blocks in C++ waiting for the other DP rank, which only
    a thread timeout interrupts."""
    vllm_config = create_scheduler(
        enable_prefill_hold=True, data_parallel_size=2
    ).vllm_config
    with pytest.raises(ValueError, match="VLLM_ENABLE_V1_MULTIPROCESSING=1"):
        LLMEngine(vllm_config, executor_class=Executor, log_stats=False)


def test_rejects_pipeline_parallelism():
    """Overlapped pipeline stages break the hold's step-cost model."""
    with pytest.raises(ValueError, match="pipeline_parallel_size"):
        create_scheduler(
            enable_prefill_hold=True, data_parallel_size=2, pipeline_parallel_size=2
        )


def test_local_row_effective_budget_and_long_prefill_threshold():
    """Effective budget deducts running decodes, and `long_prefill_token_threshold`
    caps single-step `x`."""
    scheduler, hold = _hold_scheduler(
        10.0,
        max_num_batched_tokens=500,
        max_model_len=2048,
        long_prefill_token_threshold=200,
        enable_chunked_prefill=True,
    )
    (dec,) = create_requests(num_requests=1, num_tokens=16, req_ids=["d"])
    scheduler.add_request(dec)
    _finish_step(scheduler, scheduler.schedule())

    (req,) = create_requests(num_requests=1, num_tokens=1000, req_ids=["r"])
    scheduler.add_request(req)
    row = hold.local_row()
    # 1 running decode leaves budget=499, but long_prefill_token_threshold=200
    # caps single-step x to 200.
    assert row.decodes == 1
    assert row.x == 200
    assert row.queued == 1


@pytest.mark.parametrize("num_spec_tokens", [None, 3])
def test_full_prefix_hit_excluded(num_spec_tokens: int | None):
    """A full prefix hit leaves 1 token (never deferred): it is not reported as
    held prefill work, and the step that runs it during a hold is not a
    prefill step, which would keep the hold from timing out. Spec decode pads
    that token to `1 + num_spec_tokens`."""
    scheduler, hold = _hold_scheduler(
        num_blocks=40,
        block_size=16,
        max_model_len=512,
        enable_prefix_caching=True,
        num_speculative_tokens=num_spec_tokens,
    )
    # 33 tokens = 2 full 16-token blocks + 1 tail token -> 32 cached, 1 left.
    first, dup = create_requests(
        num_requests=2, num_tokens=33, req_ids=["r0", "r1"], same_prompt=True
    )
    scheduler.add_request(first)
    _finish_step(scheduler, scheduler.schedule())

    scheduler.add_request(dup)
    row = hold.local_row()
    assert row.work == 0 and row.queued == 0 and row.x == 0

    hold.hold = True
    output = scheduler.schedule()
    assert output.num_scheduled_tokens["r1"] == 1 + (num_spec_tokens or 0)
    _finish_step(scheduler, output)
    row = hold.local_row()
    assert row.done == 1 and row.done_tokens == 0


def test_finished_step_reports_prefill_chunks_only():
    """A finished step is reported once with its prefill tokens, decodes excluded."""
    scheduler, hold = _hold_scheduler(
        max_num_seqs=16, max_num_batched_tokens=50, enable_chunked_prefill=True
    )

    def done() -> tuple[float, float]:
        row = hold.local_row()
        return row.done, row.done_tokens

    (dec,) = create_requests(num_requests=1, num_tokens=4, req_ids=["dec0"])
    scheduler.add_request(dec)
    output = scheduler.schedule()
    assert done() == (0, 0)
    _finish_step(scheduler, output)
    assert done() == (1, 4)
    assert done() == (0, 0)

    (chunk,) = create_requests(num_requests=1, num_tokens=80, req_ids=["chk0"])
    scheduler.add_request(chunk)
    first = scheduler.schedule()
    n = first.num_scheduled_tokens["chk0"]
    _finish_step(scheduler, first)
    assert done() == (1, n)
    second = scheduler.schedule()
    m = second.num_scheduled_tokens["chk0"]
    assert "dec0" in second.num_scheduled_tokens
    _finish_step(scheduler, second)
    assert done() == (1, m)


def test_queue_scan_stops_at_kv_without_double_probe(monkeypatch):
    """Once a release stops for lack of KV blocks, the scan stops where KV runs
    out and probes the prefix cache at most once per waiting request."""
    scheduler, hold = _hold_scheduler(num_blocks=30, block_size=16, max_model_len=1024)
    (dec,) = create_requests(num_requests=1, num_tokens=200, req_ids=["d"])
    scheduler.add_request(dec)
    _finish_step(scheduler, scheduler.schedule())

    (big,) = create_requests(num_requests=1, num_tokens=300, req_ids=["b"])
    (small,) = create_requests(num_requests=1, num_tokens=16, req_ids=["s"])
    scheduler.add_request(big)
    scheduler.add_request(small)

    calls = 0
    orig_probe = scheduler.kv_cache_manager.get_num_cached_tokens

    def counted_probe(req):
        nonlocal calls
        calls += 1
        return orig_probe(req)

    monkeypatch.setattr(
        scheduler.kv_cache_manager, "get_num_cached_tokens", counted_probe
    )

    assert hold.local_row().queued == 2
    assert calls == 2

    output = scheduler.schedule()
    assert output.num_scheduled_tokens.keys() == {"d"}
    assert scheduler.prefill_kv_stopped
    row = hold.local_row()
    assert row.work == 1 and row.x == 0 and row.queued == 0
    # Cached hits were reused; no extra probe calls on KV-stopped scan.
    assert calls == 2

    scheduler.finish_requests(dec.request_id, RequestStatus.FINISHED_ABORTED)
    row = hold.local_row()
    assert row.x == 316 and row.queued == 2


def test_queue_scan_stops_at_free_slots():
    """Queue scan stops at free running slots."""
    scheduler, hold = _hold_scheduler(max_num_seqs=2)
    reqs = create_requests(num_requests=4, num_tokens=8)
    scheduler.add_request(reqs[0])
    _finish_step(scheduler, scheduler.schedule())
    for req in reqs[1:]:
        scheduler.add_request(req)
    row = hold.local_row()
    assert row.x == 8 and row.queued == 1

    _finish_step(scheduler, scheduler.schedule())
    row = hold.local_row()
    assert row.decodes == 2
    assert row.work == 1 and row.x == 0 and row.queued == 0


def test_queue_scan_inspects_a_bounded_head(monkeypatch):
    """Requests that cannot start count toward the scan bound, so a long
    blocked queue is not walked before every DP sync; a request behind the
    bound is not seen."""
    monkeypatch.setattr(dph, "_MAX_QUEUE_SCAN", 2)
    scheduler, hold = _hold_scheduler()
    dec, *blocked, ready = create_requests(num_requests=4, num_tokens=8)
    scheduler.add_request(dec)
    _finish_step(scheduler, scheduler.schedule())
    for req in blocked:
        req.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        scheduler.add_request(req)
    scheduler.add_request(ready)
    assert hold.local_row().work == 0

    scheduler.finish_requests(blocked[0].request_id, RequestStatus.FINISHED_ABORTED)
    row = hold.local_row()
    assert row.work == 1 and row.x == 8 and row.queued == 1


def test_finished_kv_load_is_queued_work():
    """A finished async KV load waits in `kv_holding_waiting` and counts as
    queued work; an in-progress load does not."""
    scheduler, hold = _hold_scheduler(
        use_kv_connector=MockKVConfig(matched_tokens=64, is_async=True)
    )
    dec, req = create_requests(num_requests=2, num_tokens=200, req_ids=["d", "r"])
    scheduler.add_request(dec)
    _finish_step(scheduler, scheduler.schedule(), finished_recving={"d"})
    _finish_step(scheduler, scheduler.schedule())

    scheduler.add_request(req)
    hold.hold = True
    output = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert hold.local_row().work == 0
    _finish_step(scheduler, output, finished_recving={"r"})
    for _ in range(2):
        row = hold.local_row()
        assert row.work == 1 and row.queued == 1
        assert row.x == 200 - 64
        output = scheduler.schedule()
        assert set(output.num_scheduled_tokens) == {"d"}
        _finish_step(scheduler, output)

    hold.hold = False
    assert scheduler.schedule().num_scheduled_tokens["r"] == 200 - 64


def test_paused_streaming_and_stale_output_not_work():
    """A paused streaming session or a request with pending stale output is
    not startable prefill work."""
    scheduler, hold = _hold_scheduler()
    dec, session = create_requests(
        num_requests=2, num_tokens=8, stop_token_ids=[7], req_ids=["d", "s"]
    )
    session.resumable = True
    scheduler.add_request(dec)
    scheduler.add_request(session)
    scheduler.update_from_output(
        scheduler.schedule(),
        ModelRunnerOutput(req_ids=["d", "s"], sampled_token_ids=[[0], [7]]),
    )
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    row = hold.local_row()
    assert row.work == 0 and row.decodes == 1

    (stale,) = create_requests(num_requests=1, num_tokens=16, req_ids=["stale"])
    stale.num_stale_output_tokens = 1
    scheduler.add_request(stale)
    assert hold.local_row().work == 0


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_scans_waiting_queues_in_admission_order(policy):
    """Requests in `async_kv_waiting` and `waiting` are scanned in admission order."""
    scheduler, hold = _hold_scheduler(
        use_kv_connector=MockKVConfig(), scheduling_policy=policy
    )
    scheduler.scheduler_config.max_num_inflight_kv_loads = 8
    scheduler.connector.may_load_async = lambda r: int(r.request_id) % 2 == 0
    reqs = create_requests(num_requests=6, num_tokens=8)
    for i, (req, priority) in enumerate(zip(reqs, (2, 0, 1, 0, 2, 1))):
        req.arrival_time, req.priority = float(i), priority
        scheduler.add_request(req)
    assert len(scheduler.async_kv_waiting) == len(scheduler.waiting) == 3

    scanned = [r.request_id for r in hold._startable_waiting()]
    admitted = [r.req_id for r in scheduler.schedule().scheduled_new_reqs]
    assert scanned == admitted


def test_sync_that_finds_every_rank_idle_releases():
    """A sync that finds every rank idle resets the hold; without the hold no
    DP state is shared."""
    assert create_scheduler().collect_dp_state() is None
    scheduler, hold = _hold_scheduler()
    _warm(hold.policy, random.Random(0))
    scheduler.update_dp_state(_one_rank_queued(), all_idle=False)
    assert hold.hold
    scheduler.update_dp_state(_one_rank_queued(), all_idle=True)
    assert not hold.hold
