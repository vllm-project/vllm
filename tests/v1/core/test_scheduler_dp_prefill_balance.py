# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP prefill lockstep balancing, scheduler side
(SchedulerConfig.dp_prefill_balance).

Pull-up: with an exchange set for the step, schedule() books its usual
schedule, reports its token count once, and lets the running prompt chunks that
the long-prefill threshold cut take up to the busiest DP rank's count. Without
one the schedule is stock. Step cap: the exchange's outcome caps the next
steps' token budget. Time cap: it also sets their cost budget.
"""

import threading

import pytest

from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.dp_prefill_balance import (
    DPPrefillReport,
    pack_dp_prefill_report,
    time_cap_cost_budget,
    unpack_dp_prefill_counts,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _allow_long_max_model_len(monkeypatch):
    # create_scheduler passes max_model_len to ModelConfig, which caps it at
    # opt-125m's 2048 positions; several tests here need longer prompts.
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")


class _Exchange:
    """Stands in for the DP all-reduce: returns max(own, peer)."""

    def __init__(self, peer: int):
        self.peer = peer
        self.calls: list[int] = []
        self.demands: list[int] = []

    def __call__(self, report: DPPrefillReport) -> int:
        self.calls.append(report.num_tokens)
        self.demands.append(report.demand)
        return max(report.num_tokens, self.peer)


def _scheduler(budget=1024, threshold=200, num_blocks=10000, **kw):
    kw.setdefault("max_model_len", 2048)
    return create_scheduler(
        model="facebook/opt-125m",
        max_num_batched_tokens=budget,
        long_prefill_token_threshold=threshold,
        num_blocks=num_blocks,
        **kw,
    )


def _finish_step(scheduler, output: SchedulerOutput, requests):
    reqs = [r for r in requests if r.request_id in output.num_scheduled_tokens]
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=[r.request_id for r in reqs],
            sampled_token_ids=[
                [0]
                if r.num_computed_tokens >= r.num_prompt_tokens
                and r.request_id in output.num_scheduled_tokens
                else []
                for r in reqs
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def _running_chunked(scheduler, num_requests=3, num_tokens=1000, prefix="r"):
    """Admit long prompts and run one stock step: they become RUNNING prefill
    continuations whose stock chunk is the threshold."""
    requests = create_requests(
        num_requests=num_requests,
        num_tokens=num_tokens,
        req_ids=[f"{prefix}{i}" for i in range(num_requests)],
    )
    for r in requests:
        scheduler.add_request(r)
    out = scheduler.schedule()
    _finish_step(scheduler, out, requests)
    return requests


def _tokens(out, requests):
    return [out.num_scheduled_tokens.get(r.request_id, 0) for r in requests]


def _num_blocks(scheduler, request):
    (blocks,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    return len(blocks)


# --- pull-up --------------------------------------------------------------------


def test_no_exchange_is_stock():
    a, b = _scheduler(), _scheduler()
    ra, rb = _running_chunked(a), _running_chunked(b)
    oa, ob = a.schedule(), b.schedule()
    assert _tokens(oa, ra) == _tokens(ob, rb) == [200, 200, 200]


def test_exchange_with_no_busier_peer_matches_stock():
    a, b = _scheduler(), _scheduler()
    ra, rb = _running_chunked(a), _running_chunked(b)
    # A new waiting prompt too: admissions see the same budget as stock.
    for s in (a, b):
        s.add_request(create_requests(1, num_tokens=150, req_ids=["new"])[0])
    ex = _Exchange(peer=0)
    b.set_dp_prefill_exchange(ex)
    oa, ob = a.schedule(), b.schedule()
    assert ex.calls == [oa.total_num_scheduled_tokens]
    assert dict(oa.num_scheduled_tokens) == dict(ob.num_scheduled_tokens)
    for ra_i, rb_i in zip(ra, rb):
        assert _num_blocks(a, ra_i) == _num_blocks(b, rb_i)


def test_pull_up_to_peer_in_order():
    scheduler = _scheduler()
    requests = _running_chunked(scheduler)
    ex = _Exchange(peer=900)
    scheduler.set_dp_prefill_exchange(ex)
    out = scheduler.schedule()
    assert ex.calls == [600]
    # The first chunked prefill takes the gap; nobody gets less than stock.
    assert _tokens(out, requests) == [500, 200, 200]
    assert out.total_num_scheduled_tokens == 900
    # Its KV slots cover the pulled chunk.
    assert _num_blocks(scheduler, requests[0]) == cdiv(200 + 500, 16)


def test_pull_spreads_and_stops_at_prompt_end():
    scheduler = _scheduler()
    requests = _running_chunked(scheduler, num_tokens=450)  # 250 left each
    scheduler.set_dp_prefill_exchange(_Exchange(peer=1000))
    out = scheduler.schedule()
    assert _tokens(out, requests) == [250, 250, 250]


def test_pull_never_exceeds_budget():
    scheduler = _scheduler(budget=1024)
    requests = _running_chunked(scheduler)
    scheduler.set_dp_prefill_exchange(_Exchange(peer=10_000))
    out = scheduler.schedule()
    assert out.total_num_scheduled_tokens == 1024
    assert _tokens(out, requests) == [624, 200, 200]


def test_pull_keeps_waiting_admissions():
    """Pulled tokens come only from the step's leftover: a new prompt admitted
    by the stock schedule keeps its chunk."""
    a, b = _scheduler(), _scheduler()
    _running_chunked(a)
    rb = _running_chunked(b)
    for s in (a, b):
        s.add_request(create_requests(1, num_tokens=300, req_ids=["new"])[0])
    b.set_dp_prefill_exchange(_Exchange(peer=1024))
    oa, ob = a.schedule(), b.schedule()
    assert oa.num_scheduled_tokens["new"] == ob.num_scheduled_tokens["new"] == 200
    # stock 3 x 200 + 200 = 800; pulled 224 into the first running prompt.
    assert _tokens(ob, rb) == [424, 200, 200]
    assert ob.total_num_scheduled_tokens == 1024


def test_exchange_consumed_by_one_schedule():
    scheduler = _scheduler()
    requests = _running_chunked(scheduler, num_tokens=2000)
    ex = _Exchange(peer=900)
    scheduler.set_dp_prefill_exchange(ex)
    out = scheduler.schedule()
    _finish_step(scheduler, out, requests)
    out2 = scheduler.schedule()
    assert ex.calls == [600]
    assert _tokens(out2, requests) == [200, 200, 200]


def test_exchange_called_once_when_nothing_to_schedule():
    scheduler = _scheduler()
    ex = _Exchange(peer=900)
    scheduler.set_dp_prefill_exchange(ex)
    out = scheduler.schedule()
    assert ex.calls == [0]
    assert out.total_num_scheduled_tokens == 0


def test_exchange_called_once_without_chunked_prefills():
    scheduler = _scheduler()
    requests = create_requests(2, num_tokens=100, req_ids=["a", "b"])
    for r in requests:
        scheduler.add_request(r)
    ex = _Exchange(peer=900)
    scheduler.set_dp_prefill_exchange(ex)
    out = scheduler.schedule()
    assert ex.calls == [200]
    assert _tokens(out, requests) == [100, 100]


def test_no_deferral_without_kv_headroom():
    """When the free KV blocks do not cover a whole step, the running chunks are
    allocated in stock order; the exchange still happens once."""
    # 1024-token budget needs 64 blocks + per-request slack: 150 blocks is short.
    a, b = _scheduler(num_blocks=150), _scheduler(num_blocks=150)
    ra, rb = _running_chunked(a), _running_chunked(b)
    ex = _Exchange(peer=900)
    b.set_dp_prefill_exchange(ex)
    oa, ob = a.schedule(), b.schedule()
    assert ex.calls == [600]
    assert _tokens(oa, ra) == _tokens(ob, rb) == [200, 200, 200]


def test_every_prompt_token_scheduled_exactly_once():
    """Drive steps to completion with a busier peer: every request runs each
    prompt token exactly once and its KV slots always cover what it ran."""
    scheduler = _scheduler(budget=1024, threshold=128)
    lengths = [2000, 1700, 900, 1500]
    requests = [
        create_requests(1, num_tokens=n, req_ids=[f"p{i}"], max_tokens=1)[0]
        for i, n in enumerate(lengths)
    ]
    for r in requests:
        scheduler.add_request(r)
    ran = {r.request_id: 0 for r in requests}
    for step in range(100):
        if not scheduler.has_unfinished_requests():
            break
        scheduler.set_dp_prefill_exchange(_Exchange(peer=700 if step % 3 else 0))
        out = scheduler.schedule()
        assert out.total_num_scheduled_tokens <= 1024
        for r in requests:
            n = out.num_scheduled_tokens.get(r.request_id, 0)
            ran[r.request_id] += n
            if n:
                assert _num_blocks(scheduler, r) >= cdiv(r.num_computed_tokens, 16)
        _finish_step(scheduler, out, requests)
    assert not scheduler.has_unfinished_requests()
    assert ran == {r.request_id: n for r, n in zip(requests, lengths)}


def test_pull_respects_mamba_block_alignment():
    """A pulled non-final chunk ends on a Mamba block boundary like a stock one."""
    block = 96
    scheduler = _scheduler(
        budget=4096, threshold=256, enable_prefix_caching=True, block_size=block
    )
    scheduler.need_mamba_block_aligned_split = True
    requests = create_requests(
        3, num_tokens=2000, req_ids=["m0", "m1", "m2"], block_size=block
    )
    for r in requests:
        scheduler.add_request(r)
    out = scheduler.schedule()
    # Stock: the 256-token chunk is cut back to the block boundary.
    assert _tokens(out, requests) == [192, 192, 192]
    _finish_step(scheduler, out, requests)
    starts = [r.num_computed_tokens for r in requests]
    scheduler.set_dp_prefill_exchange(_Exchange(peer=1500))
    out = scheduler.schedule()
    for r, start in zip(requests, starts):
        n = out.num_scheduled_tokens[r.request_id]
        assert n >= 192
        assert (start + n) % block == 0
    # Stock 3 x 192 = 576; the gap of 924 goes to m0, cut to whole blocks.
    assert _tokens(out, requests) == [192 + 864, 192, 192]
    assert out.total_num_scheduled_tokens <= 1500


def test_async_scheduler_pull_up():
    scheduler = _scheduler(async_scheduling=True)
    requests = _running_chunked(scheduler)
    scheduler.set_dp_prefill_exchange(_Exchange(peer=900))
    out = scheduler.schedule()
    assert _tokens(out, requests) == [500, 200, 200]


def test_pull_up_runs_after_long_prompts_last():
    """With prefill_long_prompt_last_tokens the long prompt takes the budget
    the other work leaves before the pull-up runs: the exchange reports the
    step including the long prompt's chunk, and only what is left after it is
    pulled up."""
    scheduler = _scheduler(
        budget=1024,
        threshold=200,
        max_model_len=4096,
        prefill_long_prompt_last_tokens=1500,
    )
    long = create_requests(1, num_tokens=3000, req_ids=["long"])[0]
    short = create_requests(2, num_tokens=1000, req_ids=["s0", "s1"])
    requests = [long, *short]
    for r in requests:
        scheduler.add_request(r)
    out = scheduler.schedule()
    assert _tokens(out, requests) == [200, 200, 200]
    _finish_step(scheduler, out, requests)
    ex = _Exchange(peer=1024)
    scheduler.set_dp_prefill_exchange(ex)
    out = scheduler.schedule()
    # Running chunks booked first (200 + 200), the long prompt takes the
    # remaining 624, nothing is left to pull up.
    assert ex.calls == [1024]
    assert _tokens(out, requests) == [624, 200, 200]


def test_exchange_reports_prompt_tokens_left():
    """The exchange carries the prompt tokens this rank still has to compute
    after the step (the DP lockstep step cap's input)."""
    scheduler = _scheduler(budget=1024, threshold=200)
    requests = _running_chunked(scheduler, num_requests=3, num_tokens=1000)
    left = sum(r.num_prompt_tokens - r.num_computed_tokens for r in requests)
    ex = _Exchange(peer=0)
    scheduler.set_dp_prefill_exchange(ex)
    out = scheduler.schedule()
    assert ex.demands == [left - sum(out.num_scheduled_tokens.values())]


# --- step cap -----------------------------------------------------------------


def test_step_token_cap_bounds_the_step():
    """A DP lockstep step cap below the budget bounds the step's tokens; None
    restores the stock budget."""
    stock = _scheduler(budget=1024, threshold=0)
    capped = _scheduler(budget=1024, threshold=0)
    a = create_requests(num_requests=2, num_tokens=1000, req_ids=["a0", "a1"])
    b = create_requests(num_requests=2, num_tokens=1000, req_ids=["a0", "a1"])
    for r in a:
        stock.add_request(r)
    for r in b:
        capped.add_request(r)
    capped.set_dp_step_token_cap(256)
    assert sum(stock.schedule().num_scheduled_tokens.values()) == 1024
    out = capped.schedule()
    assert sum(out.num_scheduled_tokens.values()) == 256
    _finish_step(capped, out, b)
    capped.set_dp_step_token_cap(None)
    assert sum(capped.schedule().num_scheduled_tokens.values()) == 1024


def test_demand_counts_a_connector_load_once_it_lands():
    """A request whose KV connector load is in flight cannot run in any step
    yet: it adds to this rank's demand only once the load has finished."""
    from tests.v1.kv_connector.unit.utils import create_model_runner_output
    from vllm.v1.request import RequestStatus

    from .utils import mock_kv

    block_size = 16
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(matched_tokens=4 * block_size, is_async=True),
        block_size=block_size,
    )
    (request,) = create_requests(
        num_requests=1, num_tokens=10 * block_size, block_size=block_size
    )
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.dp_prefill_demand({}) == 0
    scheduler.update_from_output(
        output,
        create_model_runner_output([], finished_recving={request.request_id}),
    )
    left = request.num_prompt_tokens - request.num_computed_tokens
    assert left > 0
    assert scheduler.dp_prefill_demand({}) == left


# --- time cap (threads stand in for the DP ranks) ------------------------------

W = 4
MNBT = 1024
C0 = 1000  # small c0 so that test contexts (a few K) matter


class _Group:
    """Fake engine DP group: sums every rank's packed report like
    DPEngineCoreProc._exchange_dp_prefill and applies the outcome to each
    rank's scheduler."""

    def __init__(self, world: int, mode: str):
        self.world = world
        self.mode = mode
        self.barrier = threading.Barrier(world)
        self.lock = threading.Lock()
        self.buf: dict[int, list[int]] = {}
        self.calls = [0] * world

    def make(self, rank: int, sched):
        def exchange(report: DPPrefillReport) -> int:
            self.calls[rank] += 1
            with self.lock:
                self.buf[rank] = pack_dp_prefill_report(report, rank, self.world, MNBT)
            self.barrier.wait()
            counts = [sum(col) for col in zip(*self.buf.values())]
            self.barrier.wait()
            busiest, balance = unpack_dp_prefill_counts(
                counts, self.world, self.mode, MNBT, 2048
            )
            if balance is not None:
                sched.set_dp_prefill_balance(balance)
            return busiest

        return exchange


def _ranks(mode="time_cap", **kw):
    return [
        create_scheduler(
            model="facebook/opt-125m",
            block_size=16,
            max_num_batched_tokens=MNBT,
            max_model_len=65536,
            long_prefill_token_threshold=MNBT,
            prefill_context_cost_c0=C0,
            dp_prefill_balance=mode,
            **kw,
        )
        for _ in range(W)
    ]


def _step(scheds, group):
    outs = [None] * W
    errs = []

    def run(r):
        try:
            s = scheds[r]
            s.set_dp_prefill_exchange(group.make(r, s))
            outs[r] = s.schedule()
        except Exception as e:  # pragma: no cover - surfaced below
            errs.append(e)
            group.barrier.abort()

    ts = [threading.Thread(target=run, args=(r,)) for r in range(W)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        raise errs[0]
    return outs


def _finish(s, out):
    ids = list(out.num_scheduled_tokens)
    s.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=[[] for _ in ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def _req(rid: str, n: int):
    (r,) = create_requests(num_requests=1, num_tokens=n, max_tokens=1, req_ids=[rid])
    return r


def _cost(n: int, ctx: int) -> float:
    return n * (1.0 + (ctx + 0.5 * n) / C0)


def _cost_of(s, out):
    tot = 0.0
    for rid, n in out.num_scheduled_tokens.items():
        req = s.requests[rid]
        tot += _cost(n, req.num_computed_tokens - n)  # already advanced
    return tot


def _load(scheds):
    # rank 0: one long prompt (its context grows by ~1K per step);
    # ranks 1-3: a stream of short fresh prompts
    scheds[0].add_request(_req("long", 2040))
    for r in range(1, W):
        for i in range(3):
            scheds[r].add_request(_req(f"s{r}-{i}", 400))


def test_time_cap_trims_long_context_rank_and_stays_lockstep():
    scheds = _ranks()
    group = _Group(W, "time_cap")
    _load(scheds)
    trimmed = False
    for k in range(6):
        outs = _step(scheds, group)
        assert group.calls == [k + 1] * W
        t_step = scheds[0]._step_cost_cap
        assert all(s._step_cost_cap == t_step for s in scheds)
        # The first step has no exchange behind it yet.
        assert (t_step is None) == (k == 0)
        for s, o in zip(scheds, outs):
            assert o.total_num_scheduled_tokens <= MNBT
            if t_step is not None and len(o.num_scheduled_tokens) > 1:
                # every chunk after the step's first fits the cost budget
                assert _cost_of(s, o) <= t_step + 1e-6
        long = scheds[0].requests.get("long")
        n0 = outs[0].num_scheduled_tokens.get("long", 0)
        if long is not None and k > 0 and n0:
            left_before = 2040 - (long.num_computed_tokens - n0)
            trimmed |= n0 < min(MNBT, left_before)
        for s, o in zip(scheds, outs):
            _finish(s, o)
    assert trimmed


def test_step_cap_mode_sets_no_cost_budget():
    scheds = _ranks(mode="step_cap")
    group = _Group(W, "step_cap")
    _load(scheds)
    for _ in range(3):
        outs = _step(scheds, group)
        assert all(not s.time_cap and s._step_cost_cap is None for s in scheds)
        assert len({s._dp_step_token_cap for s in scheds}) == 1
        for s, o in zip(scheds, outs):
            _finish(s, o)


def test_pullup_mode_sets_no_cap():
    scheds = _ranks(mode="pullup")
    group = _Group(W, "pullup")
    _load(scheds)
    outs = _step(scheds, group)
    for s, o in zip(scheds, outs):
        _finish(s, o)
    _step(scheds, group)
    assert all(s._dp_step_token_cap is None for s in scheds)


def test_time_cap_demand_walk():
    (s,) = _ranks()[:1]
    s.add_request(_req("a", 500))
    s.add_request(_req("b", 900))
    # Waiting requests without a known prefix (num_computed 0) are not demand.
    report = s.dp_prefill_report({})
    assert report == DPPrefillReport(0, 0, 0, 0)
    out = s.schedule()
    _finish(s, out)
    # Running prompts count, clamped at one step budget, weighted by context.
    a, b = s.requests["a"], s.requests["b"]
    left_a = a.num_prompt_tokens - a.num_computed_tokens
    left_b = b.num_prompt_tokens - b.num_computed_tokens
    n_a = min(left_a, MNBT)
    n_b = min(left_b, MNBT - n_a)
    report = s.dp_prefill_report({})
    assert report.demand == left_a + left_b
    assert report.demand_tokens == n_a + n_b
    assert report.demand_ctx_tokens == (
        n_a * a.num_computed_tokens + n_b * b.num_computed_tokens
    )


def test_time_cap_demand_skips_long_prompts_last():
    s = create_scheduler(
        model="facebook/opt-125m",
        max_num_batched_tokens=MNBT,
        max_model_len=65536,
        long_prefill_token_threshold=256,
        prefill_context_cost_c0=C0,
        dp_prefill_balance="time_cap",
        prefill_long_prompt_last_tokens=4096,
    )
    s.add_request(_req("long", 8000))
    s.add_request(_req("short", 1000))
    _finish(s, s.schedule())
    out = s.schedule()
    assert "long" in out.num_scheduled_tokens  # scheduled as a long prompt last
    assert s._long_prompt_last_ids == {"long"}
    # schedule() has advanced num_computed_tokens past this step's chunks.
    short = s.requests["short"]
    rem = short.num_prompt_tokens - short.num_computed_tokens
    n_sum, nctx_sum = s._time_cap_demand({})
    assert n_sum == min(rem, MNBT)
    assert nctx_sum == n_sum * short.num_computed_tokens


def test_time_cap_cost_budget_formula():
    s = _ranks()[0]
    s.set_dp_time_cap(512, 1000, 1000 * 3000)
    expected = 512 * (1.0 + (3000 + 256) / C0)
    assert s._time_cap_next == pytest.approx(expected)
    assert time_cap_cost_budget(512, MNBT, 1000, 1000 * 3000, C0) == pytest.approx(
        expected
    )
    # No demand: the full budget at context 0, floored at 2048 tokens' cost
    # (here the budget itself, 1024 < 2048).
    s.set_dp_time_cap(None, 0, 0)
    assert s._time_cap_next == pytest.approx(MNBT * (1.0 + 0.5 * MNBT / C0))


def test_time_cap_without_exchange_keeps_static_cost_budget():
    """Before the first exchange (and without DP) the time cap leaves the
    static prefill_context_cost_c0 budget in place."""
    a = _ranks()[0]
    b = create_scheduler(
        model="facebook/opt-125m",
        block_size=16,
        max_num_batched_tokens=MNBT,
        max_model_len=65536,
        long_prefill_token_threshold=MNBT,
        prefill_context_cost_c0=C0,
    )
    for s in (a, b):
        s.add_request(_req("x", 3000))
        s.add_request(_req("y", 3000))
    oa, ob = a.schedule(), b.schedule()
    assert dict(oa.num_scheduled_tokens) == dict(ob.num_scheduled_tokens)


# --- config ---------------------------------------------------------------------


def test_dp_prefill_balance_config_and_cli():
    from vllm.config import SchedulerConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    assert SchedulerConfig.dp_prefill_balance == "off"
    assert SchedulerConfig.prefill_time_cap is False

    p = FlexibleArgumentParser()
    EngineArgs.add_cli_args(p)
    ea = EngineArgs.from_cli_args(
        p.parse_args(["--prefill-time-cap", "--prefill-context-cost-c0", "400000"])
    )
    assert ea.prefill_time_cap and ea.prefill_context_cost_c0 == 400000
    ea = EngineArgs.from_cli_args(p.parse_args(["--dp-prefill-balance", "step_cap"]))
    assert ea.dp_prefill_balance == "step_cap"

    def cfg(**kw):
        return SchedulerConfig(max_model_len=4096, is_encoder_decoder=False, **kw)

    alias = cfg(prefill_time_cap=True, prefill_context_cost_c0=400000)
    assert alias.dp_prefill_balance == "time_cap"
    assert cfg(dp_prefill_balance="pullup").dp_prefill_balance == "pullup"
    with pytest.raises(ValueError):
        cfg(prefill_time_cap=True)  # needs prefill_context_cost_c0
    with pytest.raises(ValueError):
        cfg(dp_prefill_balance="time_cap")
    with pytest.raises(ValueError):
        cfg(
            prefill_time_cap=True,
            dp_prefill_balance="pullup",
            prefill_context_cost_c0=400000,
        )


def test_default_is_stock():
    s = _scheduler()
    assert s.scheduler_config.dp_prefill_balance == "off"
    assert not s.time_cap and s._dp_step_token_cap is None
