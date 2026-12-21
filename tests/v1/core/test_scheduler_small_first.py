# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-first prefill scheduling (SchedulerConfig.prefill_small_first_tokens)
and cost-sized chunks under the DP lockstep step cap / pull-up.

Running prompts with more than prefill_small_first_tokens left go after the
other running requests and the waiting queue; the oldest one past
prefill_small_first_max_wait_s (or max_defer_steps cut steps) keeps its
running-order place, one per step. Every schedule() still runs exactly one DP
exchange (lockstep)."""

import time

import pytest

from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

MNBT = 1024


def _scheduler(sf: int = 512, **kw):
    kw.setdefault("max_num_batched_tokens", MNBT)
    kw.setdefault("max_model_len", 2048)
    return create_scheduler(
        model="facebook/opt-125m",
        block_size=16,
        prefill_small_first_tokens=sf,
        **kw,
    )


def _req(rid: str, num_tokens: int, waited_s: float = 0.0) -> Request:
    (r,) = create_requests(
        num_requests=1, num_tokens=num_tokens, max_tokens=1, req_ids=[rid]
    )
    r.arrival_time = time.time() - waited_s
    return r


def _finish(scheduler, output, requests) -> None:
    """A step that sampled nothing: computed tokens advance by the chunks."""
    ids = [
        r.request_id for r in requests if r.request_id in output.num_scheduled_tokens
    ]
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={rid: i for i, rid in enumerate(ids)},
            sampled_token_ids=[[] for _ in ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


class _Exchange:
    """Stands in for the DP all-reduce: returns max(own, peer)."""

    def __init__(self, peer: int):
        self.peer = peer
        self.calls: list[int] = []

    def __call__(self, num_tokens: int, demand: int = 0) -> int:
        self.calls.append(num_tokens)
        return max(num_tokens, self.peer)


def _ctx_cost(n: int, ctx: int, c0: int) -> float:
    return n * (1.0 + (ctx + 0.5 * n) / c0)


def _long_running_then_short(sf: int, long_waited: float = 0.0, **kw):
    s = _scheduler(sf, **kw)
    long_req = _req("l", 1800, long_waited)
    s.add_request(long_req)
    out = s.schedule()
    assert out.num_scheduled_tokens == {"l": MNBT}
    _finish(s, out, [long_req])
    s.add_request(_req("s", 600))
    return s


def test_off_is_stock():
    s = _long_running_then_short(sf=0)
    assert s.schedule().num_scheduled_tokens == {"l": 776, "s": 248}


def test_running_long_prompt_goes_after_waiting_short():
    s = _long_running_then_short(sf=512)
    out = s.schedule()
    assert out.num_scheduled_tokens == {"s": 600, "l": 424}
    # The short prompt is scheduled ahead of the long one.
    assert [r.req_id for r in out.scheduled_new_reqs] == ["s"]


def test_running_prompt_with_little_left_is_not_deferred():
    s = _long_running_then_short(sf=1000)  # 776 left <= 1000
    assert s.schedule().num_scheduled_tokens == {"l": 776, "s": 248}


def test_due_long_prompt_keeps_its_place():
    s = _long_running_then_short(sf=512, long_waited=25.0)  # max_wait 20 s
    assert s.schedule().num_scheduled_tokens == {"l": 776, "s": 248}


@pytest.mark.parametrize("oldest", ["l1", "l2"])
def test_only_the_oldest_due_long_prompt_is_promoted(oldest):
    s = _scheduler(sf=200, long_prefill_token_threshold=450)
    waited = {"l1": 25.0, "l2": 25.0}
    waited[oldest] = 30.0
    longs = [_req("l1", 1800, waited["l1"]), _req("l2", 1800, waited["l2"])]
    for r in longs:
        s.add_request(r)
    out = s.schedule()
    assert out.num_scheduled_tokens == {"l1": 450, "l2": 450}
    _finish(s, out, longs)
    s.add_request(_req("s", 150))
    other = "l2" if oldest == "l1" else "l1"
    # Both are due, but only the oldest keeps its place: stock (FCFS) would
    # be l1 450, l2 450, s 124.
    assert s.schedule().num_scheduled_tokens == {oldest: 450, "s": 150, other: 424}


def test_defer_steps_guard():
    s = _scheduler(
        sf=100,
        prefill_small_first_max_wait_s=1000.0,
        prefill_small_first_max_defer_steps=2,
    )
    long_req = _req("l", 2000)
    s.add_request(long_req)
    reqs = [long_req]
    out = s.schedule()
    _finish(s, out, reqs)
    got = []
    for i in range(3):
        short = _req(f"s{i}", 1000)
        s.add_request(short)
        reqs.append(short)
        out = s.schedule()
        got.append(dict(out.num_scheduled_tokens))
        _finish(s, out, reqs)
    assert got[0] == {"s0": 1000, "l": 24}
    assert got[1] == {"s1": 1000, "l": 24}
    # Cut twice: due, so it goes first again.
    assert got[2] == {"l": 928, "s2": 96}
    assert s._small_first_cut_steps["l"] == 2


@pytest.mark.parametrize("sf", [0, 1000])
def test_waiting_queue_small_first_without_hrrn(sf):
    s = _scheduler(sf)
    s.add_request(_req("long", 1800, waited_s=1.0))
    s.add_request(_req("short", 600, waited_s=0.9))
    out = s.schedule()
    if sf:
        assert out.num_scheduled_tokens == {"short": 600, "long": MNBT - 600}
    else:
        assert out.num_scheduled_tokens == {"long": MNBT}


def test_deferred_chunks_are_pulled_up_and_exchange_runs_once():
    """DP lockstep: deferred long prompts are booked for the pull-up after
    the waiting queue; the step's single exchange sees the whole schedule."""
    s = _scheduler(sf=500, long_prefill_token_threshold=200)
    longs = create_requests(3, num_tokens=1000, req_ids=["r0", "r1", "r2"])
    for r in longs:
        s.add_request(r)
    out = s.schedule()
    assert out.num_scheduled_tokens == {"r0": 200, "r1": 200, "r2": 200}
    _finish(s, out, longs)
    s.add_request(_req("new", 150))
    ex = _Exchange(peer=900)
    s.set_dp_prefill_exchange(ex)
    out = s.schedule()
    assert ex.calls == [750]
    assert out.num_scheduled_tokens == {"new": 150, "r0": 350, "r1": 200, "r2": 200}
    for r in longs:
        assert len(s.kv_cache_manager.get_block_ids(r.request_id)[0]) * 16 >= (
            r.num_computed_tokens
        )


def test_exchange_runs_once_when_deferred_prompts_get_nothing():
    s = _scheduler(sf=100, long_prefill_token_threshold=MNBT)
    long_req = _req("l", 2000)
    s.add_request(long_req)
    out = s.schedule()
    _finish(s, out, [long_req])
    s.add_request(_req("s", MNBT))
    ex = _Exchange(peer=0)
    s.set_dp_prefill_exchange(ex)
    out = s.schedule()
    assert ex.calls == [MNBT]
    assert out.num_scheduled_tokens == {"s": MNBT}


def test_context_cost_scales_with_step_cap():
    c0, mnbt, cap = 2048, 256, 128
    s = _scheduler(
        sf=0,
        max_num_batched_tokens=mnbt,
        prefill_context_cost_c0=c0,
        long_prefill_token_threshold=200,
    )
    budget = _ctx_cost(mnbt, 0, c0) * cap / mnbt
    r = _req("r", 1800)
    s.add_request(r)
    chunks = []
    for _ in range(4):
        s.set_dp_step_token_cap(cap)
        ctx = r.num_computed_tokens
        out = s.schedule()
        n = out.num_scheduled_tokens["r"]
        chunks.append(n)
        assert n <= cap
        assert _ctx_cost(n, ctx, c0) <= budget + 1e-6
        _finish(s, out, [r])
    assert chunks[0] == cap and chunks[-1] < cap


def test_pull_up_stays_within_cost_budget():
    c0 = 256
    s = _scheduler(sf=0, prefill_context_cost_c0=c0, long_prefill_token_threshold=200)
    longs = create_requests(3, num_tokens=2000, req_ids=["r0", "r1", "r2"])
    for r in longs:
        s.add_request(r)
    for _ in range(4):
        out = s.schedule()
        assert out.num_scheduled_tokens == {"r0": 200, "r1": 200, "r2": 200}
        _finish(s, out, longs)
    ctx = 800
    assert all(r.num_computed_tokens == ctx for r in longs)
    budget = _ctx_cost(MNBT, 0, c0)
    ex = _Exchange(peer=MNBT)
    s.set_dp_prefill_exchange(ex)
    out = s.schedule()
    assert ex.calls == [600]
    n0 = out.num_scheduled_tokens["r0"]
    # Token-wise it could take 200 + 424; the cost budget stops it earlier.
    assert 200 < n0 < 624
    total = sum(_ctx_cost(n, ctx, c0) for n in out.num_scheduled_tokens.values())
    assert total <= budget + 1e-6
    assert _ctx_cost(n0 + 16, ctx, c0) + 2 * _ctx_cost(200, ctx, c0) > budget


def test_cli_flags():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--prefill-small-first-tokens",
            "16384",
            "--prefill-small-first-max-wait-s",
            "15",
            "--prefill-small-first-max-defer-steps",
            "64",
        ]
    )
    eargs = EngineArgs.from_cli_args(args)
    assert eargs.prefill_small_first_tokens == 16384
    assert eargs.prefill_small_first_max_wait_s == 15
    assert eargs.prefill_small_first_max_defer_steps == 64


def test_in_server_ab_toggle(tmp_path, monkeypatch):
    """K31_PF_AB_FILE: arm A turns small-first (and cost-sized chunks) off,
    arm B restores the configured policy, without restarting."""
    ab = tmp_path / "arm"
    ab.write_text("A\n")
    monkeypatch.setenv("K31_PF_AB_FILE", str(ab))
    s = _long_running_then_short(sf=512)
    assert s.schedule().num_scheduled_tokens == {"l": 776, "s": 248}
    assert s.small_first_tokens == 0

    s2 = _long_running_then_short(sf=512)
    ab.write_text("B\n")
    s2._pf_ab_next = 0.0
    assert s2.schedule().num_scheduled_tokens == {"s": 600, "l": 424}
    assert s2.small_first_tokens == 512
