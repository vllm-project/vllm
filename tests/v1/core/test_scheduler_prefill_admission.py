# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill admission and chunking policies of the FCFS scheduler:

- prefill_admission "hrrn" / "spf" (vllm/v1/core/sched/admission.py);
- long_prefill_token_threshold_computable_only;
- cost-sized prompt chunks (prefill_context_cost_c0 / _ref_len);
- long prompts last (prefill_long_prompt_last_tokens / _max_reqs).

Every policy is off by default; the "off" arms check stock behaviour.
"""

import time

import pytest

from vllm.config import SchedulerConfig
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from .utils import create_requests, create_scheduler, mock_kv

MNBT = 1024

pytestmark = pytest.mark.cpu_test


def _req(rid: str, num_tokens: int, waited_s: float = 0.0) -> Request:
    (r,) = create_requests(
        num_requests=1, num_tokens=num_tokens, max_tokens=1, req_ids=[rid]
    )
    r.arrival_time = time.time() - waited_s
    return r


def _finish_prefill_step(scheduler: Scheduler, output, requests) -> None:
    """Report a step that sampled nothing (every scheduled chunk is a prompt
    chunk that does not end its prompt)."""
    ids = [
        r.request_id for r in requests if r.request_id in output.num_scheduled_tokens
    ]
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(req_ids=ids, sampled_token_ids=[[] for _ in ids]),
    )


# -- HRRN ---------------------------------------------------------------------


def _hrrn(max_wait: float = 30.0, **kw) -> Scheduler:
    return create_scheduler(
        max_num_batched_tokens=MNBT,
        max_model_len=2048,
        block_size=16,
        prefill_admission="hrrn",
        prefill_admission_max_wait_s=max_wait,
        **kw,
    )


@pytest.mark.parametrize("admission", ["fcfs", "hrrn"])
def test_hrrn_short_prefill_is_not_stuck_behind_an_earlier_long_one(admission):
    scheduler = create_scheduler(
        max_num_batched_tokens=MNBT, max_model_len=2048, prefill_admission=admission
    )
    scheduler.add_request(_req("long", 1800, waited_s=1.0))
    scheduler.add_request(_req("short", 600, waited_s=0.9))
    out = scheduler.schedule()
    if admission == "hrrn":
        assert out.num_scheduled_tokens == {"short": 600, "long": MNBT - 600}
    else:
        assert out.num_scheduled_tokens == {"long": MNBT}


def test_hrrn_long_prefill_past_max_wait_goes_first():
    scheduler = _hrrn(max_wait=30.0)
    scheduler.add_request(_req("short", 600, waited_s=0.5))
    scheduler.add_request(_req("long", 1800, waited_s=31.0))
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"long": MNBT}


def test_hrrn_service_counts_only_uncached_work():
    """A long prompt with a large external hit is short work."""
    scheduler = _hrrn(use_kv_connector=mock_kv(matched_tokens=0, is_async=False))
    hits = {"warm": 1800 - 512}
    scheduler.connector.peek_external_hit = lambda r: hits.get(r.request_id)
    scheduler.add_request(_req("cold", 1024, waited_s=1.0))
    scheduler.add_request(_req("warm", 1800, waited_s=1.0))
    scheduler.schedule()
    assert [r.request_id for r in scheduler.running][:1] == ["warm"]


def test_hrrn_hit_seen_once_is_kept_when_the_lookup_is_dropped():
    scheduler = _hrrn(use_kv_connector=mock_kv(matched_tokens=0, is_async=False))
    hits = {"warm": 1800 - 512}
    scheduler.connector.peek_external_hit = lambda r: hits.get(r.request_id)
    warm, cold = _req("warm", 1800, waited_s=1.0), _req("cold", 1024, waited_s=1.0)
    scheduler.waiting.add_request(cold)
    scheduler.waiting.add_request(warm)
    scheduler._order_waiting_for_admission()
    hits.clear()
    scheduler._order_waiting_for_admission()
    assert [r.request_id for r in scheduler.waiting] == ["warm", "cold"]


def test_hrrn_forgets_a_finished_request():
    scheduler = _hrrn(use_kv_connector=mock_kv(matched_tokens=0, is_async=False))
    scheduler.connector.peek_external_hit = lambda r: 100
    # Two requests: a queue of one is never sorted, so no key (or hit) is read.
    scheduler.add_request(_req("a", 600))
    scheduler.add_request(_req("b", 700))
    scheduler._order_waiting_for_admission()
    assert scheduler.admission_order._hits == {"a": 100, "b": 100}
    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert scheduler.admission_order._hits == {"b": 100}


# -- shortest prefill first ---------------------------------------------------


def test_spf_admits_the_shortest_prompt_first():
    scheduler = create_scheduler(
        max_num_batched_tokens=MNBT, max_model_len=2048, prefill_admission="spf"
    )
    scheduler.add_request(_req("long", 1500, waited_s=5.0))
    scheduler.add_request(_req("short", 400, waited_s=0.0))
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"short": 400, "long": MNBT - 400}


def test_spf_guard_ranks_a_starved_request_by_arrival():
    scheduler = create_scheduler(
        max_num_batched_tokens=MNBT,
        max_model_len=2048,
        prefill_admission="spf",
        prefill_admission_spf_guard_tokens=5,
    )
    long_req = _req("long", 1500, waited_s=5.0)
    scheduler.add_request(long_req)
    # First ranking marks "long" at 0 scheduled tokens.
    scheduler.admission_order.key(long_req, False)
    scheduler.admission_order.on_step(10)
    scheduler.add_request(_req("short", 400))
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"long": MNBT}


def test_spf_ranks_kv_holding_requests_against_waiting_ones():
    """Under spf a short waiting request goes before a longer request in the
    KV-holding queue; arrival-order policies always drain that queue first."""
    scheduler = create_scheduler(
        max_num_batched_tokens=MNBT, max_model_len=2048, prefill_admission="spf"
    )
    held, short = _req("held", 1500, waited_s=5.0), _req("short", 400)
    scheduler.kv_holding_waiting.add_request(held)
    scheduler.waiting.add_request(short)
    assert scheduler.admission_order.ranks_kv_holding
    picked = scheduler._admission_pick(
        scheduler.kv_holding_waiting, scheduler.waiting
    )
    assert picked is scheduler.waiting


# -- config -------------------------------------------------------------------


def test_prefill_admission_defaults_to_arrival_order():
    scheduler = create_scheduler()
    assert scheduler.admission_order is None
    assert scheduler.ctx_cost_c0 == 0
    assert scheduler.long_prompt_last_tokens == 0


def test_prefill_admission_needs_fcfs_policy():
    with pytest.raises(ValueError, match="fcfs"):
        SchedulerConfig(
            max_model_len=2048,
            is_encoder_decoder=False,
            prefill_admission="hrrn",
            policy="priority",
        )


def test_prefill_admission_excludes_cache_aware_window():
    with pytest.raises(ValueError, match="cache_aware_admission_window"):
        SchedulerConfig(
            max_model_len=2048,
            is_encoder_decoder=False,
            prefill_admission="spf",
            cache_aware_admission_window=4,
        )


def test_prefill_admission_cli_flags():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--prefill-admission",
            "hrrn",
            "--prefill-admission-max-wait-s",
            "20",
            "--prefill-admission-spf-guard-tokens",
            "1000",
            "--long-prefill-token-threshold-computable-only",
            "--prefill-context-cost-c0",
            "2300000",
            "--prefill-context-cost-ref-len",
            "100000",
            "--prefill-long-prompt-last-tokens",
            "16384",
            "--prefill-long-prompt-last-max-reqs",
            "2",
        ]
    )
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.prefill_admission == "hrrn"
    assert engine_args.prefill_admission_max_wait_s == 20
    assert engine_args.prefill_admission_spf_guard_tokens == 1000
    assert engine_args.long_prefill_token_threshold_computable_only
    assert engine_args.prefill_context_cost_c0 == 2300000
    assert engine_args.prefill_context_cost_ref_len == 100000
    assert engine_args.prefill_long_prompt_last_tokens == 16384
    assert engine_args.prefill_long_prompt_last_max_reqs == 2


# -- computable-only long-prefill cap -----------------------------------------


@pytest.mark.parametrize("computable_only", [False, True])
def test_lpt_computable_only_ignores_requests_waiting_on_a_lookup(computable_only):
    scheduler = create_scheduler(
        max_num_batched_tokens=MNBT,
        max_model_len=2048,
        long_prefill_token_threshold=256,
        long_prefill_token_threshold_computable_only=computable_only,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
    )
    scheduler.connector.lookup_in_flight = lambda r: r.request_id == "b"
    scheduler.add_request(_req("a", 1500, waited_s=1.0))
    scheduler.add_request(_req("b", 1500))
    out = scheduler.schedule()
    if computable_only:
        # "b" cannot run yet: "a" is the only request the cap protects.
        assert out.num_scheduled_tokens == {"a": MNBT}
    else:
        assert out.num_scheduled_tokens == {"a": 256, "b": 256}


# -- cost-sized prompt chunks -------------------------------------------------


def _ctx_cost(n: int, ctx: int, c0: int) -> float:
    return n * (1.0 + (ctx + 0.5 * n) / c0)


def _ctx_cost_max_tokens(cost: float, ctx: int, c0: int) -> int:
    n = 0
    while _ctx_cost(n + 1, ctx, c0) <= cost:
        n += 1
    return n


def test_context_cost_shrinks_long_context_chunks():
    """A chunk after a long context takes the most tokens whose cost fits the
    step budget (the cost of a full max_num_batched_tokens chunk after
    prefill_context_cost_ref_len tokens)."""
    c0, mnbt = 2048, 256
    scheduler = create_scheduler(
        max_num_batched_tokens=mnbt, max_model_len=2048, prefill_context_cost_c0=c0
    )
    budget = _ctx_cost(mnbt, 0, c0)
    request = create_requests(num_requests=1, num_tokens=1800)[0]
    scheduler.add_request(request)
    chunks = []
    for _ in range(4):
        ctx = request.num_computed_tokens
        output = scheduler.schedule()
        n = output.num_scheduled_tokens[request.request_id]
        chunks.append(n)
        assert _ctx_cost(n, ctx, c0) <= budget < _ctx_cost(n + 1, ctx, c0)
        _finish_prefill_step(scheduler, output, [request])
    assert chunks[0] == mnbt
    assert chunks[0] > chunks[1] > chunks[2] > chunks[3]


def test_context_cost_ref_len_keeps_full_chunks_below_it():
    c0, mnbt, ref = 2048, 256, 512
    scheduler = create_scheduler(
        max_num_batched_tokens=mnbt,
        max_model_len=2048,
        prefill_context_cost_c0=c0,
        prefill_context_cost_ref_len=ref,
    )
    request = create_requests(num_requests=1, num_tokens=1800)[0]
    scheduler.add_request(request)
    chunks = []
    for _ in range(4):
        output = scheduler.schedule()
        chunks.append(output.num_scheduled_tokens[request.request_id])
        _finish_prefill_step(scheduler, output, [request])
    # Contexts 0, 256 and 512 fit full chunks; 768 does not.
    assert chunks[:3] == [mnbt] * 3
    assert chunks[3] < mnbt


def test_context_cost_disabled_is_token_budget():
    scheduler = create_scheduler(max_num_batched_tokens=256, max_model_len=2048)
    request = create_requests(num_requests=1, num_tokens=1800)[0]
    scheduler.add_request(request)
    for _ in range(4):
        output = scheduler.schedule()
        assert output.num_scheduled_tokens[request.request_id] == 256
        _finish_prefill_step(scheduler, output, [request])


def test_context_cost_leftover_goes_to_next_request():
    """The step's cost budget is shared: after a running long-context chunk a
    waiting request takes the most tokens the leftover cost buys."""
    c0, mnbt = 2048, 256
    budget = _ctx_cost(mnbt, 0, c0)
    ctx = 0
    for _ in range(3):
        ctx += min(mnbt, _ctx_cost_max_tokens(budget, ctx, c0))
    scheduler = create_scheduler(
        max_num_batched_tokens=mnbt, max_model_len=2048, prefill_context_cost_c0=c0
    )
    long_req = create_requests(num_requests=1, num_tokens=ctx + 100, req_ids=["l"])[0]
    short_req = create_requests(num_requests=1, num_tokens=1000, req_ids=["s"])[0]
    scheduler.add_request(long_req)
    for _ in range(3):
        output = scheduler.schedule()
        _finish_prefill_step(scheduler, output, [long_req])
    assert long_req.num_computed_tokens == ctx
    scheduler.add_request(short_req)
    output = scheduler.schedule()
    n_long = output.num_scheduled_tokens[long_req.request_id]
    n_short = output.num_scheduled_tokens[short_req.request_id]
    assert n_long == 100
    left = budget - _ctx_cost(n_long, ctx, c0)
    assert n_short == _ctx_cost_max_tokens(left, 0, c0)
    assert n_long + n_short < mnbt


def test_context_cost_first_request_always_progresses():
    scheduler = create_scheduler(
        max_num_batched_tokens=64, max_model_len=2048, prefill_context_cost_c0=1
    )
    assert scheduler._ctx_cost_tokens(scheduler.ctx_cost_budget, 10**6, True) == 1
    assert scheduler._ctx_cost_tokens(scheduler.ctx_cost_budget, 10**6, False) == 0
    assert scheduler._ctx_cost_tokens(-1.0, 0, False) == 0


def test_context_cost_scales_with_a_capped_step():
    scheduler = create_scheduler(
        max_num_batched_tokens=1024, max_model_len=2048, prefill_context_cost_c0=8192
    )
    full = scheduler._step_ctx_cost_budget(1024)
    assert full == pytest.approx(scheduler.ctx_cost_budget)
    assert scheduler._step_ctx_cost_budget(256) == pytest.approx(full / 4)


# -- long prompts last --------------------------------------------------------


@pytest.mark.parametrize("threshold", [0, 2048])
def test_long_prompt_runs_after_a_new_short_prompt(threshold, monkeypatch):
    # opt-125m derives max_model_len 2048; these prompts need 8192.
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    scheduler = create_scheduler(
        max_num_batched_tokens=MNBT,
        max_model_len=8192,
        prefill_long_prompt_last_tokens=threshold,
    )
    long_req = _req("long", 5000)
    scheduler.add_request(long_req)
    output = scheduler.schedule()
    # A waiting prompt is admitted as usual; only running ones move.
    assert output.num_scheduled_tokens == {"long": MNBT}
    _finish_prefill_step(scheduler, output, [long_req])
    scheduler.add_request(_req("short", 300))
    output = scheduler.schedule()
    if threshold:
        assert output.num_scheduled_tokens == {"short": 300, "long": MNBT - 300}
    else:
        assert output.num_scheduled_tokens == {"long": MNBT}


def test_long_prompts_last_moves_at_most_max_reqs(monkeypatch):
    """With max_reqs 1 only the first long prompt moves behind the step's
    other work; it then takes the leftover budget whole (the long-prefill
    threshold does not cut it), the other keeps its place."""
    # opt-125m derives max_model_len 2048; these prompts need 8192.
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    scheduler = create_scheduler(
        max_num_batched_tokens=2048,
        max_model_len=8192,
        long_prefill_token_threshold=1024,
        prefill_long_prompt_last_tokens=500,
        prefill_long_prompt_last_max_reqs=1,
    )
    l1, l2 = _req("l1", 3000, waited_s=1.0), _req("l2", 3000, waited_s=0.5)
    scheduler.add_request(l1)
    scheduler.add_request(l2)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"l1": 1024, "l2": 1024}
    _finish_prefill_step(scheduler, output, [l1, l2])
    scheduler.add_request(_req("short", 300))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"l2": 1024, "short": 300, "l1": 724}


def test_long_prompts_last_respects_cost_budget(monkeypatch):
    # opt-125m derives max_model_len 2048; these prompts need 8192.
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    c0, mnbt = 2048, 1024
    scheduler = create_scheduler(
        max_num_batched_tokens=mnbt,
        max_model_len=8192,
        prefill_context_cost_c0=c0,
        prefill_long_prompt_last_tokens=100,
    )
    long_req = _req("long", 5000)
    scheduler.add_request(long_req)
    output = scheduler.schedule()
    _finish_prefill_step(scheduler, output, [long_req])
    ctx = long_req.num_computed_tokens
    scheduler.add_request(_req("short", 50))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens["short"] == 50
    left = _ctx_cost(mnbt, 0, c0) - _ctx_cost(50, 0, c0)
    assert output.num_scheduled_tokens["long"] == _ctx_cost_max_tokens(left, ctx, c0)
