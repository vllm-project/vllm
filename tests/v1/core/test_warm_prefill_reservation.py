# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from pydantic import ValidationError

from tests.v1.core.utils import create_requests, create_scheduler, mock_kv
from vllm.config import SchedulerConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import SamplingParams
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus


def _make_request(
    req_id: str,
    prompt_token_ids: list[int],
    max_tokens: int = 4,
    block_size: int = 16,
) -> Request:
    init_none_hash(sha256)
    return Request(
        request_id=req_id,
        prompt_token_ids=prompt_token_ids,
        sampling_params=SamplingParams(max_tokens=max_tokens),
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )


def _step_scheduler(scheduler, sample_token_id: int = 1):
    """Run one scheduler step and feed back matching ModelRunnerOutput."""
    output = scheduler.schedule()
    req_ids = list(output.num_scheduled_tokens.keys())
    sampled_token_ids: list[list[int]] = []
    for req_id in req_ids:
        req = scheduler.requests[req_id]
        # Only emit a sampled token when the step finishes prefill (or decodes).
        if req.num_computed_tokens >= req.num_tokens:
            sampled_token_ids.append([sample_token_id])
        else:
            sampled_token_ids.append([])
    model_runner_output = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled_token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)
    return output


def test_warm_prefill_config_validation_and_compile_factors():
    """SchedulerConfig rejects invalid values and excludes these fields from
    compile_factors."""
    default_cfg = SchedulerConfig.default_factory(
        max_num_batched_tokens=1024, max_model_len=2048
    )
    assert default_cfg.warm_prefill_reserve_tokens == 0
    assert default_cfg.warm_prefill_max_skips == 4

    enabled_cfg = SchedulerConfig.default_factory(
        max_num_batched_tokens=1024,
        max_model_len=2048,
        warm_prefill_reserve_tokens=256,
        warm_prefill_max_skips=6,
    )
    assert enabled_cfg.compile_factors() == default_cfg.compile_factors()

    with pytest.raises(ValidationError):
        SchedulerConfig.default_factory(
            max_num_batched_tokens=1024,
            max_model_len=2048,
            warm_prefill_reserve_tokens=-1,
        )

    with pytest.raises(ValidationError):
        SchedulerConfig.default_factory(
            max_num_batched_tokens=1024,
            max_model_len=2048,
            warm_prefill_max_skips=-1,
        )

    with pytest.raises(ValueError, match="warm_prefill_reserve_tokens"):
        SchedulerConfig.default_factory(
            max_num_batched_tokens=1024,
            max_model_len=2048,
            warm_prefill_reserve_tokens=1024,
        )

    with pytest.raises(ValueError, match="warm_prefill_reserve_tokens"):
        SchedulerConfig.default_factory(
            max_num_batched_tokens=1024,
            max_model_len=2048,
            warm_prefill_reserve_tokens=2048,
        )

    with pytest.raises(ValueError, match="max_num_scheduled_tokens"):
        SchedulerConfig.default_factory(
            max_num_batched_tokens=1024,
            max_num_scheduled_tokens=512,
            max_model_len=2048,
            warm_prefill_reserve_tokens=512,
        )

    enc_dec_cfg = SchedulerConfig.default_factory(
        max_num_batched_tokens=1024,
        max_model_len=1024,
        is_encoder_decoder=True,
        warm_prefill_reserve_tokens=256,
    )
    assert enc_dec_cfg.warm_prefill_reserve_tokens == 0


def test_warm_prefill_cli_args_parse():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--model",
            "facebook/opt-125m",
            "--warm-prefill-reserve-tokens",
            "2048",
            "--warm-prefill-max-skips",
            "6",
        ]
    )
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.warm_prefill_reserve_tokens == 2048
    assert engine_args.warm_prefill_max_skips == 6


def test_warm_prefill_disabled_preserves_baseline():
    """With warm_prefill_reserve_tokens=0 (default), a running multi-step
    prefill consumes the full token budget and blocks queued short requests."""
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=0,
    )
    long_req = create_requests(
        num_requests=1, num_tokens=1500, max_tokens=4, req_ids=["long"]
    )[0]
    short_req = create_requests(
        num_requests=1, num_tokens=32, max_tokens=4, req_ids=["short"]
    )[0]

    scheduler.add_request(long_req)
    out1 = _step_scheduler(scheduler)
    assert out1.num_scheduled_tokens == {"long": 256}

    scheduler.add_request(short_req)
    out2 = _step_scheduler(scheduler)
    assert out2.num_scheduled_tokens == {"long": 256}
    assert "short" not in out2.num_scheduled_tokens
    assert [r.request_id for r in scheduler.waiting] == ["short"]


def test_warm_prefill_ignored_without_chunked_prefill():
    scheduler = create_scheduler(
        max_num_batched_tokens=512,
        max_model_len=512,
        enable_chunked_prefill=False,
        warm_prefill_reserve_tokens=128,
    )
    assert scheduler.warm_prefill_reserve_tokens == 0


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_running_long_prefill_reserves_slice_for_warm_prefix_hit(
    async_scheduling: bool,
):
    """A running long prefill yields warm_prefill_reserve_tokens so a queued
    prefix-cached warm turn completes its uncached suffix in the same step."""
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        enable_prefix_caching=True,
        block_size=16,
        warm_prefill_reserve_tokens=64,
        async_scheduling=async_scheduling,
    )

    # Seed the prefix cache with a shared 224-token prefix.
    shared_prefix = list(range(224))
    seed = _make_request("seed", shared_prefix, max_tokens=1, block_size=16)
    scheduler.add_request(seed)
    _step_scheduler(scheduler)
    scheduler.finish_requests("seed", RequestStatus.FINISHED_ABORTED)

    # Start a cold 1500-token prefill; alone it uses the full 256 budget.
    long_req = _make_request(
        "long", [1000 + i for i in range(1500)], max_tokens=4, block_size=16
    )
    scheduler.add_request(long_req)
    out1 = _step_scheduler(scheduler)
    assert out1.num_scheduled_tokens == {"long": 256}

    # Queue a 256-token warm turn (224 cached + 32 uncached <= 64 reserve).
    warm_req = _make_request(
        "warm",
        shared_prefix + [9000 + i for i in range(32)],
        max_tokens=4,
        block_size=16,
    )
    scheduler.add_request(warm_req)

    out2 = _step_scheduler(scheduler)
    assert out2.num_scheduled_tokens["long"] == 256 - 64
    assert out2.num_scheduled_tokens["warm"] == 32
    assert len(scheduler.waiting) == 0

    # On the next step with waiting empty, `long` only yields 1 token for
    # `warm`'s decode step rather than wasting a full 64-token hole.
    out3 = _step_scheduler(scheduler)
    assert out3.num_scheduled_tokens["warm"] == 1
    assert out3.num_scheduled_tokens["long"] == 255


def test_running_decode_before_long_prefill_still_reserves_full_slice():
    """Reservation tracks the first capped running prefill rather than index 0,
    so a decode request at running[0] does not halve the reservation."""
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=64,
    )
    decode_req = create_requests(
        num_requests=1, num_tokens=32, max_tokens=8, req_ids=["decode"]
    )[0]
    long_req = create_requests(
        num_requests=1, num_tokens=1500, max_tokens=4, req_ids=["long"]
    )[0]
    warm_req = create_requests(
        num_requests=1, num_tokens=48, max_tokens=4, req_ids=["warm"]
    )[0]

    scheduler.add_request(decode_req)
    _step_scheduler(scheduler)  # decode_req completes prefill at running[0]

    scheduler.add_request(long_req)
    out2 = _step_scheduler(scheduler)  # decode(1) + long(255)
    assert out2.num_scheduled_tokens == {"decode": 1, "long": 255}

    scheduler.add_request(warm_req)
    out3 = _step_scheduler(scheduler)
    assert out3.num_scheduled_tokens["decode"] == 1
    assert out3.num_scheduled_tokens["long"] == 255 - 64
    assert out3.num_scheduled_tokens["warm"] == 48


def test_dual_running_long_prefills_preserve_half_reserve_for_waiting_warm():
    """Two concurrent running long prefills leave reserve // 2 for a queued
    warm request so short turns still complete in the same step."""
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=128,
        warm_prefill_max_skips=0,
    )
    g1, g2 = create_requests(
        num_requests=2, num_tokens=1500, max_tokens=4, req_ids=["g1", "g2"]
    )
    scheduler.add_request(g1)
    _step_scheduler(scheduler)  # g1 running (256)

    # With max_skips=0, g2 enters running in the reserved slice on step 2.
    scheduler.add_request(g2)
    out2 = _step_scheduler(scheduler)
    assert out2.num_scheduled_tokens == {"g1": 128, "g2": 128}
    assert [r.request_id for r in scheduler.running] == ["g1", "g2"]

    # Step 3: warm turn (32 <= 128 // 2 = 64) completes alongside both giants.
    warm = create_requests(
        num_requests=1, num_tokens=32, max_tokens=4, req_ids=["warm"]
    )[0]
    scheduler.add_request(warm)
    out3 = _step_scheduler(scheduler)
    assert out3.num_scheduled_tokens == {"g1": 128, "g2": 64, "warm": 32}


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_waiting_giant_skipped_for_warm_and_stays_visible_in_waiting(
    async_scheduling: bool,
):
    """A waiting long prefill ahead of a warm turn is skipped during the
    reserved slice and re-prepended to scheduler.waiting before returning."""
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=64,
        warm_prefill_max_skips=4,
        async_scheduling=async_scheduling,
    )
    running_giant, waiting_giant = create_requests(
        num_requests=2,
        num_tokens=1500,
        max_tokens=4,
        req_ids=["running_giant", "waiting_giant"],
    )
    warm = create_requests(
        num_requests=1, num_tokens=32, max_tokens=4, req_ids=["warm"]
    )[0]

    scheduler.add_request(running_giant)
    _step_scheduler(scheduler)

    scheduler.add_request(waiting_giant)
    scheduler.add_request(warm)

    out = _step_scheduler(scheduler)
    assert out.num_scheduled_tokens == {"running_giant": 192, "warm": 32}
    assert [r.request_id for r in scheduler.waiting] == ["waiting_giant"]
    _, num_waiting = scheduler.get_request_counts()
    assert num_waiting == 1
    assert waiting_giant not in scheduler.deferred_waiting


def test_continuous_warm_traffic_never_starves_waiting_giant():
    """Bounded skipping guarantees a waiting long prefill is admitted once its
    skip count reaches warm_prefill_max_skips, even under continuous warm load."""
    max_skips = 4
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=64,
        warm_prefill_max_skips=max_skips,
    )
    running_giant, waiting_giant = create_requests(
        num_requests=2,
        num_tokens=1800,
        max_tokens=4,
        req_ids=["running_giant", "waiting_giant"],
    )
    scheduler.add_request(running_giant)
    _step_scheduler(scheduler)

    scheduler.add_request(waiting_giant)
    admitted_step = None
    warm_admitted_before_giant = 0

    for step_idx in range(1, max_skips + 4):
        warm = create_requests(
            num_requests=1,
            num_tokens=24,
            max_tokens=1,
            req_ids=[f"warm_{step_idx}"],
        )[0]
        scheduler.add_request(warm)
        out = _step_scheduler(scheduler)
        new_ids = [r.req_id for r in out.scheduled_new_reqs]
        if "waiting_giant" in new_ids:
            admitted_step = step_idx
            break
        warm_admitted_before_giant += sum(
            1 for req_id in new_ids if req_id.startswith("warm_")
        )
        assert [r.request_id for r in scheduler.waiting] == ["waiting_giant"]

    assert admitted_step == max_skips + 1
    assert warm_admitted_before_giant == max_skips
    assert "waiting_giant" not in scheduler._warm_prefill_skip_counts


def test_aborting_skipped_waiting_giant_cleans_skip_counter():
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=64,
        warm_prefill_max_skips=4,
    )
    running_giant, waiting_giant = create_requests(
        num_requests=2,
        num_tokens=1500,
        max_tokens=4,
        req_ids=["running_giant", "waiting_giant"],
    )
    warm = create_requests(
        num_requests=1, num_tokens=32, max_tokens=4, req_ids=["warm"]
    )[0]
    scheduler.add_request(running_giant)
    _step_scheduler(scheduler)

    scheduler.add_request(waiting_giant)
    scheduler.add_request(warm)
    _step_scheduler(scheduler)
    assert scheduler._warm_prefill_skip_counts.get("waiting_giant") == 1

    scheduler.finish_requests("waiting_giant", RequestStatus.FINISHED_ABORTED)
    assert "waiting_giant" not in scheduler._warm_prefill_skip_counts


def test_all_giant_waiting_triggers_cooldown_for_full_budget_utilization():
    """When only long prefills wait behind a running long prefill, a miss step
    engages cooldown so subsequent steps use the full max_num_batched_tokens."""
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=64,
        warm_prefill_max_skips=4,
    )
    g1, g2 = create_requests(
        num_requests=2, num_tokens=1800, max_tokens=4, req_ids=["g1", "g2"]
    )
    scheduler.add_request(g1)
    _step_scheduler(scheduler)  # Step 1: g1 alone -> 256

    scheduler.add_request(g2)
    # Step 2 (probe): g1 reserves 64, g2 skipped, unused budget -> cooldown.
    out_probe = _step_scheduler(scheduler)
    assert out_probe.num_scheduled_tokens == {"g1": 192}
    assert [r.request_id for r in scheduler.waiting] == ["g2"]

    # Steps 3..5 (cooldown): g1 runs full 256/256 with zero wasted slice.
    for _ in range(scheduler._WARM_PREFILL_COOLDOWN_STEPS - 1):
        out_cd = _step_scheduler(scheduler)
        assert out_cd.num_scheduled_tokens == {"g1": 256}
        assert [r.request_id for r in scheduler.waiting] == ["g2"]


def test_idle_engine_all_giant_waiting_preserves_fcfs_and_avoids_empty_step():
    """When nothing is running and waiting contains only long prefills, the
    scheduler never emits a 0-token step and admits the head request in FCFS
    order with the full token budget."""
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=64,
        warm_prefill_max_skips=4,
    )
    g1, g2 = create_requests(
        num_requests=2, num_tokens=1500, max_tokens=4, req_ids=["g1", "g2"]
    )
    scheduler.add_request(g1)
    scheduler.add_request(g2)

    out1 = _step_scheduler(scheduler)
    assert out1.num_scheduled_tokens == {"g1": 256}
    assert [r.request_id for r in scheduler.waiting] == ["g2"]
    assert scheduler._warm_prefill_skip_counts == {}


def test_idle_engine_waiting_giant_ahead_of_warm_admits_warm_first():
    """When nothing is running and a waiting giant sits ahead of a short warm
    turn, the warm turn completes in Step 1 while the giant stays queued."""
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=64,
        warm_prefill_max_skips=4,
    )
    giant = create_requests(
        num_requests=1, num_tokens=1500, max_tokens=4, req_ids=["giant"]
    )[0]
    warm = create_requests(
        num_requests=1, num_tokens=32, max_tokens=4, req_ids=["warm"]
    )[0]
    scheduler.add_request(giant)
    scheduler.add_request(warm)

    out1 = _step_scheduler(scheduler)
    assert out1.num_scheduled_tokens == {"warm": 32}
    assert [r.request_id for r in scheduler.waiting] == ["giant"]


def test_all_giant_waiting_triggers_cooldown_with_multiple_running_reqs():
    """Cooldown triggers even when len(running) >= 2 as long as waiting is
    non-empty, no new request was admitted, and reserved budget went unused."""
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=64,
        warm_prefill_max_skips=4,
    )
    g1, g2 = create_requests(
        num_requests=2, num_tokens=2000, max_tokens=4, req_ids=["g1", "g2"]
    )
    short_running = create_requests(
        num_requests=1, num_tokens=32, max_tokens=1, req_ids=["short_running"]
    )[0]
    scheduler.add_request(g1)
    _step_scheduler(scheduler)  # g1 running

    # Admit short_running into running via reserved slice; max_tokens=1 finishes
    # it right after its prefill step.
    scheduler.add_request(short_running)
    scheduler.add_request(g2)
    out_probe = _step_scheduler(scheduler)
    assert out_probe.num_scheduled_tokens == {"g1": 192, "short_running": 32}
    assert [r.request_id for r in scheduler.waiting] == ["g2"]

    # Next step: g1 still running alongside a tiny running req while only g2 waits.
    tiny = create_requests(
        num_requests=1,
        num_tokens=16,
        max_tokens=scheduler._WARM_PREFILL_COOLDOWN_STEPS + 4,
        req_ids=["tiny"],
    )[0]
    scheduler.add_request(tiny)
    _step_scheduler(scheduler)  # tiny admitted into running (now len(running) == 2)

    # Probe with len(running) == 2 and only g2 waiting -> unused budget triggers
    # cooldown.
    out_miss = _step_scheduler(scheduler)
    assert out_miss.num_scheduled_tokens["g1"] == 192
    assert out_miss.num_scheduled_tokens["tiny"] == 1
    assert [r.request_id for r in scheduler.waiting] == ["g2"]

    # Cooldown skips the waiting-queue slice but still keeps the trailing-only
    # running reservation so tiny decodes every step (255 + 1 = 256).
    for _ in range(scheduler._WARM_PREFILL_COOLDOWN_STEPS - 1):
        out_cd = _step_scheduler(scheduler)
        assert out_cd.num_scheduled_tokens == {"g1": 255, "tiny": 1}
        assert out_cd.total_num_scheduled_tokens == 256
        assert [r.request_id for r in scheduler.waiting] == ["g2"]

    # Once cooldown expires, the waiting-queue probe fires again.
    out_reprobe = _step_scheduler(scheduler)
    assert out_reprobe.num_scheduled_tokens == {"g1": 192, "tiny": 1}
    assert [r.request_id for r in scheduler.waiting] == ["g2"]


def test_async_kv_load_request_is_not_skipped_during_warm_slice():
    """A waiting long request requiring async KV transfer is not skipped by
    warm-prefill reservation; its async load starts immediately."""
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=64,
        warm_prefill_max_skips=4,
        use_kv_connector=mock_kv(matched_tokens=16, is_async=True),
        kv_role="kv_consumer",
    )
    running_giant, async_giant = create_requests(
        num_requests=2,
        num_tokens=1500,
        max_tokens=4,
        req_ids=["running_giant", "async_giant"],
    )
    # Bypass connector on running_giant so it starts locally in RUNNING.
    running_giant.has_failed_kv_load = True
    scheduler.add_request(running_giant)
    _step_scheduler(scheduler)

    scheduler.add_request(async_giant)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"running_giant": 192}
    assert async_giant.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert "async_giant" not in scheduler._warm_prefill_skip_counts


def test_priority_policy_preserves_order_and_respects_max_skips():
    """With priority scheduling, a skipped high-priority long request stays at
    the front of the waiting heap and is admitted after warm_prefill_max_skips."""
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=2048,
        warm_prefill_reserve_tokens=64,
        warm_prefill_max_skips=2,
        scheduling_policy="priority",
    )
    running_giant = create_requests(
        num_requests=1, num_tokens=1800, max_tokens=4, req_ids=["running_giant"]
    )[0]
    scheduler.add_request(running_giant)
    _step_scheduler(scheduler)

    high_prio_giant = create_requests(
        num_requests=1, num_tokens=1500, max_tokens=4, req_ids=["high_prio_giant"]
    )[0]
    high_prio_giant.priority = 0
    scheduler.add_request(high_prio_giant)

    for idx in range(1, 4):
        low_prio_warm = create_requests(
            num_requests=1, num_tokens=24, max_tokens=1, req_ids=[f"warm_{idx}"]
        )[0]
        low_prio_warm.priority = 10
        scheduler.add_request(low_prio_warm)
        out = _step_scheduler(scheduler)
        if idx <= 2:
            assert f"warm_{idx}" in out.num_scheduled_tokens
            assert "high_prio_giant" not in out.num_scheduled_tokens
            assert scheduler.waiting.peek_request().request_id == "high_prio_giant"
        else:
            assert "high_prio_giant" in out.num_scheduled_tokens
            assert "high_prio_giant" not in scheduler._warm_prefill_skip_counts
