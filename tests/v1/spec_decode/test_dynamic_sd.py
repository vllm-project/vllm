# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the Dynamic SD batch-size schedule helpers."""

import math

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config.speculative import (
    SpeculativeConfig,
    build_dynamic_sd_acceptance_caps,
    build_dynamic_sd_schedule_lookup,
    get_dynamic_sd_max_batch_size_per_k,
    validate_and_normalize_dynamic_sd_acceptance_schedule,
)
from vllm.v1.core.sched.dynamic_sd import DynamicSDAcceptanceCap
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.structured_output import StructuredOutputManager


def _make_lookup(
    num_speculative_tokens_per_batch_size: list[tuple[int, int, int]],
    *,
    max_batch_size: int = 256,
    runtime_num_speculative_tokens: int = 3,
) -> list[int]:
    return build_dynamic_sd_schedule_lookup(
        num_speculative_tokens_per_batch_size=num_speculative_tokens_per_batch_size,
        vllm_max_batch_size=max_batch_size,
        vllm_num_speculative_tokens=runtime_num_speculative_tokens,
    )


def _make_scheduler_with_dynamic_sd(
    schedule: list[tuple[int, int, int]] | None,
    *,
    acceptance_caps: list[tuple[float, int]] | None = None,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 8192,
    runtime_num_speculative_tokens: int = 3,
    collect_stats: bool = True,
    async_scheduling: bool = False,
) -> Scheduler:
    base_scheduler = create_scheduler(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        num_speculative_tokens=runtime_num_speculative_tokens,
        async_scheduling=async_scheduling,
    )

    speculative_config = base_scheduler.vllm_config.speculative_config
    assert speculative_config is not None
    speculative_config.num_speculative_tokens_per_batch_size = schedule
    speculative_config.num_speculative_tokens_per_draft_acceptance_rate = (
        acceptance_caps
    )

    return type(base_scheduler)(
        vllm_config=base_scheduler.vllm_config,
        kv_cache_config=base_scheduler.kv_cache_config,
        block_size=base_scheduler.block_size,
        collect_stats=collect_stats,
        structured_output_manager=StructuredOutputManager(base_scheduler.vllm_config),
    )


def _add_requests_and_schedule(
    scheduler: Scheduler, num_requests: int, *, num_tokens: int = 10
):
    requests = create_requests(num_requests=num_requests, num_tokens=num_tokens)
    for request in requests:
        scheduler.add_request(request)
    return scheduler.schedule()


def test_dynamic_sd_uses_batch_size_schedule():
    dynamic_sd_lookup = _make_lookup(
        [
            (1, 16, 3),
            (32, 128, 2),
            (256, 2048, 0),
        ]
    )

    assert dynamic_sd_lookup[1] == 3
    assert dynamic_sd_lookup[16] == 3
    assert dynamic_sd_lookup[17] == 3
    assert dynamic_sd_lookup[31] == 3
    assert dynamic_sd_lookup[32] == 2
    assert dynamic_sd_lookup[128] == 2
    assert dynamic_sd_lookup[129] == 2
    assert dynamic_sd_lookup[255] == 2
    assert dynamic_sd_lookup[256] == 0


def test_dynamic_sd_requires_schedule_starting_at_batch_size_one():
    with pytest.raises(ValueError, match="must start at 1"):
        _make_lookup([(2, 16, 3)])


def test_dynamic_sd_clamps_k_to_runtime_max():
    dynamic_sd_lookup = _make_lookup(
        [(1, 256, 4)],
        runtime_num_speculative_tokens=3,
    )

    assert dynamic_sd_lookup[1] == 3
    assert dynamic_sd_lookup[256] == 3


def test_dynamic_sd_rejects_invalid_schedule_entry():
    with pytest.raises(ValueError, match="3-item sequence"):
        _make_lookup([(1, 16, 3), (32, 64)])  # type: ignore[list-item]


def test_dynamic_sd_rejects_overlapping_ranges():
    with pytest.raises(ValueError, match="non-overlapping and sorted"):
        _make_lookup([(1, 16, 3), (16, 32, 2)])


def test_dynamic_sd_rejects_negative_k():
    with pytest.raises(ValueError, match="values must be >= 0"):
        _make_lookup([(1, 16, -1)])


def test_dynamic_sd_rejects_empty_schedule():
    with pytest.raises(ValueError, match="must not be empty"):
        _make_lookup([])


def test_dynamic_sd_requires_schedule_config():
    with pytest.raises(
        ValueError, match="num_speculative_tokens_per_batch_size is required"
    ):
        build_dynamic_sd_schedule_lookup(
            None,
            vllm_max_batch_size=256,
            vllm_num_speculative_tokens=3,
        )


def test_dynamic_sd_lookup_rejects_invalid_batch_size_queries():
    dynamic_sd_lookup = _make_lookup([(1, 256, 3)])

    assert dynamic_sd_lookup[0] == 0
    with pytest.raises(IndexError):
        _ = dynamic_sd_lookup[257]


def test_scheduler_initializes_dynamic_sd_lookup_from_speculative_config():
    scheduler = _make_scheduler_with_dynamic_sd(
        [(1, 16, 3), (64, 128, 2), (256, 4096, 0)],
        runtime_num_speculative_tokens=3,
    )

    assert scheduler.dynamic_sd_lookup is not None
    assert scheduler.num_spec_tokens == 3


def test_scheduler_uses_dsd_k_based_on_number_of_scheduled_requests():
    test_cases = [
        (4, 3),
        (64, 2),
        (256, 0),
    ]

    for num_requests, expected_k in test_cases:
        scheduler = _make_scheduler_with_dynamic_sd(
            [(1, 16, 3), (64, 128, 2), (256, 4096, 0)],
            max_num_seqs=num_requests,
            max_num_batched_tokens=num_requests * 10,
            runtime_num_speculative_tokens=3,
        )
        output = _add_requests_and_schedule(scheduler, num_requests)

        assert len(output.num_scheduled_tokens) == num_requests
        assert output.num_spec_tokens_to_schedule == expected_k


def test_scheduler_clamps_dsd_k_to_runtime_num_speculative_tokens():
    scheduler = _make_scheduler_with_dynamic_sd(
        [(1, 256, 5)],
        max_num_seqs=16,
        max_num_batched_tokens=160,
        runtime_num_speculative_tokens=3,
    )
    output = _add_requests_and_schedule(scheduler, 16)

    assert len(output.num_scheduled_tokens) == 16
    assert output.num_spec_tokens_to_schedule == 3


def test_scheduler_falls_back_to_static_k_when_dsd_not_configured():
    scheduler = create_scheduler(
        max_num_seqs=4,
        max_num_batched_tokens=40,
        num_speculative_tokens=3,
    )
    output = _add_requests_and_schedule(scheduler, 4)

    assert scheduler.dynamic_sd_lookup is None
    assert output.num_spec_tokens_to_schedule == 3


@pytest.mark.parametrize(
    ("model", "keeps_schedule"),
    [
        # Dense DP ranks run as independent engines with no DP collectives.
        ("facebook/opt-125m", True),
        # MoE DP ranks step in lockstep, so their K must match.
        ("ibm-research/PowerMoE-3b", False),
    ],
    ids=["dense", "moe"],
)
def test_dynamic_sd_with_data_parallel(model: str, keeps_schedule: bool):
    scheduler = create_scheduler(
        model=model,
        max_num_seqs=256,
        max_num_batched_tokens=2560,
        num_speculative_tokens=3,
        num_speculative_tokens_per_batch_size=[
            (1, 16, 3),
            (64, 128, 2),
            (256, 4096, 0),
        ],
        data_parallel_size=2,
    )

    speculative_config = scheduler.vllm_config.speculative_config
    assert speculative_config is not None
    assert (speculative_config.num_speculative_tokens_per_batch_size is not None) is (
        keeps_schedule
    )

    output = _add_requests_and_schedule(scheduler, 256)
    assert len(output.num_scheduled_tokens) == 256
    # The schedule drafts 0 tokens at batch size 256; the static K is 3.
    assert output.num_spec_tokens_to_schedule == (0 if keeps_schedule else 3)


def test_scheduler_uses_static_k_when_no_requests_are_scheduled():
    scheduler = _make_scheduler_with_dynamic_sd(
        [(1, 16, 3), (64, 128, 2), (256, 4096, 0)],
        runtime_num_speculative_tokens=3,
    )
    output = scheduler.schedule()

    assert len(output.num_scheduled_tokens) == 0
    assert output.num_spec_tokens_to_schedule == 3


def test_scheduler_rejects_bad_dsd_config_at_construction():
    with pytest.raises(ValueError, match="must start at 1"):
        _make_scheduler_with_dynamic_sd([(2, 16, 3)])


def test_scheduler_passes_max_num_seqs_as_dsd_runtime_batch_limit():
    scheduler = _make_scheduler_with_dynamic_sd(
        [(1, 16, 3), (64, 128, 2), (256, 4096, 0)],
        max_num_seqs=16,
        max_num_batched_tokens=160,
        runtime_num_speculative_tokens=3,
    )
    output = _add_requests_and_schedule(scheduler, 16)

    assert scheduler.dynamic_sd_lookup is not None
    assert len(scheduler.dynamic_sd_lookup) == 17
    assert len(output.num_scheduled_tokens) == 16
    assert output.num_spec_tokens_to_schedule == 3


def test_acceptance_schedule_validation_and_normalization():
    normalized = validate_and_normalize_dynamic_sd_acceptance_schedule(
        [[0, 3], [0.75, 5], [0.9, 7]]
    )
    assert normalized == [(0.0, 3), (0.75, 5), (0.9, 7)]
    assert build_dynamic_sd_acceptance_caps(
        normalized, vllm_num_speculative_tokens=5
    ) == [(0.0, 3), (0.75, 5), (0.9, 5)]


@pytest.mark.parametrize(
    ("schedule", "match"),
    [
        (None, "is required"),
        ((0.0, 3), "must be a non-empty list"),
        ([], "must not be empty"),
        ([(0.0, 3, 1)], "2-item sequence"),
        ([(True, 3)], "must be numbers"),
        ([(-0.1, 3)], "must be in \\[0.0, 1.0\\]"),
        ([(1.1, 3)], "must be in \\[0.0, 1.0\\]"),
        ([(math.nan, 3)], "must be in \\[0.0, 1.0\\]"),
        ([(math.inf, 3)], "must be in \\[0.0, 1.0\\]"),
        ([(0.0, True)], "must be an integer"),
        ([(0.0, 2.5)], "must be an integer"),
        ([(0.0, 0)], "must be >= 1"),
        ([(0.0, -1)], "must be >= 1"),
        ([(0.5, 3)], "must be 0.0"),
        ([(0.0, 3), (0.5, 5), (0.5, 7)], "strictly ascending"),
        ([(0.0, 3), (0.9, 7), (0.75, 5)], "strictly ascending"),
    ],
)
def test_acceptance_schedule_rejects_invalid_configs(schedule, match: str):
    with pytest.raises(ValueError, match=match):
        validate_and_normalize_dynamic_sd_acceptance_schedule(schedule)


def test_build_dynamic_sd_acceptance_caps_requires_positive_max_k():
    with pytest.raises(ValueError, match="vllm_num_speculative_tokens must be > 0"):
        build_dynamic_sd_acceptance_caps([(0.0, 1)], vllm_num_speculative_tokens=0)


def test_speculative_config_acceptance_rate_integration():
    cfg = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=7,
        num_speculative_tokens_per_draft_acceptance_rate=[[0.0, 3], [0.9, 7]],
    )
    assert cfg.uses_dynamic_speculative_decoding()
    assert cfg.num_speculative_tokens_per_draft_acceptance_rate == [(0.0, 3), (0.9, 7)]

    base_cfg = SpeculativeConfig(method="ngram", num_speculative_tokens=7)
    assert not base_cfg.uses_dynamic_speculative_decoding()
    assert cfg.compile_factors() == base_cfg.compile_factors()

    with pytest.raises(ValueError, match="must be 0.0"):
        SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=7,
            num_speculative_tokens_per_draft_acceptance_rate=[(0.5, 3)],
        )

    skipped = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=7,
        prefill_skip_draft_verification=True,
        num_speculative_tokens_per_draft_acceptance_rate=[(0.0, 3), (0.9, 7)],
    )
    assert skipped.num_speculative_tokens_per_draft_acceptance_rate is None
    assert not skipped.uses_dynamic_speculative_decoding()


def test_get_dynamic_sd_max_batch_size_per_k():
    # Combined batch-size schedule + acceptance caps (issue #79347 example).
    assert get_dynamic_sd_max_batch_size_per_k(
        [(1, 64, 7), (65, 128, 3), (129, 512, 0)],
        [(0.0, 3), (0.75, 5), (0.9, 7)],
        vllm_max_batch_size=512,
        vllm_num_speculative_tokens=7,
    ) == {7: 64, 5: 64, 3: 128, 0: 512}

    # Standalone acceptance caps without a batch-size schedule.
    assert get_dynamic_sd_max_batch_size_per_k(
        None,
        [(0.0, 2), (0.8, 9)],
        vllm_max_batch_size=64,
        vllm_num_speculative_tokens=5,
    ) == {2: 64, 5: 64}


def test_acceptance_cap_cold_start_and_zero_drafts():
    capper = DynamicSDAcceptanceCap(
        [(0.0, 3), (0.75, 5), (0.9, 7)],
        vllm_num_speculative_tokens=7,
        min_drafts=8,
    )
    assert capper.acceptance_rate is None
    assert capper.num_drafts == 0
    assert capper.cap(7) == 7
    assert capper.cap(3) == 3
    assert capper.cap(0) == 0

    # Zero-draft steps are no-ops.
    capper.observe(0, 0)
    assert capper.acceptance_rate is None
    assert capper.num_drafts == 0

    # Below min_drafts, even 0% acceptance does not prematurely throttle K.
    capper.observe(7, 0)
    assert capper.acceptance_rate == 0.0
    assert capper.num_drafts == 7
    assert capper.cap(7) == 7

    # Reaching min_drafts activates the cap.
    capper.observe(1, 0)
    assert capper.num_drafts == 8
    assert capper.cap(7) == 3
    assert capper.cap(2) == 2
    assert capper.cap(0) == 0

    # When max tier is below runtime K, cold start still respects the max tier
    # so runtime K stays within captured CUDA graphs.
    tight_capper = DynamicSDAcceptanceCap(
        [(0.0, 2), (0.9, 4)],
        vllm_num_speculative_tokens=7,
        min_drafts=8,
    )
    assert tight_capper.cap(7) == 4


def test_acceptance_cap_ema_accuracy_boundary_and_batch_invariance():
    capper_batched = DynamicSDAcceptanceCap(
        [(0.0, 3), (0.75, 5), (0.9, 7)],
        vllm_num_speculative_tokens=7,
        min_drafts=4,
    )
    capper_stepwise = DynamicSDAcceptanceCap(
        [(0.0, 3), (0.75, 5), (0.9, 7)],
        vllm_num_speculative_tokens=7,
        min_drafts=4,
    )

    # Constant 0.75 stream must not drift below the exact 0.75 threshold.
    for _ in range(50):
        capper_batched.observe(4, 3)
    assert capper_batched.acceptance_rate == 0.75
    assert capper_batched.cap(7) == 5

    # Batching identical-rate observations matches step-by-step EMA updates.
    capper_batched = DynamicSDAcceptanceCap(
        [(0.0, 3), (0.75, 5), (0.9, 7)],
        vllm_num_speculative_tokens=7,
        min_drafts=1,
    )
    capper_batched.observe(10, 10)
    capper_batched.observe(10, 0)

    for _ in range(10):
        capper_stepwise.observe(1, 1)
    for _ in range(10):
        capper_stepwise.observe(1, 0)

    assert capper_batched.acceptance_rate == pytest.approx(
        capper_stepwise.acceptance_rate
    )


def test_acceptance_cap_low_high_and_recovery():
    capper = DynamicSDAcceptanceCap(
        [(0.0, 3), (0.75, 5), (0.9, 7)],
        vllm_num_speculative_tokens=7,
        min_drafts=16,
    )

    # High-acceptance workload (~0.95) keeps K=7.
    for _ in range(20):
        capper.observe(20, 19)
    assert capper.acceptance_rate == pytest.approx(0.95)
    assert capper.cap(7) == 7

    # Medium-acceptance workload (~0.80) caps K=7 -> 5, leaves K=3 unchanged.
    for _ in range(20):
        capper.observe(10, 8)
    assert capper.acceptance_rate is not None
    assert 0.75 <= capper.acceptance_rate < 0.9
    assert capper.cap(7) == 5
    assert capper.cap(3) == 3

    # Low-acceptance workload (~0.50) drops cap to 3.
    for _ in range(20):
        capper.observe(10, 5)
    assert capper.acceptance_rate is not None
    assert capper.acceptance_rate < 0.75
    assert capper.cap(7) == 3

    # Recovery: when acceptance improves back to 1.0, cap rises back to 5 then 7.
    seen_caps: list[int] = []
    for _ in range(20):
        capper.observe(8, 8)
        seen_caps.append(capper.cap(7))
    assert 5 in seen_caps
    assert seen_caps[-1] == 7


def test_acceptance_cap_rejects_invalid_hyperparams():
    with pytest.raises(ValueError, match="decay must be in"):
        DynamicSDAcceptanceCap([(0.0, 1)], vllm_num_speculative_tokens=3, decay=1.0)
    with pytest.raises(ValueError, match="decay must be in"):
        DynamicSDAcceptanceCap([(0.0, 1)], vllm_num_speculative_tokens=3, decay=0.0)
    with pytest.raises(ValueError, match="min_drafts must be >= 1"):
        DynamicSDAcceptanceCap([(0.0, 1)], vllm_num_speculative_tokens=3, min_drafts=0)


def _step_scheduler_with_drafts(
    scheduler: Scheduler,
    *,
    accepted_per_req: list[int] | None = None,
    num_drafted_tokens_per_req: list[int] | None = None,
):
    output = scheduler.schedule()
    req_ids = list(output.num_scheduled_tokens)
    sampled_token_ids = [
        [1] * (1 + (accepted_per_req[i] if accepted_per_req is not None else 0))
        for i in range(len(req_ids))
    ]
    model_output = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled_token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        num_drafted_tokens_per_req=num_drafted_tokens_per_req,
        num_verified_tokens_per_req=num_drafted_tokens_per_req,
    )
    scheduler.update_from_output(output, model_output)
    k = output.num_spec_tokens_to_schedule
    if not scheduler.scheduler_config.async_scheduling and k > 0:
        scheduler.update_draft_token_ids(
            DraftTokenIds(req_ids=req_ids, draft_token_ids=[[2] * k for _ in req_ids])
        )
    return output


@pytest.mark.parametrize("collect_stats", [True, False])
def test_scheduler_caps_k_by_acceptance_and_recovers(collect_stats: bool):
    scheduler = _make_scheduler_with_dynamic_sd(
        [(1, 4, 7), (5, 8, 3), (9, 16, 0)],
        acceptance_caps=[(0.0, 3), (0.75, 5), (0.9, 7)],
        max_num_seqs=16,
        max_num_batched_tokens=8192,
        runtime_num_speculative_tokens=7,
        collect_stats=collect_stats,
    )
    for req in create_requests(num_requests=4, num_tokens=4, max_tokens=200):
        scheduler.add_request(req)

    # Step 1 is prefill (no drafts scheduled): cold start keeps K=7 and does not
    # record any draft observations.
    prefill_out = _step_scheduler_with_drafts(scheduler)
    assert prefill_out.num_spec_tokens_to_schedule == 7
    assert scheduler.dynamic_sd_acceptance_cap is not None
    assert scheduler.dynamic_sd_acceptance_cap.num_drafts == 0

    # Feed 4 steps of 0 accepted drafts (16 first-draft observations total):
    # once min_drafts=16 is reached, the cap drops K from 7 to 3.
    for _ in range(4):
        _step_scheduler_with_drafts(scheduler, accepted_per_req=[0, 0, 0, 0])
    low_out = _step_scheduler_with_drafts(scheduler, accepted_per_req=[0, 0, 0, 0])
    assert low_out.num_spec_tokens_to_schedule == 3

    # High concurrency (10 requests -> batch-size tier K=0) still produces K=0
    # and does not disturb the tracked acceptance rate while K=0.
    extra_reqs = create_requests(
        num_requests=6,
        num_tokens=4,
        max_tokens=1,
        req_ids=[f"hi_{i}" for i in range(6)],
    )
    for req in extra_reqs:
        scheduler.add_request(req)
    prev_drafts = scheduler.dynamic_sd_acceptance_cap.num_drafts
    zero_out = _step_scheduler_with_drafts(scheduler)
    assert len(zero_out.num_scheduled_tokens) == 10
    assert zero_out.num_spec_tokens_to_schedule == 0
    # The 4 running requests had drafts from the prior step; the 6 new prefill
    # requests did not, and extra_reqs finished at max_tokens=1.
    assert scheduler.dynamic_sd_acceptance_cap.num_drafts == prev_drafts + 4

    # Now all 4 remaining requests accept their first draft token repeatedly:
    # K recovers from 3 -> 5 -> 7.
    observed_ks: list[int] = []
    for _ in range(40):
        out = _step_scheduler_with_drafts(scheduler, accepted_per_req=[1, 1, 1, 1])
        observed_ks.append(out.num_spec_tokens_to_schedule)
    assert 5 in observed_ks
    assert observed_ks[-1] == 7


def test_scheduler_standalone_acceptance_cap_without_batch_schedule():
    scheduler = _make_scheduler_with_dynamic_sd(
        None,
        acceptance_caps=[(0.0, 2), (0.8, 5)],
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        runtime_num_speculative_tokens=5,
    )
    assert scheduler.dynamic_sd_lookup is None
    assert scheduler.dynamic_sd_acceptance_cap is not None

    for req in create_requests(num_requests=4, num_tokens=4, max_tokens=100):
        scheduler.add_request(req)

    # Prefill step stays at cold-start cap 5.
    out = _step_scheduler_with_drafts(scheduler)
    assert out.num_spec_tokens_to_schedule == 5

    # Low acceptance drops static K=5 to 2.
    for _ in range(4):
        _step_scheduler_with_drafts(scheduler, accepted_per_req=[0, 0, 0, 0])
    out = _step_scheduler_with_drafts(scheduler, accepted_per_req=[0, 0, 0, 0])
    assert out.num_spec_tokens_to_schedule == 2


def test_async_scheduler_ignores_zero_drafted_requests():
    scheduler = _make_scheduler_with_dynamic_sd(
        [(1, 8, 5)],
        acceptance_caps=[(0.0, 2), (0.8, 5)],
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        runtime_num_speculative_tokens=5,
        async_scheduling=True,
    )
    for req in create_requests(num_requests=4, num_tokens=4, max_tokens=100):
        scheduler.add_request(req)

    # Step 1 (prefill): async scheduler sets placeholder spec tokens for step 2.
    _step_scheduler_with_drafts(scheduler)
    assert scheduler.dynamic_sd_acceptance_cap is not None
    assert scheduler.dynamic_sd_acceptance_cap.num_drafts == 0

    # Step 2: worker reports 0 actually drafted tokens for all 4 requests despite
    # placeholders — must not count as rejected drafts.
    _step_scheduler_with_drafts(
        scheduler,
        accepted_per_req=[0, 0, 0, 0],
        num_drafted_tokens_per_req=[0, 0, 0, 0],
    )
    assert scheduler.dynamic_sd_acceptance_cap.num_drafts == 0
    assert scheduler.dynamic_sd_acceptance_cap.acceptance_rate is None

    # Step 3: worker reports 2 requests drafted (1 accepted, 1 rejected) and 2
    # requests with 0 drafts -> rate is 0.5 over 2 observations.
    _step_scheduler_with_drafts(
        scheduler,
        accepted_per_req=[1, 0, 0, 0],
        num_drafted_tokens_per_req=[5, 5, 0, 0],
    )
    assert scheduler.dynamic_sd_acceptance_cap.num_drafts == 2
    assert scheduler.dynamic_sd_acceptance_cap.acceptance_rate == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("model", "keeps_schedule"),
    [
        ("facebook/opt-125m", True),
        ("ibm-research/PowerMoE-3b", False),
    ],
    ids=["dense", "moe"],
)
def test_dynamic_sd_acceptance_cap_with_data_parallel(model: str, keeps_schedule: bool):
    scheduler = create_scheduler(
        model=model,
        max_num_seqs=16,
        max_num_batched_tokens=2560,
        num_speculative_tokens=5,
        num_speculative_tokens_per_draft_acceptance_rate=[(0.0, 2), (0.8, 5)],
        data_parallel_size=2,
    )

    speculative_config = scheduler.vllm_config.speculative_config
    assert speculative_config is not None
    assert (
        speculative_config.num_speculative_tokens_per_draft_acceptance_rate is not None
    ) is keeps_schedule
    assert (scheduler.dynamic_sd_acceptance_cap is not None) is keeps_schedule
