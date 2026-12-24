# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the Dynamic SD batch-size schedule helpers."""

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config.speculative import (
    build_dynamic_prefill_schedule_lookup,
    build_dynamic_sd_schedule_lookup,
    get_dynamic_sd_k_to_max_batch_size,
    lookup_dynamic_prefill_k,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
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
    schedule: list[tuple[int, int, int]],
    *,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 8192,
    runtime_num_speculative_tokens: int = 3,
) -> Scheduler:
    base_scheduler = create_scheduler(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        num_speculative_tokens=runtime_num_speculative_tokens,
    )

    speculative_config = base_scheduler.vllm_config.speculative_config
    assert speculative_config is not None
    speculative_config.num_speculative_tokens_per_batch_size = schedule

    return Scheduler(
        vllm_config=base_scheduler.vllm_config,
        kv_cache_config=base_scheduler.kv_cache_config,
        block_size=base_scheduler.block_size,
        collect_stats=True,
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


def _make_prefill_lookup(
    schedule: list[tuple[int, int, int]],
    *,
    runtime_num_speculative_tokens: int = 3,
):
    return build_dynamic_prefill_schedule_lookup(
        num_speculative_tokens_per_prefill_tokens=schedule,
        vllm_num_speculative_tokens=runtime_num_speculative_tokens,
    )


def _make_scheduler_with_prefill_dsd(
    prefill_schedule: list[tuple[int, int, int]],
    *,
    batch_schedule: list[tuple[int, int, int]] | None = None,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 8192,
    runtime_num_speculative_tokens: int = 3,
) -> Scheduler:
    return create_scheduler(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        num_speculative_tokens=runtime_num_speculative_tokens,
        num_speculative_tokens_per_batch_size=batch_schedule,
        num_speculative_tokens_per_prefill_tokens=prefill_schedule,
    )


def _finish_step(scheduler: Scheduler, output) -> None:
    req_ids = list(output.num_scheduled_tokens.keys())
    sampled_token_ids = [
        [] if scheduler.requests[rid].is_prefill_chunk else [1] for rid in req_ids
    ]
    model_output = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled_token_ids,
    )
    scheduler.update_from_output(output, model_output)


def test_dynamic_prefill_sd_lookup_ranges_gaps_and_tail():
    lookup = _make_prefill_lookup(
        [(0, 511, 3), (1024, 2047, 1), (4096, 8192, 0)],
        runtime_num_speculative_tokens=3,
    )

    assert lookup_dynamic_prefill_k(lookup, 0) == 3
    assert lookup_dynamic_prefill_k(lookup, 511) == 3
    # Gap [512, 1023] carries forward previous K=3.
    assert lookup_dynamic_prefill_k(lookup, 512) == 3
    assert lookup_dynamic_prefill_k(lookup, 1023) == 3
    assert lookup_dynamic_prefill_k(lookup, 1024) == 1
    assert lookup_dynamic_prefill_k(lookup, 2047) == 1
    # Gap [2048, 4095] carries forward previous K=1.
    assert lookup_dynamic_prefill_k(lookup, 3000) == 1
    assert lookup_dynamic_prefill_k(lookup, 4096) == 0
    # Tail past 8192 carries forward final K=0.
    assert lookup_dynamic_prefill_k(lookup, 32768) == 0


def test_dynamic_prefill_sd_clamps_k_to_runtime_max():
    lookup = _make_prefill_lookup([(0, 1024, 5)], runtime_num_speculative_tokens=3)
    assert lookup_dynamic_prefill_k(lookup, 0) == 3
    assert lookup_dynamic_prefill_k(lookup, 2048) == 3


def test_dynamic_prefill_sd_validation_errors():
    with pytest.raises(ValueError, match="is required"):
        build_dynamic_prefill_schedule_lookup(None, vllm_num_speculative_tokens=3)
    with pytest.raises(ValueError, match="must not be empty"):
        _make_prefill_lookup([])
    with pytest.raises(ValueError, match="must start at 0"):
        _make_prefill_lookup([(1, 512, 3)])
    with pytest.raises(ValueError, match="non-overlapping and sorted"):
        _make_prefill_lookup([(0, 512, 3), (512, 1024, 1)])
    with pytest.raises(ValueError, match="values must be >= 0"):
        _make_prefill_lookup([(0, 512, -1)])
    with pytest.raises(ValueError, match="must be >= 0"):
        _make_prefill_lookup([(-1, 512, 3)])
    with pytest.raises(ValueError, match="not booleans"):
        _make_prefill_lookup([(False, 512, 3)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="must be >= 0"):
        lookup_dynamic_prefill_k(_make_prefill_lookup([(0, 512, 3)]), -1)


def test_get_dynamic_sd_k_to_max_batch_size_composition():
    # Prefill-only: every reachable K applies up to max_batch_size.
    assert get_dynamic_sd_k_to_max_batch_size(
        num_speculative_tokens_per_batch_size=None,
        num_speculative_tokens_per_prefill_tokens=[
            (0, 511, 3),
            (512, 2047, 1),
            (2048, 8192, 0),
        ],
        vllm_max_batch_size=32,
        vllm_num_speculative_tokens=3,
    ) == {3: 32, 1: 32, 0: 32}

    # Combined batch + prefill: min(k_batch, k_prefill).
    assert get_dynamic_sd_k_to_max_batch_size(
        num_speculative_tokens_per_batch_size=[(1, 8, 3), (9, 32, 2)],
        num_speculative_tokens_per_prefill_tokens=[
            (0, 511, 3),
            (512, 2047, 1),
            (2048, 8192, 0),
        ],
        vllm_max_batch_size=32,
        vllm_num_speculative_tokens=3,
    ) == {3: 8, 2: 32, 1: 32, 0: 32}

    # Tiers starting above max_num_batched_tokens are unreachable and skipped.
    assert get_dynamic_sd_k_to_max_batch_size(
        num_speculative_tokens_per_batch_size=None,
        num_speculative_tokens_per_prefill_tokens=[(0, 2047, 3), (2048, 8192, 2)],
        vllm_max_batch_size=32,
        vllm_num_speculative_tokens=3,
        max_num_batched_tokens=1024,
    ) == {3: 32}

    # Boundary: a tier starting exactly at max_num_batched_tokens is reachable.
    assert get_dynamic_sd_k_to_max_batch_size(
        num_speculative_tokens_per_batch_size=None,
        num_speculative_tokens_per_prefill_tokens=[(0, 2047, 3), (2048, 8192, 2)],
        vllm_max_batch_size=32,
        vllm_num_speculative_tokens=3,
        max_num_batched_tokens=2048,
    ) == {3: 32, 2: 32}

    # Unreachable prefill tier does not suppress K=2 produced by batch_schedule.
    assert get_dynamic_sd_k_to_max_batch_size(
        num_speculative_tokens_per_batch_size=[(1, 8, 3), (9, 32, 2)],
        num_speculative_tokens_per_prefill_tokens=[(0, 2047, 3), (2048, 8192, 1)],
        vllm_max_batch_size=32,
        vllm_num_speculative_tokens=3,
        max_num_batched_tokens=1024,
    ) == {3: 8, 2: 32}

    # Invalid unreachable tiers are still rejected during validation.
    with pytest.raises(ValueError, match="values must be >= 0"):
        build_dynamic_prefill_schedule_lookup(
            [(0, 2047, 3), (2048, 8192, -1)],
            vllm_num_speculative_tokens=3,
            max_num_batched_tokens=1024,
        )
    with pytest.raises(ValueError, match="max_num_batched_tokens must be > 0"):
        build_dynamic_prefill_schedule_lookup(
            [(0, 2047, 3)],
            vllm_num_speculative_tokens=3,
            max_num_batched_tokens=0,
        )


def test_scheduler_prefill_dsd_caps_k_during_prefill_and_restores_on_decode():
    scheduler = _make_scheduler_with_prefill_dsd(
        [(0, 511, 3), (512, 2047, 1), (2048, 8192, 0)],
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        runtime_num_speculative_tokens=3,
    )
    assert scheduler.dynamic_sd_prefill_lookup is not None

    # Heavy prefill step (2500 tokens >= 2048) -> K=0.
    heavy_reqs = create_requests(num_requests=1, num_tokens=2500)
    scheduler.add_request(heavy_reqs[0])
    out1 = scheduler.schedule()
    assert out1.num_spec_tokens_to_schedule == 0
    _finish_step(scheduler, out1)

    # Next step is pure decode (0 prefill tokens) -> restores full K=3.
    out2 = scheduler.schedule()
    assert out2.num_spec_tokens_to_schedule == 3
    _finish_step(scheduler, out2)

    # Moderate prefill alongside running decode (600 tokens in [512, 2047]) -> K=1.
    med_reqs = create_requests(num_requests=1, num_tokens=600)
    med_reqs[0].request_id = "med-req"
    scheduler.add_request(med_reqs[0])
    out3 = scheduler.schedule()
    assert out3.num_spec_tokens_to_schedule == 1
    _finish_step(scheduler, out3)

    # Both requests now decoding (0 prefill tokens) -> restores full K=3.
    out4 = scheduler.schedule()
    assert out4.num_spec_tokens_to_schedule == 3


def test_scheduler_prefill_dsd_counts_running_chunked_prefill():
    scheduler = _make_scheduler_with_prefill_dsd(
        [(0, 511, 3), (512, 1023, 1), (1024, 8192, 0)],
        max_num_seqs=8,
        max_num_batched_tokens=1200,
        runtime_num_speculative_tokens=3,
    )
    # 1800-token prompt splits into chunk 1 (1200 -> K=0) and chunk 2 (600 -> K=1).
    reqs = create_requests(num_requests=1, num_tokens=1800)
    scheduler.add_request(reqs[0])
    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens[reqs[0].request_id] == 1200
    assert out1.num_spec_tokens_to_schedule == 0
    _finish_step(scheduler, out1)

    # Second chunk runs as a scheduled_running_req with is_prefill_chunk=True.
    out2 = scheduler.schedule()
    assert out2.num_scheduled_tokens[reqs[0].request_id] == 600
    assert out2.num_spec_tokens_to_schedule == 1
    _finish_step(scheduler, out2)

    # Now pure decode -> K=3.
    out3 = scheduler.schedule()
    assert out3.num_spec_tokens_to_schedule == 3


def test_scheduler_combines_batch_and_prefill_dsd_with_min():
    scheduler = _make_scheduler_with_prefill_dsd(
        [(0, 511, 3), (512, 2047, 1), (2048, 8192, 0)],
        batch_schedule=[(1, 2, 3), (3, 16, 2)],
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        runtime_num_speculative_tokens=3,
    )
    # 4 requests x 150 tokens = 600 prefill tokens -> k_batch=2, k_prefill=1 -> min=1.
    reqs = create_requests(num_requests=4, num_tokens=150)
    for r in reqs:
        scheduler.add_request(r)
    out1 = scheduler.schedule()
    assert out1.num_spec_tokens_to_schedule == 1
    _finish_step(scheduler, out1)

    # Pure decode at batch size 4 -> k_batch=2, k_prefill=3 -> min=2.
    out2 = scheduler.schedule()
    assert out2.num_spec_tokens_to_schedule == 2


@pytest.mark.parametrize(
    ("model", "keeps_schedule"),
    [
        ("facebook/opt-125m", True),
        ("ibm-research/PowerMoE-3b", False),
    ],
    ids=["dense", "moe"],
)
def test_dynamic_prefill_sd_with_data_parallel(model: str, keeps_schedule: bool):
    scheduler = create_scheduler(
        model=model,
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        num_speculative_tokens=3,
        num_speculative_tokens_per_prefill_tokens=[(0, 511, 3), (512, 4096, 0)],
        data_parallel_size=2,
    )
    speculative_config = scheduler.vllm_config.speculative_config
    assert speculative_config is not None
    assert (
        speculative_config.num_speculative_tokens_per_prefill_tokens is not None
    ) is keeps_schedule
    out = _add_requests_and_schedule(scheduler, 1, num_tokens=600)
    assert out.num_spec_tokens_to_schedule == (0 if keeps_schedule else 3)
