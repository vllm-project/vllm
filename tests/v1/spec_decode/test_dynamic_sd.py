# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for Dynamic SD batch-size and KV-cache schedules."""

import math

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config.speculative import (
    SpeculativeConfig,
    build_dynamic_kv_schedule_lookup,
    build_dynamic_sd_schedule_lookup,
    get_dynamic_sd_k_to_max_batch_size,
    lookup_dynamic_kv_k,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.scheduler import Scheduler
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


def test_dynamic_kv_schedule_lookup_boundaries_and_carry_forward():
    kv_lookup = build_dynamic_kv_schedule_lookup(
        [(0.0, 0.7, 15), (0.7, 0.85, 7), (0.85, 1.0, 0)],
        vllm_num_speculative_tokens=15,
    )

    assert lookup_dynamic_kv_k(kv_lookup, 0.0) == 15
    assert lookup_dynamic_kv_k(kv_lookup, 0.29) == 15
    assert lookup_dynamic_kv_k(kv_lookup, 0.699) == 15
    assert lookup_dynamic_kv_k(kv_lookup, 0.7) == 7
    assert lookup_dynamic_kv_k(kv_lookup, 0.849) == 7
    assert lookup_dynamic_kv_k(kv_lookup, 0.85) == 0
    assert lookup_dynamic_kv_k(kv_lookup, 1.0) == 0
    # Out-of-bounds float drift clamps cleanly.
    assert lookup_dynamic_kv_k(kv_lookup, -0.05) == 15
    assert lookup_dynamic_kv_k(kv_lookup, 1.05) == 0

    # Gaps and tails carry forward the previous K, clamped to runtime max K.
    gapped = build_dynamic_kv_schedule_lookup(
        [(0.0, 0.5, 20), (0.8, 0.9, 4)],
        vllm_num_speculative_tokens=15,
    )
    assert lookup_dynamic_kv_k(gapped, 0.0) == 15
    assert lookup_dynamic_kv_k(gapped, 0.65) == 15
    assert lookup_dynamic_kv_k(gapped, 0.8) == 4
    assert lookup_dynamic_kv_k(gapped, 0.98) == 4


@pytest.mark.parametrize(
    "boundary,usage,expected_k",
    [
        (0.6875, math.nextafter(11 / 16, 0.0), 4),
        (0.6875, 11 / 16, 0),
        (0.3125, 0.312, 4),
        (0.3125, math.nextafter(0.3125, 0.0), 4),
        (0.3125, 0.3125, 0),
    ],
)
def test_dynamic_kv_schedule_preserves_exact_off_grid_boundaries(
    boundary, usage, expected_k
):
    kv_lookup = build_dynamic_kv_schedule_lookup(
        [(0.0, boundary, 4), (boundary, 1.0, 0)],
        vllm_num_speculative_tokens=4,
    )
    assert lookup_dynamic_kv_k(kv_lookup, usage) == expected_k


def test_dynamic_kv_schedule_excludes_shadowed_caps():
    kv_lookup = build_dynamic_kv_schedule_lookup(
        [(0.0, 0.5, 4), (0.5, 0.5, 2), (0.5, 1.0, 0)],
        vllm_num_speculative_tokens=4,
    )
    assert lookup_dynamic_kv_k(kv_lookup, 0.5) == 0
    assert kv_lookup.caps == (4, 0)


@pytest.mark.parametrize(
    "schedule,error",
    [
        (None, "is required"),
        ([], "must not be empty"),
        ([(0.0, 1.0)], "3-item sequence"),
        ([(0.1, 1.0, 4)], "must start at 0.0"),
        ([(0.0, 1.2, 4)], r"within \[0.0, 1.0\]"),
        ([(0.0, 0.7, 8), (0.65, 1.0, 0)], "non-overlapping and sorted"),
        ([(0.0, 1.0, -1)], "values must be >= 0"),
        ([(0.0, 1.0, True)], "must be integers"),
        ([(0.0, 1.0, 3.5)], "must be integers"),
        ([(0.0, None, 4)], "must be numeric"),
        ([(0.0, float("nan"), 4)], "must be finite"),
    ],
)
def test_dynamic_kv_schedule_validation_errors(schedule, error):
    with pytest.raises(ValueError, match=error):
        build_dynamic_kv_schedule_lookup(schedule, vllm_num_speculative_tokens=8)


def test_dynamic_sd_reachable_k_to_max_batch_size():
    # KV-only schedule: every configured K is reachable up to max_batch_size.
    kv_only = get_dynamic_sd_k_to_max_batch_size(
        num_speculative_tokens_per_batch_size=None,
        num_speculative_tokens_per_kv_usage=[
            (0.0, 0.7, 7),
            (0.7, 0.9, 3),
            (0.9, 1.0, 0),
        ],
        vllm_max_batch_size=64,
        vllm_num_speculative_tokens=7,
    )
    assert kv_only == {0: 64, 3: 64, 7: 64}

    # Combined batch + KV schedules: min(k_batch, k_kv) preserves exact widest B.
    combined = get_dynamic_sd_k_to_max_batch_size(
        num_speculative_tokens_per_batch_size=[(1, 16, 7), (17, 64, 3)],
        num_speculative_tokens_per_kv_usage=[
            (0.0, 0.7, 7),
            (0.7, 0.9, 2),
            (0.9, 1.0, 0),
        ],
        vllm_max_batch_size=64,
        vllm_num_speculative_tokens=7,
    )
    assert combined == {0: 64, 2: 64, 3: 64, 7: 16}


def test_scheduler_scales_k_by_live_kv_cache_usage():
    # Small block pool (20 blocks -> 19 usable, block_size=16) so 32-token
    # requests (2 blocks each) drive live KV usage across 0.4 and 0.7:
    # 1 req -> 2/19 (~10.5%), 4 reqs -> 8/19 (~42.1%), 7 reqs -> 14/19 (~73.7%).
    kv_schedule = [(0.0, 0.4, 8), (0.4, 0.7, 4), (0.7, 1.0, 0)]
    for num_requests, expected_k in [(1, 8), (4, 4), (7, 0)]:
        scheduler = create_scheduler(
            max_num_seqs=16,
            max_num_batched_tokens=1024,
            num_blocks=20,
            block_size=16,
            num_speculative_tokens=8,
            num_speculative_tokens_per_kv_usage=kv_schedule,
        )
        assert scheduler.dynamic_sd_kv_lookup is not None
        assert scheduler.dynamic_sd_lookup is None
        output = _add_requests_and_schedule(scheduler, num_requests, num_tokens=32)
        assert len(output.num_scheduled_tokens) == num_requests
        assert output.num_spec_tokens_to_schedule == expected_k


@pytest.mark.parametrize("num_requests,expected_k", [(10, 4), (11, 0)])
def test_scheduler_switches_at_exact_eleven_sixteenths_kv_usage(
    num_requests, expected_k
):
    scheduler = create_scheduler(
        max_num_seqs=16,
        max_num_batched_tokens=1024,
        num_blocks=17,
        block_size=16,
        num_speculative_tokens=4,
        num_speculative_tokens_per_kv_usage=[(0.0, 0.6875, 4), (0.6875, 1.0, 0)],
    )
    output = _add_requests_and_schedule(scheduler, num_requests, num_tokens=16)
    assert scheduler.kv_cache_manager.usage == num_requests / 16
    assert output.num_spec_tokens_to_schedule == expected_k


@pytest.mark.parametrize(
    "cutoff,num_requests,expected_k",
    [
        (0.1, 1, 0),
        (0.2, 1, 4),
        (0.2, 2, 0),
        (0.3, 2, 4),
        (0.3, 3, 0),
    ],
)
def test_scheduler_switches_at_exact_decimal_kv_usage(
    cutoff, num_requests, expected_k
):
    # 11 blocks (10 usable after the null block) hit exact tenths where
    # `1.0 - free / total` drifts below 0.1 and 0.2 in IEEE-754 float.
    scheduler = create_scheduler(
        max_num_seqs=16,
        max_num_batched_tokens=1024,
        num_blocks=11,
        block_size=16,
        num_speculative_tokens=4,
        num_speculative_tokens_per_kv_usage=[(0.0, cutoff, 4), (cutoff, 1.0, 0)],
    )
    output = _add_requests_and_schedule(scheduler, num_requests, num_tokens=16)
    assert scheduler.kv_cache_manager.usage == num_requests / 10
    assert output.num_spec_tokens_to_schedule == expected_k


@pytest.mark.parametrize(
    "num_requests,num_tokens,expected_k",
    [
        (3, 16, 4),  # 3/19 blocks in use, so the batch cap wins.
        (6, 32, 2),  # 12/19 blocks in use, so the KV cap wins.
    ],
)
def test_scheduler_composes_batch_size_and_kv_usage_with_min(
    num_requests, num_tokens, expected_k
):
    scheduler = create_scheduler(
        max_num_seqs=16,
        max_num_batched_tokens=1024,
        num_blocks=20,
        block_size=16,
        num_speculative_tokens=8,
        num_speculative_tokens_per_batch_size=[(1, 2, 8), (3, 16, 4)],
        num_speculative_tokens_per_kv_usage=[(0.0, 0.5, 8), (0.5, 1.0, 2)],
    )
    output = _add_requests_and_schedule(scheduler, num_requests, num_tokens=num_tokens)
    assert len(output.num_scheduled_tokens) == num_requests
    assert scheduler.kv_cache_manager.usage == pytest.approx(
        num_requests * num_tokens / (16 * 19)
    )
    assert output.num_spec_tokens_to_schedule == expected_k


def test_dynamic_kv_sd_disabled_for_moe_data_parallel():
    scheduler = create_scheduler(
        model="ibm-research/PowerMoE-3b",
        max_num_seqs=16,
        max_num_batched_tokens=256,
        num_speculative_tokens=4,
        num_speculative_tokens_per_kv_usage=[(0.0, 0.5, 4), (0.5, 1.0, 0)],
        data_parallel_size=2,
    )
    assert scheduler.vllm_config.speculative_config is not None
    assert (
        scheduler.vllm_config.speculative_config.num_speculative_tokens_per_kv_usage
        is None
    )
    assert scheduler.dynamic_sd_kv_lookup is None


def test_block_pool_get_usage_exact_tenths():
    empty_pool = BlockPool(num_gpu_blocks=1, enable_caching=False, hash_block_size=16)
    assert empty_pool.get_usage() == 0

    pool = BlockPool(num_gpu_blocks=11, enable_caching=False, hash_block_size=16)
    allocated = []
    assert pool.get_usage() == 0.0
    for used in range(1, 11):
        allocated.extend(pool.get_new_blocks(1))
        assert pool.get_usage() == used / 10
    pool.free_blocks(allocated)
    assert pool.get_usage() == 0.0


def test_dynamic_kv_sd_disabled_when_prefill_skips_verification():
    config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=4,
        prefill_skip_draft_verification=True,
        num_speculative_tokens_per_kv_usage=[(0.0, 0.5, 4), (0.5, 1.0, 0)],
    )
    assert config.num_speculative_tokens_per_kv_usage is None
    assert not config.uses_dynamic_speculative_decoding()
