# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.prefill_order import ordered_requests, reserve_for_shorter
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def test_cached_long_prompt_precedes_cold_short_prompt():
    long = Request(
        "long", [1] * 10000, SamplingParams(max_tokens=1), None, arrival_time=2
    )
    short = Request(
        "short", [1] * 1000, SamplingParams(max_tokens=1), None, arrival_time=1
    )
    assert ordered_requests([short, long], lambda r: 9900 if r is long else 0) == [
        long,
        short,
    ]


def test_equal_work_preserves_arrival_order():
    first = Request(
        "first", [1] * 32, SamplingParams(max_tokens=1), None, arrival_time=1
    )
    second = Request(
        "second", [1] * 32, SamplingParams(max_tokens=1), None, arrival_time=2
    )
    assert ordered_requests([second, first], lambda r: 0) == [first, second]


@pytest.mark.parametrize(
    "remaining,waiting,budget,alignment,slots,expected",
    [
        (100000, [], 16384, 64, 47, 16384),
        (100000, [1000, 2000], 16384, 64, 47, 13312),
        (100000, [1000], 16384, 64, 0, 16384),
        (100000, [1000, 2000], 16384, 64, 1, 15360),
        (100000, [16320], 16384, 64, 1, 64),
        (1024, [1024, 2048], 16384, 64, 2, 16384),
    ],
)
def test_shorter_work_reserves_aligned_budget(
    remaining, waiting, budget, alignment, slots, expected
):
    assert reserve_for_shorter(remaining, waiting, budget, alignment, slots) == expected
