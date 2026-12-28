# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live engine knobs: what a running scheduler does after a change, and which
values it refuses."""

import logging

import pytest
import torch

from tests.v1.core.utils import create_requests, create_scheduler, mamba_layer
from vllm.config import ModelConfig
from vllm.v1.engine.live_knobs import get_knobs, set_knobs
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


def _add_requests(
    scheduler, num_requests: int, num_tokens: int = 10, first_id: int = 0
) -> list[str]:
    req_ids = [str(first_id + i) for i in range(num_requests)]
    requests = create_requests(num_requests, num_tokens=num_tokens, req_ids=req_ids)
    for request in requests:
        scheduler.add_request(request)
    return req_ids


def test_max_num_seqs_caps_admission():
    """The scheduler admits no more than the live limit, and the read-back
    reports it beside the boot value."""
    scheduler = create_scheduler(max_num_seqs=16)
    assert set_knobs(scheduler, {"max_num_seqs": 3})["ok"]
    _add_requests(scheduler, 10)

    scheduler.schedule()

    assert len(scheduler.running) == 3
    assert len(scheduler.waiting) == 7
    knobs = get_knobs(scheduler)
    assert (knobs["max_num_seqs"], knobs["running"]) == (3, 3)
    assert knobs["ceilings"]["max_num_seqs"] == 16


def test_max_num_seqs_below_occupancy_drains():
    """A limit below the running count stops admission; nothing running is
    dropped, and admission resumes once the count falls under the limit."""
    scheduler = create_scheduler(max_num_seqs=16)
    request_ids = _add_requests(scheduler, 12)
    scheduler.schedule()
    assert len(scheduler.running) == 12

    assert set_knobs(scheduler, {"max_num_seqs": 2})["ok"]
    _add_requests(scheduler, 4, first_id=12)
    scheduler.schedule()
    assert len(scheduler.running) == 12

    scheduler.finish_requests(request_ids[:11], RequestStatus.FINISHED_ABORTED)
    scheduler.schedule()
    assert len(scheduler.running) == 2


def test_max_num_seqs_ceiling_is_the_boot_admission_limit():
    scheduler = create_scheduler(max_num_seqs=16, max_num_active_seqs=4)
    assert not set_knobs(scheduler, {"max_num_seqs": 5})["ok"]
    assert set_knobs(scheduler, {"max_num_seqs": 4})["ok"]


def test_token_budget_limits_the_next_step():
    scheduler = create_scheduler(max_num_seqs=16, max_num_batched_tokens=8192)
    assert set_knobs(scheduler, {"max_num_batched_tokens": 64})["ok"]
    _add_requests(scheduler, 3, num_tokens=100)

    output = scheduler.schedule()

    assert sum(output.num_scheduled_tokens.values()) == 64


def test_long_prefill_threshold_limits_each_prefill_chunk():
    scheduler = create_scheduler()
    assert set_knobs(scheduler, {"long_prefill_token_threshold": 32})["ok"]
    _add_requests(scheduler, 2, num_tokens=100)

    output = scheduler.schedule()

    assert list(output.num_scheduled_tokens.values()) == [32, 32]


@pytest.mark.parametrize(
    "knobs",
    [
        {"max_num_seqs": 0},
        {"max_num_seqs": 17},  # above the boot limit
        {"max_num_seqs": True},
        {"max_num_seqs": "8"},
        {"max_num_seqs": 8.0},
        {"max_num_batched_tokens": 15},  # under a decode token per runner slot
        {"max_num_batched_tokens": 8193},  # above the boot budget
        {"long_prefill_token_threshold": -1},
        {"long_prefill_token_threshold": 8193},  # above max_model_len
        {"log_level": "LOUD"},
        {"no_such_knob": 1},
    ],
)
def test_refused_values_change_nothing(knobs):
    scheduler = create_scheduler(max_num_seqs=16, max_num_batched_tokens=8192)
    before = get_knobs(scheduler)

    result = set_knobs(scheduler, knobs)

    assert not result["ok"] and list(result["rejected"]) == list(knobs)
    assert get_knobs(scheduler) == before


def test_valid_knobs_apply_beside_a_refused_one():
    scheduler = create_scheduler(max_num_seqs=16)

    result = set_knobs(scheduler, {"max_num_seqs": 4, "max_num_batched_tokens": 1})

    assert not result["ok"]
    assert result["applied"] == {"max_num_seqs": 4}
    assert get_knobs(scheduler)["max_num_seqs"] == 4


@pytest.mark.parametrize(
    "config",
    [
        {"enable_chunked_prefill": False},
        {"num_speculative_tokens": 3, "speculative_method": "ngram"},
        {"disable_chunked_mm_input": True},
        {"enable_prefill_hold": True, "data_parallel_size": 2},
    ],
)
def test_token_budget_refused_where_boot_derives_limits_from_it(config, monkeypatch):
    # The prefill hold needs DP on a MoE model; the dense test model stands in.
    monkeypatch.setattr(ModelConfig, "is_moe", property(lambda self: True))
    scheduler = create_scheduler(max_num_batched_tokens=8192, **config)

    result = set_knobs(scheduler, {"max_num_batched_tokens": 4096})

    assert not result["ok"]
    assert get_knobs(scheduler)["max_num_batched_tokens"] == 8192


def test_long_prefill_threshold_needs_chunked_prefill():
    scheduler = create_scheduler(enable_chunked_prefill=False)
    assert not set_knobs(scheduler, {"long_prefill_token_threshold": 32})["ok"]
    assert set_knobs(scheduler, {"long_prefill_token_threshold": 0})["ok"]


def test_aligned_prefill_keeps_room_for_one_chunk():
    """With a prefill chunk alignment, the budget keeps an aligned chunk beside
    the decodes and the threshold stays above the alignment, as at boot."""
    spec = MambaSpec(block_size=64, shapes=((1, 1),), dtypes=(torch.float32,))
    scheduler = create_scheduler(
        max_num_seqs=16,
        max_num_batched_tokens=200,
        max_model_len=2048,
        block_size=64,
        mamba_layer_config=mamba_layer(spec, prefill_chunk_alignment=64),
    )

    assert not set_knobs(scheduler, {"max_num_batched_tokens": 79})["ok"]
    assert set_knobs(scheduler, {"max_num_batched_tokens": 80})["ok"]
    assert not set_knobs(scheduler, {"long_prefill_token_threshold": 64})["ok"]
    assert set_knobs(scheduler, {"long_prefill_token_threshold": 65})["ok"]


def test_log_level_is_case_insensitive():
    scheduler = create_scheduler()
    vllm_logger = logging.getLogger("vllm")
    level = vllm_logger.level
    try:
        result = set_knobs(scheduler, {"log_level": "debug"})
        assert result["applied"] == {"log_level": "DEBUG"}
        assert get_knobs(scheduler)["log_level"] == "DEBUG"
    finally:
        vllm_logger.setLevel(level)
