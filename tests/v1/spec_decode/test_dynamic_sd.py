# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the Dynamic SD batch-size schedule helpers."""

import logging

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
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


def _make_engine_config(
    schedule: list[tuple[int, int, int]],
    model: str = "facebook/opt-125m",
    **engine_kwargs,
) -> VllmConfig:
    return EngineArgs(
        model=model,
        speculative_config={
            "method": "ngram",
            "num_speculative_tokens": 3,
            "prompt_lookup_min": 2,
            "prompt_lookup_max": 3,
            "num_speculative_tokens_per_batch_size": schedule,
        },
        **engine_kwargs,
    ).create_engine_config()


@pytest.mark.parametrize(
    ("schedule", "match"),
    [
        ([(1, 16, 3), (16, 32, 2)], "non-overlapping"),
        ([(2, 16, 3)], "must start at 1"),
        ([(1, 16, -1)], "values must be >= 0"),
        ([(1, 1, 3), (5, 2, 3)], "start must be <= end"),
    ],
    ids=["overlapping", "not_starting_at_1", "negative_k", "start_after_end"],
)
def test_invalid_schedule_fails_at_config_time(schedule, match):
    """Rejected while building the engine config, before the model loads."""
    with pytest.raises(ValueError, match=match):
        _make_engine_config(schedule)


def test_valid_schedule_is_normalized_at_config_time():
    config = _make_engine_config([(16, 32, 2), (1, 8, 3)])

    assert config.speculative_config is not None
    assert config.speculative_config.num_speculative_tokens_per_batch_size == [
        (1, 8, 3),
        (16, 32, 2),
    ]


def test_invalid_schedule_is_ignored_when_dynamic_sd_is_disabled():
    """MoE data parallelism drops the schedule, so it is never validated."""
    config = _make_engine_config(
        [(2, 16, 3)], model="ibm-research/PowerMoE-3b", data_parallel_size=2
    )

    assert config.speculative_config is not None
    assert config.speculative_config.num_speculative_tokens_per_batch_size is None


def test_empty_schedule_falls_back_to_static_k(caplog_vllm, disable_log_dedup):
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        config = _make_engine_config([])

    assert config.speculative_config is not None
    assert config.speculative_config.num_speculative_tokens_per_batch_size is None
    assert "num_speculative_tokens_per_batch_size is empty" in caplog_vllm.text


def test_model_hooks_see_settled_schedule(monkeypatch):
    """Model config hooks (e.g. GPT-OSS) read the capture query lengths, so an
    empty schedule must fall back before they run."""
    original = VllmConfig.try_verify_and_update_config
    query_lens = []

    def hook(self: VllmConfig) -> None:
        query_lens.append(
            self.get_decode_cudagraph_query_lens(self.uniform_decode_query_len)
        )
        original(self)

    monkeypatch.setattr(VllmConfig, "try_verify_and_update_config", hook)
    _make_engine_config([])

    assert query_lens and list(query_lens[0]) == [4]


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
