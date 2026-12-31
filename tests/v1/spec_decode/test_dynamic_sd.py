# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the Dynamic SD batch-size schedule helpers."""

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config.speculative import build_dynamic_sd_schedule_lookup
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


@pytest.mark.parametrize(
    "prompt_len, drafts, expected_padding",
    [
        (33, [[1, 2], [3, 4]], [-1, -1]),
        (34, [[1, 2], [3, 4]], []),
        (33, [[1, 2], [3]], []),
        (33, [[1, 2], []], []),
        (33, [[], []], []),
    ],
)
def test_dynamic_sd_pads_new_decode_request_to_running_uniform_k(
    prompt_len, drafts, expected_padding
):
    """Match the current verification width, even across a draft bucket change."""
    scheduler = create_scheduler(
        num_speculative_tokens=3,
        num_speculative_tokens_per_batch_size=[(1, 1, 3), (2, 2, 2), (3, 16, 1)],
        enable_prefix_caching=True,
        per_request_spec_decode_metrics="summary",
    )
    first, second, joining = create_requests(3, num_tokens=prompt_len, same_prompt=True)
    scheduler.add_request(first)
    scheduler.add_request(second)
    prefill = scheduler.schedule()
    ids = list(prefill.num_scheduled_tokens)
    scheduler.update_from_output(
        prefill, ModelRunnerOutput(req_ids=ids, sampled_token_ids=[[100], [101]])
    )
    scheduler.update_draft_token_ids(DraftTokenIds(ids, drafts))

    # The first 32 tokens hit the prefix cache. Only a one-token tail can be padded.
    scheduler.add_request(joining)
    out = scheduler.schedule()
    assert out.num_spec_tokens_to_schedule == 1
    assert out.num_scheduled_tokens[joining.request_id] == (
        prompt_len - 32 + len(expected_padding)
    )
    assert (
        out.scheduled_spec_decode_tokens.get(joining.request_id, []) == expected_padding
    )

    # The worker's fresh draft buffer contains zeros. These rows are rejected
    # as placeholders during sampling, even if the worker reports them as drafts.
    draft_counts = [len(tokens) for tokens in drafts]
    results = scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=[*ids, joining.request_id],
            sampled_token_ids=[[102], [103], [104]],
            num_drafted_tokens_per_req=[*draft_counts, 3],
            num_verified_tokens_per_req=[*draft_counts, len(expected_padding)],
        ),
    )
    assert joining.num_computed_tokens == prompt_len
    per_request = {o.request_id: o.spec_decode_stats for o in results[0].outputs}
    joining_stats = per_request[joining.request_id]
    assert joining_stats is not None
    assert joining_stats.steps == []
    for req_id, count in zip(ids, draft_counts):
        running_stats = per_request[req_id]
        assert running_stats is not None
        assert running_stats.steps == ([(count, 0, count)] if count else [])
    scheduler_stats = results[0].scheduler_stats
    assert scheduler_stats is not None
    stats = scheduler_stats.spec_decoding_stats
    if any(draft_counts):
        assert stats is not None
        assert stats.num_drafts == sum(count > 0 for count in draft_counts)
        assert stats.num_draft_tokens == stats.num_verified_tokens == sum(draft_counts)
    else:
        assert stats is None
