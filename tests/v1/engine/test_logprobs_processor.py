# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for LogprobsProcessor.

These tests exercise the truncation invariant that the MRV2 sampler relies
on: when the sampler returns a row wider than a request's own
`num_logprobs + 1` (because another request in the batch needed a wider
row), the trailing positions are populated with sentinel values
(`token_id=0`, `logprob=-inf`). LogprobsProcessor must read only the first
`num_logprobs + 1` entries so those sentinels never reach the user.
"""

import numpy as np
import pytest
import torch

from vllm.logprobs import (
    FlatLogprobs,
    create_prompt_logprobs,
    create_sample_logprobs,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest
from vllm.v1.engine.logprobs import LogprobsProcessor
from vllm.v1.outputs import LogprobsLists, LogprobsTensors


def _engine_request(
    sampling_params: SamplingParams, prompt_token_ids: list[int]
) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id="req-0",
        external_req_id="req-0",
        prompt_token_ids=prompt_token_ids,
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def _make_processor(
    num_logprobs: int, flat_logprobs: bool = False
) -> LogprobsProcessor:
    return LogprobsProcessor(
        tokenizer=None,
        logprobs=create_sample_logprobs(flat_logprobs=flat_logprobs),
        prompt_logprobs=None,
        cumulative_logprob=0.0,
        num_logprobs=num_logprobs,
        num_prompt_logprobs=None,
    )


def test_drops_trailing_sentinel_columns():
    """A request that asked for 3 custom token logprobs but ended up in a
    batch padded to width 5 must not surface the trailing -inf entries."""
    processor = _make_processor(num_logprobs=3)

    sampled = 42
    # Layout: [sampled, custom_1, custom_2, custom_3, SENTINEL, SENTINEL]
    # Use float32-exact values so cumulative_logprob compares cleanly.
    token_ids = np.array([[sampled, 100, 200, 300, 0, 0]], dtype=np.int32)
    logprobs = np.array([[-0.5, -1.0, -2.0, -3.0, -np.inf, -np.inf]], dtype=np.float32)
    ranks = np.array([1], dtype=np.int32)

    processor._update_sample_logprobs(LogprobsLists(token_ids, logprobs, ranks))

    assert processor.logprobs is not None
    assert len(processor.logprobs) == 1
    pos = processor.logprobs[0]
    # Exactly sampled + 3 requested tokens; trailing sentinels dropped.
    assert set(pos.keys()) == {sampled, 100, 200, 300}
    assert 0 not in pos
    assert all(np.isfinite(lp.logprob) for lp in pos.values())
    # cumulative_logprob comes from the sampled token's logprob only.
    assert processor.cumulative_logprob == -0.5


def test_accepts_exactly_sized_row():
    """When the row is exactly num_logprobs+1, no truncation needed."""
    processor = _make_processor(num_logprobs=2)

    token_ids = np.array([[7, 11, 13]], dtype=np.int32)
    logprobs = np.array([[-0.5, -1.5, -2.5]], dtype=np.float32)
    ranks = np.array([1], dtype=np.int32)

    processor._update_sample_logprobs(LogprobsLists(token_ids, logprobs, ranks))

    assert processor.logprobs is not None
    pos = processor.logprobs[0]
    assert set(pos.keys()) == {7, 11, 13}


def test_prompt_token_id_logprobs_are_popped_once():
    """DELTA outputs carry fixed-ID prompt scores exactly once."""
    processor = _make_processor(num_logprobs=1)
    assert processor.pop_prompt_token_id_logprobs() is None

    processor.update_from_output(
        EngineCoreOutput(
            request_id="req-0",
            new_token_ids=[],
            prompt_token_id_logprobs=torch.tensor(
                [[-0.5, -1.5], [-2.5, -3.5]], dtype=torch.float32
            ),
        )
    )

    scores = processor.pop_prompt_token_id_logprobs()
    assert scores is not None
    assert scores.tolist() == [[-0.5, -1.5], [-2.5, -3.5]]
    assert processor.pop_prompt_token_id_logprobs() is None


def _engine_steps(seed: int, width: int, num_steps: int) -> list[LogprobsLists]:
    """Engine steps of 1-3 rows, some repeating the sampled id in the top-k."""
    rng = np.random.default_rng(seed)
    steps = []
    for _ in range(num_steps):
        rows = int(rng.integers(1, 4))
        token_ids = rng.integers(0, 1000, (rows, width)).astype(np.int32)
        dup = (rng.random(rows) < 0.3) & (width > 1)
        token_ids[dup, -1] = token_ids[dup, 0]
        logprobs = -rng.random((rows, width)).astype(np.float32) * 10
        ranks = rng.integers(0, 50, rows).astype(np.int64)
        steps.append(LogprobsLists(token_ids, logprobs, ranks))
    return steps


@pytest.mark.parametrize("num_logprobs,width", [(0, 1), (3, 4), (3, 6), (-1, 5)])
def test_flat_rows_match_list_logprobs(num_logprobs, width):
    """FlatLogprobs keeps the engine rows but reads like the list path:
    same positions (first-occurrence keys, last-occurrence values, ranks),
    same cumulative logprob."""
    expected = _make_processor(num_logprobs)
    actual = _make_processor(num_logprobs, flat_logprobs=True)
    steps = _engine_steps(0, width, 40)
    for step in steps:
        expected._update_sample_logprobs(step)
        actual._update_sample_logprobs(step)

    assert isinstance(actual.logprobs, FlatLogprobs)
    assert list(actual.logprobs) == expected.logprobs
    assert [actual.logprobs[i] for i in range(len(expected.logprobs))] == (
        expected.logprobs
    )
    assert list(actual.logprobs[-3:]) == expected.logprobs[-3:]
    assert actual.cumulative_logprob == expected.cumulative_logprob

    rows = actual.logprobs.rows()
    assert rows is not None
    token_ids, logprobs, ranks = rows
    slots = width if num_logprobs == -1 else num_logprobs + 1
    assert token_ids.dtype == np.dtype("<i4") and logprobs.dtype == np.dtype("<f4")
    assert token_ids.flags.c_contiguous and logprobs.flags.c_contiguous
    np.testing.assert_array_equal(
        token_ids, np.concatenate([s.logprob_token_ids[:, :slots] for s in steps])
    )
    np.testing.assert_array_equal(
        logprobs, np.concatenate([s.logprobs[:, :slots] for s in steps])
    )
    np.testing.assert_array_equal(
        ranks, np.concatenate([s.sampled_token_ranks for s in steps])
    )


def test_flat_irregular_rows_have_no_engine_rows():
    """A row narrower than the stored ones (a co-batched request replaced the
    batch's logprob tensors) still reads like the list path, but rows() is
    None."""
    expected = _make_processor(3)
    actual = _make_processor(3, flat_logprobs=True)
    steps = _engine_steps(1, 4, 3) + _engine_steps(2, 2, 2) + _engine_steps(3, 4, 2)
    for step in steps:
        expected._update_sample_logprobs(step)
        actual._update_sample_logprobs(step)

    assert isinstance(actual.logprobs, FlatLogprobs)
    assert list(actual.logprobs) == expected.logprobs
    assert actual.logprobs.rows() is None


def test_sample_logprobs_skip_detokenize():
    """_detokenize_logprobs=False keeps no decoded tokens, even with a
    tokenizer (which would fail here if used)."""
    params = SamplingParams(logprobs=2, flat_logprobs=True)
    params._detokenize_logprobs = False
    processor = LogprobsProcessor.from_new_request(
        tokenizer=object(), request=_engine_request(params, [])
    )
    for step in _engine_steps(4, 3, 3):
        processor._update_sample_logprobs(step)
    assert isinstance(processor.logprobs, FlatLogprobs)
    assert set(processor.logprobs.decoded_tokens) == {None}


@pytest.mark.parametrize("flat_logprobs", [False, True])
def test_prompt_logprob_start_pads_unscored_positions(flat_logprobs):
    """Positions up to prompt_logprob_start are None, so the rows the worker
    returns from the start onward stay aligned with prompt positions."""
    params = SamplingParams(
        prompt_logprobs=0, prompt_logprob_start=2, flat_logprobs=flat_logprobs
    )
    processor = LogprobsProcessor.from_new_request(
        None, _engine_request(params, [0, 1, 2, 3, 4])
    )
    processor._update_prompt_logprobs(
        LogprobsTensors(
            logprob_token_ids=torch.tensor([[7], [8]]),
            logprobs=torch.tensor([[-0.5], [-1.5]]),
            selected_token_ranks=torch.tensor([1, 1]),
        )
    )

    prompt_logprobs = processor.pop_prompt_logprobs()
    assert prompt_logprobs is not None
    assert len(prompt_logprobs) == 5
    assert not any(prompt_logprobs[i] for i in range(3))
    assert prompt_logprobs[3] is not None
    assert prompt_logprobs[4] is not None
    assert prompt_logprobs[3][7].logprob == -0.5
    assert prompt_logprobs[4][8].logprob == -1.5


class _ByteFallbackTokenizer:
    """Ids 11 then 12 are the two bytes of "é"; 21-24 are the four bytes of
    "😀". Each incomplete prefix is U+FFFD; any other id is one letter."""

    def decode(self, ids):
        text, i = [], 0
        while i < len(ids):
            if ids[i : i + 4] == [21, 22, 23, 24]:
                text.append("😀")
                i += 4
            elif ids[i : i + 2] == [11, 12]:
                text.append("é")
                i += 2
            else:
                text.append(
                    "\ufffd"
                    if ids[i] in (11, 12, 21, 22, 23, 24)
                    else chr(97 + ids[i] % 26)
                )
                i += 1
        return "".join(text)


@pytest.mark.parametrize("prompt", [False, True])
@pytest.mark.parametrize("flat_logprobs", [False, True])
@pytest.mark.parametrize("splits", [(6,), (1, 1, 1, 1, 1, 1), (2, 4), (3, 3)])
def test_byte_fallback_context_spans_rows_and_batches(prompt, flat_logprobs, splits):
    """A byte-fallback token is corrected from the tokens before it, whether
    they came in the same batch of rows or an earlier one; the top-k
    candidates use the same context."""
    sampled = [10, 11, 13, 11, 12, 13]
    token_ids = np.array([[t, 20, 12] for t in sampled], dtype=np.int32)
    logprobs = -np.arange(18, dtype=np.float32).reshape(6, 3)
    ranks = np.arange(1, 7)
    processor = LogprobsProcessor(
        tokenizer=_ByteFallbackTokenizer(),
        logprobs=None if prompt else create_sample_logprobs(flat_logprobs),
        prompt_logprobs=create_prompt_logprobs(flat_logprobs) if prompt else None,
        cumulative_logprob=None if prompt else 0.0,
        num_logprobs=None if prompt else 2,
        num_prompt_logprobs=2 if prompt else None,
    )
    start = 0
    for size in splits:
        rows = slice(start, start + size)
        if prompt:
            processor._update_prompt_logprobs(
                LogprobsTensors(
                    torch.from_numpy(token_ids[rows]),
                    torch.from_numpy(logprobs[rows]),
                    torch.from_numpy(ranks[rows]),
                )
            )
        else:
            processor._update_sample_logprobs(
                LogprobsLists(token_ids[rows], logprobs[rows], ranks[rows])
            )
        start += size

    if prompt:
        assert processor.prompt_logprobs is not None
        stored = processor.prompt_logprobs[1:]
    else:
        assert processor.logprobs is not None
        stored = processor.logprobs
    decoded = [
        [lp.decoded_token for lp in position.values()]
        for position in stored
        if position is not None
    ]
    # 12 completes "é" only right after a sampled 11 (a row's own sampled
    # token is not its context); row 4 samples 12, also a candidate.
    assert decoded == [
        ["k", "u", ""],
        ["", "u", ""],
        ["n", "u", "é"],
        ["", "u", ""],
        ["é", "u"],
        ["n", "u", ""],
    ]


@pytest.mark.parametrize("flat_logprobs", [False, True])
def test_prompt_logprobs_byte_fallback_across_position_0_and_1(flat_logprobs):
    """A multi-byte UTF-8 character split across prompt positions 0 and 1
    uses the unscored position-0 prompt token ID as context."""
    # Prompt tokens: [11, 12, 0] -> "é" (bytes 11, 12) + "a" (0).
    params = SamplingParams(prompt_logprobs=1, flat_logprobs=flat_logprobs)
    request = _engine_request(params, [11, 12, 0])
    processor = LogprobsProcessor.from_new_request(_ByteFallbackTokenizer(), request)
    assert processor.unscored_prompt_token_ids == (11,)

    # Engine scores prompt positions 1 (token 12) and 2 (token 0).
    processor._update_prompt_logprobs(
        LogprobsTensors(
            logprob_token_ids=torch.tensor([[12, 20], [0, 20]], dtype=torch.int32),
            logprobs=torch.tensor([[-0.5, -1.0], [-0.2, -1.5]], dtype=torch.float32),
            selected_token_ranks=torch.tensor([1, 1], dtype=torch.int32),
        )
    )

    prompt_logprobs = processor.pop_prompt_logprobs()
    assert prompt_logprobs is not None
    assert not prompt_logprobs[0]
    assert prompt_logprobs[1] is not None
    assert prompt_logprobs[1][12].decoded_token == "é"
    assert prompt_logprobs[2] is not None
    assert prompt_logprobs[2][0].decoded_token == "a"


@pytest.mark.parametrize("flat_logprobs", [False, True])
def test_prompt_logprobs_byte_fallback_across_prompt_logprob_start(flat_logprobs):
    """A multi-byte UTF-8 character split across the unscored
    prompt_logprob_start boundary still reconstructs cleanly."""
    # prompt_logprob_start=2 -> positions 0, 1, 2 are unscored;
    # position 3 is the first scored position.
    # Prompt tokens: [0, 1, 11, 12, 2] -> "abéc"
    params = SamplingParams(
        prompt_logprobs=1, prompt_logprob_start=2, flat_logprobs=flat_logprobs
    )
    request = _engine_request(params, [0, 1, 11, 12, 2])
    processor = LogprobsProcessor.from_new_request(_ByteFallbackTokenizer(), request)
    assert processor.unscored_prompt_token_ids == (0, 1, 11)

    processor._update_prompt_logprobs(
        LogprobsTensors(
            logprob_token_ids=torch.tensor([[12, 20], [2, 20]], dtype=torch.int32),
            logprobs=torch.tensor([[-0.5, -1.0], [-0.2, -1.5]], dtype=torch.float32),
            selected_token_ranks=torch.tensor([1, 1], dtype=torch.int32),
        )
    )

    prompt_logprobs = processor.pop_prompt_logprobs()
    assert prompt_logprobs is not None
    assert prompt_logprobs[3] is not None
    assert prompt_logprobs[3][12].decoded_token == "é"
    assert prompt_logprobs[4] is not None
    assert prompt_logprobs[4][2].decoded_token == "c"


@pytest.mark.parametrize("flat_logprobs", [False, True])
def test_prompt_logprobs_byte_fallback_long_prefix_keeps_utf8_window(flat_logprobs):
    """A long skipped prefix stores only the last 4 token IDs, which is
    enough to reconstruct a 4-byte character split across the boundary."""
    # 29 letter tokens (ids 0-7) plus 21,22,23 are unscored; 24 completes "😀".
    skipped = 32
    letters = [i % 8 for i in range(skipped - 3)]
    prompt_token_ids = letters + [21, 22, 23, 24, 2]
    params = SamplingParams(
        prompt_logprobs=1,
        prompt_logprob_start=skipped - 1,
        flat_logprobs=flat_logprobs,
    )
    request = _engine_request(params, prompt_token_ids)
    processor = LogprobsProcessor.from_new_request(_ByteFallbackTokenizer(), request)
    assert processor.unscored_prompt_token_ids == (4, 21, 22, 23)

    processor._update_prompt_logprobs(
        LogprobsTensors(
            logprob_token_ids=torch.tensor([[24, 20], [2, 20]], dtype=torch.int32),
            logprobs=torch.tensor([[-0.5, -1.0], [-0.2, -1.5]], dtype=torch.float32),
            selected_token_ranks=torch.tensor([1, 1], dtype=torch.int32),
        )
    )

    prompt_logprobs = processor.pop_prompt_logprobs()
    assert prompt_logprobs is not None
    scored_emoji = prompt_logprobs[skipped]
    scored_letter = prompt_logprobs[skipped + 1]
    assert scored_emoji is not None
    assert scored_emoji[24].decoded_token == "😀"
    assert scored_letter is not None
    assert scored_letter[2].decoded_token == "c"
