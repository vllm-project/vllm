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

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.v1.engine.utils import make_logprobs_processor, update_sample_logprobs
from vllm.logprobs import (
    FlatLogprobs,
    LogprobsArrays,
    create_prompt_logprobs,
    create_sample_logprobs,
)
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreOutput
from vllm.v1.engine.logprobs import LogprobsProcessor
from vllm.v1.outputs import LogprobsLists, LogprobsTensors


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


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("num_logprobs,width", [(0, 1), (3, 6)])
def test_arrays_output(num_logprobs, width, alias):
    """logprobs_format="arrays" (or flat_logprobs, even set after
    construction): DELTA holds the step's positions, merged by
    RequestOutput.add into the FINAL_ONLY arrays of the raw engine rows."""
    params = SamplingParams(
        logprobs=num_logprobs, logprobs_format="objects" if alias else "arrays"
    )
    params.flat_logprobs = alias
    processor = make_logprobs_processor(params)

    def output(logprobs):
        completion = CompletionOutput(0, "", [], None, logprobs)
        return RequestOutput("r", None, [1], None, [completion], False)

    first = processor.output_logprobs(0)
    assert isinstance(first, LogprobsArrays)
    assert first.sampled.shape == (0,) and first.token_ids.shape == (0, num_logprobs)
    merged = output(first)
    steps = _engine_steps(5, width, 6)
    exposed = []
    for step in steps:
        update_sample_logprobs(processor, *step[:3])
        merged.add(output(processor.output_logprobs(len(step.logprobs))), True)
        exposed.append(merged.outputs[0].logprobs.logprobs)

    slots = num_logprobs + 1
    token_ids = np.concatenate([s.logprob_token_ids[:, :slots] for s in steps])
    logprobs = np.concatenate([s.logprobs[:, :slots] for s in steps])
    cumulative = processor.output_logprobs()
    assert isinstance(cumulative, LogprobsArrays)
    # Intermediate CUMULATIVE outputs share the stored rows, read-only.
    assert not cumulative.sampled.flags.owndata
    assert not any(
        a.flags.writeable
        for a in (cumulative.sampled, cumulative.token_ids, cumulative.logprobs)
    )
    final = processor.output_logprobs(finished=True)
    assert isinstance(final, LogprobsArrays)
    assert final.sampled.base is None and final.sampled.flags.c_contiguous
    for arrays in (final, merged.outputs[0].logprobs):
        assert isinstance(arrays, LogprobsArrays)
        np.testing.assert_array_equal(arrays.sampled, logprobs[:, 0])
        np.testing.assert_array_equal(arrays.token_ids, token_ids[:, 1:])
        np.testing.assert_array_equal(arrays.logprobs, logprobs[:, 1:])
        assert arrays.token_ids.dtype == np.int32
        assert arrays.logprobs.dtype == np.float32
    # Merging writes past the exposed rows, so earlier views stay intact.
    for view in exposed:
        np.testing.assert_array_equal(view, logprobs[: len(view), 1:])


@pytest.mark.parametrize("logprobs_format", ["objects", "arrays"])
def test_delta_without_new_tokens_has_no_logprobs(logprobs_format):
    """A DELTA output without new tokens has no positions, not all of them."""
    processor = make_logprobs_processor(
        SamplingParams(logprobs=0, logprobs_format=logprobs_format)
    )
    update_sample_logprobs(
        processor,
        np.array([[1]], np.int32),
        np.array([[-0.5]], np.float32),
        np.array([1]),
    )
    logprobs = processor.output_logprobs(0)
    assert logprobs is not None and len(logprobs) == 0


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
        tokenizer=object(), request=SimpleNamespace(sampling_params=params)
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
        None, SimpleNamespace(sampling_params=params)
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
    """Ids 11 then 12 are the two bytes of "é", each alone U+FFFD; any other
    id is one letter."""

    def decode(self, ids):
        text, i = [], 0
        while i < len(ids):
            if ids[i : i + 2] == [11, 12]:
                text.append("é")
                i += 2
            else:
                text.append("\ufffd" if ids[i] in (11, 12) else chr(97 + ids[i] % 26))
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
