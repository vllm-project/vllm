# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concept-clock prefill chunk splitting (`Scheduler._concept_aligned_split`).

Mirrors `test_mamba_align_chunk_split.py`: the real method is called on a stub
`self`, so the invariant is tested without standing up an engine.

Models with `concept_stride` run their concept-clock layers only on the step
that closes a chunk of `concept_stride` positions, so each scheduled chunk must
start on a multiple of the stride. These tests pin that invariant, the
exemption for the chunk that finishes a prompt, and that the method is a no-op
for every model without a concept clock.
"""

from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request

from .utils import create_requests

BLOCK_SIZE = 16
STRIDE = 4


def _split(
    request: Request,
    num_new_tokens: int,
    num_computed_tokens: int | None = None,
    concept_stride: int | None = STRIDE,
    max_num_scheduled_tokens: int = 16384,
) -> int:
    """Call the real `Scheduler._concept_aligned_split` on a stub self."""
    stub = SimpleNamespace(
        concept_stride=concept_stride,
        max_num_scheduled_tokens=max_num_scheduled_tokens,
    )
    return Scheduler._concept_aligned_split(
        stub, request, num_new_tokens, num_computed_tokens
    )


def _request(prompt_len: int) -> Request:
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=BLOCK_SIZE)
    return request


def test_no_concept_clock_is_a_no_op() -> None:
    """Every model without `concept_stride` must be untouched."""
    request = _request(40)
    for num_new_tokens in (0, 1, 7, 40):
        assert _split(request, num_new_tokens, 0, concept_stride=None) == num_new_tokens


@pytest.mark.parametrize("num_new_tokens", [0, -1])
def test_empty_chunks_pass_through(num_new_tokens: int) -> None:
    assert _split(_request(40), num_new_tokens, 0) == num_new_tokens


@pytest.mark.parametrize(
    ("prompt_len", "num_computed_tokens", "num_new_tokens", "expected"),
    [
        # An interior chunk is clipped back to the stride boundary.
        (40, 0, 10, 8),
        (40, 8, 10, 8),
        # Already aligned, so nothing to clip.
        (40, 0, 8, 8),
        (40, 16, 16, 16),
    ],
)
def test_interior_chunks_end_on_a_stride_boundary(
    prompt_len: int, num_computed_tokens: int, num_new_tokens: int, expected: int
) -> None:
    got = _split(_request(prompt_len), num_new_tokens, num_computed_tokens)
    assert got == expected
    assert (num_computed_tokens + got) % STRIDE == 0


def test_the_chunk_that_finishes_the_prompt_is_exempt() -> None:
    """Nothing follows the last chunk, so it need not land on the stride.

    A prompt length that is not a multiple of the stride would otherwise never
    be completed: the clip would keep handing back a short chunk.
    """
    prompt_len = 42
    request = _request(prompt_len)
    assert _split(request, prompt_len - 40, 40) == prompt_len - 40


def test_an_unaligned_start_is_rejected() -> None:
    """Reaching an interior chunk off-stride means the clock has desynced."""
    with pytest.raises(ValueError, match="not a multiple of concept_stride"):
        _split(_request(40), 8, 9)
