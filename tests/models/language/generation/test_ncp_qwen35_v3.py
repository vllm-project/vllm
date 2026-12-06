# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The clock properties this model gets wrong silently when it gets them wrong.

Each failure below leaves the model fluent and simply not computing what the
weights describe, so none of them raises at run time and none is caught by a
generation test that only checks that output appears.

`test_closing_position_reads_its_own_chunk` pins the shift the weights were
trained with: the last text position of a chunk reads the concept that chunk
produced, which includes that position itself, and the next stride - 1 positions
read the same one.

`test_no_concept_before_the_first_chunk` pins that positions preceding the first
complete chunk read nothing rather than the newest concept.

`test_one_phase_decides_the_whole_step` pins that a step either closes for every
request or for none, which is what lets the predictor run on one step in stride
and what makes the step's shapes depend on the token count alone.

`test_mixed_phase_is_refused` pins that the scheduler's guarantee is checked
rather than assumed: a step whose decoding requests disagree on phase is
refused, not handled by a slower path. The check lives in the engine's helper,
because the counts it reads are on the host before the step is launched.

`test_a_prefill_group_covers_its_requests` pins the rules the prefill grouping
has to keep for flash attention to be given one call over many sequences: every
group's cumulative arrays start at zero, cover exactly its own query rows and
contexts, and a request with no rows or no context joins no group.

`test_a_decode_row_before_its_first_chunk_reads_nothing` and
`test_a_step_that_closes_nothing_reads_the_store_masked` pin the same rule one
level up, where the model applies it: a slot belongs to whatever request the
engine put there, so a row that has no concept yet must read zero and not the
contents of the slot. Both run on the processor, because what they check is the
arithmetic of the rule and not a kernel.
"""

import pytest
import torch

from vllm.models.ncp_qwen35_v3.common.clock import (
    closes,
    concept_index,
    starts,
)
from vllm.models.ncp_qwen35_v3.common.concept_state import (
    ConceptState,
    StepRows,
)
from vllm.models.ncp_qwen35_v3.nvidia.latent_mla import plan_prefill
from vllm.models.ncp_qwen35_v3.nvidia.ops.chunk_kernels import advance
from vllm.v1.worker.gpu.concept_clock_utils import one_phase

STRIDE = 4
HIDDEN, BANK, SLOTS = 8, 2, 3
# What a slot's previous occupant left behind, in a value no masked row could
# produce by accident.
LEFTOVER = 7.0


def a_state() -> ConceptState:
    """A state whose every slot holds the previous occupant's concept."""
    state = ConceptState(
        stride=STRIDE,
        num_sources=2,
        hidden_size=HIDDEN,
        bank_width=BANK,
        max_requests=SLOTS,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    state.write(
        torch.full((SLOTS, HIDDEN), LEFTOVER),
        torch.full((SLOTS, BANK, HIDDEN), LEFTOVER),
    )
    return state


def test_closing_position_reads_its_own_chunk():
    index, exists = concept_index(torch.arange(12), STRIDE)
    # Positions 3..6 read concept 0, 7..10 read concept 1.
    assert index[3:7].tolist() == [0, 0, 0, 0]
    assert index[7:11].tolist() == [1, 1, 1, 1]
    assert exists[3:].all()


def test_no_concept_before_the_first_chunk():
    _, exists = concept_index(torch.arange(12), STRIDE)
    assert exists[:3].tolist() == [False, False, False]


def test_one_phase_decides_the_whole_step():
    # A chunk starts in phase 0 and closes in phase stride - 1, once each.
    assert [starts(phase, STRIDE) for phase in range(8)] == [
        True, False, False, False, True, False, False, False,
    ]
    assert [closes(phase, STRIDE) for phase in range(8)] == [
        False, False, False, True, False, False, False, True,
    ]

    # An aligned batch agrees with its own phase, whatever each request has
    # computed, and a step with no decoding request has no phase to agree on.
    for phase in range(STRIDE):
        assert one_phase([phase, 4 + phase, 400 + phase], STRIDE) == phase
    assert one_phase([], STRIDE) is None


def test_mixed_phase_is_refused():
    with pytest.raises(ValueError, match="one phase of its concept clock"):
        one_phase([3, 4], STRIDE)


def test_a_decode_row_before_its_first_chunk_reads_nothing():
    state = a_state()
    # Three requests in one phase: the first is at position 0, which is before
    # any chunk of its own has closed, and the others are a chunk or more in.
    concept, bank = state.read(SLOTS, torch.tensor([0, STRIDE, 8 * STRIDE]))
    assert concept[0].count_nonzero() == 0
    assert bank[0].count_nonzero() == 0
    assert (concept[1:] == LEFTOVER).all()
    assert (bank[1:] == LEFTOVER).all()


def test_a_step_that_closes_nothing_reads_the_store_masked():
    state = a_state()
    rows = StepRows(
        pooled=torch.zeros((0, 2, HIDDEN)),
        pooled_positions=torch.zeros(0, dtype=torch.long),
        text_base=torch.zeros(2, dtype=torch.long),
        row_slots=torch.tensor([0, 1]),
        partial=torch.zeros((2, 2, HIDDEN)),
        prefill_last=[-1, -1],
        decode_rows=[],
        decode_slots=[],
        decode_closing=False,
    )
    # A two-position prompt: neither position closes a chunk, so neither has a
    # concept, whatever the slots they were given hold.
    concept, bank = state.row_concepts(
        rows, None, None, torch.tensor([0, 1]), None
    )
    assert concept.count_nonzero() == 0
    assert bank.count_nonzero() == 0

    # The same two slots, read at positions that do have a chunk, give what the
    # store holds -- so the zeros above are the mask and not an empty store.
    concept, _ = state.row_concepts(
        rows, None, None, torch.tensor([STRIDE - 1, STRIDE]), None
    )
    assert (concept == LEFTOVER).all()


def test_a_prefill_group_covers_its_requests():
    cases = (
        ("one request", [0, 1024], [1024], 32768, 1),
        ("four that fit", [0, 1024, 2048, 3072, 4096], [1024] * 4, 32768, 1),
        ("four that do not", [0, 1024, 2048, 3072, 4096], [4096] * 4, 8192, 2),
        ("a request with no rows", [0, 8, 8, 16], [8, 12, 16], 32768, 2),
        ("a request with no context", [0, 8, 16, 24], [8, 0, 16], 32768, 2),
        ("nothing at all", [0], [], 32768, 0),
        ("every context zero", [0, 8, 16], [0, 0], 32768, 0),
    )
    for name, starts, lengths, budget, expected in cases:
        groups, cu = plan_prefill(starts, lengths, budget)
        assert len(groups) == expected, name
        for group in groups:
            count = len(group.requests) + 1
            over_query = cu[0][group.cu_at : group.cu_at + count]
            over_context = cu[1][group.cu_at : group.cu_at + count]
            # Rebased, so flash attention can index the group's own rows.
            assert over_query[0] == 0 and over_context[0] == 0, name
            assert over_query[-1] == group.query.stop - group.query.start, name
            assert over_context[-1] == group.context, name
            spans = [
                over_context[index + 1] - over_context[index]
                for index in range(count - 1)
            ]
            assert max(spans) == group.longest, name
            assert sum(spans) <= budget or len(group.requests) == 1, name


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the accumulator is a device kernel"
)
def test_a_chunk_is_the_mean_of_the_steps_that_filled_it():
    """`advance` over a whole chunk, against the sum written out plainly.

    The sums start full of a leftover, as a slot that an earlier chunk used
    does: the step that begins a chunk has to drop what is there rather than
    add to it, and this is what says so.
    """
    stride, requests, sources, hidden = 4, 3, 5, 16
    device = torch.device("cuda")
    sums = torch.full(
        (requests, sources, hidden), 7.0, dtype=torch.float32, device=device
    )
    pooled = torch.zeros(
        (requests, sources, hidden), dtype=torch.bfloat16, device=device
    )
    steps = [
        torch.randn(
            requests, sources, hidden, dtype=torch.bfloat16, device=device
        )
        for _ in range(stride)
    ]
    for index, step in enumerate(steps):
        advance(sums, step, index == 0, pooled, stride)
        upto = torch.stack(steps[: index + 1]).to(torch.float32).sum(0)
        assert torch.allclose(sums, upto, atol=1e-3), index
        assert torch.allclose(
            pooled.to(torch.float32), upto / stride, atol=1e-2
        ), index


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the accumulator is a device kernel"
)
def test_a_step_touches_only_the_slots_it_carries():
    """Rows past the step's own are left as they were.

    The accumulator is sized for the largest step the engine can send, so most
    steps cover part of it, and the requests that are not in this step must
    keep the sums their own chunks have reached.
    """
    stride, requests, sources, hidden = 4, 4, 2, 8
    device = torch.device("cuda")
    sums = torch.zeros(
        (requests, sources, hidden), dtype=torch.float32, device=device
    )
    sums[2:] = 5.0
    pooled = torch.zeros(
        (requests, sources, hidden), dtype=torch.bfloat16, device=device
    )
    step = torch.ones(2, sources, hidden, dtype=torch.bfloat16, device=device)
    advance(sums, step, False, pooled, stride)
    assert torch.equal(sums[:2], torch.ones_like(sums[:2]))
    assert torch.equal(sums[2:], torch.full_like(sums[2:], 5.0))
