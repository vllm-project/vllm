# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA required for Model Runner V2 DRY tests",
        allow_module_level=True,
    )

from vllm.sampling_params import MAX_DRY_EXTRA_MATCH_LEN, DRYParams, SamplingParams
from vllm.v1.worker.gpu.sample.dry import DRYState
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device(current_platform.device_type)
VOCAB_SIZE = 32
PROMPT_LEN = 4
# "1 2 3" was followed by 4 and 5 before and ends the context again.
COMMITTED = [7, 1, 2, 3, 4, 8, 1, 2, 3, 5, 9, 1, 2, 3]


def _reference(context: list[int], dry: DRYParams, breaker_ids: list[int]):
    n = len(context)
    start = max(n - dry.range, 0) if dry.range else 0
    max_len = min(n - 1 - start, dry.allowed_length + MAX_DRY_EXTRA_MATCH_LEN)
    penalty = torch.zeros(VOCAB_SIZE)
    for j in range(start + 1, n):
        m = 0
        while (
            m < max_len
            and j - 1 - m >= start
            and context[n - 1 - m] not in breaker_ids
            and context[j - 1 - m] == context[n - 1 - m]
        ):
            m += 1
        if m >= dry.allowed_length:
            p = dry.multiplier * dry.base ** (m - dry.allowed_length)
            penalty[context[j]] = max(penalty[context[j]], p)
    return -penalty


def _apply(
    dry: DRYParams | None,
    breaker_ids: list[int],
    draft_tokens: tuple[int, ...] = (),
    prev_dry: DRYParams | None = None,
) -> torch.Tensor:
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    req_states.add_request(
        req_id="req",
        prompt_len=PROMPT_LEN,
        all_token_ids=COMMITTED,
        num_computed_tokens=len(COMMITTED),
        max_tokens=32,
    )
    req_states.apply_staged_writes()
    req_idx = req_states.req_id_to_index["req"]

    state = DRYState(None, LogitsProcRequestState.from_request_state(req_states))
    if prev_dry is not None:
        state.add_request(req_idx, SamplingParams(dry=prev_dry))
    state.add_request(
        req_idx, SamplingParams(dry=dry, _dry_sequence_breaker_ids=breaker_ids)
    )
    state.apply_staged_writes()

    # Row i feeds the last committed token (i = 0) or draft token i.
    input_ids = [COMMITTED[-1], *draft_tokens]
    num_rows = len(input_ids)
    total_len = len(COMMITTED)
    logits = torch.zeros((num_rows, VOCAB_SIZE), device=DEVICE)
    state.apply(
        logits,
        LogitsContext(
            expanded_idx_mapping=torch.full(
                (num_rows,), req_idx, dtype=torch.int32, device=DEVICE
            ),
            idx_mapping=torch.tensor([req_idx], dtype=torch.int32, device=DEVICE),
            idx_mapping_np=np.array([req_idx], dtype=np.intp),
            expanded_local_pos=torch.arange(num_rows, dtype=torch.int32, device=DEVICE),
            input_ids=torch.tensor(input_ids, dtype=torch.int32, device=DEVICE),
            pos=torch.arange(total_len - 1, total_len - 1 + num_rows, device=DEVICE),
            # Padded past the batch's requests, as under CUDA graphs.
            seq_lens_upper_bound_np=np.array([total_len + num_rows - 1, 0, 0]),
        ),
    )
    return logits.cpu()


def test_dry_penalizes_every_continuation_of_a_repeat():
    out = _apply(DRYParams(multiplier=1.0, base=2.0, allowed_length=2), [])
    # Both earlier continuations of "1 2 3" (a 3-token repeat) get
    # 1.0 * 2.0 ** (3 - 2); "2 3" and "3" never repeat with other followers.
    expected = torch.zeros(1, VOCAB_SIZE)
    expected[0, 4] = expected[0, 5] = -2.0
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize(
    "dry,breaker_ids",
    [
        (DRYParams(multiplier=0.8, allowed_length=1), []),
        (DRYParams(multiplier=0.8, allowed_length=4), []),
        # A breaker inside the repeated suffix shortens the match.
        (DRYParams(multiplier=0.8, allowed_length=1), [2]),
        # Breakers at the end of the context disable the penalty.
        (DRYParams(multiplier=0.8, allowed_length=1), [3]),
        # Only the last `range` tokens are searched.
        (DRYParams(multiplier=0.8, allowed_length=1, range=6), []),
    ],
)
def test_dry_matches_reference(dry: DRYParams, breaker_ids: list[int]):
    out = _apply(dry, breaker_ids)
    torch.testing.assert_close(out[0], _reference(COMMITTED, dry, breaker_ids))


def test_dry_extends_context_with_draft_tokens():
    """Under speculative decoding, each row's context includes the draft tokens
    before it, which may themselves continue a repeat."""
    dry = DRYParams(multiplier=0.5, base=1.5, allowed_length=2)
    draft_tokens = (4, 8)
    out = _apply(dry, [], draft_tokens)
    for row in range(len(draft_tokens) + 1):
        context = [*COMMITTED, *draft_tokens[:row]]
        torch.testing.assert_close(out[row], _reference(context, dry, []))
    assert out[2, 1] < 0  # "... 1 2 3 4 8" was followed by 1.


def test_dry_slot_reuse_clears_state():
    """A slot recycled from a DRY request must not keep penalizing."""
    out = _apply(None, [], prev_dry=DRYParams(multiplier=1.0))
    assert not out.any()
