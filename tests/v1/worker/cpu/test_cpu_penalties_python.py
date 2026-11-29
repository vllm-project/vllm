# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter

import numpy as np
import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.cpu.logits_processors import (
    CPUPenalties,
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.cpu.states import CPURequestState

VOCAB_SIZE = 16


def _make_penalties(
    prompts: list[list[int]],
    outputs: list[list[int]],
    repetitions: list[float],
) -> tuple[CPUPenalties, LogitsContext]:
    req_states = CPURequestState(
        max_num_reqs=len(prompts),
        max_model_len=64,
        max_num_batched_tokens=64,
        vocab_size=VOCAB_SIZE,
        device=torch.device("cpu"),
    )
    req_indices = []
    for row, (prompt, output) in enumerate(zip(prompts, outputs)):
        tokens = prompt + output
        req_id = f"req-{row}"
        req_states.add_request(
            req_id=req_id,
            prompt_len=len(prompt),
            all_token_ids=tokens,
            num_computed_tokens=len(tokens),
            max_tokens=32,
        )
        req_indices.append(req_states.req_id_to_index[req_id])

    request_state = LogitsProcRequestState.from_request_state(req_states)
    penalties = CPUPenalties(None, request_state)
    for req_idx, repetition in zip(req_indices, repetitions):
        penalties.add_request(
            req_idx,
            SamplingParams(
                repetition_penalty=repetition,
                frequency_penalty=0.25,
                presence_penalty=-0.1,
            ),
        )

    req_indices_tensor = torch.tensor(req_indices, dtype=torch.int64)
    context = LogitsContext(
        expanded_idx_mapping=req_indices_tensor,
        idx_mapping=req_indices_tensor,
        idx_mapping_np=np.array(req_indices, dtype=np.intp),
        expanded_local_pos=torch.zeros(len(prompts), dtype=torch.int32),
        input_ids=torch.zeros(len(prompts), dtype=torch.int32),
        pos=torch.zeros(len(prompts), dtype=torch.int32),
        seq_lens_upper_bound_np=np.ones(len(prompts), dtype=np.int64),
    )
    return penalties, context


def _apply_full_reference(
    logits: torch.Tensor,
    prompts: list[list[int]],
    outputs: list[list[int]],
    repetitions: list[float],
) -> torch.Tensor:
    for row, (prompt, output, repetition) in enumerate(
        zip(prompts, outputs, repetitions)
    ):
        valid_prompt = [token for token in prompt if 0 <= token < VOCAB_SIZE]
        for token in set(valid_prompt + output):
            value = logits[row, token]
            logits[row, token] = value / repetition if value > 0 else value * repetition
        for token, count in Counter(output).items():
            logits[row, token] -= 0.25 * count - 0.1
    return logits


@pytest.mark.parametrize(
    "output",
    [[], [3], [3, 3, 4], [i % VOCAB_SIZE for i in range(32)]],
    ids=["empty", "single", "repeated", "long"],
)
def test_frequency_presence_only_matches_full_path(output: list[int]) -> None:
    prompts = [[1, 2, -1, VOCAB_SIZE, 3]]
    outputs = [output]
    repetitions = [1.0]
    penalties, context = _make_penalties(prompts, outputs, repetitions)
    logits = torch.linspace(-2.0, 2.0, VOCAB_SIZE).unsqueeze(0)
    expected = _apply_full_reference(logits.clone(), prompts, outputs, repetitions)

    actual = penalties.apply(logits, context)

    assert torch.equal(actual, expected)


def test_mixed_repetition_uses_full_path_and_filters_prompt_tokens() -> None:
    prompts = [[1, -1, VOCAB_SIZE, 2], [4, -2, VOCAB_SIZE + 1, 5]]
    outputs = [[3, 3, 6], [5, 7, 7]]
    repetitions = [1.5, 1.0]
    penalties, context = _make_penalties(prompts, outputs, repetitions)
    logits = torch.linspace(-2.0, 2.0, 2 * VOCAB_SIZE).reshape(2, VOCAB_SIZE)
    expected = _apply_full_reference(logits.clone(), prompts, outputs, repetitions)

    actual = penalties.apply(logits, context)

    assert torch.equal(actual, expected)
