# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.cpu.logits_processors import (
    CPUBadWords,
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.cpu.states import CPURequestState

VOCAB_SIZE = 128


def _make_state(committed_output: list[int]) -> tuple[CPUBadWords, int]:
    prompt = [1, 2]
    req_states = CPURequestState(
        max_num_reqs=1,
        max_model_len=64,
        max_num_batched_tokens=8,
        vocab_size=VOCAB_SIZE,
        device=torch.device("cpu"),
    )
    tokens = prompt + committed_output
    req_states.add_request(
        req_id="req",
        prompt_len=len(prompt),
        all_token_ids=tokens,
        num_computed_tokens=len(tokens),
        max_tokens=16,
    )
    req_idx = req_states.req_id_to_index["req"]
    return (
        CPUBadWords(None, LogitsProcRequestState.from_request_state(req_states)),
        req_idx,
    )


def _context(req_idx: int, input_ids: list[int], local_pos: list[int]) -> LogitsContext:
    mapping = torch.full((len(input_ids),), req_idx, dtype=torch.int64)
    return LogitsContext(
        expanded_idx_mapping=mapping,
        idx_mapping=torch.tensor([req_idx], dtype=torch.int64),
        idx_mapping_np=np.array([req_idx], dtype=np.intp),
        expanded_local_pos=torch.tensor(local_pos, dtype=torch.int32),
        input_ids=torch.tensor(input_ids, dtype=torch.int32),
        pos=torch.zeros(len(input_ids), dtype=torch.int32),
        seq_lens_upper_bound_np=np.ones(1, dtype=np.int64),
    )


def test_bad_words_match_suffix_across_committed_and_expanded_tokens() -> None:
    state, req_idx = _make_state([10, 11])
    state.add_request(
        req_idx,
        SamplingParams(
            _bad_words_token_ids=[[90], [11, 12, 91], [10, 11, 93], [50, 51, 92]]
        ),
    )
    logits = torch.zeros((2, VOCAB_SIZE))

    state.apply(logits, _context(req_idx, [0, 12], [0, 1]))

    expected = torch.zeros_like(logits)
    expected[0, [90, 93]] = -torch.inf
    expected[1, [90, 91]] = -torch.inf
    torch.testing.assert_close(logits, expected)


def test_bad_words_do_not_match_prefix_longer_than_available_history() -> None:
    state, req_idx = _make_state([10])
    state.add_request(
        req_idx, SamplingParams(_bad_words_token_ids=[[10, 11, 91], [90]])
    )
    logits = torch.zeros((1, VOCAB_SIZE))

    state.apply(logits, _context(req_idx, [0], [0]))

    expected = torch.zeros_like(logits)
    expected[0, 90] = -torch.inf
    torch.testing.assert_close(logits, expected)
