# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter

import numpy as np
import pytest
import torch

from vllm.platforms import CpuArchEnum, current_platform
from vllm.sampling_params import SamplingParams
from vllm.triton_utils import HAS_TRITON
from vllm.v1.worker.cpu.logits_processors import (
    CPUBadWords,
    CPUPenalties,
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.cpu.states import CPURequestState
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu()
    or HAS_TRITON
    or current_platform.get_cpu_architecture() == CpuArchEnum.X86,
    reason="requires a non-x86 CPU platform without Triton",
)

VOCAB_SIZE = 128
PROMPT = [5, 6, 5]
COMMITTED_OUTPUT = [7, 7, 8]


def _make_req_states() -> tuple[CPURequestState, int]:
    req_states = CPURequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        vocab_size=VOCAB_SIZE,
        device=torch.device("cpu"),
    )
    req_states.add_request(
        req_id="req",
        prompt_len=len(PROMPT),
        all_token_ids=PROMPT + COMMITTED_OUTPUT,
        num_computed_tokens=len(PROMPT) + len(COMMITTED_OUTPUT),
        max_tokens=32,
    )
    return req_states, req_states.req_id_to_index["req"]


def _context(req_idx: int, ids=(COMMITTED_OUTPUT[-1],), rows=None) -> LogitsContext:
    return LogitsContext(
        expanded_idx_mapping=torch.tensor(rows or [req_idx] * len(ids)),
        idx_mapping=torch.tensor([req_idx], dtype=torch.int64),
        idx_mapping_np=np.array([req_idx], dtype=np.intp),
        expanded_local_pos=torch.arange(len(ids), dtype=torch.int32),
        input_ids=torch.tensor(ids, dtype=torch.int32),
        pos=torch.zeros(len(ids), dtype=torch.int32),
        seq_lens_upper_bound_np=np.ones(1, dtype=np.int64),
    )


def _reference_penalties(
    logits: torch.Tensor,
    prompt: list[int],
    output: list[int],
    repetition: float,
    frequency: float,
    presence: float,
) -> None:
    for token_id in set(prompt + output):
        value = logits[token_id]
        logits[token_id] = value / repetition if value > 0 else value * repetition
    for token_id, count in Counter(output).items():
        logits[token_id] -= frequency * count + presence


@pytest.mark.parametrize("repetition", [1.7, 1.0])
def test_cpu_penalties_match_reference(repetition: float) -> None:
    req_states, req_idx = _make_req_states()
    state = CPUPenalties(None, LogitsProcRequestState.from_request_state(req_states))
    params = SamplingParams(
        repetition_penalty=repetition,
        frequency_penalty=0.4,
        presence_penalty=-0.25,
    )
    state.add_request(req_idx, params)

    logits = torch.linspace(-2, 2, VOCAB_SIZE).unsqueeze(0)
    logits[:, 5] = 2.0
    logits[:, 6] = -2.0
    logits[:, 7] = 3.0
    logits[:, 8] = -3.0
    expected = logits.clone()
    _reference_penalties(
        expected[0],
        PROMPT,
        COMMITTED_OUTPUT,
        params.repetition_penalty,
        params.frequency_penalty,
        params.presence_penalty,
    )

    actual = state.apply(logits, _context(req_idx))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("repetitions", [(1.5, 1.2), (1.0, 1.2), (1.0, 1.0)])
@pytest.mark.parametrize("placeholder_request", ["first", "second"])
def test_cpu_penalties_keep_request_rows_independent(
    placeholder_request: str, repetitions: tuple[float, float]
) -> None:
    req_states = CPURequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        vocab_size=VOCAB_SIZE,
        device=torch.device("cpu"),
    )
    requests = {
        "first": ([1, 2], [3, 3]),
        "second": ([4], [5]),
    }
    for req_id, (prompt, output) in requests.items():
        if req_id == placeholder_request:
            prompt = prompt + [VOCAB_SIZE]
        tokens = prompt + output
        req_states.add_request(
            req_id=req_id,
            prompt_len=len(prompt),
            all_token_ids=tokens,
            num_computed_tokens=len(tokens),
            max_tokens=32,
        )
    first_idx = req_states.req_id_to_index["first"]
    second_idx = req_states.req_id_to_index["second"]
    state = CPUPenalties(None, LogitsProcRequestState.from_request_state(req_states))
    first_params = SamplingParams(
        repetition_penalty=repetitions[0],
        frequency_penalty=0.25,
        presence_penalty=0.1,
    )
    second_params = SamplingParams(
        repetition_penalty=repetitions[1],
        frequency_penalty=-0.5,
        presence_penalty=0.3,
    )
    state.add_request(first_idx, first_params)
    state.add_request(second_idx, second_params)

    # Reverse request order so row number and persistent request slot differ.
    row_mapping = torch.tensor([second_idx, first_idx], dtype=torch.int64)
    ctx = LogitsContext(
        expanded_idx_mapping=row_mapping,
        idx_mapping=row_mapping,
        idx_mapping_np=row_mapping.numpy(),
        expanded_local_pos=torch.zeros(2, dtype=torch.int32),
        input_ids=torch.tensor([5, 3], dtype=torch.int32),
        pos=torch.zeros(2, dtype=torch.int32),
        seq_lens_upper_bound_np=np.array([2, 4], dtype=np.int64),
    )
    logits = torch.linspace(-2, 2, VOCAB_SIZE).repeat(2, 1)
    expected = logits.clone()
    _reference_penalties(
        expected[0],
        *requests["second"],
        second_params.repetition_penalty,
        second_params.frequency_penalty,
        second_params.presence_penalty,
    )
    _reference_penalties(
        expected[1],
        *requests["first"],
        first_params.repetition_penalty,
        first_params.frequency_penalty,
        first_params.presence_penalty,
    )

    actual = state.apply(logits, ctx)
    torch.testing.assert_close(actual, expected)


def test_cpu_penalties_clear_reused_slot() -> None:
    req_states, req_idx = _make_req_states()
    state = CPUPenalties(None, LogitsProcRequestState.from_request_state(req_states))
    state.add_request(req_idx, SamplingParams(repetition_penalty=1.2))
    state.add_request(req_idx, SamplingParams())

    logits = torch.randn(1, VOCAB_SIZE)
    expected = logits.clone()
    state.apply(logits, _context(req_idx))
    torch.testing.assert_close(logits, expected)


@pytest.mark.parametrize("repetition", [1.0, 1.5])
def test_cpu_penalties_handle_strided_logits(repetition: float) -> None:
    req_states, req_idx = _make_req_states()
    state = CPUPenalties(None, LogitsProcRequestState.from_request_state(req_states))
    params = SamplingParams(
        repetition_penalty=repetition,
        frequency_penalty=0.4,
        presence_penalty=0.2,
    )
    state.add_request(req_idx, params)

    full_logits = torch.linspace(-2, 2, VOCAB_SIZE + 16).repeat(2, 1)
    logits = full_logits[:, :VOCAB_SIZE]
    assert not logits.is_contiguous()
    expected_full = full_logits.clone()
    _reference_penalties(
        expected_full[0, :VOCAB_SIZE],
        PROMPT,
        COMMITTED_OUTPUT,
        params.repetition_penalty,
        params.frequency_penalty,
        params.presence_penalty,
    )
    _reference_penalties(
        expected_full[1, :VOCAB_SIZE],
        PROMPT,
        COMMITTED_OUTPUT + [COMMITTED_OUTPUT[-1]],
        params.repetition_penalty,
        params.frequency_penalty,
        params.presence_penalty,
    )

    ctx = _context(req_idx, ids=(COMMITTED_OUTPUT[-1], COMMITTED_OUTPUT[-1]))
    actual = state.apply(logits, ctx)
    torch.testing.assert_close(actual, expected_full[:, :VOCAB_SIZE])
    torch.testing.assert_close(
        full_logits[:, VOCAB_SIZE:], expected_full[:, VOCAB_SIZE:]
    )


@pytest.mark.parametrize("repetition", [1.0, 1.5])
def test_cpu_penalties_skip_negative_padding_rows(repetition: float) -> None:
    req_states, req_idx = _make_req_states()
    state = CPUPenalties(None, LogitsProcRequestState.from_request_state(req_states))
    params = SamplingParams(
        repetition_penalty=repetition,
        frequency_penalty=0.4,
        presence_penalty=0.2,
    )
    state.add_request(req_idx, params)
    # Populate the last request slot so naive negative indexing (-1) would activate it.
    last_slot = req_states.max_num_reqs - 1
    state.add_request(last_slot, params)

    logits = torch.linspace(-2, 2, VOCAB_SIZE).repeat(2, 1)
    expected = logits.clone()
    _reference_penalties(
        expected[0],
        PROMPT,
        COMMITTED_OUTPUT,
        params.repetition_penalty,
        params.frequency_penalty,
        params.presence_penalty,
    )

    ctx = _context(req_idx, ids=(COMMITTED_OUTPUT[-1], 0), rows=[req_idx, -1])
    actual = state.apply(logits, ctx)
    torch.testing.assert_close(actual, expected)

    pad_only_logits = torch.linspace(-1, 1, VOCAB_SIZE).unsqueeze(0)
    pad_only_expected = pad_only_logits.clone()
    pad_only_ctx = _context(req_idx, ids=(0,), rows=[-1])
    state.apply(pad_only_logits, pad_only_ctx)
    torch.testing.assert_close(pad_only_logits, pad_only_expected)


@pytest.mark.parametrize("repetition", [1.0, 1.5])
def test_cpu_penalties_ignore_oob_output_tokens(repetition: float) -> None:
    req_states = CPURequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        vocab_size=VOCAB_SIZE,
        device=torch.device("cpu"),
    )
    req_states.add_request(
        req_id="first",
        prompt_len=2,
        all_token_ids=[1, 2, 3, VOCAB_SIZE, -1, 3],
        num_computed_tokens=6,
        max_tokens=32,
    )
    req_states.add_request(
        req_id="second",
        prompt_len=1,
        all_token_ids=[4, 5, -1, VOCAB_SIZE + 5],
        num_computed_tokens=4,
        max_tokens=32,
    )
    first_idx = req_states.req_id_to_index["first"]
    second_idx = req_states.req_id_to_index["second"]

    state = CPUPenalties(None, LogitsProcRequestState.from_request_state(req_states))
    params = SamplingParams(
        repetition_penalty=repetition,
        frequency_penalty=0.5,
        presence_penalty=0.25,
    )
    state.add_request(first_idx, params)
    state.add_request(second_idx, params)

    row_mapping = torch.tensor([first_idx, second_idx], dtype=torch.int64)
    ctx = LogitsContext(
        expanded_idx_mapping=row_mapping,
        idx_mapping=row_mapping,
        idx_mapping_np=row_mapping.numpy(),
        expanded_local_pos=torch.zeros(2, dtype=torch.int32),
        input_ids=torch.tensor([3, 5], dtype=torch.int32),
        pos=torch.zeros(2, dtype=torch.int32),
        seq_lens_upper_bound_np=np.array([6, 4], dtype=np.int64),
    )
    logits = torch.linspace(-2, 2, VOCAB_SIZE).repeat(2, 1)
    expected = logits.clone()
    _reference_penalties(
        expected[0],
        [1, 2],
        [3, 3],
        params.repetition_penalty,
        params.frequency_penalty,
        params.presence_penalty,
    )
    _reference_penalties(
        expected[1],
        [4],
        [5],
        params.repetition_penalty,
        params.frequency_penalty,
        params.presence_penalty,
    )

    actual = state.apply(logits, ctx)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("bad_words", "masked"),
    [
        ([[7, 8, 60]], {60}),
        ([[8, 8, 50]], set()),
        ([[70]], {70}),
        ([[5, 7, 7, 8, 60]], set()),
        ([[70], [8, 61], [7, 8, 62], [6, 8, 63]], {70, 61, 62}),
    ],
)
def test_cpu_bad_words_match_committed_output_prefix(
    bad_words: list[list[int]], masked: set[int]
) -> None:
    req_states, req_idx = _make_req_states()
    state = CPUBadWords(None, LogitsProcRequestState.from_request_state(req_states))
    state.add_request(req_idx, SamplingParams(_bad_words_token_ids=bad_words))

    actual = state.apply(torch.zeros((1, VOCAB_SIZE)), _context(req_idx))
    expected = torch.zeros_like(actual)
    for token_id in masked:
        expected[0, token_id] = -torch.inf
    torch.testing.assert_close(actual, expected)


def test_cpu_bad_words_clear_reused_slot() -> None:
    req_states, req_idx = _make_req_states()
    state = CPUBadWords(None, LogitsProcRequestState.from_request_state(req_states))
    state.add_request(req_idx, SamplingParams(_bad_words_token_ids=[[8, 60]]))
    state.add_request(req_idx, SamplingParams(_bad_words_token_ids=[[7, 8, 61]]))
    logits = state.apply(torch.zeros((1, VOCAB_SIZE)), _context(req_idx))
    assert torch.isinf(logits).nonzero().tolist() == [[0, 61]]
    state.add_request(req_idx, SamplingParams())

    logits = torch.zeros((1, VOCAB_SIZE))
    state.apply(logits, _context(req_idx))
    assert not torch.isinf(logits).any()


def test_cpu_bad_words_match_across_committed_and_expanded_rows() -> None:
    req_states, req_idx = _make_req_states()
    state = CPUBadWords(None, LogitsProcRequestState.from_request_state(req_states))
    bad_words = [[8, 9, 10, 64], [7, 8, 65], [9, 66], [67]]
    state.add_request(req_idx, SamplingParams(_bad_words_token_ids=bad_words))
    ctx = _context(req_idx, (8, 9, 10, 0, 0), [req_idx] * 3 + [-1, req_idx - 1])

    actual = state.apply(torch.zeros((5, VOCAB_SIZE)), ctx)
    expected = torch.zeros_like(actual)
    for row, token_ids in enumerate([[65, 67], [66, 67], [64, 67]]):
        expected[row, token_ids] = -torch.inf
    torch.testing.assert_close(actual, expected)


class RepeatLastPromptToken(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        self.req_states = req_states
        self.staged = torch.zeros(req_states.max_num_reqs, dtype=torch.bool)
        self.enabled = self.staged.clone()

    def add_request(self, req_idx, sampling_params):
        self.staged[req_idx] = bool((sampling_params.extra_args or {}).get("repeat"))
        return True

    def apply_staged_writes(self):
        self.enabled.copy_(self.staged)

    def apply(self, logits, ctx):
        slots = ctx.expanded_idx_mapping.long()
        last = self.req_states.prompt_len.gpu[slots].long() - 1
        target = self.req_states.all_token_ids.gpu[slots, last].long()
        forced = torch.full_like(logits, float("-inf")).scatter_(1, target[:, None], 0)
        return torch.where(self.enabled[slots, None], forced, logits)


def test_custom_logits_processor_applies_to_enabled_requests(vllm_runner) -> None:
    kw = {"temperature": 0.0, "max_tokens": 8}
    params = [SamplingParams(**kw, extra_args={"repeat": True}), SamplingParams(**kw)]
    with vllm_runner(
        "facebook/opt-125m",
        enforce_eager=True,
        kv_cache_memory_bytes=1 << 30,
        logits_processors=[f"{__name__}:RepeatLastPromptToken"],
    ) as runner:
        forced, plain = runner.llm.generate(["Hello, my name is", "Paris is"], params)
    assert list(forced.outputs[0].token_ids) == [forced.prompt_token_ids[-1]] * 8
    assert set(plain.outputs[0].token_ids) != {plain.prompt_token_ids[-1]}
